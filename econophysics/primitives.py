from abc import ABC, abstractmethod
from typing import Tuple
from .agents import Agent


class SurplusFunction(ABC):
    """Defines the real (non-monetary) value created by a trade: phi(x_i, x_j)"""
    
    @abstractmethod
    def compute(self, buyer: Agent, seller: Agent) -> float:
        pass

    @abstractmethod
    def split(self, surplus: float, buyer: Agent, seller: Agent) -> Tuple[float, float]:
        """Determines how the surplus is split between the buyer and seller."""
        pass


class PriceFunction(ABC):
    """Determines the exchange rate between money and surplus: p(x_i, x_j)"""
    
    @abstractmethod
    def compute(self, buyer: Agent, seller: Agent, surplus: float) -> float:
        pass

    def update_state(self, **kwargs):
        """Optional method for stateful primitives to be updated by the simulation engine."""
        pass


class DecayFunction(ABC):
    """Captures the continuous erosion of wealth: delta(w) = c * w^gamma"""
    
    @abstractmethod
    def compute(self, wealth: float) -> float:
        pass


class MatchingKernel(ABC):
    """Determines the likelihood two agents interact: K(x, x*)"""
    
    @abstractmethod
    def match_probability(self, agent1: Agent, agent2: Agent) -> float:
        pass


# --- Placeholder Implementations to run the simulation ---

class ConstantDecay(DecayFunction):
    def __init__(self, c=0.01, gamma=1.0):
        self.c = c
        self.gamma = gamma
        
    def compute(self, wealth: float) -> float:
        return self.c * (wealth ** self.gamma)

class ProportionalSurplus(SurplusFunction):
    def __init__(self, rate=0.05):
        self.rate = rate
        
    def compute(self, buyer: Agent, seller: Agent) -> float:
        return self.rate * (buyer.wealth + seller.wealth)
        
    def split(self, surplus: float, buyer: Agent, seller: Agent) -> Tuple[float, float]:
        return surplus / 2.0, surplus / 2.0

class ConstantPrice(PriceFunction):
    def compute(self, buyer: Agent, seller: Agent, surplus: float) -> float:
        return 1.0  # 1 unit of money per 1 unit of surplus

class DynamicPrice(PriceFunction):
    """
    Microscopic Surplus-Driven Price with Asymmetric Downward Rigidity:
    
        p = (1 / s_bar) * ( R )^alpha(R)
        
    where:
        - R = ((m_B + eps) / (w_B + phi + eps)) * s_bar: Normalized buyer liquidity intensity.
        - s_bar = sqrt(s_B * s_S): Geometric bilateral anchor.
        - alpha(R) = alpha_up if R >= 1 else alpha_down: Kinked downward price rigidity.
        - lambda_decay: Memory decay rate for post-trade geometric log-EMA update.
        - epsilon > 0: Numerical regularizer.
    """
    def __init__(self, alpha_up: float = 0.50, alpha_down: float = 0.005, lambda_decay: float = 0.05, epsilon: float = 1e-6):
        self.alpha_up = alpha_up
        self.alpha_down = alpha_down
        self.lambda_decay = lambda_decay
        self.epsilon = epsilon

    def compute(self, buyer: Agent, seller: Agent, surplus: float) -> float:
        import numpy as np
        # Geometric bilateral trailing surplus-to-money anchor
        safe_sb = max(self.epsilon, getattr(buyer, 'memory_s', 1.0))
        safe_ss = max(self.epsilon, getattr(seller, 'memory_s', 1.0))
        s_bar = np.sqrt(safe_sb * safe_ss)
        s_bar = max(self.epsilon, s_bar)
        
        # Dimensionless ratio of buyer liquidity to buyer asset capacity (R)
        # Note: In credit dynamics, buyer.money can be negative; we use max(0, money) for purchasing ratio
        eff_money = max(0.0, buyer.money)
        numerator = (eff_money + self.epsilon) * s_bar
        denominator = buyer.wealth + surplus + self.epsilon
        ratio = max(0.0, numerator / denominator)
        
        # Asymmetric kinked elasticity: flexible upward, rigid downward
        alpha = self.alpha_up if ratio >= 1.0 else self.alpha_down
        
        # Instantaneous transaction price
        price = (1.0 / s_bar) * (ratio ** alpha)
        return max(self.epsilon, price)

class WealthDependentDecay(DecayFunction):
    """Decay where the proportional rate is lower for wealthier agents."""
    def __init__(self, c=0.1, gamma=0.8): # gamma < 1 is key
        self.c = c
        self.gamma = gamma
        
    def compute(self, wealth: float) -> float:
        if wealth <= 0:
            return 0.0
        # For gamma < 1, the ratio delta(w)/w = c*w^(gamma-1) decreases as w increases.
        return self.c * (wealth ** self.gamma)

class AsymmetricWealthSurplus(SurplusFunction):
    """
    Surplus generation where the wealthier agent captures a larger share.
    """
    def __init__(self, rate=0.05, asymmetry_factor=0.2):
        self.rate = rate
        self.asymmetry_factor = asymmetry_factor # 0 for symmetric, >0 for asymmetric
        
    def compute(self, buyer: Agent, seller: Agent) -> float:
        # Surplus is still based on combined wealth, for simplicity
        return self.rate * (buyer.wealth + seller.wealth)
        
    def split(self, surplus: float, buyer: Agent, seller: Agent) -> Tuple[float, float]:
        """The wealthier agent gets a bonus share of the surplus."""
        base_share = surplus / 2.0
        wealth_diff = buyer.wealth - seller.wealth
        
        # Bonus is proportional to the normalized wealth difference
        bonus = base_share * self.asymmetry_factor * (wealth_diff / (buyer.wealth + seller.wealth + 1e-9))
        
        # Ensure surplus shares are non-negative
        buyer_share = max(0.0, base_share + bonus)
        seller_share = max(0.0, base_share - bonus)
        return buyer_share, seller_share