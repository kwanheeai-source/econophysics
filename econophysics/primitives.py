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
    Computes price dynamically based on buyer's liquidity and seller's wealth,
    as defined in the follow-up paper.
    p(i, j) = p0 * (max(eps, m_i) / (w_j + eps))^alpha
    p(i, j) = p0 * ( (max(eps, m_i) * phi) / (w_j + eps) )^alpha
    """
    def __init__(self, p0: float = 1.0, alpha: float = 0.5, epsilon: float = 1e-6):
        self.p0 = p0
        self.alpha = alpha
        self.epsilon = epsilon

    def compute(self, buyer: Agent, seller: Agent, surplus: float) -> float:
        numerator = max(self.epsilon, buyer.money) * surplus
        denominator = seller.wealth + self.epsilon
        return self.p0 * ((numerator / denominator) ** self.alpha)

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