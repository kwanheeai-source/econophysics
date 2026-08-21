import uuid

class Agent:
    """
    Base Agent representing a point in state space: x_i(t) = (w_i(t), m_i(t), s_i(t)).
    - w_i(t): Real Wealth
    - m_i(t): Liquid Money
    - s_i(t): Trailing surplus-per-dollar conversion rate (internal memory)
    """
    def __init__(self, wealth: float, money: float, memory_s: float = 1.0):
        self.id = uuid.uuid4()
        self.wealth = wealth        # w_i(t): Real wealth
        self.money = money          # m_i(t): Liquid money held
        self.memory_s = memory_s    # s_i(t): Trailing surplus-per-dollar conversion rate

    def apply_decay(self, decay_amount: float):
        """Applies continuous wealth decay, bounded at zero."""
        self.wealth = max(0.0, self.wealth - decay_amount)

    def update_memory(self, price: float, lambda_decay: float = 0.1, epsilon: float = 1e-6):
        """
        Recursive Log-Space Exponential Moving Average memory update:
        ln(s') = (1 - lambda) * ln(s) - lambda * ln(price + eps)
        s' = (s ** (1 - lambda)) * ((price + eps) ** (-lambda))
        """
        safe_s = max(epsilon, self.memory_s)
        safe_p = max(epsilon, price)
        self.memory_s = (safe_s ** (1.0 - lambda_decay)) * (safe_p ** (-lambda_decay))


class Household(Agent):
    """Household agent with propensity to consume."""
    pass


class Corporation(Agent):
    """Corporate agent with production capacity."""
    def __init__(self, wealth: float, money: float, memory_s: float = 1.0, capital_ratio: float = 0.5):
        super().__init__(wealth, money, memory_s)
        self.capital_ratio = capital_ratio


class Government(Agent):
    """Government agent capable of taxation and money distribution."""
    pass


class CreditInstitution(Agent):
    """Bank/Credit agent capable of credit creation (modifying the M(t) supply)."""
    def __init__(self, wealth: float, money: float, memory_s: float = 1.0, reserve_ratio: float = 0.1):
        super().__init__(wealth, money, memory_s)
        self.reserve_ratio = reserve_ratio