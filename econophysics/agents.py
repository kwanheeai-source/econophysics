import uuid
from collections import deque

class Agent:
    """
    Base Agent representing a point in the 3D state space: x_i(t) = (w_i(t), m_i(t), l_i(t)).
    """
    def __init__(self, wealth: float, money: float, liabilities: float = 0.0, flow_window_size: int = 100):
        self.id = uuid.uuid4()
        self.wealth = wealth        # w_i(t): Real Wealth Stock
        self.money = money          # m_i(t): Liquid Ledger Money (can be negative)
        self.liabilities = liabilities  # l_i(t): Nominal Liabilities
        self.surplus_history = deque(maxlen=flow_window_size) # For agent-specific moving average surplus

    def apply_decay(self, decay_amount: float):
        """Applies continuous wealth decay, bounded at zero."""
        self.wealth = max(0.0, self.wealth - decay_amount)


class Household(Agent):
    """Household agent with propensity to consume."""
    pass


class Corporation(Agent):
    """Corporate agent with production capacity."""
    def __init__(self, wealth: float, money: float, liabilities: float = 0.0, flow_window_size: int = 100, capital_ratio: float = 0.5):
        super().__init__(wealth, money, liabilities, flow_window_size)
        self.capital_ratio = capital_ratio


class Government(Agent):
    """Government agent capable of taxation and money distribution."""
    pass


class CreditInstitution(Agent):
    """Bank/Credit agent capable of credit creation (modifying the M(t) supply)."""
    def __init__(self, wealth: float, money: float, liabilities: float = 0.0, flow_window_size: int = 100, reserve_ratio: float = 0.1):
        super().__init__(wealth, money, liabilities, flow_window_size)
        self.reserve_ratio = reserve_ratio