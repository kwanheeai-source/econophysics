from typing import List
from .agents import Agent

class Bank:
    """
    A macroscopic agent representing the centralized banking sector:
    
        X_B(t) = [ A_B(t), L_B(t), R(t), Theta(R) ]^T in R_{\ge 0}^4
        
    - A_B(t): Aggregate Bank Assets (sum of all agent credit liabilities / loans)
    - L_B(t): Aggregate Bank Liabilities (sum of all positive deposits m_i > 0)
    - R(t): Systemic Net Reserve / Capital Ratio = (L_B - A_B) / (L_B + eps)
    - Theta(R): Regulatory Capital Adequacy / Credit Gating Indicator = max(0.0, R)
    """
    def __init__(self, epsilon: float = 1e-6):
        self.assets: float = 0.0          # A_B(t): Loans extended
        self.liabilities: float = 0.0     # L_B(t): Deposits held (m > 0)
        self.reserve_ratio: float = 1.0   # R(t): Systemic liquidity / reserve buffer
        self.theta: float = 1.0           # Theta(R): Credit availability factor
        self.epsilon: float = epsilon

    def update_balance_sheet(self, agents: List[Agent]):
        """
        Recalculates the bank's balance sheet by aggregating moments from all agents.
        Called at the end of each simulation step.
        """
        self.assets = sum(getattr(a, 'liabilities', 0.0) for a in agents)
        self.liabilities = sum(a.money for a in agents if a.money > 0)
        
        # Calculate systemic reserve/capital ratio R(t) and regulatory indicator Theta(R)
        self.reserve_ratio = (self.liabilities - self.assets) / (self.liabilities + self.epsilon)
        self.theta = max(0.0, self.reserve_ratio)