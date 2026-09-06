from typing import List
from .agents import Agent

class Bank:
    """
    A macroscopic agent representing the centralized banking sector:
    
        X_B(t) = [ A_B(t), L_B(t), R(t), Theta(R) ]^T in R_{\ge 0}^4
        
    - A_B(t): Aggregate Bank Assets (loans sum(l_i) + seized collateral assets)
    - L_B(t): Aggregate Bank Liabilities (deposits sum(m_i > 0))
    - Capital Cushion Ratio = (A_B - L_B) / A_B >= kappa
    - R(t): Systemic Net Reserve / Capital Ratio = (L_B - A_B) / (L_B + eps)
    - Theta(R): Regulatory Capital Adequacy / Credit Gating Indicator = max(0.0, R)
    """
    def __init__(self, epsilon: float = 1e-6):
        self.loans: float = 0.0           # Total active loans sum(l_i)
        self.collateral_assets: float = 0.0 # Seized real collateral from defaults (1 - lambda)*w
        self.assets: float = 0.0          # A_B(t): Total assets = loans + collateral
        self.liabilities: float = 0.0     # L_B(t): Deposits held (m > 0)
        self.capital_cushion_ratio: float = 1.0 # (A_B - L_B) / (A_B + eps)
        self.reserve_ratio: float = 1.0   # R(t): Systemic liquidity / reserve buffer
        self.theta: float = 1.0           # Theta(R): Credit availability factor
        self.epsilon: float = epsilon

    def update_balance_sheet(self, agents: List[Agent]):
        """
        Recalculates the bank's balance sheet by aggregating moments from all agents.
        Called at the end of each simulation step.
        """
        self.loans = sum(getattr(a, 'liabilities', 0.0) for a in agents)
        self.assets = self.loans + self.collateral_assets
        self.liabilities = sum(a.money for a in agents if a.money > 0)
        
        # Capital Cushion Ratio: (A_B - L_B) / (A_B + eps) >= kappa
        self.capital_cushion_ratio = (self.assets - self.liabilities) / (self.assets + self.epsilon) if self.assets > 0 else 1.0
        
        # Calculate systemic reserve/capital ratio R(t) and regulatory indicator Theta(R)
        self.reserve_ratio = (self.liabilities - self.assets) / (self.liabilities + self.epsilon)
        self.theta = max(0.0, self.reserve_ratio)