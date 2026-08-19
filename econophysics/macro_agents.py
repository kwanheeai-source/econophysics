from typing import List
from .agents import Agent

class Bank:
    """
    A macroscopic agent that represents the centralized banking sector.
    
    Its state is a "shadow field" derived from the aggregation of all
    microscopic agent balance sheets. It does not have its own w or m,
    but tracks the system-wide credit aggregates.
    """
    def __init__(self):
        self.assets: float = 0.0      # A_B(t): Sum of all agent liabilities (loans)
        self.liabilities: float = 0.0 # L_B(t): Sum of all agent deposits (money > 0)

    def update_balance_sheet(self, agents: List[Agent]):
        """
        Recalculates the bank's balance sheet by aggregating from all agents.
        This is called at the end of each simulation step.
        """
        self.assets = sum(a.liabilities for a in agents)
        self.liabilities = sum(a.money for a in agents if a.money > 0)