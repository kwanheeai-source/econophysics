from dataclasses import dataclass
from typing import List
import numpy as np
from .agents import Agent
from .macro_agents import Bank

@dataclass
class MacroMetrics:
    """
    Aggregates macroscopic observables. Stock metrics are instantaneous, while
    flow metrics (surplus, decay, velocity) are averaged over a window.
    """
    total_real_wealth: float  # W_real(t) = W(t) / P(t)
    total_wealth: float       # W(t)
    total_money: float        # M(t) - Net money (deposits - overdrafts)
    bank_assets: float        # A_B(t) - Bank assets (total loans)
    bank_liabilities: float   # L_B(t) - Bank liabilities (total deposits)
    aggregate_surplus: float  # Averaged Phi(t)
    aggregate_decay: float    # Averaged D(t)
    velocity: float           # V(t) = Averaged Money Exchanged / L_B(t)
    price_level: float        # P(t) = Emergent average transaction price
    nspr: float               # Net Surplus Participation Rate
    inflation: float          # pi(t) = Rate of change of price level

    @staticmethod
    def compute(agents: List[Agent], bank: Bank, avg_surplus: float, avg_decay: float, nspr: float, avg_money_exchanged: float, avg_price_level: float, inflation: float):
        total_wealth = sum(a.wealth for a in agents)
        total_money = sum(a.money for a in agents)
        
        # Velocity V(t) is the turnover of deposits
        # V(t) = Total Money Transferred / Total Deposits
        velocity = avg_money_exchanged / bank.liabilities if bank.liabilities > 0 else 0.0
        
        # Emergent Price Level P(t) is the direct average of transaction prices
        price_level = avg_price_level if not np.isnan(avg_price_level) else 0.0
        
        # Real Wealth is nominal wealth adjusted for the price level
        total_real_wealth = total_wealth / price_level if price_level > 0 else total_wealth

        return MacroMetrics(
            total_real_wealth=total_real_wealth,
            total_wealth=total_wealth,
            total_money=total_money,
            bank_assets=bank.assets,
            bank_liabilities=bank.liabilities,
            aggregate_surplus=avg_surplus,
            aggregate_decay=avg_decay,
            velocity=velocity,
            price_level=price_level,
            nspr=nspr,
            inflation=inflation
        )