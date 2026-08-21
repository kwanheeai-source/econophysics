from dataclasses import dataclass
from typing import List
import numpy as np
from .agents import Agent

@dataclass
class MacroMetrics:
    """
    Aggregates macroscopic observables. Stock metrics are instantaneous, while
    flow metrics (surplus, decay, velocity) are averaged over a window.
    """
    total_wealth: float       # W(t)
    total_money: float        # M(t)
    aggregate_surplus: float  # Averaged Phi(t)
    aggregate_decay: float    # Averaged D(t)
    velocity: float           # V(t) = Delta M_trans(t) / M(t) - Monetary turnover
    price_level: float        # P(t) = Emergent average unit transaction price
    nspr: float               # Net Surplus Participation Rate

    @staticmethod
    def compute(agents: List[Agent], avg_surplus: float, avg_decay: float, nspr: float, avg_money_exchanged: float, avg_price_level: float):
        total_wealth = sum(a.wealth for a in agents)
        total_money = sum(a.money for a in agents)
        
        # Monetary Velocity V(t) = Delta M_trans(t) / M(t)
        velocity = avg_money_exchanged / total_money if total_money > 0 else 0.0
        
        # Emergent Price Level P(t) is the direct average of transaction prices
        price_level = avg_price_level if not np.isnan(avg_price_level) else 0.0
        
        return MacroMetrics(
            total_wealth=total_wealth,
            total_money=total_money,
            aggregate_surplus=avg_surplus,
            aggregate_decay=avg_decay,
            velocity=velocity,
            price_level=price_level,
            nspr=nspr
        )