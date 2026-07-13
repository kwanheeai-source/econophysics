from dataclasses import dataclass
from typing import List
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
    velocity: float           # V(t) = Averaged Phi(t) / M(t)
    price_level: float        # P(t) = Money Exchanged / Surplus Generated
    nspr: float               # Net Surplus Participation Rate

    @staticmethod
    def compute(agents: List[Agent], avg_surplus: float, avg_decay: float, nspr: float, avg_money_exchanged: float):
        total_wealth = sum(a.wealth for a in agents)
        total_money = sum(a.money for a in agents)
        
        # Velocity V(t) = Phi(t) / M(t)
        velocity = avg_surplus / total_money if total_money > 0 else 0.0
        
        # Price Level P(t) = Money Exchanged / Surplus
        # This is the inverse of the purchasing power of money in terms of surplus.
        price_level = avg_money_exchanged / avg_surplus if avg_surplus > 0 else 0.0
        
        return MacroMetrics(
            total_wealth=total_wealth,
            total_money=total_money,
            aggregate_surplus=avg_surplus,
            aggregate_decay=avg_decay,
            velocity=velocity,
            price_level=price_level,
            nspr=nspr
        )