from dataclasses import dataclass
from typing import List
from .agents import Agent

@dataclass
class MacroMetrics:
    """Aggregates macroscopic observables as defined in the paper."""
    total_wealth: float       # W(t)
    total_money: float        # M(t)
    aggregate_surplus: float  # Phi(t)
    aggregate_decay: float    # D(t)
    velocity: float           # V(t) = Phi(t) / M(t)
    nspr: float               # Net Surplus Participation Rate

    @staticmethod
    def compute(agents: List[Agent], step_surplus: float, step_decay: float, nspr: float):
        total_wealth = sum(a.wealth for a in agents)
        total_money = sum(a.money for a in agents)
        
        # Velocity V(t) = Phi(t) / M(t)
        velocity = step_surplus / total_money if total_money > 0 else 0.0
        
        return MacroMetrics(
            total_wealth=total_wealth,
            total_money=total_money,
            aggregate_surplus=step_surplus,
            aggregate_decay=step_decay,
            velocity=velocity,
            nspr=nspr
        )