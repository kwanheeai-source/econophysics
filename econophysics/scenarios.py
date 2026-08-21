import numpy as np
from typing import List

from .agents import Agent, Household
from .macro_agents import Bank
from .primitives import (
    ConstantDecay, ProportionalSurplus, DynamicPrice
)
from .simulation import KineticSimulation


def credit_cycle_scenario(n_agents: int = 10000, flow_window_size: int = 100, credit_elasticity: float = 0.1, base_interest_rate: float = 0.0) -> KineticSimulation:
    """
    Configures a simulation with dynamic credit creation to study debt cycles.

    This scenario features:
    - Symmetrical surplus generation (`ProportionalSurplus`)
    - Endogenous, dynamic pricing (`DynamicPrice`)
    - A banking sector that creates credit based on surplus growth momentum.
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.0), money=100.0, flow_window_size=flow_window_size)
        for _ in range(n_agents) # Pass window size to each agent
    ]

    # Primitives for a baseline credit economy
    decay_fn = ConstantDecay(c=0.01, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.02)
    price_fn = DynamicPrice(p0=1.0, alpha=1.0)

    # Instantiate the macroscopic banking sector
    bank = Bank()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size,
        bank=bank,
        credit_elasticity=credit_elasticity,
        base_interest_rate=base_interest_rate
    )