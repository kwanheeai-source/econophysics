import numpy as np
from typing import List

from .agents import Agent, Household
from .macro_agents import Bank
from .primitives import (
    ConstantDecay, ProportionalSurplus, DynamicPrice
)
from .simulation import KineticSimulation


def credit_cycle_scenario(
    n_agents: int = 10000, 
    flow_window_size: int = 100, 
    credit_elasticity: float = 0.5, 
    base_interest_rate: float = 0.0,
    inflation_target: float = 0.02,
    inflation_reaction_kappa: float = 0.0,
    alpha_up: float = 0.50,
    alpha_down: float = 0.005,
    lambda_decay: float = 0.05
) -> KineticSimulation:
    """
    Configures a simulation with dynamic credit creation to study debt cycles.

    This scenario features:
    - Symmetrical surplus generation (`ProportionalSurplus`)
    - Buyer-anchored dynamic pricing with downward rigidity (`DynamicPrice`)
    - Macroscopic banking sector tracking aggregate credit
    - Microscopic credit creation / deleveraging kernel
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=np.log(100.0), sigma=0.0), money=100.0, liabilities=0.0, memory_s=1.0, flow_window_size=flow_window_size)
        for _ in range(n_agents)
    ]

    # Primitives for baseline credit economy
    decay_fn = ConstantDecay(c=0.015, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.0160)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)

    # Macroscopic banking sector
    bank = Bank()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size,
        bank=bank,
        credit_elasticity=credit_elasticity,
        base_interest_rate=base_interest_rate,
        inflation_target=inflation_target,
        inflation_reaction_kappa=inflation_reaction_kappa
    )


def macroprudential_policy_scenario(
    n_agents: int = 10000, 
    flow_window_size: int = 10, 
    credit_elasticity: float = 0.5, 
    base_interest_rate: float = 0.0005,
    inflation_target: float = 0.0002,
    inflation_reaction_kappa: float = 0.50,
    alpha_up: float = 0.50,
    alpha_down: float = 0.005,
    lambda_decay: float = 0.05
) -> KineticSimulation:
    """
    Configures a simulation with dynamic central bank Taylor-rule interest regulation:
    r(t) = r_0 + kappa_pi * max(0, pi(t) - pi*)
    
    This scenario features:
    - Endogenous credit expansion / deleveraging
    - Central bank interest rate feedback to stabilize inflation and credit velocity
    - Macroscopic bank balance sheet tracking
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=np.log(100.0), sigma=0.0), money=100.0, liabilities=0.0, memory_s=1.0, flow_window_size=flow_window_size)
        for _ in range(n_agents)
    ]

    decay_fn = ConstantDecay(c=0.015, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.0160)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)
    bank = Bank()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size,
        bank=bank,
        credit_elasticity=credit_elasticity,
        base_interest_rate=base_interest_rate,
        inflation_target=inflation_target,
        inflation_reaction_kappa=inflation_reaction_kappa
    )