import numpy as np
from typing import List

from .agents import Agent, Household
from .primitives import (
    ConstantDecay, ProportionalSurplus, ConstantPrice,
    WealthDependentDecay, AsymmetricWealthSurplus, DynamicPrice
)
from .simulation import KineticSimulation


def baseline_scenario(n_agents: int = 10000, flow_window_size: int = 100) -> KineticSimulation:
    """
    Configures a simulation for a stable, non-diverging system (Laminar Flow).
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.0), money=100.0)
        for _ in range(n_agents)
    ]

    # Primitives for Laminar Flow (Symmetric & Uniform)
    decay_fn = ConstantDecay(c=0.015, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.02)  # Symmetric split is default
    price_fn = ConstantPrice()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size
    )


def dynamic_price_baseline_scenario(n_agents: int = 10000, flow_window_size: int = 100, alpha_up: float = 0.20, alpha_down: float = 0.005, lambda_decay: float = 0.05) -> KineticSimulation:
    """
    Configures a baseline simulation using the endogenous DynamicPrice primitive with asymmetric downward rigidity.
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.0), money=100.0, memory_s=1.0)
        for _ in range(n_agents)
    ]

    # Primitives for Laminar Flow with Dynamic Pricing
    decay_fn = ConstantDecay(c=0.015, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.02)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size
    )


def dynamic_price_contrasting_scenario(n_agents: int = 10000, flow_window_size: int = 100, alpha_up: float = 0.20, alpha_down: float = 0.005, lambda_decay: float = 0.05) -> KineticSimulation:
    """
    Configures an inequality simulation using the endogenous DynamicPrice primitive with asymmetric downward rigidity.
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.0), money=100.0, memory_s=1.0)
        for _ in range(n_agents)
    ]

    # Primitives for Inequality with Dynamic Pricing
    decay_fn = WealthDependentDecay(c=0.015, gamma=0.7)
    surplus_fn = AsymmetricWealthSurplus(rate=0.02, asymmetry_factor=0.001)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size
    )


def contrasting_scenario(n_agents: int = 10000, flow_window_size: int = 100) -> KineticSimulation:
    """
    Configures a simulation designed to show inequality and wealth divergence.
    
    Returns a configured `KineticSimulation` instance.
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.0), money=100.0)
        for _ in range(n_agents)
    ]

    # Primitives for Inequality (Asymmetric & Wealth-Dependent)
    decay_fn = WealthDependentDecay(c=0.015, gamma=0.7)
    surplus_fn = AsymmetricWealthSurplus(rate=0.02, asymmetry_factor=0.001)
    price_fn = ConstantPrice()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size
    )