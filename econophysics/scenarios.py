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
    flow_window_size: int = 50, 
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
    surplus_fn = ProportionalSurplus(rate=0.01560)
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
    flow_window_size: int = 50, 
    policy_window_size: int = 30,
    credit_elasticity: float = 0.75, 
    base_interest_rate: float = 0.0002,
    inflation_target: float = 0.005,
    inflation_reaction_kappa: float = 0.75,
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
    surplus_fn = ProportionalSurplus(rate=0.01560)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)
    bank = Bank()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size,
        policy_window_size=policy_window_size,
        bank=bank,
        credit_elasticity=credit_elasticity,
        base_interest_rate=base_interest_rate,
        inflation_target=inflation_target,
        inflation_reaction_kappa=inflation_reaction_kappa
    )


def macroprudential_with_defaults_scenario(
    n_agents: int = 10000, 
    flow_window_size: int = 50, 
    policy_window_size: int = 30,
    credit_elasticity: float = 0.75, 
    base_interest_rate: float = 0.0002,
    inflation_target: float = 0.005,
    inflation_reaction_kappa: float = 0.75,
    bank_capital_ratio_min: float = 0.08, # kappa: minimum regulatory capital cushion
    loss_given_default: float = 0.50,     # lambda: collateral liquidation haircut
    alpha_up: float = 0.50,
    alpha_down: float = 0.005,
    lambda_decay: float = 0.05
) -> KineticSimulation:
    """
    Configures a simulation with Macroprudential Dynamic Regulation, Microscopic Defaults, and Bank Capital Limits:
    - Central bank Taylor rule: r(t) = r_0 + kappa_pi * max(0, pi(t) - pi*)
    - Bank Capital Cushion Limit: (A_B - L_B) / A_B >= kappa (freezes new credit when breached)
    - Microscopic Default Operator: l_i > m_i + w_i triggers total financial purge x_i -> (0,0,0)
    - Double-entry bank ledger write-down: A_B' = A_B - l_i + (1 - lambda)*w_i, L_B' = L_B - max(0, m_i)
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=np.log(100.0), sigma=0.0), money=100.0, liabilities=0.0, memory_s=1.0, flow_window_size=flow_window_size)
        for _ in range(n_agents)
    ]

    decay_fn = ConstantDecay(c=0.015, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.01560)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)
    bank = Bank()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size,
        policy_window_size=policy_window_size,
        bank=bank,
        credit_elasticity=credit_elasticity,
        base_interest_rate=base_interest_rate,
        inflation_target=inflation_target,
        inflation_reaction_kappa=inflation_reaction_kappa,
        enable_defaults=True,
        loss_given_default=loss_given_default,
        bank_capital_ratio_min=bank_capital_ratio_min
    )


def macroprudential_with_welfare_scenario(
    n_agents: int = 10000, 
    flow_window_size: int = 50, 
    policy_window_size: int = 30,
    credit_elasticity: float = 0.75, 
    base_interest_rate: float = 0.0002,
    inflation_target: float = 0.005,
    inflation_reaction_kappa: float = 0.75,
    bank_capital_ratio_min: float = 0.08,
    loss_given_default: float = 0.50,
    tax_rate_welfare: float = 0.15,       # tau_w: 15.0% holding tax on excess stock
    wealth_tax_threshold: float = 150.0,  # w*: wealth exemption threshold
    money_tax_threshold: float = 150.0,   # m*: money exemption threshold
    recycling_efficiency: float = 0.85,   # eta: 85% reinjection efficiency
    welfare_beta: float = 1.0,            # beta: reverse-pro-rata curvature
    alpha_up: float = 0.50,
    alpha_down: float = 0.005,
    lambda_decay: float = 0.05
) -> KineticSimulation:
    """
    Configures a simulation with Macroprudential Dynamic Regulation, Defaults, and the Welfare Heat Pump:
    - Central bank Taylor rule: r(t) = r_0 + kappa_pi * max(0, pi(t) - pi*)
    - Bank Capital Cushion Limit: (A_B - L_B) / A_B >= kappa
    - Microscopic Default Operator: l_i > m_i + w_i triggers reset x_i -> (0,0,0)
    - Welfare Heat Pump: Extracts tau_w on excess stock above (m*, w*), reinjects eta*T_rev
      via reverse-pro-rata weights q_i = (m_i + w_i + eps)^(-beta)
    """
    agents = [
        Household(wealth=np.random.lognormal(mean=np.log(100.0), sigma=0.0), money=100.0, liabilities=0.0, memory_s=1.0, flow_window_size=flow_window_size)
        for _ in range(n_agents)
    ]

    decay_fn = ConstantDecay(c=0.015, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.01560)
    price_fn = DynamicPrice(alpha_up=alpha_up, alpha_down=alpha_down, lambda_decay=lambda_decay)
    bank = Bank()

    return KineticSimulation(
        agents=agents,
        surplus_fn=surplus_fn,
        price_fn=price_fn,
        decay_fn=decay_fn,
        flow_window_size=flow_window_size,
        policy_window_size=policy_window_size,
        bank=bank,
        credit_elasticity=credit_elasticity,
        base_interest_rate=base_interest_rate,
        inflation_target=inflation_target,
        inflation_reaction_kappa=inflation_reaction_kappa,
        enable_defaults=True,
        loss_given_default=loss_given_default,
        bank_capital_ratio_min=bank_capital_ratio_min,
        enable_welfare=True,
        tax_rate_welfare=tax_rate_welfare,
        wealth_tax_threshold=wealth_tax_threshold,
        money_tax_threshold=money_tax_threshold,
        recycling_efficiency=recycling_efficiency,
        welfare_beta=welfare_beta
    )