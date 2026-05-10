import numpy as np
import os
from typing import List
from econophysics.agents import Agent, Household
from econophysics.primitives import (ConstantDecay, ProportionalSurplus, ConstantPrice, 
                                     WealthDependentDecay, AsymmetricWealthSurplus)
from econophysics.simulation import KineticSimulation
from econophysics.visualization import plot_macro_dynamics, plot_wealth_evolution


# --- Hooks ---
def wealth_for_money_swap(agents: List[Agent], min_money=1.0, swap_rate=0.5):
    """
    Hook for agents to swap wealth for money if they are illiquid.
    This represents pawning assets, not trading with another agent.
    """
    for agent in agents:
        if agent.money < min_money and agent.wealth > 0:
            # Agent needs more money. Swap some wealth.
            amount_to_swap = min(agent.wealth, min_money * 5) # Swap up to 5x the min threshold
            money_gained = amount_to_swap * swap_rate # e.g., get 50 cents on the dollar
            
            agent.wealth -= amount_to_swap
            agent.money += money_gained

# --- Simulation Scenarios ---

def run_baseline_simulation():
    """A simple simulation designed to show a stable, non-diverging system."""
    print("\n--- Running Baseline Simulation (Laminar Flow) ---")
    # 1. Initialization
    N_AGENTS = 10000
    STEPS = 1000
    
    print(f"Initializing {N_AGENTS} agents with identical money...")
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.5), money=100.0)
        for _ in range(N_AGENTS)
    ]

    # 2. Primitives for Laminar Flow (Symmetric & Uniform)
    decay_fn = ConstantDecay(c=0.01, gamma=1.0)
    surplus_fn = ProportionalSurplus(rate=0.02) # Symmetric split is default
    price_fn = ConstantPrice()

    # 3. Setup and Run
    sim = KineticSimulation(
        agents=agents, 
        surplus_fn=surplus_fn,
        price_fn=price_fn, 
        decay_fn=decay_fn
    )
    
    print(f"Running simulation for {STEPS} steps...")
    sim.run(steps=STEPS)

    # 4. Visualize
    plot_macro_dynamics(sim.history, save_path="results/baseline_macro.png")
    plot_wealth_evolution(sim.wealth_snapshots, title="Baseline: Wealth Distribution Evolution", save_path="results/baseline_wealth.png")

def run_contrasting_simulation():
    """A simulation designed to show inequality and wealth divergence."""
    print("\n--- Running Contrasting Simulation (Inequality) ---")
    # 1. Initialization
    N_AGENTS = 10000
    STEPS = 1000
    
    print(f"Initializing {N_AGENTS} agents...")
    agents = [
        Household(wealth=np.random.lognormal(mean=2.0, sigma=0.5), money=100.0)
        for _ in range(N_AGENTS)
    ]

    # 2. Primitives for Inequality (Asymmetric & Wealth-Dependent)
    decay_fn = WealthDependentDecay(c=0.01, gamma=0.7) 
    surplus_fn = AsymmetricWealthSurplus(rate=0.04, asymmetry_factor=0.001)
    price_fn = ConstantPrice()

    # 3. Setup and Run with the wealth-for-money swap hook
    sim = KineticSimulation(
        agents=agents, 
        surplus_fn=surplus_fn,
        price_fn=price_fn, 
        decay_fn=decay_fn,
        pre_step_hooks=[wealth_for_money_swap]
    )
    
    print(f"Running simulation for {STEPS} steps...")
    sim.run(steps=STEPS)

    # 4. Visualize
    plot_macro_dynamics(sim.history, save_path="results/contrast_macro.png")
    plot_wealth_evolution(sim.wealth_snapshots, title="Contrast: Wealth Distribution Evolution", save_path="results/contrast_wealth.png")

def main():
    if not os.path.exists("results"):
        os.makedirs("results")
    run_baseline_simulation()
    run_contrasting_simulation()

if __name__ == "__main__":
    main()