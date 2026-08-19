import os
from econophysics import scenarios
from econophysics.visualization import plot_macro_dynamics, plot_wealth_evolution


# --- Simulation Scenarios ---

def run_and_visualize(scenario_name: str, scenario_fn: callable, steps: int):
    """Runs a given scenario and saves the visualizations."""
    sim = scenario_fn()
    
    print(f"Running simulation for {steps} steps...")
    sim.run(steps=steps)

    # Visualize
    plot_macro_dynamics(sim.history, save_path=f"results/{scenario_name}_macro.png")
    plot_wealth_evolution(
        sim.wealth_snapshots, 
        title=f"{scenario_name.replace('_', ' ').title()}: Wealth Distribution Evolution", 
        save_path=f"results/{scenario_name}_wealth.png"
    )

def main():
    """
    Main entry point to run all defined simulation scenarios.
    """
    if not os.path.exists("results"):
        os.makedirs("results")

    N_AGENTS = 10000
    STEPS = 2000
    FLOW_WINDOW = 100
    CREDIT_ELASTICITY = 0.1 # mu parameter
    INTEREST_RATE = 0.001 # A constant 0.1% interest rate per step

    # --- Scenario 1: Credit Cycle without Interest Rate ---
    print("\n--- Running Credit Cycle Simulation (No Interest) ---")
    scenario_fn_no_interest = lambda: scenarios.credit_cycle_scenario(
        n_agents=N_AGENTS, 
        flow_window_size=FLOW_WINDOW, 
        credit_elasticity=CREDIT_ELASTICITY,
        interest_rate=0.0
    )
    run_and_visualize("credit_cycle_no_interest", scenario_fn_no_interest, steps=STEPS)

    # --- Scenario 2: Credit Cycle with Interest Rate ---
    print("\n--- Running Credit Cycle Simulation (With Interest) ---")
    scenario_fn_with_interest = lambda: scenarios.credit_cycle_scenario(
        n_agents=N_AGENTS,
        flow_window_size=FLOW_WINDOW,
        credit_elasticity=CREDIT_ELASTICITY,
        interest_rate=INTEREST_RATE
    )
    run_and_visualize("credit_cycle_with_interest", scenario_fn_with_interest, steps=STEPS)

if __name__ == "__main__":
    main()