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

    print("\n--- Running Baseline Simulation (Laminar Flow) ---")
    baseline_sim = scenarios.baseline_scenario(n_agents=N_AGENTS, flow_window_size=FLOW_WINDOW)
    run_and_visualize("baseline", lambda: baseline_sim, steps=STEPS)
    
    print("\n--- Running Contrasting Simulation (Inequality) ---")
    contrast_sim = scenarios.contrasting_scenario(n_agents=N_AGENTS, flow_window_size=FLOW_WINDOW)
    run_and_visualize("contrast", lambda: contrast_sim, steps=STEPS)
    
    print("\n--- Running Dynamic Price Baseline Simulation ---")
    dp_baseline_sim = scenarios.dynamic_price_baseline_scenario(n_agents=N_AGENTS, flow_window_size=FLOW_WINDOW)
    run_and_visualize("dynamic_price_baseline", lambda: dp_baseline_sim, steps=STEPS)

    print("\n--- Running Dynamic Price Contrasting Simulation ---")
    dp_contrast_sim = scenarios.dynamic_price_contrasting_scenario(n_agents=N_AGENTS, flow_window_size=FLOW_WINDOW)
    run_and_visualize("dynamic_price_contrast", lambda: dp_contrast_sim, steps=STEPS)

if __name__ == "__main__":
    main()