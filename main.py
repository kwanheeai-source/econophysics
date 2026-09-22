import os
from econophysics import scenarios
from econophysics.visualization import (
    plot_macro_dynamics, 
    plot_wealth_evolution,
    plot_money_circulation_diagnostics,
    plot_welfare_and_solvency_diagnostics
)


# --- Simulation Scenarios ---

def run_and_visualize(scenario_name: str, scenario_fn: callable, steps: int):
    """Runs a given scenario and saves the visualizations."""
    sim = scenario_fn()
    
    print(f"Running simulation for {steps} steps...")
    sim.run(steps=steps)

    # 1. 5-Panel Macro Dynamics
    plot_macro_dynamics(sim.history, save_path=f"results/{scenario_name}_macro.png")
    
    # 2. Real Wealth Evolution
    real_snapshots = getattr(sim, 'real_wealth_snapshots', sim.wealth_snapshots)
    plot_wealth_evolution(
        real_snapshots, 
        title=f"{scenario_name.replace('_', ' ').title()}: Real Wealth Distribution Evolution", 
        xlabel='Real Wealth ($w$)',
        save_path=f"results/{scenario_name}_real_wealth.png"
    )
    
    # 3. Nominal Wealth Evolution
    nominal_snapshots = getattr(sim, 'nominal_wealth_snapshots', sim.wealth_snapshots)
    plot_wealth_evolution(
        nominal_snapshots, 
        title=f"{scenario_name.replace('_', ' ').title()}: Nominal Wealth Distribution Evolution", 
        xlabel='Nominal Wealth ($w_{\\mathrm{nom}}$)',
        save_path=f"results/{scenario_name}_nominal_wealth.png"
    )

    # 4. Money Circulation Diagnostics & Liquidity Trap Dynamics
    plot_money_circulation_diagnostics(
        sim.history,
        title_prefix=scenario_name.replace('_', ' ').title(),
        save_path=f"results/{scenario_name}_money_diagnostics.png"
    )

    # 5. Welfare & Solvency Diagnostics
    plot_welfare_and_solvency_diagnostics(
        sim.history,
        title_prefix=scenario_name.replace('_', ' ').title(),
        save_path=f"results/{scenario_name}_welfare_diagnostics.png"
    )

def main():
    """
    Main entry point to run all defined simulation scenarios.
    """
    if not os.path.exists("results"):
        os.makedirs("results")

    N_AGENTS = 10000
    STEPS = 4000
    FLOW_WINDOW = 50
    CREDIT_ELASTICITY = 0.50 # Calibrated credit elasticity parameter mu
    HIGH_CREDIT_ELASTICITY = 1.00 # Higher elasticity to demonstrate boom-bust momentum
    INTEREST_RATE = 0.0002 # 0.02% per step (5% annual rate equivalent for 4000 steps)

    # --- Scenario 1: Credit Cycle without Interest Rate ---
    print("\n--- Running Credit Cycle Simulation (No Interest) ---")
    scenario_fn_no_interest = lambda: scenarios.credit_cycle_scenario(
        n_agents=N_AGENTS, 
        flow_window_size=FLOW_WINDOW, 
        credit_elasticity=CREDIT_ELASTICITY,
        base_interest_rate=0.00
    )
    run_and_visualize("credit_cycle_no_interest", scenario_fn_no_interest, steps=STEPS)

    # --- Scenario 2: Credit Cycle with Interest Rate ---
    print("\n--- Running Credit Cycle Simulation (With Interest) ---")
    scenario_fn_with_interest = lambda: scenarios.credit_cycle_scenario(
        n_agents=N_AGENTS,
        flow_window_size=FLOW_WINDOW,
        credit_elasticity=CREDIT_ELASTICITY,
        base_interest_rate=INTEREST_RATE
    )
    run_and_visualize("credit_cycle_with_interest", scenario_fn_with_interest, steps=STEPS)

    # --- Scenario 3: Credit Cycle with High Elasticity (Boom-Bust Momentum) ---
    print("\n--- Running Credit Cycle Simulation (High Elasticity) ---")
    scenario_fn_high_elasticity = lambda: scenarios.credit_cycle_scenario(
        n_agents=N_AGENTS,
        flow_window_size=FLOW_WINDOW,
        credit_elasticity=HIGH_CREDIT_ELASTICITY,
        base_interest_rate=INTEREST_RATE
    )
    run_and_visualize("credit_cycle_high_elasticity", scenario_fn_high_elasticity, steps=STEPS)

    # --- Scenario 4: Macroprudential Dynamic Interest Regulation ---
    print("\n--- Running Macroprudential Dynamic Interest Regulation Simulation ---")
    scenario_fn_macroprudential = lambda: scenarios.macroprudential_policy_scenario(
        n_agents=N_AGENTS,
        flow_window_size=FLOW_WINDOW,
        policy_window_size=30,
        credit_elasticity=0.75,
        base_interest_rate=INTEREST_RATE,
        inflation_target=0.005,
        inflation_reaction_kappa=0.75
    )
    run_and_visualize("macroprudential_policy", scenario_fn_macroprudential, steps=STEPS)

    # --- Scenario 5: Macroprudential Policy with Defaults & Bank Capital Limits ---
    print("\n--- Running Macroprudential Policy with Defaults & Bank Capital Limits ---")
    scenario_fn_defaults = lambda: scenarios.macroprudential_with_defaults_scenario(
        n_agents=N_AGENTS,
        flow_window_size=FLOW_WINDOW,
        policy_window_size=30,
        credit_elasticity=0.75,
        base_interest_rate=INTEREST_RATE,
        inflation_target=0.005,
        inflation_reaction_kappa=0.75,
        bank_capital_ratio_min=0.08,
        loss_given_default=0.50
    )
    run_and_visualize("macroprudential_with_defaults", scenario_fn_defaults, steps=STEPS)

    # --- Scenario 6: Macroprudential Policy with Defaults & Welfare Heat Pump ---
    print("\n--- Running Macroprudential Policy with Defaults & Welfare Heat Pump ---")
    scenario_fn_welfare = lambda: scenarios.macroprudential_with_welfare_scenario(
        n_agents=N_AGENTS,
        flow_window_size=FLOW_WINDOW,
        policy_window_size=30,
        credit_elasticity=0.75,
        base_interest_rate=INTEREST_RATE,
        inflation_target=0.005,
        inflation_reaction_kappa=0.75,
        bank_capital_ratio_min=0.08,
        loss_given_default=0.50,
        tax_rate_welfare=0.15,
        wealth_tax_threshold=150.0,
        money_tax_threshold=150.0,
        recycling_efficiency=0.85,
        welfare_beta=1.0
    )
    run_and_visualize("macroprudential_with_welfare", scenario_fn_welfare, steps=STEPS)


if __name__ == "__main__":
    main()