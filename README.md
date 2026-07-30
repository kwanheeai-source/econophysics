# Econophysics Simulation: A Non-Conservative Kinetic Framework

This repository contains a modular, GitHub-ready simulation program written in Python, based on the paper **"A Non-Conservative Kinetic Framework for Econophysics"** by Kwanhee Lee.

## Theoretical Foundation
This codebase simulates economic dynamics where wealth and money evolve through asymmetric interactions. Rather than relying on traditional equilibrium models, this framework treats the economy as a non-conservative kinetic exchange process:

- **State Space:** Agents exist in a 2D state space defined by real wealth ($w$) and liquid money ($m$).
- **Surplus Creation:** Agents engage in pairwise transactions under a hard liquidity constraint to generate mutual surplus ($\phi$).
- **Dissipative Decay:** Real wealth continually erodes through a decay function ($\delta$), reflecting depreciation and consumption.
- **Metabolic Balance:** Macroeconomic outcomes—such as stable laminar flow, cyclic booms/busts, or inequality bifurcations—emerge dynamically from the balance between realized surplus flow and decay.

By treating the economic system as an open, dissipative process, institutional and policy interventions can be modeled as structural transformations of interaction rules.

## Project Structure

The codebase is heavily object-oriented and modular, designed to allow researchers to easily swap out mathematical primitives (collision kernels, decay logic, etc.) without rebuilding the simulation engine.

```text
2026_econophysics/
├── econophysics/
│   ├── __init__.py          # Makes 'econophysics' a Python package
│   ├── agents.py            # Agent classes (Household, Corporation, etc.)
│   ├── metrics.py           # MacroMetrics (W, M, Phi, D, Velocity, NSPR, Price Level)
│   ├── primitives.py        # Abstract Base Classes & implementations for rules (Surplus, Decay, Price)
│   ├── scenarios.py         # Simulation scenario definitions (baseline, contrast, etc.)
│   ├── simulation.py        # Core Kinetic Simulation Engine
│   └── visualization.py     # Matplotlib plotting logic
├── main.py                  # Entry point to run scenarios
├── results/                 # Output directory for saved graphs
└── requirements.txt         # Dependencies
```

## Simulation Scenarios

The `main.py` script runs four core scenarios defined in `econophysics/scenarios.py`:

1.  **Baseline (Constant Price):** Agents interact with symmetric surplus and constant decay, using a fixed price of 1.0. Results in stable, laminar macro-dynamics.
2.  **Contrasting (Constant Price):** Wealthier agents decay less and capture more surplus, leading to wealth divergence under a fixed price.
3.  **Dynamic Price Baseline:** The baseline setup using the new endogenous `DynamicPrice` function. Exhibits a U-shaped price curve, demonstrating a self-stabilizing price-velocity mechanism.
4.  **Dynamic Price Contrasting:** The inequality setup using the `DynamicPrice` function. Produces emergent stagflation (falling velocity with rising prices) due to wealth concentration.

## Version History & Fixes

### v1.3.0 - Endogenous Price Dynamics & Emergent Phenomena
- **Dynamic Price Primitive:** Introduced a `DynamicPrice` function where the transaction price emerges endogenously from agent states and the generated surplus: `p ~ ((m_i * φ) / w_j)^α`. This replaces the artificial fixed-price mechanism and creates a tight feedback loop between real economic activity and monetary values.
- **New Scenarios:** Added `dynamic_price_baseline_scenario` and `dynamic_price_contrasting_scenario` to test and isolate the new price dynamics.

### v1.2.0 - Robust Metrics and Scenario Refactoring
- **Robust Flow Metrics:** Implemented a moving average window for calculating flow-based statistics ($\Phi(t)$, $D(t)$, and money exchanged). This smooths out single-step noise and provides a clearer signal of the system's underlying dynamics.
- **New Price Level Metric:** Added a `price_level` metric, calculated as the ratio of money exchanged to surplus generated over the moving window. This provides an emergent measure of the "cost" of creating real value in the simulation.
- **Codebase Hardening:** Added a safeguard to the `AsymmetricWealthSurplus` primitive to prevent negative surplus splits, ensuring model stability under high asymmetry.

### v1.1.0 - Advanced Macro Observables & Graphing
- **Net Surplus Participation Rate (NSPR):** Added NSPR tracking to calculate the "unemployment" equivalent (the fraction of agents whose expected surplus exceeds decay). 
- **Wealth Evolution Snapshots:** Transitioned from plotting static final distributions to plotting step-histogram evolution (e.g., Step 250, 500, 750, 1000) using overlaid step plots to visualize the flow of wealth distributions over time.
- **Automated PNG Export:** Configured the visualization engine to automatically save high-resolution graphs to the `results/` folder for use in papers and presentations.
- **Simulation Engine Hooks:** Introduced `pre_step_hooks` in the core engine to cleanly apply systemic interventions (like wealth-to-money swaps or taxes) at each timestep without bloating the core SDE.
- **Environment Fixes:** Restructured the repository into a proper Python package (`econophysics/`) to resolve relative import paths and `ModuleNotFoundError` issues.

### v1.0.0 - Initial Kinetic Engine
- Established the core architectural separation of `Agent`, `Primitives`, and `KineticSimulation`.
- Implemented the Fokker-Planck/Boltzmann inspired collision operator $C[f]$ and decay operator $D[f]$.
- Created the `MacroMetrics` aggregator to measure $W(t)$, $M(t)$, $\Phi(t)$, and $V(t)$.

## Installation and Usage

1. **Set up your environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install requirements:**
   ```bash
   python -m pip install -r requirements.txt
   ```

3. **Run the simulations:**
   ```bash
   python main.py
   ```
   
Graphs will be displayed on screen during the run and automatically saved in the newly generated `results/` directory.

## Extending the Model

To test new economic theories, extend the abstract classes in `econophysics/primitives.py`:
- Subclass `SurplusFunction` to change how value is created.
- Subclass `DecayFunction` to alter how wealth dissipates.
- Subclass `MatchingKernel` to change the probability of agent interactions (e.g., network clustering or geography).

## Citation
If you use this codebase, please cite:
> Lee, K. (2026). *A Non-Conservative Kinetic Framework for Econophysics*. Physica A. Under Review