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

The `main.py` script now acts as a simple runner that imports and executes scenarios defined in `econophysics/scenarios.py`. This modular structure allows for cleaner and more organized experiment management.

Currently, two core scenarios are implemented:
1. **Baseline Simulation (Laminar Flow):** Agents are uniformly subjected to constant decay and symmetric surplus generation. This results in stable, sustained macro-dynamics.
2. **Contrasting Simulation (Inequality):** Wealthier agents decay less proportionally and capture asymmetric amounts of transaction surplus. This model utilizes a `wealth_for_money_swap` pre-step hook to represent pawning assets when illiquid, leading to distinct inequality bifurcations over time.

## Version History & Fixes

### v1.2.0 - Robust Metrics and Scenarios
- **Scenario Refactoring:** Migrated simulation definitions from `main.py` into a modular `econophysics/scenarios.py` file. This cleans up the main execution script and makes it easier to add, manage, and compare different experimental setups.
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