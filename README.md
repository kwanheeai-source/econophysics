# Non-Equilibrium Kinetic Theory of Monetary Exchange: An Open Dissipative Framework

This repository contains the official, modular Python simulation codebase accompanying the preprint **"Non-Equilibrium Kinetic Theory of Monetary Exchange: An Open Dissipative Framework"** by Kwanhee Lee (Korea University).

## Theoretical Foundation
This codebase simulates economic dynamics where wealth and money evolve through asymmetric interactions. Rather than relying on traditional equilibrium models, this framework treats the economy as a non-conservative kinetic exchange process:

- **State Space:** Agents exist in a continuous state space defined by real wealth ($w$), liquid money ($m$), and subjective price memory ($s$).
- **Surplus Creation:** Agents engage in pairwise transactions under a hard liquidity constraint ($m_B \ge p \cdot \phi$) to generate mutual surplus ($\phi$).
- **Dissipative Decay:** Real wealth continually erodes through a decay function ($\delta$), reflecting depreciation and consumption.
- **Metabolic Balance:** Macroeconomic outcomes—such as stable laminar flow, cyclic booms/busts, or inequality bifurcations—emerge dynamically from the balance between realized surplus flow and decay.
- **Endogenous Pricing & Downward Rigidity:** The unit exchange rate $p$ emerges from buyer purchasing power relative to real capacity, anchored by recursive log-memory with downward nominal rigidity.

By treating the economic system as an open, dissipative process, institutional and policy interventions can be modeled as structural transformations of interaction rules.

## Project Structure

The codebase is heavily object-oriented and modular, designed to allow researchers to easily swap out mathematical primitives (collision kernels, decay logic, etc.) without rebuilding the simulation engine.

```text
2026_econophysics/
├── econophysics/
│   ├── __init__.py          # Package initialization
│   ├── agents.py            # Agent state (w, m, s) and recursive log-memory update
│   ├── metrics.py           # MacroMetrics (Real & Nominal W, Phi, D, Velocity, NSPR, Price Index)
│   ├── primitives.py        # Mathematical primitives (DynamicPrice with kinked rigidity, Decay, Surplus)
│   ├── scenarios.py         # Standardized simulation scenario definitions
│   ├── simulation.py        # Core Kinetic Simulation Engine (random matching, decay, aggregation)
│   └── visualization.py     # 5-panel macro dynamics & real/nominal wealth distribution KDEs
├── main.py                  # Entry point to execute scenarios
├── results/                 # Output directory for exported high-res figures
└── requirements.txt         # Dependencies
```

## Simulation Scenarios

The `main.py` script executes four standardized scenarios defined in `econophysics/scenarios.py`:

1. **Baseline (Constant Price):** Agents interact with symmetric surplus and constant decay ($c = 0.015, \gamma = 1.0$) under fixed price $p = 1.0$, settling into a stationary laminar flow.
2. **Contrasting (Constant Price):** Wealthier agents experience sub-linear decay ($\gamma = 0.7$) and capture surplus bonuses, demonstrating wealth divergence and rising Gini inequality.
3. **Dynamic Price Baseline:** Baseline setup with the endogenous `DynamicPrice` primitive, showing self-stabilizing price-velocity co-evolution.
4. **Dynamic Price Contrasting:** Inequality setup with `DynamicPrice`, demonstrating how wealth concentration activates the liquidity valve and interacts with downward nominal rigidity.

## Mathematical Formulation: Dynamic Pricing with Downward Rigidity

### 1. Instantaneous Pricing Kernel
The unit price $p$ per unit of realized surplus $\phi$ is determined by the buyer's liquidity intensity relative to real asset capacity:
$$p = \frac{1}{\bar{s}} \cdot \left( \frac{m_B + \varepsilon}{w_B + \phi + \varepsilon} \cdot \bar{s} \right)^{\alpha(R)}$$
where:
- $\bar{s} = \sqrt{s_B s_S} = \exp\left(\frac{1}{2}(\ln s_B + \ln s_S)\right)$ is the geometric bilateral price anchor.
- $R \equiv \frac{m_B + \varepsilon}{w_B + \phi + \varepsilon} \cdot \bar{s}$ is the normalized buyer purchasing power ratio.
- $\alpha(R)$ is the **kinked price elasticity**, formalizing downward nominal price rigidity:
  $$\alpha(R) = \begin{cases} \alpha_{\text{up}} = 0.20 & \text{if } R \ge 1 \quad \text{(Upward flexible)} \\ \alpha_{\text{down}} = 0.005 & \text{if } R < 1 \quad \text{(Downward rigid)} \end{cases}$$

### 2. Recursive Log-Memory Update
Following each transaction, agents update their internal memory $s$ in log-space via geometric Exponential Moving Average (EMA):
$$\ln s' = (1 - \lambda) \ln s - \lambda \ln(p + \varepsilon) \iff s' = s^{1 - \lambda} \cdot (p + \varepsilon)^{-\lambda}$$
Operating in log-space eliminates Jensen's inequality convexity bias ($\mathbb{E}[1/p] > 1/\mathbb{E}[p]$), ensuring scale-invariant neutrality.

### 3. Endogenous Price Index and Nominal Aggregates
Macroeconomic physical observables are mapped into nominal series via the endogenous price index $\tilde{P}(t) = P(t) / P(0)$:
- **Nominal Wealth:** $W_{\text{nom}}(t) = W_{\text{real}}(t) \cdot \tilde{P}(t)$
- **Nominal Surplus:** $\Phi_{\text{nom}}(t) = \Phi_{\text{real}}(t) \cdot \tilde{P}(t)$
- **Nominal Decay:** $D_{\text{nom}}(t) = D_{\text{real}}(t) \cdot \tilde{P}(t)$

## Version History & Fixes

### v1.3.0 - Endogenous Price Dynamics & Asymmetric Downward Rigidity
- **Buyer-Anchored Kinked Pricing Kernel:** Anchored pricing to buyer purchasing power ($w_B$) with kinked elasticity ($\alpha_{\text{up}} = 0.20, \alpha_{\text{down}} = 0.005$) to model downward nominal price rigidity.
- **Geometric Log-Memory EMA:** Implemented log-space recursive memory updates on $s_i(t)$ with geometric bilateral anchor $\bar{s} = \sqrt{s_B s_S}$, preventing artificial deflationary drift.
- **Real vs. Nominal Observables:** Disentangled real physical output from nominal monetary values using the volume-weighted price deflator $\tilde{P}(t)$.
- **5-Panel Macro Visualization:** Rebuilt `plot_macro_dynamics` into a 5-panel layout with Real/Nominal twin axes and dedicated real/nominal wealth distribution plots.

### v1.2.0 - Robust Metrics and Moving Window Flow Smoothing
- **Flow Metrics:** Implemented moving average windows for $\Phi(t)$, $D(t)$, and transaction flows.
- **Price Level Metric:** Added direct transaction-weighted aggregate price level tracking $P(t) = \Delta M_{\text{trans}} / \Phi_{\text{real}}$.

### v1.1.0 - Advanced Macro Observables & Graphing
- **Net Surplus Participation Rate (NSPR):** Added NSPR tracking to calculate the economic participation fraction ($\phi_i > \delta_i$).
- **Wealth Evolution Snapshots:** Multi-step KDE density tracking across time.

### v1.0.0 - Initial Kinetic Engine
- Established core architectural separation of `Agent`, `Primitives`, and `KineticSimulation`.
- Non-conservative Fokker-Planck/Boltzmann collision operator $C[f]$ and dissipative decay operator $D[f]$.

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
   
Figures will be automatically exported to the `results/` directory:
- `{scenario}_macro.png`: 5-panel macroeconomic dynamics.
- `{scenario}_real_wealth.png`: Evolution of real wealth distributions.
- `{scenario}_nominal_wealth.png`: Evolution of nominal wealth distributions.

## Citation
If you use this codebase or framework, please cite:
> Lee, K. (2026). *Non-Equilibrium Kinetic Theory of Monetary Exchange: An Open Dissipative Framework*. Preprint.