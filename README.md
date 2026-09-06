# Econophysics Simulation: A Non-Conservative Kinetic Framework (v2.0 Credit Dynamics)

This repository contains a modular, GitHub-ready simulation program written in Python, based on the research series **"A Non-Conservative Kinetic Framework for Econophysics"** by Kwanhee Lee.

## Theoretical Foundation

This codebase simulates economic dynamics where wealth, money, and credit co-evolve through asymmetric pairwise collisions and banking operations:

- **4D Microscopic State Space:** Agents exist in a continuous balance-sheet coordinate space:
  $$\mathbf{x}_i(t) = \big( w_i(t), \, m_i(t), \, l_i(t), \, s_i(t) \big) \in \mathbb{R}_{\ge0} \times \mathbb{R} \times \mathbb{R}_{\ge0} \times \mathbb{R}_{>0}$$
  - $w_i(t) \ge 0$: Real Wealth Stock (erodes via non-linear decay $\delta(w)$).
  - $m_i(t) \in \mathbb{R}$: Liquid Ledger Money (accommodates positive deposits and overdrafts).
  - $l_i(t) \ge 0$: Nominal Liabilities (outstanding debt claims).
  - $s_i(t) > 0$: Trailing subjective price memory (conversion expectation).

- **Macroscopic Banking Sector:** The centralized banking sector aggregates individual balance sheets:
  $$\mathbf{X}_B(t) = \big( A_B(t), \, L_B(t), \, R(t), \, \Theta(R) \big) \in \mathbb{R}_{\ge0}^4$$
  - $A_B(t) = \sum_i l_i(t)$: Aggregate Bank Assets (loans extended).
  - $L_B(t) = \sum_{m_i > 0} m_i(t)$: Aggregate Bank Liabilities (deposits held).
  - $R(t) = \frac{L_B(t) - A_B(t)}{L_B(t) + \varepsilon}$: Systemic reserve/capital ratio.
  - $\Theta(R) = \max(0, R(t))$: Regulatory credit availability indicator.

- **Unified Credit & Deleveraging Kernel:**
  $$\Delta l_i = \mu \cdot \left( \phi(\mathbf{x}_i, \mathbf{x}_j) - \bar{\phi}_i(t) - r(t) \cdot l_i(t) \right) \cdot \frac{w_i(t)}{|m_i(t)| + l_i(t) + \varepsilon}$$
  - Directional sentiment switcher: $\Delta l_i > 0$ during surplus growth momentum; $\Delta l_i < 0$ during debt drag.
  - Boundary condition: $\Delta l_i \ge -l_i$ to ensure non-negative liabilities ($l_i \ge 0$).
  - Double-entry accounting ledger update: $m_i' = m_i + \Delta l_i$, $l_i' = l_i + \Delta l_i$.

- **Buyer-Anchored Kinked Dynamic Pricing:**
  $$p = \frac{1}{\bar{s}} \cdot \left( \frac{m_B + \varepsilon}{w_B + \phi + \varepsilon} \cdot \bar{s} \right)^{\alpha(R)}$$
  with downward nominal rigidity ($\alpha_{\text{up}} = 0.20, \, \alpha_{\text{down}} = 0.005$) and recursive log-EMA memory updates.

## Project Structure

```text
2026_econophysics/
├── econophysics/
│   ├── __init__.py          # Package initialization
│   ├── agents.py            # 4D Agent balance-sheet state (w, m, l, s) & log-EMA memory
│   ├── macro_agents.py      # Macroscopic Bank sector (A_B, L_B, R, Theta)
│   ├── metrics.py           # MacroMetrics (Real/Nominal series, P_tilde, Debt, Interest)
│   ├── primitives.py        # Primitives (DynamicPrice, ConstantDecay, ProportionalSurplus)
│   ├── scenarios.py         # Standardized credit scenario definitions
│   ├── simulation.py        # Kinetic Simulation Engine (Collisions, Credit Kernel, Decay)
│   └── visualization.py     # 5-panel macro layout with credit flows & KDE evolution
├── main.py                  # Simulation entry point
├── results/                 # Output directory for exported figures
└── requirements.txt         # Dependencies
```

## Simulation Scenarios

1. **Credit Cycle (No Interest — $r = 0.0, \, \mu = 0.10$):** Unconstrained endogenous credit creation driven purely by surplus growth momentum.
2. **Credit Cycle (With Moderate Policy Rate — $r = 0.001, \, \mu = 0.10$):** Fixed monetary interest rate drag moderating credit creation and debt accumulation while preserving systemic solvency.
3. **Credit Cycle (High Elasticity Boom-Bust — $r = 0.001, \, \mu = 0.30$):** High credit sensitivity demonstrating accelerated leverage during booms.
4. **Macroprudential Dynamic Interest Regulation:** Dynamic central bank Taylor rule:
   $$r(t) = r_0 + \kappa_\pi \cdot \max\left(0, \, \pi(t) - \pi^*\right)$$
   Active countercyclical monetary policy that automatically tightens interest drag during inflationary overshoots ($\pi > \pi^*$), driving localized voluntary deleveraging ($\Delta l_i < 0$) and stabilizing systemic debt.

## Version History

### v2.0.0 - Private Credit Dynamics, Centralized Banking, Macroprudential Policy & Decile Fragility
- **4D Balance-Sheet Manifold:** Expanded microstate space to $(w, m, l, s)$ allowing overdrafts and tracking nominal liabilities.
- **Unified Credit Kernel:** Implemented sign-faithful credit creation and voluntary deleveraging equation.
- **Macroscopic Bank Shadow Field:** Added centralized `Bank` tracking assets $A_B$, deposits $L_B$, and reserve ratio $R(t)$.
- **Dynamic Macroprudential Policy:** Integrated endogenous central bank Taylor rule responding to emergent price inflation $\pi(t)$.
- **Decile-Based Financial Fragility:** Added tracking of debt-to-wealth ratios across wealth deciles ($D_1 \dots D_{10}$), demonstrating how balance-sheet inequality drives natural credit saturation and economic vulnerability.
- **Visual Suite Export:** Automatically generates 5-panel macro dynamics, log-scale real/nominal distributions, and 3-panel decile leverage dynamics.

## Installation and Usage

1. **Set up environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run simulations:**
   ```bash
   python main.py
   ```

Figures will be saved in `results/`:
- `{scenario}_macro.png`: 5-panel macroeconomic dynamics (Wealth, Price, Velocity, Money, Debt, Rate, Surplus, Decay).
- `{scenario}_real_wealth.png`: Real wealth distribution evolution (Log Scale KDE).
- `{scenario}_nominal_wealth.png`: Nominal wealth distribution evolution (Log Scale KDE).
- `{scenario}_money_diagnostics.png`: 3-panel Money Circulation Diagnostics & Liquidity Trap Dynamics.

## Citation
> Lee, K. (2026). *A Non-Conservative Kinetic Framework for Econophysics: Endogenous Credit Dynamics and Banking*. Under Review