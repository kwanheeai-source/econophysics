import matplotlib.pyplot as plt
import numpy as np
from typing import List
from .metrics import MacroMetrics
from .agents import Agent

def plot_macro_dynamics(history: List[MacroMetrics], save_path: str = None):
    """Plots macroscopic indicators in a 5-panel layout separating Real, Nominal, and Credit flows with twin-axes."""
    steps = range(len(history))
    real_wealth = [h.total_wealth for h in history]
    nom_wealth = [h.nominal_wealth for h in history]
    money = [h.total_money for h in history]
    liabilities = [h.total_liabilities for h in history]
    interest_rate = [h.interest_rate for h in history]
    real_surplus = [h.aggregate_surplus for h in history]
    nom_surplus = [h.nominal_surplus for h in history]
    real_decay = [h.aggregate_decay for h in history]
    nom_decay = [h.nominal_decay for h in history]
    velocity = [h.velocity for h in history]
    price_index = [h.price_index for h in history]
    nspr = [h.nspr for h in history]

    fig = plt.figure(figsize=(18, 10))

    # [0, 0] Wealth Dynamics (Twin Axis: Real on left, Nominal on right)
    ax1 = plt.subplot2grid((2, 6), (0, 0), colspan=2)
    l1 = ax1.plot(steps, real_wealth, label='Real Wealth $W_{\\mathrm{real}}$', color='blue', linestyle='-', linewidth=2.5)
    ax1.set_title('Wealth Dynamics (Real & Nominal)')
    ax1.set_ylabel('Real Wealth $W_{\\mathrm{real}}$', color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.tick_params(labelbottom=False)
    ax1.grid(True, alpha=0.4)

    ax1_twin = ax1.twinx()
    l2 = ax1_twin.plot(steps, nom_wealth, label='Nominal Wealth $W_{\\mathrm{nom}}$', color='royalblue', linestyle='--', linewidth=2, alpha=0.85)
    ax1_twin.set_ylabel('Nominal Wealth $W_{\\mathrm{nom}}$', color='royalblue')
    ax1_twin.tick_params(axis='y', labelcolor='royalblue')
    
    lines1 = l1 + l2
    ax1.legend(lines1, [l.get_label() for l in lines1], loc='upper left')

    # [0, 1] Monetary Dynamics: Price Index (left) & Velocity (right)
    ax2 = plt.subplot2grid((2, 6), (0, 2), colspan=2)
    l3 = ax2.plot(steps, price_index, label='Price Index $\\tilde{P}(t)$', color='crimson', linestyle='-', linewidth=2)
    ax2.axhline(1.0, color='gray', linestyle=':', alpha=0.6, label='Base Index ($1.0$)')
    ax2.set_title('Monetary Dynamics')
    ax2.set_ylabel('Price Index $\\tilde{P}(t) = P(t)/P(0)$', color='crimson')
    ax2.tick_params(axis='y', labelcolor='crimson')
    ax2.tick_params(labelbottom=False)
    ax2.grid(True, alpha=0.4)

    ax2_twin = ax2.twinx()
    l4 = ax2_twin.plot(steps, velocity, label='Velocity $V(t)$', color='purple', linestyle='--', linewidth=2.5, alpha=0.8)
    ax2_twin.set_ylabel('Monetary Velocity $V(t)$', color='purple')
    ax2_twin.tick_params(axis='y', labelcolor='purple')
    
    lines2 = l3 + l4
    ax2.legend(lines2, [l.get_label() for l in lines2], loc='upper left')

    # [0, 2] Credit & Interest Dynamics: Money & Debt (left) vs Interest Rate (right)
    ax3 = plt.subplot2grid((2, 6), (0, 4), colspan=2)
    l5 = ax3.plot(steps, money, label='Circulating Money $M(t)$', color='green', linestyle='-', linewidth=2)
    l6 = ax3.plot(steps, liabilities, label='Total Debt $L(t)$', color='red', linestyle='--', linewidth=2)
    ax3.set_title('Credit & Interest Policy Dynamics')
    ax3.set_ylabel('Nominal Balance', color='green')
    ax3.tick_params(axis='y', labelcolor='green')
    ax3.tick_params(labelbottom=False)
    ax3.grid(True, alpha=0.4)

    ax3_twin = ax3.twinx()
    l7 = ax3_twin.plot(steps, interest_rate, label='Interest Rate $r(t)$', color='darkorange', linestyle='-.', linewidth=2)
    ax3_twin.set_ylabel('Interest Rate $r(t)$', color='darkorange')
    ax3_twin.tick_params(axis='y', labelcolor='darkorange')

    lines3 = l5 + l6 + l7
    ax3.legend(lines3, [l.get_label() for l in lines3], loc='upper left')

    # [1, 0] Real Metabolic Balance (Phi_real vs D_real)
    ax4 = plt.subplot2grid((2, 6), (1, 0), colspan=3)
    ax4.plot(steps, real_surplus, label='Real Surplus $\\Phi_{\\mathrm{real}}(t)$', color='orange', linestyle='-', linewidth=2.5)
    ax4.plot(steps, real_decay, label='Real Decay $D_{\\mathrm{real}}(t)$', color='red', linestyle='-.', linewidth=2.5)
    ax4.set_title('Real Metabolic Balance ($\Phi_{\\mathrm{real}}$ vs $D_{\\mathrm{real}}$)')
    ax4.set_ylabel('Real Rate (Goods / step)')
    ax4.set_xlabel('Simulation Step ($t$)')
    ax4.grid(True, alpha=0.4)
    ax4.legend(loc='upper right')

    # [1, 1] Nominal Metabolic Balance (Phi_nom vs D_nom)
    ax5 = plt.subplot2grid((2, 6), (1, 3), colspan=3)
    ax5.plot(steps, nom_surplus, label='Nominal Surplus $\\Phi_{\\mathrm{nom}}(t)$', color='gold', linestyle='-', linewidth=2.5)
    ax5.plot(steps, nom_decay, label='Nominal Decay $D_{\\mathrm{nom}}(t)$', color='indianred', linestyle='-.', linewidth=2.5)
    ax5.set_title('Nominal Metabolic Balance ($\Phi_{\\mathrm{nom}}$ vs $D_{\\mathrm{nom}}$)')
    ax5.set_ylabel('Nominal Rate (USD / step)')
    ax5.set_xlabel('Simulation Step ($t$)')
    ax5.grid(True, alpha=0.4)
    ax5.legend(loc='upper right')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def plot_wealth_distribution(agents: List[Agent], title="Wealth Distribution $f(w, m, t)$", xlabel: str = 'Wealth ($w$)', save_path: str = None):
    fig = plt.figure(figsize=(8, 5))
    wealths = [a.wealth for a in agents]
    # Filter out potential non-finite values for robustness
    clean_wealths = [w for w in wealths if w is not None and -1e10 < w < 1e10]
    
    if clean_wealths:
        data_arr = np.asarray(clean_wealths)
        std = np.std(data_arr)
        n = len(data_arr)
        # Silverman's rule of thumb for bandwidth
        bw = 1.06 * std * n ** (-0.2) if std > 0 else 1e-3
        if bw == 0: bw = 1e-3
        
        d_min, d_max = data_arr.min(), data_arr.max()
        x_grid = np.linspace(d_min - 1, d_max + 1, 500) if d_min == d_max else np.linspace(d_min, d_max, 500)
        diff = x_grid[:, None] - data_arr[None, :]
        with np.errstate(under='ignore'):
            kde = np.exp(-0.5 * (diff / bw)**2).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))
        
        plt.plot(x_grid, kde, color='royalblue', linewidth=2)
        plt.fill_between(x_grid, kde, alpha=0.4, color='royalblue')
        
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Agent Density')
    plt.grid(True, alpha=0.5)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def plot_wealth_evolution(snapshots: dict, title="Wealth Distribution Evolution", xlabel: str = 'Wealth ($w$)', save_path: str = None, use_log_scale: bool = True):
    fig = plt.figure(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(snapshots)))
    linestyles = ['-', '--', '-.', ':'] * (len(snapshots) // 4 + 1)
    
    max_kdes = []

    for (step, wealths), color, ls in zip(sorted(snapshots.items()), colors, linestyles):
        # Filter out potential non-finite / non-positive values for log scale
        if use_log_scale:
            clean_wealths = [w for w in wealths if w is not None and 1e-4 < w < 1e12]
        else:
            clean_wealths = [w for w in wealths if w is not None and -1e10 < w < 1e10]
            
        if not clean_wealths:
            continue
            
        data_arr = np.asarray(clean_wealths)
        
        if use_log_scale:
            log_data = np.log10(data_arr)
            std = np.std(log_data)
            n = len(log_data)
            bw = 1.06 * std * n ** (-0.2) if std > 0 else 0.05
            if bw < 1e-3: bw = 0.05
            
            d_min, d_max = log_data.min(), log_data.max()
            x_log_grid = np.linspace(d_min - 0.2, d_max + 0.2, 500) if d_min != d_max else np.linspace(d_min - 1, d_max + 1, 500)
            diff = x_log_grid[:, None] - log_data[None, :]
            with np.errstate(under='ignore'):
                kde = np.exp(-0.5 * (diff / bw)**2).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))
            
            x_plot = 10 ** x_log_grid
        else:
            std = np.std(data_arr)
            n = len(data_arr)
            bw = 1.06 * std * n ** (-0.2) if std > 0 else 1e-3
            if bw == 0: bw = 1e-3
            
            d_min, d_max = data_arr.min(), data_arr.max()
            x_grid = np.linspace(d_min - 1, d_max + 1, 500) if d_min == d_max else np.linspace(d_min, d_max, 500)
            diff = x_grid[:, None] - data_arr[None, :]
            with np.errstate(under='ignore'):
                kde = np.exp(-0.5 * (diff / bw)**2).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))
            x_plot = x_grid
            
        max_kdes.append(np.max(kde))

        plt.plot(x_plot, kde, linewidth=2, linestyle=ls, label=f'Step {step}', color=color)
        plt.fill_between(x_plot, kde, alpha=0.1, color=color)
    
    if use_log_scale:
        plt.xscale('log')
        if not ('Log' in xlabel or 'log' in xlabel):
            xlabel = f'{xlabel} (Log Scale)'
            
    if len(max_kdes) > 1:
        sorted_peaks = sorted(max_kdes, reverse=True)
        if sorted_peaks[1] > 0:
            plt.ylim(0, sorted_peaks[1] * 1.15)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('Agent Density $P(w)$')
    plt.legend()
    plt.grid(True, which='both', alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_money_circulation_diagnostics(history: List[MacroMetrics], title_prefix: str = "", save_path: str = None):
    """
    Plots a focused 3-panel diagnostic suite explaining why circulating money peaks and declines:
    1. Gross Money Creation vs. Destruction Flows (The Inflection Crossover Point)
    2. Microscopic Driver Decomposition (Surplus Momentum vs. Debt Servicing Drag)
    3. Liquidity Trapping & Cash Distribution (Top 10% Cash Share vs. Cash-Starved Agent Ratio)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))
    steps = range(len(history))

    # --- Panel 1: Gross Money Creation vs Destruction Flows ---
    minted = [h.gross_credit_minted for h in history]
    destroyed = [h.gross_credit_destroyed for h in history]
    net_flow = [h.net_credit_flow for h in history]

    ax1.plot(steps, minted, label="Gross Money Minted (Credit Creation)", color='forestgreen', linewidth=2.2)
    ax1.plot(steps, destroyed, label="Gross Money Destroyed (Deleveraging)", color='crimson', linewidth=2.2, linestyle='--')
    ax1.plot(steps, net_flow, label="Net Money Flow $dM/dt$", color='black', linewidth=2, linestyle=':')
    ax1.axhline(0.0, color='gray', linestyle='-', alpha=0.4, linewidth=0.8)
    
    # Highlight the crossover point if present
    crossover_step = None
    for s in range(50, len(net_flow)):
        if net_flow[s] < 0:
            crossover_step = s
            break
    if crossover_step:
        ax1.axvline(crossover_step, color='purple', linestyle='-.', alpha=0.7, label=f"Contraction Point ($t={crossover_step}$)")

    ax1.set_title("Gross Money Flows: Minting vs. Destruction", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Simulation Step ($t$)")
    ax1.set_ylabel("Flow Rate (USD / step)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc='upper right')

    # --- Panel 2: Credit Driver Decomposition ---
    surplus_driver = [h.surplus_momentum_driver for h in history]
    debt_drag = [h.debt_drag_driver for h in history]
    total_driver = [s + d for s, d in zip(surplus_driver, debt_drag)]

    ax2.plot(steps, surplus_driver, label="Surplus Growth Momentum $\\sum \\mu(\\phi - \\bar{\\phi})$", color='royalblue', linewidth=2.2)
    ax2.plot(steps, debt_drag, label="Debt Servicing Drag $\\sum -\\mu(r \\cdot l_i)$", color='indianred', linewidth=2.2, linestyle='--')
    ax2.plot(steps, total_driver, label="Net Credit Driver", color='darkviolet', linewidth=2, linestyle=':')
    ax2.axhline(0.0, color='gray', linestyle='-', alpha=0.4, linewidth=0.8)

    ax2.set_title("Credit Driver Decomposition", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Simulation Step ($t$)")
    ax2.set_ylabel("Driver Intensity (Normalized)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc='upper right')

    # --- Panel 3: Liquidity Trapping & Cash Concentration ---
    top10_cash = [h.top_10_money_share * 100 for h in history]
    bot50_cash = [h.bottom_50_money_share * 100 for h in history]
    cash_constrained = [h.cash_constrained_ratio * 100 for h in history]

    l1 = ax3.plot(steps, top10_cash, label="Top 10% Cash Share (%)", color='navy', linewidth=2.5)
    l2 = ax3.plot(steps, bot50_cash, label="Bottom 50% Cash Share (%)", color='firebrick', linewidth=2.2, linestyle='--')
    ax3.set_ylabel("Cash Share of Systemic Total (%)", color='navy')
    ax3.tick_params(axis='y', labelcolor='navy')
    ax3.set_ylim(0, 100)

    ax3_twin = ax3.twinx()
    l3 = ax3_twin.plot(steps, cash_constrained, label="Cash-Starved Buyers (%)", color='goldenrod', linewidth=2.2, linestyle='-.')
    ax3_twin.set_ylabel("Cash-Constrained Ratio (%)", color='goldenrod')
    ax3_twin.tick_params(axis='y', labelcolor='goldenrod')
    ax3_twin.set_ylim(0, 100)

    lines = l1 + l2 + l3
    ax3.legend(lines, [l.get_label() for l in lines], loc='center right')
    ax3.set_title("Liquidity Trapping & Cash Starvation", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Simulation Step ($t$)")
    ax3.grid(True, alpha=0.4)

    if title_prefix:
        fig.suptitle(f"{title_prefix}: Money Circulation Diagnostics & Liquidity Trap Dynamics", fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_welfare_and_solvency_diagnostics(history: List[MacroMetrics], title_prefix: str = "", save_path: str = None):
    """
    Plots a focused 3-panel diagnostic suite on welfare, solvency, and macroscopic thermodynamic stability:
    1. Banking Solvency & Default Contagion (Bank Capital Cushion Ratio vs. Default Purges)
    2. Dual Inequality Dynamics (Wealth Gini vs. Cash Gini)
    3. The Fiscal Heat Pump & Kinetic Welfare Multiplier (Tax Extracted / Recycled vs. Multiplier K_welfare)
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 5.5))
    steps = range(len(history))

    # --- Panel 1: Banking Solvency & Default Contagion ---
    capital_cushion = [h.bank_capital_cushion for h in history]
    cum_defaults = [h.cumulative_defaults for h in history]
    cum_debt_purged = [h.cumulative_debt_purged for h in history]

    l1 = ax1.plot(steps, capital_cushion, label="Bank Capital Cushion $\\kappa_{\\mathrm{bank}}(t)$", color='navy', linewidth=2.5)
    l1_ref = ax1.axhline(0.08, color='crimson', linestyle=':', linewidth=1.8, label="Regulatory Floor ($\\kappa = 0.08$)")
    ax1.set_ylabel("Capital Ratio $(A_B - L_B)/A_B$", color='navy')
    ax1.tick_params(axis='y', labelcolor='navy')
    ax1.set_ylim(-0.05, 1.05)

    ax1_twin = ax1.twinx()
    l2 = ax1_twin.plot(steps, cum_defaults, label="Cumulative Defaults", color='firebrick', linewidth=2.0, linestyle='--')
    l3 = ax1_twin.plot(steps, cum_debt_purged, label="Cumulative Debt Purged ($)", color='darkorange', linewidth=1.8, linestyle='-.')
    ax1_twin.set_ylabel("Defaults / Purged Debt ($)", color='firebrick')
    ax1_twin.tick_params(axis='y', labelcolor='firebrick')

    lines1 = l1 + [l1_ref] + l2 + l3
    ax1.legend(lines1, [l.get_label() for l in lines1], loc='center right', fontsize=9)
    ax1.set_title("Banking Solvency & Default Purge", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Simulation Step ($t$)")
    ax1.grid(True, alpha=0.4)

    # --- Panel 2: Dual Inequality Dynamics (Wealth Gini vs Cash Gini) ---
    gini_w = [h.gini_wealth for h in history]
    gini_m = [h.gini_cash for h in history]

    ax2.plot(steps, gini_w, label="Wealth Gini $G_{\\mathrm{wealth}}$ (Physical Assets)", color='royalblue', linewidth=2.5)
    ax2.plot(steps, gini_m, label="Cash Gini $G_{\\mathrm{cash}}$ (Circulating Medium)", color='crimson', linewidth=2.5, linestyle='--')
    ax2.set_ylabel("Gini Index $G \\in [0, 1]$")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_title("Dual Inequality Dynamics", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Simulation Step ($t$)")
    ax2.grid(True, alpha=0.4)
    ax2.legend(loc='upper right', fontsize=9.5)

    # --- Panel 3: Fiscal Heat Pump & Welfare Multiplier ---
    tax_rev = [h.welfare_tax_revenue for h in history]
    welfare_recycled = [h.welfare_recycled for h in history]
    multiplier = [h.welfare_multiplier for h in history]

    l4 = ax3.plot(steps, tax_rev, label="Gross Tax Collected $T_{\\mathrm{rev}}(t)$", color='teal', linewidth=2.2)
    l5 = ax3.plot(steps, welfare_recycled, label="Net Recycled Liquidity $\\eta T_{\\mathrm{rev}}$", color='forestgreen', linewidth=2.2, linestyle='--')
    ax3.set_ylabel("Fiscal Flow Rate (USD / step)", color='teal')
    ax3.tick_params(axis='y', labelcolor='teal')

    ax3_twin = ax3.twinx()
    l6 = ax3_twin.plot(steps, multiplier, label="Kinetic Welfare Multiplier $\\mathcal{K}_{\\mathrm{welfare}}$", color='darkmagenta', linewidth=2.0, linestyle='-.')
    ax3_twin.set_ylabel("Multiplier $\\mathcal{K}_{\\mathrm{welfare}}$", color='darkmagenta')
    ax3_twin.tick_params(axis='y', labelcolor='darkmagenta')

    lines3 = l4 + l5 + l6
    ax3.legend(lines3, [l.get_label() for l in lines3], loc='center right', fontsize=9)
    ax3.set_title("Fiscal Heat Pump & Welfare Multiplier", fontsize=12, fontweight='bold')
    ax3.set_xlabel("Simulation Step ($t$)")
    ax3.grid(True, alpha=0.4)

    if title_prefix:
        fig.suptitle(f"{title_prefix}: Welfare & Solvency Diagnostics", fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()