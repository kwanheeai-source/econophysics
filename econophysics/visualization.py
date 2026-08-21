import matplotlib.pyplot as plt
import numpy as np
from typing import List
from .metrics import MacroMetrics
from .agents import Agent

def plot_macro_dynamics(history: List[MacroMetrics], save_path: str = None):
    """Plots the macroscopic indicators over simulation steps with Real and Nominal series."""
    steps = range(len(history))
    real_wealth = [h.total_wealth for h in history]
    nom_wealth = [h.nominal_wealth for h in history]
    money = [h.total_money for h in history]
    real_surplus = [h.aggregate_surplus for h in history]
    nom_surplus = [h.nominal_surplus for h in history]
    real_decay = [h.aggregate_decay for h in history]
    nom_decay = [h.nominal_decay for h in history]
    velocity = [h.velocity for h in history]
    price_index = [h.price_index for h in history]
    nspr = [h.nspr for h in history]
    real_wealth_growth = [w - real_wealth[0] for w in real_wealth]
    nom_wealth_growth = [nw - nom_wealth[0] for nw in nom_wealth]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    # [0, 0] Real vs Nominal Wealth Dynamics
    ax[0, 0].plot(steps, real_wealth, label='Real Wealth $W_{\\mathrm{real}}(t)$', color='blue', linestyle='-', linewidth=2.5)
    ax[0, 0].plot(steps, nom_wealth, label='Nominal Wealth $W_{\\mathrm{nom}}(t)$', color='cornflowerblue', linestyle='--', linewidth=2, alpha=0.85)
    ax[0, 0].set_title('Wealth Dynamics (Real vs. Nominal)')
    ax[0, 0].grid(True, alpha=0.5)
    ax[0, 0].tick_params(labelbottom=False, labelleft=False)
    ax[0, 0].legend(loc='upper left')

    # [0, 1] Monetary Dynamics: Price Index & Velocity
    ax[0, 1].plot(steps, price_index, label='Price Index $\\tilde{P}(t) = P(t)/P(0)$', color='crimson', linestyle='-', linewidth=2)
    ax[0, 1].axhline(1.0, color='gray', linestyle=':', alpha=0.6, label='Base Index ($1.0$)')
    ax[0, 1].set_title('Monetary Dynamics')
    ax[0, 1].set_ylabel('Price Index $\\tilde{P}(t)$', color='crimson')
    ax[0, 1].tick_params(labelbottom=False, labelleft=False)
    ax[0, 1].grid(True, alpha=0.5)
    ax[0, 1].legend(loc='upper left')

    ax_01_twin = ax[0, 1].twinx()
    ax_01_twin.plot(steps, velocity, label='Velocity $V(t)$', color='purple', linestyle='--', linewidth=2.5, alpha=0.8)
    ax_01_twin.set_ylabel('Velocity $V(t)$', color='purple')
    ax_01_twin.tick_params(labelright=False, labelleft=False)
    ax_01_twin.legend(loc='upper right')

    # [1, 0] Metabolic Balance (Phi vs D in Real and Nominal terms)
    ax[1, 0].plot(steps, real_surplus, label='Real Surplus $\\Phi_{\\mathrm{real}}(t)$', color='orange', linestyle='-', linewidth=2.5)
    ax[1, 0].plot(steps, real_decay, label='Real Decay $D_{\\mathrm{real}}(t)$', color='red', linestyle='-', linewidth=2.5)
    ax[1, 0].plot(steps, nom_surplus, label='Nominal Surplus $\\Phi_{\\mathrm{nom}}(t)$', color='gold', linestyle='--', linewidth=1.8, alpha=0.8)
    ax[1, 0].plot(steps, nom_decay, label='Nominal Decay $D_{\\mathrm{nom}}(t)$', color='indianred', linestyle='--', linewidth=1.8, alpha=0.8)
    ax[1, 0].set_title('Metabolic Balance (Real & Nominal $\\Phi$ vs $D$)')
    ax[1, 0].grid(True, alpha=0.5)
    ax[1, 0].tick_params(labelbottom=False, labelleft=False)
    ax[1, 0].legend(loc='best', fontsize=9)

    # [1, 1] Net Wealth Growth & NSPR
    ax[1, 1].plot(steps, real_wealth_growth, label='Real Growth $\\Delta W_{\\mathrm{real}}$', color='dodgerblue', linestyle='-', linewidth=2.5)
    ax[1, 1].plot(steps, nom_wealth_growth, label='Nominal Growth $\\Delta W_{\\mathrm{nom}}$', color='lightskyblue', linestyle='--', linewidth=2, alpha=0.85)
    ax[1, 1].set_title('Net Wealth Growth & NSPR')
    ax[1, 1].set_ylabel('Net Wealth Growth', color='dodgerblue')
    ax[1, 1].tick_params(labelbottom=False, labelleft=False)
    ax[1, 1].grid(True, alpha=0.5)
    ax[1, 1].legend(loc='upper left')

    ax_11_twin = ax[1, 1].twinx()
    ax_11_twin.plot(steps, nspr, label='NSPR', color='teal', linestyle=':', linewidth=2.5)
    ax_11_twin.set_ylabel('NSPR (Participation Rate)', color='teal')
    ax_11_twin.tick_params(axis='y', labelcolor='teal')
    ax_11_twin.set_ylim(0, 1)
    ax_11_twin.legend(loc='upper right')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def plot_wealth_distribution(agents: List[Agent], title="Wealth Distribution $f(w, m, t)$", save_path: str = None):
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
    plt.xlabel('Wealth ($w$)')
    plt.ylabel('Agent Density')
    plt.grid(True, alpha=0.5)
    plt.tick_params(labelbottom=False, labelleft=False)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def plot_wealth_evolution(snapshots: dict, title="Wealth Distribution Evolution", save_path: str = None):
    fig = plt.figure(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(snapshots)))
    linestyles = ['-', '--', '-.', ':'] * (len(snapshots) // 4 + 1)
    
    max_kdes = []

    for (step, wealths), color, ls in zip(sorted(snapshots.items()), colors, linestyles):
        # Filter out potential non-finite values for robustness
        clean_wealths = [w for w in wealths if w is not None and -1e10 < w < 1e10]
        if not clean_wealths:
            continue
            
        data_arr = np.asarray(clean_wealths)
        std = np.std(data_arr)
        n = len(data_arr)
        bw = 1.06 * std * n ** (-0.2) if std > 0 else 1e-3
        if bw == 0: bw = 1e-3
        
        d_min, d_max = data_arr.min(), data_arr.max()
        x_grid = np.linspace(d_min - 1, d_max + 1, 500) if d_min == d_max else np.linspace(d_min, d_max, 500)
        diff = x_grid[:, None] - data_arr[None, :]
        with np.errstate(under='ignore'):
            kde = np.exp(-0.5 * (diff / bw)**2).sum(axis=1) / (n * bw * np.sqrt(2 * np.pi))
            
        max_kdes.append(np.max(kde))

        plt.plot(x_grid, kde, linewidth=2, linestyle=ls, label=f'Step {step}', color=color)
        plt.fill_between(x_grid, kde, alpha=0.1, color=color)
    
    if len(max_kdes) > 1:
        sorted_peaks = sorted(max_kdes, reverse=True)
        plt.ylim(0, sorted_peaks[1] * 1.1)

    plt.title(title)
    plt.xlabel('Wealth ($w$)')
    plt.ylabel('Agent Density')
    plt.legend()
    plt.grid(True, alpha=0.5)
    plt.tick_params(labelbottom=False, labelleft=False)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()