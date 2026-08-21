import matplotlib.pyplot as plt
import numpy as np
from typing import List
from .metrics import MacroMetrics
from .agents import Agent

def plot_macro_dynamics(history: List[MacroMetrics], save_path: str = None):
    """Plots the macroscopic indicators over simulation steps."""
    steps = range(len(history))
    real_wealth = [h.total_real_wealth for h in history]
    wealth = [h.total_wealth for h in history]
    money = [h.total_money for h in history]
    surplus = [h.aggregate_surplus for h in history]
    decay = [h.aggregate_decay for h in history]
    velocity = [h.velocity for h in history]
    price_level = [h.price_level for h in history]
    nspr = [h.nspr for h in history]
    wealth_growth = [w - wealth[0] for w in wealth]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    ax[0, 0].plot(steps, wealth, label='Nominal Wealth $W(t)$', color='blue', linestyle='-', linewidth=2, alpha=0.5)
    ax[0, 0].plot(steps, real_wealth, label='Real Wealth $W(t)/P(t)$', color='blue', linestyle='-', linewidth=2.5)
    ax[0, 0].set_title('Wealth Dynamics')
    ax[0, 0].grid(True, alpha=0.5)
    ax[0, 0].tick_params(labelbottom=False, labelleft=False)
    ax[0, 0].legend(loc='upper left')

    # Plot Money Supply & Velocity
    ax[0, 1].plot(steps, price_level, label='Price Level $P(t)$', color='crimson', linestyle='-', linewidth=2)
    ax[0, 1].set_title('Monetary Dynamics')
    ax[0, 1].set_ylabel('Price Level', color='crimson')
    ax[0, 1].tick_params(labelbottom=False, labelleft=False)
    ax[0, 1].grid(True, alpha=0.5)
    ax[0, 1].legend(loc='upper left')

    ax_01_twin = ax[0, 1].twinx()
    ax_01_twin.plot(steps, velocity, label='Velocity $V(t)$', color='purple', linestyle='--', linewidth=2.5, alpha=0.8)
    ax_01_twin.set_ylabel('Velocity', color='purple')
    ax_01_twin.tick_params(labelright=False, labelleft=False)
    ax_01_twin.legend(loc='upper right')

    ax[1, 0].plot(steps, surplus, label='Surplus $\Phi(t)$', color='orange', linestyle='-', linewidth=2)
    ax[1, 0].plot(steps, decay, label='Decay $D(t)$', color='red', linestyle='-.', linewidth=2)
    ax[1, 0].set_title('Metabolic Balance ($\Phi$ vs $D$)')
    ax[1, 0].grid(True, alpha=0.5)
    ax[1, 0].tick_params(labelbottom=False, labelleft=False)
    ax[1, 0].legend()

    # Plot Net Accumulated Wealth Growth on primary y-axis
    ax[1, 1].plot(steps, wealth_growth, label='Net Wealth Growth', color='dodgerblue', linestyle='-', linewidth=2)
    ax[1, 1].set_title('Net Wealth Growth & NSPR')
    ax[1, 1].set_ylabel('Net Wealth Growth ($\Delta W$)', color='dodgerblue')
    ax[1, 1].tick_params(labelbottom=False, labelleft=False)
    ax[1, 1].grid(True, alpha=0.5)

    # Plot NSPR on secondary y-axis
    ax_11_twin = ax[1, 1].twinx()
    ax_11_twin.plot(steps, nspr, label='NSPR', color='teal', linestyle=':', linewidth=2.5)
    ax_11_twin.set_ylabel('NSPR (Agent Fraction)', color='teal')
    ax_11_twin.tick_params(axis='y', labelcolor='teal')
    ax_11_twin.set_ylim(0, 1)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig) # Explicitly close the figure after saving

def plot_wealth_distribution(agents: List[Agent], title="Wealth Distribution $f(w, m, t)$", save_path: str = None):
    wealths = [a.wealth for a in agents]
    # Filter out potential non-finite values for robustness
    clean_wealths = [w for w in wealths if w is not None and -1e10 < w < 1e10]
    plt.figure(figsize=(8, 5))
    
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
        plt.close(plt.gcf()) # Explicitly close the current figure

def plot_wealth_evolution(snapshots: dict, title="Wealth Distribution Evolution", save_path: str = None):
    fig = plt.figure(figsize=(10, 6)) # Capture the figure object

    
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
        plt.close(fig) # Explicitly close the figure after saving