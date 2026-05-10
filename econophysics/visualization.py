import matplotlib.pyplot as plt
from typing import List
from .metrics import MacroMetrics
from .agents import Agent

def plot_macro_dynamics(history: List[MacroMetrics], save_path: str = None):
    """Plots the macroscopic indicators over simulation steps."""
    steps = range(len(history))
    wealth = [h.total_wealth for h in history]
    money = [h.total_money for h in history]
    surplus = [h.aggregate_surplus for h in history]
    decay = [h.aggregate_decay for h in history]
    velocity = [h.velocity for h in history]
    nspr = [h.nspr for h in history]

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    ax[0, 0].plot(steps, wealth, label='Total Wealth $W(t)$', color='blue')
    ax[0, 0].set_title('Wealth Dynamics')
    ax[0, 0].grid(True, alpha=0.5)
    ax[0, 0].legend()

    ax[0, 1].plot(steps, money, label='Money Supply $M(t)$', color='green')
    ax[0, 1].set_title('Conservation of Money')
    ax[0, 1].grid(True, alpha=0.5)
    ax[0, 1].legend()

    ax[1, 0].plot(steps, surplus, label='Surplus $\Phi(t)$', color='orange')
    ax[1, 0].plot(steps, decay, label='Decay $D(t)$', color='red')
    ax[1, 0].set_title('Metabolic Balance ($\Phi$ vs $D$)')
    ax[1, 0].grid(True, alpha=0.5)
    ax[1, 0].legend()

    # Plot Velocity on primary y-axis
    ax[1, 1].plot(steps, velocity, label='Velocity $V(t)$', color='purple', alpha=0.8)
    ax[1, 1].set_title('Velocity & Participation Rate')
    ax[1, 1].set_ylabel('Velocity', color='purple')
    ax[1, 1].tick_params(axis='y', labelcolor='purple')
    ax[1, 1].grid(True, alpha=0.5)

    # Plot NSPR on secondary y-axis
    ax2 = ax[1, 1].twinx()
    ax2.plot(steps, nspr, label='NSPR', color='teal', linestyle='--')
    ax2.set_ylabel('NSPR (Agent Fraction)', color='teal')
    ax2.tick_params(axis='y', labelcolor='teal')
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_wealth_distribution(agents: List[Agent], title="Wealth Distribution $f(w, m, t)$", save_path: str = None):
    wealths = [a.wealth for a in agents]
    # Filter out potential non-finite values for robustness
    wealths = [w for w in wealths if w is not None and -1e10 < w < 1e10]
    plt.figure(figsize=(8, 5))
    plt.hist(wealths, bins=50, alpha=0.75, color='royalblue', edgecolor='black')
    plt.title(title)
    plt.xlabel('Wealth ($w$)')
    plt.ylabel('Agent Density')
    plt.grid(True, alpha=0.5)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_wealth_evolution(snapshots: dict, title="Wealth Distribution Evolution", save_path: str = None):
    plt.figure(figsize=(10, 6))
    
    data = []
    labels = []
    
    for step, wealths in sorted(snapshots.items()):
        # Filter out potential non-finite values for robustness
        clean_wealths = [w for w in wealths if w is not None and -1e10 < w < 1e10]
        data.append(clean_wealths)
        labels.append(f'Step {step}')
        
    # Passing all data at once to plt.hist ensures they share the exact same bins
    plt.hist(data, bins=50, alpha=0.8, histtype='step', linewidth=2, label=labels)
    
    plt.title(title)
    plt.xlabel('Wealth ($w$)')
    plt.ylabel('Agent Density')
    plt.legend()
    plt.grid(True, alpha=0.5)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()