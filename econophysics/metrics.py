from dataclasses import dataclass
from typing import List
import numpy as np
from .agents import Agent
from .macro_agents import Bank

def compute_gini(arr: np.ndarray) -> float:
    """
    Computes the Gini coefficient of an array in O(N log N) time.
    Clips negative values to zero.
    """
    arr = np.asarray(arr, dtype=np.float64)
    arr = np.clip(arr, 0.0, None)
    n = len(arr)
    s = float(np.sum(arr))
    if s <= 0.0 or n <= 1:
        return 0.0
    sorted_arr = np.sort(arr)
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * sorted_arr) - (n + 1) * s) / (n * s))

@dataclass
class MacroMetrics:
    """
    Aggregates macroscopic observables for the 3D/4D credit economy.
    Stock metrics are instantaneous, while flow metrics (surplus, decay, velocity) are averaged over a window.
    """
    total_wealth: float       # W_real(t): Real physical wealth
    nominal_wealth: float     # W_nom(t) = W_real(t) * P_tilde(t)
    total_money: float        # M(t): Total circulating net liquidity
    total_liabilities: float  # L(t): Total nominal credit liabilities (loans)
    bank_assets: float        # A_B(t): Bank loans held
    bank_liabilities: float   # L_B(t): Bank deposits held
    aggregate_surplus: float  # Phi_real(t): Real physical surplus flow
    nominal_surplus: float    # Phi_nom(t) = Phi_real(t) * P_tilde(t)
    aggregate_decay: float    # D_real(t): Real wealth decay flow
    nominal_decay: float      # D_nom(t) = D_real(t) * P_tilde(t)
    velocity: float           # V(t) = Delta M_trans(t) / M(t)
    price_level: float        # P(t): Emergent average transaction price
    price_index: float        # P_tilde(t) = P(t) / P(0): Indexed price deflator
    nspr: float               # Net Surplus Participation Rate
    inflation: float          # pi(t): Rate of change of price level
    interest_rate: float      # r(t): Central bank policy interest rate
    gross_credit_minted: float        # Flow of new money minted via borrowing (USD / step)
    gross_credit_destroyed: float     # Flow of money destroyed via deleveraging (USD / step)
    net_credit_flow: float            # dM/dt = Minted - Destroyed (USD / step)
    surplus_momentum_driver: float    # Aggregate surplus momentum force sum(mu*(phi - phi_bar)*damping)
    debt_drag_driver: float           # Aggregate debt servicing drag sum(-mu*(r*l_i)*damping)
    top_10_money_share: float         # Share of liquid cash held by richest 10% of wealth (0 to 1)
    bottom_50_money_share: float      # Share of liquid cash held by poorest 50% of wealth (0 to 1)
    cash_constrained_ratio: float     # Fraction of agents unable to fund average trade (0 to 1)
    bank_capital_cushion: float = 1.0 # (A_B - L_B) / A_B
    default_count: int = 0            # Number of bankruptcies in step
    default_debt_purged: float = 0.0  # Nominal debt written off in step
    cumulative_defaults: int = 0      # Total cumulative bankruptcies
    cumulative_debt_purged: float = 0.0 # Total cumulative debt purged
    welfare_tax_revenue: float = 0.0  # Total holding tax collected in step
    welfare_recycled: float = 0.0     # Net welfare liquidity reinjected in step
    welfare_multiplier: float = 0.0   # Kinetic welfare multiplier: Delta M_trans / (welfare_recycled + eps)
    gini_wealth: float = 0.0          # Gini coefficient of real wealth distribution
    gini_cash: float = 0.0            # Gini coefficient of liquid cash distribution

    @staticmethod
    def compute(
        agents: List[Agent], 
        bank: Bank, 
        avg_surplus: float, 
        avg_decay: float, 
        nspr: float, 
        avg_money_exchanged: float, 
        avg_price_level: float, 
        inflation: float, 
        interest_rate: float = 0.0, 
        initial_price: float = 1.0,
        avg_credit_minted: float = 0.0,
        avg_credit_destroyed: float = 0.0,
        avg_surplus_driver: float = 0.0,
        avg_debt_drag_driver: float = 0.0,
        default_count: int = 0,
        default_debt_purged: float = 0.0,
        cumulative_defaults: int = 0,
        cumulative_debt_purged: float = 0.0,
        welfare_tax_revenue: float = 0.0,
        welfare_recycled: float = 0.0
    ):
        total_wealth = sum(a.wealth for a in agents)
        total_money = sum(a.money for a in agents)
        total_liabilities = sum(getattr(a, 'liabilities', 0.0) for a in agents)
        
        # Velocity V(t)
        circulating_money = sum(a.money for a in agents if a.money > 0)
        denom_money = circulating_money if circulating_money > 0 else (total_money if total_money > 0 else 1.0)
        velocity = avg_money_exchanged / denom_money if denom_money > 0 else 0.0
        
        # Emergent Price Level P(t)
        price_level = avg_price_level if not np.isnan(avg_price_level) and avg_price_level > 0 else 1.0
        
        # Price Index P_tilde(t) = P(t) / P(0)
        p0 = initial_price if initial_price > 0 else 1.0
        price_index = price_level / p0
        
        # Indexed Nominal Series
        nominal_wealth = total_wealth * price_index
        nominal_surplus = avg_surplus * price_index
        nominal_decay = avg_decay * price_index

        bank_assets = bank.assets if bank else total_liabilities
        bank_liabilities = bank.liabilities if bank else circulating_money
        bank_capital_cushion = getattr(bank, 'capital_cushion_ratio', 1.0) if bank else 1.0

        # --- Gini Coefficients ---
        wealth_arr = np.array([a.wealth for a in agents])
        cash_arr = np.array([max(0.0, a.money) for a in agents])
        gini_wealth = compute_gini(wealth_arr)
        gini_cash = compute_gini(cash_arr)

        # --- Kinetic Welfare Multiplier ---
        welfare_multiplier = avg_money_exchanged / (welfare_recycled + 1e-6) if welfare_recycled > 0 else 0.0

        # --- Cash Distribution & Liquidity Trapping Indicators ---
        sorted_agents = sorted(agents, key=lambda a: a.wealth)
        n_agents = len(sorted_agents)
        dec_size = max(1, n_agents // 10)
        
        decile_cash = []
        for k in range(10):
            start_idx = k * dec_size
            end_idx = (k + 1) * dec_size if k < 9 else n_agents
            grp = sorted_agents[start_idx:end_idx]
            # Liquid positive cash balances
            cash_sum = sum(max(0.0, a.money) for a in grp)
            decile_cash.append(cash_sum)

        total_positive_cash = sum(decile_cash)
        bottom_50_cash = sum(decile_cash[:5])
        top_10_cash = decile_cash[-1]

        bottom_50_money_share = bottom_50_cash / (total_positive_cash + 1e-6) if total_positive_cash > 0 else 0.0
        top_10_money_share = top_10_cash / (total_positive_cash + 1e-6) if total_positive_cash > 0 else 0.0

        # Cash constrained agents: agents whose cash is below average transaction threshold
        avg_trade_cost = price_level * (avg_surplus / max(1, n_agents // 2))
        cash_constrained_count = sum(1 for a in agents if a.money <= 0 or a.money < avg_trade_cost)
        cash_constrained_ratio = cash_constrained_count / n_agents if n_agents > 0 else 0.0

        net_credit_flow = avg_credit_minted - avg_credit_destroyed

        return MacroMetrics(
            total_wealth=total_wealth,
            nominal_wealth=nominal_wealth,
            total_money=total_money,
            total_liabilities=total_liabilities,
            bank_assets=bank_assets,
            bank_liabilities=bank_liabilities,
            aggregate_surplus=avg_surplus,
            nominal_surplus=nominal_surplus,
            aggregate_decay=avg_decay,
            nominal_decay=nominal_decay,
            velocity=velocity,
            price_level=price_level,
            price_index=price_index,
            nspr=nspr,
            inflation=inflation,
            interest_rate=interest_rate,
            gross_credit_minted=avg_credit_minted,
            gross_credit_destroyed=avg_credit_destroyed,
            net_credit_flow=net_credit_flow,
            surplus_momentum_driver=avg_surplus_driver,
            debt_drag_driver=avg_debt_drag_driver,
            top_10_money_share=top_10_money_share,
            bottom_50_money_share=bottom_50_money_share,
            cash_constrained_ratio=cash_constrained_ratio,
            bank_capital_cushion=bank_capital_cushion,
            default_count=default_count,
            default_debt_purged=default_debt_purged,
            cumulative_defaults=cumulative_defaults,
            cumulative_debt_purged=cumulative_debt_purged,
            welfare_tax_revenue=welfare_tax_revenue,
            welfare_recycled=welfare_recycled,
            welfare_multiplier=welfare_multiplier,
            gini_wealth=gini_wealth,
            gini_cash=gini_cash
        )