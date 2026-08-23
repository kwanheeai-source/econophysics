from dataclasses import dataclass
from typing import List
import numpy as np
from .agents import Agent
from .macro_agents import Bank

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

    @staticmethod
    def compute(agents: List[Agent], bank: Bank, avg_surplus: float, avg_decay: float, nspr: float, avg_money_exchanged: float, avg_price_level: float, inflation: float, interest_rate: float = 0.0, initial_price: float = 1.0):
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
            interest_rate=interest_rate
        )