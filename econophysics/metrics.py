from dataclasses import dataclass
from typing import List
import numpy as np
from .agents import Agent

@dataclass
class MacroMetrics:
    """
    Aggregates macroscopic observables. Stock metrics are instantaneous, while
    flow metrics (surplus, decay, velocity) are averaged over a window.
    """
    total_wealth: float       # W_real(t): Real physical wealth
    nominal_wealth: float     # W_nom(t) = W_real(t) * P_tilde(t)
    total_money: float        # M(t): Total circulating liquidity
    aggregate_surplus: float  # Phi_real(t): Real physical surplus flow
    nominal_surplus: float    # Phi_nom(t) = Phi_real(t) * P_tilde(t)
    aggregate_decay: float    # D_real(t): Real wealth decay flow
    nominal_decay: float      # D_nom(t) = D_real(t) * P_tilde(t)
    velocity: float           # V(t) = Delta M_trans(t) / M(t) - Monetary turnover
    price_level: float        # P(t): Emergent average unit transaction price
    price_index: float        # P_tilde(t) = P(t) / P(0): Indexed price deflator
    nspr: float               # Net Surplus Participation Rate

    @staticmethod
    def compute(agents: List[Agent], avg_surplus: float, avg_decay: float, nspr: float, avg_money_exchanged: float, avg_price_level: float, initial_price: float = 1.0):
        total_wealth = sum(a.wealth for a in agents)
        total_money = sum(a.money for a in agents)
        
        # Monetary Velocity V(t) = Delta M_trans(t) / M(t)
        velocity = avg_money_exchanged / total_money if total_money > 0 else 0.0
        
        # Emergent Price Level P(t) is the direct average of transaction prices
        price_level = avg_price_level if not np.isnan(avg_price_level) and avg_price_level > 0 else 1.0
        
        # Price Index P_tilde(t) = P(t) / P(0)
        p0 = initial_price if initial_price > 0 else 1.0
        price_index = price_level / p0
        
        # Indexed Nominal Series
        nominal_wealth = total_wealth * price_index
        nominal_surplus = avg_surplus * price_index
        nominal_decay = avg_decay * price_index
        
        return MacroMetrics(
            total_wealth=total_wealth,
            nominal_wealth=nominal_wealth,
            total_money=total_money,
            aggregate_surplus=avg_surplus,
            nominal_surplus=nominal_surplus,
            aggregate_decay=avg_decay,
            nominal_decay=nominal_decay,
            velocity=velocity,
            price_level=price_level,
            price_index=price_index,
            nspr=nspr
        )