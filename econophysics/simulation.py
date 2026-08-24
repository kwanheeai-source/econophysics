import random
from typing import List
from collections import deque
import numpy as np
from .agents import Agent
from .primitives import SurplusFunction, PriceFunction, DecayFunction, MatchingKernel
from .macro_agents import Bank
from .metrics import MacroMetrics

class KineticSimulation:
    """
    The core Non-Conservative Kinetic Simulation Engine.
    Handles the Collision Operator C[f] and Decay Operator D[f].
    """
    def __init__(self, agents: List[Agent],
                 surplus_fn: SurplusFunction,
                 price_fn: PriceFunction,
                 decay_fn: DecayFunction,
                 bank: Bank = None,
                 base_interest_rate: float = 0.0, # r_0
                 credit_elasticity: float = 0.0,
                 inflation_target: float = 0.0, # pi*
                 inflation_reaction_kappa: float = 0.0, # kappa_pi
                 epsilon: float = 1e-6, # For numerical stability in credit kernel
                 flow_window_size: int = 100):
        self.agents = agents
        self.surplus_fn = surplus_fn
        self.price_fn = price_fn
        self.decay_fn = decay_fn
        self.bank = bank
        self.base_interest_rate = base_interest_rate # r_0
        self.inflation_target = inflation_target
        self.inflation_reaction_kappa = inflation_reaction_kappa
        self.credit_elasticity = credit_elasticity # mu parameter
        self.epsilon = epsilon
        self.interest_rate = base_interest_rate # r(t), starts at r_0
        
        self.flow_window_size = flow_window_size
        self._surplus_history = deque(maxlen=flow_window_size)
        self._decay_history = deque(maxlen=flow_window_size)
        self._money_exchanged_history = deque(maxlen=flow_window_size)
        self._prices_history = deque(maxlen=flow_window_size) # For emergent price level
        self.history: List[MacroMetrics] = []
        self.wealth_snapshots = {}

    def step(self):
        # Initialize trackers for NSPR calculation
        n_agents = len(self.agents)
        individual_surplus = {agent.id: 0.0 for agent in self.agents}
        individual_decay = {agent.id: 0.0 for agent in self.agents}

        step_surplus = 0.0
        step_decay = 0.0
        step_money_exchanged = 0.0
        step_prices = []

        # --- Dynamic Interest Rate Policy (Macroprudential Regulation) ---
        # Calculate inflation over the macroeconomic policy window (flow_window_size)
        inflation = 0.0
        if len(self.history) >= self.flow_window_size:
            prev_price_level = self.history[-self.flow_window_size].price_level
            if prev_price_level > 0:
                inflation = (self.history[-1].price_level - prev_price_level) / prev_price_level
        elif len(self.history) > 1:
            prev_price_level = self.history[0].price_level
            if prev_price_level > 0:
                inflation = (self.history[-1].price_level - prev_price_level) / prev_price_level
        
        # Equation (5): r(t) = r_0 + kappa_pi * max(0, pi(t) - pi*)
        inflation_overshoot = max(0.0, inflation - self.inflation_target)
        self.interest_rate = self.base_interest_rate + self.inflation_reaction_kappa * inflation_overshoot


        # 1. Apply Continuous Decay D[f]
        for agent in self.agents:
            decay_amt = self.decay_fn.compute(agent.wealth)
            individual_decay[agent.id] = decay_amt
            agent.apply_decay(decay_amt)
            step_decay += decay_amt

        # 2. Pairwise Collisions C[f] (Random Matching Approximation)
        random.shuffle(self.agents)
        
        for i in range(0, len(self.agents) - 1, 2):
            buyer = self.agents[i]
            seller = self.agents[i+1]

            # Compute Potential Surplus
            surplus = self.surplus_fn.compute(buyer, seller)
            
            # Collision Admissibility Conditions
            if surplus > 0:
                price = self.price_fn.compute(buyer, seller, surplus)
                cost = price * surplus
                
                # CRITICAL: Reinstate liquidity constraint. Transaction fails if buyer cannot afford it.
                if buyer.money < cost:
                    continue

                surplus_b, surplus_s = self.surplus_fn.split(surplus, buyer, seller)

                # --- Microscopic Credit/Deleveraging Kernel (Eq. 4) ---
                if self.bank is not None and self.credit_elasticity > 0:
                    # Calculate buyer's moving average surplus (phi_bar_i)
                    phi_bar_i = np.mean(buyer.surplus_history) if buyer.surplus_history else 0.0
                    
                    # Net Surplus Driver: (phi - phi_bar_i - r * l_i)
                    net_surplus_driver = surplus - phi_bar_i - (self.interest_rate * buyer.liabilities)
                    
                    # Balance-Sheet Friction Damping: w_i / (|m_i| + l_i + eps)
                    money_before_tx = buyer.money
                    damping_denom = max(self.epsilon, abs(money_before_tx) + buyer.liabilities + self.epsilon)
                    balance_sheet_damping = max(0.0, buyer.wealth) / damping_denom
                    
                    delta_li = self.credit_elasticity * net_surplus_driver * balance_sheet_damping
                    
                    # Boundary condition: l_i >= 0 (cannot deleverage beyond zero debt)
                    if delta_li < 0.0:
                        delta_li = max(-buyer.liabilities, delta_li)
                    
                    # Double-entry accounting ledger update
                    buyer.money += delta_li
                    buyer.liabilities += delta_li

                # Apply post-trade recursive memory update
                if hasattr(self.price_fn, 'lambda_decay'):
                    lambda_decay = self.price_fn.lambda_decay
                    eps = getattr(self.price_fn, 'epsilon', 1e-6)
                    if hasattr(buyer, 'update_memory'):
                        buyer.update_memory(price, lambda_decay=lambda_decay, epsilon=eps)
                    if hasattr(seller, 'update_memory'):
                        seller.update_memory(price, lambda_decay=lambda_decay, epsilon=eps)

                individual_surplus[buyer.id] += surplus_b
                individual_surplus[seller.id] += surplus_s
                buyer.wealth += surplus_b
                seller.wealth += surplus_s
                buyer.money -= cost
                seller.money += cost

                # Update buyer's surplus history for next step's moving average
                buyer.surplus_history.append(surplus_b)
                # Update seller's surplus history
                seller.surplus_history.append(surplus_s)
                
                step_surplus += surplus
                step_money_exchanged += cost
                step_prices.append(price)

        # 3. Calculate NSPR
        positive_net_surplus_agents = 0
        for agent in self.agents:
            if individual_surplus[agent.id] > individual_decay[agent.id]:
                positive_net_surplus_agents += 1
        nspr = positive_net_surplus_agents / n_agents if n_agents > 0 else 0.0

        # --- New Phase: Interest Accrual and Liability Adjustment ---
        if self.interest_rate > 0:
            for agent in self.agents:
                if agent.liabilities > 0:
                    interest_payment = agent.liabilities * self.interest_rate
                    agent.money -= interest_payment # Money is drained to service the debt

        # 4. Update Macroscopic Agent States
        if self.bank:
            self.bank.update_balance_sheet(self.agents)
        
        # 4. Update flow history and compute moving averages
        self._surplus_history.append(step_surplus)
        self._decay_history.append(step_decay)
        self._money_exchanged_history.append(step_money_exchanged)
        self._prices_history.append(np.mean(step_prices) if step_prices else np.nan)

        avg_surplus = float(np.mean(self._surplus_history))
        avg_decay = float(np.mean(self._decay_history))
        avg_money_exchanged = float(np.mean(self._money_exchanged_history))
        valid_prices = [p for p in self._prices_history if not np.isnan(p)]
        avg_price_level = float(np.mean(valid_prices)) if valid_prices else 1.0

        # 5. Macroscopic Aggregation using averaged flows
        initial_price = self.history[0].price_level if self.history and self.history[0].price_level > 0 else avg_price_level
        self.history.append(MacroMetrics.compute(
            self.agents, self.bank, avg_surplus, avg_decay, nspr, 
            avg_money_exchanged, avg_price_level, inflation, 
            interest_rate=self.interest_rate, initial_price=initial_price
        ))

    def run(self, steps: int, num_snapshots: int = 4):
        record_steps = {max(1, int(steps * (i + 1) / num_snapshots)) for i in range(num_snapshots)}
        
        for step in range(1, steps + 1):
            self.step()
            
            if step % max(1, steps // 10) == 0:
                print(f"  -> Step {step}/{steps} completed")
            
            if step in record_steps:
                p_idx = self.history[-1].price_index if self.history else 1.0
                if not hasattr(self, 'real_wealth_snapshots'):
                    self.real_wealth_snapshots = {}
                if not hasattr(self, 'nominal_wealth_snapshots'):
                    self.nominal_wealth_snapshots = {}
                self.real_wealth_snapshots[step] = [a.wealth for a in self.agents]
                self.nominal_wealth_snapshots[step] = [a.wealth * p_idx for a in self.agents]
                self.wealth_snapshots[step] = self.real_wealth_snapshots[step]