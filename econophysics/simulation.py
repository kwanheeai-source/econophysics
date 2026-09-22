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
                 policy_window_size: int = 20, # Central bank policy response window
                 enable_defaults: bool = False, # Enable microscopic insolvency operator
                 loss_given_default: float = 0.50, # lambda: collateral liquidation haircut
                 bank_capital_ratio_min: float = 0.0, # kappa: regulatory capital cushion floor
                 enable_welfare: bool = False, # Enable reverse-pro-rata welfare heat pump
                 tax_rate_welfare: float = 0.15, # tau_w: holding tax rate on excess stock
                 wealth_tax_threshold: float = 150.0, # w*: real wealth exemption threshold
                 money_tax_threshold: float = 150.0, # m*: liquid money exemption threshold
                 recycling_efficiency: float = 0.85, # eta: net reinjection coefficient
                 welfare_beta: float = 1.0, # beta: reverse-pro-rata curvature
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
        self.policy_window_size = policy_window_size
        self.credit_elasticity = credit_elasticity # mu parameter
        self.enable_defaults = enable_defaults
        self.loss_given_default = loss_given_default
        self.bank_capital_ratio_min = bank_capital_ratio_min
        self.enable_welfare = enable_welfare
        self.tax_rate_welfare = tax_rate_welfare
        self.wealth_tax_threshold = wealth_tax_threshold
        self.money_tax_threshold = money_tax_threshold
        self.recycling_efficiency = recycling_efficiency
        self.welfare_beta = welfare_beta
        self.epsilon = epsilon
        self.interest_rate = base_interest_rate # r(t), starts at r_0
        self.cumulative_defaults: int = 0
        self.cumulative_debt_purged: float = 0.0
        
        self.flow_window_size = flow_window_size
        self._surplus_history = deque(maxlen=flow_window_size)
        self._decay_history = deque(maxlen=flow_window_size)
        self._money_exchanged_history = deque(maxlen=flow_window_size)
        self._prices_history = deque(maxlen=flow_window_size) # For emergent price level
        self._credit_minted_history = deque(maxlen=flow_window_size)
        self._credit_destroyed_history = deque(maxlen=flow_window_size)
        self._surplus_driver_history = deque(maxlen=flow_window_size)
        self._debt_drag_driver_history = deque(maxlen=flow_window_size)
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
        step_credit_minted = 0.0
        step_credit_destroyed = 0.0
        step_surplus_driver = 0.0
        step_debt_drag_driver = 0.0

        # --- Dynamic Interest Rate Policy (Macroprudential Regulation) ---
        # Calculate inflation over the central bank's policy window (policy_window_size)
        inflation = 0.0
        p_win = self.policy_window_size if self.policy_window_size > 0 else self.flow_window_size
        if len(self.history) >= p_win:
            prev_price_level = self.history[-p_win].price_level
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
                    
                    # Net Surplus Driver components
                    surplus_component = surplus - phi_bar_i
                    debt_drag_component = -(self.interest_rate * buyer.liabilities)
                    net_surplus_driver = surplus_component + debt_drag_component
                    
                    # Balance-Sheet Friction Damping: w_i / (|m_i| + l_i + eps)
                    money_before_tx = buyer.money
                    damping_denom = max(self.epsilon, abs(money_before_tx) + buyer.liabilities + self.epsilon)
                    balance_sheet_damping = max(0.0, buyer.wealth) / damping_denom
                    
                    step_surplus_driver += self.credit_elasticity * surplus_component * balance_sheet_damping
                    step_debt_drag_driver += self.credit_elasticity * debt_drag_component * balance_sheet_damping

                    delta_li = self.credit_elasticity * net_surplus_driver * balance_sheet_damping
                    
                    # Boundary condition: l_i >= 0 (cannot deleverage beyond zero debt)
                    if delta_li < 0.0:
                        delta_li = max(-buyer.liabilities, delta_li)

                    # --- Macroscopic Bank Capital Ratio Constraint (Eq. 1) ---
                    # (A_B - L_B) / A_B >= kappa
                    if self.bank_capital_ratio_min > 0.0:
                        if self.bank.capital_cushion_ratio < self.bank_capital_ratio_min:
                            # Freeze extension of new private credit lines across entire agent distribution
                            if delta_li > 0.0:
                                delta_li = 0.0
                    
                    # Track Gross Minting and Gross Destruction
                    if delta_li > 0:
                        step_credit_minted += delta_li
                    else:
                        step_credit_destroyed += abs(delta_li)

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

        # --- Phase 4: Interest Accrual and Liability Adjustment ---
        if self.interest_rate > 0:
            for agent in self.agents:
                if agent.liabilities > 0:
                    interest_payment = agent.liabilities * self.interest_rate
                    agent.money -= interest_payment # Money is drained to service the debt

        # --- Phase 5: Microscopic Individual Insolvency & Default Operator (Eq. 2-5) ---
        step_defaults = 0
        step_debt_purged = 0.0
        if self.enable_defaults:
            for agent in self.agents:
                # Insolvency condition: l_i(t) > m_i(t) + w_i(t)
                if agent.liabilities > (agent.money + agent.wealth):
                    step_defaults += 1
                    w_old = agent.wealth
                    m_old = agent.money
                    l_old = agent.liabilities
                    step_debt_purged += l_old

                    # Microscopic purge: reset bankrupt agent coordinate vector to origin (Eq. 3)
                    agent.wealth = 0.0
                    agent.money = 0.0
                    agent.liabilities = 0.0

                    # Bank balance-sheet write-down (Eq. 4-5):
                    # A_B'(t) = A_B(t) - l_i(t) + (1 - lambda) * w_i(t)
                    # L_B'(t) = L_B(t) - max(0, m_i(t))
                    if self.bank:
                        self.bank.collateral_assets += (1.0 - self.loss_given_default) * max(0.0, w_old)

        self.cumulative_defaults += step_defaults
        self.cumulative_debt_purged += step_debt_purged

        # --- Phase 6: Welfare Operator & Systemic Heat Pump ---
        step_tax_rev = 0.0
        step_welfare_recycled = 0.0
        if self.enable_welfare:
            # 1. Tax collection on excess idle liquidity and wealth above thresholds m*, w*
            for agent in self.agents:
                m_tax = self.tax_rate_welfare * max(0.0, agent.money - self.money_tax_threshold)
                w_tax = self.tax_rate_welfare * max(0.0, agent.wealth - self.wealth_tax_threshold)
                agent.money -= m_tax
                agent.wealth -= w_tax
                step_tax_rev += (m_tax + w_tax)

            # 2. Net recycling pool with thermodynamic friction: eta * T_rev(t)
            step_welfare_recycled = self.recycling_efficiency * step_tax_rev

            # 3. Reverse-pro-rata allocation weights: q_i = 1 / (m_i + w_i + eps)^beta
            if step_welfare_recycled > 0:
                q_weights = [
                    1.0 / ((max(0.0, a.money) + max(0.0, a.wealth) + self.epsilon) ** self.welfare_beta)
                    for a in self.agents
                ]
                q_sum = sum(q_weights)
                if q_sum > 0:
                    for agent, q_i in zip(self.agents, q_weights):
                        stipend = step_welfare_recycled * (q_i / q_sum)
                        agent.money += stipend

        # 7. Update Macroscopic Agent States
        if self.bank:
            self.bank.update_balance_sheet(self.agents)
        
        # 8. Update flow history and compute moving averages
        self._surplus_history.append(step_surplus)
        self._decay_history.append(step_decay)
        self._money_exchanged_history.append(step_money_exchanged)
        self._prices_history.append(np.mean(step_prices) if step_prices else np.nan)
        self._credit_minted_history.append(step_credit_minted)
        self._credit_destroyed_history.append(step_credit_destroyed)
        self._surplus_driver_history.append(step_surplus_driver)
        self._debt_drag_driver_history.append(step_debt_drag_driver)

        avg_surplus = float(np.mean(self._surplus_history))
        avg_decay = float(np.mean(self._decay_history))
        avg_money_exchanged = float(np.mean(self._money_exchanged_history))
        valid_prices = [p for p in self._prices_history if not np.isnan(p)]
        avg_price_level = float(np.mean(valid_prices)) if valid_prices else 1.0
        avg_credit_minted = float(np.mean(self._credit_minted_history))
        avg_credit_destroyed = float(np.mean(self._credit_destroyed_history))
        avg_surplus_driver = float(np.mean(self._surplus_driver_history))
        avg_debt_drag_driver = float(np.mean(self._debt_drag_driver_history))

        # 9. Macroscopic Aggregation using averaged flows
        initial_price = self.history[0].price_level if self.history and self.history[0].price_level > 0 else avg_price_level
        self.history.append(MacroMetrics.compute(
            self.agents, self.bank, avg_surplus, avg_decay, nspr, 
            avg_money_exchanged, avg_price_level, inflation, 
            interest_rate=self.interest_rate, initial_price=initial_price,
            avg_credit_minted=avg_credit_minted,
            avg_credit_destroyed=avg_credit_destroyed,
            avg_surplus_driver=avg_surplus_driver,
            avg_debt_drag_driver=avg_debt_drag_driver,
            default_count=step_defaults,
            default_debt_purged=step_debt_purged,
            cumulative_defaults=self.cumulative_defaults,
            cumulative_debt_purged=self.cumulative_debt_purged,
            welfare_tax_revenue=step_tax_rev,
            welfare_recycled=step_welfare_recycled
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