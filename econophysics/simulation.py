import random
from typing import List
from collections import deque
import numpy as np
from .agents import Agent
from .primitives import SurplusFunction, PriceFunction, DecayFunction, MatchingKernel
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
                 flow_window_size: int = 100):
        self.agents = agents
        self.surplus_fn = surplus_fn
        self.price_fn = price_fn
        self.decay_fn = decay_fn
        
        self.flow_window_size = flow_window_size
        self._surplus_history = deque(maxlen=flow_window_size)
        self._decay_history = deque(maxlen=flow_window_size)
        self._money_exchanged_history = deque(maxlen=flow_window_size)
        self._prices_history = deque(maxlen=flow_window_size) # For emergent price level
        self.history: List[MacroMetrics] = []
        self.wealth_snapshots = {}
        self.real_wealth_snapshots = {}
        self.nominal_wealth_snapshots = {}

    def step(self):
        # Initialize trackers for NSPR calculation
        n_agents = len(self.agents)
        individual_surplus = {agent.id: 0.0 for agent in self.agents}
        individual_decay = {agent.id: 0.0 for agent in self.agents}

        step_surplus = 0.0
        step_decay = 0.0
        step_money_exchanged = 0.0
        step_prices = []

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
                
                # Hard Liquidity Constraint
                if buyer.money >= cost:
                    surplus_b, surplus_s = self.surplus_fn.split(surplus, buyer, seller)
                    
                    individual_surplus[buyer.id] += surplus_b
                    individual_surplus[seller.id] += surplus_s
                    buyer.wealth += surplus_b
                    seller.wealth += surplus_s
                    buyer.money -= cost
                    seller.money += cost
                    
                    # Apply post-trade recursive memory update
                    if hasattr(self.price_fn, 'lambda_decay'):
                        lambda_decay = self.price_fn.lambda_decay
                        eps = getattr(self.price_fn, 'epsilon', 1e-6)
                        buyer.update_memory(price, lambda_decay=lambda_decay, epsilon=eps)
                        seller.update_memory(price, lambda_decay=lambda_decay, epsilon=eps)
                    
                    step_surplus += surplus
                    step_money_exchanged += cost
                    step_prices.append(price)

        # 3. Calculate NSPR
        positive_net_surplus_agents = 0
        for agent in self.agents:
            if individual_surplus[agent.id] > individual_decay[agent.id]:
                positive_net_surplus_agents += 1
        nspr = positive_net_surplus_agents / n_agents if n_agents > 0 else 0.0
        
        # 4. Update flow history and compute moving averages
        self._surplus_history.append(step_surplus)
        self._decay_history.append(step_decay)
        self._money_exchanged_history.append(step_money_exchanged)
        self._prices_history.append(np.mean(step_prices) if step_prices else np.nan)
        avg_surplus = np.mean(self._surplus_history)
        avg_decay = np.mean(self._decay_history)
        avg_money_exchanged = np.mean(self._money_exchanged_history)
        avg_price_level = np.nanmean(self._prices_history)

        # 5. Macroscopic Aggregation using averaged flows
        initial_price = self.history[0].price_level if self.history and self.history[0].price_level > 0 else (avg_price_level if not np.isnan(avg_price_level) and avg_price_level > 0 else 1.0)
        self.history.append(MacroMetrics.compute(self.agents, avg_surplus, avg_decay, nspr, avg_money_exchanged, avg_price_level, initial_price=initial_price))

    def run(self, steps: int, num_snapshots: int = 4):
        record_steps = {max(1, int(steps * (i + 1) / num_snapshots)) for i in range(num_snapshots)}
        
        for step in range(1, steps + 1):
            self.step()
            
            if step % max(1, steps // 10) == 0:
                print(f"  -> Step {step}/{steps} completed")
            
            if step in record_steps:
                p_idx = self.history[-1].price_index if self.history else 1.0
                self.real_wealth_snapshots[step] = [a.wealth for a in self.agents]
                self.nominal_wealth_snapshots[step] = [a.wealth * p_idx for a in self.agents]
                self.wealth_snapshots[step] = self.real_wealth_snapshots[step]