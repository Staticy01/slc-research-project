
import random
from gymnasium import Env, spaces
import gymnasium as gym
from gymnasium.utils import seeding
import numpy as np
from typing import Optional
from gymnasium.utils.env_checker import check_env
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import buyers
from buyers import prioritysale
from buyers import FixedBuyer

class PriorityPriceEnv(Env):
    
    def __init__(self, 
                 num_q=2, 
                 disc_prices = True, 
                 mc = 0.1,
                 max_timestep = 20
                 ):
        super().__init__()
        self.num_q = num_q
        self.mc = mc
        self.disc_prices = disc_prices
        self.max_timestep = max_timestep
        #number of buyers in each priority queue
        self.observation_space = spaces.Box(low=0, high=100, shape=(self.num_q,), dtype=np.int32)
        self.step_size = 0.1
        # E.g. prices from 0.0 to 1.0 in steps of 0.1 → 11 levels: [0.0, 0.1, ..., 1.0]
        n_levels = 21
        if disc_prices:
            # Two prices: one per queue
            self.action_space = spaces.MultiDiscrete([n_levels]*self.num_q)
            self.transform_price = {n: n*self.step_size for n in range(n_levels)}
        else:
            self.action_space = spaces.Box(low=0, high=1, shape=(self.num_q,))

    def reset(self, seed: Optional[int] = None, options: Optional[dict]=None):
        super().reset(seed=seed)
        self.np_random, _ = seeding.np_random(seed)

        self.total_profit = 0.0
        
        self.slc = prioritysale(n_q = self.num_q, mc = self.mc, np_random=self.np_random)
        info = self._get_info()
        observation = self._get_obs()
        #print(observation)
        self.timestep = 0
        return observation, info

    def step(self, action):
        if self.disc_prices:
            prices = [a*self.step_size for a in action]
            #print(prices)
        else:
            prices = [a for a in action]
        self.slc.prices = prices

        #Generating buyers
        potential_buyers = self.np_random.poisson(3)
        for firm in range(potential_buyers+1):
            b = FixedBuyer(int_launches=1, rng=self.np_random)
            b.create_project()
            b.enter_q(self.slc)
        
        reward = 0
        self.timestep += 1

        if self.timestep % 3 == 0:
            for q in range(len(self.slc.lines)):
                if self.slc.lines[q]:
                    reward += self.slc.launch(q)
        else:
            for q in range(len(self.slc.lines)):
                if self.slc.lines[q]:
                    reward += self.slc.launch(q)
                    break  # Optional: if you only want to launch from the first non-empty queue)
        self.total_profit += reward
        

        truncated = self.timestep >= self.max_timestep
        terminated = truncated

        observation = self._get_obs()
        info = self._get_info()

        info['inter-episode-info'] = {
            'l': self.timestep
        }

        if terminated or truncated:
            info["my_episode_info"] = {
                "r": self.total_profit,
                "l": self.timestep,
            }

        return observation, reward, terminated, truncated, info
        
    
    def _get_obs(self):
        """
        Names of the queues are indexed from 1 for readability.
        For logic and all other areas of code, indexing starts from 0.
        So Queue 1 is actually slc.lines[0]
        """
        return np.array([
            len(self.slc.lines[q])
            for q in range(self.num_q)], dtype=np.int32
            )
    
    def _get_info(self):
        if len(self.slc.prices) == self.num_q:
            return {
            "Queue_lengths": np.array([
            len(self.slc.lines[q])
            for q in range(self.num_q)], dtype=np.int32
            ),
            "Prices": np.array([
                self.slc.prices[q] for q in range(self.num_q)
            ]),
        }
        else:
            return {
                "Queue_lengths": np.array([
                len(self.slc.lines[q])
                for q in range(self.num_q)], dtype=np.int32
                ),
            }

    
gym.register(
    id="SLCProject/PriorityPricing-v0",
    entry_point=PriorityPriceEnv,
    max_episode_steps=300
)

if __name__ == "__main__":
    env = gym.make("SLCProject/PriorityPricing-v0", num_q = 3).unwrapped
    try:
        check_env(env)
        print("Environment Passes checks!! Yay!")
    except Exception as e:
        print(f"Error: {e}")