import gymnasium
from gymnasium.utils import seeding
from pettingzoo import ParallelEnv
import functools
import random
from copy import copy
from gymnasium.spaces import Box, Discrete
from pettingzoo.utils import parallel_to_aec, wrappers
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from buyers import buyer  
import numpy as np



def env(render_mode=None):
    """Environment-Creation/auction/auction_env.py
    The following environment does not contain a seller agent. It is simply
    bidders declaring the rate they will pay, and are therefore sorted.
    The environment is modeled as a POSG, and is not turn-based.
    auction_env_v1 shall be an AEC environment and shall implement a turn-based game.
    """
    internal_render_mode = render_mode if render_mode != "ansi" else "human"
    env = raw_env(render_mode=internal_render_mode)
    # This wrapper is only for environments which print results to the terminal
    if render_mode == "ansi":
        env = wrappers.CaptureStdoutWrapper(env)
    # this wrapper helps error handling for discrete action spaces
    env = wrappers.AssertOutOfBoundsWrapper(env)
    # Provides a wide vareity of helpful user errors
    # Strongly recommended
    env = wrappers.OrderEnforcingWrapper(env)
    return env

def raw_env(render_mode=None):
    """
    To support the AEC API, the raw_env() function just uses the from_parallel
    function to convert from a ParallelEnv to an AEC env
    """
    env = BaseAucEnv(render_mode=render_mode)
    env = parallel_to_aec(env)
    return env


class BaseAucEnv(ParallelEnv):
    metadata = {
        "name": "sorted_auction_environment_v0",
        "render_modes": ["human"],
        "is_parallelizable": True,
    }

    def __init__(self, bidtype="discrete", 
                 render_mode = None, 
                 ):
       super().__init__()
       self.bidders = None
       
       self.possible_agents = ["a", "b", "c", "d", "e"] #five bidders
       self.bidtype = bidtype
       self.render_mode = render_mode
       self.action_scale = 0.01
       
       self.agents = self.possible_agents.copy()
       # Initialize required attributes
       

    #    self.terminations = {agent: False for agent in self.possible_agents}
    #    self.truncations = {agent: False for agent in self.possible_agents}
    def gen_valuation(self, bidders, start=0, end=1):
        val = {n: round(random.uniform(start, end), 2) for n in bidders}
        return val


    def begin_auc(self,):
        

        self.num_bidders = len(self.agents)
        self.values = self.gen_valuation(self.agents) #Generating valuations [0,1]
        return self.num_bidders, self.values
        
        

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, self.np_random_seed = seeding.np_random(seed)
        
        self.agents = self.possible_agents.copy()
        self.seller_revenue = []
        self.values = None
        self.begin_auc()
        self.timestep = 0
        self.winning_pair = None
        
        observations = self.get_obs()

        self.terminations = {n: False for n in self.agents}
        self.truncations = {n: False for n in self.agents}
        
        obs_keys = ['num_bidders', 'valuation']
        infos = {n: dict(zip(obs_keys, observations[n])) for n in self.agents}

        return observations, infos

    def step(self, actions):
        #actions is a dictionary in the form {agent: action}
        #zero_bidders_new = None
        
        
        actions = {agent: bid * self.action_scale for agent, bid in actions.items()}

        self.winning_pair = max(actions.items(), key=lambda x: x[1]) #key-value pair of max bid
        #No reserve price is set        
        winner = self.winning_pair[0]
        price = self.winning_pair[1]
        
        rewards = {n: 0. for n in self.agents} 
        infos = {n: {} for n in self.agents}

        rewards[winner] = self.values[winner] - price         

        #calculating seller profit
        self.seller_revenue.append(price)

        infos = self.get_infos(actions=actions)

        infos['winner'] = (winner, price)
        

        self.truncations = {n: self.timestep >= 100 for n in self.agents}
        self.terminations = {n: True for n in self.agents}


        if all(self.terminations.values()) or any(self.truncations.values()):
            self.agents = []

        # if observations:  # Only print if observations exist
        #     print(f"Active agents: {self.agents}, number of bidders: {observations[next(iter(observations))][0]}")
        # else:
        #     print("No active agents remaining")

        observations = None

        return observations, rewards, self.terminations, self.truncations, infos

    def render(self, actions):
        
        # if self.render_mode is None:
        #     gymnasium.logger.warn(
        #         "You are calling render method without specifying any render mode."
        #     )
        #     return
        
        if self.render_mode == "human":

            print("=" * 50)
            print(f"Auction Round: {self.timestep}")
            print(f"Active Bidders: {len(self.agents)}")
            print("-" * 50)

            for agent in self.agents:
                b = self.bidders[agent]
                print(f"Agent {agent}")
                print(f"  Project:         {b.project}")
                print(f"  Expected Launch Time: {b.launch_time}")
                print(f"  Expected Revenue:{b.expected_revenue}")
                
                print(f"  Launches Left:   {b.launches}")
                print("-" * 50)


    # Observation space should be defined here.
    # lru_cache allows observation and action spaces to be memoized, reducing clock cycles required to get each agent's space.
    # If your spaces change over time, remove this line (disable caching).

    def get_obs(self):

        observations = {
            n: np.array([
                self.num_bidders,
                self.values[n],
            ], dtype=np.float32)
            for n in self.agents
        }
        return observations
    
    def get_infos(self, actions):

        infos = {
            n: np.array([
                self.num_bidders,
                round(self.values[n],2),
                (actions[n]*self.action_scale),
            ], dtype=np.float32)
            for n in self.agents
        }
        return infos


    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):

        return Box(
            low = np.array([0, 0,]),
            high = np.array([10, 1,]),
            dtype=np.float64
        )

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        if self.bidtype == "discrete":
            return Discrete(101)
        else:
            return Box(low=0.0, high=1.0, shape=(1,), dtype=np.float64)
    
