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

import buyers
from buyers import buyer  # Replace with the actual class name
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
    env = SortAucEnv(render_mode=render_mode)
    env = parallel_to_aec(env)
    return env


class SortAucEnv(ParallelEnv):
    metadata = {
        "name": "sorted_auction_environment_v0",
        "render_modes": ["human"],
        "is_parallelizable": True,
    }

    def __init__(self, bidtype="discrete", 
                 render_mode = None, 
                 discount = 0.05,
                 launches_per_agent = 5
                 ):
       super().__init__()
       self.bidders = None
       self.launches_per_agent = launches_per_agent
       self.possible_agents = ["a", "b", "c", "d", "e"] #five bidders
       self.bidtype = bidtype
       self.project_map = {"satellite": 0, "AstralBody": 1}
       self.render_mode = render_mode
       self.discount = discount
       self.agents = self.possible_agents.copy()
       self.action_scale = 0.05
       # Initialize required attributes
       

    #    self.terminations = {agent: False for agent in self.possible_agents}
    #    self.truncations = {agent: False for agent in self.possible_agents}



    def enter_auc(self, initialize=False):
        if initialize:
            self.agents = copy(self.possible_agents)
            self.timestep = 0
            self.num_bidders = len(self.agents)

            self.bidders = {n: buyer(int_launches=self.launches_per_agent) for n in self.agents}
            for b in self.bidders.values():
                b.create_project()
        else:
            self.agents = [n for n in self.bidders if not self.terminations[n]]
            #self.agents = [n for n in self.possible_agents if not terminations[n]]
            self.num_bidders = len(self.agents)

            for n in self.agents:
                self.bidders[n].create_project()


    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, self.np_random_seed = seeding.np_random(seed)
        
        self.seller_revenue = []
        self.enter_auc(initialize=True)
        
        
        observations = self.get_obs()

        self.terminations = {n: False for n in self.agents}
        self.truncations = {n: False for n in self.agents}
        self.zero_bidders = []
        
        infos = {n: {} for n in self.agents}

        return observations, infos

    def step(self, actions):
        #actions is a dictionary in the form {agent: action}
        #zero_bidders_new = None
        
        if self.bidtype == "discrete":
            actions = {agent: bid * self.action_scale for agent, bid in actions.items()}

        
        #No reserve price is set        
        
        
        zero_bidders_new = [(agent_id, bid) for agent_id, bid in actions.items() if bid == 0.0 and (agent_id, bid) not in self.zero_bidders]

        self.zero_bidders.extend(zero_bidders_new)

        sorted_bids = [(agent_id, bid) for agent_id, bid in actions.items() if bid > 0.0 and (agent_id, bid) not in self.zero_bidders]
        sorted_bids = sorted(sorted_bids, key=lambda x: x[1], reverse=True)
       

        rewards = {n: 0. for n in self.possible_agents}
        infos = {n: {} for n in self.possible_agents}

        num_exits = 0

        for agent_name, agent_action in zero_bidders_new:
            FC = 15
            num_exits +=1
            infos[agent_name].update({"exit": 1})
            
            rewards[agent_name] -= FC
            # if agent_name in self.agents:
            #     self.agents.remove(agent_name)

        if len(self.zero_bidders) > 0:
            for agent_name, agent_action in self.zero_bidders:
                
                #print(f"{agent_name} is leaving auction and launching its own SLC")
                
                firm = self.bidders[agent_name]
                    #q_time = 0
                        
                        
                MC = 0 #Marginal Cost per Launch
                firm.create_project()
                interval = random.expovariate(1/firm.launch_time)
                expected_revenue = firm.expected_revenue
                waiting_cost = firm.urgency
                
                operating_profit = expected_revenue - waiting_cost*(interval)
                #q_time += interval
            
                rewards[agent_name] += operating_profit - MC
                firm.launches -= 1
                self.terminations[agent_name] = firm.launches == 0


                # self.terminations[agent_name] = True
                # 
                # self.agents.remove(agent_name)

        q_time = 0
        for rocket_id, bid in sorted_bids:
            rocket_buyer = self.bidders[rocket_id]
            #print(f"{rocket_id}: is launching a(n) {rocket_buyer.project} mission with a pay rate of {bid}.")
            
            interval = random.expovariate(1/rocket_buyer.launch_time)
            expected_revenue = rocket_buyer.expected_revenue
            
            waiting_cost = rocket_buyer.urgency

            launch_profit = expected_revenue - ( waiting_cost * q_time ) - ( bid * interval )

            rewards[rocket_id] = launch_profit
            
            q_time += interval #Waiting time does not include launcher's own time 

            #calculating seller profit
            self.seller_revenue.append(bid*interval)
            
            #---Buyer has launched one of their intended projects---
            self.bidders[rocket_id].launches -= 1
            self.terminations[rocket_id] = self.bidders[rocket_id].launches == 0
        
        self.agents = [n for n in self.possible_agents if not self.terminations[n]]
        self.enter_auc()


        # Get observations
        observations = self.get_obs()
        
        self.timestep += 1
        

        self.truncations = {n: self.timestep >= 100 for n in self.agents}

        if all(self.terminations.values()) or any(self.truncations.values()):
            self.agents = []

        # if observations:  # Only print if observations exist
        #     print(f"Active agents: {self.agents}, number of bidders: {observations[next(iter(observations))][0]}")
        # else:
        #     print("No active agents remaining")

        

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
                self.num_bidders / len(self.possible_agents),
                self.bidders[n].urgency,
                self.bidders[n].launch_time / buyers.max_time,
                1 if self.bidders[n].project == "satellite" else 0,
                round(self.bidders[n].expected_revenue, 2),
            ], dtype=np.float32)
            for n in self.agents
        }
        return observations

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        
        return Box(
            low = np.array([0, 0, 0.0, 0,  0,]),
            high = np.array([10, 1, 20.0, 1, 10,]),
            dtype=np.float64
        )

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        if self.bidtype == "discrete":
            return Discrete(30)
        else:
            return Box(low=0.0, high=1.0, shape=(1,), dtype=np.float64)
    
