import numpy as np
import random
from random import choice
from gymnasium.utils.seeding import np_random as gym_np_random

min_rev = 1
max_rev = 2
rev_diff_multiplier = 1

min_time = 2
max_time = 7

sat_urg = (0.03, 0.1)
astral_urg = (0.1, 0.2)

# Open the Param.tex file in append mode
# with open('../../Paper/Param.tex', 'w') as f:
#     # Write a header to separate the new content
#     f.write('\n% Automatically generated parameters\n')
    
#     # Write each variable with a descriptive command name
#     f.write(f'\\newcommand{{\\minrev}}{{{min_rev}}}\n')
#     f.write(f'\\newcommand{{\\maxrev}}{{{max_rev}}}\n')
#     f.write(f'\\newcommand{{\\revdiffmultiplier}}{{{rev_diff_multiplier}}}\n')
    
#     f.write(f'\\newcommand{{\\mintime}}{{{min_time}}}\n')
#     f.write(f'\\newcommand{{\\maxtime}}{{{max_time}}}\n')
    
#     # For tuples, we'll create separate commands for each value
#     f.write(f'\\newcommand{{\\saturglow}}{{{sat_urg[0]}}}\n')
#     f.write(f'\\newcommand{{\\saturghigh}}{{{sat_urg[1]}}}\n')
    
#     f.write(f'\\newcommand{{\\astraluglow}}{{{astral_urg[0]}}}\n')
#     f.write(f'\\newcommand{{\\astralughigh}}{{{astral_urg[1]}}}\n')

rev_seq = np.linspace(start=min_rev, stop=max_rev, num=10)
rev_seq_round = np.round(rev_seq, 2)


sat_lin = np.linspace(sat_urg[0], sat_urg[1], 3)
sat_lin = [round(u, 2) for u in sat_lin]

astral_lin = np.linspace(astral_urg[0], astral_urg[1], 3)
astral_lin = [round(u, 2) for u in astral_lin]

class buyer:
    def __init__(self, int_launches=5):
        self.launch_time = None
        self.launches = int_launches #intended number of launches
        self.project = None
        self.urgency = None
        self.expected_revenue = None

    def create_project(self):
        projects = ["satellite", "AstralBody",]
        category = random.choice(projects)
        self.project = category
        match category:
            case "satellite":
                #self.expected_revenue = choice(rev_seq_round)
                self.expected_revenue = random.choice(rev_seq_round)*rev_diff_multiplier
                self.urgency =  random.choice(sat_lin)
                self.launch_time = random.randint(min_time, max_time)
                return self.project, self.urgency, self.expected_revenue, self.launch_time
            case "AstralBody":
                #self.expected_revenue = choice(rev_seq_round)*rev_diff_multiplier
                self.expected_revenue = random.choice(rev_seq_round)
                self.urgency =  random.choice(astral_lin)
                self.launch_time =  random.randint(min_time, max_time)
                return self.project, self.urgency, self.expected_revenue, self.launch_time

    
    
class FixedBuyer:
    def __init__(self, int_launches=5, rng=None):
        self.launch_time = None
        self.launches = int_launches #intended number of launches
        self.project = None
        self.urgency = None
        self.expected_revenue = None
        self.rng = rng if rng is not None else np.random.default_rng()

    def create_project(self):
        projects = ["satellite", "AstralBody",]
        category = self.rng.choice(projects)
        self.project = category
        match category:
            case "satellite":
                self.expected_revenue = self.rng.uniform(2,4)
                self.urgency = 0.1
                self.launch_time = self.rng.integers(min_time, max_time)
                return self.project, self.urgency, self.expected_revenue, self.launch_time
            case "AstralBody":
                self.expected_revenue = self.rng.uniform(3,6)
                self.urgency = 0.3
                self.launch_time =  self.rng.integers(min_time, max_time)
                return self.project, self.urgency, self.expected_revenue, self.launch_time
            
    def enter_q(self, pri_sale): #Assuming pri_sale is the prioritysale class
        n = pri_sale.n_q
        ex_payoff = []
        for q in range(n):
            
            #getting the sum of launch times for any queued launchers in front
            est_wait_time = 0
            for i in range(q):
                est_wait_time += sum([buyer.launch_time for buyer in pri_sale.lines[i]])
            
            # price + urgency *(expected waiting time)
            ex_cost = pri_sale.prices[q]*self.launch_time + self.urgency*(est_wait_time)
            ex_payoff.append(self.expected_revenue - ex_cost)
        best_q = np.argmax(ex_payoff)
        if ex_payoff[best_q] >= 0:
            pri_sale.lines[best_q].append(self)
            self.launches -= 1
            #print(f"{self.project} buyer entered queue {best_q}")
            return best_q
                
        #print(f"{self.project} buyer did not enter any queue")
        return None


"""BELOW IS THE CLASS FOR A PRIORITY SALE"""

class prioritysale:
    def __init__(self, n_q = 2, mc = 0.2, prices = (1.5, 0.5), np_random=None):
        self.n_q = n_q
        self.prices = prices
        self.lines = { (x): [] for x in range(n_q)}
        self.mc = mc
        self.total_profit = 0
        if np_random is None:
            self.np_random, _ = gym_np_random(None)
        else:
            self.np_random = np_random

    def launch(self, line):
        rocket = self.lines[line].pop(0)
        rate = self.prices[line]
        time = self.np_random.exponential(1/rocket.launch_time)
        
        revenue = rate*time
        profit = revenue - self.mc
        
        self.total_profit += profit
        return profit



        
