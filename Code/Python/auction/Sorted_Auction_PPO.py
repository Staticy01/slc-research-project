"""This Script is a heavily modified version of an example PPO script from

This is meant to mimic a CleanRL PPO implementation for a multi-agent environment.

https://pettingzoo.farama.org/tutorials/cleanrl/implementing_PPO/

Credited author: Jet (https://github.com/jjshoots)
"""

import auction_env_v0

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd


class Agent(nn.Module):
    def __init__(self, obs_dim, num_actions):
        super().__init__()

        self.network = nn.Sequential(
            self._layer_init(nn.Linear(obs_dim, 128)),
            nn.Tanh(),
            self._layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
            self._layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
        )
        self.actor = self._layer_init(nn.Linear(128, num_actions), std=0.01)
        self.critic = self._layer_init(nn.Linear(128, 1))
    
    def _layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer
    
    def get_value(self, x):
        return self.critic(self.network(x))
    
    def get_action_and_value(self, x, action=None):
        hidden = self.network(x)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)


def batchify_obs(obs, device):
    """Converts PZ style observations to batch of torch arrays (non-image version)."""
    obs = np.stack([obs[a] for a in obs], axis=0)  # (batch, obs_dim)
    obs = torch.tensor(obs, dtype=torch.float32).to(device)
    return obs

def batchify(x, device):
    """Converts PZ style returns to batch of torch arrays."""
    # convert to list of np arrays
    x = np.stack([x[a] for a in x], axis=0)

    if x.dtype == np.object_:
        x = x.astype(np.float32)

    # convert to torch
    x = torch.tensor(x).to(device)

    return x


def unbatchify(x, env):
    """Converts np array to PZ style arguments."""
    x = x.cpu().numpy()
    x = {a: x[i] for i, a in enumerate(env.agents)}

    return x

#ALGO PARAMS
# device = torch.device("cpu")
ent_coef = 0.3
vf_coef = .3
clip_coef = 0.1
gamma = 0.95
batch_size = 64
total_episodes = 30_000
max_cycles = 100

# Dictionary of parameters and LaTeX macro names
params = {
    "clipcoef": clip_coef,
    "vfcoef": vf_coef,
    "entcoef": ent_coef,
    "gamma": gamma,
    "batchsize": batch_size,
    "episodes": total_episodes,
    "maxcycles": max_cycles,
}


# # Write to LaTeX file
# with open("../../Paper/Param.tex", "a") as f:
#     for name, value in params.items():
#         f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")

#Setting up environment
env = auction_env_v0.SortAucEnv(launches_per_agent=5)


def auc_PPO(
    
    device = torch.device("cpu"),
    ent_coef = 0.3,
    vf_coef = .2,
    clip_coef = 0.2,
    gamma = 0.95,
    batch_size = 128,
    total_episodes = 20_000,
    max_cycles = 100,
    seed = None,

    #Setting up environment
    env = env,
    
    ):
    num_agents = len(env.possible_agents)
    num_actions = env.action_space(env.possible_agents[0]).n
    observation_size = np.prod(env.observation_space(env.possible_agents[1]).shape)


    """ LEARNER SETUP """
    agent = Agent(num_actions=num_actions, obs_dim=observation_size).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=0.001, eps=1e-5)
    

    """ ALGO LOGIC: EPISODE STORAGE"""
    
    
    seller_reward = []
    bidder_reward = []
    episode_exits = []
    kl_history = []
    """ TRAINING LOGIC """
    # train for n number of episodes
    for episode in tqdm(range(total_episodes), desc="Training", unit="episode"):
        end_step = 0
        total_episodic_return = np.zeros(num_agents, dtype=np.float32)
        rb_obs, rb_actions, rb_logprobs, rb_rewards, rb_terms, rb_values = [], [], [], [], [], []
        total_exits = 0
        # collect an episode
        with torch.no_grad():
            # collect observations and convert to batch of torch tensors
            next_obs, info = env.reset(seed=seed)
            # reset the episodic return
            #total_episodic_return = 0

            # each episode has num_steps
            for step in range(0, max_cycles):
                # rollover the observation
                obs = batchify_obs(next_obs, device)
                
                # get action from the agent
                actions, logprobs, _, values = agent.get_action_and_value(obs)
                
                

                # execute the environment and log data
                next_obs, rewards, terms, truncs, infos = env.step(
                    unbatchify(actions, env)
                )

                # add to episode storage
                rb_obs.append(obs)
                rb_rewards.append(batchify(rewards, device))
                rb_terms.append(batchify(terms, device))
                rb_actions.append(actions)
                rb_logprobs.append(logprobs)
                rb_values.append(values.flatten())
                # compute episodic return
                
                total_episodic_return += rb_rewards[step].cpu().numpy()

                #Calculate number of exits
                
                total_exits += sum(info.get("exit", 0) for info in infos.values())
                

                # if we reach termination or truncation, end
                if any([terms[a] for a in terms]) or any([truncs[a] for a in truncs]):
                    end_step = step
                    break
            seller_reward.append(sum(env.seller_revenue))    
            episode_exits.append(total_exits)
        
        #Convert Lists into torch-usable tensors
        rb_obs       = torch.stack(rb_obs)       # shape: (T, num_agents, obs_dim)
        rb_rewards   = torch.stack(rb_rewards)   # shape: (T, num_agents)
        rb_terms     = torch.stack(rb_terms)
        rb_actions   = torch.stack(rb_actions)
        rb_logprobs  = torch.stack(rb_logprobs)
        rb_values    = torch.stack(rb_values)
        
        avg_bid_reward = rb_rewards.mean().cpu().item()
        bidder_reward.append(avg_bid_reward)

        # bootstrap value if not done
        with torch.no_grad():
            rb_advantages = torch.zeros_like(rb_rewards).to(device)
           
            for t in reversed(range(end_step)):
                not_dones = 1.0 - rb_terms[t+1].int()
                delta = (
                    rb_rewards[t]
                    + gamma * rb_values[t + 1] * not_dones
                    - rb_values[t]
                )
                rb_advantages[t] = delta + gamma * gamma * rb_advantages[t + 1]
            rb_returns = rb_advantages + rb_values

        # convert our episodes to batch of individual transitions
        b_obs = torch.flatten(rb_obs[:end_step], start_dim=0, end_dim=1)
        b_logprobs = torch.flatten(rb_logprobs[:end_step], start_dim=0, end_dim=1)
        b_actions = torch.flatten(rb_actions[:end_step], start_dim=0, end_dim=1)
        b_returns = torch.flatten(rb_returns[:end_step], start_dim=0, end_dim=1)
        b_values = torch.flatten(rb_values[:end_step], start_dim=0, end_dim=1)
        b_advantages = torch.flatten(rb_advantages[:end_step], start_dim=0, end_dim=1)

        # Optimizing the policy and value network
        b_index = np.arange(len(b_obs))
        clip_fracs = []
        approx_kl_list = []
        for repeat in range(3):
            # shuffle the indices we use to access the data
            np.random.shuffle(b_index)
            for start in range(0, len(b_obs), batch_size):
                # select the indices we want to train on
                end = start + batch_size
                batch_index = b_index[start:end]

                _, newlogprob, entropy, value = agent.get_action_and_value(
                    b_obs[batch_index], b_actions.long()[batch_index]
                )
                logratio = newlogprob - b_logprobs[batch_index]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clip_fracs += [
                        ((ratio - 1.0).abs() > clip_coef).float().mean().item()
                    ]
                    approx_kl_list.append(approx_kl)

                # normalize advantaegs
                advantages = b_advantages[batch_index]
                advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )

                # Policy loss
                pg_loss1 = -b_advantages[batch_index] * ratio
                pg_loss2 = -b_advantages[batch_index] * torch.clamp(
                    ratio, 1 - clip_coef, 1 + clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                value = value.flatten()
                v_loss_unclipped = (value - b_returns[batch_index]) ** 2
                v_clipped = b_values[batch_index] + torch.clamp(
                    value - b_values[batch_index],
                    -clip_coef,
                    clip_coef,
                )
                v_loss_clipped = (v_clipped - b_returns[batch_index]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - ent_coef * entropy_loss + v_loss * vf_coef

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        kl_history.append(np.mean(approx_kl_list))

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y


    
    def get_moving_avgs(arr, window, convolution_mode):
        return np.convolve(
            np.array(arr).flatten(),
            np.ones(window),
            mode=convolution_mode
        ) / window


    
    # Smooth over a 5 episode window
    rolling_length = 750
    fig, axs = plt.subplots(ncols=2, figsize=(10, 4))
    plt.title("Examining Agent Convergence While Training")
    plt.xlabel("Episode")


    axs[0].set_title("Policy KL Divergence")
    kl_moving_average = get_moving_avgs(
        kl_history,
        rolling_length,
        "valid"
    )
    axs[0].plot(range(len(kl_moving_average)), kl_moving_average)
    axs[0].set_ylabel("KL Divergence")

    axs[1].set_title("Number of Bidders Exiting")
    exit_bidder_moving_average = get_moving_avgs(
        episode_exits,
        rolling_length,
        "same"
    )
    axs[1].plot(range(len(exit_bidder_moving_average)), exit_bidder_moving_average)
    axs[1].set_ylabel("Number of Exits")

    plt.tight_layout()
    plt.savefig("../../Figures/Revenue-rewards.pdf")
        

    return agent
    
    
""" RENDER THE POLICY """

launches_per_agent = 5
total_episodes = 20_000

env = auction_env_v0.SortAucEnv(launches_per_agent=launches_per_agent )
agent = auc_PPO(env=env, 
                seed = 42,
                total_episodes=total_episodes,
                #batch_size= 128
                  )

device = torch.device("cpu")
seller_revenue = []
#agent.eval()
data = {
    "agent_id": [],
    'project_type': [],
    "launch_time": [],
    "urgency": [],
    "num_bidders": [],
    "episode": [],
    "bid": [],
}

# Run the learned policy for 1000 episodes

eval_episodes = 1_000

with torch.no_grad():
    # render 20 episodes out
    for episode in range(eval_episodes):
        #env.seller_revenue = []
        obs, infos = env.reset(seed=None)
        obs = batchify_obs(obs, device)            
        terms = [False]
        truncs = [False]
        while env.agents:
            actions, logprobs, _, values = agent.get_action_and_value(obs)
            
            for i, agent_id in enumerate(env.agents):
                current_obs = obs[i].cpu().numpy()
                data['project_type'].append(env.bidders[agent_id].project)
                data['urgency'].append(current_obs[1])
                data['launch_time'].append(current_obs[2])
                data['bid'].append(actions[i].item() * env.action_scale)
                data["agent_id"].append(agent_id)
                data["episode"].append(episode+1)
                data["num_bidders"].append(len(env.agents))
                

            obs, rewards, terms, truncs, infos = env.step(unbatchify(actions, env))
            if not obs:
                break
            obs = batchify_obs(obs, device)
            terms = [terms[a] for a in terms]
            truncs = [truncs[a] for a in truncs]
        seller_revenue.append(sum(env.seller_revenue))
    

df = pd.DataFrame(data)



def bid_group(grouping):
    return df.groupby(grouping)['bid'].mean().reset_index()



avg_by_launch_and_type = bid_group(['launch_time', 'project_type'])


plt.figure(figsize=(10, 6))

for project_type in avg_by_launch_and_type['project_type'].unique():
    subset = avg_by_launch_and_type[avg_by_launch_and_type['project_type'] == project_type]
    plt.plot(subset['launch_time'], subset['bid'], label=project_type, alpha=0.7)
#the below line plots the individual bids for debugging
#plt.scatter(df['launch_time'], df['bid'])
plt.title('Bid Amount vs Launch Time by Project Type')
plt.xlabel('Launch Time')
plt.ylabel('Average Bid Amount')
plt.legend(title='Project Type')
plt.grid(False)
plt.tight_layout()
plt.savefig("../../Figures/Bid-by-time.pdf")






avg_by_bids = bid_group('num_bidders')

plt.figure(figsize=(10,6))
plt.bar(avg_by_bids['num_bidders'], avg_by_bids['bid'])
plt.title("Bid Amount Based on number of Buyers")
plt.xlabel("Number of Buyers")
plt.ylabel("Average Bid Amount")
plt.savefig("../../Figures/NumberOfBuyers.pdf")


# Calculate average bid by project type

avg_bid_by_project = bid_group('project_type')

# Plot bar chart
plt.figure(figsize=(8, 5))
plt.bar(avg_bid_by_project["project_type"], avg_bid_by_project["bid"], facecolor='none', edgecolor='black')
plt.title("Average Bid by Project Type")
plt.xlabel("Project Type")
plt.ylabel("Average Bid")
plt.grid(False)
plt.savefig("../../Figures/Bid-by-project-type.pdf")



# Average bid by launch urgency

avg_by_urg = bid_group('urgency')

plt.figure(figsize=(8, 5))
plt.plot(avg_by_urg["urgency"], avg_by_urg["bid"])
plt.title("Average Bid by Urgency")
plt.xlabel("Urgency Level")
plt.ylabel("Average Bid")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig("../../Figures/Bid-by-urgency.pdf")

def get_moving_avgs(arr, window, convolution_mode):
    return np.convolve(
        np.array(arr).flatten(),
        np.ones(window),
        mode=convolution_mode
    ) / window

# Smooth over a 5 episode window
rolling_length = 100
plt.figure(figsize=(8, 5))
plt.title("Seller Revenue")
plt.xlabel("Episode")
rev_moving_average = get_moving_avgs(
    seller_revenue,
    rolling_length,
    "valid"
)
plt.plot(range(len(rev_moving_average)), rev_moving_average)
plt.ylabel("Reward")
plt.grid(False)
plt.savefig('../../Figures/Seller-revenue.pdf')
