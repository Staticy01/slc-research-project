   

import basic_auction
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
# ent_coef = 0.3
# vf_coef = .3
# clip_coef = 0.1
# gamma = 0.95
# batch_size = 64
# total_episodes = 30_000
# max_cycles = 100

# # Dictionary of parameters and LaTeX macro names
# params = {
#     "clipcoef": clip_coef,
#     "vfcoef": vf_coef,
#     "entcoef": ent_coef,
#     "gamma": gamma,
#     "batchsize": batch_size,
#     "episodes": total_episodes,
#     "maxcycles": max_cycles,
# }


# # Write to LaTeX file
# with open("../../Paper/Param.tex", "w") as f:
#     for name, value in params.items():
#         f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")

#Setting up environment
env = basic_auction.BaseAucEnv()


def auc_PPO(
    device = torch.device("cpu"),
    ent_coef = 0.2,
    vf_coef = .5,
    clip_coef = 0.2,
    gamma = 0.95,
    batch_size = 64,
    total_episodes = 10_000,
    max_cycles = 100,
    minibatch_size = 16,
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
    kl_history = []
    """ TRAINING LOGIC """
    # train for n number of episodes
    for episode in tqdm(range(total_episodes // batch_size)):
        # Initialize batch storage
        batch_obs = []
        batch_actions = []
        batch_logprobs = []
        batch_rewards = []
        batch_values = []
        
        # Collect batch of episodes
        for _ in range(batch_size):
            # Single-step episode
            obs, _ = env.reset()
            obs = batchify_obs(obs, device)
            
            # Get actions
            actions, logprobs, _, values = agent.get_action_and_value(obs)
            
            # Step environment
            _, rewards, terms, truncs, infos = env.step(unbatchify(actions, env))
            rewards = batchify(rewards, device)
            
            # Store experience
            batch_obs.append(obs)
            batch_actions.append(actions)
            batch_logprobs.append(logprobs)
            batch_rewards.append(rewards)
            batch_values.append(values.flatten())
            
            # Track metrics
            seller_reward.append(sum(env.seller_revenue))
            bidder_reward.append(rewards.mean().item())
        
        # Convert to tensors
        b_obs = torch.cat(batch_obs)  # shape: (batch_size*num_agents, obs_dim)
        b_actions = torch.cat(batch_actions)
        b_logprobs = torch.cat(batch_logprobs)
        b_rewards = torch.cat(batch_rewards)
        b_values = torch.cat(batch_values)
        
        # Calculate advantages (just reward - value for one-shot game)
        b_advantages = b_rewards - b_values.detach()
        b_returns = b_advantages + b_values
        
        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        
        # PPO Optimization (unchanged from your original)
        b_index = np.arange(len(b_obs))
        clip_fracs = []
        approx_kl_list = []
        
        for repeat in range(3):  # Number of epochs
            np.random.shuffle(b_index)
            for start in range(0, len(b_obs), minibatch_size):
                end = start + minibatch_size
                batch_index = b_index[start:end]
                
                # ... [rest of your PPO update code] ...
                
        # Logging and monitoring
        if episode % 100 == 0:
            test_vals = torch.tensor([
                [5, 0.2],  # [num_bidders, valuation]
                [5, 0.5],
                [5, 0.8]
            ], dtype=torch.float32).to(device)
            with torch.no_grad():
                test_bids = agent.get_action_and_value(test_vals)[0]
            print(f"Test bids: 0.2->{test_bids[0].item():.2f}, 0.5->{test_bids[1].item():.2f}, 0.8->{test_bids[2].item():.2f}")
            seller_reward.append(sum(env.seller_revenue))    

        
        # # Calculate returns directly (single step)
        # rb_returns = b_rewards  # For one-shot games, returns are just immediate rewards

        # # Calculate advantages (reward - baseline)
        # rb_advantages = b_rewards - b_values.detach()

        # # Normalize advantages if desired
        # rb_advantages = (rb_advantages - rb_advantages.mean()) / (rb_advantages.std() + 1e-8)

        # # Track average reward
        # avg_bid_reward = b_rewards.mean().item()
        # bidder_reward.append(avg_bid_reward)


        # After batch collection:
        b_obs = torch.cat(batch_obs)
        b_actions = torch.cat(batch_actions)
        b_logprobs = torch.cat(batch_logprobs)
        b_rewards = torch.cat(batch_rewards)
        b_values = torch.cat(batch_values)
        
        # Detach all necessary tensors before optimization
        b_obs = b_obs.detach()
        b_actions = b_actions.detach()
        b_logprobs = b_logprobs.detach()
        b_values = b_values.detach()
        
        # Calculate advantages and returns (detached)
        b_advantages = b_rewards - b_values
        b_returns = b_rewards.clone()
        
        # Normalize advantages
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)
        
        # PPO Optimization
        b_index = np.arange(len(b_obs))
        clip_fracs = []
        approx_kl_list = []

    
        for repeat in range(3):
            # shuffle the indices we use to access the data
            np.random.shuffle(b_index)
            for start in range(0, len(b_obs), minibatch_size):
                # select the indices we want to train on
                end = start + minibatch_size
                batch_index = b_index[start:end]

                optimizer.zero_grad()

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
                

                # Policy loss
                pg_loss1 = -advantages * ratio
                pg_loss2 = -advantages * torch.clamp(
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

        #print(f"Training episode {episode}")
    #     print(f"Episode Length: {end_step}")
    #     # print("")
    #     # # print(f"Value Loss: {v_loss.item()}")
    #     # # print(f"Policy Loss: {pg_loss.item()}")
    #     # # print(f"Old Approx KL: {old_approx_kl.item()}")
    #     # # print(f"Approx KL: {approx_kl.item()}")
    #     # # print(f"Clip Fraction: {np.mean(clip_fracs)}")
    #     # # print(f"Explained Variance: {explained_var.item()}")
    #     # for i, agent_name in enumerate(env.possible_agents):
    #     #     print(f"Episodic Return for {agent_name}: {total_episodic_return[i]:.2f}")
        
    #     print("\n-------------------------------------------\n")

        
    # print("="*10)
    # print("\nNow running the trained agent\n\n -----------------")

    

    """Plot the revenue generated from the auction"""

    # plt.plot(range(1, total_episodes+1), seller_reward)
    # plt.title("Total Seller Rewards During Training")
    # plt.xlabel("Episode Number")
    # plt.ylabel("Revenue")
    # plt.show()
    
    def get_moving_avgs(arr, window, convolution_mode):
        return np.convolve(
            np.array(arr).flatten(),
            np.ones(window),
            mode=convolution_mode
        ) / window

    rolling_length = 250
    plt.figure(figsize=(8,6))
    plt.title("Auction PPO KL-Divergence")
    plt.xlabel("Episode")

    kl_moving_average = get_moving_avgs(
        kl_history,
        rolling_length,
        "valid"
    )
    plt.plot(range(len(kl_moving_average)), kl_moving_average)
    plt.ylabel("KL Divergence")
    plt.show()

    return agent
    

""" RENDER THE POLICY """



env = basic_auction.BaseAucEnv()
agent = auc_PPO(clip_coef=0.2, env=env, total_episodes=200_000)

device = torch.device("cpu")
seller_revenue = []
#agent.eval()
data = {
    "agent_id": [],
    "num_bidders": [],
    "episode": [],
    "bid": [],
    'value': [],
}

with torch.no_grad():
    # render 20 episodes out
    for episode in range(1000):
        #env.seller_revenue = []
        obs, infos = env.reset(seed=None)
        obs = batchify_obs(obs, device)            
        terms = [False]
        truncs = [False]
        while env.agents:
            actions, logprobs, _, values = agent.get_action_and_value(obs)
            
            for i, agent_id in enumerate(env.agents):
                current_obs = obs[i].cpu().numpy()
                data['bid'].append(actions[i].item() * env.action_scale)
                data["agent_id"].append(agent_id)
                data["episode"].append(episode+1)
                data["num_bidders"].append(len(env.agents))
                data['value'].append(current_obs[1])
                

            obs, rewards, terms, truncs, infos = env.step(unbatchify(actions, env))
            if not obs:
                break
            obs = batchify_obs(obs, device)
            terms = [terms[a] for a in terms]
            truncs = [truncs[a] for a in truncs]
        seller_revenue.append(sum(env.seller_revenue))
    

#print({k: len(v) for k, v in data.items()})

df = pd.DataFrame(data)

#df["project_type"] = np.where(df["urgency"] == 0.1, "satellite",  "AstralBody")

#print(df.head())

N = len(env.possible_agents)

x = np.linspace(0, 1, 100)

possible_values = [round(v, 2) for v in x]

optimal_bid = [(N - 1)/ N * v for v in possible_values]


def bid_group(grouping):
    return df.groupby(grouping)['bid'].mean().reset_index()



avg_by_value = bid_group(['value'])


plt.figure(figsize=(10, 6))

plt.plot(avg_by_value['value'], avg_by_value['bid'], alpha=0.7, label='Learned Strategy')
plt.plot(possible_values, optimal_bid, color='green', linestyle='--', label='Bayes-Nash Expectation')
plt.plot(possible_values, possible_values, linestyle=':', label='True Values', color='b')
#plt.scatter(df['value'], df['bid'])
plt.title('Bid Amount vs Bidder Valuation')
plt.legend()
plt.xlabel('Value')
plt.ylabel('Average Bid Amount')
plt.grid(False)
plt.tight_layout()
plt.savefig("../../Figures/Bid-by-value.pdf")





