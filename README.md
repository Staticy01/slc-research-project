The following repository is a project completed for the Capstone course in the University of Central Florida's Business Analytics Master's program. The project concerns determining a pricing strategy for multi-user Space Launch Complexes (SLCs) in Cape Canaveral, Florida.

Two price formats are tested through the use of reinforcement learning agents: a queuing-based priority auction where the order of launches is determined by rental-price bids and a priority-pricing format where queues that pay the higher entry price are cleared first.

Through the use of Proximal Policy Optimization (PPO), bidding firms are trained to find the optimal bidding strategy in the face of competing firms, and a SLC owner is trained to control prices dynamically based on the length of priority queues.