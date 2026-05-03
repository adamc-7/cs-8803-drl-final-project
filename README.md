# CS 8803 DRL Final Project

**Group 25:** Paul Barsa and Adam Cahall


PPO agents for the `soccer_twos` environment, trained with Ray RLlib. This repo contains three agent variants, each with its own training script and packaged agent directory.

## Agents

Each agent directory contains `agent_ray.py` and the `ray_results/` checkpoints.

### 1. Single agent vs. stationary opponents (`single_in_multi_agent/`)
Trained by [`train_ppo_single_in_multi.py`](train_ppo_single_in_multi.py). One learning policy controls a single player while the other three slots are filled by stationary policies.

### 2. Single agent vs. baseline opponents (`single_in_multi_sp_agent_v2/`)
Trained by [`train_ppo_single_in_multi_sp.py`](train_ppo_single_in_multi_sp.py). One learning policy controls a single player, while the other teammate is held stationary. The opponent agents both use the ceia baseline policy.

### 3. Multi-agent vs. baseline opponents (`multi_sp_agent_v2/`)
Trained by [`train_ppo_multi_sp.py`](train_ppo_multi_sp.py). The learning policy controls both teammates. The opponent agents both use the ceia baseline policy.



## Utilities

[`utils.py`](utils.py) contains shared training infrastructure including the **reward shaping code**, along with opponent-policy loading helpers, and the `RewardLoggingCallback` for logging custom metrics.
