import os

import numpy as np
import ray
from ray import tune
from ray.rllib.policy.policy import Policy
from soccer_twos import EnvType

from utils import (
    RewardLoggingCallback,
    _find_free_base_port,
    create_rllib_env,
)


NUM_ENVS_PER_WORKER = 3
TOTAL_TIMESTEPS = 20_000_000
TOTAL_TIME_S = 43_000


class StationaryPolicy(Policy):
    def compute_actions(
        self,
        obs_batch,
        state_batches=None,
        prev_action_batch=None,
        prev_reward_batch=None,
        info_batch=None,
        episodes=None,
        **kwargs,
    ):
        actions = np.zeros((len(obs_batch), 3), dtype=np.int64)
        return actions, [], {}

    def learn_on_batch(self, samples):
        return {}

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass


def get_num_workers(default: int = 8) -> int:
    cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpus_per_task is not None:
        try:
            cpus = int(cpus_per_task)
            return max(1, cpus - 1)
        except ValueError:
            pass
    return default


def choose_base_port(num_workers: int, num_envs_per_worker: int) -> int:
    requested = os.environ.get("SOCCER_BASE_PORT")
    if requested is not None:
        return int(requested)

    total_envs = max(1, num_workers * num_envs_per_worker)
    block_size = max(64, total_envs + 8)

    return _find_free_base_port(
        start_port=15000,
        block_size=block_size,
        step=128,
        max_tries=200,
    )


if __name__ == "__main__":
    num_workers = get_num_workers(default=8)
    base_port = choose_base_port(num_workers, NUM_ENVS_PER_WORKER)

    print(f"Using num_workers={num_workers}")
    print(f"Using base_port={base_port}")

    ray_init_kwargs = {"include_dashboard": False}
    node_ip = os.environ.get("RAY_NODE_IP_ADDRESS")
    if node_ip:
        ray_init_kwargs["_node_ip_address"] = node_ip

    ray.init(**ray_init_kwargs)

    tune.registry.register_env("Soccer", create_rllib_env)

    temp_env = create_rllib_env(
        {
            "variation": EnvType.multiagent_player,
            "worker_id": 0,
            "base_port": base_port,
            "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            "use_reward_shaping": True,
        }
    )
    obs_space = temp_env.observation_space
    act_space = temp_env.action_space
    temp_env.close()

    analysis = tune.run(
        "PPO",
        name="PPO_MULTI_SINGLE_LEARNER",
        config={
            "num_gpus": 0,
            "num_workers": num_workers,
            "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            "num_cpus_for_driver": 1,
            "log_level": "INFO",
            "framework": "torch",
            "callbacks": RewardLoggingCallback,
            "multiagent": {
                "policies": {
                    "default": (None, obs_space, act_space, {}),
                    "stationary": (StationaryPolicy, obs_space, act_space, {}),
                },
                "policy_mapping_fn": tune.function(
                    lambda agent_id: "default" if agent_id == 0 else "stationary"
                ),
                "policies_to_train": ["default"],
            },
            "env": "Soccer",
            "env_config": {
                "variation": EnvType.multiagent_player,
                "use_reward_shaping": True,
                "base_port": base_port,
                "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            },
            "model": {
                "vf_share_layers": True,
                "fcnet_hiddens": [512],
            },
            "rollout_fragment_length": 500,
            "train_batch_size": 12000,
        },
        stop={
            "timesteps_total": TOTAL_TIMESTEPS,
            "time_total_s": TOTAL_TIME_S,
        },
        checkpoint_freq=50,
        checkpoint_at_end=True,
        local_dir="./ray_results",
    )

    best_trial = analysis.get_best_trial("episode_reward_mean", mode="max")
    print(best_trial)

    best_checkpoint = analysis.get_best_checkpoint(
        trial=best_trial,
        metric="episode_reward_mean",
        mode="max",
    )
    print(best_checkpoint)
    print("Done training")