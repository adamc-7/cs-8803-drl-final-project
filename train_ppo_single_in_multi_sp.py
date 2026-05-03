import os

import gym
import numpy as np
import ray
from ray import tune
from ray.rllib.agents.ppo import PPOTrainer
from ray.rllib.policy.policy import Policy
from soccer_twos import EnvType

from utils import (
    RewardLoggingCallback,
    _find_free_base_port,
    _load_opponent_policy,
    _load_policy_weights_from_checkpoint,
    create_rllib_env,
)

NUM_ENVS_PER_WORKER = 3
TOTAL_TIMESTEPS = 20_000_000
TOTAL_TIME_S = 40_000

# Frozen opponent checkpoint.
OPPONENT_CHECKPOINT_PATH = (
    "TODO"
)
OPPONENT_POLICY_ID = "default"

WARM_START_CHECKPOINT_PATH = (
    "TODO"
)
WARM_START_POLICY_ID = "default"


class StationaryPolicy(Policy):
    def __init__(self, observation_space, action_space, config):
        super().__init__(observation_space, action_space, config)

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
        if isinstance(self.action_space, gym.spaces.MultiDiscrete):
            action_dim = len(self.action_space.nvec)
            actions = np.zeros((len(obs_batch), action_dim), dtype=np.int64)
        elif isinstance(self.action_space, gym.spaces.Discrete):
            actions = np.zeros((len(obs_batch),), dtype=np.int64)
        else:
            raise ValueError(f"Unsupported action space: {self.action_space}")

        return actions, [], {}

    def learn_on_batch(self, samples):
        return {}

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass


class FrozenCheckpointPolicy(Policy):
    """
    Fixed opponent policy restored from a checkpoint.
    This policy never trains; it only serves actions.
    """

    def __init__(self, observation_space, action_space, config):
        super().__init__(observation_space, action_space, config)
        checkpoint_path = config["opponent_checkpoint_path"]
        flatten_branched = bool(config.get("flatten_branched", False))
        policy_id = config.get("opponent_policy_id", "default")

        self._frozen_policy = _load_opponent_policy(
            checkpoint_path,
            flatten_branched=flatten_branched,
            policy_id=policy_id,
        )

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
        return self._frozen_policy.compute_actions(
            obs_batch,
            state_batches=state_batches,
            prev_action_batch=prev_action_batch,
            prev_reward_batch=prev_reward_batch,
            info_batch=info_batch,
            episodes=episodes,
            **kwargs,
        )

    def learn_on_batch(self, samples):
        return {}

    def get_weights(self):
        return {}

    def set_weights(self, weights):
        pass


class WarmStartPPOTrainer(PPOTrainer):
    """
    PPOTrainer that copies policy weights into the current "default" policy
    at setup time, without doing a full trainer restore.
    """

    def setup(self, config):
        checkpoint_path = config.pop("warm_start_checkpoint_path", None)
        source_policy_id = config.pop("warm_start_policy_id", "default")
        flatten_branched = bool(
            config.pop("warm_start_flatten_branched", False)
        )

        super().setup(config)

        if not checkpoint_path:
            return

        weights = _load_policy_weights_from_checkpoint(
            checkpoint_path,
            flatten_branched=flatten_branched,
            policy_id=source_policy_id,
        )

        self.workers.local_worker().get_policy("default").set_weights(weights)
        self.workers.sync_weights()

        print(
            f"Warm-started policy 'default' from checkpoint "
            f"{checkpoint_path} (source policy id: {source_policy_id})"
        )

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
        WarmStartPPOTrainer,
        name="SINGLE_IN_MULTI_SP",
        config={
            "num_gpus": 0,
            "num_workers": num_workers,
            "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            "num_cpus_for_driver": 1,
            "log_level": "INFO",
            "framework": "torch",
            "callbacks": RewardLoggingCallback,
            # Warm-start config for the learner.
            "warm_start_checkpoint_path": WARM_START_CHECKPOINT_PATH,
            "warm_start_policy_id": WARM_START_POLICY_ID,
            "warm_start_flatten_branched": False,
            "multiagent": {
                "policies": {
                    "default": (None, obs_space, act_space, {}),
                    "stationary": (StationaryPolicy, obs_space, act_space, {}),
                    "opponent": (
                        FrozenCheckpointPolicy,
                        obs_space,
                        act_space,
                        {
                            "opponent_checkpoint_path": OPPONENT_CHECKPOINT_PATH,
                            "opponent_policy_id": OPPONENT_POLICY_ID,
                            "flatten_branched": False,
                        },
                    ),
                },
                "policy_mapping_fn": tune.function(
                    lambda agent_id: (
                        "default"
                        if agent_id == 0
                        else ("stationary" if agent_id == 1 else "opponent")
                    )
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
            "time_since_restore": TOTAL_TIME_S,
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