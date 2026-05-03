import json
import os
from typing import Dict

import gym
import numpy as np
import ray
from gym import spaces
from ray import tune
from ray.rllib import MultiAgentEnv
from ray.rllib.policy.policy import Policy
from ray.tune.registry import get_trainable_cls

from soccer_twos import AgentInterface


ALGORITHM = "PPO"
CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "./ray_results/SINGLE_IN_MULTI_SP/PPO_Soccer_4b514_00000_0_2026-04-20_22-46-28/checkpoint_000673/checkpoint-673",
)
POLICY_NAME = "default"


class IgnoreRestorePolicy(Policy):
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
        if isinstance(self.action_space, spaces.MultiDiscrete):
            actions = np.zeros((len(obs_batch), len(self.action_space.nvec)), dtype=np.int64)
        elif isinstance(self.action_space, spaces.Discrete):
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

    def get_state(self):
        return {}

    def set_state(self, state):
        pass


class DummyMultiAgentEnv(MultiAgentEnv):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(336,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete([3, 3, 3])

    def reset(self):
        sample = self.observation_space.sample()
        return {0: sample, 1: sample, 2: sample, 3: sample}

    def step(self, action_dict):
        sample = self.observation_space.sample()
        obs = {0: sample, 1: sample, 2: sample, 3: sample}
        rew = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        done = {0: True, 1: True, 2: True, 3: True, "__all__": True}
        info = {0: {}, 1: {}, 2: {}, 3: {}}
        return obs, rew, done, info


class RayAgent(AgentInterface):
    def __init__(self, env: gym.Env):
        super().__init__()
        ray.init(ignore_reinit_error=True)

        config_dir = os.path.dirname(CHECKPOINT_PATH)

        json_path = os.path.join(config_dir, "params.json")
        if not os.path.exists(json_path):
            json_path = os.path.join(config_dir, "../params.json")

        if not os.path.exists(json_path):
            raise ValueError(
                "Could not find params.json in either the checkpoint dir or its parent directory!"
            )

        with open(json_path, "r") as f:
            saved = json.load(f)

        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(336,), dtype=np.float32)
        act_space = spaces.MultiDiscrete([3, 3, 3])

        policy_ids = list(saved["multiagent"]["policies"].keys())

        rebuilt_policies = {}
        for pid in policy_ids:
            if pid == POLICY_NAME:
                rebuilt_policies[pid] = (None, obs_space, act_space, {})
            else:
                rebuilt_policies[pid] = (IgnoreRestorePolicy, obs_space, act_space, {})

        config = {
            "framework": saved.get("framework", "torch"),
            "log_level": saved.get("log_level", "INFO"),
            "model": saved.get("model", {}),
            "num_workers": 0,
            "num_gpus": 0,
            "env": "DummyMultiAgentEnvEval",
            "env_config": {},
            "multiagent": {
                "policies": rebuilt_policies,
                "policy_mapping_fn": lambda agent_id, *args, **kwargs: policy_ids[
                    agent_id % len(policy_ids)
                ],
                "policies_to_train": [POLICY_NAME],
            },
        }

        tune.registry.register_env("DummyMultiAgentEnvEval", lambda *_: DummyMultiAgentEnv())

        cls = get_trainable_cls(ALGORITHM)
        agent = cls(env=config["env"], config=config)
        agent.restore(CHECKPOINT_PATH)

        self.policy = agent.get_policy(POLICY_NAME)
        if self.policy is None:
            raise ValueError(f"Could not load policy '{POLICY_NAME}' from checkpoint.")

    def act(self, observation: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        actions = {}
        for player_id in observation:
            actions[player_id], *_ = self.policy.compute_single_action(observation[player_id])
        return actions