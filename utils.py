from random import uniform as randfloat
import copy
import math
import os
import pickle
import random
import socket
import time

import gym
import numpy as np
from gym import spaces
from ray import tune
from ray.rllib import MultiAgentEnv
from ray.rllib.agents.callbacks import DefaultCallbacks
from ray.rllib.agents.ppo import PPOTrainer
from ray.rllib.policy.policy import Policy
import soccer_twos


_opponent_policies = {}
_policy_weights_cache = {}

ACTION_BRANCH_SIZES = np.array([3, 3, 3], dtype=np.int64)



FIELD_HALF_X = 17.0
FIELD_HALF_Y = 7.25
FIELD_DIAG = math.hypot(2 * FIELD_HALF_X, 2 * FIELD_HALF_Y)
MAX_BALL_VX = 40.0
GAMMA = 0.99


# Callback for logging custom reward metrics
class RewardLoggingCallback(DefaultCallbacks):

    @staticmethod
    def _find_shaping_wrapper(base_env, env_index):
        env = None

        try:
            unwrapped = base_env.get_unwrapped()
            if isinstance(unwrapped, list) and env_index < len(unwrapped):
                env = unwrapped[env_index]
        except Exception:
            pass

        if env is None:
            try:
                env = base_env.envs[env_index]
            except Exception:
                return None

        while env is not None:
            if isinstance(env, RewardShapingWrapper):
                return env
            env = getattr(env, "env", None)

        return None

    def on_episode_end(
        self, *, worker, base_env, policies, episode, env_index, **kwargs
    ):
        wrapper = self._find_shaping_wrapper(base_env, env_index)
        if wrapper is not None:
            # Aggregate metrics
            episode.custom_metrics["base_reward"] = wrapper.ep_base_reward
            episode.custom_metrics["shaping_reward"] = wrapper.ep_shaping_reward
            episode.custom_metrics["shaped_reward"] = (
                wrapper.ep_base_reward + wrapper.ep_shaping_reward
            )

            # Agent-0-only metrics
            episode.custom_metrics["agent0_base_reward"] = wrapper.ep_agent0_base_reward
            episode.custom_metrics["agent0_shaping_reward"] = (
                wrapper.ep_agent0_shaping_reward
            )
            episode.custom_metrics["agent0_shaped_reward"] = (
                wrapper.ep_agent0_base_reward + wrapper.ep_agent0_shaping_reward
            )
        else:
            episode.custom_metrics["shaped_reward"] = episode.total_reward


class RLLibWrapper(gym.core.Wrapper, MultiAgentEnv):
    pass

# Reward shaping
class RewardShapingWrapper(gym.Wrapper):

    def __init__(self, env):
        super().__init__(env)

        self.proximity_weight = 0.1
        self.ball_vel_weight = 0.05
        self.move_to_ball_weight = 0.05

        self._prev_proximity = {}
        self._prev_ball_vel_potential = {}
        self._prev_move_to_ball = {}

        # Aggregate episode tracking
        self.ep_base_reward = 0.0
        self.ep_shaping_reward = 0.0

        # Agent-0-only episode tracking
        self.ep_agent0_base_reward = 0.0
        self.ep_agent0_shaping_reward = 0.0

    @staticmethod
    def _proximity_potential(player_pos, ball_pos):
        dist = np.linalg.norm(np.array(player_pos) - np.array(ball_pos))
        return -dist / FIELD_DIAG

    @staticmethod
    def _ball_vel_potential(ball_vx, sign):
        return float(np.clip(sign * ball_vx / MAX_BALL_VX, -1.0, 1.0))

    @staticmethod
    def _move_to_ball_potential(player_pos, ball_pos, player_vel):
        dx = ball_pos[0] - player_pos[0]
        dy = ball_pos[1] - player_pos[1]
        dist = math.hypot(dx, dy)
        speed = math.hypot(player_vel[0], player_vel[1])

        if dist < 1e-4 or speed < 1e-4:
            return 0.0

        cos_angle = (player_vel[0] * dx + player_vel[1] * dy) / (speed * dist)
        return float(np.clip(cos_angle, -1.0, 1.0))

    def _compute_shaping(self, player_id, player_pos, ball_pos, player_vel, ball_vel_x):
        sign = float(np.sign(1.5 - player_id))

        phi_prox = self._proximity_potential(player_pos, ball_pos)
        phi_bvel = self._ball_vel_potential(ball_vel_x, sign)
        phi_move = self._move_to_ball_potential(player_pos, ball_pos, player_vel)

        shaping = 0.0
        if player_id in self._prev_proximity:
            shaping += self.proximity_weight * (
                GAMMA * phi_prox - self._prev_proximity[player_id]
            )
            shaping += self.ball_vel_weight * (
                GAMMA * phi_bvel - self._prev_ball_vel_potential[player_id]
            )
            shaping += self.move_to_ball_weight * (
                GAMMA * phi_move - self._prev_move_to_ball[player_id]
            )

        self._prev_proximity[player_id] = phi_prox
        self._prev_ball_vel_potential[player_id] = phi_bvel
        self._prev_move_to_ball[player_id] = phi_move

        return float(shaping)

    def _step_multiagent(self, action):
        obs, reward, done, info = self.env.step(action)

        if info is None:
            info = {}

        ball_info = None
        if 0 in info and isinstance(info[0], dict):
            ball_info = info[0].get("ball_info")

        shaped_reward = {}
        step_base = 0.0
        step_shaping = 0.0

        agent0_base = 0.0
        agent0_shaping = 0.0

        for player_id, base_r in reward.items():
            base_r = float(base_r)
            shaping = 0.0

            player_info = None
            if player_id in info and isinstance(info[player_id], dict):
                player_info = info[player_id].get("player_info")

            if ball_info is not None and player_info is not None:
                shaping = self._compute_shaping(
                    player_id=player_id,
                    player_pos=player_info["position"],
                    ball_pos=ball_info["position"],
                    player_vel=player_info["velocity"],
                    ball_vel_x=ball_info["velocity"][0],
                )

            shaped_reward[player_id] = base_r + shaping
            step_base += base_r
            step_shaping += shaping

            if player_id == 0:
                agent0_base = base_r
                agent0_shaping = shaping

            if player_id not in info or not isinstance(info[player_id], dict):
                info[player_id] = {}
            info[player_id]["base_reward"] = base_r
            info[player_id]["shaping_reward"] = shaping
            info[player_id]["shaped_reward"] = base_r + shaping

        self.ep_base_reward += step_base
        self.ep_shaping_reward += step_shaping
        self.ep_agent0_base_reward += agent0_base
        self.ep_agent0_shaping_reward += agent0_shaping

        return obs, shaped_reward, done, info

    def _step_single_agent(self, action):
        obs, reward, done, info = self.env.step(action)

        if info is None:
            info = {}
        elif not isinstance(info, dict):
            info = dict(info)

        base_r = float(reward)
        shaping = 0.0

        ball_info = info.get("ball_info")
        player_info = info.get("player_info")

        if ball_info is not None and player_info is not None:
            shaping = self._compute_shaping(
                player_id=0,
                player_pos=player_info["position"],
                ball_pos=ball_info["position"],
                player_vel=player_info["velocity"],
                ball_vel_x=ball_info["velocity"][0],
            )

        shaped_r = base_r + shaping
        info["base_reward"] = base_r
        info["shaping_reward"] = shaping
        info["shaped_reward"] = shaped_r

        self.ep_base_reward += base_r
        self.ep_shaping_reward += shaping
        self.ep_agent0_base_reward += base_r
        self.ep_agent0_shaping_reward += shaping

        return obs, shaped_r, done, info

    def step(self, action):
        if isinstance(action, dict):
            return self._step_multiagent(action)
        return self._step_single_agent(action)

    def reset(self, **kwargs):
        self._prev_proximity.clear()
        self._prev_ball_vel_potential.clear()
        self._prev_move_to_ball.clear()

        self.ep_base_reward = 0.0
        self.ep_shaping_reward = 0.0
        self.ep_agent0_base_reward = 0.0
        self.ep_agent0_shaping_reward = 0.0

        return self.env.reset(**kwargs)


class IgnoreRestorePolicy(Policy):
    """
    Dummy policy used only so RLlib can restore checkpoints that contain
    extra policies we do not care about.
    """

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
            action_dim = len(self.action_space.nvec)
            actions = np.zeros((len(obs_batch), action_dim), dtype=np.int64)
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


class DummyEnv(gym.Env):
    """Single-agent dummy env for restoring single-agent checkpoints."""

    def __init__(self, flatten_branched=False, *args, **kwargs):
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(336,), dtype=np.float32
        )
        if flatten_branched:
            self.action_space = spaces.Discrete(int(np.prod(ACTION_BRANCH_SIZES)))
        else:
            self.action_space = spaces.MultiDiscrete(ACTION_BRANCH_SIZES)

    def reset(self):
        return self.observation_space.sample()

    def step(self, action):
        return self.observation_space.sample(), 0.0, True, {}


class DummyMultiAgentEnv(MultiAgentEnv):
    """Multi-agent dummy env for restoring multi-agent checkpoints."""

    def __init__(self, flatten_branched=False, *args, **kwargs):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(336,), dtype=np.float32
        )
        if flatten_branched:
            self.action_space = spaces.Discrete(int(np.prod(ACTION_BRANCH_SIZES)))
        else:
            self.action_space = spaces.MultiDiscrete(ACTION_BRANCH_SIZES)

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


def _dummy_obs_space():
    return spaces.Box(low=-np.inf, high=np.inf, shape=(336,), dtype=np.float32)


def _dummy_action_space(flatten_branched=False):
    if flatten_branched:
        return spaces.Discrete(int(np.prod(ACTION_BRANCH_SIZES)))
    return spaces.MultiDiscrete(ACTION_BRANCH_SIZES)


# For restoring model from checkpoint
def _make_restore_trainer(checkpoint_path, flatten_branched=False, target_policy_id="default"):
    config_dir = os.path.dirname(checkpoint_path)
    config_path = os.path.join(config_dir, "params.pkl")
    if not os.path.exists(config_path):
        config_path = os.path.join(config_dir, "../params.pkl")

    with open(config_path, "rb") as f:
        config = pickle.load(f)

    config = copy.deepcopy(config)

    config.pop("warm_start_checkpoint_path", None)
    config.pop("warm_start_policy_id", None)
    config.pop("warm_start_flatten_branched", None)

    config["num_workers"] = 0
    config["num_gpus"] = 0
    config["env_config"] = {"flatten_branched": flatten_branched}

    is_multiagent = bool(config.get("multiagent"))
    obs_space = _dummy_obs_space()
    act_space = _dummy_action_space(flatten_branched=flatten_branched)

    if is_multiagent:
        original_policy_ids = list(config["multiagent"]["policies"].keys())

        if target_policy_id not in original_policy_ids:
            raise ValueError(
                f"target_policy_id='{target_policy_id}' not found in checkpoint "
                f"policies: {original_policy_ids}"
            )

        rebuilt_policies = {}
        for pid in original_policy_ids:
            if pid == target_policy_id:
                rebuilt_policies[pid] = (None, obs_space, act_space, {})
            else:
                rebuilt_policies[pid] = (IgnoreRestorePolicy, obs_space, act_space, {})

        config["multiagent"] = {
            "policies": rebuilt_policies,
            "policy_mapping_fn": (
                lambda agent_id, *args, **kwargs: original_policy_ids[
                    agent_id % len(original_policy_ids)
                ]
            ),
            "policies_to_train": [target_policy_id],
        }

        dummy_env_name = (
            f"DummyMultiAgentEnv_{os.getpid()}_"
            f"{'flat' if flatten_branched else 'branched'}"
        )
        tune.registry.register_env(
            dummy_env_name,
            lambda env_cfg: DummyMultiAgentEnv(**(env_cfg or {})),
        )
    else:
        dummy_env_name = (
            f"DummyEnv_{os.getpid()}_"
            f"{'flat' if flatten_branched else 'branched'}"
        )
        tune.registry.register_env(
            dummy_env_name,
            lambda env_cfg: DummyEnv(**(env_cfg or {})),
        )

    config["env"] = dummy_env_name

    agent = PPOTrainer(env=dummy_env_name, config=config)
    agent.restore(checkpoint_path)
    return agent, is_multiagent


def _load_opponent_policy(
    checkpoint_path,
    flatten_branched=False,
    policy_id="default",
):
    cache_key = (
        os.path.abspath(checkpoint_path),
        bool(flatten_branched),
        policy_id,
    )
    if cache_key in _opponent_policies:
        return _opponent_policies[cache_key]

    agent, is_multiagent = _make_restore_trainer(
        checkpoint_path,
        flatten_branched=flatten_branched,
        target_policy_id=policy_id,
    )

    restore_policy_id = policy_id if is_multiagent else "default_policy"
    policy = agent.get_policy(restore_policy_id)
    if policy is None:
        raise ValueError(
            f"Could not find policy_id='{restore_policy_id}' in checkpoint "
            f"{checkpoint_path}"
        )

    _opponent_policies[cache_key] = policy
    return policy


def _load_policy_weights_from_checkpoint(
    checkpoint_path,
    flatten_branched=False,
    policy_id="default",
):
    """
    Restore only the weights of a policy from a checkpoint.
    This is the right tool for warm-starting a new trainer whose config
    differs from the checkpoint's original trainer config.
    """
    cache_key = (
        os.path.abspath(checkpoint_path),
        bool(flatten_branched),
        policy_id,
    )
    if cache_key in _policy_weights_cache:
        return copy.deepcopy(_policy_weights_cache[cache_key])

    agent, is_multiagent = _make_restore_trainer(
        checkpoint_path,
        flatten_branched=flatten_branched,
        target_policy_id=policy_id,
    )

    restore_policy_id = policy_id if is_multiagent else "default_policy"
    policy = agent.get_policy(restore_policy_id)
    if policy is None:
        raise ValueError(
            f"Could not find policy_id='{restore_policy_id}' in checkpoint "
            f"{checkpoint_path}"
        )

    weights = copy.deepcopy(policy.get_weights())
    _policy_weights_cache[cache_key] = weights
    return copy.deepcopy(weights)


# Port helpers
def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("", port))
            return True
        except OSError:
            return False


def _find_free_base_port(
    start_port: int = 15000,
    block_size: int = 64,
    step: int = 128,
    max_tries: int = 200,
) -> int:
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if step <= 0:
        raise ValueError("step must be positive")

    candidates = [start_port + i * step for i in range(max_tries)]

    rng = random.Random((os.getpid() << 16) ^ int(time.time() * 1e6))
    rng.shuffle(candidates)

    for base_port in candidates:
        last_port = base_port + block_size - 1
        if last_port > 65535:
            continue

        ok = True
        for port in range(base_port, last_port + 1):
            if not _port_is_free(port):
                ok = False
                break

        if ok:
            return base_port

    raise RuntimeError("Could not find a free base_port block")


def _resolve_worker_id(env_config, cfg: dict) -> int:
    if "worker_id" in cfg:
        return int(cfg["worker_id"])

    worker_index = int(getattr(env_config, "worker_index", 0))
    vector_index = int(getattr(env_config, "vector_index", 0))
    num_envs_per_worker = int(cfg.get("num_envs_per_worker", 1))

    if worker_index <= 0:
        return vector_index

    return (worker_index - 1) * num_envs_per_worker + vector_index


def create_rllib_env(env_config: dict = None):
    if env_config is None:
        env_config = {}

    cfg = dict(env_config)

    worker_index = int(getattr(env_config, "worker_index", 0))
    vector_index = int(getattr(env_config, "vector_index", 0))

    env_base_port = cfg.get("base_port", os.environ.get("SOCCER_BASE_PORT", 50039))
    base_port = int(env_base_port)

    worker_id = _resolve_worker_id(env_config, cfg)
    port = base_port + worker_id

    if not (0 <= port <= 65535):
        raise ValueError(
            f"Invalid port computed for Unity env: "
            f"base_port={base_port}, worker_id={worker_id}, port={port}"
        )

    cfg["base_port"] = base_port
    cfg["worker_id"] = worker_id

    if "opponent_checkpoint_path" in cfg:
        checkpoint_path = cfg.pop("opponent_checkpoint_path")
        flatten_branched = bool(cfg.get("flatten_branched", False))
        policy_id = cfg.pop("opponent_policy_id", "default")
        policy = _load_opponent_policy(
            checkpoint_path,
            flatten_branched=flatten_branched,
            policy_id=policy_id,
        )
        if flatten_branched:
            cfg["opponent_policy"] = lambda obs, *_: int(
                policy.compute_single_action(obs)[0]
            )
        else:
            cfg["opponent_policy"] = lambda obs, *_: np.asarray(
                policy.compute_single_action(obs)[0],
                dtype=np.int64,
            )

    print(f"Worker Index: {worker_index}")
    print(f"Vector Index: {vector_index}")
    print(f"Base Port: {base_port}")
    print(f"Worker Id: {worker_id}")
    print(f"Port: {port}")

    env = soccer_twos.make(**cfg)

    if cfg.get("use_reward_shaping", False):
        env = RewardShapingWrapper(env)

    if "multiagent" in cfg and not cfg["multiagent"]:
        return env

    return RLLibWrapper(env)


def sample_vec(range_dict):
    return [
        randfloat(range_dict["x"][0], range_dict["x"][1]),
        randfloat(range_dict["y"][0], range_dict["y"][1]),
    ]


def sample_val(range_tpl):
    return randfloat(range_tpl[0], range_tpl[1])


def sample_pos_vel(range_dict):
    _s = {}
    if "position" in range_dict:
        _s["position"] = sample_vec(range_dict["position"])
    if "velocity" in range_dict:
        _s["velocity"] = sample_vec(range_dict["velocity"])
    return _s


def sample_player(range_dict):
    _s = sample_pos_vel(range_dict)
    if "rotation_y" in range_dict:
        _s["rotation_y"] = sample_val(range_dict["rotation_y"])
    return _s