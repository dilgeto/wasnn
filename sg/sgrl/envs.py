"""Factory of vectorised environments (RLTools via _rlt_envs) with episode tracking.

Project tasks (`TASKS`): Acrobot, MountainCarDiscrete, CarTrack (racing car),
Bottleneck (5 agents) and BipedalWalker. Pendulum, AcrobotSwingup,
MountainCarContinuous and BipedalWalkerHardcore are also left.

Acrobot, MountainCarDiscrete and CarTrack have exactly the parameters of wann_snn (see csrc/rlt_envs.cpp).
"""
from __future__ import annotations

import numpy as np

try:
    from . import _rlt_envs
except ImportError as e:  # pragma: no cover
    raise ImportError("The environments module is not compiled: run scripts/build_envs.sh") from e

TASKS = ("Acrobot", "MountainCarDiscrete", "CarTrack", "Bottleneck", "BipedalWalker")
ENV_NAMES = (*TASKS, "Pendulum", "AcrobotSwingup", "MountainCarContinuous", "BipedalWalkerHardcore")

# Mountain Car in RLTools is continuous only (force in [-1, 1]). The discrete version is an
# adapter: action k in {0, 1, 2} -> force k-1 (left, nothing, right). The "MountainCarDiscrete" environment
# of _rlt_envs is wann_snn's (Gymnasium's MountainCar-v0: power 0.001, goal 0.5, -1 per step, 200 steps).
_DISCRETE = {"MountainCarDiscrete": ("MountainCarDiscrete", 3)}


# Potentials φ(s) for the training reward shaping (the same as wann_snn, computed from the
# observation). Acrobot: height of the tip, -cos θ1 - cos(θ1+θ2), with obs = (cos θ1, sin θ1, cos θ2, sin θ2, ...).
# MountainCarDiscrete: sin(3·position), with obs = (position, velocity). CarTrack has none (neither does wann_snn).
POTENTIALS = {
    "Acrobot": lambda o: -o[:, 0] - (o[:, 0] * o[:, 2] - o[:, 1] * o[:, 3]),
    "MountainCarDiscrete": lambda o: np.sin(3.0 * o[:, 0]),
}


class VecEnv:
    """Wrapper of `_rlt_envs.VecEnv`: actions, return and episode length.

    Useful attributes:
      obs_dim, act_dim  dimensions of the (joint) vector seen by the policy
      n_actions         number of actions if the task is discrete, otherwise 0 (act_dim is then 1)
      n_agents          >1 in multi-agent tasks: obs/actions are n_agents equal blocks and
                        the policy shares parameters across agents

    `step` receives (N, act_dim) (continuous: clipped to [-1, 1]; discrete: action indices) and
    returns (obs, reward, terminated, truncated, final_obs, finished), with `finished` a list
    of (return, length) of the episodes that have just ended.
    """

    def __init__(self, name: str, num_envs: int, seed: int = 0, num_threads: int = 1, max_steps: int = 0):
        if name not in ENV_NAMES:
            raise ValueError(f"environment {name!r}; options: {ENV_NAMES}")
        self.name, self.num_envs = name, num_envs
        base, self.n_actions = _DISCRETE.get(name, (name, 0))
        self._env = _rlt_envs.make(base, num_envs, seed, num_threads, max_steps)
        self.obs_dim, self.act_dim = self._env.obs_dim, self._env.act_dim
        self.n_agents = self._env.n_agents
        self.episode_step_limit = self._env.episode_step_limit
        self._ret = np.zeros(num_envs)
        self._len = np.zeros(num_envs, dtype=np.int64)

    def potential(self, obs: np.ndarray):
        """φ(s) of each environment from its observation, or None if the task defines no potential."""
        fn = POTENTIALS.get(self.name)
        return None if fn is None else fn(np.asarray(obs, dtype=np.float64))

    def reset(self, seed: int | None = None) -> np.ndarray:
        self._ret[:] = 0
        self._len[:] = 0
        return self._env.reset(seed)

    def step(self, actions: np.ndarray):
        if self.n_actions:
            actions = np.asarray(actions).reshape(self.num_envs, 1) - 1.0  # {0,1,2} -> {-1,0,1}
        obs, rew, term, trunc, final_obs = self._env.step(np.clip(actions, -1.0, 1.0))
        self._ret += rew
        self._len += 1
        done = term | trunc
        finished = [(float(self._ret[i]), int(self._len[i])) for i in np.flatnonzero(done)]
        self._ret[done] = 0
        self._len[done] = 0
        return obs, rew, term, trunc, final_obs, finished
