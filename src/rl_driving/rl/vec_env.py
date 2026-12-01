"""Many envs in a few worker processes: an SB3 VecEnv that sends one message per worker per step.

Why: SB3's SubprocVecEnv runs one env per process and exchanges one message per env per step. On this VM
each exchange costs ~1 ms of waiting (a sleeping process takes long to wake up), about as much as the env
step itself, and the main process handles them one after another: 8 envs gave ~950 steps/s in total, no
more than one env alone (measured 2026-12-01). Here each worker process steps `envs_per_worker` envs in a
row per message, so that fixed cost is shared by all of them.

Behaves like SubprocVecEnv for PPO: auto-reset when an episode ends, with the last observation in
info['terminal_observation'] and info['TimeLimit.truncated'] set for time-limit endings (PPO then
bootstraps the value instead of treating the end as final), and seeds/options passed on reset.
"""
import multiprocessing as mp

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv


def _wait(remote, spin=True):
    """Wait for a message by polling in a busy loop instead of sleeping in recv(): see the module docstring."""
    if spin:
        while not remote.poll():
            pass


def _worker(remote, parent_remote, make_env_wrapper, n_envs):
    parent_remote.close()
    envs = [make_env_wrapper.var() for _ in range(n_envs)]
    while True:
        _wait(remote)
        cmd, data = remote.recv()
        if cmd == 'step':
            obs, rews, dones, infos = [], [], [], []
            for env, action in zip(envs, data):
                o, r, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                info['TimeLimit.truncated'] = truncated and not terminated
                if done:
                    info['terminal_observation'] = o
                    o, reset_info = env.reset()
                    env._last_reset_info = reset_info
                obs.append(o); rews.append(r); dones.append(done); infos.append(info)
            remote.send((np.stack(obs), np.array(rews, dtype=np.float32), np.array(dones), infos))
        elif cmd == 'reset':
            seeds, options = data
            out = [env.reset(seed=s, options=o) for env, s, o in zip(envs, seeds, options)]
            remote.send((np.stack([o for o, _ in out]), [i for _, i in out]))
        elif cmd == 'env_method':
            name, args, kwargs, idx = data
            remote.send([getattr(envs[i], name)(*args, **kwargs) for i in idx])
        elif cmd == 'get_attr':
            name, idx = data
            remote.send([getattr(envs[i], name) for i in idx])
        elif cmd == 'set_attr':
            name, value, idx = data
            for i in idx:
                setattr(envs[i], name, value)
            remote.send(None)
        elif cmd == 'spaces':
            remote.send((envs[0].observation_space, envs[0].action_space))
        elif cmd == 'close':
            for env in envs:
                env.close()
            remote.close()
            break


class BatchedSubprocVecEnv(VecEnv):
    """n_workers processes x envs_per_worker envs each = num_envs envs."""

    def __init__(self, make_env, n_workers, envs_per_worker, start_method='forkserver'):
        self.n_workers, self.per = n_workers, envs_per_worker
        ctx = mp.get_context(start_method)
        self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(n_workers)])
        self.processes = []
        for work_remote, remote in zip(work_remotes, self.remotes):
            p = ctx.Process(target=_worker, args=(work_remote, remote, CloudpickleWrapper(make_env), envs_per_worker),
                            daemon=True)
            p.start()
            self.processes.append(p)
            work_remote.close()
        self.remotes[0].send(('spaces', None))
        observation_space, action_space = self.remotes[0].recv()
        super().__init__(n_workers * envs_per_worker, observation_space, action_space)
        self.waiting = False
        self.closed = False

    def _split(self, items):
        return [items[w * self.per:(w + 1) * self.per] for w in range(self.n_workers)]

    def step_async(self, actions):
        for remote, chunk in zip(self.remotes, self._split(list(actions))):
            remote.send(('step', chunk))
        self.waiting = True

    def step_wait(self):
        results = []
        for remote in self.remotes:
            _wait(remote)
            results.append(remote.recv())
        self.waiting = False
        obs = np.concatenate([r[0] for r in results])
        rews = np.concatenate([r[1] for r in results])
        dones = np.concatenate([r[2] for r in results])
        infos = [info for r in results for info in r[3]]
        return obs, rews, dones, infos

    def reset(self):
        seeds = list(self._seeds) if self._seeds else [None] * self.num_envs
        options = list(self._options) if self._options else [{}] * self.num_envs
        for remote, s, o in zip(self.remotes, self._split(seeds), self._split(options)):
            remote.send(('reset', (s, [opt or None for opt in o])))
        results = [remote.recv() for remote in self.remotes]
        self.reset_infos = [i for r in results for i in r[1]]
        self._reset_seeds()
        self._reset_options()
        return np.concatenate([r[0] for r in results])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.processes:
            p.join()
        self.closed = True

    def _by_worker(self, indices):
        indices = self._get_indices(indices)
        groups = {}
        for i in indices:
            groups.setdefault(i // self.per, []).append(i % self.per)
        return groups

    def _call(self, cmd, make_data, indices):
        groups = self._by_worker(indices)
        for w, idx in groups.items():
            self.remotes[w].send((cmd, make_data(idx)))
        return [x for w in groups for x in self.remotes[w].recv() or []]

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self._call('env_method', lambda idx: (method_name, method_args, method_kwargs, idx), indices)

    def get_attr(self, attr_name, indices=None):
        return self._call('get_attr', lambda idx: (attr_name, idx), indices)

    def set_attr(self, attr_name, value, indices=None):
        self._call('set_attr', lambda idx: (attr_name, value, idx), indices)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))
