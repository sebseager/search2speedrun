"""Environments split over worker processes, stepped in lockstep through pipes.

Workers are forked, so create the VecEnv before any CUDA call in the parent. A spawned worker would
re-import the training script (and torch) and hold about 580 MB instead of a few tens of MB.
"""
from __future__ import annotations

import atexit
import multiprocessing as mp

import numpy as np

from .env import SmlEnv


def _worker(conn, env_kwargs: list[dict]) -> None:
    envs = [SmlEnv(**kw) for kw in env_kwargs]
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs = [e.reset() for e in envs]
            conn.send((np.stack([o["grid"] for o in obs]), np.stack([o["vec"] for o in obs]),
                       sum(e.emulated for e in envs)))
        elif cmd == "step":
            grids, vecs, rews, dones, ends, frames, nf = [], [], [], [], [], 0, []
            for i, (e, a) in enumerate(zip(envs, data)):
                f0 = e.emulated
                o, r, d, info = e.step(int(a))
                if d:
                    info["trace"] = list(e.trace) if info["cleared"] else None
                    info["actions"] = list(e.actions) if info["cleared"] else None
                    ends.append((i, info))
                    o = e.reset()
                frames += e.emulated - f0
                grids.append(o["grid"])
                vecs.append(o["vec"])
                rews.append(r)
                dones.append(d)
                nf.append(info["n_frames"])
            conn.send((np.stack(grids), np.stack(vecs), np.array(rews, np.float32),
                       np.array(dones, np.bool_), ends, frames, np.array(nf, np.int64)))
        elif cmd == "set":  # set an attribute on every env, for example pre_weights
            for e in envs:
                setattr(e, data[0], data[1])
            conn.send(None)
        elif cmd == "set_each":  # one value per env of this worker, in order
            for e, v in zip(envs, data[1]):
                setattr(e, data[0], v)
            conn.send(None)
        elif cmd == "sum":  # sum a counter over every env, for example replayed
            conn.send(sum(getattr(e, data) for e in envs))
        elif cmd == "get":  # an attribute of every env, in order
            conn.send([getattr(e, data) for e in envs])
        elif cmd == "close":
            conn.close()
            return


class VecEnv:
    """Environments split over worker processes, stepped in lockstep through pipes."""

    def __init__(self, n: int, workers: int, seed: int, per_env: list[dict] | None = None, **env_kwargs):
        """per_env: optional list of n dicts of env arguments that override env_kwargs for env j (global
        index j = worker * (n // workers) + i), for example a start_state per env."""
        if n % workers:
            raise ValueError("num_envs must be a multiple of workers")
        self.n, self.per = n, n // workers
        ctx = mp.get_context("fork")
        self.conns, self.procs = [], []
        for w in range(workers):
            kws = [dict(env_kwargs, seed=seed * 100_003 + w * self.per + i,
                        **(per_env[w * self.per + i] if per_env else {})) for i in range(self.per)]
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, kws), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        atexit.register(self._kill)  # also on SIGTERM, which ppo.main turns into a normal exit

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        res = [c.recv() for c in self.conns]
        return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                sum(r[2] for r in res))

    def step(self, actions: np.ndarray):
        """(grids, vecs, rewards, dones, ends, frames emulated in total, frames of each env's step)."""
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.per:(w + 1) * self.per]))
        res = [c.recv() for c in self.conns]
        ends = [(w * self.per + i, info) for w, r in enumerate(res) for i, info in r[4]]
        return (np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res]),
                np.concatenate([r[2] for r in res]), np.concatenate([r[3] for r in res]),
                ends, sum(r[5] for r in res), np.concatenate([r[6] for r in res]))

    def set_attr(self, name: str, value) -> None:
        for c in self.conns:
            c.send(("set", (name, value)))
        for c in self.conns:
            c.recv()

    def set_attr_each(self, name: str, values: list) -> None:
        """Set env j's attribute to values[j]."""
        for w, c in enumerate(self.conns):
            c.send(("set_each", (name, values[w * self.per:(w + 1) * self.per])))
        for c in self.conns:
            c.recv()

    def get_attr(self, name: str) -> list:
        """Env j's attribute, for j = 0..n-1."""
        for c in self.conns:
            c.send(("get", name))
        return [v for c in self.conns for v in c.recv()]

    def sum_attr(self, name: str):
        for c in self.conns:
            c.send(("sum", name))
        return sum(c.recv() for c in self.conns)

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)
        self._kill()

    def _kill(self):
        for p in self.procs:
            if p.is_alive():
                p.terminate()
