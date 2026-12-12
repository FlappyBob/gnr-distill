"""Vectorised CPU MuJoCo for route E: worker processes, each simulating a block of environment slots.

Every slot runs one reference task (scene = all objects of the DexYCB sequence, physics as rollout.CTRL_DEFAULT).
Per call the main process sends one joint command per slot and, for slots to (re)start, a task id; a restarted slot
returns its settled initial state instead of stepping. States follow core.SL (S=96).

Memory: a built scene costs about 0.5 GB of RAM (measured 2026-11-04 on refs_fs1.1_aug4), and a worker keeps every scene
it has built unless max_models caps it. The training collectors pin a fixed task subset to each worker, so there the
cache is bounded by that subset. Callers that spread many tasks over all workers (rollouts of every scene) must pass
max_models and give each worker contiguous rows (repeats of a task on one worker), or the pool grows until the machine
runs out of RAM: on 2026-11-03 the GNR seed rollouts (32 workers, round-robin rows, no cap) reached 888 GB.
"""
import collections
import ctypes
import gc
import multiprocessing as mp
import os

import numpy as np

PHYS = dict(hand_kp=3.0, friction=1.5, adapter=0.10, solref=[0.005, 1])
# solref enables the contact override, so every contact uses opt.o_friction (default sliding 1.0) and the geom
# friction above has no effect. SPARROW_FRICTION_SCALE (default 1) scales the sliding part of opt.o_friction.
FRICTION_SCALE = float(os.environ.get('SPARROW_FRICTION_SCALE', '1'))


def _release_memory():
    gc.collect()
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)          # hand the freed model buffers back to the OS
    except OSError:
        pass


def _worker(conn, refs_path, n_slots, max_models=None):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    from ..sim import env as E
    from . import refs as RF
    R = dict(np.load(refs_path, allow_pickle=True))
    cache = collections.OrderedDict()                    # task id -> built scene, least recently used first
    slots = [None] * n_slots

    def model(tid):
        if tid in cache:
            cache.move_to_end(tid)
            return cache[tid]
        objs, k = RF.task_objects(R, tid)
        ep = E.Episode(objs, k, **PHYS)
        ep.m.opt.o_friction[:2] = ep.m.opt.o_friction[:2] * FRICTION_SCALE
        q0 = R['q0'][tid]
        ep.reset(q0, settle=0.3)
        dof = ep.m.jnt_dofadr[ep.m.joint(f'obj{k}_free').id]
        cache[tid] = dict(ep=ep, qpos=ep.d.qpos.copy(), qvel=ep.d.qvel.copy(), warm=ep.d.qacc_warmstart.copy(),
                          q0=q0.copy(), body=ep.obj_body[k], dof=dof, z0=float(ep.z0))
        if max_models is not None and len(cache) > max_models:
            busy = {id(sl['c']) for sl in slots if sl is not None}    # scenes a slot still runs stay
            idle = [t for t, c in cache.items() if t != tid and id(c) not in busy]
            for t in idle[:len(cache) - max_models]:
                del cache[t]
            _release_memory()
        return cache[tid]

    def state(sl):
        c, d = sl['c'], sl['d']
        r = c['ep'].r
        oR = d.xmat[c['body']].reshape(3, 3)
        w = d.qvel[c['dof']:c['dof'] + 6]
        return np.concatenate([d.qpos[r.q], d.qvel[r.dof], sl['qc'], d.xpos[c['body']], oR.ravel(), w[:3], oR @ w[3:]])

    while True:
        msg = conn.recv()
        if msg[0] == 'close':
            break
        if msg[0] == 'step':
            cmds, resets = msg[1], msg[2]
            out = np.zeros((n_slots, 96), np.float32)
            z0 = np.zeros(n_slots, np.float32)
            for e in range(n_slots):                      # a restarting slot keeps its scene only for the same task
                if resets[e] >= 0 and slots[e] is not None and slots[e]['tid'] != resets[e]:
                    slots[e] = None
            for e in range(n_slots):
                if resets[e] == -2:                       # idle slot: no step, report its last state
                    pass
                elif resets[e] >= 0:
                    c = model(int(resets[e]))
                    d = slots[e]['d'] if slots[e] is not None and slots[e]['c'] is c else mujoco.MjData(c['ep'].m)
                    mujoco.mj_resetData(c['ep'].m, d)
                    d.qpos[:] = c['qpos']; d.qvel[:] = c['qvel']; d.qacc_warmstart[:] = c['warm']
                    d.ctrl[c['ep'].r.act] = c['q0']
                    mujoco.mj_forward(c['ep'].m, d)
                    slots[e] = dict(c=c, d=d, qc=c['q0'].copy(), tid=int(resets[e]))
                elif slots[e] is not None:
                    sl = slots[e]; c, d = sl['c'], sl['d']
                    ep, m = c['ep'], c['ep'].m
                    q_to = np.asarray(cmds[e], np.float64)
                    q_from = sl['qc']
                    ff = ep.tau * (q_to - q_from) * E.CTRL_HZ
                    for i in range(ep.substeps):
                        a = (i + 1) / ep.substeps
                        d.ctrl[ep.r.act] = (1 - a) * q_from + a * q_to + ff
                        mujoco.mj_step(m, d)
                    sl['qc'] = q_to
                if slots[e] is not None:
                    out[e] = state(slots[e]); z0[e] = slots[e]['c']['z0']
            conn.send((out, z0))
        elif msg[0] == 'render':
            pass


class SimPool:
    def __init__(self, refs_path, n_workers=32, slots_per_worker=32, max_models=None):
        """max_models: scenes each worker keeps built (least recently used go first; scenes in use always stay)."""
        self.W, self.E = n_workers, slots_per_worker
        self.N = n_workers * slots_per_worker
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for _ in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, refs_path, slots_per_worker, max_models), daemon=True)
            p.start(); self.conns.append(a); self.procs.append(p)
            b.close()                                     # a dead worker (e.g. OOM-killed) then raises EOFError, not a hang

    def worker_of(self, slot):
        return slot // self.E

    def step(self, cmds, resets):
        """cmds (N,26), resets (N,) int (-1 = step, -2 = idle, >= 0 = restart on that task).
        Returns states (N,96) float32, z0 (N,)."""
        cmds = np.asarray(cmds, np.float64)
        for w, c in enumerate(self.conns):
            c.send(('step', cmds[w * self.E:(w + 1) * self.E], resets[w * self.E:(w + 1) * self.E]))
        res = [c.recv() for c in self.conns]
        return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])

    def close(self):
        for c in self.conns:
            try:
                c.send(('close',))
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=5)
