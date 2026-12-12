"""Shared pieces of the route E trainers: setup, replay buffer, simulator collection, evaluation and metrics."""
import json
import os
import time

import numpy as np
import torch

from . import core as C
from . import refs as RF
from . import simpool
from .fk import TorchFK

REPO = '/scratch/sy3535/code/SparrowWAM'
REFS = f'{REPO}/runs/E_data/refs_fs1.1.npz'


def setup(device='cuda', refs_path=None):
    from ..sim import env as E
    from ..sim.retarget import KeypointIK
    far = np.eye(4); far[:3, 3] = [3, 3, 0.1]
    ep = E.Episode([(1, far)], 0, **simpool.PHYS)
    fk = TorchFK(ep.m, ep.r, device)
    ik = KeypointIK(ep.m, ep.r)
    lo = torch.tensor(ik.lo, dtype=torch.float32, device=device)
    hi = torch.tensor(ik.hi, dtype=torch.float32, device=device)
    R = dict(np.load(refs_path or REFS, allow_pickle=True))
    refs = C.Refs(R, fk, device)
    split = {s: np.where(R['split'] == s)[0] for s in RF.ALL_SPLITS}
    return R, refs, split, lo, hi


class Buffer:
    """Ring buffer on the GPU, rows = time, columns = simulator slots. ep = -1 marks rows without a transition."""

    def __init__(self, rows, N, device='cuda'):
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=device)
        self.S, self.Cm, self.S1 = z(rows, N, C.S_DIM), z(rows, N, C.NQ), z(rows, N, C.S_DIM)
        self.tid, self.t = z(rows, N, dt=torch.long), z(rows, N, dt=torch.long)
        self.ep = torch.full((rows, N), -1, dtype=torch.long, device=device)
        self.rows, self.N, self.ptr, self.n = rows, N, 0, 0

    def add(self, s, cmd, s1, tid, t, ep, valid):
        r = self.ptr
        self.S[r], self.Cm[r], self.S1[r], self.tid[r], self.t[r] = s, cmd, s1, tid, t
        self.ep[r] = torch.where(valid, ep, torch.full_like(ep, -1))
        self.ptr = (r + 1) % self.rows
        self.n = min(self.n + 1, self.rows)

    def _rows(self, i):
        return (self.ptr - self.n + i) % self.rows

    def sample_windows(self, B, k):
        """B windows of k consecutive transitions of one episode: s0 (B,S), cmds (B,k,26), s1 (B,k,S), tid (B,)."""
        dev = self.S.device
        out = []
        need = B
        while need > 0:
            m = 2 * need + 64
            i = torch.randint(0, self.n - k + 1, (m,), device=dev)
            e = torch.randint(0, self.N, (m,), device=dev)
            rows = self._rows(i[:, None] + torch.arange(k, device=dev))
            eps = self.ep[rows, e[:, None]]
            ok = (eps >= 0).all(1) & (eps == eps[:, :1]).all(1)
            idx = ok.nonzero()[:, 0][:need]
            out.append((rows[idx], e[idx]))
            need -= len(idx)
        rows = torch.cat([o[0] for o in out]); e = torch.cat([o[1] for o in out])
        return self.S[rows[:, 0], e], self.Cm[rows, e[:, None]], self.S1[rows, e[:, None]], self.tid[rows[:, 0], e]

    def sample_states(self, B):
        dev = self.S.device
        out = []
        need = B
        while need > 0:
            m = 2 * need + 64
            r = self._rows(torch.randint(0, self.n, (m,), device=dev))
            e = torch.randint(0, self.N, (m,), device=dev)
            ok = (self.ep[r, e] >= 0).nonzero()[:, 0][:need]
            out.append((r[ok], e[ok]))
            need -= len(ok)
        r = torch.cat([o[0] for o in out]); e = torch.cat([o[1] for o in out])
        return self.S[r, e], self.tid[r, e], self.t[r, e]


class Collector:
    """Keeps every simulator slot in a training episode; one call = one control step for all slots."""

    def __init__(self, pool, refs, train_ids, lo, hi, device='cuda', seed=0):
        self.pool, self.refs, self.lo, self.hi, self.dev = pool, refs, lo, hi, device
        self.rng = np.random.default_rng(seed)
        N, W, E = pool.N, pool.W, pool.E
        # each worker serves a fixed subset of the training tasks (its compiled-model cache)
        self.wtasks = [train_ids[w::W] for w in range(W)]
        self.task_w = np.ones(len(refs.horizon))           # task sampling weights (return-based resets can edit)
        self.N = N
        self.tid = torch.zeros(N, dtype=torch.long, device=device)
        self.t = torch.zeros(N, dtype=torch.long, device=device)
        self.epi = torch.zeros(N, dtype=torch.long, device=device)
        self.next_ep = 0
        self.ret = torch.zeros(N, device=device)
        self.res_prev = torch.zeros(N, C.NQ, device=device)
        self.stats = []
        self.restart_all()

    def _pick(self, slot):
        ids = self.wtasks[slot // self.pool.E]
        w = self.task_w[ids]
        return int(self.rng.choice(ids, p=w / w.sum()))

    def restart_all(self):
        resets = np.array([self._pick(e) for e in range(self.N)])
        s, z0 = self.pool.step(np.zeros((self.N, C.NQ)), resets)
        self._begin(torch.arange(self.N, device=self.dev), resets, s, z0)

    def _begin(self, slots, tids_all, s_np, z0_np):
        """Start new episodes in `slots`; tids_all, s_np, z0_np are full-length (N,) arrays from the pool call."""
        s = torch.as_tensor(s_np, device=self.dev)
        z0 = torch.as_tensor(z0_np, device=self.dev)
        if not hasattr(self, 's'):
            self.s, self.z0 = s.clone(), z0.clone()
        self.s[slots] = s[slots]
        self.z0[slots] = z0[slots]
        self.tid[slots] = torch.as_tensor(np.asarray(tids_all), device=self.dev)[slots]
        self.t[slots] = 0
        self.epi[slots] = torch.arange(self.next_ep, self.next_ep + len(slots), device=self.dev)
        self.next_ep += len(slots)
        self.ret[slots] = 0
        self.res_prev[slots] = 0

    @torch.no_grad()
    def step(self, act_fn, buf, noise=0.1, pending=None):
        """act_fn(obs) -> a (N,26). Returns number of finished episodes."""
        refs = self.refs
        obs = C.policy_obs(C.add_obs_noise(self.s), refs, self.tid, self.t)
        a = act_fn(obs)
        if noise > 0:
            a = a + noise * torch.randn_like(a)
        self.last = dict(obs=obs, a=a)
        cmd = C.command(refs, self.tid, self.t, a, self.lo, self.hi)
        resets = np.full(self.N, -1)
        if pending is not None and len(pending):
            for e in pending:
                resets[e] = self._pick(e)
        s1_np, z0 = self.pool.step(cmd.cpu().numpy(), resets)
        s1 = torch.as_tensor(s1_np, device=self.dev)
        restarted = torch.as_tensor(resets >= 0, device=self.dev)
        res = C.residual(refs, self.tid, self.t, cmd)
        r, p, hard, info = C.reward(s1, refs, self.tid, self.t, res, self.res_prev)
        buf.add(self.s, cmd, s1, self.tid, self.t, self.epi, ~restarted)
        self.ret += torch.where(restarted, 0.0, r)
        self.t += 1
        self.res_prev = res
        lift = s1[:, 80] - self.z0
        done = (~restarted) & (hard | (self.t >= refs.horizon[self.tid]))
        self.last.update(r=r, hard=hard & ~restarted, done=done, valid=~restarted)
        for e in done.nonzero()[:, 0].tolist():
            self.stats.append((int(self.tid[e]), float(self.ret[e]), int(self.t[e]),
                               bool(self.t[e] >= refs.horizon[self.tid[e]]), float(lift[e])))
        self.s = s1
        if restarted.any():
            self._begin(restarted.nonzero()[:, 0], np.maximum(resets, 0), s1_np, z0)
        return done.nonzero()[:, 0].cpu().numpy()


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(pool, refs, task_ids, lo, hi, act_fn, device='cuda', record=False):
    """Deterministic rollouts of every task (full horizon, no early termination). Returns (summary, per-task)."""
    N, W, E = pool.N, pool.W, pool.E
    n = len(task_ids)
    if n > N:                                       # more tasks than simulator slots: evaluate in chunks
        per = []
        for c in range(0, n, N):
            per += evaluate(pool, refs, task_ids[c:c + N], lo, hi, act_fn, device)[1]
        return summarize(per)
    slots = np.array([(i % W) * E + (i // W) for i in range(n)])
    resets = np.full(N, -2); resets[slots] = task_ids
    s_np, z0 = pool.step(np.zeros((N, C.NQ)), resets)
    sl = torch.as_tensor(slots, device=device)
    tid = torch.as_tensor(task_ids, device=device)
    s = torch.as_tensor(s_np, device=device)[sl]
    z0 = torch.as_tensor(z0, device=device)[sl]
    T = int(refs.horizon[tid].max())
    t = torch.zeros(n, dtype=torch.long, device=device)
    res_prev = torch.zeros(n, C.NQ, device=device)
    logs = {k: torch.full((n, T), float('nan'), device=device) for k in ('e_op', 'e_oR', 'e_kp', 'e_ft', 'lift')}
    traj = []
    for step in range(T):
        alive = t < refs.horizon[tid]
        obs = C.policy_obs(s, refs, tid, t)
        cmd = C.command(refs, tid, t, act_fn(obs), lo, hi)
        cmds = np.zeros((N, C.NQ)); cmds[slots] = cmd.cpu().numpy()
        rs = np.full(N, -2); rs[slots[alive.cpu().numpy()]] = -1
        s1 = torch.as_tensor(pool.step(cmds, rs)[0], device=device)[sl]
        u, kp, Rp, pp, sd = C.geometry(s1, refs, tid)
        tt = torch.minimum(t, refs.horizon[tid] - 1)
        e_op = (u['op'] - refs.op_ref[tid, tt]).norm(dim=-1)
        e_oR = C.rot_angle(refs.oR_ref[tid, tt] @ u['oR'].transpose(-1, -2))
        dk = (kp - refs.kp_ref[tid, tt]).norm(dim=-1)
        for k, v in (('e_op', e_op), ('e_oR', e_oR), ('e_kp', dk.mean(-1)), ('e_ft', dk[:, C.TIPS].mean(-1)),
                     ('lift', u['op'][:, 2] - z0)):
            logs[k][alive, step] = v[alive]
        if record:
            traj.append(s1.cpu().numpy())
        s = torch.where(alive[:, None], s1, s)
        t = t + alive.long()
    L = {k: v.cpu().numpy() for k, v in logs.items()}
    per = [task_metrics(refs, int(task_ids[i]), *(L[k][i] for k in ('e_op', 'e_oR', 'e_kp', 'e_ft', 'lift')))
           for i in range(n)]
    return summarize(per, traj if record else None)


def task_metrics(refs, tid, eo, er, ek, ef, lift):
    """Per-task metrics from per-step errors (m, rad) and object lift (m) over the episode."""
    h = int(refs.horizon[tid])
    eo, er, ek, ef, lift = eo[:h], er[:h], ek[:h], ef[:h], lift[:h]
    ref_h = (refs.op_ref[tid, :h, 2] - refs.op_ref[tid, 0, 2]).cpu().numpy()
    moving = ref_h > 0.01                                        # frames after the reference object starts rising
    completed = bool((eo < 0.10).all() and (er < np.pi / 2).all())
    Et, Er, Ej, Eft = eo.mean() * 100, np.degrees(er.mean()), ek.mean() * 100, ef.mean() * 100
    return dict(task=tid, obj=int(refs.obj_id[tid]), lift_success=bool((lift[-15:] > 0.10).all()),
                max_lift=float(np.nanmax(lift)), completed=completed, Et=float(Et), Er=float(Er), Ej=float(Ej),
                Eft=float(Eft), Et_post=float(eo[moving].mean() * 100) if moving.any() else float('nan'),
                Er_post=float(np.degrees(er[moving].mean())) if moving.any() else float('nan'),
                mt_success=bool(completed and Et < 3 and Er < 30 and Ej < 8 and Eft < 6),
                dt_success=bool((eo < 0.10).all() and (er < np.radians(40)).all()))


def summarize(per, traj=None):
    keys = ['lift_success', 'mt_success', 'dt_success', 'completed', 'Et', 'Er', 'Ej', 'Eft', 'Et_post', 'Er_post']
    summ = {k: float(np.nanmean([p[k] for p in per])) for k in keys}
    summ['n'] = len(per)
    out = (summ, per)
    if traj is not None:
        out = out + (np.stack(traj, 1),)
    return out


def per_object(per):
    objs = sorted({p['obj'] for p in per})
    return {int(o): float(np.mean([p['lift_success'] for p in per if p['obj'] == o])) for o in objs}


class Logger:
    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.f = open(os.path.join(out, 'log.jsonl'), 'a')
        self.t0 = time.time()

    def __call__(self, **kw):
        kw['hours'] = (time.time() - self.t0) / 3600
        self.f.write(json.dumps(kw) + '\n'); self.f.flush()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}), flush=True)
