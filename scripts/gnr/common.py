"""Generative Neural Retargeting (Gao et al., arXiv 2610.12440) on our MuJoCo setup: shared pieces.

Retargeting target: a full-episode joint-command sequence u_{0:T-1} (26 = UR10e 6 + Wuji 20) for one DexYCB scene,
executed open loop from the scene's settled initial state. Reference: the pure keypoint-IK commands q_ref of the
(opened, x1.15) human hand (route E refs; replayed as is it lifts 0%). GNR is a conditional flow-matching model of the
residual u - q_ref given the reference (q_ref + recorded target-object trajectory) and the scene's object points; its
seed data are successful closed-loop rollouts of the route E PPO tracker (whose executed commands replay exactly).
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

E_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, E_ROOT)
sys.path.insert(0, os.path.join(E_ROOT, 'scripts', 'tracker'))

REPO = '/scratch/sy3535/code/SparrowWAM'
REFS = f'{REPO}/runs/E_data/refs_fs1.1_aug4.npz'
CAN = f'{REPO}/data/dexycb_proc/dexycb.npz'
# Dataset switch (2026-12-01): GNR_DATA=taco uses the TACO tool-use references built by scripts/gnr/taco/taco.py
# build (same schema, tools = object ids 22+); success is then tool tracking instead of the 10 cm lift.
DATA = os.environ.get('GNR_DATA', 'dexycb')
TACO_DIR = '/scratch/sy3535/code/GNR/out/taco'
if DATA == 'taco':
    REFS, CAN = f'{TACO_DIR}/refs_taco.npz', f'{TACO_DIR}/can_pts.npz'
    os.environ.setdefault('SPARROW_SURF', f'{TACO_DIR}/surface.npz')
TRACK_MEAN, TRACK_END = 0.03, 0.05           # TACO success: mean tool position error < 3 cm, last 15 steps < 5 cm
from sparrowwam.tracker import core as C, lib  # noqa: E402  (after SPARROW_SURF: core reads it at import)
TP = 104                                    # padded sequence length (horizon <= 101, divisible by 4)
N_PTS = 128                                  # points per object (every 4th of can_pts)


# ----------------------------------------------------------------------------- simulation
@torch.no_grad()
def run(pool, refs, tids, lo, hi, cmd_fn, dev='cuda', ret_obj=False, ret_state=False, act_noise=0.0, noise_seed=0):
    """Roll every row of tids (task ids, repeats allowed) for its full horizon. cmd_fn(s, tid, t, rows) -> (n,26)
    joint commands (rows = global row indices). Returns commands (n,T,26) and target lift (n,T) (nan past horizon);
    with ret_obj also the target-object positions (n,T,3); with ret_state (last) the states (n,T+1,96) s_0..s_T
    (frozen past the horizon) and the initial object heights z0 (n,).
    act_noise k > 0: actuation noise added to every executed command, AR(1) with coefficient 0.9 (correlation time
    ~10 steps = 0.33 s) and stationary std k x the route E action scale (arm 0.05 rad, hand 0.25 rad); CM keeps the
    policy's noise-free commands."""
    ng = torch.Generator(device=dev).manual_seed(noise_seed)
    nsd = act_noise * C.ALPHA.to(dev)
    N, W, E = pool.N, pool.W, pool.E
    tids = np.asarray(tids)
    T = int(refs.horizon.max())
    CM = np.zeros((len(tids), T, C.NQ), np.float32)
    LF = np.full((len(tids), T), np.nan, np.float32)
    OP = np.full((len(tids), T, 3), np.nan, np.float32) if ret_obj else None
    ST = np.zeros((len(tids), T + 1, C.S_DIM), np.float32) if ret_state else None
    Z0 = np.zeros(len(tids), np.float32)
    for a in range(0, len(tids), N):
        b = min(a + N, len(tids)); n = b - a
        per = -(-n // W)                         # contiguous rows per worker: repeats of a task share one built scene
        slots = np.array([(i // per) * E + i % per for i in range(n)])
        resets = np.full(N, -2); resets[slots] = tids[a:b]
        s_np, z0 = pool.step(np.zeros((N, C.NQ)), resets)
        sl = torch.as_tensor(slots, device=dev)
        tid = torch.as_tensor(tids[a:b], device=dev)
        rows = torch.arange(a, b, device=dev)
        s = torch.as_tensor(s_np, device=dev)[sl]
        z0 = torch.as_tensor(z0, device=dev)[sl]
        hz = refs.horizon[tid]
        eps = torch.randn(n, C.NQ, device=dev, generator=ng) * nsd
        Z0[a:b] = z0.cpu().numpy()
        if ret_state:
            ST[a:b, 0] = s.cpu().numpy()
        for t in range(int(hz.max())):
            tt = torch.full((n,), t, dtype=torch.long, device=dev)
            alive = (tt < hz).cpu().numpy()
            cmd = torch.clamp(cmd_fn(s, tid, tt, rows), lo, hi)       # the policy's command (recorded in CM)
            exe = cmd
            if act_noise > 0:
                if t > 0:
                    eps = 0.9 * eps + math.sqrt(1 - 0.81) * nsd * torch.randn(n, C.NQ, device=dev, generator=ng)
                exe = torch.clamp(cmd + eps, lo, hi)                       # what the actuators receive
            cmds = np.zeros((N, C.NQ)); cmds[slots] = exe.cpu().numpy()
            rs = np.full(N, -2); rs[slots[alive]] = -1
            s1 = torch.as_tensor(pool.step(cmds, rs)[0], device=dev)[sl]
            CM[a:b, t] = cmd.cpu().numpy()
            LF[a:b, t] = np.where(alive, (s1[:, C.SL['op']][:, 2] - z0).cpu().numpy(), np.nan)
            if ret_obj:
                OP[a:b, t] = np.where(alive[:, None], s1[:, C.SL['op']].cpu().numpy(), np.nan)
            s = torch.where(torch.as_tensor(alive, device=dev)[:, None], s1, s)
            if ret_state:
                ST[a:b, t + 1] = s.cpu().numpy()
        if ret_state:
            ST[a:b, int(hz.max()) + 1:] = ST[a:b, int(hz.max()):int(hz.max()) + 1]
    out = (CM, LF) + ((OP,) if ret_obj else ())
    return out + (ST, Z0) if ret_state else out


def success(LF, horizon, OP=None, ref_op=None):
    """DexYCB: lift success as everywhere in the project: target > 10 cm up for the last 15 control steps.
    TACO (GNR_DATA=taco; needs OP (n,T,3) and ref_op (n,T,3)): the tool follows its recorded trajectory, mean position
    error < TRACK_MEAN and every one of the last 15 steps < TRACK_END (each clip ends >= 5 cm above its start, so a
    tool left on the table fails)."""
    if DATA != 'taco':
        return np.array([bool((lf[:h][-15:] > 0.10).all()) for lf, h in zip(LF, horizon)])
    assert OP is not None and ref_op is not None, 'TACO success needs object trajectories (run(..., ret_obj=True))'
    return track_err(OP, ref_op, horizon)[0]


def track_err(OP, ref_op, horizon):
    """Per row: TACO success, mean and final-15-step max tool position error (m)."""
    e = np.linalg.norm(OP - ref_op[:, :OP.shape[1]], axis=-1)
    mean = np.array([np.nanmean(x[:h]) for x, h in zip(e, horizon)])
    end = np.array([np.nanmax(x[:h][-15:]) for x, h in zip(e, horizon)])
    return (mean < TRACK_MEAN) & (end < TRACK_END), mean, end


def pass_at(c, n, k):
    """Unbiased pass@k from n samples with c successes (per scene arrays), averaged over scenes."""
    out = []
    for ci, ni in zip(c, n):
        out.append(1.0 if ni - ci < k else 1.0 - math.comb(ni - ci, k) / math.comb(ni, k))
    return float(np.mean(out))


# ----------------------------------------------------------------------------- conditioning
def rot6(R):
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def conditions(R, can_pts, stats=None):
    """Per-scene condition tensors (numpy): seq (n,TP,37) = normalised q_ref | target position | target rot6 | t/100 |
    valid; pts (n,6*N_PTS,4) = object points at the initial poses (table frame, normalised) | target flag; pm mask."""
    n, T = R['q_ref'].shape[:2]
    hz = R['horizon']
    valid = (np.arange(TP)[None] < hz[:, None]).astype(np.float32)
    pad = lambda x: np.concatenate([x, np.repeat(x[:, -1:], TP - T, 1)], 1)
    q = pad(R['q_ref'].astype(np.float32))
    op = pad(R['obj_ref'][:, :, :3, 3].astype(np.float32))
    oR = pad(rot6(R['obj_ref'][:, :, :3, :3]).astype(np.float32))
    can = can_pts[:, ::512 // N_PTS].astype(np.float32)
    P = np.zeros((n, 6 * N_PTS, 4), np.float32); pm = np.zeros((n, 6 * N_PTS), bool)
    for i in range(n):
        for j in range(int(R['n_obj'][i])):
            M = R['obj_init'][i, j]
            sl = slice(j * N_PTS, (j + 1) * N_PTS)
            P[i, sl, :3] = can[R['obj_ids'][i, j]] @ M[:3, :3].T + M[:3, 3]
            P[i, sl, 3] = float(j == R['target'][i]); pm[i, sl] = True
    if stats is None:
        tr = np.isin(R['split'], ['train', 'train_aug'])
        m = valid[tr].astype(bool)
        stats = dict(q_mu=q[tr][m].mean(0), q_sd=q[tr][m].std(0) + 1e-3, p_mu=op[tr][m].mean(0),
                     p_sd=op[tr][m].std(0) + 1e-3, pts_mu=P[tr][pm[tr]][:, :3].mean(0))
    P[..., :3] = np.where(pm[..., None], (P[..., :3] - stats['pts_mu']) / 0.2, 0)
    seq = np.concatenate([(q - stats['q_mu']) / stats['q_sd'], (op - stats['p_mu']) / stats['p_sd'], oR,
                          np.broadcast_to(np.arange(TP, dtype=np.float32)[None, :, None] / 100, (n, TP, 1)),
                          valid[..., None]], -1)
    return dict(seq=seq.astype(np.float32), pts=P, pm=pm, valid=valid), stats


def load_scenes(stats=None):
    R = dict(np.load(REFS, allow_pickle=True))
    can = np.load(CAN)['can_pts']
    cond, stats = conditions(R, can, stats)
    return R, cond, stats


def seed_rows(R, seed_dir, splits=('train', 'train_aug'), max_scenes=None, rng_seed=0):
    """Successful seed rollouts of the given splits: task ids (M,) and padded command sequences (M,TP,26).
    max_scenes: keep only the rollouts of that many randomly chosen scenes (seed-data scaling ablation)."""
    S = np.load(os.path.join(seed_dir, 'seed.npz'))
    sel = S['success'] & (S['kind'] < 2) & np.isin(R['split'][S['tid']], list(splits))
    if max_scenes:
        sc = np.unique(S['tid'][sel])
        keep = np.random.default_rng(rng_seed).choice(sc, min(max_scenes, len(sc)), replace=False)
        sel &= np.isin(S['tid'], keep)
    U = S['cmd'][sel]
    U = np.concatenate([U, np.repeat(U[:, -1:], TP - U.shape[1], 1)], 1)
    return S['tid'][sel], U


def q_ref_pad(R):
    q = R['q_ref'].astype(np.float32)
    return np.concatenate([q, np.repeat(q[:, -1:], TP - q.shape[1], 1)], 1)


# ----------------------------------------------------------------------------- model
class Res(nn.Module):
    def __init__(self, ci, co, cd, k=5):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.GroupNorm(8, co), nn.Mish())
        self.b2 = nn.Sequential(nn.Conv1d(co, co, k, padding=k // 2), nn.GroupNorm(8, co), nn.Mish())
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cd, 2 * co))
        self.skip = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, c):
        g, b = self.film(c)[:, :, None].chunk(2, 1)
        return self.b2(self.b1(x) * (1 + g) + b) + self.skip(x)


class UNet1d(nn.Module):
    """Temporal U-Net with FiLM conditioning (Diffusion Policy's ConditionalUnet1D layout)."""

    def __init__(self, ci, co, cd, widths=(128, 256, 512)):
        super().__init__()
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = ci
        for i, w in enumerate(widths):
            last = i == len(widths) - 1
            self.down.append(nn.ModuleList([Res(c, w, cd), Res(w, w, cd),
                                            nn.Identity() if last else nn.Conv1d(w, w, 3, 2, 1)]))
            c = w
        self.mid = nn.ModuleList([Res(c, c, cd), Res(c, c, cd)])
        for w in reversed(widths[:-1]):
            self.up.append(nn.ModuleList([Res(2 * c, w, cd), Res(w, w, cd), nn.ConvTranspose1d(w, w, 4, 2, 1)]))
            c = w
        self.out = nn.Sequential(nn.Conv1d(c, c, 5, padding=2), nn.GroupNorm(8, c), nn.Mish(), nn.Conv1d(c, co, 1))

    def forward(self, x, c):
        h = []
        for r1, r2, dn in self.down:
            x = r2(r1(x, c), c)
            h.append(x)
            x = dn(x)
        for r in self.mid:
            x = r(x, c)
        for r1, r2, up in self.up:
            x = up(r2(r1(torch.cat([x, h.pop()], 1), c), c))
        return self.out(x)


class PointEnc(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4, 64), nn.Mish(), nn.Linear(64, 128), nn.Mish(), nn.Linear(128, 256))
        self.out = nn.Linear(256, d)

    def forward(self, p, m):
        return self.out(self.mlp(p).masked_fill(~m[..., None], -1e4).max(1).values)


class GNR(nn.Module):
    """Conditional flow model over a (L, x_dim) sequence. Defaults = the paper's GNR (26-D residual over the padded
    episode). Extensions (off by default, old checkpoints load unchanged):
      x_dim > 26     joint world-action generation: extra channels = normalised object-position offsets
      n_label > 0    success-label conditioning (index n_label = null label, for classifier-free guidance)
      d_state > 0    state conditioning (closed-loop chunk model; s_in = state feature size)"""

    def __init__(self, c_seq=37, d_pts=128, widths=(128, 256, 512), x_dim=C.NQ, n_label=0, d_state=0, s_in=0):
        super().__init__()
        self.f = nn.Parameter(torch.randn(64) * 4, requires_grad=False)       # random Fourier features of tau
        self.temb = nn.Sequential(nn.Linear(128, 256), nn.Mish(), nn.Linear(256, 256))
        self.pts = PointEnc(d_pts)
        self.x_dim, self.n_label = x_dim, n_label
        self.lab = nn.Embedding(n_label + 1, 64) if n_label else None
        self.st = nn.Sequential(nn.Linear(s_in, 256), nn.Mish(), nn.Linear(256, d_state)) if d_state else None
        cd = 256 + d_pts + (64 if n_label else 0) + d_state
        self.net = UNet1d(x_dim + c_seq, x_dim, cd, widths)

    def cond(self, pts, pm, label=None, state=None):
        g = [self.pts(pts, pm)]
        if self.lab is not None:
            g.append(self.lab(label))
        if self.st is not None:
            g.append(self.st(state))
        return torch.cat(g, -1)

    def forward(self, x, tau, seq, g):
        e = tau[:, None] * self.f[None] * 2 * math.pi
        c = torch.cat([self.temb(torch.cat([e.sin(), e.cos()], -1)), g], -1)
        return self.net(torch.cat([x, seq], -1).transpose(1, 2), c).transpose(1, 2)

    @torch.no_grad()
    def sample(self, seq, pts, pm, steps=10, gen=None, label=None, w=1.0, state=None, x0=None, rep=0.0, group=1,
               rep_tmax=0.7):
        """Euler integration tau 0 -> 1. With labels, w is the guidance weight: v = v_null + w (v_label - v_null)
        (w = 1 plain conditional, w = 0 unconditional).
        rep > 0: SVGD-style mutual repulsion among each contiguous group of `group` samples (same scene) while
        tau < rep_tmax: v_i += rep * sum_j k_ij (x_i - x_j) / sum_j k_ij, RBF kernel k_ij = exp(-d_ij^2 / h) on the
        valid frames, h = median pairwise d^2 (median heuristic)."""
        g = self.cond(pts, pm, label, state)
        guide = self.lab is not None and w != 1.0
        if guide:
            gn = self.cond(pts, pm, torch.full_like(label, self.n_label), state)
        x = torch.randn(seq.shape[0], seq.shape[1], self.x_dim, device=seq.device, generator=gen) if x0 is None else x0
        for i in range(steps):
            tau = torch.full((seq.shape[0],), i / steps, device=seq.device)
            v = self(x, tau, seq, g)
            if guide:
                vn = self(x, tau, seq, gn)
                v = vn + w * (v - vn)
            if rep > 0 and group > 1 and i / steps < rep_tmax:
                v = v + rep * repulsion(x.float(), seq[..., -1:].float(), group).to(v.dtype)
            x = x + v / steps
        return x


def repulsion(x, valid, group):
    """Mean kernel-weighted displacement away from the other members of each group (n = B / group scenes)."""
    B = x.shape[0]
    xg = (x * valid).reshape(B // group, group, -1)
    d2 = torch.cdist(xg, xg) ** 2                                         # (n, S, S)
    off = ~torch.eye(group, dtype=torch.bool, device=x.device)
    h = d2[:, off].median(-1).values.clamp_min(1e-6)[:, None, None]
    k = torch.exp(-d2 / h) * off
    diff = xg[:, :, None] - xg[:, None]                                    # (n, S, S, D): x_i - x_j
    phi = (k[..., None] * diff).sum(2) / k.sum(2, keepdim=True).clamp_min(1e-8)
    return phi.reshape(x.shape) * valid


def pairwise_div(U, qr, valid, group):
    """Mean pairwise RMS distance (rad) between the residual sequences of each scene's samples, per scene."""
    X = ((U - qr) * valid[..., None]).reshape(-1, group, U.shape[1] * U.shape[2])
    nv = valid.reshape(-1, group, U.shape[1])[:, 0].sum(-1) * U.shape[2]
    d = torch.cdist(X, X) / nv.clamp_min(1)[:, None, None].sqrt()
    return d.sum((1, 2)) / (group * (group - 1))


def build_model(args):
    """GNR from a checkpoint's args dict (missing keys = the original model)."""
    return GNR(x_dim=C.NQ + (3 if args.get('world', 0) else 0), n_label=2 if args.get('label', 0) else 0)


def load_gnr(path, dev='cuda'):
    ck = torch.load(path, map_location=dev)
    m = build_model(ck['args']).to(dev)
    m.load_state_dict(ck['model']); m.eval()
    return m, ck


@torch.no_grad()
def sample_controls(m, ck, cond, qr, tids, dev='cuda', steps=10, gen=None, w=1.0, noise=None, bs=1024, rep=0.0,
                    group=1, rep_tmax=0.7):
    """Joint-command sequences (n,TP,26) for scene ids tids (repeats = independent samples). With a label model the
    success label is used (guidance weight w). noise: optional (n,TP,x_dim) initial latents. Also returns the
    predicted object offsets (n,TP,3, denormalised) of a world-action model, else None."""
    g = lambda x: torch.as_tensor(x, device=dev)
    mu, sd = g(ck['mu']), g(ck['sd'])
    seq, pts, pm = g(cond['seq']), g(cond['pts']), g(cond['pm'])
    absolute = ck['args'].get('absolute', 0)
    sig = float(ck['args'].get('src_sigma', 1.0))     # source N(0, sig^2): 1 = GNR, 0 = deterministic (regression)
    U, W = [], []
    if group > 1:
        bs = bs // group * group
    for i in range(0, len(tids), bs):
        t = g(tids[i:i + bs])
        lab = torch.ones_like(t) if m.lab is not None else None
        x0 = None if noise is None else noise[i:i + bs]
        if x0 is None and sig != 1.0:
            x0 = sig * torch.randn(len(t), seq.shape[1], m.x_dim, device=dev, generator=gen)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=str(dev).startswith('cuda')):
            x = m.sample(seq[t], pts[t], pm[t], steps, gen, label=lab, w=w, x0=x0, rep=rep, group=group,
                         rep_tmax=rep_tmax).float()
        x = x * sd + mu
        U.append(x[..., :C.NQ] + (0 if absolute else g(qr)[t]))
        if m.x_dim > C.NQ:
            W.append(x[..., C.NQ:])
    return torch.cat(U), (torch.cat(W) if W else None)
