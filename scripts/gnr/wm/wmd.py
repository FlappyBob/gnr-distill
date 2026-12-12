"""Distil SuperDex's world-model (WM) RL policy on TACO-L into a GNR open-loop generator.

The WM policy (SuperDex logs/taco_l/ckpt_final.pt) acts closed loop in MuJoCo Warp. We record its 26-d actions,
replay them open loop in a fresh environment (physics verification, the role DIAL-MPC played for the TACO GNR), and
train GNR (flow matching, the same 1D U-Net + FiLM + PointNet as scripts/gnr/common.py) to generate the whole action
sequence from the reference trajectory and the object points. Evaluation rolls GNR samples open loop: pass@k against
the policy's closed-loop success and against the open-loop replay of the policy's own actions.

  collect  policy rollouts (repeat 0 clean, others with executed Gaussian action noise), open-loop replay of each
  train    GNR on replay-verified successes of training clips (arm all = every repeat, arm k1 = the clean one only)
  eval     K samples per clip on all held-out clips + as many training clips, open loop; speed
  report   markdown summary

Read-only use of SuperDex (imports its env); writes only under /scratch/sy3535/code/GNR/out/wmd.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SD = Path('/scratch/sy3535/code/SuperDex')
sys.path.insert(0, str(SD / 'scripts'))
sys.path.insert(0, str(SD / 'src'))
OUT = Path(os.environ.get('WMD_OUT', '/scratch/sy3535/code/GNR/out/wmd'))
CKPT = SD / 'logs/taco_l/ckpt_final.pt'
N_PTS = 128


# ----------------------------------------------------------------------------- environment
def dataset():
    from supergrasp.envs import datasets
    return datasets.load('taco_l')


def all_clips(d):
    return d.train + d.held_out


def env_args(d, clips, repeats):
    from eval_policy import base_args, conditions
    base = conditions(base_args(d, 1), d)['clean']          # no obs/reset/action noise, no randomisation
    names = list(d.object_dirs)
    n = repeats * len(clips)
    return replace(base, clips=list(clips), num_envs=n,
                   world_object=[names.index(clips[i % len(clips)].object) for i in range(n)])


def load_policy():
    from supergrasp.policy.nets import Policy, PolicyCfg
    ck = torch.load(CKPT, map_location='cuda:0', weights_only=False)
    pcfg = PolicyCfg()
    rc = CKPT.parent / 'config.json'
    if rc.exists():
        pcfg.action_ema = float(json.loads(rc.read_text()).get('policy', {}).get('action_ema', 0.0))
    pol = Policy(pcfg).to('cuda:0')
    pol.load_state_dict(ck['policy'])
    pol.eval()
    return pol


def run(args, act_fn, want_ref=False):
    """One episode per world from each clip's first frame. act_fn(t, obs) -> (n, 26). Returns acts (T, n, 26) as
    executed, alive (T, n) = alive before step t, finished (n,) = reached the clip end, clip (n,), REF (clips, T, 34)."""
    from supergrasp.envs import grasp_env
    env = grasp_env.make_env(args)
    dev = env.device
    cmd = env.command_manager.get_term(grasp_env.COMMAND)
    lib = cmd.library
    n = env.num_envs
    clip = torch.arange(n, device=dev) % lib.num_clips
    assert (lib.clip_object[clip] == cmd.world_object).all()
    cmd.forced_frame[:] = lib.clip_start[clip]
    obs, _ = env.reset()
    T = int(lib.clip_len.max()) + 2
    REF = None
    if want_ref:
        tt = torch.arange(T, device=dev)
        fr = lib.clip_start[:, None] + torch.minimum(tt[None], lib.clip_len[:, None] - 1)
        r = lib.ref(fr.reshape(-1))
        REF = torch.cat([r.root_pos, r.root_quat, r.joint_pos, r.obj_pos, r.obj_quat], -1)
        REF = REF.reshape(lib.num_clips, T, 34).float().cpu().numpy()
    acts = torch.zeros(T, n, 26, device=dev)
    alive_b = torch.zeros(T, n, dtype=torch.bool, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    finished = torch.zeros(n, dtype=torch.bool, device=dev)
    frame_ok = []
    t0 = time.time()
    for t in range(T):
        if t in (0, 25) and want_ref:                       # reference frame = clip start + t while alive
            off = cmd.frame - lib.clip_start[clip]
            frame_ok.append(float((off[alive] == t).float().mean()))
        with torch.no_grad():
            a = act_fn(t, obs)
            obs, _, term, tout, _ = env.step(a)
        acts[t] = a
        alive_b[t] = alive
        was = alive.clone()
        alive &= ~(term | tout)
        finished |= was & tout
        if not alive.any():
            break
    sec = time.time() - t0
    out = dict(acts=acts.cpu().numpy(), alive=alive_b.cpu().numpy(), finished=finished.cpu().numpy(),
               clip=clip.cpu().numpy(), clip_len=lib.clip_len.cpu().numpy(), T=T, sec=sec, frame_ok=frame_ok)
    if REF is not None:
        out['REF'] = REF
    env.close()
    del env
    torch.cuda.empty_cache()
    return out


def replay_fn(A):
    A = torch.as_tensor(A, device='cuda:0')

    def f(t, obs):
        return A[t] if t < A.shape[0] else torch.zeros_like(A[0])
    return f


# ----------------------------------------------------------------------------- collect
def cmd_collect(a):
    d = dataset()
    clips = all_clips(d)
    held = set(range(len(d.train), len(clips)))
    if a.max_clips:
        rng = np.random.default_rng(0)
        sel = np.sort(np.concatenate([rng.choice(len(d.train), a.max_clips // 2, replace=False),
                                      rng.choice(sorted(held), a.max_clips - a.max_clips // 2, replace=False)]))
    else:
        sel = np.arange(len(clips))
    sub = [clips[i] for i in sel]
    os.makedirs(a.out, exist_ok=True)
    pol = load_policy()
    nc = len(sub)
    meta = dict(sel=sel.tolist(), n_train_clips=len(d.train), passes=[])
    for p in range(a.passes):
        args = env_args(d, sub, a.repeats)
        n = args.num_envs
        rep = np.arange(n) // nc
        s_p = a.sigmas[p % len(a.sigmas)] if a.sigmas else a.sigma            # per-pass noise level
        sig = torch.full((n, 1), s_p, device='cuda:0')
        if p == 0:
            sig[torch.as_tensor(rep == 0, device='cuda:0')] = 0.0                            # one clean rollout per clip
        g = torch.Generator(device='cuda:0').manual_seed(1000 + p)

        def act(t, obs):
            x = pol(obs['policy'], obs['goal'])
            return x + sig * torch.randn(x.shape, device=x.device, generator=g)
        r = run(args, act, want_ref=(p == 0))
        print(f'[pass {p}] policy {n} worlds {r["sec"]:.0f}s success {r["finished"].mean():.3f} frame_ok {r["frame_ok"]}',
              flush=True)
        rr = run(args, replay_fn(r['acts']))
        f, fr = r['finished'], rr['finished']
        cons = float(fr[f].mean()) if f.any() else float('nan')
        print(f'[pass {p}] replay {rr["sec"]:.0f}s success {fr.mean():.3f}; replay success among policy successes {cons:.3f}; '
              f'replay success among policy failures {float(fr[~f].mean()) if (~f).any() else float("nan"):.3f}', flush=True)
        keep = f | fr
        np.savez_compressed(os.path.join(a.out, f'pass{p}.npz'), acts=r['acts'][:, keep].transpose(1, 0, 2).astype(np.float32),
                            alive=r['alive'][:, keep].T, keep=keep, finished=f, replay=fr, clip=sel[r['clip']],
                            rep=rep, sigma=sig[:, 0].cpu().numpy())
        if p == 0:
            np.savez_compressed(os.path.join(a.out, 'ref.npz'), REF=r['REF'], clip_len=r['clip_len'], sel=sel,
                                n_train_clips=len(d.train), names=np.array([Path(c.path).stem for c in sub]),
                                objects=np.array([c.object for c in sub]))
        meta['passes'].append(dict(p=p, sigma=s_p, worlds=int(n), policy_sr=float(f.mean()), replay_sr=float(fr.mean()), consistency=cons,
                                   sec_policy=r['sec'], sec_replay=rr['sec'], frame_ok=r['frame_ok']))
        json.dump(meta, open(os.path.join(a.out, 'collect.json'), 'w'), indent=1)
    c0 = meta['passes'][0]['consistency']
    if a.gate and not (c0 >= a.gate):
        print(f'GATE FAIL: open-loop replay reproduces {c0:.3f} < {a.gate} of the policy successes', flush=True)
        sys.exit(1)
    print('collect done', flush=True)


# ----------------------------------------------------------------------------- demo videos and timing
def cmd_demo(a):
    """n clips (half train, half held out): the clean policy closed loop, then the open-loop replay of its executed
    actions, states saved in SuperDex's render_rollouts format; videos = reference | policy | replay."""
    from eval_rollouts import rollout                               # SuperDex, read-only
    d = dataset()
    clips = all_clips(d)
    ntr = len(d.train)
    rng = np.random.default_rng(a.seed)
    sel = sorted(rng.choice(ntr, a.n // 2, replace=False).tolist()
                 + rng.choice(np.arange(ntr, len(clips)), a.n - a.n // 2, replace=False).tolist())
    sub = [clips[i] for i in sel]
    args = env_args(d, sub, 1)
    os.makedirs(a.out, exist_ok=True)
    pol = load_policy()
    r = rollout(args, pol, 0.0)
    A = r['acts'][1:].clone()                                         # action executed at step t = 1..T
    k = [0]

    def rep(p, g):
        t = k[0]
        k[0] += 1
        return A[t] if t < A.shape[0] else torch.zeros_like(A[0])
    rr = rollout(args, rep, 0.0)
    env_clip = r['clip'].cpu().numpy()
    names = np.array(r['names'])
    files = []
    for tag, x in (('wm_policy', r), ('wm_replay', rr)):
        f = os.path.join(a.out, f'{tag}_states.npz')
        np.savez_compressed(f, sim=x['sim'].cpu().numpy(), ref=x['ref'].cpu().numpy(), acts=x['acts'].cpu().numpy(),
                            valid=x['valid'].cpu().numpy(), finished=x['finished'].cpu().numpy(), clip=env_clip, names=names,
                            objects=np.array([args.clips[int(i)].object for i in env_clip]),
                            object_dirs=np.array([args.object_dirs[args.clips[int(i)].object] for i in env_clip]))
        files.append(f)
    rows = [dict(clip=str(names[c]), object=args.clips[int(c)].object, split='held out' if sel[c] >= ntr else 'train',
                 policy=bool(r['finished'][e]), replay=bool(rr['finished'][e])) for e, c in enumerate(env_clip)]
    json.dump(dict(sel=[int(s) for s in sel], rows=rows), open(os.path.join(a.out, 'demo.json'), 'w'), indent=1)
    for x in rows:
        print(x, flush=True)
    if not a.no_render:
        import subprocess
        env = dict(os.environ, MUJOCO_GL='egl')
        subprocess.run([sys.executable, str(SD / 'scripts/render_rollouts.py'), *files, '--labels', 'policy', 'replay',
                        '--out', os.path.join(a.out, 'videos'), '--fps', '50'], check=True, env=env)
    print('demo done', flush=True)


def cmd_bench(a):
    """Wall time of the WM policy closed loop (sim + policy) and of the open-loop replay (sim only), per trajectory,
    at several batch sizes, plus the policy forward alone. Excludes environment construction."""
    d = dataset()
    clips = all_clips(d)
    pol = load_policy()
    rng = np.random.default_rng(0)
    res = dict(gpu=torch.cuda.get_device_name(0), sizes={})
    for warm, n in [(True, 8)] + [(False, s) for s in a.sizes]:
        sub = [clips[i] for i in sorted(rng.choice(len(clips), min(n, len(clips)), replace=False))]
        args = env_args(d, sub, 1)
        tp = [0.0]

        def act(t, obs):
            torch.cuda.synchronize()
            t0 = time.time()
            x = pol(obs['policy'], obs['goal'])
            torch.cuda.synchronize()
            tp[0] += time.time() - t0
            return x
        r = run(args, act)
        rr = run(args, replay_fn(r['acts']))
        if warm:
            continue
        steps = int(r['alive'].any(1).sum())
        res['sizes'][n] = dict(steps=steps, sec_policy_loop=r['sec'], sec_replay=rr['sec'], sec_policy_forward=tp[0],
                               ms_per_traj_policy=1000 * r['sec'] / n, ms_per_traj_replay=1000 * rr['sec'] / n,
                               ms_per_step_policy_forward=1000 * tp[0] / max(steps, 1), success=float(r['finished'].mean()))
        print(n, res['sizes'][n], flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('bench done', flush=True)


# ----------------------------------------------------------------------------- model (copy of scripts/gnr/common.py)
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
    def __init__(self, c_seq=36, d_pts=128, widths=(128, 256, 512), x_dim=26):
        super().__init__()
        self.f = nn.Parameter(torch.randn(64) * 4, requires_grad=False)
        self.temb = nn.Sequential(nn.Linear(128, 256), nn.Mish(), nn.Linear(256, 256))
        self.pts = PointEnc(d_pts)
        self.x_dim = x_dim
        self.net = UNet1d(x_dim + c_seq, x_dim, 256 + d_pts, widths)

    def forward(self, x, tau, seq, g):
        e = tau[:, None] * self.f[None] * 2 * math.pi
        c = torch.cat([self.temb(torch.cat([e.sin(), e.cos()], -1)), g], -1)
        return self.net(torch.cat([x, seq], -1).transpose(1, 2), c).transpose(1, 2)

    @torch.no_grad()
    def sample(self, seq, pts, pm, steps=10, gen=None, sigma=1.0):
        g = self.pts(pts, pm)
        x = sigma * torch.randn(seq.shape[0], seq.shape[1], self.x_dim, device=seq.device, generator=gen)
        for i in range(steps):
            tau = torch.full((seq.shape[0],), i / steps, device=seq.device)
            x = x + self(x, tau, seq, g) / steps
        return x


# ----------------------------------------------------------------------------- conditions
def quat_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def object_points(d, objects):
    rng = np.random.default_rng(0)
    cache = {}
    for o in sorted(set(objects)):
        V = []
        for f in sorted(glob.glob(os.path.join(d.object_dirs[o], 'collision_*.obj'))):
            V += [[float(v) for v in ln.split()[1:4]] for ln in open(f) if ln.startswith('v ')]
        V = np.asarray(V, np.float32)
        cache[o] = V[rng.choice(len(V), N_PTS, replace=len(V) < N_PTS)]
    return cache


def conditions(cd, stats=None):
    """seq (clips, TP, 36) = normalised reference qpos (34) | t/100 | valid; pts (clips, N_PTS, 4) object points at the
    initial reference pose (centred, /0.2) | 1."""
    REF, L = cd['REF'], cd['clip_len']
    nc, T, _ = REF.shape
    TP = int(math.ceil(T / 4) * 4)
    ref = np.concatenate([REF, np.repeat(REF[:, -1:], TP - T, 1)], 1)
    valid = (np.arange(TP)[None] < L[:, None]).astype(np.float32)
    d = dataset()
    P = object_points(d, cd['objects'])
    pts = np.stack([P[o] @ quat_mat(REF[i, 0, 30:34]).T + REF[i, 0, 27:30] for i, o in enumerate(cd['objects'])])
    if stats is None:
        tr = np.asarray(cd['sel']) < int(cd['n_train_clips'])
        m = valid[tr].astype(bool)
        stats = dict(r_mu=ref[tr][m].mean(0), r_sd=ref[tr][m].std(0) + 1e-3, p_mu=pts[tr].reshape(-1, 3).mean(0))
    seq = np.concatenate([(ref - stats['r_mu']) / stats['r_sd'],
                          np.broadcast_to(np.arange(TP, dtype=np.float32)[None, :, None] / 100, (nc, TP, 1)),
                          valid[..., None]], -1).astype(np.float32)
    pts = np.concatenate([(pts - stats['p_mu']) / 0.2, np.ones((nc, N_PTS, 1))], -1).astype(np.float32)
    return dict(seq=seq, pts=pts, pm=np.ones((nc, N_PTS), bool), valid=valid, TP=TP), stats


def load_rows(data_dir, arm, sel_index):
    """Replay-verified successful rollouts of training clips -> clip row index (into ref.npz order), acts, mask."""
    cd = dict(np.load(os.path.join(data_dir, 'ref.npz')))
    ntr = int(cd['n_train_clips'])
    C, A, M = [], [], []
    for f in sorted(glob.glob(os.path.join(data_dir, 'pass*.npz'))):
        Z = np.load(f)
        keep = Z['keep']
        ok = (Z['finished'] & Z['replay'])[keep]
        clip = Z['clip'][keep]
        if arm == 'k1':
            ok &= (Z['sigma'][keep] == 0)
        ok &= clip < ntr
        C.append(np.array([sel_index[c] for c in clip[ok]], np.int64)); A.append(Z['acts'][ok]); M.append(Z['alive'][ok])
    return np.concatenate(C), np.concatenate(A), np.concatenate(M)


# ----------------------------------------------------------------------------- train
def cmd_train(a):
    dev = 'cuda'
    torch.manual_seed(a.seed)
    cd = dict(np.load(os.path.join(a.data, 'ref.npz')))
    cond, stats = conditions(cd)
    TP = cond['TP']
    sel_index = {int(c): i for i, c in enumerate(cd['sel'])}
    C, A, M = load_rows(a.data, a.arm, sel_index)
    T = A.shape[1]
    A = np.concatenate([A, np.zeros((len(A), TP - T, 26), np.float32)], 1)
    M = np.concatenate([M, np.zeros((len(M), TP - T), bool)], 1)
    mu, sd = A[M].mean(0), A[M].std(0) + 1e-3
    X1 = np.where(M[..., None], (A - mu) / sd, 0).astype(np.float32)
    print(f'arm {a.arm}: rows {len(C)} clips {len(np.unique(C))} TP {TP}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    g = lambda x: torch.as_tensor(x, device=dev)
    seq, pts, pm = g(cond['seq']), g(cond['pts']), g(cond['pm'])
    X1, CI, MK = g(X1), g(C), g(M.astype(np.float32))
    model = GNR().to(dev)
    ema = GNR().to(dev)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    print('params %.2fM' % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    t0, hist, run_l, step = time.time(), [], [], 0

    def save():
        torch.save(dict(model=ema.state_dict(), stats=stats, mu=mu, sd=sd, step=step, arm=a.arm, TP=TP,
                        sigma=a.src_sigma, rows=len(C)), os.path.join(a.out, 'ema.pt'))
    while step < a.steps and (time.time() - t0) / 60 < a.minutes:
        step += 1
        idx = torch.randint(0, len(CI), (a.bs,), device=dev)
        x1, ci, mk = X1[idx], CI[idx], MK[idx]
        x0 = a.src_sigma * torch.randn_like(x1)
        tau = torch.rand(len(idx), device=dev)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = model(xt, tau, seq[ci], model.pts(pts[ci], pm[ci])).float()
        loss = (((v - (x1 - x0)) ** 2).mean(-1) * mk).sum() / mk.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - a.ema)
        run_l.append(loss.item())
        if step % 500 == 0:
            rec = dict(step=step, loss=float(np.mean(run_l)), min=round((time.time() - t0) / 60, 1))
            run_l = []
            hist.append(rec)
            print(json.dumps(rec), flush=True)
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        if step % 2000 == 0:
            save()
    save()
    print(f'trained {step} steps in {(time.time() - t0) / 60:.1f} min', flush=True)


# ----------------------------------------------------------------------------- eval
def pass_at(c, n, k):
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


@torch.no_grad()
def generate(model, ck, cond, rows, gen, T):
    dev = 'cuda'
    g = lambda x: torch.as_tensor(x, device=dev)
    seq, pts, pm = g(cond['seq'][rows]), g(cond['pts'][rows]), g(cond['pm'][rows])
    out = []
    for i in range(0, len(rows), 512):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x = model.sample(seq[i:i + 512], pts[i:i + 512], pm[i:i + 512], 10, gen, ck['sigma']).float()
        out.append(x * g(ck['sd']) + g(ck['mu']))
    U = torch.cat(out)[:, :T]
    return U.transpose(0, 1).contiguous()                    # (T, n, 26)


def cmd_eval(a):
    d = dataset()
    clips = all_clips(d)
    ck = torch.load(a.ckpt, map_location='cuda', weights_only=False)
    model = GNR().cuda()
    model.load_state_dict(ck['model'])
    model.eval()
    cd = dict(np.load(os.path.join(a.data, 'ref.npz')))
    cond, _ = conditions(cd, ck['stats'])
    sel = [int(c) for c in cd['sel']]
    ntr = int(cd['n_train_clips'])
    rng = np.random.default_rng(1)
    held = [i for i, c in enumerate(sel) if c >= ntr]
    trn = [i for i, c in enumerate(sel) if c < ntr]
    nh = len(held) if not a.max_clips else min(len(held), a.max_clips // 2)
    rows = sorted(rng.choice(held, nh, replace=False).tolist() + rng.choice(trn, min(len(trn), nh), replace=False).tolist())
    sub = [clips[sel[r]] for r in rows]
    T = int(cd['REF'].shape[1])
    succ = np.zeros((len(rows), 0), bool)
    gen = torch.Generator(device='cuda').manual_seed(a.seed)
    t_all = time.time()
    for p in range(a.K // a.repeats):
        args = env_args(d, sub, a.repeats)
        wr = np.tile(np.asarray(rows), a.repeats)
        U = generate(model, ck, cond, wr, gen, T)
        r = run(args, replay_fn(U))
        succ = np.concatenate([succ, r['finished'].reshape(a.repeats, len(rows)).T], 1)
        print(f'[eval pass {p}] {r["sec"]:.0f}s success {r["finished"].mean():.3f}', flush=True)
    split = np.array(['held out' if sel[r] >= ntr else 'train' for r in rows])
    # the policy's own closed-loop (clean) and open-loop replay outcome on the same clips, from collect pass 0
    Z = np.load(os.path.join(a.data, 'pass0.npz'))
    clean = Z['sigma'] == 0
    pol = {int(c): (bool(f), bool(rp)) for c, f, rp in zip(Z['clip'][clean], Z['finished'][clean], Z['replay'][clean])}
    res = dict(ckpt=str(a.ckpt), arm=ck['arm'], rows_trained=int(ck['rows']), steps=int(ck['step']), K=int(succ.shape[1]),
               sec=time.time() - t_all, splits={})
    for s in ('train', 'held out'):
        m = split == s
        n = succ.shape[1]
        r_ = dict(clips=int(m.sum()))
        for k in (1, 4, 8, 16, 32):
            if k <= n:
                r_[f'pass@{k}'] = float(np.mean([pass_at(int(c), n, k) for c in succ[m].sum(1)]))
        r_['policy_closed_loop'] = float(np.mean([pol[sel[r]][0] for r, mm in zip(rows, m) if mm]))
        r_['policy_open_loop_replay'] = float(np.mean([pol[sel[r]][1] for r, mm in zip(rows, m) if mm]))
        res['splits'][s] = r_
    # speed: GNR samples (10 Euler steps) vs the policy's per-step forward over a whole episode
    sp = {}
    for b in (1, 32, 256):
        rr = np.asarray(rows[:1] * b)
        for _ in range(2):
            torch.cuda.synchronize(); t0 = time.time()
            generate(model, ck, cond, rr, gen, T)
            torch.cuda.synchronize(); dt = time.time() - t0
        sp[f'gnr_ms_per_traj_b{b}'] = dt / b * 1e3
    res['speed'] = sp
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    np.savez(a.out.replace('.json', '_succ.npz'), succ=succ, rows=np.asarray(rows), split=split)
    print(json.dumps(res, indent=1), flush=True)


def cmd_report(a):
    meta = json.load(open(os.path.join(a.data, 'collect.json')))
    lines = ['# WM 策略蒸馏成 GNR（SuperDex TACO-L，开环）', '', '## 采集', '',
             '| pass | worlds | policy SR | replay SR | 回放复现 policy 成功的比例 | s policy | s replay |', '|---|---|---|---|---|---|---|']
    for p in meta['passes']:
        lines.append(f"| {p['p']} | {p['worlds']} | {p['policy_sr']:.3f} | {p['replay_sr']:.3f} | {p['consistency']:.3f} | "
                     f"{p['sec_policy']:.0f} | {p['sec_replay']:.0f} |")
    lines += ['', '## 评估', '', '| arm | split | clips | policy 闭环 | policy 动作开环回放 | GNR pass@1 | pass@4 | pass@8 | pass@32 |',
              '|---|---|---|---|---|---|---|---|---|']
    for f in sorted(glob.glob(os.path.join(a.data, 'eval_*.json'))):
        r = json.load(open(f))
        for s, v in r['splits'].items():
            lines.append(f"| {r['arm']} ({r['rows_trained']} rows, {r['steps']} steps) | {s} | {v['clips']} | {v['policy_closed_loop']:.3f} | "
                         f"{v['policy_open_loop_replay']:.3f} | {v.get('pass@1', float('nan')):.3f} | {v.get('pass@4', float('nan')):.3f} | "
                         f"{v.get('pass@8', float('nan')):.3f} | {v.get('pass@32', float('nan')):.3f} |")
        lines.append(f"| {r['arm']} speed | | | | | " + ', '.join(f'{k} {v:.2f}' for k, v in r['speed'].items()) + ' | | | |')
    open(os.path.join(a.data, 'report.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('collect'); p.add_argument('--out', default=str(OUT / 'data')); p.add_argument('--passes', type=int, default=4)
    p.add_argument('--repeats', type=int, default=2); p.add_argument('--sigma', type=float, default=0.1)
    p.add_argument('--max_clips', type=int, default=0); p.add_argument('--gate', type=float, default=0.0)
    p.add_argument('--sigmas', type=float, nargs='*', default=None, help='noise per pass, cycled (overrides --sigma)')
    p = sp.add_parser('demo'); p.add_argument('--out', default=str(OUT / 'demo')); p.add_argument('--n', type=int, default=8)
    p.add_argument('--seed', type=int, default=0); p.add_argument('--no_render', action='store_true')
    p = sp.add_parser('bench'); p.add_argument('--out', default=str(OUT / 'bench.json'))
    p.add_argument('--sizes', type=int, nargs='+', default=[1, 32, 256, 1846])
    p = sp.add_parser('train'); p.add_argument('--data', default=str(OUT / 'data')); p.add_argument('--out', required=True)
    p.add_argument('--arm', default='all', choices=['all', 'k1']); p.add_argument('--steps', type=int, default=30000)
    p.add_argument('--minutes', type=float, default=45); p.add_argument('--bs', type=int, default=128)
    p.add_argument('--lr', type=float, default=4e-4); p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--src_sigma', type=float, default=1.0); p.add_argument('--seed', type=int, default=0)
    p = sp.add_parser('eval'); p.add_argument('--data', default=str(OUT / 'data')); p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True); p.add_argument('--K', type=int, default=32); p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--max_clips', type=int, default=0); p.add_argument('--seed', type=int, default=0)
    p = sp.add_parser('report'); p.add_argument('--data', default=str(OUT / 'data'))
    a = ap.parse_args()
    dict(collect=cmd_collect, demo=cmd_demo, bench=cmd_bench, train=cmd_train, eval=cmd_eval, report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
