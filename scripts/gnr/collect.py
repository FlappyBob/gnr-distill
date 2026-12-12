"""Labelled open-loop rollouts for the GNR follow-ups (flywheel data, verifier / world-model training, closed-loop
training states).

--method gnr    S samples per scene from --ckpt (label models: success label, guidance --w)
--method seed   the successful seed rollouts of the given splits replayed open loop (their states and object
                trajectories were not stored by seed_ppo.py)
--noise_kind    iid (default) | anti (antithetic pairs z, -z) | orth (each scene's S latents orthogonalised, chi norms)
                | zero (the all-zero latent: one deterministic sample, use --S 1)

Saves out.npz: tid, k (sample index), U (n,TP,26) commands, success, max_lift, OP (n,T,3) target-object positions,
z0; with --states the full states of the successful rows (succ_rows, ST (m,T+1,96)).

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl capped -m 120G python scripts/gnr/collect.py \
    --ckpt runs/gnr/v0/ema_5000.pt --splits train,train_aug --S 16 --out runs/gnr/fly/r1_train.npz --states 1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from common import (C, REFS, TP, lib, load_gnr, load_scenes, pairwise_div, pass_at, q_ref_pad, run,
                    sample_controls, success)
from sparrowwam.tracker import simpool


def latents(n_scenes, S, kind, dev, gen, x_dim=C.NQ):
    z = torch.randn(n_scenes, S, TP, x_dim, device=dev, generator=gen)
    if kind == 'zero':
        z = torch.zeros_like(z)
    elif kind == 'anti':
        z[:, 1::2] = -z[:, 0::2][:, :z[:, 1::2].shape[1]]
    elif kind == 'orth':
        flat = z.reshape(n_scenes, S, -1)
        norms = flat.norm(dim=-1, keepdim=True)
        q, _ = torch.linalg.qr(flat.transpose(1, 2))               # (n, D, S) orthonormal columns
        z = (q.transpose(1, 2) * norms).reshape(z.shape)
    return z.reshape(n_scenes * S, TP, x_dim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='gnr', choices=['gnr', 'seed', 'ppo', 'ik'])
    ap.add_argument('--ppo', default='runs/E_ppo/v0/last.pt', help='ppo: the seed generator (deterministic actor)')
    ap.add_argument('--act_noise', type=float, default=0.0, help='actuation noise (common.run), x action scale')
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--seed_dir', default='runs/gnr/seed')
    ap.add_argument('--splits', default='val')
    ap.add_argument('--S', type=int, default=16)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--w', type=float, default=1.0)
    ap.add_argument('--noise_kind', default='iid', choices=['iid', 'anti', 'orth', 'zero'])
    ap.add_argument('--temp', type=float, default=1.0, help='latent temperature: z0 ~ N(0, temp^2)')
    ap.add_argument('--states', type=int, default=0)
    ap.add_argument('--rep', type=float, default=0.0, help='SVGD-style repulsion among each scene\'s S samples')
    ap.add_argument('--rep_tmax', type=float, default=0.7)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--slots', type=int, default=32)
    ap.add_argument('--max_models', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tids', default='', help='.npy of scene ids: sample only these scenes (within --splits)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    dev = os.environ.get('GNR_DEV', 'cuda')
    R, cond, stats = load_scenes()
    _, refs, split, lo, hi = lib.setup(dev, REFS)
    qr = q_ref_pad(R)
    scenes = np.concatenate([split[s] for s in a.splits.split(',')])
    if a.tids:                                                      # per-scene budget reallocation (realloc.py)
        scenes = scenes[np.isin(scenes, np.load(a.tids))]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    cmd_fn = None
    if a.method in ('ppo', 'ik'):                                   # closed-loop seed generator / reference replay
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tracker'))
        from render import load_policy
        pi = load_policy(a.ppo if a.method == 'ppo' else 'zero', dev)
        tids = np.repeat(scenes, a.S)
        k = np.tile(np.arange(a.S), len(scenes))
        cmd_fn = lambda s, tid, t, rr: C.command(refs, tid, t, pi(C.policy_obs(s, refs, tid, t)), lo, hi)
        U = None
    elif a.method == 'seed':
        S_ = np.load(os.path.join(a.seed_dir, 'seed.npz'))
        sel = S_['success'] & (S_['kind'] < 2) & np.isin(S_['tid'], scenes)
        tids = S_['tid'][sel]
        k = np.where(sel)[0]                                        # row index in seed.npz
        U = S_['cmd'][sel]
        U = np.concatenate([U, np.repeat(U[:, -1:], TP - U.shape[1], 1)], 1)
        U = torch.as_tensor(U, device=dev)
    else:
        m, ck = load_gnr(a.ckpt, dev)
        _, cond, _ = load_scenes(ck['stats'])
        tids = np.repeat(scenes, a.S)
        k = np.tile(np.arange(a.S), len(scenes))
        z = None if a.noise_kind == 'iid' and a.temp == 1.0 else \
            latents(len(scenes), a.S, a.noise_kind, dev, gen, m.x_dim) * a.temp
        U, _ = sample_controls(m, ck, cond, qr, tids, dev, a.steps, gen, a.w, z, rep=a.rep, group=a.S,
                               rep_tmax=a.rep_tmax)
    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    t0 = time.time()
    out = run(pool, refs, tids, lo, hi, cmd_fn or (lambda s, tid, t, rr: U[rr, t]), dev, ret_obj=True,
              ret_state=bool(a.states), act_noise=a.act_noise, noise_seed=a.seed + 1)
    pool.close()
    CM, LF, OP = out[:3]
    if U is None:
        U = torch.as_tensor(np.concatenate([CM, np.repeat(CM[:, -1:], TP - CM.shape[1], 1)], 1))
    ok = success(LF, R['horizon'][tids])
    save = dict(tid=tids, k=k, U=U.cpu().numpy(), success=ok, max_lift=np.nanmax(LF, 1), OP=OP.astype(np.float16))
    if a.states:
        ST, Z0 = out[3], out[4]
        save.update(z0=Z0, succ_rows=np.where(ok)[0], ST=ST[ok])
    np.savez(a.out, **save)
    summ = dict(method=a.method, ckpt=a.ckpt, splits=a.splits, S=a.S, w=a.w, noise=a.noise_kind, temp=a.temp,
                rows=len(tids),
                sr=float(ok.mean()), sec=round(time.time() - t0))
    summ['act_noise'] = a.act_noise
    summ['rep'] = a.rep
    if a.method == 'gnr' and a.S > 1:                  # sample diversity: mean pairwise RMS residual distance (rad)
        Ut = torch.as_tensor(save['U'], device=dev)
        vt = torch.as_tensor((np.arange(TP)[None] < R['horizon'][tids][:, None]).astype(np.float32), device=dev)
        dv = pairwise_div(Ut, torch.as_tensor(qr, device=dev)[torch.as_tensor(tids, device=dev)], vt, a.S).cpu().numpy()
        for sp in a.splits.split(','):
            summ[f'{sp}_div'] = float(dv[np.isin(scenes, split[sp])].mean())
    if a.method in ('gnr', 'ppo', 'ik'):
        for sp in a.splits.split(','):
            sc = split[sp][np.isin(split[sp], scenes)]
            if len(sc) == 0:
                continue
            c = [ok[tids == s].sum() for s in sc]
            summ[f'{sp}_pass'] = {kk: pass_at(c, [a.S] * len(c), kk) for kk in (1, 4, 16, 64, 256) if kk <= a.S}
            summ[f'{sp}_scenes_solved'] = float(np.mean(np.array(c) > 0))
    json.dump(summ, open(a.out.replace('.npz', '.json'), 'w'), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
