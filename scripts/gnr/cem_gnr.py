"""Sampling-based trajectory optimisation baseline for GNR: CEM over the full-episode residual u - q_ref (the paper's
MPC / iCEM / CMA-ES family on HOT3D, whose horizon is the full episode), from task-agnostic Gaussian noise, no data.

Residual = K knots per joint, linearly interpolated over the episode; initial std = the route E action scale
(0.05 rad arm, 0.25 rad hand). Per scene and iteration: n candidates executed open loop; cost = mean distance of the
target object to its recorded trajectory - 0.1 x lift fraction - 1 x success (the paper's object-tracking cost plus
our success criterion); the 10% elites refit mean and std (std floored at 10% of the initial). Every candidate's
success is kept, so pass@budget = solved by any candidate up to that iteration.

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl capped -m 120G python scripts/gnr/cem_gnr.py \
    --split test --out runs/gnr/base/cem_test
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import C, REFS, TP, lib, load_scenes, q_ref_pad, run, success
from sparrowwam.tracker import simpool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val')
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--knots', type=int, default=8)
    ap.add_argument('--elite', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--slots', type=int, default=32)
    ap.add_argument('--max_models', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    rng = np.random.default_rng(a.seed)
    R, cond, _ = load_scenes()
    _, refs, split, lo, hi = lib.setup(dev, REFS)
    qr = q_ref_pad(R)
    scenes = split[a.split]
    S, K, n = len(scenes), a.knots, a.n
    hz = R['horizon'][scenes]
    ref_op = R['obj_ref'][scenes, :, :3, 3]
    std0 = np.r_[np.full(6, 0.05), np.full(20, 0.25)].astype(np.float32)
    mu = np.zeros((S, K, 26), np.float32)
    sd = np.tile(std0, (S, K, 1))
    # interpolation weights knots -> padded frames, per scene (knots span that scene's horizon)
    Wk = np.zeros((S, TP, K), np.float32)
    for i, h in enumerate(hz):
        x = np.clip(np.arange(TP) / max(h - 1, 1) * (K - 1), 0, K - 1)
        lo_k = np.floor(x).astype(int); hi_k = np.minimum(lo_k + 1, K - 1); f = x - lo_k
        Wk[i, np.arange(TP), lo_k] += 1 - f; Wk[i, np.arange(TP), hi_k] += f
    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    ok_all = np.zeros((S, a.iters * n), bool)
    hist, t0 = [], time.time()
    for it in range(a.iters):
        knots = mu[:, None] + sd[:, None] * rng.standard_normal((S, n, K, 26)).astype(np.float32)   # (S,n,K,26)
        D = np.einsum('stk,snkd->sntd', Wk, knots)                                                    # (S,n,TP,26)
        U = torch.as_tensor((qr[scenes][:, None] + D).reshape(S * n, TP, 26), device=dev)
        tids = np.repeat(scenes, n)
        _, LF, OP = run(pool, refs, tids, lo, hi, lambda s, tid, t, rr: U[rr, t], dev, ret_obj=True)
        ok = success(LF, R['horizon'][tids]).reshape(S, n)
        lift = np.clip(np.nanmax(LF, 1) / 0.10, 0, 1).reshape(S, n)
        err = np.linalg.norm(OP.reshape(S, n, -1, 3) - ref_op[:, None, :OP.shape[1]], axis=-1)
        cost = np.nanmean(err, -1) - 0.1 * lift - 1.0 * ok
        ne = max(2, int(round(a.elite * n)))
        el = np.argsort(cost, 1)[:, :ne]
        ek = np.take_along_axis(knots, el[:, :, None, None], 1)
        mu, sd = ek.mean(1), np.maximum(ek.std(1), 0.1 * std0)
        ok_all[:, it * n:(it + 1) * n] = ok
        rec = dict(iter=it + 1, budget=(it + 1) * n, sample_sr=float(ok.mean()),
                   solved=float(ok_all[:, :(it + 1) * n].any(1).mean()), cost=float(cost.mean()),
                   min=round((time.time() - t0) / 60, 1))
        hist.append(rec); print(json.dumps(rec), flush=True)
    pool.close()
    np.savez_compressed(os.path.join(a.out, 'eval.npz'), scenes=scenes, success=ok_all)
    json.dump(dict(method='cem', split=a.split, n=n, iters=a.iters, knots=K, history=hist,
                   solved_at_budget={h['budget']: h['solved'] for h in hist}),
              open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
