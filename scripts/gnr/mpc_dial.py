"""DIAL-MPC-style sampling optimiser (Xue et al. 2024), the seed generator of GNR (Gao et al. 2026), on our MuJoCo
setup: which training scenes and settings can a sampling-based optimiser retarget at all?

Optimises the full-episode residual u - q_ref (K knots per joint, linearly interpolated), executed open loop from the
scene's settled initial state, like cem_gnr.py. Differences from CEM: MPPI update (softmax-weighted mean of all
candidates, temperature on the standardised cost) and DIAL's two annealings: the noise shrinks by `anneal` per
iteration, and early knots get less noise than late ones (x exp(-(K-1-k)/(h_anneal K))). Candidate 0 of every
iteration is the current mean. Cost as in cem_gnr.py: mean distance of the target object to its recorded trajectory
- 0.1 x lift fraction - 1 x success.

Settings (paper's discovery-phase perturbations, our analogue):
  nominal  the original DexYCB training scene
  pose     its train_aug copy --aug_copy (scene and human motion rotated |rz| <= 0.6 rad about the target, shifted <= 5 cm)
  fric05 / fric15 / fric2  the original scene with all friction x0.5 / x1.5 / x2 (env SPARROW_FRICTION_SCALE, read by
           simpool; x1 = sliding friction 1.0, what every SimPool run used so far; x1.5 = the 1.5 that PHYS intended)
Large runs shard the scene list (--n_scenes 0 --shard i --n_shards m); mpc_large_summary.py merges the shards.

Output (out/): result.npz (per scene: solved, first successful iteration, number of successful candidates, the best
candidate's commands and lift; with --save_succ K also succ_U/succ_it/succ_key/n_saved: up to K successful
candidates per scene, a uniform random subset over all iterations, sorted by key so the first k are a uniform
k-subset) and summary.json (solved fraction per iteration, rollouts per second).

SPARROW_FRICTION_SCALE=2 MUJOCO_GL=disable GNR_DEV=cpu python scripts/gnr/mpc_dial.py --setting fric2 --out out/x
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import REFS, TP, lib, q_ref_pad, run, success
from sparrowwam.tracker import simpool

SETTINGS = ('nominal', 'pose', 'fric05', 'fric15', 'fric2')
FRIC = dict(nominal=1.0, pose=1.0, fric05=0.5, fric15=1.5, fric2=2.0)


def pick_scenes(R, n, seed=0, copy=0, split='train'):
    """n random original scenes of `split` (sorted; n <= 0: all of them) and, for each, its pose-augmented copy `copy`
    (0..3, in train_aug index order; references without train_aug copies (TACO): the scene itself)."""
    tr = np.where(R['split'] == split)[0]
    src = tr if n <= 0 or n >= len(tr) else np.sort(np.random.default_rng(seed).choice(tr, n, replace=False))
    if split != 'train' or not (R['split'] == 'train_aug').any():
        return src, src.copy()
    aug = []
    for t in src:
        m = np.where((R['split'] == 'train_aug') & (R['name'] == R['name'][t]) & (R['target'] == R['target'][t])
                     & (R['obj_id'] == R['obj_id'][t]))[0]
        assert len(m) > copy, f'scene {t} has {len(m)} train_aug copies, need copy {copy}'
        aug.append(m[copy])
    return src, np.array(aug)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', choices=SETTINGS, required=True)
    ap.add_argument('--opt_seed', type=int, default=0)
    ap.add_argument('--n_scenes', type=int, default=80, help='<= 0: all original training scenes')
    ap.add_argument('--split', default='train', help='scene split (val/test: MPC baseline on held-out scenes)')
    ap.add_argument('--scene_seed', type=int, default=0)
    ap.add_argument('--aug_copy', type=int, default=0, help='pose setting: which of the 4 train_aug copies')
    ap.add_argument('--shard', type=int, default=0, help='run scenes shard::n_shards of the chosen list')
    ap.add_argument('--n_shards', type=int, default=1)
    ap.add_argument('--n', type=int, default=64, help='candidates per iteration')
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--knots', type=int, default=8)
    ap.add_argument('--temp', type=float, default=0.1)
    ap.add_argument('--anneal', type=float, default=0.7, help='noise multiplier per iteration')
    ap.add_argument('--h_anneal', type=float, default=1.0, help='knot k noise x exp(-(K-1-k)/(h_anneal K))')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--slots', type=int, default=32)
    ap.add_argument('--max_models', type=int, default=4)
    ap.add_argument('--save_succ', type=int, default=0,
                    help='also keep up to this many successful candidates per scene: a uniform random subset of the '
                         'successes of all iterations (own rng, so the optimisation is unchanged), sorted by key')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    fs = float(os.environ.get('SPARROW_FRICTION_SCALE', '1'))
    if abs(fs - FRIC[a.setting]) > 1e-9:
        raise SystemExit(f'setting {a.setting} needs SPARROW_FRICTION_SCALE={FRIC[a.setting]}, got {fs}')
    dev = os.environ.get('GNR_DEV', 'cpu')
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '4')))
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1000 + a.opt_seed)
    R, refs, split, lo, hi = lib.setup(dev, REFS)
    qr = q_ref_pad(R)
    src, aug = pick_scenes(R, a.n_scenes, a.scene_seed, a.aug_copy, a.split)
    src, aug = src[a.shard::a.n_shards], aug[a.shard::a.n_shards]
    scenes = aug if a.setting == 'pose' else src
    S, K, n = len(scenes), a.knots, a.n
    hz = R['horizon'][scenes]
    ref_op = R['obj_ref'][scenes, :, :3, 3]
    std0 = np.r_[np.full(6, 0.05), np.full(20, 0.25)].astype(np.float32)
    hfac = np.exp(-(K - 1 - np.arange(K)) / (a.h_anneal * K)).astype(np.float32)[:, None]      # (K,1)
    Wk = np.zeros((S, TP, K), np.float32)                     # knots -> padded frames, per scene horizon
    for i, h in enumerate(hz):
        x = np.clip(np.arange(TP) / max(h - 1, 1) * (K - 1), 0, K - 1)
        lo_k = np.floor(x).astype(int); hi_k = np.minimum(lo_k + 1, K - 1); f = x - lo_k
        Wk[i, np.arange(TP), lo_k] += 1 - f; Wk[i, np.arange(TP), hi_k] += f
    mu = np.zeros((S, K, 26), np.float32)
    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    n_succ = np.zeros(S, int)
    first = np.full(S, -1)
    best_cost = np.full(S, np.inf)
    best_ok = np.zeros(S, bool)
    best_lift = np.zeros(S, np.float32)
    best_U = np.zeros((S, TP, 26), np.float32)
    KS = a.save_succ
    if KS:                                   # reservoir by random keys: keep the KS successes with the smallest keys
        krng = np.random.default_rng(5000 + a.opt_seed)
        succ_key = np.full((S, KS), np.inf)
        succ_it = np.zeros((S, KS), np.int8)
        succ_U = np.zeros((S, KS, TP, 26), np.float16)
    hist, t0 = [], time.time()
    ar = np.arange(S)
    for it in range(a.iters):
        sd = std0[None, None] * hfac[None] * (a.anneal ** it)                       # (1,K,26)
        eps = rng.standard_normal((S, n, K, 26)).astype(np.float32)
        eps[:, 0] = 0
        knots = mu[:, None] + sd[:, None] * eps                                       # (S,n,K,26)
        D = np.einsum('stk,snkd->sntd', Wk, knots)                                    # (S,n,TP,26)
        Unp = (qr[scenes][:, None] + D).astype(np.float32)
        U = torch.as_tensor(Unp.reshape(S * n, TP, 26), device=dev)
        tids = np.repeat(scenes, n)
        ti = time.time()
        _, LF, OP = run(pool, refs, tids, lo, hi, lambda s, tid, t, rr: U[rr, t], dev, ret_obj=True)
        sim_sec = time.time() - ti
        ok = success(LF, R['horizon'][tids], OP, R['obj_ref'][tids, :, :3, 3]).reshape(S, n)
        mlift = np.nanmax(LF, 1).reshape(S, n)
        lift = np.clip(mlift / 0.10, 0, 1)
        err = np.linalg.norm(OP.reshape(S, n, -1, 3) - ref_op[:, None, :OP.shape[1]], axis=-1)
        cost = np.nanmean(err, -1) - 0.1 * lift - 1.0 * ok
        z = (cost - cost.min(1, keepdims=True)) / (cost.std(1, keepdims=True) + 1e-6)
        w = np.exp(-z / a.temp)
        w /= w.sum(1, keepdims=True)
        mu = np.einsum('sn,snkd->skd', w, knots).astype(np.float32)
        n_succ += ok.sum(1)
        if KS:
            keys = krng.random((S, n))
            keys[~ok] = np.inf
            for i in np.where(ok.any(1))[0]:
                allk = np.r_[succ_key[i], keys[i]]
                o = np.argsort(allk, kind='stable')[:KS]
                old, new = o[o < KS], o[o >= KS] - KS
                succ_U[i] = np.concatenate([succ_U[i, old], Unp[i, new].astype(np.float16)])
                succ_it[i] = np.r_[succ_it[i, old], np.full(len(new), it + 1, np.int8)]
                succ_key[i] = np.r_[succ_key[i, old], keys[i, new]]
                srt = np.argsort(succ_key[i], kind='stable')          # keep sorted by key (first k = uniform k-subset)
                succ_key[i], succ_it[i], succ_U[i] = succ_key[i, srt], succ_it[i, srt], succ_U[i, srt]
        first[ok.any(1) & (first < 0)] = it + 1
        j = np.argmin(cost, 1)
        cj = cost[ar, j]
        better = cj < best_cost
        best_cost[better] = cj[better]
        best_ok[better] = ok[ar, j][better]
        best_lift[better] = mlift[ar, j][better]
        best_U[better] = Unp[ar, j][better]
        rec = dict(iter=it + 1, budget=(it + 1) * n, sample_sr=float(ok.mean()), solved=float((first > 0).mean()),
                   cost=float(cost.mean()), rollouts_per_sec=round(S * n / sim_sec, 1),
                   min=round((time.time() - t0) / 60, 1))
        hist.append(rec)
        print(json.dumps(rec), flush=True)
    pool.close()
    extra = dict(succ_U=succ_U, succ_it=succ_it, succ_key=succ_key.astype(np.float32),
                 n_saved=np.isfinite(succ_key).sum(1)) if KS else {}
    np.savez_compressed(os.path.join(a.out, 'result.npz'), setting=a.setting, opt_seed=a.opt_seed, scenes=scenes,
                        aug_copy=a.aug_copy, shard=a.shard, n_shards=a.n_shards, friction_scale=fs,
                        src=src, aug=aug, solved=first > 0, first_iter=first, n_succ=n_succ, best_ok=best_ok,
                        best_lift=best_lift, best_cost=best_cost, best_U=best_U.astype(np.float16), **extra)
    json.dump(dict(method='dial-mpc', args=vars(a), friction_scale=fs, scenes=int(S), history=hist,
                   solved=float((first > 0).mean()), rollouts_per_sec=float(np.mean([h['rollouts_per_sec'] for h in hist])),
                   sec=round(time.time() - t0)),
              open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
