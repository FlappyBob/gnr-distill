"""Open-loop retargeting success (pass@S) on val/test scenes, every candidate executed from the settled initial
state: u = clip(q_ref + residual).

--method gnr     GNR samples (--ckpt, Euler --steps)
--method nn      residuals of the successful seed rollouts of the nearest training scenes (normalised reference +
                 object trajectory, L2), nearest scene first: retrieval instead of generation
--method noise   temporally smooth Gaussian residuals with the seed residuals' per-joint mean and std
--method replay  the seed's own deterministic closed-loop commands replayed open loop (determinism check)

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl python scripts/gnr/eval_gnr.py --method gnr \
    --ckpt runs/gnr/v0/ema_20000.pt --split val --S 64 --out runs/gnr/v0/val_20000
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import C, GNR, REFS, TP, lib, load_scenes, pass_at, q_ref_pad, run, seed_rows, success
from sparrowwam.tracker import simpool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='gnr', choices=['gnr', 'nn', 'noise', 'replay'])
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--seed_dir', default='runs/gnr/seed')
    ap.add_argument('--split', default='val')
    ap.add_argument('--S', type=int, default=64)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--smooth', type=float, default=3.0, help='noise: Gaussian time-filter sigma (frames)')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--slots', type=int, default=32)
    ap.add_argument('--max_models', type=int, default=8, help='built scenes each simulator worker keeps (~0.5 GB each)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev) if a.ckpt else None
    R, cond, stats = load_scenes(ck['stats'] if ck else None)
    _, refs, split, lo, hi = lib.setup(dev, REFS)
    qr = q_ref_pad(R)
    scenes = split[a.split]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    g = lambda x: torch.as_tensor(x, device=dev)

    if a.method == 'replay':
        S_ = np.load(os.path.join(a.seed_dir, 'seed.npz'))
        sel = np.isin(S_['tid'], scenes) & (S_['kind'] == 0)
        tids, U = S_['tid'][sel], np.concatenate([S_['cmd'][sel], np.zeros((sel.sum(), TP - S_['cmd'].shape[1], 26),
                                                                               np.float32)], 1)
        ref_ok = S_['success'][sel]
    else:
        tids = np.repeat(scenes, a.S)
        if a.method == 'gnr':
            m = GNR().to(dev); m.load_state_dict(ck['model']); m.eval()
            mu, sd = g(ck['mu']), g(ck['sd'])
            seq, pts, pm = g(cond['seq']), g(cond['pts']), g(cond['pm'])
            out = []
            for i in range(0, len(tids), 1024):
                t = g(tids[i:i + 1024])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    x = m.sample(seq[t], pts[t], pm[t], a.steps, gen).float()
                out.append(x * sd + mu + (0 if ck['args']['absolute'] else g(qr)[t]))
            U = torch.cat(out).cpu().numpy()
        else:
            ttid, TU = seed_rows(R, a.seed_dir)
            D = TU - qr[ttid]
            v = cond['valid'][ttid].astype(bool)
            mu, sd = D[v].mean(0), D[v].std(0)
            if a.method == 'noise':
                e = torch.randn(len(tids), 26, TP + 24, device=dev, generator=gen)
                k = torch.exp(-0.5 * (torch.arange(-12, 13, device=dev) / a.smooth) ** 2)
                k = (k / k.norm())[None, None].repeat(26, 1, 1)
                e = F.conv1d(e, k, groups=26).transpose(1, 2).cpu().numpy()        # (n,TP,26), unit variance
                U = qr[tids] + mu + sd * e
            else:
                f = cond['seq'][:, :, :35].reshape(len(R['split']), -1)
                cand = np.unique(ttid)
                U = []
                for s in scenes:
                    order = cand[np.argsort(((f[cand] - f[s]) ** 2).sum(1))]
                    rows = np.concatenate([np.where(ttid == c)[0] for c in order[:a.S]])[:a.S]
                    U.append(qr[s] + D[rows])
                U = np.concatenate(U)
    U = g(U.astype(np.float32))
    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    t0 = time.time()
    _, LF = run(pool, refs, tids, lo, hi, lambda s, tid, t, rr: U[rr, t], dev)
    pool.close()
    ok = success(LF, R['horizon'][tids])
    np.savez_compressed(os.path.join(a.out, 'eval.npz'), tid=tids, success=ok, max_lift=np.nanmax(LF, 1))
    summ = dict(method=a.method, ckpt=a.ckpt, split=a.split, n_scenes=len(scenes), sec=round(time.time() - t0))
    if a.method == 'replay':
        summ.update(replay_sr=float(ok.mean()), closed_loop_sr=float(ref_ok.mean()), agree=float((ok == ref_ok).mean()))
    else:
        c = [ok[tids == s].sum() for s in scenes]
        summ['pass'] = {k: pass_at(c, [a.S] * len(c), k) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256) if k <= a.S}
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
