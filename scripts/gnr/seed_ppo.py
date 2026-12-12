"""GNR seed data and seed-generator baselines: closed-loop rollouts of the route E PPO tracker (E_ppo/v0, GT-reference
interface) on every scene of refs_fs1.1_aug4, recording the executed joint commands.

train: 1 deterministic + 7 stochastic (policy std) rollouts per scene; train_aug (4 rotated/shifted copies of every
train scene): 1 + 3; val/test: 1 + 63 (the seed generator's own pass@S) + the zero-residual reference replay (IK).

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl python scripts/gnr/seed_ppo.py --out runs/gnr/seed
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from common import C, REFS, lib, run, success, pass_at
from sparrowwam.tracker import simpool
from render import load_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/E_ppo/v0/last.pt')
    ap.add_argument('--out', default='runs/gnr/seed')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--slots', type=int, default=32)
    ap.add_argument('--max_models', type=int, default=8, help='built scenes each simulator worker keeps (~0.5 GB each)')
    ap.add_argument('--noise', type=float, default=1.0, help='x the policy std for the stochastic rollouts')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    R, refs, split, lo, hi = lib.setup(dev, REFS)
    pi = load_policy(a.ckpt, dev)
    std = torch.load(a.ckpt, map_location=dev)['ac']['log_std'].exp() * a.noise
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    rows = []                                                # (tid, kind) kind: 0 det, 1 stochastic, 2 zero
    for s, (n_det, n_sto, zero) in dict(train=(1, 7, 0), train_aug=(1, 3, 0), val=(1, 63, 1), test=(1, 63, 1)).items():
        for tid in split[s]:
            rows += [(tid, 0)] * n_det + [(tid, 1)] * n_sto + [(tid, 2)] * zero
    tids = np.array([r[0] for r in rows]); kind = np.array([r[1] for r in rows])
    kind_t = torch.as_tensor(kind, device=dev)

    def cmd_fn(s, tid, t, rr):
        act = pi(C.policy_obs(s, refs, tid, t))
        act = act + (kind_t[rr] == 1).float()[:, None] * std * torch.randn(act.shape, device=dev, generator=gen)
        act = act * (kind_t[rr] != 2).float()[:, None]
        return C.command(refs, tid, t, act, lo, hi)

    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    t0 = time.time()
    CM, LF = run(pool, refs, tids, lo, hi, cmd_fn, dev)
    pool.close()
    ok = success(LF, R['horizon'][tids])
    np.savez_compressed(os.path.join(a.out, 'seed.npz'), tid=tids, kind=kind, success=ok,
                        max_lift=np.nanmax(LF, 1), cmd=CM)
    summ = dict(sec=round(time.time() - t0), rollouts=len(tids))
    for s in ('train', 'train_aug', 'val', 'test'):
        m = np.isin(tids, split[s])
        summ[f'{s}_det'] = float(ok[m & (kind == 0)].mean())
        summ[f'{s}_sto'] = float(ok[m & (kind == 1)].mean())
        summ[f'{s}_scenes_any'] = float(np.mean([ok[(tids == t) & (kind < 2)].any() for t in split[s]]))
        if s in ('val', 'test'):
            summ[f'{s}_zero'] = float(ok[m & (kind == 2)].mean())
            c = [ok[(tids == t) & (kind == 1)].sum() for t in split[s]]
            summ[f'{s}_sto_pass'] = {k: pass_at(c, [63] * len(c), k) for k in (1, 4, 16, 63)}
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
