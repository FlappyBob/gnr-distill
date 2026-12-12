"""Golden-ticket noise search for a flow policy: K fixed initial-noise vectors, each scored on a subset of train
scenes; the best one is then evaluated on the test scenes (the policy becomes deterministic).

MUJOCO_GL=egl python scripts/sim/golden_ticket.py --run runs/night/D_lam01_s0 --steps 2 --K 16 --out runs/sim/golden/D_s0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402
from eval_physics import load_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=2)
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--n_train', type=int, default=120)
    ap.add_argument('--exec_k', type=int, default=4)
    ap.add_argument('--workers', type=int, default=96)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    rng = np.random.default_rng(a.seed)
    train = rollout.make_tasks(data, fw.TRAIN)
    sub = [train[i] for i in rng.choice(len(train), a.n_train, replace=False)]
    test = rollout.make_tasks(data, fw.TEST)
    model, args = load_run(a.run)
    H, dx = model.H, model.dx
    g = torch.Generator().manual_seed(a.seed)
    cands = [torch.zeros(H, dx)] + [torch.randn(H, dx, generator=g) for _ in range(a.K - 1)]
    scores = []
    for k, nz in enumerate(cands):
        pol = rollout.PolicyAdapter(model, args['route'], data['can_pts'], steps=a.steps, fixed_noise=nz)
        res = rollout.run_rollouts(pol, sub, n_workers=a.workers, exec_k=a.exec_k, history='intent', render=False,
                                   log=lambda m: None)
        scores.append(float(np.mean([r['success'] for r in res])))
        print(f'candidate {k} ({"zero" if k == 0 else "random"}): train SR {scores[-1]:.3f}', flush=True)
    best = int(np.argmax(scores))
    out = dict(scores=scores, best=best)
    for name, k in (('best', best), ('zero', 0), ('median', int(np.argsort(scores)[len(scores) // 2]))):
        pol = rollout.PolicyAdapter(model, args['route'], data['can_pts'], steps=a.steps, fixed_noise=cands[k])
        res = rollout.run_rollouts(pol, test, n_workers=a.workers, exec_k=a.exec_k, history='intent', render=False,
                                   log=lambda m: None)
        out[f'test_{name}'] = float(np.mean([r['success'] for r in res]))
        print(f'test with {name} noise (candidate {k}): SR {out[f"test_{name}"]:.3f}', flush=True)
    torch.save(cands[best], os.path.join(a.out, 'best_noise.pt'))
    json.dump(out, open(os.path.join(a.out, 'golden.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
