"""Flywheel v3: expert iteration on procedurally varied train scenes.

Every round draws fresh scenes from the train layouts (whole layout + initial hand history rotated about the target
object by U(-rot, rot) and shifted by up to `shift` in x/y), rolls the current policy out once per scene, keeps the
successes (one per scene), and fine-tunes on DexYCB + every success so far. Test evaluation after each round uses
fixed settings, so rounds are comparable.

MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1 python scripts/sim/flywheel_v3.py --init runs/night/D_lam01_s1 --out runs/fly3/D_s1
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402


def vary_task(t, rng, rot, shift, tag):
    c = t['objects'][t['target']][1][:3, 3].copy()
    th = float(rng.uniform(-rot, rot))
    dp = np.r_[rng.uniform(-shift, shift, 2), 0.0]
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    objs = []
    for oid, M in t['objects']:
        M2 = M.copy()
        M2[:3, :3] = R @ M[:3, :3]
        M2[:3, 3] = R @ (M[:3, 3] - c) + c + dp
        objs.append((oid, M2))
    hist = rollout.perturb_keypoints(t['hist'], dict(rz=th, dp=dp), c)
    return dict(t, objects=objs, hist=hist, name=f"{t['name']}#{tag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--route', default='D')
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--scenes', type=int, default=2100, help='varied scenes per round')
    ap.add_argument('--rot', type=float, default=0.6)
    ap.add_argument('--shift', type=float, default=0.05)
    ap.add_argument('--temp', type=float, default=1.0, help='sampling temperature during collection')
    ap.add_argument('--eval_temp', type=float, default=0.6)
    ap.add_argument('--ft_steps', type=int, default=4000)
    ap.add_argument('--ft_lr', type=float, default=1e-4)
    ap.add_argument('--dup', type=int, default=1)
    ap.add_argument('--workers', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = os.path.join(a.out, 'log.txt')
    rng = np.random.default_rng(a.seed)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    base = rollout.make_tasks(data, fw.TRAIN)
    hist = json.load(open(os.path.join(a.out, 'history.json'))) if os.path.exists(os.path.join(a.out, 'history.json')) else []
    run, all_seqs = a.init, []

    def evaluate(run, out):
        if not os.path.exists(os.path.join(out, 'eval.json')):
            subprocess.run([fw.PY, '-W', 'ignore', f'{fw.REPO}/scripts/sim/policy_eval.py', '--run', run, '--split', 'test',
                            '--out', out, '--steps', '2', '--exec_k', '4', '--repeats', '5', '--temp', str(a.eval_temp),
                            '--videos', '0', '--workers', str(a.workers)], check=True, capture_output=True)
        return json.load(open(os.path.join(out, 'eval.json')))['summary']

    ev = evaluate(run, os.path.join(a.out, 'eval_r0'))
    fw.log(f'round 0 ({run}): test SR {ev["success"]:.3f} +- {ev["success_se"]:.3f}', L)
    hist = [dict(round=0, run=run, test=ev['success'], se=ev['success_se'])]
    for r in range(1, a.rounds + 1):
        t0 = time.time()
        tasks = [vary_task(base[i], rng, a.rot, a.shift, f'r{r}_{k}')
                 for k, i in enumerate(rng.integers(0, len(base), a.scenes))]
        model, args = fw.load_run(run)
        pol = rollout.PolicyAdapter(model, a.route, data['can_pts'], steps=2, temp=a.temp)
        res = rollout.run_rollouts(pol, tasks, n_workers=a.workers, exec_k=4, history='intent', render=False,
                                   log=lambda m: None)
        del model, pol; torch.cuda.empty_cache()
        sr = float(np.mean([x['success'] for x in res]))
        seqs, st = fw.episodes_to_sequences(tasks, res, 200 + r, relabel=False)
        all_seqs += seqs
        fw.log(f'round {r}: {len(tasks)} varied train scenes, SR {sr:.3f}, kept {len(seqs)}, total {len(all_seqs)} '
               f'[{time.time() - t0:.0f}s]', L)
        npz = os.path.join(a.out, f'data_r{r}.npz')
        fw.build_npz(f'{fw.REPO}/data/dexycb_proc/dexycb.npz', all_seqs, npz, dup=a.dup)
        new = os.path.join(a.out, f'ckpt_r{r}')
        ck = torch.load(os.path.join(run, 'best.pt'), map_location='cpu')['args']
        cmd = [fw.PY, f'{fw.REPO}/scripts/baselines/train_route.py', '--route', a.route, '--data', npz, '--out', new,
               '--init', run, '--steps', str(a.ft_steps), '--lr', str(a.ft_lr), '--splits', 'train_fly,val,test',
               '--select', 'last', '--skip_test', '--eval_every', str(a.ft_steps)]
        for k in ('lam', 'd', 'layers', 'head_layers', 'horizon', 'anchor'):
            if ck.get(k) is not None:
                cmd += [f'--{k}', str(ck[k])]
        for k in ('hand_cloud', 'aux'):
            if ck.get(k):
                cmd += [f'--{k}']
        subprocess.run(cmd, check=True, capture_output=True)
        run = new
        ev = evaluate(run, os.path.join(a.out, f'eval_r{r}'))
        fw.log(f'round {r}: test SR {ev["success"]:.3f} +- {ev["success_se"]:.3f}', L)
        hist.append(dict(round=r, run=run, collect_sr=sr, kept=len(seqs), test=ev['success'], se=ev['success_se']))
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
