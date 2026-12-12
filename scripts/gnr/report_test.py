"""Test-set summary of the GNR follow-ups: per method, pass@k averaged over 3 training seeds with a 95% bootstrap CI
over the 100 test scenes, the paired difference to the paper GNR (v0, same seeds), and the per-S curves for the figure.
Writes runs/gnr/test/summary.json.

python scripts/gnr/report_test.py
"""
import json
import math

import numpy as np

from ci import boot

T = 'runs/gnr/test'
METHODS = {
    'v0': ['runs/gnr/fly/v0_test64.npz', 'runs/gnr/v0_s1/test_5000/eval.npz', 'runs/gnr/v0_s2/test_5000/eval.npz'],
    'v0_T0.5': [f'{T}/v0_T0.5_s{i}.npz' for i in range(3)],
    'v0_zero': [f'{T}/v0_zero_s{i}.npz' for i in range(3)],
    'r1': [f'{T}/r1_s{i}.npz' for i in range(3)],
    'fly': [f'{T}/fly_s{i}.npz' for i in range(3)],
    'fly_zero': [f'{T}/fly_zero_s{i}.npz' for i in range(3)],
    'cfg': [f'{T}/cfg_s{i}.npz' for i in range(3)],
    'cl': [f'{T}/cl_s{i}.npz' for i in range(3)],
    'cl_wm4': [f'{T}/cl_wm4_s{i}.npz' for i in range(3)],
    'clfly': [f'{T}/clfly_s{i}.npz' for i in range(3)],
    'clfly_zero': [f'{T}/clfly_zero_s{i}.npz' for i in range(3)],
}
KS = (1, 2, 4, 8, 16, 32, 64)


def per_scene(f, k, scenes):
    Z = np.load(f)
    tid, ok = Z['tid'], Z['success']
    out = []
    for s in scenes:
        o = ok[tid == s]; n, c = len(o), int(o.sum())
        out.append(np.nan if k > n else (1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)))
    return np.array(out)


def main():
    R = dict(np.load('/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz', allow_pickle=True))
    scenes = np.where(R['split'] == 'test')[0]
    res = {}
    for name, files in METHODS.items():
        try:
            per = {k: np.stack([per_scene(f, k, scenes) for f in files]) for k in KS}
        except FileNotFoundError as e:
            print('missing', name, e); continue
        r = {}
        for k in KS:
            if np.isnan(per[k]).any():
                continue
            v = per[k].mean(0)
            r[k] = dict(mean=float(v.mean()), ci=boot(v), seeds=[float(x) for x in per[k].mean(1)])
            if name != 'v0' and 'v0' in res and k in res['v0']:
                d = v - res['v0'][k]['_v']
                r[k].update(diff=float(d.mean()), diff_ci=boot(d))
            r[k]['_v'] = v
        res[name] = r
    # PPO tracker (seed generator): deterministic closed loop and stochastic pass@k (63 rollouts per scene)
    S = np.load('runs/gnr/seed/seed.npz')
    det = np.array([S['success'][(S['tid'] == s) & (S['kind'] == 0)][0] for s in scenes]).astype(float)
    res['ppo_det'] = {1: dict(mean=float(det.mean()), ci=boot(det), _v=det)}
    sto = {}
    for k in (1, 2, 4, 8, 16, 32):
        v = []
        for s in scenes:
            o = S['success'][(S['tid'] == s) & (S['kind'] == 1)]; n, c = len(o), int(o.sum())
            v.append(1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k))
        v = np.array(v); sto[k] = dict(mean=float(v.mean()), ci=boot(v), _v=v)
    res['ppo_sto'] = sto
    for name in ('fly_zero', 'clfly_zero', 'v0_zero'):                     # single deterministic sample vs PPO det
        if name in res:
            d = res[name][1]['_v'] - det
            res[name][1].update(diff_ppo=float(d.mean()), diff_ppo_ci=boot(d))
    for name, r in res.items():
        line = '  '.join(f"@{k} {v['mean']*100:.1f} [{v['ci'][0]*100:.1f},{v['ci'][1]*100:.1f}]"
                         + (f" d{v['diff']*100:+.1f}[{v['diff_ci'][0]*100:+.1f},{v['diff_ci'][1]*100:+.1f}]" if 'diff' in v else '')
                         + (f" dPPO{v['diff_ppo']*100:+.1f}[{v['diff_ppo_ci'][0]*100:+.1f},{v['diff_ppo_ci'][1]*100:+.1f}]" if 'diff_ppo' in v else '')
                         for k, v in r.items() if k in (1, 4, 16, 64))
        seeds = r[1].get('seeds')
        print(f'{name:11s} {line}' + (f"  seeds@1 {[round(s*100, 1) for s in seeds]}" if seeds else ''))
    for r in res.values():
        for v in r.values():
            v.pop('_v', None)
    json.dump(res, open(f'{T}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
