"""pass@k curve of the DexYCB GNR (S = 256) and the DIAL-MPC solve rate on the same DexYCB test scenes."""
import argparse
import glob
import json
import math
import os

import numpy as np


def pass_at(c, n, k):
    return float(np.mean([1.0 if n - ci < k else 1.0 - math.comb(n - ci, k) / math.comb(n, k) for ci in c]))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(m - h, 4), round(m + h, 4)]


def curve(path):
    Z = np.load(path)
    tid, ok = Z['tid'], Z['success'].astype(bool)
    scenes = np.unique(tid)
    S = len(tid) // len(scenes)
    c = np.array([ok[tid == t].sum() for t in scenes])
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 128, 256) if k <= S]
    out = {f'pass@{k}': round(pass_at(c, S, k), 4) for k in ks}
    out['scenes'], out['S'] = int(len(scenes)), int(S)
    out['pass@S_ci'] = wilson(int((c > 0).sum()), len(scenes))
    out['solved_scenes'] = [int(t) for t in scenes[c > 0]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    rep = {}
    if a.smoke:
        print(json.dumps(curve(os.path.join(a.root, 'smoke/eval.npz'))))
        Z = np.load(os.path.join(a.root, 'smoke/mpc/result.npz'))
        print('mpc smoke scenes', Z['scenes'].tolist(), 'solved', Z['solved'].tolist())
        return
    for s in ('test', 'val'):
        p = os.path.join(a.root, f'{s}_S256.npz')
        if os.path.exists(p):
            rep[f'gnr_{s}'] = curve(p)
            rep[f'gnr_{s}'].update({k: v for k, v in json.load(open(p.replace('.npz', '.json'))).items()
                                    if k in ('sample_ms_per_traj', 'sim_core_sec_per_rollout')})
    solved, core = {}, []
    for f in sorted(glob.glob(os.path.join(a.root, 'mpc_test_s*/shard*/result.npz'))):
        Z = np.load(f)
        seed = int(Z['opt_seed'])
        for t, ok in zip(Z['scenes'].tolist(), Z['solved'].tolist()):
            solved.setdefault(int(t), {})[seed] = bool(ok)
        log = os.path.join(os.path.dirname(f), 'summary.json')
        if os.path.exists(log):
            j = json.load(open(log))
            core.append((j.get('sec', 0) or 0) * j['args']['workers'] / max(j['scenes'], 1))
    if solved:
        seeds = sorted({s for v in solved.values() for s in v})
        n = len(solved)
        rep['mpc_test'] = dict(scenes=n, seeds=seeds,
                               per_seed={s: round(np.mean([v.get(s, False) for v in solved.values()]), 4) for s in seeds},
                               any_seed=round(np.mean([any(v.values()) for v in solved.values()]), 4),
                               any_seed_ci=wilson(sum(any(v.values()) for v in solved.values()), n),
                               core_sec_per_scene_per_seed=round(float(np.mean(core)), 1) if core else None)
        if 'gnr_test' in rep:
            g = set(rep['gnr_test']['solved_scenes'])
            m = {t for t, v in solved.items() if any(v.values())}
            rep['overlap_test'] = dict(both=len(g & m), gnr_only=len(g - m), mpc_only=len(m - g), neither=n - len(g | m))
    json.dump(rep, open(os.path.join(a.root, 'report.json'), 'w'), indent=1)
    L = ['# DexYCB test-time scaling and MPC on the same scenes', '']
    for s in ('test', 'val'):
        r = rep.get(f'gnr_{s}')
        if r:
            L.append(f"GNR {s} ({r['scenes']} scenes, S {r['S']}): " + ', '.join(f'{k} {v}' for k, v in r.items() if k.startswith('pass@') and k != 'pass@S_ci')
                     + f"; CI at S {r['pass@S_ci']}")
    if 'mpc_test' in rep:
        L.append('MPC test: ' + json.dumps(rep['mpc_test']))
    if 'overlap_test' in rep:
        L.append('overlap: ' + json.dumps(rep['overlap_test']))
    open(os.path.join(a.root, 'report.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
