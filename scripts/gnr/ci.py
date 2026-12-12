"""Confidence intervals for pass@k from collect.py / closed_loop.py eval files.

Each method = one or more files (training seeds), comma-joined; per scene the unbiased pass@k is averaged over the
files, then the mean over scenes gets a 95% bootstrap CI (resampling scenes). With --ref, the paired difference
(method - ref, same scenes) gets its own bootstrap CI.

python scripts/gnr/ci.py --k 1,4,16,64 --ref runs/gnr/fly/v0_test64.npz \
    fly=runs/gnr/fly/r2_s0_test64.npz,runs/gnr/fly/r2_s1_test64.npz
"""
import argparse
import json
import math

import numpy as np


def per_scene(files, k, scenes=None):
    out = []
    for f in files.split(','):
        Z = np.load(f)
        tid, ok = Z['tid'], Z['success']
        sc = np.unique(tid) if scenes is None else scenes
        v = []
        for s in sc:
            o = ok[tid == s]; n, c = len(o), int(o.sum())
            v.append(1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k))
        out.append(np.array(v))
        scenes = sc
    return np.mean(out, 0), np.array([o.mean() for o in out]), scenes


def boot(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(x), (B, len(x)))
    m = x[i].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('methods', nargs='+', help='name=file[,file...]')
    ap.add_argument('--k', default='1,4,16,64')
    ap.add_argument('--ref', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    res = {}
    for k in map(int, a.k.split(',')):
        ref = per_scene(a.ref, k) if a.ref else None
        for spec in a.methods:
            name, files = spec.split('=', 1)
            try:
                v, seeds, sc = per_scene(files, k, ref[2] if ref else None)
            except ValueError:
                continue
            r = dict(mean=float(v.mean()), ci=boot(v), seeds=[round(float(s), 4) for s in seeds], n_scenes=len(v))
            if ref is not None:
                d = v - ref[0]
                r.update(diff=float(d.mean()), diff_ci=boot(d))
            res.setdefault(name, {})[k] = r
            extra = f"  diff {r['diff']*100:+.1f} [{r['diff_ci'][0]*100:+.1f}, {r['diff_ci'][1]*100:+.1f}]" if ref else ''
            print(f"{name:28s} pass@{k:<3d} {r['mean']*100:5.1f} [{r['ci'][0]*100:.1f}, {r['ci'][1]*100:.1f}]"
                  f"  seeds {[round(float(s) * 100, 1) for s in seeds]}{extra}")
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
