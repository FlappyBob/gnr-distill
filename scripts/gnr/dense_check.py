"""Dense MPC data for GNR (2026-12-01): is GNR's 55% reproduction limited by data (1 vs up to k MPC successes per
solved run) or by training (8k vs 24k steps)?

  saved   smoke check of mpc_dial.py --save_succ: saved counts = min(K, successes), solved <=> something saved, keys
          sorted, and the saved (float16) successes re-executed open loop still succeed (>= --min, else exit 1).
  repro   the dense MPC rerun (same optimiser seeds) is complete (--expect shard files, else exit 1); per (setting, seed)
          agreement of `solved` with the earlier run that kept only the best candidate.
  report  per arm (rows per solved run) and checkpoint: reproduction on the 100 MPC-solved nominal gate scenes
          (pass@1/4/16/64 from S=64), paired comparison with the baseline arm, and newly solved MPC failures per group.

python scripts/gnr/dense_check.py saved --res out/dense_smoke/mpc/nominal_s0/shard0/result.npz
python scripts/gnr/dense_check.py repro --new out/mpc_dense --old out/mpc_large --expect 96 --out out/dense/mpc_repro.json
python scripts/gnr/dense_check.py report --root out/dense --arms k1,k8,k32 --gate_steps 8000,16000,24000 \
    --eval_steps 8000,24000
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GROUPS = ('nominal', 'fric05', 'fric15', 'fric2', 'pose')


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def pass_at(c, n, k):
    return float(np.mean([1.0 if ni - ci < k else 1.0 - math.comb(ni - ci, k) / math.comb(ni, k)
                          for ci, ni in zip(c, n)]))


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_saved(a):
    import torch
    from common import REFS, lib, run, success
    from sparrowwam.tracker import simpool
    d = np.load(a.res)
    KS = d['succ_U'].shape[1]
    ns, nsv, key = d['n_succ'], d['n_saved'], d['succ_key']
    fin = np.isfinite(key)
    checks = {
        'n_saved = min(K, n_succ)': bool((nsv == np.minimum(KS, ns)).all()),
        'solved <=> saved': bool(((nsv > 0) == d['solved']).all()),
        'finite keys = n_saved': bool((fin.sum(1) == nsv).all()),
        'keys sorted': bool((np.diff(np.where(fin, key, 2.0), axis=1) >= 0).all()),
        'iterations in range': bool((d['succ_it'][fin] >= 1).all()),
    }
    print(json.dumps(dict(scenes=len(ns), solved=int(d['solved'].sum()), n_succ=ns.tolist(), n_saved=nsv.tolist(),
                          checks=checks)), flush=True)
    if not all(checks.values()):
        raise SystemExit('saved-success bookkeeping failed')
    ii, jj = np.where(fin)
    if len(ii) == 0:
        raise SystemExit('no successes saved: cannot check re-execution')
    tids = d['scenes'][ii]
    U = torch.as_tensor(d['succ_U'][ii, jj].astype(np.float32))
    R, refs, split, lo, hi = lib.setup('cpu', REFS)
    pool = simpool.SimPool(REFS, a.workers, a.slots, 4)
    _, LF = run(pool, refs, tids, lo, hi, lambda s, tid, t, rr: U[rr, t], 'cpu')[:2]
    pool.close()
    ok = success(LF, R['horizon'][tids])
    print(f're-executed {len(ok)} saved successes (float16): {ok.mean():.3f} succeed (min {a.min})', flush=True)
    if ok.mean() < a.min:
        raise SystemExit(1)


def cmd_repro(a):
    from mpc_fly import load_mpc
    files = glob.glob(os.path.join(a.new, '**', 'result.npz'), recursive=True)
    print(f'{len(files)} result files (expect {a.expect})', flush=True)
    if len(files) < a.expect:
        raise SystemExit('dense MPC incomplete')
    new, old = load_mpc(a.new), load_mpc(a.old)
    out = {}
    for k in sorted(new):
        n = new[k]
        rec = dict(scenes=int(len(n['scenes'])), solved_new=int(n['solved'].sum()),
                   saved_mean=round(float(n['n_saved'][n['solved']].mean()), 1) if n['solved'].any() else 0.0)
        if k in old and np.array_equal(old[k]['scenes'], n['scenes']):
            o = old[k]
            rec.update(solved_old=int(o['solved'].sum()), agree=round(float((o['solved'] == n['solved']).mean()), 4),
                       best_U_equal=round(float(np.mean([np.array_equal(x, y) for x, y in
                                                         zip(o['best_U'], n['best_U'])])), 4))
        out[f'{k[0]}_s{k[1]}'] = rec
        print(k, rec, flush=True)
    tot = dict(solved_new=sum(v['solved_new'] for v in out.values()),
               solved_old=sum(v.get('solved_old', 0) for v in out.values()),
               agree=round(float(np.mean([v['agree'] for v in out.values() if 'agree' in v])), 4))
    print('total', tot, flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(total=tot, per_run=out), open(a.out, 'w'), indent=1)


def cmd_report(a):
    arms = a.arms.split(',')
    gsteps = [int(x) for x in a.gate_steps.split(',')]
    esteps = [int(x) for x in a.eval_steps.split(',')]
    S0 = json.load(open(os.path.join(a.root, arms[0], 'r0', 'mpc_summary.json')))
    n_total = sum(v['scenes'] for v in S0['groups'].values())
    rep = dict(total_scene_settings=n_total, mpc_solved=sum(v['mpc_solved'] for v in S0['groups'].values()),
               unsolved={g: v['unsolved'] for g, v in S0['groups'].items()}, arms={})
    gate_ok = {}
    for arm in arms:
        A = dict(gate={}, eval={})
        sj = os.path.join(a.root, arm, 'r0', 'mpc_summary.json')
        if os.path.exists(sj):
            A['training_rows'] = json.load(open(sj))['training_rows']
        hf = os.path.join(a.root, arm, 'r1', 'history.json')
        if os.path.exists(hf):
            A['train'] = {h['step']: dict(loss=round(h['loss'], 4), min=h['min']) for h in json.load(open(hf))
                          if h['step'] in gsteps}
        for st in gsteps:
            f = os.path.join(a.root, arm, 'r1', f'gate_{st}.npz')
            if not os.path.exists(f):
                continue
            Z = np.load(f)
            t = np.unique(Z['tid'])
            c = np.array([Z['success'][Z['tid'] == x].sum() for x in t])
            n = np.array([(Z['tid'] == x).sum() for x in t])
            gate_ok[(arm, st)] = dict(zip(t.tolist(), (c > 0).tolist()))
            k16 = int(round(pass_at(c, n, 16) * len(t)))
            A['gate'][st] = dict(scenes=int(len(t)), S=int(n.max()), any=round(float((c > 0).mean()), 4),
                                 any_ci=wilson(int((c > 0).sum()), len(t)), sample_sr=round(float(c.sum() / n.sum()), 4),
                                 **{f'pass@{k}': round(pass_at(c, n, k), 4) for k in (1, 4, 16, 64) if k <= n.min()},
                                 pass16_ci=wilson(k16, len(t)))
        for st in esteps:
            row, tot = {}, 0
            for g in GROUPS:
                f = os.path.join(a.root, arm, 'r1', f'eval_{st}_{g}.json')
                if not os.path.exists(f):
                    continue
                j = json.load(open(f))
                row[g] = dict(scenes=j['scenes'], solved=len(j['solved']), sample_sr=round(j.get('sample_sr', 0), 5))
                tot += len(j['solved'])
            if row:
                row['total'] = dict(solved=tot, pct_of_all=round(100 * tot / n_total, 2),
                                    frac_of_unsolved=round(tot / max(1, sum(rep['unsolved'].values())), 4))
                A['eval'][st] = row
        rep['arms'][arm] = A
    base = (arms[0], gsteps[0])
    rep['paired_vs_' + f'{base[0]}_{base[1]}'] = {}
    if base in gate_ok:
        for k, v in gate_ok.items():
            if k == base:
                continue
            b0 = gate_ok[base]
            only_new = sum(v[t] and not b0.get(t, False) for t in v)
            only_base = sum(b0[t] and not v.get(t, False) for t in b0)
            rep['paired_vs_' + f'{base[0]}_{base[1]}'][f'{k[0]}_{k[1]}'] = dict(
                only_this=only_new, only_base=only_base, mcnemar_p=round(mcnemar(only_new, only_base), 4))
    json.dump(rep, open(os.path.join(a.root, 'report.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('saved'); p.add_argument('--res', required=True); p.add_argument('--min', type=float, default=0.9)
    p.add_argument('--workers', type=int, default=16); p.add_argument('--slots', type=int, default=32)
    p = sp.add_parser('repro'); p.add_argument('--new', required=True); p.add_argument('--old', required=True)
    p.add_argument('--expect', type=int, default=96); p.add_argument('--out', required=True)
    p = sp.add_parser('report'); p.add_argument('--root', required=True); p.add_argument('--arms', required=True)
    p.add_argument('--gate_steps', required=True); p.add_argument('--eval_steps', required=True)
    a = ap.parse_args()
    dict(saved=cmd_saved, repro=cmd_repro, report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
