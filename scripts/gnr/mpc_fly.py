"""MPC -> GNR flywheel on our setup (GNR paper, appendix I.2 analogue), all on CPU.

  rows    merge the DIAL-MPC shards (mpc_dial.py, <mpc>/**/result.npz): MPC summary (per setting, per seed, per object,
          cross-tabs vs GNR/PPO), training rows = the best candidate of every solved (setting, seed, scene) (or with
          --per_run k up to k saved successful candidates of it, from mpc_dial.py --save_succ), and the
          (eval group -> unsolved scene ids) lists. Eval groups: nominal, fric05, fric15, fric2 (original training
          scenes, each at its own friction) and pose (the 4 train_aug copies, friction 1).
  eval    sample S GNR candidates per scene of one eval group (or the gate list), execute them open loop at the
          group's friction (env SPARROW_FRICTION_SCALE must match), save successes.
  gate    eval on 100 MPC-solved nominal training scenes (S 16): the model must reproduce >= --min of them (exit 1).
  next    round r+1: training rows = previous rows + up to --cap successes per (group, scene) of round r's evals;
          unsolved lists shrink by what round r solved.
  report  final table: per group, scenes, MPC solved, GNR round 1 / round 2 newly solved, never solved.

python scripts/gnr/mpc_fly.py rows --mpc out/mpc_large --out out/fly/r0
SPARROW_FRICTION_SCALE=1.5 python scripts/gnr/mpc_fly.py eval --ckpt out/fly/r1/ema_8000.pt --group fric15 \
    --tids out/fly/r0/unsolved.json --S 64 --out out/fly/r1/eval_fric15
"""
import argparse
import collections
import glob
import json
import os
import time

import numpy as np
import torch

from common import REFS, TP, lib, load_gnr, load_scenes, q_ref_pad, run, sample_controls, success
from sparrowwam.tracker import simpool

REPO = '/scratch/sy3535/code/SparrowWAM'
FRIC = dict(nominal=1.0, pose=1.0, fric05=0.5, fric15=1.5, fric2=2.0)
GROUPS = ('nominal', 'fric05', 'fric15', 'fric2', 'pose')
SETS = ('nominal', 'fric05', 'fric15', 'fric2', 'pose0', 'pose1', 'pose2', 'pose3')
OBJ = {1: 'master_chef_can', 2: 'cracker_box', 3: 'sugar_box', 4: 'tomato_soup_can', 5: 'mustard_bottle',
       6: 'tuna_fish_can', 7: 'pudding_box', 8: 'gelatin_box', 9: 'potted_meat_can', 10: 'banana', 11: 'pitcher_base',
       12: 'bleach_cleanser', 13: 'bowl', 14: 'mug', 15: 'power_drill', 16: 'wood_block', 17: 'scissors',
       18: 'large_marker', 19: 'large_clamp', 20: 'extra_large_clamp', 21: 'foam_brick'}


def group_of(s):
    return 'pose' if s.startswith('pose') else s


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]


def load_mpc(root):
    """{(setting, seed): dict(scenes, src, solved, first_iter, best_ok, best_U, ...)} merged over shards."""
    parts = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(root, '**', 'result.npz'), recursive=True)):
        if 'inert' in f:
            continue
        d = dict(np.load(f))
        s = str(d['setting'])
        if s == 'pose':
            s = f"pose{int(d.get('aug_copy', 0))}"
        parts[(s, int(d['opt_seed']))].append(d)
    res = {}
    for k, ds in parts.items():
        keys = ['scenes', 'src', 'solved', 'first_iter', 'best_ok', 'best_lift', 'best_U', 'n_succ']
        if all('succ_U' in d for d in ds):
            keys += ['succ_U', 'succ_key', 'n_saved']
        m = {key: np.concatenate([d[key] for d in ds]) for key in keys}
        o = np.argsort(m['src'], kind='stable')
        res[k] = {key: v[o] for key, v in m.items()}
    return res


def cmd_rows(a):
    os.makedirs(a.out, exist_ok=True)
    R = dict(np.load(REFS, allow_pickle=True))
    res = load_mpc(a.mpc)
    print('loaded', sorted(res), flush=True)
    unsolved_gnr = set(np.load(f'{REPO}/runs/five/unsolved.npy').tolist())
    sd = np.load(f'{REPO}/runs/gnr/seed/seed.npz')
    ppo = collections.defaultdict(bool)
    for t, k, ok in zip(sd['tid'], sd['kind'], sd['success']):
        if k < 2:
            ppo[int(t)] |= bool(ok)
    rep = dict(settings={}, groups={}, per_scene=[])
    rows = dict(tid=[], U=[], setting=[], seed=[])
    solved_any, scenes_of, src_ref = {}, {}, None
    for s in SETS:
        seeds = sorted(k for (ss, k) in res if ss == s)
        if not seeds:
            continue
        rs = [res[(s, k)] for k in seeds]
        sc = rs[0]['scenes']
        assert all(np.array_equal(r['scenes'], sc) for r in rs), f'{s}: seeds cover different scenes'
        src_ref = rs[0]['src'] if src_ref is None else src_ref
        A = np.stack([r['solved'] for r in rs])                    # (seeds, n)
        anyv, allv = A.any(0), A.all(0)
        solved_any[s], scenes_of[s] = anyv, sc
        n = len(sc)
        fi = np.stack([r['first_iter'] for r in rs])
        iters = int(fi.max(initial=1))
        rep['settings'][s] = dict(
            scenes=n, seeds=seeds, per_seed=[round(float(x), 4) for x in A.mean(1)],
            mean_single_seed=round(float(A.mean()), 4), mean_single_seed_ci=wilson(int(A.sum()), A.size),
            any_seed=round(float(anyv.mean()), 4), any_seed_ci=wilson(int(anyv.sum()), n),
            all_seeds=round(float(allv.mean()), 4), seed_dependent=int((anyv & ~allv).sum()),
            solved_by_iteration={i: round(float(((fi > 0) & (fi <= i)).mean()), 4) for i in range(1, iters + 1)})
        if s in ('nominal', 'pose0'):
            ge = np.array([int(t) not in unsolved_gnr for t in sc]); pp = np.array([ppo[int(t)] for t in sc])
            rep['settings'][s]['vs_gnr'] = dict(mpc_yes_gnr_yes=int((anyv & ge).sum()), mpc_yes_gnr_never=int((anyv & ~ge).sum()),
                                                mpc_no_gnr_yes=int((~anyv & ge).sum()), mpc_no_gnr_never=int((~anyv & ~ge).sum()))
            rep['settings'][s]['vs_ppo'] = dict(mpc_yes_ppo_yes=int((anyv & pp).sum()), mpc_yes_ppo_no=int((anyv & ~pp).sum()),
                                                mpc_no_ppo_yes=int((~anyv & pp).sum()), mpc_no_ppo_no=int((~anyv & ~pp).sum()))
        for r, k in zip(rs, seeds):
            if a.per_run:      # up to per_run saved successes per solved run (first keys = uniform random subset)
                assert 'succ_U' in r, f'{s} seed {k}: no saved successes (run mpc_dial.py with --save_succ)'
                assert a.per_run <= r['succ_U'].shape[1], (a.per_run, r['succ_U'].shape)
                ii, jj = np.where(np.isfinite(r['succ_key'][:, :a.per_run]))
                rows['tid'].append(sc[ii]); rows['U'].append(r['succ_U'][ii, jj].astype(np.float32))
                rows['setting'].append(np.full(len(ii), s)); rows['seed'].append(np.full(len(ii), k))
                continue
            sel = r['best_ok'].astype(bool)
            rows['tid'].append(sc[sel]); rows['U'].append(r['best_U'][sel].astype(np.float32))
            rows['setting'].append(np.full(sel.sum(), s)); rows['seed'].append(np.full(sel.sum(), k))
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(os.path.join(a.out, 'rows.npz'), tid=rows['tid'], U=rows['U'], setting=rows['setting'],
             seed=rows['seed'], success=np.ones(len(rows['tid']), bool),
             max_lift=np.full(len(rows['tid']), 0.1, np.float32))
    # eval groups: unsolved scene ids
    uns = {}
    for g in GROUPS:
        ss = [s for s in SETS if group_of(s) == g and s in solved_any]
        if not ss:
            continue
        tids = np.concatenate([scenes_of[s] for s in ss]); ok = np.concatenate([solved_any[s] for s in ss])
        uns[g] = sorted(int(t) for t in tids[~ok])
        rep['groups'][g] = dict(scenes=int(len(tids)), mpc_solved=int(ok.sum()), unsolved=len(uns[g]))
    json.dump(uns, open(os.path.join(a.out, 'unsolved.json'), 'w'))
    solved_nom = scenes_of['nominal'][solved_any['nominal']] if 'nominal' in solved_any else np.array([], int)
    gate = np.sort(np.random.default_rng(0).choice(solved_nom, min(100, len(solved_nom)), replace=False))
    json.dump(dict(nominal=[int(t) for t in gate]), open(os.path.join(a.out, 'gate.json'), 'w'))
    # per source scene
    for i, t in enumerate(src_ref):
        row = dict(tid=int(t), name=str(R['name'][t]), target_obj=int(R['obj_ids'][t][R['target'][t]]),
                   horizon=int(R['horizon'][t]), gnr_ever=int(t) not in unsolved_gnr, ppo_any=ppo[int(t)])
        for s in solved_any:
            row[s] = bool(solved_any[s][i])
        row['n_settings_solved'] = int(sum(row[s] for s in solved_any))
        rep['per_scene'].append(row)
    ps = rep['per_scene']
    rep['settings_solved_histogram'] = dict(sorted(collections.Counter(r['n_settings_solved'] for r in ps).items()))
    by = collections.defaultdict(lambda: collections.Counter())
    for r in ps:
        by[r['target_obj']]['scenes'] += 1
        for s in solved_any:
            by[r['target_obj']][s] += int(r[s])
    rep['by_object'] = {f'{o} {OBJ.get(o, "?")}': dict(c) for o, c in sorted(by.items(), key=lambda x: -x[1]['scenes'])}
    fr = [s for s in ('fric05', 'nominal', 'fric15', 'fric2') if s in solved_any]
    rep['friction_non_monotone'] = {f'{lo_}_not_{hi_}': int(sum(r[lo_] and not r[hi_] for r in ps))
                                    for lo_, hi_ in zip(fr, fr[1:])}
    rep['never_solved'] = [dict(tid=r['tid'], name=r['name'], obj=OBJ.get(r['target_obj']), gnr_ever=r['gnr_ever'],
                                ppo=r['ppo_any']) for r in ps if r['n_settings_solved'] == 0]
    rep['training_rows'] = dict(rows=int(len(rows['tid'])), scenes=int(len(np.unique(rows['tid']))),
                                per_setting=dict(collections.Counter(rows['setting'].tolist())))
    json.dump(rep, open(os.path.join(a.out, 'mpc_summary.json'), 'w'), indent=1, default=int)
    print(json.dumps({k: rep[k] for k in ('groups', 'settings_solved_histogram', 'training_rows',
                                          'friction_non_monotone')}, default=int))
    for s, v in rep['settings'].items():
        print(f"{s:8s} seeds {v['per_seed']} any {v['any_seed']} {v['any_seed_ci']} all {v['all_seeds']} "
              f"seed-dependent {v['seed_dependent']}")
    print('never solved:', len(rep['never_solved']))


def cmd_eval(a):
    g = a.group
    fs = float(os.environ.get('SPARROW_FRICTION_SCALE', '1'))
    if abs(fs - FRIC[g]) > 1e-9:
        raise SystemExit(f'group {g} needs SPARROW_FRICTION_SCALE={FRIC[g]}, got {fs}')
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '8')))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    tids = np.array(json.load(open(a.tids)).get(g, []), int)
    if a.max_scenes:
        tids = tids[:a.max_scenes]
    t0 = time.time()
    if len(tids) == 0:
        np.savez(a.out + '.npz', tid=np.zeros(0, int), k=np.zeros(0, int), U=np.zeros((0, TP, 26), np.float32),
                 success=np.zeros(0, bool), max_lift=np.zeros(0, np.float32))
        json.dump(dict(group=g, scenes=0, solved=[], frac=0.0), open(a.out + '.json', 'w'))
        return 0.0
    dev = 'cpu'
    m, ck = load_gnr(a.ckpt, dev)
    R, cond, _ = load_scenes(ck['stats'])
    _, refs, split, lo, hi = lib.setup(dev, REFS)
    qr = q_ref_pad(R)
    rows = np.repeat(tids, a.S)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U, _ = sample_controls(m, ck, cond, qr, rows, dev, a.steps, gen, bs=512)
    ts = time.time() - t0
    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    _, LF = run(pool, refs, rows, lo, hi, lambda s, tid, t, rr: U[rr, t], dev)[:2]
    pool.close()
    ok = success(LF, R['horizon'][rows])
    np.savez(a.out + '.npz', tid=rows, k=np.tile(np.arange(a.S), len(tids)), U=U.numpy().astype(np.float32),
             success=ok, max_lift=np.nanmax(LF, 1))
    per = ok.reshape(len(tids), a.S)
    solved = [int(t) for t, x in zip(tids, per.any(1)) if x]
    summ = dict(group=g, friction=fs, ckpt=a.ckpt, S=a.S, scenes=int(len(tids)), solved=solved,
                frac=float(per.any(1).mean()), sample_sr=float(ok.mean()), sample_sec=round(ts),
                sec=round(time.time() - t0))
    json.dump(summ, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'solved'}), flush=True)
    return summ['frac']


def cmd_next(a):
    """Round r+1 rows and unsolved lists from round r's eval files (<prev_eval>/eval_<group>.npz)."""
    os.makedirs(a.out, exist_ok=True)
    P = dict(np.load(a.prev_rows))
    uns = json.load(open(a.prev_unsolved))
    add = dict(tid=[], U=[], setting=[])
    new_uns, gained = {}, {}
    rng = np.random.default_rng(0)
    for g, tl in uns.items():
        f = os.path.join(a.prev_eval, f'eval_{g}.npz')
        if not os.path.exists(f):
            print('missing', f); new_uns[g] = tl; gained[g] = 0
            continue
        Z = np.load(f)
        solved = set()
        for t in np.unique(Z['tid']):
            r = np.where((Z['tid'] == t) & Z['success'])[0]
            if len(r):
                solved.add(int(t))
                r = rng.permutation(r)[:a.cap]
                add['tid'].append(Z['tid'][r]); add['U'].append(Z['U'][r].astype(np.float32))
                add['setting'].append(np.full(len(r), f'gnr_{g}'))
        new_uns[g] = [t for t in tl if t not in solved]
        gained[g] = len(solved)
    if add['tid']:
        A = {k: np.concatenate(v) for k, v in add.items()}
    else:
        A = dict(tid=np.zeros(0, int), U=np.zeros((0, TP, 26), np.float32), setting=np.zeros(0, str))
    tid = np.concatenate([P['tid'], A['tid']])
    np.savez(os.path.join(a.out, 'rows.npz'), tid=tid, U=np.concatenate([P['U'], A['U']]),
             setting=np.concatenate([P['setting'].astype(str), A['setting'].astype(str)]),
             success=np.ones(len(tid), bool), max_lift=np.full(len(tid), 0.1, np.float32))
    json.dump(new_uns, open(os.path.join(a.out, 'unsolved.json'), 'w'))
    print('gained per group', gained, '| rows', len(P['tid']), '->', len(tid), flush=True)


def cmd_report(a):
    S = json.load(open(os.path.join(a.fly, 'r0', 'mpc_summary.json')))
    U0 = json.load(open(os.path.join(a.fly, 'r0', 'unsolved.json')))
    out = dict(groups={}, gate=None)
    gf = os.path.join(a.fly, 'r1', 'gate.json')
    if os.path.exists(gf):
        gj = json.load(open(gf))
        out['gate'] = dict(scenes=gj['scenes'], reproduced=gj['frac'])
    tot = collections.Counter()
    for g, v in S['groups'].items():
        row = dict(scenes=v['scenes'], mpc=v['mpc_solved'])
        left = set(U0.get(g, []))
        for r in (1, 2):
            f = os.path.join(a.fly, f'r{r}', f'eval_{g}.json')
            if os.path.exists(f):
                sv = set(json.load(open(f))['solved']) & left
                row[f'gnr_r{r}'] = len(sv)
                left -= sv
            else:
                row[f'gnr_r{r}'] = None
        row['never'] = len(left)
        for k in ('mpc', 'gnr_r1', 'gnr_r2', 'never'):
            if row[k] is not None:
                row[k + '_pct'] = round(100 * row[k] / max(row['scenes'], 1), 1)
                tot[k] += row[k]
        tot['scenes'] += row['scenes']
        out['groups'][g] = row
    out['total'] = dict(tot)
    out['total_pct'] = {k: round(100 * v / max(tot['scenes'], 1), 1) for k, v in tot.items() if k != 'scenes'}
    hist = {}
    for r in (1, 2):
        hf = os.path.join(a.fly, f'r{r}', 'history.json')
        if os.path.exists(hf):
            hist[f'r{r}'] = json.load(open(hf))[-1]
    out['train_last'] = hist
    json.dump(out, open(os.path.join(a.fly, 'report.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('rows'); p.add_argument('--mpc', required=True); p.add_argument('--out', required=True)
    p.add_argument('--per_run', type=int, default=0,
                   help='0: best candidate per solved run; k: up to k saved successes per run (mpc_dial --save_succ)')
    for name in ('eval', 'gate'):
        p = sp.add_parser(name)
        p.add_argument('--ckpt', required=True); p.add_argument('--tids', required=True)
        p.add_argument('--group', default='nominal'); p.add_argument('--S', type=int, default=64)
        p.add_argument('--steps', type=int, default=10); p.add_argument('--seed', type=int, default=0)
        p.add_argument('--max_scenes', type=int, default=0)
        p.add_argument('--workers', type=int, default=16); p.add_argument('--slots', type=int, default=32)
        p.add_argument('--max_models', type=int, default=4); p.add_argument('--out', required=True)
        p.add_argument('--min', type=float, default=0.3)
    p = sp.add_parser('next')
    p.add_argument('--prev_rows', required=True); p.add_argument('--prev_unsolved', required=True)
    p.add_argument('--prev_eval', required=True); p.add_argument('--cap', type=int, default=8)
    p.add_argument('--out', required=True)
    p = sp.add_parser('report'); p.add_argument('--fly', required=True)
    a = ap.parse_args()
    if a.cmd == 'rows':
        cmd_rows(a)
    elif a.cmd == 'eval':
        cmd_eval(a)
    elif a.cmd == 'gate':
        frac = cmd_eval(a)
        print(f'gate: reproduced {frac:.3f} of MPC-solved nominal training scenes (min {a.min})', flush=True)
        if frac < a.min:
            raise SystemExit(1)
    elif a.cmd == 'next':
        cmd_next(a)
    else:
        cmd_report(a)


if __name__ == '__main__':
    main()
