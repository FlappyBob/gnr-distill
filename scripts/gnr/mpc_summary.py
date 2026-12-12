"""Summary of the small DIAL-MPC study (mpc_dial.py outputs <out>/<setting>_s<seed>/result.npz).

Per setting: scenes solved by optimiser seed 0, seed 1, either, both, and by exactly one (seed disagreement).
Per source scene: how many of the 4 settings were solved. Cross-tabs against the GNR model family (runs/five/unsolved.npy:
training scenes never solved in >= 721 GNR samples) and the PPO seed generator (runs/gnr/seed/seed.npz). Solved
fraction by optimiser budget. Example scenes for videos (same scene, one seed solved, the other not).

python scripts/gnr/mpc_summary.py out/mpc_small
"""
import collections
import glob
import json
import os
import sys

import numpy as np

REPO = '/scratch/sy3535/code/SparrowWAM'
SETTINGS = ('nominal', 'pose', 'fric05', 'fric2')


def main():
    out = sys.argv[1]
    R = np.load(f'{REPO}/runs/E_data/refs_fs1.1_aug4.npz', allow_pickle=True)
    res = {}
    for f in sorted(glob.glob(os.path.join(out, '*', 'result.npz'))):
        d = dict(np.load(f))
        key = (str(d['setting']), int(d['opt_seed']))
        if os.path.basename(os.path.dirname(f)) != f'{key[0]}_s{key[1]}':
            continue                                      # e.g. *_inert_geomfriction: the first, inert friction knob
        res[key] = d
    have = sorted(res)
    print('results:', have)
    if not res:
        raise SystemExit('no results')
    src = next(iter(res.values()))['src']
    unsolved = set(np.load(f'{REPO}/runs/five/unsolved.npy').tolist())
    sd = np.load(f'{REPO}/runs/gnr/seed/seed.npz')
    ppo_any = collections.defaultdict(bool)
    for t, k, ok in zip(sd['tid'], sd['kind'], sd['success']):
        if k < 2:
            ppo_any[int(t)] |= bool(ok)
    rep = dict(n_source_scenes=int(len(src)), settings={}, per_scene=[], examples={})
    solved_any = {}
    for s in SETTINGS:
        r0, r1 = res.get((s, 0)), res.get((s, 1))
        if r0 is None and r1 is None:
            continue
        a0 = r0['solved'] if r0 is not None else np.zeros(len(src), bool)
        a1 = r1['solved'] if r1 is not None else np.zeros(len(src), bool)
        scenes = (r0 if r0 is not None else r1)['scenes']
        either, both = a0 | a1, a0 & a1
        solved_any[s] = either
        gnr_ever = np.array([int(t) not in unsolved for t in scenes])
        ppo = np.array([ppo_any[int(t)] for t in scenes])
        curve = {}
        for r, name in ((r0, 's0'), (r1, 's1')):
            if r is not None:
                fi = r['first_iter']
                curve[name] = {int(i): float(((fi > 0) & (fi <= i)).mean()) for i in range(1, int(fi.max(initial=1)) + 1)}
        rep['settings'][s] = dict(
            seeds=[k for k, r in (('s0', r0), ('s1', r1)) if r is not None],
            solved_s0=float(a0.mean()), solved_s1=float(a1.mean()), either=float(either.mean()),
            both=float(both.mean()), one_seed_only=int((a0 ^ a1).sum()),
            solved_by_iteration=curve,
            vs_gnr=dict(mpc_yes_gnr_yes=int((either & gnr_ever).sum()), mpc_yes_gnr_never=int((either & ~gnr_ever).sum()),
                        mpc_no_gnr_yes=int((~either & gnr_ever).sum()), mpc_no_gnr_never=int((~either & ~gnr_ever).sum()))
            if s in ('nominal', 'pose') else None,
            vs_ppo=dict(mpc_yes_ppo_yes=int((either & ppo).sum()), mpc_yes_ppo_no=int((either & ~ppo).sum()),
                        mpc_no_ppo_yes=int((~either & ppo).sum()), mpc_no_ppo_no=int((~either & ~ppo).sum()))
            if s in ('nominal', 'pose') else None,
            examples_one_seed_only=[dict(tid=int(t), solved_seed=0 if x else 1)
                                    for t, x, y in zip(scenes, a0, a1) if x != y][:10])
    # per source scene: settings solved, target object
    for i, t in enumerate(src):
        row = dict(tid=int(t), name=str(R['name'][t]), target_obj=int(R['obj_ids'][t][R['target'][t]]),
                   horizon=int(R['horizon'][t]), gnr_ever=int(t) not in unsolved, ppo_any=ppo_any[int(t)])
        for s in solved_any:
            row[s] = bool(solved_any[s][i])
        row['n_settings_solved'] = int(sum(row[s] for s in solved_any))
        rep['per_scene'].append(row)
    cnt = collections.Counter(r['n_settings_solved'] for r in rep['per_scene'])
    rep['settings_solved_histogram'] = {int(k): int(v) for k, v in sorted(cnt.items())}
    by_obj = collections.defaultdict(lambda: [0, 0])
    for r in rep['per_scene']:
        by_obj[r['target_obj']][0] += int(r.get('nominal', False)); by_obj[r['target_obj']][1] += 1
    rep['nominal_by_target_object'] = {int(k): dict(solved=v[0], scenes=v[1]) for k, v in sorted(by_obj.items())}
    json.dump(rep, open(os.path.join(out, 'summary_all.json'), 'w'), indent=1)
    print('setting   s0     s1     either both   one-seed-only')
    for s, v in rep['settings'].items():
        print(f"{s:8s} {v['solved_s0']:.3f}  {v['solved_s1']:.3f}  {v['either']:.3f}  {v['both']:.3f}  {v['one_seed_only']}")
    print('settings solved per source scene:', rep['settings_solved_histogram'])
    for s in ('nominal', 'pose'):
        if s in rep['settings']:
            print(s, 'vs GNR', rep['settings'][s]['vs_gnr'], 'vs PPO', rep['settings'][s]['vs_ppo'])


if __name__ == '__main__':
    main()
