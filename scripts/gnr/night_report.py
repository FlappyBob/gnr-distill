"""Summarise the coverage-expanding flywheel night (scripts/gnr/night.py): val per round, flywheel collection coverage
(train scenes solved, cumulative), test pass@k with 95% bootstrap CIs (3 training seeds, paired vs plain and v0).
Writes runs/gnr/night/report.json and prints markdown tables.

python scripts/gnr/night_report.py
"""
import json
import math
import os

import numpy as np

from ci import boot

O = 'runs/gnr/night'
EV = f'{O}/eval'
METHODS = ['plain', 'wt', 'adp', 'adprep']
KS = (1, 4, 16, 64)
REFS = '/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz'
V0_TEST = ['runs/gnr/fly/v0_test64.npz', 'runs/gnr/v0_s1/test_5000/eval.npz', 'runs/gnr/v0_s2/test_5000/eval.npz']


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def per_scene(f, k, scenes):
    Z = np.load(f)
    tid, ok = Z['tid'], Z['success']
    out = []
    for s in scenes:
        o = ok[tid == s]; n, c = len(o), int(o.sum())
        out.append(1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k))
    return np.array(out)


def data_file(m, r):
    if r == 1:
        return f'{O}/adprep_d1.npz' if m == 'adprep' else 'runs/gnr/fly/r1_train.npz'
    if m == 'plain' and r == 2:
        return 'runs/gnr/fly/r2_train.npz'
    return f'{O}/{m}_d{r}.npz'


def main():
    R = dict(np.load(REFS, allow_pickle=True))
    test = np.where(R['split'] == 'test')[0]
    rep = dict(choice=dict(gamma=jl(f'{O}/choice_gamma.json'), tau0=jl(f'{O}/choice_tau0.json'),
                           repro=jl(f'{O}/repro.json')))
    print('## choices', json.dumps(rep['choice']))
    # ---- val per round (mean over available seeds)
    print('\n## val (51 scenes, S=64; mean over seeds)\n| method | round | n | pass@1 | pass@16 | pass@64 | div |')
    print('|---|---|---|---|---|---|---|')
    val = {}
    for m in METHODS + ['adprep@rep']:
        mm, suf = (m.split('@')[0], 'valrep') if '@' in m else (m, 'val')
        for r in (1, 2, 3):
            js = [jl(f'{EV}/{mm}_r{r}_s{s}_{suf}.json') for s in range(3)]
            js = [j for j in js if j]
            if not js:
                continue
            row = {k: float(np.mean([j['val_pass'][str(k)] for j in js])) for k in KS}
            row['div'] = float(np.mean([j.get('val_div', np.nan) for j in js]))
            row['n'] = len(js)
            val[f'{m}_r{r}'] = row
            print(f"| {m} | {r} | {len(js)} | {row[1]*100:.1f} | {row[16]*100:.1f} | {row[64]*100:.1f} | {row['div']:.3f} |")
    rep['val'] = val
    # ---- flywheel collections: coverage of training scenes
    print('\n## collection (train + train_aug scenes, S=16 from the seed-0 model of the previous round)')
    print('| method | data round | pass@1 | scenes solved | cumulative solved (incl. seed data) | div |\n|---|---|---|---|---|---|')
    S0 = np.load('runs/gnr/fly/seed_states.npz')
    trsc = np.where(np.isin(R['split'], ['train', 'train_aug']))[0]
    col = {}
    for m in METHODS:
        solved = set(np.unique(S0['tid']).tolist())
        for r in (1, 2, 3):
            f = data_file(m, r)
            if not os.path.exists(f):
                continue
            Z = np.load(f)
            j = jl(f.replace('.npz', '.json')) or {}
            sv = np.unique(Z['tid'][Z['success']])
            solved |= set(sv.tolist())
            p1 = float(Z['success'].mean())
            div = np.mean([j.get(f'{sp}_div', np.nan) for sp in ('train', 'train_aug')])
            col[f'{m}_d{r}'] = dict(pass1=p1, solved=len(sv) / len(trsc), cum=len(solved) / len(trsc), div=float(div))
            print(f'| {m} | {r} | {p1*100:.1f} | {len(sv)/len(trsc)*100:.1f} | {len(solved)/len(trsc)*100:.1f} | {div:.3f} |')
    rep['collect'] = col
    # ---- test
    print('\n## test (100 scenes, 3 training seeds, 95% bootstrap CI; d = paired difference)')
    print('| method | pass@1 | pass@4 | pass@16 | pass@64 |\n|---|---|---|---|---|')
    per = {}
    ref_files = {'v0': V0_TEST}
    for m in METHODS + ['adprep@rep']:
        mm, suf = (m.split('@')[0], 'testrep') if '@' in m else (m, 'test')
        for r in (1, 3):
            fs = [f'{EV}/{mm}_r{r}_s{s}_{suf}.npz' for s in range(3)]
            ref_files[f'{m}_r{r}'] = [f for f in fs if os.path.exists(f)]
    for name, fs in ref_files.items():
        if fs:
            per[name] = {k: np.stack([per_scene(f, k, test) for f in fs]).mean(0) for k in KS}
            per[name]['n'] = len(fs)
    tst = {}
    for name, v in per.items():
        cells, row = [], {}
        base = f'plain_r{name[-1]}' if name != 'v0' and not name.startswith('plain') else 'v0'
        for k in KS:
            x = v[k]
            row[k] = dict(mean=float(x.mean()), ci=boot(x))
            s = f"{x.mean()*100:.1f} [{row[k]['ci'][0]*100:.1f},{row[k]['ci'][1]*100:.1f}]"
            for b in {base, 'v0'} - {name}:
                if b in per:
                    d = x - per[b][k]
                    ci = boot(d)
                    row[k][f'd_{b}'] = dict(mean=float(d.mean()), ci=ci)
                    s += f" d{b} {d.mean()*100:+.1f} [{ci[0]*100:+.1f},{ci[1]*100:+.1f}]"
            cells.append(s)
        row['n_seeds'] = v['n']
        tst[name] = row
        print(f"| {name} (n={v['n']}) | " + ' | '.join(cells) + ' |')
    rep['test'] = tst
    json.dump(rep, open(f'{O}/report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
