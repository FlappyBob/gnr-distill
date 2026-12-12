"""Independent per-seed flywheel chains (slurm/gnr_chain_*.sbatch in SparrowWAM): each training seed collects its own
data with its own previous-round model. Seed 0's independent chain is the night 'plain' chain (it was collected with
the seed-0 models); seeds 1, 2 are runs/gnr/chain/c{1,2}_*. Reports cumulative train-scene coverage per chain and
test pass@k (3 chains, 95% bootstrap CI) paired against v0 and against the shared-data plain chain.
Writes runs/gnr/night/chain_report.json.

python scripts/gnr/chain_report.py
"""
import json
import os

import numpy as np

from ci import boot
from night_report import KS, REFS, V0_TEST, per_scene

C = 'runs/gnr/chain'
EV = 'runs/gnr/night/eval'


def solved(f, train):
    Z = np.load(f)
    return set(np.unique(Z['tid'][Z['success']]).tolist()) & train


def main():
    R = dict(np.load(REFS, allow_pickle=True))
    test = np.where(R['split'] == 'test')[0]
    train = set(np.where(np.isin(R['split'], ['train', 'train_aug']))[0].tolist())
    seed = set(np.unique(np.load('runs/gnr/fly/seed_states.npz')['tid']).tolist()) & train
    data = {0: ['runs/gnr/fly/r1_train.npz', 'runs/gnr/fly/r2_train.npz', 'runs/gnr/night/plain_d3.npz']}
    for c in (1, 2):
        data[c] = [f'{C}/c{c}_d{r}.npz' for r in (1, 2, 3)]
    rep = dict(coverage={})
    for c, fs in data.items():
        got, cum = set(seed), []
        for f in fs:
            got |= solved(f, train); cum.append(len(got))
        rep['coverage'][f'chain{c}'] = cum
    print('coverage (train scenes, cumulative incl. seed):', rep['coverage'])
    files = {'v0': V0_TEST}
    for r in (1, 3):
        files[f'shared_r{r}'] = [f'{EV}/plain_r{r}_s{s}_test.npz' for s in range(3)]
        files[f'indep_r{r}'] = [f'{EV}/plain_r{r}_s0_test.npz'] + [f'{C}/eval/c{c}_r{r}_test.npz' for c in (1, 2)]
    per = {n: {k: np.stack([per_scene(f, k, test) for f in fs]).mean(0) for k in KS} for n, fs in files.items()}
    tst = {}
    for n, v in per.items():
        row = {}
        for k in KS:
            row[k] = dict(mean=float(v[k].mean()), ci=boot(v[k]))
            for b in ('v0', 'shared_r' + n[-1], 'indep_r1'):
                if b != n and b in per and not (b == 'indep_r1' and not n.startswith('indep')):
                    d = v[k] - per[b][k]
                    row[k][f'd_{b}'] = dict(mean=float(d.mean()), ci=boot(d))
        tst[n] = row
        print(n, {k: f"{row[k]['mean']*100:.1f} " + ' '.join(
            f"{b}:{x['mean']*100:+.1f}[{x['ci'][0]*100:+.1f},{x['ci'][1]*100:+.1f}]"
            for b, x in row[k].items() if b.startswith('d_')) for k in (1, 64)})
    rep['test'] = tst
    json.dump(rep, open('runs/gnr/night/chain_report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
