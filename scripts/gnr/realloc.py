"""Per-scene budget reallocation baseline for the coverage flywheel (no retraining).

The 3-round flywheel draws 48 samples per train scene (16 per round). This baseline spends the same total budget
with the base model v0 only, but adaptively: round 1 is the existing v0 collection (16 per scene,
runs/gnr/fly/r1_train.npz); each later stage spends 16 x n_train draws evenly over the scenes that neither the seed
data nor any earlier stage has solved. Compared with the plain chain (1500 scenes) and the uniform null
(v0, 48 per scene: 1485 scenes; runs/gnr/night/null_coverage.json).

python scripts/gnr/realloc.py            (CPU job: slurm/gnr_realloc.sbatch)
"""
import json
import os
import subprocess
import sys

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(E)
O = 'runs/gnr/night'
V0 = 'runs/gnr/v0/ema_5000.pt'
REFS = '/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz'
WORKERS = int(os.environ.get('NIGHT_WORKERS', 14))


def solved(f):
    Z = np.load(f)
    return set(np.unique(Z['tid'][Z['success']]).tolist())


def main():
    R = dict(np.load(REFS, allow_pickle=True))
    train = set(np.where(np.isin(R['split'], ['train', 'train_aug']))[0].tolist())
    budget = 16 * len(train)                                     # draws per stage, as one flywheel collection
    got = set(np.unique(np.load('runs/gnr/fly/seed_states.npz')['tid']).tolist()) | solved('runs/gnr/fly/r1_train.npz')
    log = dict(n_train=len(train), after_r1=len(got), stages=[])
    for k in (2, 3):
        out = f'{O}/realloc_st{k}.npz'
        todo = np.array(sorted(train - got))
        S = budget // len(todo)
        if not os.path.exists(out.replace('.npz', '.json')):
            np.save(f'{O}/realloc_st{k}_tids.npy', todo)
            cmd = [sys.executable, '-u', '-W', 'ignore', 'scripts/gnr/collect.py', '--ckpt', V0,
                   '--splits', 'train,train_aug', '--tids', f'{O}/realloc_st{k}_tids.npy', '--S', str(S),
                   '--seed', str(900 + k), '--workers', str(WORKERS), '--out', out]
            print(' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        new = solved(out) - got
        got |= new
        log['stages'].append(dict(stage=k, scenes=len(todo), S=S, draws=S * len(todo), new=len(new), cum=len(got)))
        print(log['stages'][-1], flush=True)
    nc = json.load(open(f'{O}/null_coverage.json'))
    log.update(realloc=len(got), uniform_null=nc['v0_48_null'], plain_chain=nc['plain']['cum'])
    json.dump(log, open(f'{O}/realloc.json', 'w'), indent=1)
    print(json.dumps(log), flush=True)


if __name__ == '__main__':
    main()
