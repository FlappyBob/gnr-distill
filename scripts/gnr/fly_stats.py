"""Coverage of flywheel data on the training scenes: per round, scenes with at least one success, scenes the seed
generator never solved that the round solves, and the per-scene sample success-rate histogram.

python scripts/gnr/fly_stats.py runs/gnr/fly/r1_train.npz [runs/gnr/fly/r2_train.npz ...]
"""
import json
import sys

import numpy as np

from common import REFS

R = dict(np.load(REFS, allow_pickle=True))
train = np.where(np.isin(R['split'], ['train', 'train_aug']))[0]
S = np.load('runs/gnr/seed/seed.npz')
seed_ok = {t for t in S['tid'][S['success'] & (S['kind'] < 2)] if t in set(train)}
covered = set(seed_ok)
print(f'training scenes {len(train)}, seed-solved {len(seed_ok)}')
for f in sys.argv[1:]:
    Z = np.load(f)
    tid, ok = Z['tid'], Z['success']
    sr = np.array([ok[tid == t].mean() for t in train])
    solved = {t for t, r in zip(train, sr) if r > 0}
    new = solved - covered
    covered |= solved
    hist = np.histogram(sr, bins=[0, 1e-9, 0.25, 0.5, 0.75, 1 - 1e-9, 1.01])[0]
    print(json.dumps(dict(file=f, sample_sr=round(float(ok.mean()), 4), scenes_solved=len(solved),
                          seed_unsolved_now_solved=len(solved - seed_ok), new_vs_all_previous=len(new),
                          union_covered=len(covered),
                          sr_hist={'0': int(hist[0]), '(0,.25)': int(hist[1]), '[.25,.5)': int(hist[2]),
                                   '[.5,.75)': int(hist[3]), '[.75,1)': int(hist[4]), '1': int(hist[5])})))
