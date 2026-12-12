"""Budget-matched null for the night flywheel: training scenes solved by v0 with 16+32=48 draws per scene (no
retraining) vs. each 3-round chain (48 draws total). Writes runs/gnr/night/null_coverage.json.

python scripts/gnr/null_coverage.py
"""
import numpy as np, json
R = dict(np.load('/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz', allow_pickle=True))
tr = set(np.where(np.isin(R['split'], ['train','train_aug']))[0].tolist())
S0 = set(np.unique(np.load('runs/gnr/fly/seed_states.npz')['tid']).tolist())
def sv(f):
    Z = np.load(f); return set(np.unique(Z['tid'][Z['success']]).tolist())
O='runs/gnr/night'
v0a = sv('runs/gnr/fly/r1_train.npz'); v0b = sv(f'{O}/v0_null32.npz')
null = S0 | v0a | v0b
files = {'plain':['runs/gnr/fly/r1_train.npz','runs/gnr/fly/r2_train.npz',f'{O}/plain_d3.npz'],
         'wt':['runs/gnr/fly/r1_train.npz',f'{O}/wt_d2.npz',f'{O}/wt_d3.npz'],
         'adp':['runs/gnr/fly/r1_train.npz',f'{O}/adp_d2.npz',f'{O}/adp_d3.npz'],
         'adprep':[f'{O}/adprep_d1.npz',f'{O}/adprep_d2.npz',f'{O}/adprep_d3.npz']}
n=len(tr); out={'n_train':n,'seed':len(S0),'v0_16':len(S0|v0a),'v0_48_null':len(null)}
print('seed', len(S0), 'v0 16', len(S0|v0a), 'v0 48 (null)', len(null), f'{len(null)/n*100:.1f}%')
allu=set(null)
for m,fs in files.items():
    c = S0.copy()
    for f in fs: c |= sv(f)
    allu |= c
    out[m]=dict(cum=len(c), only_chain=len(c-null), only_null=len(null-c))
    print(m, len(c), f'{len(c)/n*100:.1f}%', 'in chain not null', len(c-null), 'in null not chain', len(null-c))
out['union_all']=len(allu); print('union all incl null', len(allu), 'never', n-len(allu))
# per-scene draw count for v0: scenes first solved only in the extra 32 draws
print('null extra 32 draws added', len(null-(S0|v0a)))
json.dump(out, open(f'{O}/null_coverage.json','w'), indent=1)
