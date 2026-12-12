"""GNR report figures and table from runs/gnr (summary.json files + seed.npz) -> runs/reports/figs/gnr_*.png.

python scripts/gnr/figs_gnr.py
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import pass_at  # noqa: E402

O = '/scratch/sy3535/code/SparrowWAM_E/runs/gnr'
FIG = '/scratch/sy3535/code/SparrowWAM/runs/reports/figs'
REFS = '/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs1.1_aug4.npz'
BLUE, GREY, RED, GREEN, ORANGE, PURPLE = '#2f6db5', '#8a8a8a', '#c0392b', '#2e8b57', '#d98c1f', '#7b4fa0'
KC_TEST, KC_VAL = 0.22, 0.196            # route E handoff: KeypointController GT replay, lift success (runs/E_kc)


def js(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    os.makedirs(FIG, exist_ok=True)
    split = np.load(REFS, allow_pickle=True)['split']
    S = np.load(os.path.join(O, 'seed', 'seed.npz'))
    out = {}
    for sp in ('val', 'test'):
        sc = np.where(split == sp)[0]
        m = np.isin(S['tid'], sc)
        c = [S['success'][(S['tid'] == t) & (S['kind'] == 1)].sum() for t in sc]
        out[sp] = dict(ppo_det=float(S['success'][m & (S['kind'] == 0)].mean()),
                       ik=float(S['success'][m & (S['kind'] == 2)].mean()),
                       ppo_sto={k: pass_at(c, [63] * len(c), k) for k in (1, 2, 4, 8, 16, 32, 63)})
    # checkpoint choice on val pass@64
    runs = {}
    for f in glob.glob(os.path.join(O, '*', 'val_*', 'summary.json')):
        d = js(f); r = f.split('/')[-3]; step = int(f.split('/')[-2].split('_')[1])
        runs.setdefault(r, {})[step] = d['pass']
    best = {r: max(v, key=lambda s: v[s]['64']) for r, v in runs.items()}
    table = {}
    for sp in ('val', 'test'):
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        curves = []
        for r, lab, col in (('v0', 'GNR residual (ours)', BLUE), ('abs', 'GNR absolute', PURPLE), ('n50', 'GNR residual, 50 seed scenes', GREEN)):
            if r in best:
                d = js(os.path.join(O, r, f'{sp}_{best[r]}', 'summary.json'))
                if d:
                    curves.append((lab, col, '-', {int(k): v for k, v in d['pass'].items()}))
        for name, lab, col in (('nn', 'retrieval: nearest seed scenes', ORANGE), ('noise', 'random smooth residual', GREY)):
            d = js(os.path.join(O, 'base', f'{name}_{sp}', 'summary.json'))
            if d:
                curves.append((lab, col, '--', {int(k): v for k, v in d['pass'].items()}))
        curves.append(('PPO tracker, stochastic (seed generator)', RED, ':', {int(k): v for k, v in out[sp]['ppo_sto'].items()}))
        cem = js(os.path.join(O, 'base', f'cem_{sp}', 'summary.json'))
        if cem:
            last = max(int(k) for k in cem['solved_at_budget'])
            ax.text(last, cem['solved_at_budget'][str(last)] - 0.06, f"CEM @{last}: {cem['solved_at_budget'][str(last)] * 100:.0f}%", fontsize=7, color='#555555', ha='right')
            curves.append(('CEM from IK, no data (budget = rollouts)', '#555555', '-.', {int(k): v for k, v in cem['solved_at_budget'].items()}))
        big = js(os.path.join(O, 'best_test_S256', 'summary.json')) if sp == 'test' else None
        for lab, col, ls, pts in curves:
            ks = sorted(pts)
            ax.plot(ks, [pts[k] for k in ks], ls, color=col, marker='o', ms=3, lw=1.4, label=lab)
            table.setdefault(sp, {})[lab] = {k: round(pts[k], 3) for k in ks}
        if big:
            pts = {int(k): v for k, v in big['pass'].items()}
            ks = sorted(pts); ax.plot(ks, [pts[k] for k in ks], '-', color=BLUE, lw=0.8, alpha=0.5)
            ax.text(ks[-1], pts[ks[-1]] + 0.03, f'GNR S=256: {pts[ks[-1]] * 100:.0f}%', fontsize=7, color=BLUE, ha='right')
            table[sp]['GNR residual S=256'] = {k: round(pts[k], 3) for k in ks}
        for y, lab, col in ((out[sp]['ppo_det'], 'PPO tracker, deterministic, closed loop', RED),
                            (KC_TEST if sp == 'test' else KC_VAL, 'hand-written controller, closed loop', GREY),
                            (out[sp]['ik'], 'IK reference, open loop', 'black')):
            ax.axhline(y, color=col, lw=0.8, ls=(0, (1, 3)))
            ax.text(1.02, y + 0.008, f'{lab} {y * 100:.0f}%', fontsize=6.5, color=col)
        ax.set_xscale('log', base=2); ax.set_xlabel('samples (= simulator rollouts) per scene')
        ax.set_ylabel('scenes solved (pass@S)'); ax.set_ylim(0, 1)
        ax.set_title(f'DexYCB {sp} ({51 if sp == "val" else 100} scenes): GNR vs retargeting baselines', fontsize=9)
        ax.legend(fontsize=6.5, frameon=False, loc='upper left'); fig.tight_layout()
        fig.savefig(os.path.join(FIG, f'gnr_pass_{sp}.png'), dpi=160); plt.close(fig)
    # checkpoints / ablations on val
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for r, lab, col in (('v0', 'residual', BLUE), ('abs', 'absolute', PURPLE), ('n50', 'residual, 50 scenes', GREEN)):
        if r not in runs:
            continue
        st = sorted(runs[r])
        for ax, k in zip(axs, ('1', '64')):
            ax.plot([s / 1000 for s in st], [runs[r][s][k] for s in st], '-o', ms=3, color=col, label=lab)
    for ax, k in zip(axs, ('1', '64')):
        ax.set_title(f'val pass@{k}', fontsize=9); ax.set_xlabel('training steps (k)'); ax.set_ylim(0, 1)
    axs[0].legend(fontsize=7, frameon=False); fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'gnr_ckpts.png'), dpi=160); plt.close(fig)
    # scenes the seed generator never solved (deterministic + 63 stochastic rollouts): does GNR solve them?
    split_fail = {}
    for sp in ('val', 'test'):
        sc = np.where(split == sp)[0]
        fail = [t for t in sc if not S['success'][(S['tid'] == t) & (S['kind'] < 2)].any()]
        rec = dict(n_scenes=len(sc), seed_failed=len(fail))
        for r in ('v0', 'abs'):
            if r in best and os.path.exists(os.path.join(O, r, f'{sp}_{best[r]}', 'eval.npz')):
                z = np.load(os.path.join(O, r, f'{sp}_{best[r]}', 'eval.npz'))
                rec[f'{r}_solved_of_failed'] = int(sum(z['success'][z['tid'] == t].any() for t in fail))
                ok = {t: z['success'][z['tid'] == t].any() for t in sc}
                rec[f'{r}_failed_where_seed_solved'] = int(sum((not ok[t]) for t in sc if t not in fail))
        split_fail[sp] = rec
    res = dict(best_val_ckpt=best, seed=out, table=table, seed_failure=split_fail)
    json.dump(res, open(os.path.join(O, 'report_numbers.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == '__main__':
    main()
