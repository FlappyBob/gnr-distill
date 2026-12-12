"""Where do GNR's new solves come from? For every (eval group, scene) that MPC left unsolved and GNR solved in round
1 or 2: did the same source DexYCB scene have an MPC solution in some other setting (transfer across friction / pose
variants of one scene), or did no setting of that source scene have any MPC solution (generalisation from other
scenes)? Also the same split for the scenes that stay unsolved, and per-object totals for the nominal group.

python scripts/gnr/fly_analysis.py out/fly out/mpc_large  -> out/fly/analysis.json
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mpc_fly import OBJ, REFS, SETS, group_of, load_mpc  # noqa: E402


def main():
    fly, mpc = sys.argv[1], sys.argv[2]
    R = dict(np.load(REFS, allow_pickle=True))
    res = load_mpc(mpc)
    src_of = {}
    solved_src = collections.defaultdict(set)          # source scene -> settings MPC solved
    for (s, k), r in res.items():
        for t, sr, ok in zip(r['scenes'], r['src'], r['solved']):
            src_of[int(t)] = int(sr)
            if ok:
                solved_src[int(sr)].add(s)
    U0 = json.load(open(os.path.join(fly, 'r0', 'unsolved.json')))
    out = {}
    for g, tl in U0.items():
        left = set(tl)
        row = {}
        for r in (1, 2):
            f = os.path.join(fly, f'r{r}', f'eval_{g}.json')
            if not os.path.exists(f):
                continue
            sv = set(json.load(open(f))['solved']) & left
            left -= sv
            c = collections.Counter('src_has_mpc' if solved_src.get(src_of[t]) else 'src_no_mpc' for t in sv)
            row[f'r{r}_new'] = dict(total=len(sv), **c)
        c = collections.Counter('src_has_mpc' if solved_src.get(src_of[t]) else 'src_no_mpc' for t in left)
        row['still_unsolved'] = dict(total=len(left), **c)
        unsolved_all = [t for t in tl if not solved_src.get(src_of[t])]
        row['mpc_unsolved_whose_source_mpc_never_solved'] = len(unsolved_all)
        if g == 'nominal':
            byo = collections.defaultdict(lambda: collections.Counter())
            fin = set(tl)
            for r in (1, 2):
                f = os.path.join(fly, f'r{r}', f'eval_{g}.json')
                if os.path.exists(f):
                    fin -= set(json.load(open(f))['solved'])
            for t in res[('nominal', 0)]['scenes']:
                o = int(R['obj_ids'][t][R['target'][t]])
                key = f'{o} {OBJ.get(o, "?")}'
                byo[key]['scenes'] += 1
                byo[key]['mpc'] += int(t not in set(tl))
                byo[key]['final'] += int(t not in fin)
            row['by_object'] = {k: dict(v) for k, v in sorted(byo.items(), key=lambda x: -x[1]['scenes'])}
        out[g] = row
    json.dump(out, open(os.path.join(fly, 'analysis.json'), 'w'), indent=1)
    print(json.dumps({g: {k: v for k, v in r.items() if k != 'by_object'} for g, r in out.items()}, indent=1))


if __name__ == '__main__':
    main()
