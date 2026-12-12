"""Seed matrix for the paper table: route x data source x training seed, all evaluated on the test scenes with the
same controller (finger scale from SPARROW_FINGER_SCALE). Jobs run in `--lanes` parallel lanes; finished cells are
skipped. Results -> runs/matrix/results.json.

MUJOCO_GL=egl SPARROW_FINGER_SCALE=1.1 python scripts/sim/matrix.py --lanes 3
"""
import argparse
import json
import os
import subprocess
import threading

REPO = '/scratch/sy3535/code/SparrowWAM'
PY = '/local_data/sy3535/environment/sparrowwam/bin/python'
INIT = dict(A='runs/routeA/s{}', B='runs/routeB_long/s{}', C='runs/routeC/world01_s{}', D='runs/night/D_lam01_s{}')
EVAL = dict(A=['--exec_k', '4', '--repeats', '1'], B=['--steps', '2', '--exec_k', '4', '--repeats', '5'],
            C=['--exec_k', '8', '--repeats', '1'], D=['--steps', '2', '--exec_k', '4', '--repeats', '5'])
DATA = dict(v1='runs/aug/v1_K48/seqs.pkl', v2='runs/aug/v2_fs11_K64/seqs.pkl')


def job(route, data, seed, out_root, workers):
    out = os.path.join(out_root, f'{route}_{data}_s{seed}')
    if os.path.exists(os.path.join(out, 'eval', 'eval.json')):
        return out
    os.makedirs(out, exist_ok=True)
    run = INIT[route].format(seed)
    if data != 'base':
        ck = os.path.join(out, 'ckpt')
        if not os.path.exists(os.path.join(ck, 'best.pt')):
            subprocess.run([PY, '-W', 'ignore', f'{REPO}/scripts/sim/finetune_ckpt.py', '--route', route, '--init', run,
                            '--source', DATA[data], '--max_per_scene', '4', '--out', out], check=True,
                           capture_output=True)
        run = ck
    subprocess.run([PY, '-W', 'ignore', f'{REPO}/scripts/sim/policy_eval.py', '--run', run, '--split', 'test',
                    '--out', os.path.join(out, 'eval'), '--videos', '0', '--workers', str(workers)] + EVAL[route],
                   check=True, capture_output=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=f'{REPO}/runs/matrix')
    ap.add_argument('--lanes', type=int, default=3)
    ap.add_argument('--workers', type=int, default=40)
    ap.add_argument('--routes', default='DBCA')
    ap.add_argument('--data', default='base,v1,v2')
    ap.add_argument('--seeds', default='0,1,2')
    a = ap.parse_args()
    jobs = [(r, d, int(s)) for d in a.data.split(',') for r in a.routes for s in a.seeds.split(',')]
    lock = threading.Lock()

    def lane():
        while True:
            with lock:
                if not jobs:
                    return
                j = jobs.pop(0)
            try:
                out = job(*j, a.out, a.workers)
                r = json.load(open(os.path.join(out, 'eval', 'eval.json')))['summary']
                print(j, round(r['success'], 3), flush=True)
            except subprocess.CalledProcessError as e:
                print(j, 'FAILED', e.stderr[-500:] if e.stderr else '', flush=True)

    th = [threading.Thread(target=lane) for _ in range(a.lanes)]
    [t.start() for t in th]
    [t.join() for t in th]
    res = {}
    for name in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, name, 'eval', 'eval.json')
        if os.path.exists(p):
            s = json.load(open(p))['summary']
            res[name] = dict(success=s['success'], se=s['success_se'], n=s['n'], arm=s['arm_hit_rate'])
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    print('ALL_DONE')


if __name__ == '__main__':
    main()
