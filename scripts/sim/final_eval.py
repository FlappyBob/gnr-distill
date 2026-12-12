"""Re-evaluate a set of checkpoints on the test scenes with enough episodes, optionally with videos.

python scripts/sim/final_eval.py --spec runs/final/spec.json --out runs/final
spec: [{"label": "D r0", "run": "runs/night/D_lam01_s0", "steps": 2, "exec_k": 4, "repeats": 3, "videos": 0}, ...]
"""
import argparse
import json
import os
import subprocess

PY = '/local_data/sy3535/environment/sparrowwam/bin/python'
REPO = '/scratch/sy3535/code/SparrowWAM'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=96)
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    summary = json.load(open(os.path.join(a.out, 'final.json'))) if os.path.exists(os.path.join(a.out, 'final.json')) else {}
    for s in spec:
        if s['label'] in summary:
            continue
        out = os.path.join(a.out, s['label'].replace(' ', '_').replace('/', '-'))
        cmd = [PY, '-W', 'ignore', f'{REPO}/scripts/sim/policy_eval.py', '--run', s['run'], '--split', s.get('split', 'test'),
               '--out', out, '--exec_k', str(s.get('exec_k', 4)), '--history', 'intent', '--workers', str(a.workers),
               '--repeats', str(s.get('repeats', 1)), '--videos', str(s.get('videos', 0))]
        for k in ('steps', 'succ_w', 'n_samples', 'select', 'critic'):
            if s.get(k) is not None:
                cmd += [f'--{k}', str(s[k])]
        subprocess.run(cmd, check=True, capture_output=True)
        r = json.load(open(os.path.join(out, 'eval.json')))['summary']
        summary[s['label']] = dict(spec=s, success=r['success'], se=r.get('success_se'), n=r['n'],
                                   arm=r['arm_hit_rate'], lift=r['max_lift_cm'])
        print(s['label'], round(r['success'], 3), flush=True)
        json.dump(summary, open(os.path.join(a.out, 'final.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
