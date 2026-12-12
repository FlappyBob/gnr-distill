"""Simulator flywheel for any route: rollout on train scenes -> keep successes (+ hindsight relabel) -> fine-tune on
DexYCB + all simulator successes -> closed-loop evaluation. Repeats for --rounds.

MUJOCO_GL=egl python scripts/sim/flywheel.py --route C --init runs/routeC/world01_s0 --out runs/fly/C_s0 --rounds 3
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

REPO = '/scratch/sy3535/code/SparrowWAM'
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'scripts', 'baselines'))
from sparrowwam.sim import rollout  # noqa: E402
from sparrowwam.wam.data import K_HIST  # noqa: E402
from eval_physics import load_run  # noqa: E402

PY = '/local_data/sy3535/environment/sparrowwam/bin/python'
TRAIN, VAL, TEST = range(1, 8), [8], [9, 10]


def log(msg, path):
    print(msg, flush=True)
    with open(path, 'a') as f:
        f.write(msg + '\n')


def collect(run, route, tasks, steps, exec_k, history, workers, lift=0.10, succ_w=None, explore=0.0):
    data = dict(np.load(f'{REPO}/data/dexycb_proc/dexycb.npz'))
    if run == 'GT':
        res = rollout.run_rollouts(rollout.GTPolicy(data), tasks, n_workers=workers, exec_k=exec_k, history='intent',
                                   render=False, log=lambda m: None)
        return res
    model, args = load_run(run)
    pol = rollout.PolicyAdapter(model, route, data['can_pts'], steps=steps, succ_w=succ_w, explore=explore)
    res = rollout.run_rollouts(pol, tasks, n_workers=workers, exec_k=exec_k, history=history, render=False,
                               log=lambda m: None, trace=True)
    del model
    torch.cuda.empty_cache()
    return res


def episodes_to_sequences(tasks, results, round_id, relabel=True, lift=0.10):
    """Successful (or hindsight-relabelled) rollouts -> sequences in the dexycb.npz layout."""
    seqs, stats = [], dict(success=0, relabelled=0)
    for t, r in zip(tasks, results):
        poses = r['obj_pose']                                   # (K + T, n_obj, 4, 4); first K are the start pose
        n_obj = poses.shape[1]
        heights = poses[:, :, 2, 3] - poses[0, :, 2, 3]
        tail = heights[-15:]
        lifted = [k for k in range(n_obj) if (tail[:, k] > lift).all()]
        if r['success']:
            target = t['target']; stats['success'] += 1
        elif relabel and lifted:
            target = lifted[0]; stats['relabelled'] += 1
        else:
            continue
        hk = r['human_kp']                                      # (T, 21, 3) commanded (intent) keypoints
        joints = np.concatenate([t['hist'], hk])                # (K + T, 21, 3)
        P = poses[K_HIST - 1:]                                  # align: poses[K-1] = start, then one per step
        P = np.concatenate([np.repeat(P[:1], K_HIST - 1, 0), P])[:len(joints)]
        Tn = len(joints)
        R = np.tile(np.eye(3), (Tn, 6, 1, 1)); T_ = np.zeros((Tn, 6, 3))
        R[:, :n_obj] = P[:, :, :3, :3]; T_[:, :n_obj] = P[:, :, :3, 3]
        ids = np.zeros(6, np.int64); ids[:n_obj] = t['ids'][:n_obj]
        seqs.append(dict(name=f"sim_r{round_id}/{t['name']}", joints=joints.astype(np.float32),
                         valid=np.ones(Tn, bool), obj_R=R.astype(np.float32), obj_t=T_.astype(np.float32),
                         obj_ids=ids, n_obj=n_obj, grasp=target, side=0, subject=100 + round_id))
    return seqs, stats


def cap_per_scene(seqs, cap):
    """Keep at most `cap` sequences per source scene (names are '<tag>/<dexycb name>')."""
    if not cap:
        return seqs
    cnt, keep = {}, []
    for s in seqs:
        k = s['name'].split('/', 1)[1]
        if cnt.get(k, 0) < cap:
            keep.append(s); cnt[k] = cnt.get(k, 0) + 1
    return keep


def save_traces(tasks, results, path):
    """(observation, predicted chunk, episode success) for every replanning step -> critic training data."""
    H, P1, P2, C, Y, S, TID = [], [], [], [], [], [], []
    for i, (t, r) in enumerate(zip(tasks, results)):
        for st in r.get('trace', []):
            ob = st['obs']
            n = len(t['objects'])
            pn = np.tile(np.eye(4), (6, 1, 1)); pp = pn.copy()
            pn[:n] = ob['pose_now']; pp[:n] = ob['pose_prev']
            H.append(ob['hist']); P1.append(pn); P2.append(pp); C.append(st['chunk'])
            Y.append(r['success']); S.append(ob['steps']); TID.append(i)
    if not H:
        return
    ids = np.array([np.pad(t['ids'], (0, 6 - len(t['ids']))) for t in tasks])
    np.savez_compressed(path, hist=np.array(H, np.float32), pose_now=np.array(P1, np.float32),
                        pose_prev=np.array(P2, np.float32), chunk=np.array(C, np.float32), success=np.array(Y),
                        steps=np.array(S), task=np.array(TID), ids=ids,
                        target=np.array([t['target'] for t in tasks]), si=np.array([t['si'] for t in tasks]))


def build_npz(base_path, sim_seqs, out_path, dup=1):
    d = dict(np.load(base_path))
    names, J, V, R, T, ids, n_obj, grasp, side, subj = ([d['names'].tolist()], [d['joints']], [d['valid']],
                                                        [d['obj_R']], [d['obj_t']], [d['obj_ids']], [d['n_obj']],
                                                        [d['grasp']], [d['side']], [d['subject']])
    lens = list(np.diff(d['offsets']))
    for s in sim_seqs:
        for _ in range(dup):
            names.append([s['name']]); J.append(s['joints']); V.append(s['valid']); R.append(s['obj_R'])
            T.append(s['obj_t']); ids.append(s['obj_ids'][None]); n_obj.append([s['n_obj']]); grasp.append([s['grasp']])
            side.append([s['side']]); subj.append([s['subject']]); lens.append(len(s['joints']))
    np.savez(out_path, can_pts=d['can_pts'], names=np.array(sum(names, [])), offsets=np.concatenate([[0], np.cumsum(lens)]),
             joints=np.concatenate(J), valid=np.concatenate(V), obj_R=np.concatenate(R), obj_t=np.concatenate(T),
             obj_ids=np.concatenate(ids), n_obj=np.concatenate(n_obj), grasp=np.concatenate(grasp),
             side=np.concatenate(side), subject=np.concatenate(subj))


def evaluate(run, route, steps, exec_k, history, out, split='test', workers=48, succ_w=None):
    cmd = [PY, '-W', 'ignore', f'{REPO}/scripts/sim/policy_eval.py', '--run', run, '--split', split, '--out', out,
           '--exec_k', str(exec_k), '--history', history, '--videos', '0', '--workers', str(workers),
           '--repeats', '3' if route in 'BD' else '1']
    if succ_w is not None:
        cmd += ['--succ_w', str(succ_w)]
    if steps:
        cmd += ['--steps', str(steps)]
    subprocess.run(cmd, check=True, capture_output=True)
    return json.load(open(os.path.join(out, 'eval.json')))['summary']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', required=True, choices='ABCD')
    ap.add_argument('--init', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--samples', type=int, default=4, help='rollouts per training scene per round')
    ap.add_argument('--steps', type=int, default=None, help='flow sampling steps for collection/eval')
    ap.add_argument('--exec_k', type=int, default=8)
    ap.add_argument('--history', default='intent')
    ap.add_argument('--ft_steps', type=int, default=4000)
    ap.add_argument('--ft_lr', type=float, default=1e-4)
    ap.add_argument('--dup', type=int, default=2, help='copies of every sim sequence in the training mix')
    ap.add_argument('--relabel', type=int, default=1)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--extra_train_args', default='')
    ap.add_argument('--seed_replay', type=int, default=0, help='add successful GT replays of train scenes (round 0)')
    ap.add_argument('--succ_w', type=float, default=None)
    ap.add_argument('--explore', type=float, default=0.0, help='keypoint noise during collection (deterministic routes)')
    ap.add_argument('--succ_cond', type=int, default=0, help='turn on success conditioning when fine-tuning (D)')
    ap.add_argument('--seed_seqs', default=None, help='verified sequences (seqs.pkl) kept in every round')
    ap.add_argument('--seed_cap', type=int, default=4)
    ap.add_argument('--cap', type=int, default=0, help='max policy successes per scene per round (0 = all)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L = os.path.join(a.out, 'log.txt')
    data = dict(np.load(f'{REPO}/data/dexycb_proc/dexycb.npz'))
    train_tasks = rollout.make_tasks(data, TRAIN)
    run = a.init
    hist = []
    ev = evaluate(run, a.route, a.steps, a.exec_k, a.history, os.path.join(a.out, 'eval_r0'))
    log(f'round 0 (init {run}): test SR {ev["success"]:.3f}', L)
    hist.append(dict(round=0, run=run, test=ev))
    all_seqs = []
    if a.seed_replay:
        res = collect('GT', a.route, train_tasks, None, a.exec_k, 'intent', a.workers)
        seqs, st = episodes_to_sequences(train_tasks, res, 0, relabel=False)
        all_seqs += seqs
        log(f'seed: GT replay of {len(train_tasks)} train scenes, SR {np.mean([x["success"] for x in res]):.3f}, '
            f'kept {len(seqs)}', L)
    if a.seed_seqs:
        import pickle
        seed = cap_per_scene(pickle.load(open(a.seed_seqs, 'rb')), a.seed_cap)
        all_seqs += seed
        log(f'seed: {len(seed)} verified sequences from {a.seed_seqs} (cap {a.seed_cap})', L)
    for r in range(1, a.rounds + 1):
        t0 = time.time()
        tasks = [t for t in train_tasks for _ in range(a.samples)]
        res = collect(run, a.route, tasks, a.steps, a.exec_k, a.history, a.workers, succ_w=a.succ_w, explore=a.explore)
        sr_train = float(np.mean([x['success'] for x in res]))
        seqs, st = episodes_to_sequences(tasks, res, r, relabel=bool(a.relabel))
        if a.cap:
            seqs = cap_per_scene(seqs, a.cap)
        save_traces(tasks, res, os.path.join(a.out, f'traces_r{r}.npz'))
        all_seqs += seqs
        log(f'round {r}: collected {len(tasks)} rollouts, train SR {sr_train:.3f}, kept {len(seqs)} '
            f'({st["success"]} success + {st["relabelled"]} relabelled), total sim seqs {len(all_seqs)} '
            f'[{time.time() - t0:.0f}s]', L)
        npz = os.path.join(a.out, f'data_r{r}.npz')
        build_npz(f'{REPO}/data/dexycb_proc/dexycb.npz', all_seqs, npz, dup=a.dup)
        new = os.path.join(a.out, f'ckpt_r{r}')
        cmd = [PY, f'{REPO}/scripts/baselines/train_route.py', '--route', a.route, '--data', npz, '--out', new,
               '--init', run, '--steps', str(a.ft_steps), '--lr', str(a.ft_lr), '--splits', 'train_fly,val,test',
               '--select', 'last', '--skip_test', '--eval_every', str(a.ft_steps)]
        ck = torch.load(os.path.join(a.init if r == 1 else run, 'best.pt'), map_location='cpu')['args']
        for k in ('lam', 'd', 'layers', 'head_layers', 'cfg_drop', 'horizon', 'anchor'):
            if ck.get(k) is not None:
                cmd += [f'--{k}', str(ck[k])]
        for k in ('hand_cloud', 'aux', 'succ_cond'):
            if ck.get(k) or (k == 'succ_cond' and a.succ_cond):
                cmd += [f'--{k}']
        cmd += a.extra_train_args.split()
        t1 = time.time()
        subprocess.run(cmd, check=True, capture_output=True)
        run = new
        ev = evaluate(run, a.route, a.steps, a.exec_k, a.history, os.path.join(a.out, f'eval_r{r}'), succ_w=a.succ_w)
        log(f'round {r}: fine-tuned {a.ft_steps} steps [{time.time() - t1:.0f}s] -> test SR {ev["success"]:.3f}', L)
        hist.append(dict(round=r, run=run, train_sr=sr_train, kept=len(seqs), stats=st, test=ev))
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
