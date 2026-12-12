"""Per-task tracking references for route E (learned tracker).

For every right-hand DexYCB sequence (same tasks as rollout.make_tasks) and every control step i of the episode:
- q_ref[i]   (26,)    the joint targets KeypointController's IK gives for the opened human hand (finger scale 1.1),
                      i.e. what GT replay commands before contact-gated closure; the tracker acts as a residual on it
- kp_ref[i]  (21,3)   human keypoints scaled about the wrist (HAND_SCALE, not opened): the keypoint tracking target
- obj_ref[i] (4,4)    recorded pose of the target object
Step i commands human frame start+1+i (clamped at the last frame, which gives the 30-step hold at the end).
"""
import multiprocessing as mp
import os

import numpy as np

SPLITS = dict(train=range(1, 8), val=[8], test=[9, 10])
ALL_SPLITS = ['train', 'val', 'test', 'train_aug']
CACHE = '/scratch/sy3535/code/SparrowWAM/runs/E_data/refs_fs{fs}.npz'
_ik = None


def _ik_solver():
    """Same IK settings as KeypointController; the robot kinematics do not depend on the objects."""
    global _ik
    if _ik is None:
        from ..sim import env, retarget
        far = np.eye(4); far[:3, 3] = [3.0, 3.0, 0.1]
        ep = env.Episode([(1, far)], 0)
        _ik = retarget.KeypointIK(ep.m, ep.r, clearance=0.12, w_clear=2.0)
    return _ik


def _one(args):
    from ..sim import retarget, rollout
    task, H, fs, sub = args
    ik = _ik_solver()
    idx = list(range(21))
    # first frame: full-hand IK as in every rollout reset; later steps: IK on the executed keypoint subset
    q0, _ = ik.solve_first(retarget.scale_keypoints(rollout.open_fingers(task['h0'], fs), idx), idx)
    sub = idx if sub is None else list(sub)
    Q, q = [], q0
    for h in H:
        tg = retarget.scale_keypoints(rollout.open_fingers(h, fs)[sub], sub)
        q, _ = ik.solve(q, tg, sub, iters=25, q_ref=q, w_ref=1e-2)
        Q.append(q.copy())
    return q0, np.array(Q)


def _xf(rz, dp, c):
    """4x4: rotate by rz about the vertical axis through c, then shift by dp (table frame)."""
    T = np.eye(4)
    R = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1.0]])
    T[:3, :3] = R
    T[:3, 3] = c - R @ c + np.asarray(dp)
    return T


def build(data, fs=1.1, workers=32, sub=None, aug=0, aug_rot=0.6, aug_shift=0.05, seed=0):
    """Returns dict of per-task arrays for all splits (cached). sub: keypoint subset of the per-step IK.
    aug: extra copies of every training task (split 'train_aug') with the whole scene and the human motion rotated
    about the vertical axis through the target object (|rz| <= aug_rot) and shifted in the table plane (<= aug_shift)."""
    path = CACHE.format(fs=fs) if sub is None else CACHE.format(fs=fs).replace('.npz', f'_kp{len(sub)}.npz')
    if aug:
        path = path.replace('.npz', f'_aug{aug}.npz')
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}
    from ..sim import retarget, rollout
    d = data
    rows = []
    for split, subj in SPLITS.items():
        for t in rollout.make_tasks(d, subj):
            end = d['offsets'][t['si'] + 1] - 1
            fr = np.minimum(t['start'] + 1 + np.arange(t['horizon']), end)
            k = t['target']
            rows.append(dict(split=split, si=t['si'], name=t['name'], fr=fr, start=t['start'],
                             objects=t['objects'], target=k, ids=t['ids'],
                             h0=d['joints'][t['start']].astype(np.float64), T=np.eye(4)))
    rng = np.random.default_rng(seed)
    for r in [r for r in rows if r['split'] == 'train'] * aug:
        c = r['objects'][r['target']][1][:3, 3].copy(); c[2] = 0
        T = _xf(rng.uniform(-aug_rot, aug_rot), np.r_[rng.uniform(-aug_shift, aug_shift, 2), 0], c)
        rows.append(dict(r, split='train_aug', T=T, h0=r['h0'] @ T[:3, :3].T + T[:3, 3],
                         objects=[(oid, T @ P) for oid, P in r['objects']]))
    xf = lambda T, x: x @ T[:3, :3].T + T[:3, 3]
    jobs = [(r, xf(r['T'], d['joints'][r['fr']].astype(np.float64)), fs, sub) for r in rows]
    with mp.get_context('spawn').Pool(workers) as pool:
        res = pool.map(_one, jobs, chunksize=1)
    T = max(len(r['fr']) for r in rows)
    n = len(rows)
    out = dict(split=np.array([r['split'] for r in rows]), si=np.array([r['si'] for r in rows]),
               name=np.array([r['name'] for r in rows]), target=np.array([r['target'] for r in rows]),
               horizon=np.array([len(r['fr']) for r in rows]), q0=np.stack([x[0] for x in res]),
               q_ref=np.zeros((n, T, 26), np.float32), kp_ref=np.zeros((n, T, 21, 3), np.float32),
               obj_ref=np.zeros((n, T, 4, 4), np.float32), obj_id=np.zeros(n, np.int64),
               n_obj=np.array([len(r['objects']) for r in rows]),
               obj_ids=np.zeros((n, 6), np.int64), obj_init=np.tile(np.eye(4, dtype=np.float32), (n, 6, 1, 1)))
    for i, (r, (q0, Q)) in enumerate(zip(rows, res)):
        L = len(r['fr'])
        pad = np.r_[np.arange(L), np.full(T - L, L - 1)]
        out['q_ref'][i] = Q[pad]
        kp = xf(r['T'], d['joints'][r['fr']].astype(np.float64))
        out['kp_ref'][i] = np.stack([retarget.scale_keypoints(h, list(range(21))) for h in kp])[pad]
        M = np.tile(np.eye(4), (L, 1, 1))
        M[:, :3, :3] = d['obj_R'][r['fr'], r['target']]; M[:, :3, 3] = d['obj_t'][r['fr'], r['target']]
        out['obj_ref'][i] = (r['T'] @ M)[pad]
        out['obj_id'][i] = r['objects'][r['target']][0]
        for j, (oid, P) in enumerate(r['objects']):
            out['obj_ids'][i, j] = oid; out['obj_init'][i, j] = P
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def task_objects(R, i):
    """(ycb_id, 4x4) list and target index of reference task i (scene as in rollout.make_tasks)."""
    return [(int(R['obj_ids'][i, j]), R['obj_init'][i, j].astype(np.float64)) for j in range(int(R['n_obj'][i]))], \
        int(R['target'][i])
