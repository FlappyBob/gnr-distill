"""Ground-truth replay in MuJoCo: retarget each recorded human hand trajectory to the UR10e + Wuji hand and execute it.
Gives the success upper bound of the retarget + control stack (no learned policy involved).

MUJOCO_GL=egl python scripts/sim/replay_eval.py --split test --out runs/sim/replay_v0 --procs 48
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
SPLITS = dict(train=range(1, 8), val=[8], test=[9, 10])
D = None


def scene_of(si):
    d = D
    a = d['offsets'][si]
    objs = []
    for k in range(d['n_obj'][si]):
        M = np.eye(4); M[:3, :3] = d['obj_R'][a, k]; M[:3, 3] = d['obj_t'][a, k]
        objs.append((int(d['obj_ids'][si, k]), M))
    return objs, int(d['grasp'][si])


def run_one(args):
    si, cfg, video = args
    import mujoco  # noqa: F401
    from sparrowwam.sim import env, retarget
    d = D
    a, b = d['offsets'][si], d['offsets'][si + 1]
    valid = d['valid'][a:b]
    kp = d['joints'][a:b][valid]
    objs, tk = scene_of(si)
    t0 = time.time()
    try:
        ep = env.Episode(objs, tk, hand_kp=cfg['hand_kp'], friction=cfg['friction'], adapter=cfg['adapter'], hand_force=cfg['hand_force'] or None, noslip=cfg['noslip'], solref=cfg['solref'],
                         render=(480, 360) if video else None)
        from sparrowwam.sim import controller
        Rr, Tr = d['obj_R'][a:b][valid][:, tk], d['obj_t'][a:b][valid][:, tk]
        if cfg['online']:
            ctrl = controller.KeypointController(ep, squeeze=cfg['squeeze'], contact_dist=cfg['contact_dist'],
                                                 clearance=cfg['clearance'], w_clear=cfg['w_clear'],
                                                 closure=cfg['closure'], closure_rate=cfg['closure_rate'],
                                                 closure_dist=cfg['closure_dist'], closure_min_tips=cfg['closure_min_tips'],
                                                 pinch=cfg['pinch'], pinch_rate=cfg['pinch_rate'])
            idx = list(range(21))
            q0 = ctrl(kp[0], idx)
            ep.reset(q0)
            ctrl.q = None
            ctrl.q = ep.q()
            E = []
            p0 = ep.obj_pose(tk)[:3, 3].copy()
            closure_on, disp_pre = [], []
            for t in range(1, len(kp)):
                Tref = np.eye(4); Tref[:3, :3] = Rr[t]; Tref[:3, 3] = Tr[t]
                q = ctrl(kp[t], idx, T_ref=Tref if cfg['reanchor'] else None)
                ep.step(q)
                closure_on.append(bool(ctrl.offset > 0 or ctrl.pinch_amt > 0))
                disp_pre.append(float(np.linalg.norm((ep.obj_pose(tk)[:3, 3] - p0)[:2])))
                E.append(np.linalg.norm(ep.keypoints() - retarget.scale_keypoints(kp[t], idx), axis=1))
            E = np.array(E)
        else:
            ik = retarget.KeypointIK(ep.m, ep.r, clearance=cfg['clearance'], w_clear=cfg['w_clear'])
            Q, E = ik.track(kp, list(range(21)))
            ep.reset(Q[0])
            for q in Q[1:]:
                ep.step(q)
        ep.hold(cfg['hold'])
        ok, lift = ep.success(lift=cfg['lift'])
        diag = {}
        if cfg['online']:
            co = np.array(closure_on); dp = np.array(disp_pre); h = np.array(ep.heights)
            first = int(np.argmax(co)) if co.any() else -1
            diag = dict(closure_frame=first, closure_frac=float(co.mean()),
                        push_before_grasp_cm=float((dp[:first].max() if first > 0 else dp.max()) * 100),
                        lifted_then_dropped=bool(h.max() > 0.03 and h[-1] < 0.02))
        res = dict(si=int(si), name=str(d['names'][si]), obj=objs[tk][0], success=ok, max_lift=lift, **diag,
                   final_lift=float(ep.heights[-1]), arm_hits=int(ep.arm_hits), contacts=ep.contacts_with_target(),
                   ik_tip_err_cm=float(E[:, [4, 8, 12, 16, 20]].mean() * 100), ik_wrist_err_cm=float(E[:, 0].mean() * 100),
                   sec=time.time() - t0)
        if video:
            import imageio
            os.makedirs(cfg['out'] + '/videos', exist_ok=True)
            imageio.mimsave(f"{cfg['out']}/videos/{si:04d}_{'ok' if ok else 'fail'}.mp4", ep.frames, fps=30)
        ep.close()
        return res
    except Exception as e:  # noqa: BLE001
        return dict(si=int(si), name=str(d['names'][si]), error=repr(e))


def init(path):
    global D
    D = dict(np.load(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/dexycb_proc/dexycb.npz')
    ap.add_argument('--split', default='test')
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--videos', type=int, default=6)
    ap.add_argument('--hand_kp', type=float, default=3.0)
    ap.add_argument('--friction', type=float, default=1.0)
    ap.add_argument('--clearance', type=float, default=0.12)
    ap.add_argument('--w_clear', type=float, default=2.0)
    ap.add_argument('--lift', type=float, default=0.10)
    ap.add_argument('--hold', type=float, default=1.0)
    ap.add_argument('--adapter', type=float, default=0.10)
    ap.add_argument('--online', type=int, default=1)
    ap.add_argument('--reanchor', type=int, default=0)
    ap.add_argument('--squeeze', type=float, default=0.0)
    ap.add_argument('--contact_dist', type=float, default=0.02)
    ap.add_argument('--closure', type=float, default=0.0)
    ap.add_argument('--closure_rate', type=float, default=2.0)
    ap.add_argument('--closure_dist', type=float, default=0.025)
    ap.add_argument('--closure_min_tips', type=int, default=2)
    ap.add_argument('--pinch', type=float, default=0.0)
    ap.add_argument('--pinch_rate', type=float, default=0.15)
    ap.add_argument('--noslip', type=int, default=0)
    ap.add_argument('--solref', type=float, nargs=2, default=None)
    ap.add_argument('--hand_force', type=float, default=0.0, help='override finger force limit (Nm); 0 = model default')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    init(a.data)
    d = D
    sel = [i for i in range(len(d['names'])) if d['subject'][i] in SPLITS[a.split] and d['side'][i] == 0]
    if a.limit:
        sel = sel[:a.limit]
    cfg = {k: v for k, v in vars(a).items()}
    jobs = [(si, cfg, k < a.videos) for k, si in enumerate(sel)]
    t0 = time.time()
    with Pool(a.procs, initializer=init, initargs=(a.data,)) as p:
        res = list(p.imap_unordered(run_one, jobs))
    res.sort(key=lambda r: r['si'])
    good = [r for r in res if 'error' not in r]
    summ = dict(n=len(res), errors=len(res) - len(good), success=float(np.mean([r['success'] for r in good])),
                max_lift_cm=float(np.median([r['max_lift'] for r in good]) * 100),
                arm_hit_rate=float(np.mean([r['arm_hits'] > 0 for r in good])),
                ik_tip_err_cm=float(np.mean([r['ik_tip_err_cm'] for r in good])), wall_s=time.time() - t0, cfg=cfg)
    by_obj = {}
    for r in good:
        by_obj.setdefault(r['obj'], []).append(r['success'])
    summ['by_obj'] = {int(k): float(np.mean(v)) for k, v in sorted(by_obj.items())}
    if good and 'closure_frame' in good[0]:
        fail = [r for r in good if not r['success']]
        summ['failure_modes'] = dict(
            n_fail=len(fail),
            arm_hit=sum(r['arm_hits'] > 0 for r in fail),
            pushed_before_grasp=sum(r['push_before_grasp_cm'] > 3 and r['arm_hits'] == 0 for r in fail),
            no_grasp=sum(r['closure_frame'] < 0 and r['push_before_grasp_cm'] <= 3 and r['arm_hits'] == 0 for r in fail),
            dropped=sum(r['lifted_then_dropped'] for r in fail),
            grasp_no_lift=sum(r['closure_frame'] >= 0 and not r['lifted_then_dropped'] and r['push_before_grasp_cm'] <= 3
                              and r['arm_hits'] == 0 for r in fail))
    json.dump(dict(summary=summ, results=res), open(os.path.join(a.out, 'replay.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'cfg'}))
    errs = [r for r in res if 'error' in r]
    if errs:
        print('first error:', errs[0])


if __name__ == '__main__':
    main()
