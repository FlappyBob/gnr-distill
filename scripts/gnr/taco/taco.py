"""GNR on TACO tool-use clips (2026-12-01): generalisation within TACO, across datasets (TACO <-> DexYCB) and speed.

Data (build): SuperDex's TACO conversion (/scratch/sy3535/code/SuperDex/data/taco: 120 Hz right-hand MANO keypoints,
tool pose, convex tool assets) mapped onto OUR robot (UR10e + Wuji, MuJoCo, sparrowwam.sim) exactly like DexYCB:
  - 30 Hz (every 4th frame); keypoints reordered from MANO order to the DexYCB order the IK expects
  - one episode per clip whose right hand holds the tool: from 1.5 s before lift-off (tool > 2 cm up; >= 0.5 s of
    approach) to 1.6 s after it (<= 93 control steps, padded to TP = 104 like DexYCB); the tool must be >= 5 cm up at
    the end, so a tool left on the table always fails
  - each clip is rotated about the vertical through the tool and shifted in the table plane so that tool position and
    hand approach direction match a random DexYCB training scene (inside the UR10e workspace)
  - q_ref = the same keypoint IK of the opened (x1.15, finger scale 1.1) hand as DexYCB (sparrowwam.tracker.refs._one)
  - tools become object ids 22+ (out/taco/objects.json; YCB keeps 0-21), surface points for core.Refs and the
    conditioning point clouds are YCB's plus sampled tool surfaces
  - splits: per tool category, round(30%) of the tool MODELS are held out -> 'test' (new tools of known categories);
    the clips of the remaining models are split 70/30 at random -> 'train' / 'val' (new clips of seen tools)
Success (common.success with GNR_DATA=taco): mean tool position error < 3 cm and < 5 cm over the last 15 steps.

  build   -> out/taco/{refs_taco.npz, objects.json, surface.npz, can_pts.npz, build.json}
  check   smoke checks of the references (exit 1 on failure)
  mpcgate exit 1 unless an MPC smoke result solved >= --min scenes
  rows    MPC results (train split) -> training rows (up to k saved successes per solved run) + gate list
  eval    S GNR samples per scene of a split, open loop, success + timing (GNR_DATA selects TACO or DexYCB)
  speed   GNR sampling latency per batch size on cuda and cpu
  report  everything -> out/taco/report.{json,md}
"""
import argparse
import csv
import glob
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import common  # noqa: E402  (GNR_DATA must be set before this import)
from common import TP  # noqa: E402

SD = '/scratch/sy3535/code/SuperDex/data/taco'
OUT = common.TACO_DIR
DEX_REFS = f'{common.REPO}/runs/E_data/refs_fs1.1_aug4.npz'
DEX_CAN = f'{common.REPO}/data/dexycb_proc/dexycb.npz'
DEX_SURF = f'{common.REPO}/data/dexycb_proc/ycb_surface.npz'
PERM = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]   # MANO(+tips) -> DexYCB order
N_YCB = 22
PRE, POST, MIN_PRE, MIN_LIFT, ONSET = 45, 48, 15, 0.05, 0.02


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def quat_wxyz_to_mat(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def xf_z(rz, dp, c):
    T = np.eye(4)
    R = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1.0]])
    T[:3, :3] = R
    T[:3, 3] = c - R @ c + np.asarray(dp)
    return T


# ----------------------------------------------------------------------------- build
def _ik_job(args):
    from sparrowwam.tracker import refs as RF
    return RF._one(args)


def cmd_build(a):
    import trimesh
    from sparrowwam.sim import retarget
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    D = dict(np.load(DEX_REFS, allow_pickle=True))
    tr = np.where(D['split'] == 'train')[0]
    dex_c = D['obj_ref'][tr, 0, :3, 3]
    dex_ang = np.arctan2(*(D['kp_ref'][tr, 0, 0, :2] - dex_c[:, :2]).T[::-1])
    survey = [r for r in csv.DictReader(open(f'{SD}/survey.csv')) if float(r['right_holds'] or 0) > 0.5]
    clips, drop = [], dict(no_lift=0, short_approach=0, low_end=0, missing=0, no_sim_asset=0)
    for r in survey:
        f = f"{SD}/sequences/{r['sequence']}.npz"
        if not os.path.exists(f):
            drop['missing'] += 1
            continue
        s = np.load(f)
        if not os.path.exists(f"{SD}/sim_objects/{s['object_name']}/properties.json"):   # 8 models have no asset
            drop['no_sim_asset'] += 1
            continue
        st = int(round(float(s['hz']) / 30))
        op = s['object_pos'][::st]
        z0 = op[:5, 2].mean()
        up = np.where(op[:, 2] > z0 + ONSET)[0]
        if len(up) == 0:
            drop['no_lift'] += 1
            continue
        tl = int(up[0])
        start, end = max(0, tl - PRE), min(tl + POST, len(op) - 1)
        if tl - start < MIN_PRE:
            drop['short_approach'] += 1
            continue
        if op[end, 2] - z0 < MIN_LIFT:
            drop['low_end'] += 1
            continue
        kp = s['keypoints'][::st][:, PERM].astype(np.float64)
        M = np.tile(np.eye(4), (len(op), 1, 1))
        M[:, :3, :3] = quat_wxyz_to_mat(s['object_wxyz'][::st]); M[:, :3, 3] = op
        # align: tool start position and hand approach direction = a random DexYCB training scene
        j = rng.integers(len(tr))
        c = M[start, :3, 3].copy()
        ang = np.arctan2(*(kp[start, 0, :2] - c[:2])[::-1])
        T = xf_z(dex_ang[j] - ang, np.r_[dex_c[j, :2] - c[:2], 0], np.r_[c[:2], 0])
        kp = kp @ T[:3, :3].T + T[:3, 3]
        M = T @ M
        fr = start + 1 + np.arange(end - start)
        clips.append(dict(seq=r['sequence'], action=r['action'], tool=r['tool'], oname=str(s['object_name']),
                          start=start, fr=fr, kp=kp, M=M, T=T, lift_s=tl / 30))
    print('clips', len(clips), 'dropped', drop, flush=True)
    # objects
    names = sorted({c['oname'] for c in clips})
    objs = []
    for j, nm in enumerate(names):
        d = f'{SD}/sim_objects/{nm}'
        parts = sorted(os.path.basename(p) for p in glob.glob(f'{d}/collision_*.obj'))
        vol = sum(trimesh.load(os.path.join(d, p), force='mesh').convex_hull.volume for p in parts)
        mass = json.load(open(f'{d}/properties.json'))['mass_kg']
        objs.append(dict(oid=N_YCB + j, name=nm, dir=d, parts=parts, mass=mass, volume=vol, density=mass / vol))
    json.dump(objs, open(f'{OUT}/objects.json', 'w'), indent=1)
    oid_of = {o['name']: o['oid'] for o in objs}
    # surfaces: YCB + tools (visual mesh, falling back to the union of collision parts)
    S0, C0 = np.load(DEX_SURF), np.load(DEX_CAN)['can_pts']
    P = S0['pts'].shape[1]
    pts, nrm, can = [S0['pts']], [S0['normals']], [C0]
    for o in objs:
        vis = os.path.join(o['dir'], 'visual.obj')
        m = trimesh.load(vis, force='mesh') if os.path.exists(vis) else \
            trimesh.util.concatenate([trimesh.load(os.path.join(o['dir'], p), force='mesh') for p in o['parts']])
        p, fi = trimesh.sample.sample_surface(m, P, seed=0)
        pts.append(p[None].astype(S0['pts'].dtype)); nrm.append(m.face_normals[fi][None].astype(S0['normals'].dtype))
        p2, _ = trimesh.sample.sample_surface(m, C0.shape[1], seed=1)
        can.append(p2[None].astype(C0.dtype))
    np.savez(f'{OUT}/surface.npz', pts=np.concatenate(pts), normals=np.concatenate(nrm))
    np.savez(f'{OUT}/can_pts.npz', can_pts=np.concatenate(can))
    # splits
    split = np.array(['train'] * len(clips), dtype=object)
    held = []
    for tool in sorted({c['tool'] for c in clips}):
        models = sorted({c['oname'] for c in clips if c['tool'] == tool})
        k = int(round(0.3 * len(models))) if len(models) >= 2 else 0
        held += list(rng.choice(models, k, replace=False)) if k else []
    for i, c in enumerate(clips):
        if c['oname'] in held:
            split[i] = 'test'
    seen = np.where(split == 'train')[0]
    split[rng.choice(seen, int(round(0.3 * len(seen))), replace=False)] = 'val'
    # IK (same as DexYCB references)
    jobs = [(dict(h0=c['kp'][c['start']]), c['kp'][c['fr']], 1.1, None) for c in clips]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        res = pool.map(_ik_job, jobs, chunksize=1)
    print('IK %.0fs' % (time.time() - t0), flush=True)
    n, T = len(clips), max(len(c['fr']) for c in clips)
    out = dict(split=split.astype(str), si=np.arange(n), name=np.array([c['seq'] for c in clips]),
               action=np.array([c['action'] for c in clips]), tool=np.array([c['tool'] for c in clips]),
               oname=np.array([c['oname'] for c in clips]), target=np.zeros(n, np.int64),
               horizon=np.array([len(c['fr']) for c in clips]), q0=np.stack([x[0] for x in res]),
               q_ref=np.zeros((n, T, 26), np.float32), kp_ref=np.zeros((n, T, 21, 3), np.float32),
               obj_ref=np.zeros((n, T, 4, 4), np.float32), obj_id=np.zeros(n, np.int64), n_obj=np.ones(n, np.int64),
               obj_ids=np.zeros((n, 6), np.int64), obj_init=np.tile(np.eye(4, dtype=np.float32), (n, 6, 1, 1)),
               align=np.stack([c['T'] for c in clips]).astype(np.float32))
    for i, (c, (q0, Q)) in enumerate(zip(clips, res)):
        L = len(c['fr'])
        pad = np.r_[np.arange(L), np.full(T - L, L - 1)]
        out['q_ref'][i] = Q[pad]
        out['kp_ref'][i] = np.stack([retarget.scale_keypoints(h, list(range(21))) for h in c['kp'][c['fr']]])[pad]
        out['obj_ref'][i] = c['M'][c['fr']][pad]
        out['obj_id'][i] = oid_of[c['oname']]
        out['obj_ids'][i, 0] = oid_of[c['oname']]
        out['obj_init'][i, 0] = c['M'][c['start']]
    np.savez_compressed(f'{OUT}/refs_taco.npz', **out)
    info = dict(clips=n, dropped=drop, objects=len(objs), held_out_models=sorted(held), T=int(T),
                splits={s: int((out['split'] == s).sum()) for s in ('train', 'val', 'test')},
                tools_by_split={s: sorted(set(out['tool'][out['split'] == s].tolist())) for s in ('train', 'val', 'test')},
                horizon=dict(min=int(out['horizon'].min()), median=float(np.median(out['horizon'])),
                             max=int(out['horizon'].max())))
    json.dump(info, open(f'{OUT}/build.json', 'w'), indent=1)
    print(json.dumps(info), flush=True)


# ----------------------------------------------------------------------------- settle filter
def cmd_settle(a):
    """Reset every scene (robot at q0, 0.3 s settle, as in every rollout) and drop the clips whose tool moves > 2 cm
    while settling: in TACO the tool often rests on the target object (bowl, plate, pan), which we do not simulate,
    or the hand starts on the tool. Writes settle_disp / settle_dz / split_orig into refs_taco.npz; dropped clips get
    split 'drop'. Exit 1 if a split keeps < 60% of its clips."""
    from sparrowwam.tracker import core as C, simpool
    path = common.REFS
    R = dict(np.load(path, allow_pickle=True))
    if 'split_orig' in R:
        R['split'] = R['split_orig']
    n = len(R['horizon'])
    pool = simpool.SimPool(path, a.workers, a.slots, 4)
    disp, dz = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for s in range(0, n, pool.N):
        ids = np.arange(s, min(s + pool.N, n))
        per = -(-len(ids) // pool.W)
        slots = np.array([(i // per) * pool.E + i % per for i in range(len(ids))])
        resets = np.full(pool.N, -2); resets[slots] = ids
        st, _ = pool.step(np.zeros((pool.N, C.NQ)), resets)
        op = st[slots, 78:81]
        d = op - R['obj_init'][ids, 0, :3, 3]
        disp[ids], dz[ids] = np.linalg.norm(d, axis=-1), d[:, 2]
        print(f'settled {ids[-1] + 1}/{n}', flush=True)
    pool.close()
    bad = disp > 0.02
    R['split_orig'] = R['split'].copy()
    R['split'] = np.where(bad, 'drop', R['split_orig'])
    R['settle_disp'], R['settle_dz'] = disp, dz
    np.savez_compressed(path, **R)
    keep = {s: round(float((~bad[R['split_orig'] == s]).mean()), 3) for s in ('train', 'val', 'test')}
    info = dict(dropped=int(bad.sum()), keep_frac=keep, kept={s: int((R['split'] == s).sum()) for s in keep},
                dropped_falls=int((bad & (dz < -0.01)).sum()), dropped_other=int((bad & (dz >= -0.01)).sum()),
                disp_median_m=round(float(np.median(disp)), 4),
                worst_tools=sorted({str(R['oname'][i]) for i in np.argsort(-disp)[:10]}),
                drop_frac_by_tool={t: round(float(bad[R['tool'] == t].mean()), 2) for t in sorted(set(R['tool']))})
    json.dump(info, open(f'{OUT}/settle.json', 'w'), indent=1)
    print(json.dumps(info), flush=True)
    if min(keep.values()) < 0.6:
        raise SystemExit(1)


# ----------------------------------------------------------------------------- smoke checks
def cmd_check(a):
    import torch
    from sparrowwam.tracker import lib, simpool
    assert common.DATA == 'taco'
    R = dict(np.load(common.REFS, allow_pickle=True))
    bad = []
    for k in ('q_ref', 'kp_ref', 'obj_ref', 'q0'):
        if not np.isfinite(R[k]).all():
            bad.append(f'{k} has non-finite values')
    if R['horizon'].max() > 101:
        bad.append('horizon > 101')
    sp = {s: int((R['split'] == s).sum()) for s in ('train', 'val', 'test')}
    if min(sp.values()) < 50:
        bad.append(f'split too small {sp}')
    so = R.get('split_orig', R['split'])
    if set(R['oname'][so == 'test']) & set(R['oname'][so != 'test']):
        bad.append('test tools also appear in train/val')
    # reference lift: the recorded tool ends >= 5 cm above its start in every clip
    lift = np.array([R['obj_ref'][i, h - 1, 2, 3] - R['obj_init'][i, 0, 2, 3] for i, h in enumerate(R['horizon'])])
    if (lift < MIN_LIFT - 0.005).any():
        bad.append(f'{int((lift < MIN_LIFT - 0.005).sum())} clips end < 5 cm up')
    # IK fit: robot keypoints of q_ref vs the scaled human keypoints (median over clips / steps; fingers are
    # opened x1.1 for the IK, so the wrist error is the clean number, all-21 includes that opening)
    dev = 'cpu'
    R2, refs, split, lo, hi = lib.setup(dev, common.REFS)
    q = torch.as_tensor(R['q_ref'][:, ::10].reshape(-1, 26))
    with torch.no_grad():
        kp = refs.fk(q)[0].reshape(len(R['q_ref']), -1, 21, 3).numpy()
    e = np.linalg.norm(kp - R['kp_ref'][:, ::10], axis=-1)
    ik_err, ik_all = float(np.median(e[..., 0])), float(np.median(e))
    # every tool: one scene each, settle + open-loop q_ref replay
    first = {}
    for i, o in enumerate(R['obj_id']):
        if R['split'][i] != 'drop':                     # clips kept by the settle filter
            first.setdefault(int(o), i)
    tids = np.array(sorted(first.values()))
    pool = simpool.SimPool(common.REFS, a.workers, a.slots, 4)
    Ur = torch.as_tensor(common.q_ref_pad(R))
    _, LF, OP, ST, Z0 = common.run(pool, refs, tids, lo, hi, lambda s, tid, t, rr: Ur[tid, t], dev, ret_obj=True,
                                   ret_state=True)
    pool.close()
    settle = np.linalg.norm(ST[:, 0, 78:81] - R['obj_init'][tids, 0, :3, 3], axis=-1)
    ok, me, en = common.track_err(OP, R['obj_ref'][tids, :, :3, 3], R['horizon'][tids])
    frac_settled = float((settle < 0.02).mean())
    if frac_settled < 0.95:
        bad.append(f'only {frac_settled:.2f} of the tools settle within 2 cm')
    rep = dict(splits=sp, ik_wrist_err_median_m=round(ik_err, 4), ik_kp_err_median_m=round(ik_all, 4),
               tools=int(len(tids)),
               settled_within_2cm=round(frac_settled, 3), settle_max_m=round(float(settle.max()), 3),
               worst_settle=[str(R['oname'][t]) for t in tids[np.argsort(-settle)[:5]]],
               qref_replay_success=round(float(ok.mean()), 3), qref_replay_mean_err_m=round(float(np.median(me)), 3),
               problems=bad)
    if not np.isfinite(ik_err) or ik_err > 0.02:
        bad.append(f'IK wrist error {ik_err}')
    json.dump(rep, open(a.out, 'w'), indent=1)
    print(json.dumps(rep), flush=True)
    if bad:
        print('CHECK FAILED:', bad, flush=True)
        raise SystemExit(1)
    print('check ok', flush=True)


def cmd_mpcgate(a):
    d = np.load(a.res)
    k, n = int(d['solved'].sum()), len(d['solved'])
    print(f'MPC smoke: solved {k}/{n} (min {a.min})', flush=True)
    if k < a.min:
        raise SystemExit(1)


# ----------------------------------------------------------------------------- rows
def cmd_rows(a):
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.mpc, 'train_s*', 'shard*', 'result.npz')))
    assert files, a.mpc
    rows = dict(tid=[], U=[], seed=[])
    solved = {}
    for f in files:
        d = np.load(f)
        s = int(d['opt_seed'])
        for t, v in zip(d['scenes'], d['solved']):
            solved.setdefault(int(t), {})[s] = bool(v)
        if a.per_run:
            ii, jj = np.where(np.isfinite(d['succ_key'][:, :a.per_run]))
            rows['tid'].append(d['scenes'][ii]); rows['U'].append(d['succ_U'][ii, jj].astype(np.float32))
        else:
            sel = d['best_ok'].astype(bool)
            ii = np.where(sel)[0]
            rows['tid'].append(d['scenes'][ii]); rows['U'].append(d['best_U'][ii].astype(np.float32))
        rows['seed'].append(np.full(len(ii), s))
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(os.path.join(a.out, 'rows.npz'), tid=rows['tid'], U=rows['U'], seed=rows['seed'],
             success=np.ones(len(rows['tid']), bool), max_lift=np.full(len(rows['tid']), 0.1, np.float32))
    any_solved = sorted(t for t, v in solved.items() if any(v.values()))
    gate = sorted(np.random.default_rng(0).choice(any_solved, min(100, len(any_solved)), replace=False).tolist())
    json.dump(dict(train=[int(t) for t in gate]), open(os.path.join(a.out, 'gate.json'), 'w'))
    seeds = sorted({s for v in solved.values() for s in v})
    info = dict(scenes=len(solved), seeds=seeds, any_seed=round(len(any_solved) / max(len(solved), 1), 4),
                per_seed={s: round(float(np.mean([v.get(s, False) for v in solved.values()])), 4) for s in seeds},
                rows=int(len(rows['tid'])), row_scenes=int(len(np.unique(rows['tid']))), per_run=a.per_run)
    json.dump(info, open(os.path.join(a.out, 'rows.json'), 'w'), indent=1)
    print(json.dumps(info), flush=True)
    if len(rows['tid']) == 0:
        raise SystemExit(1)


# ----------------------------------------------------------------------------- eval
def cmd_eval(a):
    import torch
    from sparrowwam.tracker import lib, simpool
    torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '8')))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    if os.path.exists(a.out + '.json') and not a.force:
        print('exists, skip'); return
    dev = 'cpu'
    m, ck = common.load_gnr(a.ckpt, dev)
    R, cond, _ = common.load_scenes(ck['stats'])
    if a.split == 'gate':
        tids = np.array(json.load(open(a.tids))['train'], int)
    else:
        tids = np.where(R['split'] == a.split)[0]
    if a.max_scenes:
        tids = tids[:a.max_scenes]
    qr = common.q_ref_pad(R)
    rows = np.repeat(tids, a.S)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    t0 = time.time()
    U, _ = common.sample_controls(m, ck, cond, qr, rows, dev, a.steps, gen, bs=512)
    sample_sec = time.time() - t0
    _, refs, split, lo, hi = lib.setup(dev, common.REFS)
    pool = simpool.SimPool(common.REFS, a.workers, a.slots, a.max_models)
    t1 = time.time()
    _, LF, OP = common.run(pool, refs, rows, lo, hi, lambda s, tid, t, rr: U[rr, t], dev, ret_obj=True)
    sim_sec = time.time() - t1
    pool.close()
    hz = R['horizon'][rows]
    ok = common.success(LF, hz, OP, R['obj_ref'][rows, :, :3, 3])
    _, me, en = common.track_err(OP, R['obj_ref'][rows, :, :3, 3], hz)
    per = ok.reshape(len(tids), a.S)
    c = per.sum(1)
    anyk = int(per.any(1).sum())
    summ = dict(data=common.DATA, split=a.split, ckpt=a.ckpt, src_sigma=float(ck['args'].get('src_sigma', 1.0)),
                scenes=int(len(tids)), S=a.S, steps=a.steps,
                pass1=round(common.pass_at(c, [a.S] * len(c), 1), 4),
                pass4=round(common.pass_at(c, [a.S] * len(c), 4), 4) if a.S >= 4 else None,
                pass_S=round(anyk / len(tids), 4), pass_S_ci=wilson(anyk, len(tids)),
                sample_sr=round(float(ok.mean()), 4), obj_err_median_m=round(float(np.nanmedian(me)), 4),
                sample_sec=round(sample_sec, 2), sample_ms_per_traj=round(1000 * sample_sec / len(rows), 3),
                sim_sec=round(sim_sec, 1), sim_workers=a.workers,
                sim_core_sec_per_rollout=round(sim_sec * a.workers / len(rows), 4),
                torch_threads=torch.get_num_threads())
    if a.split != 'gate' and 'tool' in R:
        summ['by_tool'] = {t: round(float(per[R['tool'][tids] == t].any(1).mean()), 3)
                           for t in sorted(set(R['tool'][tids].tolist()))}
    np.savez(a.out + '.npz', tid=rows, success=ok, obj_err=me, end_err=en)
    json.dump(summ, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'by_tool'}), flush=True)


def cmd_speed(a):
    import torch
    out = dict(ckpt=a.ckpt, steps=a.steps, rows=[])
    for dev in (['cuda'] if torch.cuda.is_available() else []) + ['cpu']:
        if dev == 'cpu':
            torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '8')))
        m, ck = common.load_gnr(a.ckpt, dev)
        R, cond, _ = common.load_scenes(ck['stats'])
        qr = common.q_ref_pad(R)
        for bs in (1, 16, 64, 256):
            if dev == 'cpu' and bs > 64:
                continue
            tids = np.arange(bs) % len(qr)
            for _ in range(3):
                common.sample_controls(m, ck, cond, qr, tids, dev, a.steps)
            if dev == 'cuda':
                torch.cuda.synchronize()
            reps = 20 if dev == 'cuda' else 5
            t0 = time.time()
            for _ in range(reps):
                common.sample_controls(m, ck, cond, qr, tids, dev, a.steps)
            if dev == 'cuda':
                torch.cuda.synchronize()
            dt = (time.time() - t0) / reps
            out['rows'].append(dict(device=dev, batch=bs, ms_per_call=round(1000 * dt, 2),
                                    ms_per_traj=round(1000 * dt / bs, 3),
                                    gpu=torch.cuda.get_device_name() if dev == 'cuda' else f'{torch.get_num_threads()} threads'))
            print(json.dumps(out['rows'][-1]), flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)


# ----------------------------------------------------------------------------- report
def _j(p):
    return json.load(open(p)) if os.path.exists(p) else None


def mpc_stats(root, split):
    """MPC solve rate and cost on one split from mpc_dial outputs <root>/<split>_s<seed>/shard*/."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, f'{split}_s*'))):
        fs = sorted(glob.glob(os.path.join(d, 'shard*', 'result.npz')))
        if not fs:
            continue
        solved, first, sec, rps, sc = [], [], 0.0, [], 0
        for f in fs:
            r = np.load(f)
            s = _j(os.path.join(os.path.dirname(f), 'summary.json'))
            solved.append(r['solved']); first.append(r['first_iter'])
            if s:
                sec += s['sec'] * (s['args']['workers'] + 1); sc += s['scenes']; rps.append(s['rollouts_per_sec'])
        sv, fi = np.concatenate(solved), np.concatenate(first)
        k = os.path.basename(d)
        n_iter, n_cand = 8, 64
        out[k] = dict(scenes=int(len(sv)), solved=round(float(sv.mean()), 4), solved_ci=wilson(int(sv.sum()), len(sv)),
                      rollouts_per_scene=n_iter * n_cand, core_sec_per_scene=round(sec / max(sc, 1), 1),
                      median_first_iter=float(np.median(fi[fi > 0])) if (fi > 0).any() else None,
                      rollouts_per_sec_per_job=round(float(np.mean(rps)), 1) if rps else None)
    return out


def cmd_report(a):
    R = dict(np.load(f'{OUT}/refs_taco.npz', allow_pickle=True))
    rep = dict(build=_j(f'{OUT}/build.json'), settle=_j(f'{OUT}/settle.json'), check=_j(f'{OUT}/check.json'), rows=_j(f'{OUT}/r0/rows.json'),
               mpc={s: mpc_stats(f'{OUT}/mpc', s) for s in ('train', 'val', 'test')}, gnr={}, speed=_j(f'{OUT}/speed.json'))
    for f in sorted(glob.glob(f'{OUT}/eval/*.json')):
        k = os.path.basename(f)[:-5]
        rep['gnr'][k] = _j(f)
    json.dump(rep, open(f'{OUT}/report.json', 'w'), indent=1, default=str)
    L = ['# GNR on TACO: report', '']
    if rep['build']:
        b = rep['build']
        L += [f"clips {b['clips']} (train {b['splits']['train']} / val {b['splits']['val']} / test {b['splits']['test']}), "
              f"{b['objects']} tool models, {len(b['held_out_models'])} held out", '']
    L += ['## MPC (DIAL, 8 x 64 rollouts per scene)', '', '| split/seed | scenes | solved | 95% CI | core-s/scene |',
          '|---|---|---|---|---|']
    for s, v in rep['mpc'].items():
        for k, x in v.items():
            L.append(f"| {k} | {x['scenes']} | {x['solved']} | {x['solved_ci']} | {x['core_sec_per_scene']} |")
    L += ['', '## GNR evaluations', '', '| eval | scenes | S | pass@1 | pass@4 | pass@S | 95% CI | ms/traj sample | '
          'core-s/rollout |', '|---|---|---|---|---|---|---|---|---|']
    for k, x in rep['gnr'].items():
        L.append(f"| {k} | {x['scenes']} | {x['S']} | {x['pass1']} | {x['pass4']} | {x['pass_S']} | {x['pass_S_ci']} | "
                 f"{x['sample_ms_per_traj']} | {x['sim_core_sec_per_rollout']} |")
    if rep['speed']:
        L += ['', '## GNR sampling latency (10 Euler steps)', '', '| device | batch | ms/call | ms/traj |', '|---|---|---|---|']
        for r in rep['speed']['rows']:
            L.append(f"| {r['device']} ({r['gpu']}) | {r['batch']} | {r['ms_per_call']} | {r['ms_per_traj']} |")
    open(f'{OUT}/report.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('build'); p.add_argument('--workers', type=int, default=32); p.add_argument('--seed', type=int, default=0)
    p = sp.add_parser('settle'); p.add_argument('--workers', type=int, default=16)
    p.add_argument('--slots', type=int, default=4, help='every slot holds a different scene: keep it small (RAM)')
    p = sp.add_parser('check'); p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=16); p.add_argument('--slots', type=int, default=8)
    p = sp.add_parser('mpcgate'); p.add_argument('--res', required=True); p.add_argument('--min', type=int, default=3)
    p = sp.add_parser('rows'); p.add_argument('--mpc', required=True); p.add_argument('--out', required=True)
    p.add_argument('--per_run', type=int, default=8)
    p = sp.add_parser('eval')
    for k, v in dict(ckpt=None, split=None, out=None).items():
        p.add_argument(f'--{k}', required=True)
    p.add_argument('--tids', default=f'{OUT}/r0/gate.json'); p.add_argument('--S', type=int, default=32)
    p.add_argument('--steps', type=int, default=10); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--max_scenes', type=int, default=0); p.add_argument('--workers', type=int, default=16)
    p.add_argument('--slots', type=int, default=32); p.add_argument('--max_models', type=int, default=4)
    p.add_argument('--force', type=int, default=0)
    p = sp.add_parser('speed'); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=10)
    sp.add_parser('report')
    a = ap.parse_args()
    dict(build=cmd_build, settle=cmd_settle, check=cmd_check, mpcgate=cmd_mpcgate, rows=cmd_rows, eval=cmd_eval, speed=cmd_speed,
         report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
