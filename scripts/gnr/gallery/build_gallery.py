"""Video comparison gallery for the GNR reproduction (MPC -> GNR flywheel, nominal friction).

Two nominal training scenes x four columns, all 640x480 at 30 fps (= real time, control runs at 30 Hz), same length:
  human  real DexYCB RGB of the clip (master camera 840412060917), frames start .. start+horizon as the references
         use them (clamped at the last frame = the 30-step hold), streamed out of the subject's tar.gz
  ik     q_ref replayed open loop (pure keypoint IK of the opened x1.15 human hand)
  mpc    DIAL-MPC best candidate (out/mpc_large/nominal_s<seed>, best_U float16 as saved)
  gnr    a successful GNR sample (scene A: out/fly/r1/gate.npz, scene B: out/fly/r{1,2}/eval_nominal.npz)
Scene A: MPC-solved and reproduced by the round-1 gate. Scene B: nominal scene no MPC seed solved, GNR solved in r1/r2.
Every robot rollout is re-simulated (Episode, same physics as simpool at SPARROW_FRICTION_SCALE=1) and compared with
its recorded success flag. A prescreen replays all candidate rollouts first; scenes are picked among those whose
recorded outcomes reproduce, and the prescreen agreement rates are written to gallery.json.

python scripts/gnr/gallery/build_gallery.py --out out/gallery --workers 8     (CPU; MUJOCO_GL=osmesa or egl; FFMPEG=...)
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'gnr'))
sys.path.insert(0, ROOT)

REPO = '/scratch/sy3535/code/SparrowWAM'
CAM = '840412060917'
W, H = 640, 480
FPS = 30
HOLD = 30                      # frames the last image is held at the end of every video
OBJ = {1: 'master_chef_can', 2: 'cracker_box', 3: 'sugar_box', 4: 'tomato_soup_can', 5: 'mustard_bottle',
       6: 'tuna_fish_can', 7: 'pudding_box', 8: 'gelatin_box', 9: 'potted_meat_can', 10: 'banana', 11: 'pitcher_base',
       12: 'bleach_cleanser', 13: 'bowl', 14: 'mug', 15: 'power_drill', 16: 'wood_block', 17: 'scissors',
       18: 'large_marker', 19: 'large_clamp', 20: 'extra_large_clamp', 21: 'foam_brick'}
FONTS = ['/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']

_G = {}


def _init(lo, hi):
    from common import REFS
    _G['R'] = dict(np.load(REFS, allow_pickle=True))
    _G['lo'], _G['hi'] = lo, hi


def play(tid, U, render=False):
    """Open-loop execution exactly as common.run / simpool do it (clamp, settle 0.3 s, friction scale)."""
    from sparrowwam.sim import env as E
    from sparrowwam.tracker import refs as RF, simpool
    R, lo, hi = _G['R'], _G['lo'], _G['hi']
    objs, k = RF.task_objects(R, tid)
    ep = E.Episode(objs, k, render=(W, H) if render else None, **simpool.PHYS)
    ep.m.opt.o_friction[:2] = ep.m.opt.o_friction[:2] * simpool.FRICTION_SCALE
    ep.reset(R['q0'][tid], settle=0.3)
    U = np.asarray(U, np.float32)
    for t in range(int(R['horizon'][tid])):
        ep.step(np.clip(U[t], lo, hi))
    ok, lift = ep.success()
    hts = np.array(ep.heights)
    frames = list(ep.frames) if render else None
    ep.close()
    return bool(ok), float(lift), hts, frames


def _pre(job):
    key, tid, U = job
    t0 = time.time()
    ok, lift, _, _ = play(tid, U)
    return key, ok, lift, round(time.time() - t0, 1)


# ----------------------------------------------------------------------------- video
def font(size):
    from PIL import ImageFont
    for f in FONTS:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def caption(img, lines, xy=(10, 8), size=18):
    from PIL import ImageDraw
    d = ImageDraw.Draw(img, 'RGBA')
    f = font(size)
    y = xy[1]
    for txt, col in lines:
        bb = d.textbbox((xy[0], y), txt, font=f)
        d.rectangle([bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4], fill=(0, 0, 0, 150))
        d.text((xy[0], y), txt, font=f, fill=col)
        y = bb[3] + 10


def encode(frames, path):
    ff = os.environ.get('FFMPEG', 'ffmpeg')
    cmd = [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags',
           '+faststart', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f, np.uint8).tobytes())
    p.stdin.close()
    if p.wait() != 0 or not os.path.exists(path) or os.path.getsize(path) < 1000:
        raise RuntimeError(f'ffmpeg failed for {path}')


def robot_video(job):
    """Render one robot rollout, write the mp4, return the re-simulated outcome."""
    from PIL import Image
    name, tid, U, path = job
    t0 = time.time()
    ok, lift, hts, frames = play(tid, U, render=True)
    out = []
    n = len(frames)
    for i in range(n + HOLD):
        f = frames[min(i, n - 1)]
        img = Image.fromarray(np.ascontiguousarray(f[:, :W]))
        close = Image.fromarray(np.ascontiguousarray(f[:, W:])).resize((208, 156), Image.BILINEAR)
        img.paste((255, 255, 255), (W - 208 - 12, H - 156 - 12, W - 8, H - 8))
        img.paste(close, (W - 208 - 10, H - 156 - 10))
        s = min(i, n - 1)
        h = hts[s - 1] if s > 0 else 0.0
        lines = [(f't = {s / FPS:4.2f} s', (240, 240, 240)), (f'lift {h * 100:+5.1f} cm', (240, 240, 240))]
        if i >= n - 1:
            lines.append((f'max {lift * 100:.1f} cm  ' + ('LIFTED' if ok else 'FAILED'),
                          (110, 230, 130) if ok else (250, 110, 100)))
        caption(img, lines)
        out.append(np.asarray(img))
    encode(out, path)
    return dict(name=name, resim_success=ok, resim_max_lift=round(lift, 4), frames=n, sec=round(time.time() - t0, 1))


def human_video(job):
    from PIL import Image
    name, files, lifts, path = job
    out = []
    n = len(files)
    for i in range(n + HOLD):
        s = min(i, n - 1)
        img = Image.open(files[s]).convert('RGB')
        if img.size != (W, H):
            img = img.resize((W, H), Image.BILINEAR)
        lines = [(f't = {s / FPS:4.2f} s', (240, 240, 240)), (f'object {lifts[s] * 100:+5.1f} cm', (240, 240, 240))]
        if i >= n - 1:
            lines.append((f'max {max(lifts) * 100:.1f} cm (annotation)', (240, 220, 120)))
        caption(img, lines)
        out.append(np.asarray(img))
    encode(out, path)
    return dict(name=name, frames=n)


# ----------------------------------------------------------------------------- data
def load_mpc_nominal():
    """seed -> dict(scenes, best_ok, best_lift, best_cost, best_U) merged over shards (nominal setting)."""
    res = {}
    for s in (0, 1, 2):
        ds = [dict(np.load(f)) for f in sorted(glob.glob(f'{ROOT}/out/mpc_large/nominal_s{s}/**/result.npz',
                                                         recursive=True))]
        m = {k: np.concatenate([d[k] for d in ds]) for k in ('scenes', 'src', 'best_ok', 'best_lift', 'best_cost',
                                                             'best_U', 'solved')}
        assert (m['scenes'] == m['src']).all(), 'nominal scenes should be the original task ids'
        res[s] = m
    return res


def mpc_row(M, s, tid):
    i = np.where(M[s]['scenes'] == tid)[0]
    assert len(i) == 1, (s, tid, i)
    return int(i[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='out/gallery')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.chdir(ROOT)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    T0 = time.time()
    from common import REFS, q_ref_pad, lib
    R = dict(np.load(REFS, allow_pickle=True))
    _, _, _, lo, hi = lib.setup('cpu', REFS)
    lo, hi = lo.numpy(), hi.numpy()
    qr = q_ref_pad(R)
    summ = json.load(open('out/fly/r0/mpc_summary.json'))
    ps = {r['tid']: r for r in summ['per_scene']}
    unsolved = set(json.load(open('out/fly/r0/unsolved.json'))['nominal'])
    M = load_mpc_nominal()
    G = dict(np.load('out/fly/r1/gate.npz'))
    EV = {r: dict(np.load(f'out/fly/{r}/eval_nominal.npz')) for r in ('r1', 'r2')}

    # ---------------- candidates and prescreen jobs
    jobs, meta = [], {}
    a_cands = sorted(int(t) for t in np.unique(G['tid'][G['success']]) if ps[int(t)]['nominal'])
    for t in a_cands:
        seeds = [s for s in M if M[s]['best_ok'][mpc_row(M, s, t)]]
        s = min(seeds, key=lambda s: M[s]['best_cost'][mpc_row(M, s, t)])
        i = mpc_row(M, s, t)
        key = f'A_mpc_{t}'
        jobs.append((key, t, M[s]['best_U'][i].astype(np.float32)))
        meta[key] = dict(rec=bool(M[s]['best_ok'][i]), rec_lift=float(M[s]['best_lift'][i]), seed=s,
                         cost=float(M[s]['best_cost'][i]), n_seeds_solved=len(seeds))
        for j in np.where((G['tid'] == t) & G['success'])[0]:
            key = f'A_gnr_{t}_{j}'
            jobs.append((key, t, G['U'][j]))
            meta[key] = dict(rec=True, rec_lift=float(G['max_lift'][j]), k=int(G['k'][j]), row=int(j))
    b_cands = []
    for r, E in EV.items():
        for t in np.unique(E['tid'][E['success']]):
            t = int(t)
            assert t in unsolved and not ps[t]['nominal'], t
            b_cands.append(t)
            for j in np.where((E['tid'] == t) & E['success'])[0]:
                key = f'B_gnr_{t}_{r}_{j}'
                jobs.append((key, t, E['U'][j]))
                meta[key] = dict(rec=True, rec_lift=float(E['max_lift'][j]), k=int(E['k'][j]), round=r, row=int(j),
                                 n_succ=int(E['success'][E['tid'] == t].sum()), n=int((E['tid'] == t).sum()))
    b_cands = sorted(set(b_cands))
    for t in b_cands:
        for s in M:
            i = mpc_row(M, s, t)
            key = f'B_mpc_{t}_s{s}'
            jobs.append((key, t, M[s]['best_U'][i].astype(np.float32)))
            meta[key] = dict(rec=bool(M[s]['best_ok'][i]), rec_lift=float(M[s]['best_lift'][i]), seed=s,
                             cost=float(M[s]['best_cost'][i]))
    print(f'prescreen: {len(a_cands)} scene-A candidates, {len(b_cands)} scene-B candidates, {len(jobs)} rollouts',
          flush=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(a.workers, initializer=_init, initargs=(lo, hi)) as pool:
        for key, ok, lift, sec in pool.imap_unordered(_pre, jobs, chunksize=1):
            meta[key].update(resim=ok, resim_lift=round(lift, 4), match=ok == meta[key]['rec'])
    agree = {}
    for pre in ('A_mpc', 'A_gnr', 'B_mpc', 'B_gnr'):
        ks = [k for k in meta if k.startswith(pre + '_')]
        agree[pre] = dict(n=len(ks), match=sum(meta[k]['match'] for k in ks))
    print('prescreen agreement', json.dumps(agree), f'{time.time() - T0:.0f}s', flush=True)
    json.dump(dict(agree=agree, rollouts=meta), open(f'{out}/prescreen.json', 'w'), indent=1)

    # ---------------- pick scene B, then scene A (same DexYCB subject if possible: one archive to stream)
    def b_info(t):
        ks = [k for k in meta if k.startswith(f'B_gnr_{t}_')]
        good = [k for k in ks if meta[k]['match']]
        mk = min((k for k in meta if k.startswith(f'B_mpc_{t}_')), key=lambda k: meta[k]['cost'])
        return good, ks, mk
    b_rank = sorted(b_cands, key=lambda t: (-(len(b_info(t)[0]) > 0), -int(meta[b_info(t)[2]]['match']),
                                            -len(b_info(t)[1]), t))
    tb = b_rank[0]
    good, ks, mkb = b_info(tb)
    gkb = (good or ks)[0]
    subj_b = str(R['name'][tb]).split('/')[0]

    def a_info(t):
        ks = [k for k in meta if k.startswith(f'A_gnr_{t}_')]
        good = [k for k in ks if meta[k]['match']]
        return good, ks, f'A_mpc_{t}'
    a_rank = sorted(a_cands, key=lambda t: (-int(meta[f'A_mpc_{t}']['match'] and len(a_info(t)[0]) > 0),
                                            -int(str(R['name'][t]).split('/')[0] == subj_b),
                                            -len(a_info(t)[0]), -meta[f'A_mpc_{t}']['resim_lift'], t))
    ta = a_rank[0]
    good, ks, mka = a_info(ta)
    gka = (good or ks)[0]
    print('picked A', ta, R['name'][ta], 'B', tb, R['name'][tb], flush=True)

    # ---------------- DexYCB frames (stream the subject archives in the background)
    D = np.load(f'{REPO}/data/dexycb_proc/dexycb.npz')
    names = [str(x) for x in D['names']]
    offsets, valid, obj_t = D['offsets'], D['valid'], D['obj_t']
    tmp = os.environ.get('SLURM_TMPDIR') or os.path.join(out, 'tmp_frames')
    os.makedirs(tmp, exist_ok=True)
    scenes, tars = {}, {}
    for tag, t in (('A', ta), ('B', tb)):
        nm = str(R['name'][t])
        subj, seq = nm.split('/')
        si = int(R['si'][t])
        assert names[si] == nm, (names[si], nm)
        a0, b0 = int(offsets[si]), int(offsets[si + 1])
        t0 = int(np.where(valid[a0:b0])[0][0]) + 3
        hz = int(R['horizon'][t])
        assert hz == (b0 - a0) - t0 + 30, (hz, b0 - a0, t0)
        loc = [t0] + [min(t0 + i, b0 - a0 - 1) for i in range(1, hz + 1)]
        k = int(R['target'][t])
        z = obj_t[a0:b0, k, 2]
        lifts = [float(z[j] - z[0]) for j in loc]
        scenes[tag] = dict(tid=t, name=nm, subject=subj, seq=seq, si=si, t0_local=t0, n_frames_seq=b0 - a0,
                           horizon=hz, frames_local=loc, target_obj=int(R['obj_id'][t]),
                           target_name=OBJ[int(R['obj_id'][t])], human_max_lift=round(max(lifts), 4), lifts=lifts)
        tars.setdefault(subj, []).append(f'*{seq}/{CAM}/color_*')
    procs = {}
    for subj, pats in tars.items():
        arc = f'{REPO}/data/dexycb/archives/{subj}.tar.gz'
        procs[subj] = subprocess.Popen(['tar', '-I', 'pigz', '-xf', arc, '-C', tmp, '--wildcards'] + pats)
        print('extracting', arc, pats, flush=True)

    # ---------------- robot videos
    vjobs, cols = [], {}
    for tag, mk, gk in (('A', mka, gka), ('B', mkb, gkb)):
        t = scenes[tag]['tid']
        U_m = dict((k, u) for k, _, u in jobs if k == mk)[mk]
        U_g = dict((k, u) for k, _, u in jobs if k == gk)[gk]
        for col, u, key in (('ik', qr[t], None), ('mpc', U_m, mk), ('gnr', U_g, gk)):
            path = f'{out}/scene{tag}_{col}.mp4'
            vjobs.append((f'{tag}_{col}', t, u, path))
            cols[f'{tag}_{col}'] = dict(file=os.path.basename(path), key=key, **(meta[key] if key else {}))
    with ctx.Pool(min(a.workers, len(vjobs)), initializer=_init, initargs=(lo, hi)) as pool:
        for r in pool.imap_unordered(robot_video, vjobs):
            c = cols[r['name']]
            c.update(r)
            if c.get('key'):
                c['video_match'] = r['resim_success'] == c['rec']
            print('rendered', json.dumps({k: v for k, v in c.items() if k != 'U'}), flush=True)

    # ---------------- human videos
    for subj, p in procs.items():
        rc = p.wait()
        print('tar', subj, 'exit', rc, f'{time.time() - T0:.0f}s', flush=True)
    for tag, sc in scenes.items():
        base = glob.glob(f'{tmp}/**/{sc["seq"]}/{CAM}', recursive=True)
        assert base, f'no extracted frames for {sc["name"]}'
        files = [f'{base[0]}/color_{j:06d}.jpg' for j in sc['frames_local']]
        miss = [f for f in files if not os.path.exists(f)]
        assert not miss, miss[:3]
        path = f'{out}/scene{tag}_human.mp4'
        human_video((f'{tag}_human', files, sc['lifts'], path))
        cols[f'{tag}_human'] = dict(file=os.path.basename(path), source=f'DexYCB RGB, camera {CAM}',
                                    frames=len(files), max_lift=sc['human_max_lift'])
        print('rendered human', tag, flush=True)

    res = dict(scenes={k: {kk: vv for kk, vv in v.items() if kk != 'lifts'} for k, v in scenes.items()},
               columns=cols, prescreen_agreement=agree, picked=dict(A=dict(mpc=mka, gnr=gka), B=dict(mpc=mkb, gnr=gkb)),
               b_candidates=b_cands, n_a_candidates=len(a_cands), sec=round(time.time() - T0))
    json.dump(res, open(f'{out}/gallery.json', 'w'), indent=1)
    if tmp.startswith(out):
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    vids = sorted(glob.glob(f'{out}/scene*_*.mp4'))
    print('videos', len(vids), [(os.path.basename(v), os.path.getsize(v)) for v in vids], flush=True)
    if len(vids) != 8:
        raise SystemExit(f'expected 8 videos, got {len(vids)}')
    print('done', f'{time.time() - T0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
