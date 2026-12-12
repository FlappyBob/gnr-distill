"""Full-rollout videos for the GNR report. Per test scene, three open-loop executions side by side, each with the fixed
wide camera (top) and the object-following close-up (bottom):
  IK reference | PPO tracker (seed generator: its closed-loop commands, replayed; replay = closed loop in 100% of test
  scenes, runs/gnr/base/replay_test) | GNR: first successful sample (max-lift sample if none of --S succeeds).
Commands are clamped to the joint limits exactly as common.run does.

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl python scripts/gnr/render_videos.py \
    --ckpt runs/gnr/v0/ema_5000.pt --scenes 404 415 ... --out runs/gnr/videos
  -> <out>/scene_<tid>.mp4 and <out>/videos.json
"""
import argparse
import json
import os
import sys
import time

import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GNR, REFS, lib, load_scenes, q_ref_pad  # noqa: E402
from sparrowwam.sim import env as E  # noqa: E402
from sparrowwam.sim.scene import YCB  # noqa: E402
from sparrowwam.tracker import refs as RF, simpool  # noqa: E402

O = '/scratch/sy3535/code/SparrowWAM_E/runs/gnr'
W, H = 480, 360                      # per view
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def play(R, tid, U, lo, hi, render):
    objs, k = RF.task_objects(R, tid)
    ep = E.Episode(objs, k, render=(W, H) if render else None, **simpool.PHYS)
    ep.reset(R['q0'][tid], settle=0.3)
    for t in range(int(R['horizon'][tid])):
        ep.step(np.clip(U[t], lo, hi))
    ok, lift = ep.success()
    heights = np.array(ep.heights)
    frames = list(ep.frames) if render else None
    ep.close()
    return ok, lift, heights, frames


def label(img, text, xy, size, fill):
    d = ImageDraw.Draw(img)
    d.text(xy, text, font=ImageFont.truetype(FONT, size), fill=fill)


def compose(cols, title, fps):
    """cols: list of (header, frames, heights, ok, lift). Returns the video frames (np arrays)."""
    T = max(len(c[1]) for c in cols)
    hold = int(1.5 * fps)
    top, head, foot = 34, 30, 30
    out = []
    for i in range(T + hold):
        canvas = Image.new('RGB', (W * len(cols), top + head + 2 * H + foot), (24, 24, 24))
        label(canvas, title, (10, 7), 18, (235, 235, 235))
        for j, (hdr, frames, hts, ok, lift) in enumerate(cols):
            f = frames[min(i, len(frames) - 1)]
            canvas.paste(Image.fromarray(np.concatenate([f[:, :W], f[:, W:]], 0)), (j * W, top + head))
            label(canvas, hdr, (j * W + 10, top + 5), 16, (235, 235, 235))
            s = min(i, len(frames) - 1)
            if i < len(frames) - 1:
                h = hts[max(s - 1, 0)] if len(hts) else 0.0
                txt, col = f't = {s / E.CTRL_HZ:4.2f} s   object {h * 100:+5.1f} cm', (235, 235, 235)
            else:
                txt = f'LIFTED and held (max {lift * 100:.0f} cm)' if ok else f'FAILED (max lift {lift * 100:.0f} cm)'
                col = (90, 220, 110) if ok else (240, 90, 80)
            label(canvas, txt, (j * W + 10, top + head + 2 * H + 5), 16, col)
            if j:
                ImageDraw.Draw(canvas).line([(j * W, top), (j * W, canvas.height)], fill=(24, 24, 24), width=3)
        out.append(np.asarray(canvas))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=f'{O}/v0/ema_5000.pt')
    ap.add_argument('--scenes', type=int, nargs='+', required=True)
    ap.add_argument('--S', type=int, default=256, help='GNR samples tried per scene (stop at the first success)')
    ap.add_argument('--fps', type=int, default=15, help='playback fps; control runs at 30 Hz, so 15 = half speed')
    ap.add_argument('--out', default=f'{O}/videos')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev)
    R, cond, _ = load_scenes(ck['stats'])
    _, _, _, lo, hi = lib.setup(dev, REFS)
    lo, hi = lo.cpu().numpy(), hi.cpu().numpy()
    qr = q_ref_pad(R)
    Sd = np.load(f'{O}/seed/seed.npz')
    ev = np.load(f'{O}/best_test_S256/eval.npz')
    m = GNR().to(dev); m.load_state_dict(ck['model']); m.eval()
    g = lambda x: torch.as_tensor(x, device=dev)
    rec = json.load(open(os.path.join(a.out, 'videos.json'))) if os.path.exists(os.path.join(a.out, 'videos.json')) else {}
    for tid in a.scenes:
        t0 = time.time()
        gen = torch.Generator(device=dev).manual_seed(int(tid))
        t = g(np.full(a.S, tid))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x = m.sample(g(cond['seq'])[t], g(cond['pts'])[t], g(cond['pm'])[t], 10, gen).float()
        U = (x * g(ck['sd']) + g(ck['mu']) + g(qr)[t]).cpu().numpy()
        best, tried, n_ok = (-1.0, -1), 0, 0
        pick = None
        for i in range(a.S):
            ok, lift, _, _ = play(R, tid, U[i], lo, hi, False)
            tried += 1
            if ok:
                pick, n_ok = i, 1
                break
            best = max(best, (lift, i))
        if pick is None:
            pick = best[1]
        ppo = Sd['cmd'][(Sd['tid'] == tid) & (Sd['kind'] == 0)][0]
        ppo_rec = bool(Sd['success'][(Sd['tid'] == tid) & (Sd['kind'] == 0)][0])
        cols = []
        for hdr, u in (('IK reference (open loop)', qr[tid]),
                       ('PPO tracker = seed generator (closed loop)', ppo),
                       (f'GNR sample #{pick + 1} of {tried} tried (open loop)', U[pick])):
            ok, lift, hts, frames = play(R, tid, u, lo, hi, True)
            cols.append((hdr, frames, hts, ok, lift))
        name = YCB[int(R['obj_id'][tid])][4:].replace('_', ' ')
        g256 = int(ev['success'][ev['tid'] == tid].sum())
        title = (f'DexYCB test scene {tid}: lift the {name}   |   GNR S=256 eval: {g256}/256 samples succeed   |   '
                 f'played at {a.fps / E.CTRL_HZ:.1f}x speed')
        vid = compose(cols, title, a.fps)
        path = os.path.join(a.out, f'scene_{tid}.mp4')
        imageio.mimsave(path, vid, fps=a.fps, quality=8, macro_block_size=8)
        rec[str(tid)] = dict(object=name, ik=bool(cols[0][3]), ppo=bool(cols[1][3]), ppo_recorded=ppo_rec,
                             gnr=bool(cols[2][3]), gnr_pick=pick, gnr_tried=tried, gnr_s256=g256,
                             lifts=[round(c[4], 3) for c in cols], sec=round(time.time() - t0))
        json.dump(rec, open(os.path.join(a.out, 'videos.json'), 'w'), indent=1)
        print(json.dumps({tid: rec[str(tid)]}), flush=True)


if __name__ == '__main__':
    main()
