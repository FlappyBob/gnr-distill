"""Filmstrips of one scene: IK reference replay vs GNR samples (open loop), rendered with the project's two-view camera.

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl python scripts/gnr/render_gnr.py \
    --ckpt runs/gnr/v0/ema_5000.pt --scene 412 --out runs/reports/figs/gnr_film_412.png
"""
import argparse
import os

import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import GNR, load_scenes, q_ref_pad  # noqa: E402
from sparrowwam.sim import env as E  # noqa: E402
from sparrowwam.tracker import refs as RF, simpool  # noqa: E402


def play(R, tid, U, render):
    objs, k = RF.task_objects(R, tid)
    ep = E.Episode(objs, k, render=(320, 240) if render else None, **simpool.PHYS)
    ep.reset(R['q0'][tid], settle=0.3)
    for t in range(int(R['horizon'][tid])):
        ep.step(np.clip(U[t], -10, 10))
    ok, lift = ep.success()
    frames = ep.frames
    ep.close()
    return ok, lift, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--scene', type=int, required=True)
    ap.add_argument('--S', type=int, default=16)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev)
    R, cond, _ = load_scenes(ck['stats'])
    qr = q_ref_pad(R)
    m = GNR().to(dev); m.load_state_dict(ck['model']); m.eval()
    g = lambda x: torch.as_tensor(x, device=dev)
    t = g(np.full(a.S, a.scene))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    x = m.sample(g(cond['seq'])[t], g(cond['pts'])[t], g(cond['pm'])[t], 10, gen).float()
    U = (x * g(ck['sd']) + g(ck['mu']) + g(qr)[t]).cpu().numpy()
    res = [play(R, a.scene, U[i], False)[:2] for i in range(a.S)]
    print('samples', [(bool(o), round(l, 3)) for o, l in res])
    good = [i for i, (o, _) in enumerate(res) if o]
    bad = [i for i, (o, _) in enumerate(res) if not o]
    rows = [('IK reference (open loop)', qr[a.scene])]
    if good:
        rows.append((f'GNR sample #{good[0]} (success)', U[good[0]]))
    if bad:
        rows.append((f'GNR sample #{bad[0]} (failure)', U[bad[0]]))
    T = int(R['horizon'][a.scene])
    pick = np.linspace(0, T - 1, 6).astype(int)
    fig, axs = plt.subplots(len(rows), len(pick), figsize=(2.1 * len(pick), 1.75 * len(rows)))
    for i, (name, u) in enumerate(rows):
        ok, lift, frames = play(R, a.scene, u, True)
        for j, f in enumerate(pick):
            ax = axs[i, j]
            img = frames[f + 1]
            ax.imshow(img[:, img.shape[1] // 2:]); ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f'{name}\n{"lifted" if ok else "failed"}, max {lift * 100:.0f} cm', fontsize=7)
            if i == 0:
                ax.set_title(f'step {f}', fontsize=7)
        imageio.mimsave(a.out.replace('.png', f'_{i}.mp4'), frames, fps=30)
    fig.tight_layout(); fig.savefig(a.out, dpi=150)
    print('saved', a.out, 'successes', len(good), '/', a.S)


if __name__ == '__main__':
    main()
