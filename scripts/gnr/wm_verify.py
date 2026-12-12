"""Zero-shot verifier from route E's learned dynamics: roll the SuperMimic world model (s, cmd) -> s' (trained on
millions of PPO-tracker transitions, never on GNR proposals) forward under each proposal's open-loop commands from the
scene's settled initial state, score = predicted lift over the last 15 frames, rank proposals within each scene.

Initial states come from a small SimPool reset (4 workers x 2 slots, no stepping). Output: same ranking metrics as verifier.py.

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl capped -m 16G python scripts/gnr/wm_verify.py \
    --eval runs/gnr/fly/v0_val64.npz --out runs/gnr/ver/sm_wm_val.json
"""
import argparse
import json

import numpy as np
import torch

from common import C, REFS, lib, pass_at
from sparrowwam.tracker import simpool
from verifier import auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wm', default='runs/E_sm/v3/best.pt')
    ap.add_argument('--eval', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dev = 'cuda'
    R, refs, split, lo, hi = lib.setup(dev, REFS)
    ck = torch.load(a.wm, map_location=dev)
    wa = ck['args']
    wm = C.WorldModel(tuple(wa['wm_hidden']), wa['n_ens'], wa['wm_mode']).to(dev)
    wm.load_state_dict(ck['wm']); wm.eval()
    Z = np.load(a.eval)
    tid, U, ok = Z['tid'], torch.as_tensor(Z['U'], device=dev), Z['success']
    scenes = np.unique(tid)
    pool = simpool.SimPool(REFS, 4, 2, 2)                  # 8 slots: at most ~3 built scenes per worker
    S0, Z0 = {}, {}
    for i in range(0, len(scenes), pool.N):
        sc = scenes[i:i + pool.N]
        resets = np.full(pool.N, -2); resets[:len(sc)] = sc
        s, z0 = pool.step(np.zeros((pool.N, C.NQ)), resets)
        for j, t in enumerate(sc):
            S0[t], Z0[t] = s[j], z0[j]
    pool.close()
    s = torch.as_tensor(np.stack([S0[t] for t in tid]), device=dev)
    z0 = torch.as_tensor(np.array([Z0[t] for t in tid]), device=dev)
    tid_t = torch.as_tensor(tid, device=dev)
    hz = refs.horizon[tid_t]
    lift = torch.zeros(len(tid), int(hz.max()), device=dev)
    with torch.no_grad():
        for t in range(int(hz.max())):
            cmd = torch.clamp(U[:, t], lo, hi)
            s1 = wm.step(s, cmd, refs, tid_t)
            alive = (t < hz)
            s = torch.where(alive[:, None], s1, s)
            lift[:, t] = s[:, C.SL['op']][:, 2] - z0
    idx = (hz[:, None] - 15 + torch.arange(15, device=dev)[None]).clamp_min(0)
    sc = torch.gather(lift, 1, idx).min(1).values.cpu().numpy()
    pred_ok = sc > 0.10
    rng = np.random.default_rng(0)
    r = dict(auc=auc(sc, ok), pred_acc=float((pred_ok == ok).mean()), pred_pos_rate=float(pred_ok.mean()),
             sample_sr=float(ok.mean()))
    for k in (1, 2, 4, 8, 16):
        top = []
        for t in scenes:
            ii = np.where(tid == t)[0]
            o = ii[np.argsort(-sc[ii] + 1e-9 * rng.standard_normal(len(ii)))]
            top.append(ok[o[:k]].any())
        r[f'top{k}'] = float(np.mean(top))
    c = [ok[tid == t].sum() for t in scenes]; n = [(tid == t).sum() for t in scenes]
    r['random'] = {k: pass_at(c, n, k) for k in (1, 2, 4, 8, 16)}
    r['oracle'] = float(np.mean(np.array(c) > 0))
    json.dump(r, open(a.out, 'w'), indent=1)
    print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
