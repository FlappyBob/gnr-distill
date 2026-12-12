"""Train the success critic on rollout traces (observation, predicted chunk, episode success).

python scripts/sim/train_critic.py --traces runs/critic/traces_*.npz --out runs/critic/c0
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from sparrowwam.wam.routes import SuccessCritic  # noqa: E402
from sparrowwam.wam.data import N_PTS  # noqa: E402

KP6 = [0, 4, 8, 12, 16, 20]


class TraceSet:
    def __init__(self, paths, can, dev='cuda'):
        H, P1, P2, C, Y, IDS, TGT, SI = [], [], [], [], [], [], [], []
        for p in paths:
            d = np.load(p)
            H.append(d['hist']); P1.append(d['pose_now']); P2.append(d['pose_prev'])
            K = d['chunk'].shape[2]
            pos = [list(range(K)).index(k) if K == 21 else [0, 4, 8, 12, 16, 20, 2, 5, 9, 13].index(k) if K == 10
                   else KP6.index(k) for k in KP6]
            C.append(d['chunk'][:, :, pos]); Y.append(d['success'])
            IDS.append(d['ids'][d['task']]); TGT.append(d['target'][d['task']]); SI.append(d['si'][d['task']])
        f = lambda x: torch.tensor(np.concatenate(x), device=dev)
        self.hist, self.pn, self.pp, self.chunk = f(H).float(), f(P1).float(), f(P2).float(), f(C).float()
        self.y, self.ids, self.tgt, self.si = f(Y).float(), f(IDS).long(), f(TGT).long(), np.concatenate(SI)
        self.can = torch.tensor(can[:, :N_PTS], dtype=torch.float32, device=dev)

    def __len__(self):
        return len(self.y)

    def batch(self, idx, aug=False):
        hist = self.hist[idx]; o = hist[:, -1, 0][:, None, None]
        can = self.can[self.ids[idx]]
        pn = torch.einsum('boij,bopj->bopi', self.pn[idx][..., :3, :3], can) + self.pn[idx][..., :3, 3][:, :, None]
        pp = torch.einsum('boij,bopj->bopi', self.pp[idx][..., :3, :3], can) + self.pp[idx][..., :3, 3][:, :, None]
        tgt = torch.zeros_like(self.ids[idx], dtype=torch.bool); tgt[torch.arange(len(idx)), self.tgt[idx]] = True
        b = dict(hist=hist - o, pts_now=pn - o, pts_prev=pp - o, obj_mask=self.ids[idx] > 0, target=tgt,
                 cat=self.ids[idx])
        ch = self.chunk[idx] - o
        if aug:   # rotation about z around the wrist (same augmentation as the policies)
            a = torch.rand(len(idx), device=hist.device) * 2 * np.pi
            c, s = a.cos(), a.sin(); z = torch.zeros_like(a); one = torch.ones_like(a)
            Rz = torch.stack([c, -s, z, s, c, z, z, z, one], -1).view(-1, 3, 3)
            rot = lambda x: torch.einsum('bij,b...j->b...i', Rz, x)
            b['hist'], b['pts_now'], b['pts_prev'], ch = rot(b['hist']), rot(b['pts_now']), rot(b['pts_prev']), rot(ch)
        return b, ch, self.y[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paths = sorted(sum([glob.glob(p) for p in a.traces], []))
    can = np.load('data/dexycb_proc/dexycb.npz')['can_pts']
    ds = TraceSet(paths, can)
    scenes = np.unique(ds.si); rng = np.random.default_rng(0); rng.shuffle(scenes)
    val_scenes = set(scenes[:max(1, len(scenes) // 7)])
    is_val = np.array([s in val_scenes for s in ds.si])
    tr_idx = torch.tensor(np.where(~is_val)[0], device='cuda'); va_idx = torch.tensor(np.where(is_val)[0], device='cuda')
    pos = ds.y[tr_idx].mean().item()
    print(f'{len(ds)} samples from {len(paths)} files, {len(scenes)} scenes; positives {pos:.3f}; val {len(va_idx)}')
    model = SuccessCritic().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    pw = torch.tensor((1 - pos) / max(pos, 1e-3), device='cuda')
    best, log = 0, []
    for step in range(1, a.steps + 1):
        model.train()
        idx = tr_idx[torch.randint(len(tr_idx), (a.bs,), device='cuda')]
        b, ch, y = ds.batch(idx, aug=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(model(b, ch).float(), y, pos_weight=pw)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            model.eval(); S, Yv = [], []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for i in range(0, len(va_idx), 1024):
                    b, ch, y = ds.batch(va_idx[i:i + 1024]); S.append(model(b, ch).float()); Yv.append(y)
            S, Yv = torch.cat(S).cpu().numpy(), torch.cat(Yv).cpu().numpy()
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(Yv, S) if 0 < Yv.mean() < 1 else float('nan')
            log.append(dict(step=step, loss=loss.item(), val_auc=auc)); print(log[-1], flush=True)
            if auc > best:
                best = auc
                torch.save(dict(model=model.state_dict()), os.path.join(a.out, 'critic.pt'))
    json.dump(dict(log=log, best_auc=best, n=len(ds), positives=pos), open(os.path.join(a.out, 'log.json'), 'w'))


if __name__ == '__main__':
    main()
