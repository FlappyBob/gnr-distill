"""Learned verifiers for GNR proposals: which of N sampled command sequences will succeed, without simulating them.

Trained on labelled GNR proposals of the training scenes (collect.py files: commands U, success, object positions OP).
Input = the proposal's normalised residual + the per-frame condition (reference, recorded object trajectory) + the
scene points (FiLM). Heads:
  --head cls    success logit only (a value-style verifier)
  --head wm     world model: per-frame target-object offset from its recorded trajectory; score = predicted lift
                over the last 15 frames (no success label used)
  --head both   both losses; score = success logit
Evaluation (--eval files): per scene, rank its proposals by score and simulate only the top k: success@k for
k = 1, 2, 4, 8 against random choice (pass@k) and the oracle (any proposal succeeds); AUC; object-offset error.

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 python scripts/gnr/verifier.py --head wm \
    --train runs/gnr/fly/r1_train.npz --eval runs/gnr/fly/v0_val64.npz --out runs/gnr/ver/wm
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import C, TP, PointEnc, UNet1d, load_scenes, pass_at, q_ref_pad


class Verifier(nn.Module):
    def __init__(self, c_in=C.NQ + 37, d_pts=128, widths=(64, 128, 256), feat=64):
        super().__init__()
        self.pts = PointEnc(d_pts)
        self.net = UNet1d(c_in, feat, d_pts, widths)
        self.wm = nn.Conv1d(feat, 3, 1)
        self.cls = nn.Sequential(nn.Linear(2 * feat, 128), nn.Mish(), nn.Linear(128, 1))

    def forward(self, x, seq, pts, pm, valid):
        h = self.net(torch.cat([x, seq], -1).transpose(1, 2), self.pts(pts, pm))           # (B,feat,TP)
        off = self.wm(h).transpose(1, 2)                                                    # (B,TP,3)
        v = valid[:, None]
        mean = (h * v).sum(-1) / v.sum(-1)
        last = (valid.sum(-1).long() - 1).clamp_min(0)
        hl = h[torch.arange(len(h)), :, last]
        return off, self.cls(torch.cat([mean, hl], -1))[:, 0]


def lift_score(off_n, osd, omu, oref, valid, hz):
    """Predicted lift of the last 15 valid frames (min over them), from normalised offsets."""
    p = off_n * osd + omu + oref                                       # predicted object positions (B,TP,3)
    z = p[..., 2] - p[:, :1, 2]
    idx = (hz[:, None] - 15 + torch.arange(15, device=p.device)[None]).clamp(0, TP - 1)
    return torch.gather(z, 1, idx).min(1).values


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--head', default='both', choices=['cls', 'wm', 'both'])
    ap.add_argument('--train', required=True)
    ap.add_argument('--eval', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ckpt', default='', help='evaluate this verifier instead of training')
    ap.add_argument('--rank', type=float, default=0.0, help='weight of a within-scene listwise ranking loss')
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--holdout', type=float, default=0.1, help='fraction of training sequences held out for '
                    'early stopping (top-1 within scene)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = 'cuda'
    R, cond, stats = load_scenes()
    qr = q_ref_pad(R)
    T = R['q_ref'].shape[1]
    g = lambda x: torch.as_tensor(np.asarray(x), device=dev)
    seq, pts, pm, valid = g(cond['seq']), g(cond['pts']), g(cond['pm']), g(cond['valid'])
    oref = np.concatenate([R['obj_ref'][:, :, :3, 3], np.repeat(R['obj_ref'][:, -1:, :3, 3], TP - T, 1)], 1)
    OREF, HZ = g(oref.astype(np.float32)), g(R['horizon'])

    def rows(files):
        Z = [np.load(f) for f in files.split(',')]
        tid = np.concatenate([z['tid'] for z in Z]); U = np.concatenate([z['U'] for z in Z])
        ok = np.concatenate([z['success'] for z in Z])
        OP = np.concatenate([z['OP'].astype(np.float32) for z in Z])
        OP = np.concatenate([OP, np.repeat(OP[:, -1:], TP - T, 1)], 1)
        off = np.nan_to_num(OP - oref[tid])
        return tid, U - qr[tid], ok, off

    if a.ckpt:
        ck = torch.load(a.ckpt, map_location=dev)
        st = ck['norm']
    else:
        tid, D, ok, off = rows(a.train)
        v = cond['valid'][tid].astype(bool)
        st = dict(mu=D[v].mean(0), sd=D[v].std(0) + 1e-4, omu=off[v].mean(0), osd=off[v].std(0) + 1e-4)
    nD = lambda D, tid: np.where(cond['valid'][tid][..., None] > 0, (D - st['mu']) / st['sd'], 0).astype(np.float32)
    nO = lambda O, tid: np.where(cond['valid'][tid][..., None] > 0, (O - st['omu']) / st['osd'], 0).astype(np.float32)
    OSD, OMU = g(st['osd'].astype(np.float32)), g(st['omu'].astype(np.float32))
    m = Verifier().to(dev)

    def fwd(x, t):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            off, lg = m(x, seq[t], pts[t], pm[t], valid[t])
        off, lg = off.float(), lg.float()
        score = lift_score(off, OSD, OMU, OREF[t], valid[t], HZ[t]) if a.head == 'wm' else lg
        return off, lg, score

    if a.ckpt:
        m.load_state_dict(ck['model'])
    else:
        si = np.unique(R['si'][tid])
        ho_si = np.random.default_rng(a.seed).choice(si, int(round(a.holdout * len(si))), replace=False)
        ho = np.isin(R['si'][tid], ho_si)
        HX, HTID, hok = g(nD(D[ho], tid[ho])), tid[ho], ok[ho]
        tid, D, ok, off = tid[~ho], D[~ho], ok[~ho], off[~ho]
        X, TID, Y, O = g(nD(D, tid)), g(tid), g(ok.astype(np.float32)), g(nO(off, tid))
        print(f'train rows {len(tid)} success {ok.mean():.3f} scenes {len(np.unique(tid))}; holdout rows {ho.sum()}',
              flush=True)
        # groups for the ranking loss: scenes with both outcomes among their proposals
        mixed = [np.where(tid == t)[0] for t in np.unique(tid)]
        mixed = [r for r in mixed if 0 < ok[r].sum() < len(r)]
        G = max(len(r) for r in mixed) if mixed else 1
        GI = torch.full((len(mixed), G), -1, dtype=torch.long, device=dev)
        for i, r in enumerate(mixed):
            GI[i, :len(r)] = g(r)

        def holdout_top1():
            m.eval(); sc = []
            with torch.no_grad():
                for i in range(0, len(HTID), 1024):
                    sc.append(fwd(HX[i:i + 1024], g(HTID[i:i + 1024]))[2].cpu().numpy())
            m.train(); sc = np.concatenate(sc)
            t1 = [hok[np.where(HTID == t)[0][np.argmax(sc[HTID == t])]] for t in np.unique(HTID)]
            return float(np.mean(t1)), auc(sc, hok)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        t0, hist, run_l, best = time.time(), [], [], -1.0
        for step in range(1, a.steps + 1):
            idx = torch.randint(0, len(TID), (a.bs,), device=dev)
            t = TID[idx]
            off_p, lg, _ = fwd(X[idx], t)
            w = valid[t][..., None]
            l_wm = (((off_p - O[idx]) ** 2) * w).sum() / (w.sum() * 3)
            l_cls = F.binary_cross_entropy_with_logits(lg, Y[idx])
            loss = {'cls': l_cls, 'wm': l_wm, 'both': l_cls + l_wm}[a.head]
            if a.rank and len(mixed):
                gi = GI[torch.randint(0, len(GI), (max(1, a.bs // G),), device=dev)]          # (g,G)
                gm = gi >= 0
                ii = gi.clamp_min(0)
                _, lg_r, sc_r = fwd(X[ii.flatten()], TID[ii.flatten()])
                sc_r = sc_r.view(gi.shape).masked_fill(~gm, -1e4)
                y = Y[ii] * gm
                l_rank = -(torch.logsumexp(sc_r.masked_fill(y < 0.5, -1e4), 1) - torch.logsumexp(sc_r, 1)).mean()
                loss = loss + a.rank * l_rank
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            run_l.append([l_cls.item(), l_wm.item()])
            if step % 500 == 0:
                h1, hauc = holdout_top1()
                rec = dict(step=step, cls=float(np.mean([r[0] for r in run_l])),
                           wm=float(np.mean([r[1] for r in run_l])), ho_top1=h1, ho_auc=hauc,
                           min=round((time.time() - t0) / 60, 1))
                run_l = []; hist.append(rec); print(json.dumps(rec), flush=True)
                if h1 + 0.1 * hauc >= best:
                    best = h1 + 0.1 * hauc
                    torch.save(dict(model=m.state_dict(), norm=st, args=vars(a), step=step),
                               os.path.join(a.out, 'verifier.pt'))
        m.load_state_dict(torch.load(os.path.join(a.out, 'verifier.pt'))['model'])
        m.eval()
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
    if not a.eval:
        return
    res = {}
    for f in a.eval.split(','):
        etid, eD, eok, eoff = rows(f)
        sc, err = [], []
        with torch.no_grad():
            for i in range(0, len(etid), 1024):
                t = g(etid[i:i + 1024])
                off_p, lg, s_ = fwd(g(nD(eD[i:i + 1024], etid[i:i + 1024])), t)
                sc.append(s_.cpu().numpy())
                pe = (off_p * OSD + OMU - g(eoff[i:i + 1024])).norm(dim=-1)
                w = valid[t]
                err.append(((pe * w).sum(1) / w.sum(1)).cpu().numpy())
        sc, err = np.concatenate(sc), np.concatenate(err)
        rng = np.random.default_rng(0)
        r = dict(auc=auc(sc, eok), obj_err_cm=float(err.mean() * 100), sample_sr=float(eok.mean()))
        scenes = np.unique(etid)
        Ks = (1, 2, 4, 8, 16)
        for k in Ks:
            top, rnd = [], []
            for s in scenes:
                ii = np.where(etid == s)[0]
                o = ii[np.argsort(-sc[ii] + 1e-9 * rng.standard_normal(len(ii)))]
                top.append(eok[o[:k]].any())
            r[f'top{k}'] = float(np.mean(top))
        c = [eok[etid == s].sum() for s in scenes]; n = [(etid == s).sum() for s in scenes]
        r['random'] = {k: pass_at(c, n, k) for k in Ks}
        r['oracle'] = float(np.mean(np.array(c) > 0))
        r['per_scene_top1'] = [bool(eok[np.where(etid == s)[0][np.argmax(sc[etid == s])]]) for s in scenes]
        res[f] = r
        print(json.dumps({k: v for k, v in r.items() if k != 'per_scene_top1'}), flush=True)
    json.dump(res, open(os.path.join(a.out, 'eval.json' if not a.ckpt else 'eval_' + os.path.basename(
        a.eval.split(',')[0]).replace('.npz', '.json')), 'w'), indent=1)


if __name__ == '__main__':
    main()
