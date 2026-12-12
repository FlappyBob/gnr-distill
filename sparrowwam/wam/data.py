"""Shared DexYCB windows, trivial baselines and metrics for the three baseline routes (A / B / C).

A window at frame t: K history frames (t-K+1..t) and H future frames (t+1..t+H), 30 fps.
Everything is mirrored to a right hand (x -> -x for left-hand sequences) and translated so the wrist at t is
the origin (table frame orientation, z up). The task signal is a per-object "target" flag (the grasped object)
instead of language.
"""
import numpy as np
import torch

K_HIST, HORIZON = 4, 16
N_OBJ, N_PTS = 6, 128
KP6 = [0, 4, 8, 12, 16, 20]                      # wrist + 5 fingertips (Dexterous Point Policy, shared metric)
KP10 = [0, 4, 8, 12, 16, 20, 2, 5, 9, 13]        # PointWAM-style 10 keypoints: + thumb MCP and 3 knuckles
SPLITS = dict(train=range(1, 8), val=[8], test=[9, 10], train2=[1, 2],   # train2: low-data ablation
              train_fly=list(range(1, 8)) + list(range(100, 1000)),   # DexYCB train + simulator rollouts (subject >= 100)
              fly_only=list(range(100, 1000)))


class DexYCBWindows:
    def __init__(self, path, split, device='cuda', k_hist=K_HIST, horizon=HORIZON, n_pts=N_PTS, stride=1,
                 augment=False):
        d = np.load(path)
        self.dev, self.K, self.H, self.augment = device, k_hist, horizon, augment
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
        self.can = t(d['can_pts'][:, :n_pts])                     # (22, P, 3) first P FPS points
        self.joints, self.obj_R, self.obj_t = t(d['joints']), t(d['obj_R']), t(d['obj_t'])
        self.obj_ids, self.grasp = t(d['obj_ids'], torch.long), t(d['grasp'], torch.long)
        self.side = t(d['side'], torch.long)
        self.succ = t(d['subject'] >= 100, torch.long)          # 1 = simulator-verified success, 0 = human data
        valid, off, subj = d['valid'], d['offsets'], d['subject']
        keep = set(SPLITS[split])
        g, s = [], []
        for i in range(len(off) - 1):
            if subj[i] not in keep:
                continue
            for f in range(off[i] + k_hist - 1, off[i + 1] - horizon, stride):
                if valid[f - k_hist + 1:f + horizon + 1].all():
                    g.append(f); s.append(i)
        self.g, self.s = t(g, torch.long), t(s, torch.long)
        self.n_seq = len(set(s))

    def __len__(self):
        return len(self.g)

    def batch(self, idx):
        g, s = self.g[idx], self.s[idx]
        B, K, H = len(idx), self.K, self.H
        fr = g[:, None] + torch.arange(-K + 1, H + 1, device=self.dev)        # (B, K+H)
        J = self.joints[fr]                                                    # (B, K+H, 21, 3)
        R, T = self.obj_R[fr], self.obj_t[fr]                                  # (B, K+H, 6, 3, 3/1)
        ids = self.obj_ids[s]                                                  # (B, 6)
        P = torch.einsum('bfoij,bopj->bfopi', R, self.can[ids]) + T[:, :, :, None]   # (B, K+H, 6, P, 3)
        mir = torch.ones(B, 1, 1, 3, device=self.dev)
        mir[self.side[s] == 1, ..., 0] = -1
        J = J * mir
        P = P * mir[:, :, None]
        o = J[:, K - 1, 0][:, None, None]                                      # wrist at t
        J = J - o
        P = P - o[:, :, None]
        omask = ids > 0
        target = torch.zeros_like(omask)
        target[torch.arange(B), self.grasp[s]] = True
        # target-object pose relative to time t (for FlowHOI-style object channels): translation + rot6d
        ti = self.grasp[s]
        Rt = R[torch.arange(B), :, ti]                                         # (B, K+H, 3, 3)
        Tt = T[torch.arange(B), :, ti] * mir[:, 0] - o[:, 0]                   # mirrored, wrist-centred
        Mm = torch.diag_embed(mir[:, 0, 0])                                     # (B, 3, 3)
        Rt = Mm[:, None] @ Rt @ Mm[:, None]                                     # mirror conjugation keeps det = +1
        if self.augment:   # random rotation about the gravity axis, around the wrist at t
            a = torch.rand(B, device=self.dev) * 2 * np.pi
            c, s_ = a.cos(), a.sin()
            z, o_ = torch.zeros_like(a), torch.ones_like(a)
            Rz = torch.stack([c, -s_, z, s_, c, z, z, z, o_], -1).view(B, 3, 3)
            J = torch.einsum('bij,bfkj->bfki', Rz, J)
            P = torch.einsum('bij,bfopj->bfopi', Rz, P)
            Tt = torch.einsum('bij,bfj->bfi', Rz, Tt)
            Rt = Rz[:, None] @ Rt
        Rrel = Rt[:, K:] @ Rt[:, K - 1:K].transpose(-1, -2)                     # rotation since t
        return dict(hist=J[:, :K], fut=J[:, K:], pts_now=P[:, K - 1], pts_prev=P[:, 0], pts_fut=P[:, K:],
                    obj_mask=omask, target=target, cat=ids,
                    tobj_fut=torch.cat([Tt[:, K:] - Tt[:, K - 1:K], Rrel[..., :2, :].flatten(-2)], -1),
                    tobj_now=Tt[:, K - 1], tidx=ti,
                    tobj_Rfut=Rt[:, K:], tobj_Tfut=Tt[:, K:], mirror=mir[:, 0, 0], tcat=ids[torch.arange(B), ti],
                    succ=self.succ[s])

    def loader(self, bs, shuffle=True, seed=0):
        gen = torch.Generator(device='cpu').manual_seed(seed)
        n = len(self)
        while True:
            perm = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
            for i in range(0, n - (bs if shuffle else 0) + (0 if shuffle else bs), bs):
                idx = perm[i:i + bs].to(self.dev)
                if len(idx):
                    yield self.batch(idx)
            if not shuffle:
                return


def scene_points(b):
    """Flattened scene cloud (B, 6*P, 7): xyz_t, motion since t-K+1, target flag. Pad objects masked."""
    B, O, P, _ = b['pts_now'].shape
    feat = torch.cat([b['pts_now'], b['pts_now'] - b['pts_prev'],
                      b['target'][:, :, None, None].expand(B, O, P, 1).float()], -1)
    mask = b['obj_mask'][:, :, None].expand(B, O, P)
    return feat.reshape(B, O * P, 7), mask.reshape(B, O * P)


# ---------- trivial baselines and metrics ----------

def baseline_static(b):
    return b['hist'][:, -1:].expand(-1, b['fut'].shape[1], -1, -1)


def baseline_const_vel(b):
    v = b['hist'][:, -1] - b['hist'][:, -2]
    h = torch.arange(1, b['fut'].shape[1] + 1, device=v.device, dtype=v.dtype)
    return b['hist'][:, -1:] + h[None, :, None, None] * v[:, None]


def kp_errors(pred6, gt6):
    """pred/gt (B, H, 6, 3) metres -> per-sample ADE, FDE (cm) and per-step error (B, H)."""
    e = (pred6 - gt6).norm(dim=-1).mean(-1) * 100
    return e.mean(1), e[:, -1], e


def world_errors(pred_disp, b):
    """pred_disp (B, H, 6, P, 3) future displacement of every scene point vs ground truth (cm).
    Returns error on target-object points and on all real points, per sample."""
    gt = b['pts_fut'] - b['pts_now'][:, None]
    e = (pred_disp - gt).norm(dim=-1).mean(1) * 100                      # (B, 6, P)
    m = b['obj_mask'][:, :, None].expand_as(e).float()
    tm = b['target'][:, :, None].expand_as(e).float()
    return (e * tm).sum((1, 2)) / tm.sum((1, 2)), (e * m).sum((1, 2)) / m.sum((1, 2))


@torch.no_grad()
def evaluate(predict_fn, ds, bs=512, world_fn=None, max_batches=None):
    """predict_fn(batch) -> (B, H, 21, 3) joints or (B, H, 6, 3) KP6. Returns dict of mean metrics."""
    ade, fde, steps, wt, wa = [], [], [], [], []
    for i, b in enumerate(ds.loader(bs, shuffle=False)):
        if max_batches and i >= max_batches:
            break
        p = predict_fn(b)
        p6 = p[:, :, KP6] if p.shape[2] == 21 else p[:, :, :6]                 # KP10[:6] == KP6
        a, f, e = kp_errors(p6, b['fut'][:, :, KP6])
        ade.append(a); fde.append(f); steps.append(e)
        if world_fn is not None:
            t_, a_ = world_errors(world_fn(b), b)
            wt.append(t_); wa.append(a_)
    out = dict(ade_cm=torch.cat(ade).mean().item(), fde_cm=torch.cat(fde).mean().item(),
               per_step_cm=torch.cat(steps).mean(0).tolist(), n=int(torch.cat(ade).numel()))
    if wt:
        out.update(world_target_cm=torch.cat(wt).mean().item(), world_all_cm=torch.cat(wa).mean().item())
    return out
