"""Small re-implementations of three baseline families, sized for DexYCB (no language anywhere).

A  DPPPolicy   Dexterous Point Policy style: GPT-like autoregressive transformer over future hand keypoints
               (wrist + 5 tips), per-object PointNet tokens + category embedding (replaces the sentence
               embedding), teacher forcing, L1.
B  FlowHOILite FlowHOI style: conditional flow matching over the future trajectory of 21 hand joints plus the
               target object's pose change; transformer denoiser, 50 Euler steps.
C  PointWAMLite PointWAM style: scene point patches + hand keypoint tokens -> transformer -> world head (future
               displacement of every scene point) and hand head (10 keypoints).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import KP6, KP10, scene_points


def mlp(*dims, act=nn.GELU, last_act=False):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


class PointNet(nn.Module):
    """Per-object PointNet: (B, O, P, C) -> (B, O, D) by shared MLP + max pool."""

    def __init__(self, c_in, d):
        super().__init__()
        self.f = mlp(c_in, 64, 128, d)

    def forward(self, x):
        return self.f(x).max(dim=-2).values


def object_inputs(b):
    """(B, O, P, 7): xyz_t, motion since t-K+1, target flag."""
    B, O, P, _ = b['pts_now'].shape
    return torch.cat([b['pts_now'], b['pts_now'] - b['pts_prev'],
                      b['target'][:, :, None, None].expand(B, O, P, 1).float()], -1)


class Encoder(nn.Module):
    def __init__(self, d, layers, heads):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True,
                                           activation='gelu')
        self.t = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask=None, pad=None):
        return self.norm(self.t(x, mask=mask, src_key_padding_mask=pad))


# ------------------------------------------------------------------ Route A

class DPPPolicy(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, k_hist=4, horizon=16, n_cat=22, n_kp=6):
        super().__init__()
        self.K, self.H, self.kp = k_hist, horizon, (KP6 if n_kp == 6 else KP10)
        nk = 3 * len(self.kp)
        self.obj = PointNet(7, d)
        self.cat = nn.Embedding(n_cat, d)
        self.frame_in = mlp(nk, d, d)
        self.pos = nn.Parameter(torch.zeros(1, 6 + k_hist + horizon, d))
        self.enc = Encoder(d, layers, heads)
        self.out = mlp(d, d, nk)
        nn.init.normal_(self.pos, std=0.02)
        n_ctx = 6 + k_hist
        L = n_ctx + horizon
        m = torch.ones(L, L, dtype=torch.bool).triu(1)        # causal
        m[:, :n_ctx] = False                                   # context visible to everyone (prefix LM)
        m[:n_ctx, n_ctx:] = True                               # context cannot see the future tokens
        self.register_buffer('mask', m, persistent=False)
        self.ss_p = 0.0                      # scheduled-sampling probability, set by the training loop
        self.heads = heads

    def _context(self, b):
        tok = self.obj(object_inputs(b)) + self.cat(b['cat'])
        hist = self.frame_in(b['hist'][:, :, self.kp].flatten(2))
        return torch.cat([tok, hist], 1), ~b['obj_mask']

    def _run(self, ctx, pad_obj, frames_in):
        x = torch.cat([ctx, self.frame_in(frames_in.flatten(2))], 1)
        x = x + self.pos[:, :x.shape[1]]
        B, L = x.shape[:2]
        pad = torch.cat([pad_obj, torch.zeros(B, L - pad_obj.shape[1], dtype=torch.bool, device=x.device)], 1)
        h = self.enc(x, mask=self.mask[:L, :L], pad=pad)
        n_ctx = ctx.shape[1]
        return self.out(h[:, n_ctx:]).view(B, -1, len(self.kp), 3)

    def loss(self, b):
        ctx, pad = self._context(b)
        gt = b['fut'][:, :, self.kp]
        prev = torch.cat([b['hist'][:, -1:, self.kp], gt[:, :-1]], 1)     # teacher forcing
        if self.training and self.ss_p > 0:                               # scheduled sampling (two-pass)
            # NB: no torch.no_grad() here. Under autocast, casts made inside no_grad are cached without autograd
            # history and reused by the second pass, which then trains almost nothing. Detach the output instead.
            p1 = (prev + self._run(ctx, pad, prev)).detach()               # one-step predictions of every frame
            m = torch.rand(gt.shape[0], gt.shape[1] - 1, 1, 1, device=gt.device) < self.ss_p
            prev = torch.cat([prev[:, :1], torch.where(m, p1[:, :-1], gt[:, :-1])], 1)
        pred = prev + self._run(ctx, pad, prev)                          # predict the step-to-step change
        return F.l1_loss(pred, gt), {}

    def _layer_step(self, layer, x, K, V, allowed):
        """One nn.TransformerEncoderLayer (norm_first, gelu) applied to new tokens x with a key/value cache."""
        B, n, d = x.shape
        nh, dh = self.heads, d // self.heads
        q, k, v = F.linear(layer.norm1(x), layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias).chunk(3, -1)
        q, k, v = (t.view(B, n, nh, dh).transpose(1, 2) for t in (q, k, v))
        K = k if K is None else torch.cat([K, k], 2)
        V = v if V is None else torch.cat([V, v], 2)
        o = F.scaled_dot_product_attention(q, K, V, attn_mask=allowed)
        x = x + layer.self_attn.out_proj(o.transpose(1, 2).reshape(B, n, d))
        x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        return x, K, V

    @torch.no_grad()
    def predict_cached(self, b):
        """Same outputs as predict(), but context and past future tokens are cached instead of recomputed."""
        ctx, pad = self._context(b)
        B, n_ctx = ctx.shape[:2]
        layers = self.enc.t.layers
        pad = torch.cat([pad, torch.zeros(B, n_ctx - pad.shape[1], dtype=torch.bool, device=pad.device)], 1)
        allowed_ctx = (~pad)[:, None, None, :]                            # (B,1,1,n_ctx)
        x = ctx + self.pos[:, :n_ctx]
        Ks, Vs = [None] * len(layers), [None] * len(layers)
        for i, layer in enumerate(layers):
            x, Ks[i], Vs[i] = self._layer_step(layer, x, None, None, allowed_ctx)
        frame = b['hist'][:, -1, self.kp]
        out = []
        for h in range(self.H):
            xi = self.frame_in(frame.flatten(1))[:, None] + self.pos[:, n_ctx + h:n_ctx + h + 1]
            allowed = torch.cat([allowed_ctx, torch.ones(B, 1, 1, h + 1, dtype=torch.bool, device=x.device)], -1)
            for i, layer in enumerate(layers):
                xi, Ks[i], Vs[i] = self._layer_step(layer, xi, Ks[i], Vs[i], allowed)
            frame = frame + self.out(self.enc.norm(xi))[:, 0].view(B, len(self.kp), 3)
            out.append(frame)
        return torch.stack(out, 1)

    @torch.no_grad()
    def predict(self, b):
        ctx, pad = self._context(b)
        frames = b['hist'][:, -1:, self.kp]
        for h in range(self.H):
            nxt = frames[:, -1] + self._run(ctx, pad, frames)[:, -1]
            frames = torch.cat([frames, nxt[:, None]], 1)
        return frames[:, 1:]


# ------------------------------------------------------------------ Route B

class FlowHOILite(nn.Module):
    """x = future [21 joints (63) | target object dT (3) + rot6d since t (6)] per frame, normalised."""

    def __init__(self, d=256, layers=8, heads=8, k_hist=4, horizon=16, n_cat=22, steps=50, cfg_drop=0.0):
        super().__init__()
        self.K, self.H, self.steps, self.dx = k_hist, horizon, steps, 72
        self.cfg_drop, self.cfg_w = cfg_drop, 1.0          # cfg_w is set at evaluation time
        self.obj = PointNet(7, d)
        self.cat = nn.Embedding(n_cat, d)
        self.hist_in = mlp(63, d, d)
        self.x_in = nn.Linear(self.dx, d)
        self.t_emb = mlp(d, d, d)
        self.pos = nn.Parameter(torch.zeros(1, 6 + k_hist + horizon, d))
        nn.init.normal_(self.pos, std=0.02)
        self.enc = Encoder(d, layers, heads)
        self.out = nn.Linear(d, self.dx)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer('mu', torch.zeros(self.dx)); self.register_buffer('sd', torch.ones(self.dx))
        self.d = d

    def set_stats(self, x):
        self.mu.copy_(x.mean((0, 1))); self.sd.copy_(x.std((0, 1)).clamp_min(1e-3))

    def target(self, b):
        return torch.cat([b['fut'].flatten(2) - b['hist'][:, -1:].flatten(2), b['tobj_fut']], -1)  # (B, H, 72)

    def _temb(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * 1000 * f[None]
        return self.t_emb(torch.cat([a.sin(), a.cos()], -1))

    def _ctx(self, b, keep_target=None):
        x = object_inputs(b)
        if keep_target is not None:                       # drop "which object" for classifier-free guidance
            x = torch.cat([x[..., :6], x[..., 6:7] * keep_target[:, None, None, None]], -1)
        tok = self.obj(x) + self.cat(b['cat'])
        hist = self.hist_in(b['hist'].flatten(2))
        return torch.cat([tok, hist], 1), ~b['obj_mask']

    def velocity(self, ctx, pad, xt, t):
        B = xt.shape[0]
        x = torch.cat([ctx, self.x_in(xt) + self._temb(t)[:, None]], 1) + self.pos
        pad = torch.cat([pad, torch.zeros(B, x.shape[1] - pad.shape[1], dtype=torch.bool, device=x.device)], 1)
        return self.out(self.enc(x, pad=pad)[:, ctx.shape[1]:])

    def loss(self, b):
        x1 = (self.target(b) - self.mu) / self.sd
        x0 = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(x1.shape[0], device=x1.device))       # logit-normal time
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        keep = None
        if self.cfg_drop > 0:
            keep = (torch.rand(x1.shape[0], device=x1.device) >= self.cfg_drop).float()
        ctx, pad = self._ctx(b, keep)
        return F.mse_loss(self.velocity(ctx, pad, xt, t), x1 - x0), {}

    @torch.no_grad()
    def sample(self, b, steps=None, w=None, noise=None):
        steps = steps or self.steps
        w = self.cfg_w if w is None else w
        ctx, pad = self._ctx(b)
        B = ctx.shape[0]
        if w != 1.0:
            ctx_u, _ = self._ctx(b, torch.zeros(B, device=ctx.device))
        x = torch.randn(B, self.H, self.dx, device=ctx.device) if noise is None else noise
        for i in range(steps):
            t = torch.full((B,), i / steps, device=x.device)
            v = self.velocity(ctx, pad, x, t)
            if w != 1.0:
                vu = self.velocity(ctx_u, pad, x, t)
                v = vu + w * (v - vu)
            x = x + v / steps
        return x * self.sd + self.mu

    @torch.no_grad()
    def predict_steps(self, b, steps, w=None):
        return self.decode(b, self.sample(b, steps, w))[0]

    def decode(self, b, x):
        joints = b['hist'][:, -1:] + x[..., :63].view(*x.shape[:2], 21, 3)
        return joints, x[..., 63:66], x[..., 66:]

    @torch.no_grad()
    def predict(self, b):
        return self.decode(b, self.sample(b))[0]

    @torch.no_grad()
    def world(self, b, x=None):
        """Scene-point displacement implied by the generated target-object pose; other objects static."""
        x = self.sample(b) if x is None else x
        _, dT, r6 = self.decode(b, x)
        a1, a2 = F.normalize(r6[..., :3], dim=-1), r6[..., 3:]
        a2 = F.normalize(a2 - (a1 * a2).sum(-1, keepdim=True) * a1, dim=-1)
        Rr = torch.stack([a1, a2, torch.cross(a1, a2, dim=-1)], -2)             # (B, H, 3, 3)
        B = x.shape[0]
        p = b['pts_now'][torch.arange(B), b['tidx']]                            # (B, P, 3)
        c = b['tobj_now'][:, None]
        pf = torch.einsum('bhij,bpj->bhpi', Rr, p - c) + c[:, None] + dT[:, :, None]
        disp = torch.zeros_like(b['pts_fut'])
        disp[torch.arange(B), :, b['tidx']] = pf - p[:, None]
        return disp


# ------------------------------------------------------------------ Route C

def hand_interp_matrix(n=128):
    """(n, 21) weights turning 21 joints into n points along the hand skeleton. The first 8 rows are spread-out
    joints (wrist, 5 tips, thumb MCP, middle MCP) so they can serve as patch centres like FPS-ordered object points."""
    first = [0, 4, 8, 12, 16, 20, 2, 9]
    rows = [np.eye(21)[j] for j in first]
    rows += [np.eye(21)[j] for j in range(21) if j not in first]
    bones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
             (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
    k = 1
    while len(rows) < n:
        for i, j in bones:
            if len(rows) >= n:
                break
            a = (k % 5 + 1) / 6.0
            r = np.zeros(21); r[i] = 1 - a; r[j] = a
            rows.append(r)
        k += 1
    return torch.tensor(np.stack(rows[:n]), dtype=torch.float32)


class PointWAMLite(nn.Module):
    def __init__(self, d=256, layers=8, heads=8, k_hist=4, horizon=16, n_centers=8, k_nn=32, world=True,
                 hand_cloud=False):
        super().__init__()
        self.K, self.H, self.kp, self.G, self.k, self.use_world = k_hist, horizon, KP10, n_centers, k_nn, world
        self.hand_cloud = hand_cloud
        c_in = 8 if hand_cloud else 7
        self.c_in = c_in
        self.patch = PointNet(c_in, d)
        self.center_pe = mlp(3, d, d)
        self.hand_in = mlp(3 * k_hist, d, d)
        self.kp_emb = nn.Parameter(torch.zeros(1, len(KP10), d))
        nn.init.normal_(self.kp_emb, std=0.02)
        self.enc = Encoder(d, layers, heads)
        self.hand_head = mlp(d, d, 3 * horizon)
        self.pt_local = mlp(c_in, 64, d)
        self.world_head = mlp(2 * d, d, 3 * horizon)
        if hand_cloud:
            self.register_buffer('W_hand', hand_interp_matrix(), persistent=False)

    def groups(self, b, keep_target=None):
        """Scene groups: objects (+ the hand as one more group when hand_cloud).
        Returns features (B,G,P,c), points (B,G,P,3), mask (B,G), gt future displacement (B,H,G,P,3)."""
        x = object_inputs(b)
        if keep_target is not None:
            x = torch.cat([x[..., :6], x[..., 6:7] * keep_target[:, None, None, None]], -1)
        pts, mask = b['pts_now'], b['obj_mask']
        gt = b['pts_fut'] - b['pts_now'][:, None] if 'pts_fut' in b else None
        if self.hand_cloud:
            B, O, P, _ = x.shape
            x = torch.cat([x, torch.zeros_like(x[..., :1])], -1)
            hn = torch.einsum('pj,bjc->bpc', self.W_hand, b['hist'][:, -1])
            hp = torch.einsum('pj,bjc->bpc', self.W_hand, b['hist'][:, 0])
            hf = torch.einsum('pj,bhjc->bhpc', self.W_hand, b['fut']) if 'fut' in b else None
            hx = torch.cat([hn, hn - hp, torch.zeros_like(hn[..., :1]), torch.ones_like(hn[..., :1])], -1)
            x = torch.cat([x, hx[:, None]], 1)
            pts = torch.cat([pts, hn[:, None]], 1)
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
            gt = torch.cat([gt, (hf - hn[:, None])[:, :, None]], 2) if gt is not None else None
        return x, pts, mask, gt

    def tokens(self, b, keep_target=None):
        x, pts, mask, _ = self.groups(b, keep_target)
        B, O, P, C = x.shape
        cen = pts[:, :, :self.G]                                               # FPS order: first G = centres
        dist = torch.cdist(cen.flatten(0, 1), pts.flatten(0, 1))               # (BO, G, P)
        nn_idx = dist.topk(self.k, largest=False).indices                      # (BO, G, k)
        xf = x.flatten(0, 1)
        grp = torch.gather(xf[:, None].expand(-1, self.G, -1, -1), 2,
                           nn_idx[..., None].expand(-1, -1, -1, C)).clone()     # (BO, G, k, C)
        grp[..., :3] -= cen.flatten(0, 1)[:, :, None]
        ptok = self.patch(grp).view(B, O * self.G, -1) + self.center_pe(cen.reshape(B, O * self.G, 3))
        hand = self.hand_in(b['hist'][:, :, self.kp].permute(0, 2, 1, 3).flatten(2)) + self.kp_emb
        pad = torch.cat([(~mask)[:, :, None].expand(B, O, self.G).reshape(B, -1),
                         torch.zeros(B, len(self.kp), dtype=torch.bool, device=x.device)], 1)
        h = self.enc(torch.cat([ptok, hand], 1), pad=pad)
        assign = dist.argmin(1).view(B, O, P)                                   # nearest centre per point
        return h, assign, pad, x

    def world_from(self, h, assign, x):
        B, O, P = assign.shape
        ptok = h[:, :O * self.G].view(B, O, self.G, -1)
        g = torch.gather(ptok, 2, assign[..., None].expand(-1, -1, -1, ptok.shape[-1]))   # (B, O, P, d)
        f = torch.cat([g, self.pt_local(x)], -1)
        return self.world_head(f).view(B, O, P, self.H, 3).permute(0, 3, 1, 2, 4)

    def world_loss(self, world, b):
        _, _, mask, gt = self.groups(b)
        m = mask[:, None, :, None, None].float()
        return ((world - gt).abs() * m).sum() / (m.sum() * world.shape[-2] * 3)

    def forward(self, b):
        h, assign, pad, x = self.tokens(b)
        B, O, P = assign.shape
        nP = O * self.G
        hand = b['hist'][:, -1, self.kp][:, None] + \
            self.hand_head(h[:, nP:]).view(B, len(self.kp), self.H, 3).transpose(1, 2)
        world = self.world_from(h, assign, x) if self.use_world else None
        return hand, world

    def loss(self, b, lam=1.0):
        hand, world = self(b)
        lh = F.l1_loss(hand, b['fut'][:, :, self.kp])
        logs = {'hand': lh.item()}
        if world is None or lam == 0:
            return lh, logs
        lw = self.world_loss(world, b)
        logs['world'] = lw.item()
        return lh + lam * lw, logs

    @torch.no_grad()
    def predict(self, b):
        return self(b)[0][:, :, :6]                                            # KP10[:6] == KP6

    @torch.no_grad()
    def world(self, b):
        return self(b)[1][:, :, :b['pts_now'].shape[1]]                        # object groups only


# ------------------------------------------------------------------ Route D (C backbone + flow-matching head)

class WAMFlow(nn.Module):
    """SparrowWAM prototype: PointWAMLite encoder and world head, plus a flow-matching action head that generates
    the future 10 hand keypoints (relative to the current frame) conditioned on the encoder tokens."""

    def __init__(self, d=256, layers=8, heads=8, k_hist=4, horizon=16, head_layers=4, steps=10, world=True,
                 hand_cloud=False, aux=False, succ_cond=False, succ_drop=0.2, anchor='hand'):
        super().__init__()
        # anchor: output frame of the generated keypoints. 'hand' = offset of every keypoint from its own position at
        # t; 'object' = offset from the target object's centre at t (the hand-object relation that decides a grasp)
        self.anchor = anchor
        self.temp = 1.0                 # sampling temperature: scale of the initial flow noise (1 = trained prior)
        # success-conditioned flow (CFGRL-style): label 0 = human data, 1 = simulator success, 2 = null
        self.succ_cond, self.succ_drop, self.succ_w = succ_cond, succ_drop, 1.0
        if succ_cond:
            self.succ_emb = nn.Embedding(3, d)
        self.H, self.steps, self.kp, self.dx, self.d = horizon, steps, KP10, 3 * len(KP10), d
        self.encm = PointWAMLite(d, layers, heads, k_hist, horizon, world=world, hand_cloud=hand_cloud)
        self.aux = aux
        if not aux:
            self.encm.hand_head = None                                         # replaced by the flow head
        # aux=True keeps C's deterministic hand head with its L1 loss as an auxiliary signal for the encoder
        self.ctx_proj = nn.Linear(d, d)
        self.x_in = nn.Linear(self.dx, d)
        self.t_emb = mlp(d, d, d)
        self.pos = nn.Parameter(torch.zeros(1, horizon, d))
        nn.init.normal_(self.pos, std=0.02)
        self.head = Encoder(d, head_layers, heads)
        self.out = nn.Linear(d, self.dx)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.register_buffer('mu', torch.zeros(self.dx)); self.register_buffer('sd', torch.ones(self.dx))

    def set_stats(self, x):
        self.mu.copy_(x.mean((0, 1))); self.sd.copy_(x.std((0, 1)).clamp_min(1e-3))

    def _anchor(self, b):
        if self.anchor == 'object':
            tm = b['target'].float()                                            # (B,O)
            P = b['pts_now'].shape[2]
            c = (b['pts_now'] * tm[:, :, None, None]).sum((1, 2)) / (tm.sum(1, keepdim=True) * P)
            return c[:, None, None].expand(-1, 1, len(self.kp), -1)
        return b['hist'][:, -1:, self.kp]

    def target(self, b):
        return (b['fut'][:, :, self.kp] - self._anchor(b)).flatten(2)

    def _temb(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None] * 1000 * f[None]
        return self.t_emb(torch.cat([a.sin(), a.cos()], -1))

    def velocity(self, ctx, pad, xt, t, label=None):
        B = xt.shape[0]
        cond = self._temb(t)[:, None]
        if self.succ_cond:
            label = torch.full((B,), 2, dtype=torch.long, device=xt.device) if label is None else label
            cond = cond + self.succ_emb(label)[:, None]
        x = torch.cat([ctx, self.x_in(xt) + cond + self.pos], 1)
        pad = torch.cat([pad, torch.zeros(B, self.H, dtype=torch.bool, device=x.device)], 1)
        return self.out(self.head(x, pad=pad)[:, ctx.shape[1]:])

    def loss(self, b, lam=0.1):
        h, assign, pad, x = self.encm.tokens(b)
        ctx = self.ctx_proj(h)
        x1 = (self.target(b) - self.mu) / self.sd
        x0 = torch.randn_like(x1)
        t = torch.sigmoid(torch.randn(x1.shape[0], device=x1.device))
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        label = None
        if self.succ_cond:
            label = b['succ'].clone()
            label[torch.rand(len(label), device=label.device) < self.succ_drop] = 2
        lf = F.mse_loss(self.velocity(ctx, pad, xt, t, label), x1 - x0)
        logs = {'flow': lf.item()}
        if self.aux:
            nP = assign.shape[1] * self.encm.G
            det = b['hist'][:, -1, self.kp][:, None] + \
                self.encm.hand_head(h[:, nP:]).view(h.shape[0], len(self.kp), self.H, 3).transpose(1, 2)
            la = F.l1_loss(det, b['fut'][:, :, self.kp])
            logs['aux'] = la.item()
            lf = lf + la
        if self.encm.use_world and lam > 0:
            lw = self.encm.world_loss(self.encm.world_from(h, assign, x), b)
            logs['world'] = lw.item()
            return lf + lam * lw, logs
        return lf, logs

    @torch.no_grad()
    def sample(self, b, steps=None, noise=None, prefix=None, prefix_w=None):
        """prefix (B,H,dx) target in output units + prefix_w (B,H) in [0,1]: inpainting toward a previously planned
        chunk (real-time-chunking style, gradient-free): at every Euler step the clean estimate x1 = x + (1-t) v is
        pulled toward the prefix with weight prefix_w, then x is re-noised to the next t along the same x0."""
        steps = steps or self.steps
        h, _, pad, _ = self.encm.tokens(b)
        ctx = self.ctx_proj(h)
        B = ctx.shape[0]
        x = self.temp * torch.randn(B, self.H, self.dx, device=ctx.device) if noise is None else noise
        one = torch.ones(B, dtype=torch.long, device=x.device)
        if prefix is not None:
            y = (prefix - self.mu) / self.sd
            w = prefix_w[..., None].to(x.dtype)
        for i in range(steps):
            t = torch.full((B,), i / steps, device=x.device)
            if self.succ_cond:
                vc = self.velocity(ctx, pad, x, t, one)
                if self.succ_w != 1.0:
                    vu = self.velocity(ctx, pad, x, t, 2 * one)
                    vc = vu + self.succ_w * (vc - vu)
                v = vc
            else:
                v = self.velocity(ctx, pad, x, t)
            if prefix is None:
                x = x + v / steps
            else:
                t0, t1 = i / steps, (i + 1) / steps
                x1 = x + (1 - t0) * v
                x0 = x - t0 * v
                x1 = w * y + (1 - w) * x1
                x = (1 - t1) * x0 + t1 * x1
        return x * self.sd + self.mu

    def decode(self, b, x):
        return (self._anchor(b) + x.view(*x.shape[:2], len(self.kp), 3),)

    @torch.no_grad()
    def predict_steps(self, b, steps):
        return self.decode(b, self.sample(b, steps))[0][:, :, :6]

    @torch.no_grad()
    def predict(self, b):
        return self.predict_steps(b, self.steps)

    @torch.no_grad()
    def world(self, b):
        h, assign, _, x = self.encm.tokens(b)
        return self.encm.world_from(h, assign, x)[:, :, :b['pts_now'].shape[1]]

    @torch.no_grad()
    def predict_det(self, b):
        """Deterministic hand head (only with aux=True)."""
        h, assign, _, _ = self.encm.tokens(b)
        nP = assign.shape[1] * self.encm.G
        det = b['hist'][:, -1, self.kp][:, None] + \
            self.encm.hand_head(h[:, nP:]).view(h.shape[0], len(self.kp), self.H, 3).transpose(1, 2)
        return det[:, :, :6]


def build(route, **kw):
    return dict(A=DPPPolicy, B=FlowHOILite, C=PointWAMLite, D=WAMFlow)[route](**kw)


# ------------------------------------------------------------------ success critic (for best-of-N steering)

class SuccessCritic(nn.Module):
    """P(episode success | observation, candidate chunk). Scene/hand tokens from a small PointWAMLite encoder,
    plus one token per future frame of the candidate (wrist + 5 fingertips, wrist-centred), read out by a CLS token."""

    def __init__(self, d=128, layers=4, heads=4, horizon=16, k_hist=4):
        super().__init__()
        self.encm = PointWAMLite(d, layers, heads, k_hist, horizon, world=False)
        self.encm.hand_head = None
        self.chunk_in = mlp(18, d, d)
        self.pos = nn.Parameter(torch.zeros(1, horizon, d)); nn.init.normal_(self.pos, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.head = Encoder(d, 2, heads)
        self.out = mlp(d, d, 1)

    def forward(self, b, chunk6):
        """chunk6 (B, H, 6, 3) wrist-centred like b['hist']; returns logits (B,)."""
        h, _, pad, _ = self.encm.tokens(b)
        B = h.shape[0]
        c = self.chunk_in(chunk6.flatten(2)) + self.pos
        z = torch.cat([self.cls.expand(B, -1, -1), h, c], 1)
        pad2 = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=h.device), pad,
                          torch.zeros(B, c.shape[1], dtype=torch.bool, device=h.device)], 1)
        return self.out(self.head(z, pad=pad2)[:, 0]).squeeze(-1)
