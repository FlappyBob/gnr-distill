"""Route E core: state layout, references on the GPU, features, reward/termination, and the three networks of a
SuperMimic-style tracker (world model, policy, critic).

State s (S=96, simulator and world model share it):
  q (26) | qd (26) | q_cmd (26, the last joint command) | object position (3) | object rotation (9, row-major) |
  object linear velocity (3, world) | object angular velocity (3, world)
Command for step t: cmd = clip(q_ref[t] + ALPHA * a_t). Reward and termination of step t compare s_{t+1} with the
references of step t (keypoints, target-object pose).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NQ = 26
S_DIM = 96
SL = dict(q=slice(0, 26), qd=slice(26, 52), qc=slice(52, 78), op=slice(78, 81), oR=slice(81, 90),
          ov=slice(90, 93), ow=slice(93, 96))
ALPHA = torch.tensor([0.05] * 6 + [0.25] * 20)
K_FUT = 10
N_IDS = 22
TIPS = [4, 8, 12, 16, 20]
KP6 = [0, 4, 8, 12, 16, 20]
SURF = __import__('os').environ.get('SPARROW_SURF',     # GNR TACO runs: YCB ids 0-21 + TACO tools from 22 on
                                    '/scratch/sy3535/code/SparrowWAM/data/dexycb_proc/ycb_surface.npz')


# ----------------------------------------------------------------------------- rotations
def rot6(R):
    return R[..., :, :2].flatten(-2)


def gram_schmidt(R):
    a, b = R[..., :, 0], R[..., :, 1]
    x = F.normalize(a, dim=-1)
    y = F.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def exp_so3(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / th
    K = torch.zeros(w.shape[:-1] + (3, 3), device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    th = th[..., None]
    return torch.eye(3, device=w.device) + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def log_so3(R):
    """Rotation vector of R (..,3,3); accurate away from pi (fine for one-step deltas and errors < ~170 deg)."""
    c = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    th = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    return v * (th / (2 * torch.sin(th)).clamp_min(1e-6))[..., None]


def rot_angle(R):
    c = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6)
    return torch.acos(c)


# ----------------------------------------------------------------------------- references on the GPU
class Refs:
    def __init__(self, R, fk, device='cuda', n_surf=384):
        f = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)
        self.n = len(R['horizon'])
        self.q_ref = f(R['q_ref'])                                   # (n,T,26)
        self.kp_ref = f(R['kp_ref'])                                 # (n,T,21,3)
        self.op_ref = f(R['obj_ref'][:, :, :3, 3])
        self.oR_ref = f(R['obj_ref'][:, :, :3, :3])
        self.T = self.q_ref.shape[1]
        self.horizon = f(R['horizon'], torch.long)
        self.obj_id = f(R['obj_id'], torch.long)
        self.q0 = f(R['q0'])
        z = np.load(SURF)
        rng = np.random.default_rng(0)
        sel = rng.choice(z['pts'].shape[1], n_surf, replace=False)
        self.surf_p = f(z['pts'][:, sel])                            # (22,P,3) object frame
        self.surf_n = f(z['normals'][:, sel])
        self.fk = fk
        # signed distance of the reference keypoints to the reference object (contact targets)
        self.sd_ref = torch.stack([self.sdist(self.kp_ref[:, t], self.op_ref[:, t], self.oR_ref[:, t], self.obj_id)
                                   for t in range(self.T)], 1)       # (n,T,21)

    def at(self, tid, t):
        t = torch.minimum(t, self.horizon[tid] - 1)
        return t

    def sdist(self, x, op, oR, oid):
        """Signed distance (B,K) of points x (B,K,3) to the object surface (outside > 0); gradient w.r.t. x, op, oR."""
        loc = ((x - op[:, None]) @ oR)                               # object frame
        P, N = self.surf_p[oid], self.surf_n[oid]                     # (B,P,3)
        with torch.no_grad():
            nn_ = torch.cdist(loc, P).argmin(-1)                     # (B,K)
        p = torch.gather(P, 1, nn_[..., None].expand(-1, -1, 3))
        n = torch.gather(N, 1, nn_[..., None].expand(-1, -1, 3))
        return ((loc - p) * n).sum(-1)


# ----------------------------------------------------------------------------- state helpers
def unpack(s):
    d = {k: s[..., v] for k, v in SL.items()}
    d['oR'] = d['oR'].reshape(s.shape[:-1] + (3, 3))
    return d


def pack(q, qd, qc, op, oR, ov, ow):
    return torch.cat([q, qd, qc, op, oR.flatten(-2), ov, ow], -1)


class Normalizer(nn.Module):
    def __init__(self, dim, eps=1e-3):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('std', torch.ones(dim))
        self.register_buffer('n', torch.zeros(()))
        self.eps = eps

    @torch.no_grad()
    def update(self, x, rate=None):
        x = x.reshape(-1, x.shape[-1]).float()
        m, s = x.mean(0), x.std(0)
        if self.n == 0 or rate is None:
            self.mean.copy_(m); self.std.copy_(s.clamp_min(self.eps))
        else:
            self.mean.lerp_(m, rate); self.std.lerp_(s.clamp_min(self.eps), rate)
        self.n += 1

    def forward(self, x):
        return (x - self.mean) / self.std


def mlp(i, hs, o, ln=True, act=nn.SiLU):
    layers, d = [], i
    for h in hs:
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if ln else []) + [act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- features
def geometry(s, refs, tid):
    u = unpack(s)
    kp, Rp, pp = refs.fk(u['q'])
    oid = refs.obj_id[tid]
    sd = refs.sdist(kp, u['op'], u['oR'], oid)
    return u, kp, Rp, pp, sd


def obj_in_palm(u, Rp, pp):
    RpT = Rp.transpose(-1, -2)
    return torch.cat([(RpT @ (u['op'] - pp)[..., None])[..., 0], rot6(RpT @ u['oR']),
                      (RpT @ u['ov'][..., None])[..., 0], (RpT @ u['ow'][..., None])[..., 0]], -1)


def wm_features(s, cmd, refs, tid, geo=None):
    u, kp, Rp, pp, sd = geometry(s, refs, tid) if geo is None else geo
    q = u['q']
    kpo = ((kp - u['op'][:, None]) @ u['oR']).flatten(1)
    oh = F.one_hot(refs.obj_id[tid], N_IDS).float()
    return torch.cat([q, u['qd'], u['qc'] - q, cmd - q, cmd - u['qc'], obj_in_palm(u, Rp, pp), rot6(u['oR']),
                      u['op'][:, 2:3], u['ov'], u['ow'], kpo, sd, oh], -1)


WM_IN = 26 * 5 + 15 + 6 + 1 + 6 + 63 + 21 + N_IDS
WM_OUT = 26 + 26 + 3 + 3 + 3 + 3


def policy_obs(s, refs, tid, t, geo=None):
    if IFACE == 'kp':
        return policy_obs_kp(s, refs, tid, t, geo)
    u, kp, Rp, pp, sd = geometry(s, refs, tid) if geo is None else geo
    q, op, oR = u['q'], u['op'], u['oR']
    tt = torch.minimum(t, refs.horizon[tid] - 1)
    ks = torch.minimum(t[:, None] + torch.arange(K_FUT, device=s.device), (refs.horizon[tid] - 1)[:, None])
    qf = refs.q_ref[tid[:, None], ks] - q[:, None]                                  # (B,K,26)
    opf = refs.op_ref[tid[:, None], ks] - op[:, None]                               # (B,K,3)
    oRf = rot6(refs.oR_ref[tid[:, None], ks] @ oR.transpose(-1, -2)[:, None])       # (B,K,6)
    kpf = (refs.kp_ref[tid[:, None], ks][:, :, KP6] - kp[:, None, KP6]).flatten(2)  # (B,K,18)
    sdr = refs.sd_ref[tid, tt]
    oh = F.one_hot(refs.obj_id[tid], N_IDS).float()
    phase = torch.stack([t.float() / refs.horizon[tid].float(), (refs.horizon[tid] - t).float().clamp(0, 30) / 30], -1)
    return torch.cat([u['qd'], u['qc'] - q, obj_in_palm(u, Rp, pp), op[:, 2:3], (refs.kp_ref[tid, tt] - kp).flatten(1),
                      sd, sdr, qf.flatten(1), opf.flatten(1), oRf.flatten(1), kpf.flatten(1), oh, phase], -1)


OBS_FULL = 26 + 26 + 15 + 1 + 63 + 21 + 21 + K_FUT * (26 + 3 + 6 + 18) + N_IDS + 2

# goal interfaces: 'full' = future joint, keypoint and object references (motion tracking of hand + object);
# 'kp' = only the executed hand keypoints (route D's 10) for the next K frames, as a WAM supplies them
IFACE = 'full'
KP10 = [0, 4, 8, 12, 16, 20, 2, 5, 9, 13]
OBS_KP = 26 + 26 + 26 + 15 + 1 + 30 + 21 + 10 + K_FUT * 30 + N_IDS + 2


def obs_dim():
    return OBS_KP if IFACE == 'kp' else OBS_FULL


def policy_obs_kp(s, refs, tid, t, geo=None):
    u, kp, Rp, pp, sd = geometry(s, refs, tid) if geo is None else geo
    q, op, oR = u['q'], u['op'], u['oR']
    tt = torch.minimum(t, refs.horizon[tid] - 1)
    ks = torch.minimum(t[:, None] + torch.arange(K_FUT, device=s.device), (refs.horizon[tid] - 1)[:, None])
    kref = refs.kp_ref[tid[:, None], ks][:, :, KP10]                                # (B,K,10,3)
    kpf = (kref - kp[:, None, KP10]).flatten(2)
    sd_t = refs.sdist(kref[:, 0], op, oR, refs.obj_id[tid])                          # targets vs current object
    oh = F.one_hot(refs.obj_id[tid], N_IDS).float()
    phase = torch.stack([t.float() / refs.horizon[tid].float(), (refs.horizon[tid] - t).float().clamp(0, 30) / 30], -1)
    return torch.cat([u['qd'], u['qc'] - q, refs.q_ref[tid, tt] - q, obj_in_palm(u, Rp, pp), op[:, 2:3],
                      (kref[:, 0] - kp[:, KP10]).flatten(1), sd, sd_t, kpf.flatten(1), oh, phase], -1)


def add_obs_noise(s, gen=None):
    n = torch.zeros_like(s)
    n[:, SL['q']] = (torch.rand_like(s[:, SL['q']]) * 2 - 1) * 0.005
    n[:, SL['qd']] = (torch.rand_like(s[:, SL['qd']]) * 2 - 1) * 0.1
    n[:, SL['op']] = (torch.rand_like(s[:, SL['op']]) * 2 - 1) * 0.003
    return s + n


# ----------------------------------------------------------------------------- reward and termination
W = dict(kp=1.0, op=2.0, oR=1.0, contact=0.5, smooth=0.1, act=0.0)
SIG = dict(kp=0.03, op=0.05, oR=0.4, contact=0.01)
TERM = dict(op=0.08, wrist=0.15, temp=0.01)


def reward(s1, refs, tid, t, res, res_prev, geo=None):
    """Reward of step t (references of step t vs the state after it), plus soft and hard termination."""
    u, kp, Rp, pp, sd = geometry(s1, refs, tid) if geo is None else geo
    tt = torch.minimum(t, refs.horizon[tid] - 1)
    e_kp = ((kp - refs.kp_ref[tid, tt]) ** 2).sum(-1).mean(-1)
    e_op = (u['op'] - refs.op_ref[tid, tt]).norm(dim=-1)
    e_oR = rot_angle(refs.oR_ref[tid, tt] @ u['oR'].transpose(-1, -2))
    near = (refs.sd_ref[tid, tt][:, TIPS] < 0.015).float()
    r_ct = (near * torch.exp(-(sd[:, TIPS].clamp_min(0) / SIG['contact']) ** 2)).sum(-1) / near.sum(-1).clamp_min(1)
    r = W['kp'] * torch.exp(-e_kp / SIG['kp'] ** 2) + W['op'] * torch.exp(-(e_op / SIG['op']) ** 2) \
        + W['oR'] * torch.exp(-(e_oR / SIG['oR']) ** 2) + W['contact'] * r_ct \
        - W['smooth'] * ((res - res_prev) ** 2).mean(-1) - W['act'] * (res ** 2).mean(-1)
    e_w = (kp[:, 0] - refs.kp_ref[tid, tt, 0]).norm(dim=-1)
    p_term = 1 - (1 - torch.sigmoid((e_op - TERM['op']) / TERM['temp'])) * \
        (1 - torch.sigmoid((e_w - TERM['wrist']) / TERM['temp']))
    hard = (e_op > TERM['op']) | (e_w > TERM['wrist'])
    info = dict(e_kp=e_kp.sqrt(), e_op=e_op, e_oR=e_oR)
    return r, p_term, hard, info


# ----------------------------------------------------------------------------- networks
class WorldModel(nn.Module):
    """MLP dynamics: (s, cmd) -> s' as normalised deltas; robot FK, object geometry and object identity are analytic
    input features. Reward, observation and termination heads are analytic (core.reward / policy_obs)."""

    def __init__(self, hidden=(1024, 1024, 1024), n_ens=1, mode='world'):
        """mode 'world': object deltas in the world frame. 'mix': the net also predicts the object's delta in the palm
        frame and a gate g; the next object pose is g * (carried by the palm) + (1 - g) * (world-frame update), an
        inductive bias for grasped objects moving with the hand."""
        super().__init__()
        self.mode = mode
        self.inorm = Normalizer(WM_IN)
        self.onorm = Normalizer(WM_OUT, eps=1e-4)
        out = WM_OUT + (7 if mode == 'mix' else 0)
        self.nets = nn.ModuleList([mlp(WM_IN, hidden, out) for _ in range(n_ens)])
        self.dis = None                                  # last ensemble disagreement (B,), set by delta()
        self.gate = None

    def delta(self, s, cmd, refs, tid, geo=None):
        x = self.inorm(wm_features(s, cmd, refs, tid, geo))
        if len(self.nets) == 1:
            self.dis = None
            return self.nets[0](x)
        ys = torch.stack([n(x) for n in self.nets])
        self.dis = ys[:, :, 52:58].std(0).mean(-1)      # object position/rotation disagreement (normalised units)
        return ys.mean(0)

    def step(self, s, cmd, refs, tid, geo=None, y=None):
        yr = self.delta(s, cmd, refs, tid, geo) if y is None else y
        y = yr[:, :WM_OUT] * self.onorm.std + self.onorm.mean
        u = unpack(s)
        q = u['q'] + y[:, 0:26]
        qd = u['qd'] + y[:, 26:52]
        op = u['op'] + y[:, 52:55]
        oR = exp_so3(y[:, 55:58]) @ u['oR']
        if self.mode == 'mix':
            Rp, pp = (geo[2], geo[3]) if geo is not None else refs.fk(u['q'])[1:]
            _, Rp1, pp1 = refs.fk(q)
            RpT = Rp.transpose(-1, -2)
            rel_p = (RpT @ (u['op'] - pp)[..., None])[..., 0] + yr[:, 64:67] * self.onorm.std[52:55]
            rel_R = exp_so3(yr[:, 67:70] * self.onorm.std[55:58]) @ (RpT @ u['oR'])
            g = torch.sigmoid(yr[:, 70:71])
            self.gate = g[:, 0]
            op = g * (pp1 + (Rp1 @ rel_p[..., None])[..., 0]) + (1 - g) * op
            oR = g[..., None] * (Rp1 @ rel_R) + (1 - g[..., None]) * oR
        oR = gram_schmidt(oR)
        ov = u['ov'] + y[:, 58:61]
        ow = u['ow'] + y[:, 61:64]
        return pack(q, qd, cmd, op, oR, ov, ow)


def true_delta(s, s1):
    u, v = unpack(s), unpack(s1)
    return torch.cat([v['q'] - u['q'], v['qd'] - u['qd'], v['op'] - u['op'],
                      log_so3(v['oR'] @ u['oR'].transpose(-1, -2)), v['ov'] - u['ov'], v['ow'] - u['ow']], -1)


class Policy(nn.Module):
    def __init__(self, hidden=(1024, 512, 256)):
        super().__init__()
        self.norm = Normalizer(obs_dim())
        self.net = mlp(obs_dim(), hidden, NQ)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    amax = 4.0

    def forward(self, obs):
        return self.amax * torch.tanh(self.net(self.norm(obs)) / self.amax)


class Critic(nn.Module):
    def __init__(self, hidden=(512, 256)):
        super().__init__()
        self.norm = Normalizer(obs_dim())
        self.net = mlp(obs_dim(), hidden, 1)

    def forward(self, obs):
        return self.net(self.norm(obs))[..., 0]


def command(refs, tid, t, a, lo, hi):
    tt = torch.minimum(t, refs.horizon[tid] - 1)
    return torch.clamp(refs.q_ref[tid, tt] + ALPHA.to(a.device) * a, lo, hi)


def residual(refs, tid, t, cmd):
    """Normalised residual a that produced cmd at step t (inverse of command, ignoring clipping)."""
    tt = torch.minimum(t, refs.horizon[tid] - 1)
    return (cmd - refs.q_ref[tid, tt]) / ALPHA.to(cmd.device)
