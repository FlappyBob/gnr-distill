"""Closed-loop GNR: a flow model of the next H-step residual chunk given the reference window and the current
simulator state, replanned every --exec steps (receding horizon). The generator itself does the feedback correction;
there is no tracker or MPC in the loop.

Training rows: successful open-loop rollouts with recorded states (collect.py --states 1 files: seed replays,
GNR proposals). Each sample = (row, t): target = residual u - q_ref over [t, t+H), condition = reference / object
channels of the same window (common.conditions) + scene points + state features at t.
--state cmd keeps only the last-command residual (no sensing: an open-loop chunked generator that still knows where
its previous chunk ended), to isolate the effect of feedback.

train: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 python scripts/gnr/closed_loop.py train \
           --data runs/gnr/fly/seed_states.npz,runs/gnr/fly/r1_train.npz --out runs/gnr/cl/h16
eval:  ... MUJOCO_GL=egl capped -m 120G python scripts/gnr/closed_loop.py eval --ckpt runs/gnr/cl/h16/ema_20000.pt \
           --split val --S 8 --out runs/gnr/cl/h16/val
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

from common import C, GNR, REFS, TP, lib, load_scenes, pass_at, q_ref_pad, run, success
from sparrowwam.tracker import simpool

S_IN = 26 * 3 + 3 + 6 + 3 + 3 + 1 + 15
CMD_ONLY = torch.zeros(S_IN)
CMD_ONLY[52:78] = 1


def state_feats(s, refs, tid, t, z0):
    """(B,S_IN): joint error to the reference, joint velocity, last command residual, object position / rotation
    error to the recorded trajectory, object velocities, lift, object pose in the palm frame."""
    u = C.unpack(s)
    tt = torch.minimum(t, refs.horizon[tid] - 1)
    _, Rp, pp = refs.fk(u['q'])
    qref = refs.q_ref[tid, tt]
    return torch.cat([u['q'] - qref, u['qd'], u['qc'] - qref, u['op'] - refs.op_ref[tid, tt],
                      C.rot6(refs.oR_ref[tid, tt].transpose(-1, -2) @ u['oR']), u['ov'], u['ow'],
                      (u['op'][:, 2] - z0)[:, None], C.obj_in_palm(u, Rp, pp)], -1)


def windows(x, t, H):
    """x (B,L,c) padded tensor, t (B,) start -> (B,H,c)."""
    idx = t[:, None] + torch.arange(H, device=x.device)[None]
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))


def pad_time(x, H):
    return torch.cat([x, x[:, -1:].expand(-1, H, -1)], 1)


def build(args):
    return GNR(x_dim=C.NQ, d_state=128, s_in=S_IN)


def train(a):
    dev = 'cuda'
    torch.manual_seed(a.seed)
    R, cond, stats = load_scenes()
    _, refs, split, lo, hi = lib.setup(dev, REFS)
    qr = q_ref_pad(R)
    tid, U, ST, Z0 = [], [], [], []
    for f in a.data.split(','):
        Z = np.load(f)
        rows = Z['succ_rows']
        keep = np.isin(R['split'][Z['tid'][rows]], a.splits.split(','))
        if a.per_scene_cap:
            sel = []
            for t_ in np.unique(Z['tid'][rows][keep]):
                r_ = np.where(keep & (Z['tid'][rows] == t_))[0]
                sel.append(np.random.default_rng(a.seed).permutation(r_)[:a.per_scene_cap])
            keep = np.zeros(len(rows), bool); keep[np.concatenate(sel)] = True
        tid.append(Z['tid'][rows][keep]); U.append(Z['U'][rows][keep]); ST.append(Z['ST'][keep])
        Z0.append(Z['z0'][rows][keep])
    tid, U, ST, Z0 = map(np.concatenate, (tid, U, ST, Z0))
    D = U - qr[tid]
    v = cond['valid'][tid].astype(bool)
    mu, sd = D[v].mean(0), D[v].std(0) + 1e-4
    print(f'rows {len(tid)} scenes {len(np.unique(tid))}', flush=True)
    g = lambda x: torch.as_tensor(np.asarray(x), device=dev)
    H = a.H
    X1 = pad_time(g(np.where(v[..., None], (D - mu) / sd, 0).astype(np.float32)), H)
    SEQ = pad_time(g(cond['seq']), H)
    pts, pm, valid = g(cond['pts']), g(cond['pm']), pad_time(g(cond['valid'])[..., None], H)[..., 0]
    TID, STt, Z0t = g(tid), g(ST), g(Z0)
    HZ = g(R['horizon'])[TID]
    # state-feature normalisation from a sample of (row, t)
    r_ = torch.randint(0, len(TID), (20000,), device=dev)
    t_ = (torch.rand(20000, device=dev) * HZ[r_]).long()
    F_ = state_feats(STt[r_, t_], refs, TID[r_], t_, Z0t[r_])
    fmu, fsd = F_.mean(0), F_.std(0) + 1e-3
    mask = CMD_ONLY.to(dev) if a.state == 'cmd' else torch.ones(S_IN, device=dev)

    model = build(a).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)
    save_at = {int(x) for x in a.save_at.split(',')}
    t0, hist, run_l = time.time(), [], []
    for step in range(1, a.steps + 1):
        r = torch.randint(0, len(TID), (a.bs,), device=dev)
        t = (torch.rand(a.bs, device=dev) * HZ[r]).long()
        tid_b = TID[r]
        x1 = windows(X1[r], t, H)
        seq = windows(SEQ[tid_b], t, H)
        w = windows(valid[tid_b][..., None], t, H)
        f = (state_feats(STt[r, t], refs, tid_b, t, Z0t[r]) - fmu) / fsd * mask
        x0 = torch.randn_like(x1)
        tau = torch.rand(a.bs, device=dev)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v_ = model(xt, tau, seq, model.cond(pts[tid_b], pm[tid_b], state=f)).float()
        loss = (((v_ - (x1 - x0)) ** 2) * w).sum() / (w.sum() * C.NQ)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - a.ema)
        run_l.append(loss.item())
        if step % 1000 == 0:
            rec = dict(step=step, loss=float(np.mean(run_l)), min=round((time.time() - t0) / 60, 1))
            run_l = []; hist.append(rec); print(json.dumps(rec), flush=True)
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        if step in save_at:
            torch.save(dict(model=ema.state_dict(), stats=stats, mu=mu, sd=sd, fmu=fmu, fsd=fsd, mask=mask,
                            args=vars(a), step=step), os.path.join(a.out, f'ema_{step}.pt'))


def evaluate(a):
    dev = 'cuda'
    ck = torch.load(a.ckpt, map_location=dev)
    H = ck['args']['H']
    E = a.exec or ck['args']['exec']
    R, cond, _ = load_scenes(ck['stats'])
    _, refs, split, lo, hi = lib.setup(dev, REFS)
    m = build(ck['args']).to(dev); m.load_state_dict(ck['model']); m.eval()
    g = lambda x: torch.as_tensor(np.asarray(x), device=dev)
    mu, sd, fmu, fsd, mask = ck['mu'], ck['sd'], ck['fmu'], ck['fsd'], ck['mask']
    mu, sd = g(mu), g(sd)
    SEQ = pad_time(g(cond['seq']), H)
    pts, pm = g(cond['pts']), g(cond['pm'])
    scenes = np.concatenate([split[s] for s in a.split.split(',')])
    tids = np.repeat(scenes, a.S)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    wm = None
    if a.wm:
        wck = torch.load(a.wm, map_location=dev)
        wa = wck['args']
        wm = C.WorldModel(tuple(wa['wm_hidden']), wa['n_ens'], wa['wm_mode']).to(dev)
        wm.load_state_dict(wck['wm']); wm.eval()
    CH = torch.zeros(len(tids), H, C.NQ, device=dev)
    T0 = torch.zeros(len(tids), dtype=torch.long, device=dev)
    Z0 = {}

    def cmd_fn(s, tid, t, rr):
        t0 = int(t[0])
        if t0 == 0:
            Z0['z'] = s[:, C.SL['op']][:, 2].clone()             # settled initial height (state before any step)
        if t0 % E == 0:
            f = (state_feats(s, refs, tid, t, Z0['z']) - fmu) / fsd * mask
            seq = windows(SEQ[tid], t, H)
            x0 = torch.zeros(len(tid), H, C.NQ, device=dev) if a.zero_noise else (
                None if a.temp == 1.0 else a.temp * torch.randn(len(tid), H, C.NQ, device=dev, generator=gen))
            N = a.n_cand
            if N > 1:                                             # N candidate chunks, world-model lookahead picks one
                rep = lambda x: x.repeat_interleave(N, 0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    x = m.sample(rep(seq), rep(pts[tid]), rep(pm[tid]), a.euler, gen, state=rep(f)).float()
                ch = x * sd + mu
                s_, tid_, t_ = rep(s), rep(tid), rep(t)
                cost = torch.zeros(len(s_), device=dev)
                for j in range(a.look or E):
                    tj = refs.at(tid_, t_ + j)
                    s_ = wm.step(s_, torch.clamp(refs.q_ref[tid_, tj] + ch[:, j], lo, hi), refs, tid_)
                    u = C.unpack(s_)
                    cost += (u['op'] - refs.op_ref[tid_, tj]).norm(dim=-1) + a.w_rot * C.rot_angle(
                        refs.oR_ref[tid_, tj] @ u['oR'].transpose(-1, -2))
                pick = cost.view(-1, N).argmin(1)
                x = ((ch - mu) / sd).view(-1, N, H, C.NQ)[torch.arange(len(tid), device=dev), pick]
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    x = m.sample(seq, pts[tid], pm[tid], a.euler, gen, state=f, x0=x0).float()
            CH[rr] = x * sd + mu
            T0[rr] = t
        return refs.q_ref[tid, refs.at(tid, t)] + CH[rr, t - T0[rr]]

    pool = simpool.SimPool(REFS, a.workers, a.slots, a.max_models)
    t0 = time.time()
    out = run(pool, refs, tids, lo, hi, cmd_fn, dev, ret_obj=True, ret_state=bool(a.states), act_noise=a.act_noise,
              noise_seed=a.seed + 1)
    pool.close()
    CM, LF, OP = out[:3]
    ok = success(LF, R['horizon'][tids])
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    U = np.concatenate([CM, np.repeat(CM[:, -1:], TP - CM.shape[1], 1)], 1)
    save = dict(tid=tids, k=np.tile(np.arange(a.S), len(scenes)), U=U, success=ok, max_lift=np.nanmax(LF, 1),
                OP=OP.astype(np.float16))
    if a.states:
        save.update(z0=out[4], succ_rows=np.where(ok)[0], ST=out[3][ok])
    np.savez(a.out + '.npz', **save)
    summ = dict(ckpt=a.ckpt, split=a.split, S=a.S, exec=E, zero_noise=a.zero_noise, temp=a.temp, act_noise=a.act_noise, wm=a.wm, n_cand=a.n_cand,
                look=a.look, sr=float(ok.mean()),
                sec=round(time.time() - t0))
    for sp in a.split.split(','):
        c = [ok[tids == s].sum() for s in split[sp]]
        summ[f'{sp}_pass'] = {k: pass_at(c, [a.S] * len(c), k) for k in (1, 2, 4, 8, 16, 32, 64) if k <= a.S}
    json.dump(summ, open(a.out + '.json', 'w'), indent=1)
    print(json.dumps(summ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'eval'])
    ap.add_argument('--data', default='runs/gnr/fly/seed_states.npz')
    ap.add_argument('--splits', default='train,train_aug')
    ap.add_argument('--per_scene_cap', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--H', type=int, default=16)
    ap.add_argument('--exec', type=int, default=8)
    ap.add_argument('--state', default='full', choices=['full', 'cmd'])
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--save_at', default='10000,20000')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--seed', type=int, default=0)
    # eval
    ap.add_argument('--ckpt', default='')
    ap.add_argument('--split', default='val')
    ap.add_argument('--S', type=int, default=8)
    ap.add_argument('--zero_noise', type=int, default=0)
    ap.add_argument('--temp', type=float, default=1.0, help='eval: latent temperature')
    ap.add_argument('--act_noise', type=float, default=0.0, help='eval: actuation noise (common.run)')
    ap.add_argument('--euler', type=int, default=10, help='eval: Euler steps per chunk')
    ap.add_argument('--wm', default='', help='eval: world model checkpoint for lookahead selection')
    ap.add_argument('--n_cand', type=int, default=1, help='eval: candidate chunks per replanning step')
    ap.add_argument('--look', type=int, default=0, help='eval: lookahead steps (0 = exec)')
    ap.add_argument('--w_rot', type=float, default=0.02, help='eval: lookahead cost weight of rotation error (m/rad)')
    ap.add_argument('--states', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--slots', type=int, default=32)
    ap.add_argument('--max_models', type=int, default=8)
    a = ap.parse_args()
    if a.mode == 'eval' and a.exec == 8 and '--exec' not in sys.argv:
        a.exec = 0                                                # use the checkpoint's
    (train if a.mode == 'train' else evaluate)(a)


if __name__ == '__main__':
    main()
