"""Train GNR: conditional flow matching (x_tau = (1 - tau) z0 + tau x1, tau ~ U[0,1], as in the paper) of the
normalised residual u - q_ref (or of u itself with --absolute 1) over the padded episode, on the successful seed
rollouts of the training scenes. Held-out flow loss on val seed successes is logged; EMA checkpoints are saved at
--save_at steps.

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 python scripts/gnr/train_gnr.py --out runs/gnr/v0
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from common import C, TP, build_model, load_scenes, q_ref_pad, seed_rows


def load_rows(files, R, splits, label, per_scene_cap, rng, fail_cap=0):
    """label: keep failures too (label models, --fail_mode lift|adp)."""
    """Training rows from collect.py files: successes (and with label models the failures) of the given splits.
    Returns tid, U (n,TP,26), lab (n,), OP (n,T,3) object positions (nan when a file has none)."""
    T, out = R['q_ref'].shape[1], dict(tid=[], U=[], lab=[], OP=[], ML=[])
    for f in files:
        Z = np.load(f)
        keep = np.isin(R['split'][Z['tid']], splits) & (Z['success'] | bool(label))
        out['tid'].append(Z['tid'][keep]); out['U'].append(Z['U'][keep]); out['lab'].append(Z['success'][keep])
        out['ML'].append(Z['max_lift'][keep].astype(np.float32) if 'max_lift' in Z else np.ones(keep.sum(), np.float32))
        out['OP'].append(Z['OP'][keep].astype(np.float32) if 'OP' in Z else np.full((keep.sum(), T, 3), np.nan,
                                                                                      np.float32))
    o = {k: np.concatenate(v) for k, v in out.items()}
    if per_scene_cap or fail_cap:                         # at most cap successes (and fail_cap failures) per scene
        sel = []
        for t in np.unique(o['tid']):
            for lab, cap in ((True, per_scene_cap), (False, fail_cap)):
                r = np.where((o['tid'] == t) & (o['lab'] == lab))[0]
                sel.append(rng.permutation(r)[:cap] if cap else r)
        sel = np.sort(np.concatenate(sel))
        o = {k: v[sel] for k, v in o.items()}
    return o['tid'], o['U'], o['lab'].astype(np.int64), o['OP'], o['ML']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed_dir', default='runs/gnr/seed')
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--save_at', default='5000,10000,20000')
    ap.add_argument('--bs', type=int, default=128)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--absolute', type=int, default=0)
    ap.add_argument('--splits', default='train,train_aug')
    ap.add_argument('--max_scenes', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default='', help='collect.py files (comma list) instead of the seed dir')
    ap.add_argument('--per_scene_cap', type=int, default=0, help='max successful rows per scene (0 = all)')
    ap.add_argument('--fail_cap', type=int, default=0, help='label models: max failed rows per scene (0 = all)')
    ap.add_argument('--label', type=int, default=0, help='success-label conditioning (CFG), uses failures too')
    ap.add_argument('--p_null', type=float, default=0.15)
    ap.add_argument('--world', type=int, default=0, help='joint world-action: also generate object offsets')
    ap.add_argument('--w_world', type=float, default=1.0)
    ap.add_argument('--fail_mode', default='none', choices=['none', 'lift', 'adp'],
                    help='use failed rollouts: lift = loss weight beta*clip(max_lift/0.1,0,1); adp = only at tau < tau0')
    ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--tau0', type=float, default=0.5, help='adp: failures enter the loss only for tau < tau0 (noisy end)')
    ap.add_argument('--ckpt_every', type=int, default=1000, help='resumable checkpoint (last.pt) period')
    ap.add_argument('--src_sigma', type=float, default=1.0,
                    help='flow source N(0, s^2) in the normalised residual space: 1 = GNR, 0.3 = bridge-like start '
                         'near q_ref, 0 = deterministic map from q_ref (regression)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)
    torch.manual_seed(a.seed)
    dev = os.environ.get('GNR_DEV', 'cuda')
    R, cond, stats = load_scenes()
    qr = q_ref_pad(R)

    def targets(splits, max_scenes=None):
        tid, U = seed_rows(R, a.seed_dir, splits, max_scenes, a.seed)
        D = U if a.absolute else U - qr[tid]
        return tid, D

    rng = np.random.default_rng(a.seed)
    if a.data:
        tid, U, LAB, OP, ML = load_rows(a.data.split(','), R, a.splits.split(','),
                                        a.label or a.fail_mode != 'none', a.per_scene_cap, rng, a.fail_cap)
        D = U if a.absolute else U - qr[tid]
        if a.world:                                       # object position offset from the recorded trajectory
            T = OP.shape[1]
            off = OP - R['obj_ref'][tid, :, :3, 3]
            off = np.concatenate([off, np.repeat(off[:, -1:], TP - T, 1)], 1)
            assert np.isfinite(off[cond['valid'][tid] > 0]).all(), 'world model needs object trajectories'
            D = np.concatenate([D, np.nan_to_num(off)], -1)
        print(f'rows {len(tid)} (success {int(LAB.sum())}) scenes {len(np.unique(tid))}', flush=True)
    else:
        tid, D = targets(a.splits.split(','), a.max_scenes or None)
        LAB = np.ones(len(tid), np.int64); ML = np.ones(len(tid), np.float32)
    v = cond['valid'][tid].astype(bool)
    mu, sd = D[v].mean(0), D[v].std(0) + 1e-4
    norm = lambda D, tid: np.where(cond['valid'][tid][..., None] > 0, (D - mu) / sd, 0).astype(np.float32)
    g = lambda x: torch.as_tensor(x, device=dev)
    seq, pts, pm, valid = g(cond['seq']), g(cond['pts']), g(cond['pm']), g(cond['valid'])
    X1, TID, LABT = g(norm(D, tid)), g(tid), g(LAB)
    if a.fail_mode == 'lift':     # successes weight 1, failures beta * how close they came to the 10 cm lift
        RW = g(np.where(LAB > 0, 1.0, a.beta * np.clip(ML / 0.10, 0, 1)).astype(np.float32))
    else:
        RW = torch.ones(len(tid), device=dev)
    FAIL = LABT == 0
    plain = not (a.world or a.label) and os.path.exists(os.path.join(a.seed_dir, 'seed.npz')) \
        and os.environ.get('GNR_DATA', 'dexycb') == 'dexycb'           # val flow loss needs the DexYCB seed rollouts
    if plain:
        vt, vD = targets(['val'])
        VX1, VTID = g(norm(vD, vt)), g(vt)
        print(f'train rows {len(tid)} scenes {len(np.unique(tid))}; val rows {len(vt)}', flush=True)
    cw = torch.ones(D.shape[-1], device=dev)
    cw[C.NQ:] = a.w_world

    model = build_model(vars(a)).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-6)
    print('params %.2fM' % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)

    def loss_fn(m, x1, t_ids, gen=None, lab=None, rw=None, fail=None):
        x0 = a.src_sigma * torch.randn(x1.shape, device=dev, generator=gen)
        tau = torch.rand(x1.shape[0], device=dev, generator=gen)
        rw = torch.ones(x1.shape[0], device=dev) if rw is None else rw
        if a.fail_mode == 'adp' and fail is not None:  # failures only supervise the high-noise part of the flow
            rw = rw * (~(fail & (tau >= a.tau0))).float()
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
        if m.lab is not None:
            drop = torch.rand(lab.shape, device=dev, generator=gen) < a.p_null
            lab = torch.where(drop, torch.full_like(lab, m.n_label), lab)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            v_ = m(xt, tau, seq[t_ids], m.cond(pts[t_ids], pm[t_ids], lab)).float()
        vw = valid[t_ids] * rw[:, None]
        w = vw[..., None] * cw
        return (((v_ - (x1 - x0)) ** 2) * w).sum() / (vw.sum() * cw.sum()).clamp_min(1.0)

    @torch.no_grad()
    def val_loss(m):
        gen = torch.Generator(device=dev).manual_seed(0)
        if not plain:
            return float('nan')
        return float(np.mean([loss_fn(m, VX1[i:i + 512], VTID[i:i + 512], gen).item()
                              for i in range(0, len(VTID), 512)]))

    save_at = {int(x) for x in a.save_at.split(',')}
    t0, hist, run_l, start = time.time(), [], [], 1
    last = os.path.join(a.out, 'last.pt')
    if os.path.exists(last):                              # resume after preemption / requeue
        st = torch.load(last, map_location=dev)
        model.load_state_dict(st['model']); ema.load_state_dict(st['ema']); opt.load_state_dict(st['opt'])
        hist, start = st['hist'], st['step'] + 1
        torch.manual_seed(a.seed * 1000 + st['step'])
        print(f'resumed at step {st["step"]}', flush=True)
    for step in range(start, a.steps + 1):
        idx = torch.randint(0, len(TID), (a.bs,), device=dev)
        loss = loss_fn(model, X1[idx], TID[idx], lab=LABT[idx], rw=RW[idx], fail=FAIL[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - a.ema)
        run_l.append(loss.item())
        if step % 1000 == 0:
            rec = dict(step=step, loss=float(np.mean(run_l)), val=val_loss(ema), min=round((time.time() - t0) / 60, 1))
            run_l = []
            hist.append(rec); print(json.dumps(rec), flush=True)
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        if step in save_at:
            torch.save(dict(model=ema.state_dict(), stats=stats, mu=mu, sd=sd, args=vars(a), step=step),
                       os.path.join(a.out, f'ema_{step}.pt'))
        if step % a.ckpt_every == 0 and step < a.steps:
            torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                            hist=hist), last + '.tmp')
            os.replace(last + '.tmp', last)
    if os.path.exists(last):
        os.remove(last)


if __name__ == '__main__':
    main()
