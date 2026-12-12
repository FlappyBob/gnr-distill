"""Noise-space policy optimisation for a frozen flow policy (DSRL idea, GRPO-style on-policy update).

The flow policy (route D or B) is frozen. A small network mu(s) on the policy's own frozen scene features shifts the
initial flow noise: w ~ N(mu(s), sigma^2 I), chunk = flow(w | s). Each iteration rolls out G episodes per train
scene; the reward is success (+ partial credit for lift height); advantages are group-relative per scene; the update
is REINFORCE on log N(w; mu(s), sigma^2 I) for every replanning decision. mu is initialised to zero, so iteration 0 is
exactly the base policy.

MUJOCO_GL=egl python scripts/sim/noise_grpo.py --run runs/night/D_lam01_s0 --out runs/grpo/D_s0 --iters 15
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
import flywheel as fw  # noqa: E402
from sparrowwam.sim import rollout  # noqa: E402
from eval_physics import load_run  # noqa: E402


class NoiseNet(nn.Module):
    def __init__(self, d_in, H, dx, hidden=256):
        super().__init__()
        self.H, self.dx = H, dx
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, H * dx))
        self.max_mu = 1.5
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, f):
        return self.max_mu * torch.tanh(self.net(f).view(-1, self.H, self.dx) / self.max_mu)


class SteeredAdapter(rollout.PolicyAdapter):
    """PolicyAdapter whose flow noise comes from N(mu(s), sigma^2 I); logs (features, noise) per decision."""

    def __init__(self, model, route, can, noise_net, sigma=1.0, steps=2, greedy=False):
        super().__init__(model, route, can, steps=steps)
        self.nn, self.sigma, self.greedy = noise_net, sigma, greedy
        self.log = []

    def features(self, b):
        enc = self.m.encm if self.route == 'D' else None
        h, _, pad, _ = enc.tokens(b)
        keep = (~pad).float()[..., None]
        return ((h * keep).sum(1) / keep.sum(1)).float()

    @torch.no_grad()
    def _predict(self, obs_list, tasks):
        b, o = self.batch(obs_list, tasks)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            f = self.features(b)
        mu = self.nn(f)
        w = mu if self.greedy else mu + self.sigma * torch.randn_like(mu)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = self.m.decode(b, self.m.sample(b, self.steps, noise=w))[0]
        for t, fi, wi in zip(tasks, f.cpu(), w.cpu()):
            self.log.append((t['uid'], fi, wi))
        return (p.float() + o).cpu().numpy()


def run_iter(model, args, can, noise_net, tasks, sigma, steps, exec_k, workers, greedy=False):
    ad = SteeredAdapter(model, args['route'], can, noise_net, sigma=sigma, steps=steps, greedy=greedy)
    res = rollout.run_rollouts(ad, tasks, n_workers=workers, exec_k=exec_k, history='intent', render=False,
                               log=lambda m: None)
    return res, ad.log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=15)
    ap.add_argument('--G', type=int, default=4)
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--mu_reg', type=float, default=0.01)
    ap.add_argument('--lift_bonus', type=float, default=0.5)
    ap.add_argument('--steps', type=int, default=2)
    ap.add_argument('--exec_k', type=int, default=4)
    ap.add_argument('--workers', type=int, default=96)
    ap.add_argument('--eval_every', type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = dict(np.load(f'{fw.REPO}/data/dexycb_proc/dexycb.npz'))
    model, args = load_run(a.run)
    for p in model.parameters():
        p.requires_grad_(False)
    train = rollout.make_tasks(data, fw.TRAIN)
    test = rollout.make_tasks(data, fw.TEST)
    d_feat = model.encm.enc.norm.normalized_shape[0]
    noise_net = NoiseNet(d_feat, model.H, model.dx).cuda()
    opt = torch.optim.Adam(noise_net.parameters(), lr=a.lr)
    hist = []
    L = os.path.join(a.out, 'log.txt')

    def evaluate(it):
        tt = [dict(t, uid=f'test{i}_{r}') for i, t in enumerate(test) for r in range(3)]
        res, _ = run_iter(model, args, data['can_pts'], noise_net, tt, a.sigma, a.steps, a.exec_k, a.workers)
        sr = float(np.mean([r['success'] for r in res]))
        res_g, _ = run_iter(model, args, data['can_pts'], noise_net, [dict(t, uid=f'g{i}') for i, t in enumerate(test)],
                            a.sigma, a.steps, a.exec_k, a.workers, greedy=True)
        srg = float(np.mean([r['success'] for r in res_g]))
        fw.log(f'iter {it}: TEST SR sampled {sr:.3f} (n={len(res)}), greedy-mean noise {srg:.3f} (n={len(res_g)})', L)
        return sr, srg

    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            sr, srg = evaluate(it)
            hist.append(dict(iter=it, test=sr, test_greedy=srg))
            torch.save(noise_net.state_dict(), os.path.join(a.out, f'noise_net_it{it}.pt'))
        if it == a.iters:
            break
        t0 = time.time()
        tasks = [dict(t, uid=f'{it}_{i}_{g}', scene=i) for i, t in enumerate(train) for g in range(a.G)]
        res, log = run_iter(model, args, data['can_pts'], noise_net, tasks, a.sigma, a.steps, a.exec_k, a.workers)
        R = {}
        for t, r in zip(tasks, res):
            R[t['uid']] = float(r['success']) + a.lift_bonus * min(max(r['max_lift'], 0) / 0.10, 1.0) * (not r['success'])
        # group-relative advantages per scene
        by_scene = {}
        for t in tasks:
            by_scene.setdefault(t['scene'], []).append(R[t['uid']])
        stats = {k: (np.mean(v), np.std(v) + 1e-6) for k, v in by_scene.items()}
        A = {t['uid']: (R[t['uid']] - stats[t['scene']][0]) / stats[t['scene']][1] for t in tasks}
        F = torch.stack([x[1] for x in log]).cuda(); W = torch.stack([x[2] for x in log]).cuda()
        Adv = torch.tensor([A[x[0]] for x in log], device='cuda')
        keep = Adv.abs() > 1e-6
        F, W, Adv = F[keep], W[keep], Adv[keep]
        for _ in range(a.epochs):
            perm = torch.randperm(len(F), device='cuda')
            for i in range(0, len(F), 1024):
                j = perm[i:i + 1024]
                mu = noise_net(F[j])
                logp = -0.5 * ((W[j] - mu) ** 2).sum((1, 2)) / a.sigma ** 2
                loss = -(Adv[j] * logp).mean() / (model.H * model.dx) + a.mu_reg * (mu ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        sr_tr = float(np.mean([r['success'] for r in res]))
        fw.log(f'iter {it + 1}: train SR {sr_tr:.3f} over {len(res)} rollouts, decisions {len(F)}, '
               f'|mu| {noise_net(F[:512]).abs().mean().item():.3f} [{time.time() - t0:.0f}s]', L)
        hist.append(dict(iter=it + 1, train=sr_tr))
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
