"""Closed-loop policy rollouts in MuJoCo with many simulator worker processes and one batched GPU policy.

Each worker owns one Episode + KeypointController at a time. Every replanning step the main process gathers the
observations of all active workers, builds a DexYCB-style batch (exactly the training-time normalisation: wrist-
centred, table orientation, right hand), predicts a keypoint chunk with the policy, and sends each worker the first
`exec_k` frames to execute through the controller.
"""
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
import torch

from ..wam.data import K_HIST, N_OBJ, N_PTS

CTRL_DEFAULT = dict(closure=0.3, pinch=0.01, friction=1.5, solref=(0.005, 1), hand_kp=3.0, adapter=0.10,
                    keepout=float(os.environ.get('SPARROW_KEEPOUT', 0.0)),
                    arm_obj_collision=os.environ.get('SPARROW_ARM_OBJ', '1') == '1',
                    finger_scale=float(os.environ.get('SPARROW_FINGER_SCALE', 1.0)))


def open_fingers(h, s):
    """Scale the 20 finger keypoints of a full human hand (21,3) about the palm centre (s > 1 opens the hand)."""
    if s == 1.0:
        return h
    h = h.copy()
    palm = h[[0, 5, 9, 13, 17]].mean(0)
    h[1:] = palm + s * (h[1:] - palm)
    return h


# ----------------------------------------------------------------------------- tasks
def make_tasks(data, split_subjects, right_only=True, start_offset=3):
    """One task per sequence: objects at their first-frame poses, target index, initial human hand history."""
    d = data
    tasks = []
    for si in range(len(d['names'])):
        if d['subject'][si] not in split_subjects or (right_only and d['side'][si] != 0):
            continue
        a, b = d['offsets'][si], d['offsets'][si + 1]
        valid = np.where(d['valid'][a:b])[0]
        t0 = valid[0] + start_offset
        if t0 + 20 >= b - a:
            continue
        objs = []
        for k in range(d['n_obj'][si]):
            M = np.eye(4); M[:3, :3] = d['obj_R'][a, k]; M[:3, 3] = d['obj_t'][a, k]
            objs.append((int(d['obj_ids'][si, k]), M))
        hist = d['joints'][a + t0 - K_HIST + 1:a + t0 + 1].astype(np.float64)        # (K,21,3) GT human history
        tasks.append(dict(si=int(si), name=str(d['names'][si]), objects=objs, target=int(d['grasp'][si]), start=int(a + t0),
                          hist=hist, horizon=int((b - a) - t0) + 30, ids=d['obj_ids'][si].astype(np.int64)))
    return tasks


# ----------------------------------------------------------------------------- worker
def _worker(conn, ctrl_cfg, render, history='robot'):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from . import env, controller, retarget
    ep = ctrl = None
    while True:
        msg = conn.recv()
        try:
            if msg[0] == 'close':
                break
            if msg[0] == 'reset':
                task, video = msg[1], msg[2]
                if ep is not None:
                    ep.close()
                ep = env.Episode(task['objects'], task['target'], hand_kp=ctrl_cfg['hand_kp'],
                                 friction=ctrl_cfg['friction'], adapter=ctrl_cfg['adapter'],
                                 solref=list(ctrl_cfg['solref']) if ctrl_cfg['solref'] else None,
                                 arm_obj_collision=ctrl_cfg['arm_obj_collision'],
                                 render=(480, 360) if (video and render) else None)
                ctrl = controller.KeypointController(ep, squeeze=0.0, closure=ctrl_cfg['closure'],
                                                     pinch=ctrl_cfg['pinch'], keepout=ctrl_cfg['keepout'])
                idx = list(range(21))
                fs = ctrl_cfg.get('finger_scale', 1.0)
                q0 = ctrl(open_fingers(task['hist'][-1], fs), idx)
                ep.reset(q0)
                ctrl.q = ep.q()
                hist_h = [h for h in task['hist']]                       # human-space hand history
                hist_pose = [np.stack([ep.obj_pose(k) for k in range(len(task['objects']))])] * K_HIST
                state = dict(hist_h=hist_h, hist_pose=hist_pose, steps=0, horizon=task['horizon'],
                             robot_kp=[], traj_q=[ep.q()])
                conn.send(('obs', _obs(state)))
            elif msg[0] == 'exec':
                chunk, idx = msg[1], msg[2]
                for kp in chunk:
                    # commanded human keypoints; joints the route does not predict keep their last value
                    h = state['hist_h'][-1].copy(); h[idx] = kp
                    # the controller tracks a slightly opened hand (fs > 1); the model's history keeps the human one
                    q = ctrl(open_fingers(h, fs)[idx], idx) if fs != 1.0 else ctrl(kp, idx)
                    if history == 'intent':
                        state['intent'] = h
                    ep.step(q)
                    state['steps'] += 1
                    rk = ep.keypoints()
                    state['robot_kp'].append(rk.copy())
                    state['traj_q'].append(ep.q())
                    state['hist_h'].append(state['intent'] if history == 'intent' else retarget.robot_to_human(rk))
                    state['hist_pose'].append(np.stack([ep.obj_pose(k) for k in range(len(ep.objects))]))
                    if state['steps'] >= state['horizon']:
                        break
                done = state['steps'] >= state['horizon']
                if done:
                    ok, lift = ep.success()
                    info = dict(success=ok, max_lift=lift, final_lift=float(ep.heights[-1]),
                                arm_hits=int(ep.arm_hits), robot_kp=np.array(state['robot_kp']),
                                human_kp=np.array(state['hist_h'][K_HIST:]), obj_pose=np.array(state['hist_pose']),
                                q=np.array(state['traj_q']), frames=ep.frames if ep.renderer is not None else None)
                    conn.send(('done', info))
                else:
                    conn.send(('obs', _obs(state)))
        except Exception:  # noqa: BLE001
            conn.send(('error', traceback.format_exc()))


def _obs(state):
    return dict(hist=np.stack(state['hist_h'][-K_HIST:]), pose_now=state['hist_pose'][-1],
                pose_prev=state['hist_pose'][-K_HIST], steps=state['steps'])


def perturb_keypoints(kp, pert, center):
    """Apply a demo perturbation to human keypoints (..., 21, 3): rotate about the vertical axis through `center`
    by pert['rz'], translate by pert['dp'], scale the fingers about the palm centre by pert['sf']."""
    kp = np.asarray(kp, np.float64).copy()
    if pert.get('sf', 1.0) != 1.0:
        palm = kp[..., [0, 5, 9, 13, 17], :].mean(-2, keepdims=True)
        fingers = np.arange(1, 21)
        kp[..., fingers, :] = palm + pert['sf'] * (kp[..., fingers, :] - palm)
    c, s_ = np.cos(pert.get('rz', 0.0)), np.sin(pert.get('rz', 0.0))
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    kp = (kp - center) @ R.T + center + np.asarray(pert.get('dp', np.zeros(3)))
    return kp


class GTPolicy:
    """'Policy' that replays the recorded human keypoints (ground-truth replay through the same controller)."""
    idx = list(range(21))

    def __init__(self, data, H=16):
        self.J, self.H = data['joints'], H
        self.off = data['offsets']

    def predict(self, obs_list, tasks):
        out = []
        for ob, t in zip(obs_list, tasks):
            end = self.off[t['si'] + 1] - 1
            fr = np.minimum(t['start'] + ob['steps'] + 1 + np.arange(self.H), end)
            kp = self.J[fr]
            if t.get('perturb'):
                kp = perturb_keypoints(kp, t['perturb'], t['objects'][t['target']][1][:3, 3])
            out.append(kp)
        return np.stack(out)


# ----------------------------------------------------------------------------- batching
class PolicyAdapter:
    """Builds training-format batches from simulator observations and maps predictions back to the table frame."""

    def __init__(self, model, route, can_pts, device='cuda', steps=None, n_samples=1, select=None, succ_w=None,
                 explore=0.0, critic=None, fixed_noise=None, rtc=0.0, temp=1.0):
        self.m, self.route, self.dev = model, route, device
        self.rtc = rtc                  # route D: inpainting weight toward the previous chunk's unexecuted tail
        if hasattr(model, 'temp'):
            model.temp = temp
        self.explore = explore          # std (m) of a per-chunk, per-keypoint offset added to predictions (collection)
        self.n_samples, self.select = n_samples, select
        self.critic = critic
        self.fixed_noise = fixed_noise      # (H, dx) initial flow noise shared by every sample (golden-ticket search)
        if select == 'geom':
            d = np.load('/scratch/sy3535/code/SparrowWAM/data/dexycb_proc/ycb_surface.npz')
            self.surf = torch.tensor(d['pts'][:, ::4], dtype=torch.float32, device=device)
            self.nrm = torch.tensor(d['normals'][:, ::4], dtype=torch.float32, device=device)
        if succ_w is not None and hasattr(model, 'succ_w'):
            model.succ_w = succ_w
        self.can = torch.tensor(can_pts[:, :N_PTS], dtype=torch.float32, device=device)
        self.steps = steps
        self.idx = dict(A=[0, 4, 8, 12, 16, 20], B=list(range(21)), C=[0, 4, 8, 12, 16, 20, 2, 5, 9, 13],
                        D=[0, 4, 8, 12, 16, 20, 2, 5, 9, 13])[route]
        if route == 'A':
            self.idx = list(model.kp)       # 6 or 10 keypoints

    def batch(self, obs_list, tasks):
        B = len(obs_list)
        hist = torch.tensor(np.stack([o['hist'] for o in obs_list]), dtype=torch.float32, device=self.dev)
        o = hist[:, -1, 0][:, None, None]                                        # wrist at t
        ids = np.zeros((B, N_OBJ), np.int64)
        Rn = np.tile(np.eye(3), (B, N_OBJ, 1, 1)); Tn = np.zeros((B, N_OBJ, 3))
        Rp = Rn.copy(); Tp = Tn.copy()
        target = np.zeros((B, N_OBJ), bool)
        for i, (ob, t) in enumerate(zip(obs_list, tasks)):
            n = len(t['objects'])
            ids[i, :n] = [x[0] for x in t['objects']]
            Rn[i, :n] = ob['pose_now'][:, :3, :3]; Tn[i, :n] = ob['pose_now'][:, :3, 3]
            Rp[i, :n] = ob['pose_prev'][:, :3, :3]; Tp[i, :n] = ob['pose_prev'][:, :3, 3]
            target[i, t['target']] = True
        f = lambda x: torch.tensor(x, dtype=torch.float32, device=self.dev)
        idt = torch.tensor(ids, device=self.dev)
        can = self.can[idt]                                                     # (B,6,P,3)
        pn = torch.einsum('boij,bopj->bopi', f(Rn), can) + f(Tn)[:, :, None]
        pp = torch.einsum('boij,bopj->bopi', f(Rp), can) + f(Tp)[:, :, None]
        H = self.m.H
        b = dict(hist=hist - o, pts_now=pn - o, pts_prev=pp - o,
                 obj_mask=idt > 0, target=torch.tensor(target, device=self.dev), cat=idt,
                 fut=torch.zeros(B, H, 21, 3, device=self.dev),
                 pts_fut=torch.zeros(B, H, N_OBJ, N_PTS, 3, device=self.dev))
        return b, o

    def prefix(self, b, o, obs_list):
        """Previous chunk tail (table frame, 'prev' in the observation) -> route-D output units + per-frame weights."""
        B, H = len(obs_list), self.m.H
        pre = torch.zeros(B, H, len(self.idx), 3, device=self.dev)
        pw = torch.zeros(B, H, device=self.dev)
        for i, ob in enumerate(obs_list):
            q = ob.get('prev')
            if q is None:
                continue
            n = min(len(q), H)
            pre[i, :n] = torch.as_tensor(q[:n], dtype=torch.float32, device=self.dev)
            pw[i, :n] = self.rtc * torch.linspace(1, 0, n + 1, device=self.dev)[:n]
        pre = pre - o - self.m._anchor(b)
        return pre.flatten(2), pw

    @staticmethod
    def coherence_score(p, obs_list):
        """Bidirectional-decoding backward coherence: p (N,B,H,K,3) candidates -> -mean distance (N,B) to the previous
        chunk's unexecuted tail ('prev' in the observation, same frames); 0 when there is no previous chunk."""
        N, B = p.shape[:2]
        sc = torch.zeros(N, B)
        for i, ob in enumerate(obs_list):
            q = ob.get('prev')
            if q is None:
                continue
            q = torch.as_tensor(q, dtype=p.dtype)
            n = min(len(q), p.shape[2])
            w = torch.linspace(1, 0.2, n)[:, None]
            sc[:, i] = -((p[:, i, :n] - q[:n]).norm(dim=-1) * w).mean((1, 2))
        return sc

    @torch.no_grad()
    def critic_score(self, p, obs_list, tasks):
        """p (N,B,H,K,3) table-frame candidates -> critic logits (N,B)."""
        b, o = self.batch(obs_list, tasks)
        pos = [self.idx.index(k) for k in (0, 4, 8, 12, 16, 20)]
        out = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for n in range(p.shape[0]):
                out.append(self.critic(b, p[n][:, :, pos] - o).float())
        return torch.stack(out)

    def geom_score(self, p, obs_list, tasks):
        """p (N,B,H,K,3) table-frame candidates -> score (N,B): fingertips of the last frame close to, but not
        inside, the target object's surface (surface samples + normals at the observed pose)."""
        tip_pos = [self.idx.index(k) for k in (4, 8, 12, 16, 20) if k in self.idx]
        N, B = p.shape[:2]
        sc = torch.zeros(N, B, device=p.device)
        for i, (ob, t) in enumerate(zip(obs_list, tasks)):
            oid = t['objects'][t['target']][0]
            T = torch.tensor(ob['pose_now'][t['target']], dtype=torch.float32, device=p.device)
            S = self.surf[oid] @ T[:3, :3].T + T[:3, 3]; Nn = self.nrm[oid] @ T[:3, :3].T
            tips = p[:, i, -1, tip_pos]                                            # (N,5,3)
            dist = torch.cdist(tips, S[None].expand(N, -1, -1))
            j = dist.argmin(-1)
            sd = ((tips - S[j]) * Nn[j]).sum(-1)                                  # (N,5)
            sc[:, i] = -(sd.clamp_min(0)).mean(-1) - 3 * (-sd - 0.01).clamp_min(0).mean(-1)
        return sc

    @torch.no_grad()
    def predict(self, obs_list, tasks):
        if self.n_samples > 1 and self.select:
            cands = torch.stack([torch.tensor(self._predict(obs_list, tasks)) for _ in range(self.n_samples)])
            if self.select == 'critic':
                sc = self.critic_score(cands.to(self.dev), obs_list, tasks)
            elif self.select == 'coherence':
                sc = self.coherence_score(cands, obs_list)
            else:
                sc = self.geom_score(cands.to(self.dev), obs_list, tasks)
            best = sc.argmax(0).cpu()
            return cands[best, torch.arange(cands.shape[1])].numpy()
        return self._predict(obs_list, tasks)

    @torch.no_grad()
    def _predict(self, obs_list, tasks):
        b, o = self.batch(obs_list, tasks)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if self.fixed_noise is not None:
                nz = torch.as_tensor(self.fixed_noise, dtype=torch.float32, device=self.dev)[None].expand(
                    b['hist'].shape[0], -1, -1).contiguous()
                p = self.m.decode(b, self.m.sample(b, self.steps, noise=nz))[0]
            elif self.route == 'D' and self.rtc > 0:
                pre, pw = self.prefix(b, o, obs_list)
                p = self.m.decode(b, self.m.sample(b, self.steps, prefix=pre, prefix_w=pw))[0]
            elif self.route in 'BD' and self.steps is not None:
                p = self.m.decode(b, self.m.sample(b, self.steps))[0]
            elif self.route == 'C':
                p = self.m(b)[0]
            elif self.route == 'D':
                p = self.m.decode(b, self.m.sample(b))[0]
            else:
                p = self.m.predict(b)
        p = p.float() + o                                                       # (B,H,K,3) table frame
        if self.explore > 0:
            p = p + self.explore * torch.randn(p.shape[0], 1, p.shape[2], 3, device=p.device)
        return p.cpu().numpy()


# ----------------------------------------------------------------------------- driver
def run_rollouts(policy, tasks, n_workers=32, exec_k=4, ctrl_cfg=None, video_ids=(), render=True, log=print,
                 history='robot', trace=False, blend=0.0):
    """policy: PolicyAdapter (or any object with .predict(obs_list, tasks) -> (B,H,K,3) and .idx).
    blend: weight on the previous chunk's unexecuted tail where it overlaps the new chunk (linearly decaying from
    `blend` at the first overlapping frame to 0), i.e. temporal ensembling of consecutive chunks.
    Returns list of info dicts (same order as tasks); 'disc' = mean keypoint jump (m) between the new chunk and the
    previous chunk's prediction for the same frames."""
    ctrl_cfg = dict(CTRL_DEFAULT, **(ctrl_cfg or {}))
    ctx = mp.get_context('spawn')
    pipes, procs = [], []
    for _ in range(min(n_workers, len(tasks))):
        a, b = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(b, ctrl_cfg, render, history), daemon=True)
        p.start(); pipes.append(a); procs.append(p)
    results = [None] * len(tasks)
    traces = [[] for _ in tasks] if trace else None
    last, disc = {}, [[] for _ in tasks]
    queue = list(range(len(tasks)))
    active = {}                                                                 # worker -> task index
    obs = {}
    t0 = time.time()

    def start(w):
        if not queue:
            return False
        ti = queue.pop(0)
        active[w] = ti
        pipes[w].send(('reset', tasks[ti], ti in video_ids))
        return True

    for w in range(len(pipes)):
        start(w)
    from multiprocessing.connection import wait as mp_wait
    pipe_idx = {id(pp): w for w, pp in enumerate(pipes)}
    while active:
        # serve whichever workers have replied (no lock-step barrier); batch the ready ones for the policy
        ready_conns = mp_wait([pipes[w] for w in active], timeout=None)
        time.sleep(0.002)
        ready_conns = mp_wait([pipes[w] for w in active], timeout=0) or ready_conns
        ready = []
        for c in ready_conns:
            w = pipe_idx[id(c)]
            ti = active[w]
            kind, payload = c.recv()
            if kind == 'obs':
                obs[w] = payload; ready.append(w)
            elif kind == 'done':
                results[ti] = payload; del active[w]
                start(w)                                   # its first observation arrives later via wait()
            else:
                raise RuntimeError(payload)
        if not ready:
            continue
        for w in ready:
            if active[w] in last:
                obs[w]['prev'] = last[active[w]][exec_k:]
        preds = policy.predict([obs[w] for w in ready], [tasks[active[w]] for w in ready])
        for w, p in zip(ready, preds):
            ti = active[w]
            if ti in last:
                q = last[ti][exec_k:]
                n = min(len(q), len(p))
                disc[ti].append(float(np.linalg.norm(p[:n] - q[:n], axis=-1).mean()))
                if blend > 0:
                    wt = (blend * np.linspace(1, 0, n, endpoint=False))[:, None, None]
                    p = p.copy(); p[:n] = wt * q[:n] + (1 - wt) * p[:n]
            last[ti] = p
            if trace:
                traces[active[w]].append(dict(obs=obs[w], chunk=p.astype(np.float32)))
            pipes[w].send(('exec', p[:exec_k], policy.idx))
        n_done = sum(r is not None for r in results)
        if n_done and n_done % 50 == 0:
            log(f'{n_done}/{len(tasks)} done ({time.time() - t0:.0f}s)')
    for pp in pipes:
        pp.send(('close',))
    for p in procs:
        p.join(timeout=5)
    for r, d in zip(results, disc):
        r['disc'] = float(np.mean(d)) if d else 0.0
    if trace:
        for r, tr in zip(results, traces):
            r['trace'] = tr
    return results
