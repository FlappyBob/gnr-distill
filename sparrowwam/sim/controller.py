"""Keypoint controller shared by ground-truth replay and every policy: human keypoints for the next control step ->
UR10e + Wuji joint targets.

1. object-relative re-anchoring (optional): keypoints recorded relative to the target object's *recorded* pose are
   moved with the object's *current* sim pose (only when the reference pose is known, i.e. GT replay);
2. scale about the wrist (human -> robot hand size);
3. contact-aware squeeze: fingertip (and DIP) targets within `contact_dist` of the target object's surface are pushed
   `squeeze` metres inside along the inward normal, so position-controlled fingers produce grip force;
4. whole-body keypoint IK, warm-started from the previous target.
"""
import numpy as np
from scipy.spatial import cKDTree

from .retarget import KeypointIK, scale_keypoints

SURF = '/scratch/sy3535/code/SparrowWAM/data/dexycb_proc/ycb_surface.npz'
TIPS = [4, 8, 12, 16, 20]
DIPS = [3, 7, 11, 15, 19]
_surf = None


def surface():
    global _surf
    if _surf is None:
        d = np.load(SURF)
        _surf = (d['pts'], d['normals'])
    return _surf


class KeypointController:
    def __init__(self, ep, squeeze=0.015, contact_dist=0.02, squeeze_dips=True, clearance=0.12, w_clear=2.0,
                 closure=0.0, closure_rate=2.0, closure_dist=0.025, closure_min_tips=2, pinch=0.0, pinch_rate=0.15,
                 keepout=0.0):
        self.ep = ep
        # approach keep-out: before the grasp gate is on, finger keypoint targets closer than `keepout` to the target
        # object's surface (or inside it) are moved out to `keepout` along the surface normal (no pushing on approach)
        self.keepout = keepout
        # pinch squeeze: once the grasp gate is on, move every near fingertip target towards the centroid of the
        # near fingertips by up to `pinch` metres (ramped at pinch_rate m/s): opposing grip forces for any grasp type
        self.pinch, self.pinch_rate, self.pinch_amt = pinch, pinch_rate, 0.0
        # contact-gated closure (as in Dexterous Point Policy): once the thumb and >= closure_min_tips other robot
        # fingertips are within closure_dist of the target surface, ramp an extra flexion offset (rad) into all
        # finger flexion joints at closure_rate rad/s, up to `closure`; released when contact is lost.
        self.closure, self.closure_rate, self.closure_dist = closure, closure_rate, closure_dist
        self.closure_min_tips = closure_min_tips
        self.offset = 0.0
        self.flex = np.array([i for i, n in enumerate(ep.r_joint_names) if any(k in n for k in
                              ('mcp_flex', '_pip', '_dip', 'thumb_mcp', 'thumb_ip', 'thumb_cmc_flex'))])
        self.ik = KeypointIK(ep.m, ep.r, clearance=clearance, w_clear=w_clear)
        self.squeeze, self.contact_dist, self.squeeze_dips = squeeze, contact_dist, squeeze_dips
        P, N = surface()
        oid = ep.objects[ep.target_k][0]
        self.pts_c, self.nrm_c = P[oid], N[oid]
        self.tree = cKDTree(self.pts_c)
        self.q = None
        self.last_contact = np.zeros(5, bool)

    def reanchor(self, kp, T_ref):
        """Express kp relative to the recorded object pose T_ref, re-apply with the current sim pose."""
        T_sim = self.ep.obj_pose(self.ep.target_k)
        M = T_sim @ np.linalg.inv(T_ref)
        return kp @ M[:3, :3].T + M[:3, 3]

    def adjust(self, tg, idx):
        """Squeeze: push targets that are near/inside the target object's surface further inside."""
        if self.squeeze <= 0:
            return tg
        T = self.ep.obj_pose(self.ep.target_k)
        R, t = T[:3, :3], T[:3, 3]
        which = [j for j, k in enumerate(idx) if k in TIPS or (self.squeeze_dips and k in DIPS)]
        if not which:
            return tg
        local = (tg[which] - t) @ R                                   # into the object frame
        dist, nn = self.tree.query(local)
        n = self.nrm_c[nn]
        sd = ((local - self.pts_c[nn]) * n).sum(-1)                   # signed distance (outside > 0)
        close = sd < self.contact_dist
        local[close] -= n[close] * (self.squeeze + np.clip(sd[close], 0, None))[:, None]
        out = tg.copy()
        out[which] = local @ R.T + t
        tip_mask = np.array([idx[j] in TIPS for j in which])
        self.last_contact = close[tip_mask] if tip_mask.any() else self.last_contact
        return out

    def tip_distances(self):
        """Signed distance of the 5 actual robot fingertips to the target object's surface (m)."""
        T = self.ep.obj_pose(self.ep.target_k)
        tips = self.ep.keypoints()[TIPS]
        local = (tips - T[:3, 3]) @ T[:3, :3]
        _, nn = self.tree.query(local)
        return ((local - self.pts_c[nn]) * self.nrm_c[nn]).sum(-1)

    def gate(self):
        sd = self.tip_distances()
        near = sd < self.closure_dist
        self.near = near
        return bool(near[0] and near[1:].sum() >= self.closure_min_tips)

    def closure_offset(self, grasping):
        if self.closure <= 0:
            return 0.0
        dt = 1.0 / 30
        self.offset = min(self.closure, self.offset + self.closure_rate * dt) if grasping else \
            max(0.0, self.offset - 2 * self.closure_rate * dt)
        return self.offset

    def pinch_targets(self, tg, idx, grasping):
        if self.pinch <= 0:
            return tg
        dt = 1.0 / 30
        self.pinch_amt = min(self.pinch, self.pinch_amt + self.pinch_rate * dt) if grasping else \
            max(0.0, self.pinch_amt - 2 * self.pinch_rate * dt)
        if self.pinch_amt <= 0:
            return tg
        pos = {k: j for j, k in enumerate(idx)}
        tips = [pos[k] for k, n in zip(TIPS, self.near) if n and k in pos]
        if len(tips) < 2:
            return tg
        c = tg[tips].mean(0)
        out = tg.copy()
        for j in tips:
            v = c - tg[j]
            L = np.linalg.norm(v)
            if L > 1e-6:
                out[j] = tg[j] + v / L * min(self.pinch_amt, 0.8 * L)
        return out

    def keepout_targets(self, tg, idx):
        T = self.ep.obj_pose(self.ep.target_k)
        R, t = T[:3, :3], T[:3, 3]
        which = [j for j, k in enumerate(idx) if k != 0]
        local = (tg[which] - t) @ R
        _, nn = self.tree.query(local)
        n = self.nrm_c[nn]
        sd = ((local - self.pts_c[nn]) * n).sum(-1)
        bad = sd < self.keepout
        if not bad.any():
            return tg
        local[bad] += n[bad] * (self.keepout - sd[bad])[:, None]
        out = tg.copy()
        out[which] = local @ R.T + t
        return out

    def __call__(self, kp, idx, T_ref=None):
        """kp (K,3) human keypoints (table frame) for indices idx; returns joint targets (26,)."""
        kp = np.asarray(kp, np.float64)
        if T_ref is not None:
            kp = self.reanchor(kp, T_ref)
        tg = self.adjust(scale_keypoints(kp, idx), idx)
        grasping = self.gate() if (self.closure > 0 or self.pinch > 0) else False
        self.grasping = grasping
        if self.keepout > 0 and not grasping and self.offset == 0 and self.pinch_amt == 0:
            tg = self.keepout_targets(tg, idx)
        tg = self.pinch_targets(tg, idx, grasping)
        if self.q is None:
            self.q, _ = self.ik.solve_first(tg, idx)
        else:
            self.q, _ = self.ik.solve(self.q, tg, idx, iters=25, q_ref=self.q, w_ref=1e-2)
        out = self.q.copy()
        off = self.closure_offset(grasping)
        if off > 0:
            out[6 + self.flex] = np.clip(out[6 + self.flex] + off, self.ik.lo[6 + self.flex], self.ik.hi[6 + self.flex])
        return out
