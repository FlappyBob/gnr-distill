"""Human hand keypoints (DexYCB order, table frame) -> UR10e + Wuji hand joint targets by whole-body keypoint IK.

One damped-least-squares solve over the 6 arm + 20 hand joints matches the robot points of scene.KP_BODIES to the
human keypoints scaled about the wrist by HAND_SCALE. Works with any keypoint subset (6 for route A, 10 for C/D,
21 for B and ground truth); orientation is implied by the points.
"""
import mujoco
import numpy as np

from .scene import HAND_SCALE

# per-keypoint weights (DexYCB order): wrist, thumb CMC/MCP/IP/tip, then MCP/PIP/DIP/tip per finger
W_DEFAULT = np.array([1.0,
                      0.2, 0.4, 0.4, 1.5,
                      0.5, 0.3, 0.3, 1.5,
                      0.5, 0.3, 0.3, 1.5,
                      0.5, 0.3, 0.3, 1.5,
                      0.5, 0.3, 0.3, 1.0])
ARM_SEED = np.array([-1.5708, -1.9, 1.9, -1.6, -1.5708, 0.0])


def scale_keypoints(kp, idx, scale=HAND_SCALE):
    """kp (K,3) for indices idx (idx[0] must be the wrist 0): scale each point about the wrist."""
    kp = np.asarray(kp, np.float64).copy()
    assert idx[0] == 0
    kp[1:] = kp[0] + scale * (kp[1:] - kp[0])
    return kp


def robot_to_human(kp_robot, scale=HAND_SCALE):
    """Inverse of scale_keypoints for the 21 robot points: what the human-keypoint policy should 'see'."""
    kp = np.asarray(kp_robot, np.float64).copy()
    kp[1:] = kp[0] + (kp[1:] - kp[0]) / scale
    return kp


class KeypointIK:
    def __init__(self, model, robot, damping=1e-3, reg=1e-3, clearance=0.12, w_clear=2.0):
        self.m, self.r = model, robot
        self.d = mujoco.MjData(model)
        # arm bodies that must stay above the table/objects (z >= clearance): soft penalty in the IK
        self.clear_bodies = [model.body('arm_' + n).id for n in ('forearm_link', 'wrist_1_link', 'wrist_2_link')]
        self.clearance, self.w_clear = clearance, w_clear
        self.damping, self.reg = damping, reg
        self.lo, self.hi = robot.lo[:, 0], robot.lo[:, 1]
        # UR joints have +-2pi ranges; keep the elbow on one side
        self.lo[2], self.hi[2] = 0.3, 3.0

    def fk(self, q):
        self.d.qpos[self.r.q] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.r.keypoints(self.d)

    def solve(self, q0, targets, idx, w=None, iters=40, tol=2e-4, q_ref=None, w_ref=0.0):
        """targets (K,3) already scaled, idx (K,) DexYCB keypoint indices. Returns q (26,), per-point error (K,)."""
        w = W_DEFAULT[idx] if w is None else np.asarray(w)
        Wv = np.repeat(w, 3)
        q = np.clip(np.asarray(q0, np.float64).copy(), self.lo, self.hi)
        n = len(q)
        for _ in range(iters):
            kp = self.fk(q)[idx]
            e = (targets - kp).ravel()
            J = np.concatenate([self.r.kp_jac(self.d, k) for k in idx])
            H = J.T @ (Wv[:, None] * J) + (self.damping + self.reg) * np.eye(n)
            g = J.T @ (Wv * e)
            if self.w_clear > 0:
                for b in self.clear_bodies:
                    z = self.d.xpos[b][2]
                    if z < self.clearance:
                        jp = np.zeros((3, self.m.nv)); mujoco.mj_jacBody(self.m, self.d, jp, None, b)
                        jz = jp[2, self.r.dof]
                        H += self.w_clear * np.outer(jz, jz); g += self.w_clear * jz * (self.clearance - z)
            if q_ref is not None and w_ref > 0:
                H += w_ref * np.eye(n); g += w_ref * (q_ref - q)
            dq = np.linalg.solve(H, g)
            dq = np.clip(dq, -0.3, 0.3)
            q = np.clip(q + dq, self.lo, self.hi)
            if np.abs(dq).max() < tol:
                break
        err = np.linalg.norm(self.fk(q)[idx] - targets, axis=1)
        return q, err

    def arm_clearance(self, q):
        self.fk(q)
        return min(self.d.xpos[b][2] for b in self.clear_bodies)

    def solve_first(self, targets, idx, restarts=16, seed=0):
        """First frame: several arm seeds (IK branches); among accurate solutions keep the one whose arm is highest."""
        rng = np.random.default_rng(seed)
        cands = []
        for k in range(restarts):
            arm = ARM_SEED + (0 if k == 0 else rng.normal(0, 0.8, 6))
            q0 = np.concatenate([arm, np.zeros(20)])
            q, err = self.solve(q0, targets, idx, iters=200)
            cands.append((err.mean(), -self.arm_clearance(q), q, err))
        best_err = min(c[0] for c in cands)
        ok = [c for c in cands if c[0] < best_err + 0.005]
        c = min(ok, key=lambda c: c[1])
        return c[2], c[3]

    def track(self, kp_seq, idx, q_init=None):
        """Retarget a whole sequence (T,K,3) of human keypoints (unscaled). Returns q (T,26), err (T,K)."""
        Q, E = [], []
        q = None
        for t, kp in enumerate(kp_seq):
            tg = scale_keypoints(kp, idx)
            if q is None:
                q, err = self.solve_first(tg, idx) if q_init is None else self.solve(q_init, tg, idx, iters=100)
            else:
                q, err = self.solve(q, tg, idx, q_ref=q, w_ref=1e-2)
            Q.append(q.copy()); E.append(err)
        return np.array(Q), np.array(E)
