"""Differentiable forward kinematics (torch) of the UR10e + Wuji hand: 26 joint angles -> the 21 keypoints of
scene.KP_BODIES and the palm frame, matching mujoco.mj_kinematics on the compiled scene model."""
import numpy as np
import torch


def _quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class TorchFK:
    def __init__(self, m, robot, device='cuda'):
        self.dev = device
        qmap = {int(a): i for i, a in enumerate(robot.q)}
        kp_body = [m.site_bodyid[i] if t == 'site' else i for t, i in robot.kp]
        need = set()
        for b in kp_body + [robot.palm_body]:
            while b != 0:
                need.add(int(b)); b = int(m.body_parentid[b])
        self.order = sorted(need)
        self.slot = {b: k + 1 for k, b in enumerate(self.order)}       # slot 0 = world
        self.parent = [self.slot.get(int(m.body_parentid[b]), 0) for b in self.order]
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.bpos = [f(m.body_pos[b]) for b in self.order]
        self.bR = [f(_quat2mat(m.body_quat[b])) for b in self.order]
        self.joints = []
        for b in self.order:
            js = []
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                assert m.jnt_type[j] == 3, 'hinge joints only'
                a = np.asarray(m.jnt_axis[j], np.float64); a = a / np.linalg.norm(a)
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                js.append((qmap[int(m.jnt_qposadr[j])], float(m.qpos0[m.jnt_qposadr[j]]), f(K), f(K @ K),
                           f(m.jnt_pos[j])))
            self.joints.append(js)
        self.kp_slot = [self.slot[int(b)] for b in kp_body]
        self.kp_off = torch.stack([f(m.site_pos[i]) if t == 'site' else f(np.zeros(3)) for t, i in robot.kp])
        self.palm_slot = self.slot[int(robot.palm_body)]

    def __call__(self, q):
        """q (B,26) -> keypoints (B,21,3), palm rotation (B,3,3), palm position (B,3)."""
        B = q.shape[0]
        I = torch.eye(3, device=q.device, dtype=q.dtype).expand(B, 3, 3)
        Rs, ps = [I], [torch.zeros(B, 3, device=q.device, dtype=q.dtype)]
        for k, b in enumerate(self.order):
            Rp, pp = Rs[self.parent[k]], ps[self.parent[k]]
            p = pp + Rp @ self.bpos[k]
            R = Rp @ self.bR[k]
            for qi, q0, K, K2, jp in self.joints[k]:
                th = (q[:, qi] - q0)[:, None, None]
                anchor = p + R @ jp
                R = R @ (torch.eye(3, device=q.device) + torch.sin(th) * K + (1 - torch.cos(th)) * K2)
                p = anchor - R @ jp
            Rs.append(R); ps.append(p)
        Rk = torch.stack([Rs[s] for s in self.kp_slot], 1)                       # (B,21,3,3)
        pk = torch.stack([ps[s] for s in self.kp_slot], 1)
        kp = pk + (Rk @ self.kp_off[None, :, :, None])[..., 0]
        return kp, Rs[self.palm_slot], ps[self.palm_slot]
