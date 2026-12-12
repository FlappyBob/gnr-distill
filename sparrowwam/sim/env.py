"""Episode runner: joint-target control at 30 Hz (linear interpolation over physics substeps), lift success, video."""
import mujoco
import numpy as np

from . import scene

CTRL_HZ = 30


def quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class Episode:
    def __init__(self, objects, target_k, hand_kp=3.0, hand_kv=0.08, hand_force=None, friction=1.0, render=None,
                 cvx=True, arm_kp=None, arm_kv=None, adapter=0.10, noslip=0, solref=None,
                 arm_obj_collision=True):
        """objects: list of (ycb_id, 4x4 pose); target_k: index of the object to lift."""
        self.spec = scene.build(objects, friction=friction, cvx=cvx, adapter=adapter, noslip=noslip, solref=solref)
        self.m = self.spec.compile()
        self.d = mujoco.MjData(self.m)
        self.r = scene.Robot(self.m)
        if not arm_obj_collision:
            # diagnostic: UR10e links (not the hand) collide with table/floor (bit 2) but not with objects (bit 1)
            m_ = self.m
            for g in range(m_.ngeom):
                bname = m_.body(m_.geom_bodyid[g]).name
                if bname.startswith('arm_') and not bname.startswith('arm_hand_'):
                    m_.geom_contype[g], m_.geom_conaffinity[g] = 2, 2
                elif m_.geom_bodyid[g] == 0:                     # world geoms (table, floor, pedestal)
                    m_.geom_contype[g], m_.geom_conaffinity[g] = 3, 3
        self.r_joint_names = scene.HAND_JOINTS
        self.objects, self.target_k = objects, target_k
        m = self.m
        for a in self.r.hand_act:
            m.actuator_gainprm[a, 0] = hand_kp
            m.actuator_biasprm[a, 1] = -hand_kp
            m.actuator_biasprm[a, 2] = -hand_kv
            if hand_force is not None:
                m.actuator_forcerange[a] = [-hand_force, hand_force]
        # UR10e servo: Menagerie's kv=500 with kp=5000 (tau = 0.1 s) lags fast human wrist motion by ~0.2 rad;
        # use near-critical damping per joint instead.
        arm_kp = [5000, 5000, 4000, 2000, 2000, 2000] if arm_kp is None else arm_kp
        arm_kv = [250, 250, 150, 40, 40, 30] if arm_kv is None else arm_kv
        for a, kp_, kv_ in zip(self.r.arm_act, arm_kp, arm_kv):
            m.actuator_gainprm[a, 0] = kp_
            m.actuator_biasprm[a, 1] = -kp_
            m.actuator_biasprm[a, 2] = -kv_
        self.substeps = int(round(1.0 / CTRL_HZ / m.opt.timestep))
        # velocity feed-forward: command q + tau * qdot_des with tau = kv/kp (cancels the damping lag of the servo)
        self.tau = np.zeros(len(self.r.act))
        for i, a in enumerate(self.r.act):
            self.tau[i] = -m.actuator_biasprm[a, 2] / max(m.actuator_gainprm[a, 0], 1e-6)
        self.ff = True
        self.obj_body = [m.body(f'obj{k}').id for k in range(len(objects))]
        self.obj_qadr = [m.joint(f'obj{k}_free').qposadr[0] for k in range(len(objects))]
        self.renderer = None
        if render:
            self.renderer = mujoco.Renderer(m, render[1], render[0])
        self.frames = []

    # --------------------------------------------------------------- state
    def reset(self, q, settle=0.3, camera='front'):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.r.q] = q
        self.d.ctrl[self.r.act] = q
        self.q_cmd = np.asarray(q, np.float64).copy()
        mujoco.mj_forward(self.m, self.d)
        self.z0 = self.obj_pose(self.target_k)[:3, 3][2]
        for _ in range(int(settle * CTRL_HZ)):
            self._sub(q, q)
        self.z0 = self.obj_pose(self.target_k)[:3, 3][2]
        self.cam = camera
        self.frames = []
        self.heights = []
        self.arm_hits = 0
        if hasattr(self, '_look'):
            del self._look
        self._record()

    def obj_pose(self, k):
        M = np.eye(4)
        M[:3, :3] = self.d.xmat[self.obj_body[k]].reshape(3, 3)
        M[:3, 3] = self.d.xpos[self.obj_body[k]]
        return M

    def keypoints(self):
        return self.r.keypoints(self.d)

    def q(self):
        return self.d.qpos[self.r.q].copy()

    # --------------------------------------------------------------- control
    def _sub(self, q_from, q_to):
        ff = self.tau * (q_to - q_from) * CTRL_HZ if self.ff else 0.0
        for i in range(self.substeps):
            a = (i + 1) / self.substeps
            self.d.ctrl[self.r.act] = (1 - a) * q_from + a * q_to + ff
            mujoco.mj_step(self.m, self.d)

    def step(self, q_target):
        q_from = self.q_cmd.copy()
        self._sub(q_from, q_target)
        self.q_cmd = np.asarray(q_target, np.float64).copy()
        self.heights.append(self.obj_pose(self.target_k)[2, 3] - self.z0)
        self.arm_hits = getattr(self, 'arm_hits', 0) + (self.arm_object_contacts() > 0)
        self._record()

    def hold(self, seconds=1.0):
        q = self.q_cmd.copy()
        for _ in range(int(seconds * CTRL_HZ)):
            self.step(q)

    def _record(self):
        if self.renderer is not None:
            self.renderer.update_scene(self.d, camera=self.cam)
            wide = self.renderer.render().copy()
            # close-up that follows the target object from the robot's right-front side
            cam = mujoco.MjvCamera()
            p = self.obj_pose(self.target_k)[:3, 3]
            self._look = p if not hasattr(self, '_look') else 0.85 * self._look + 0.15 * p
            cam.lookat[:] = self._look + np.array([0, 0, 0.05]); cam.distance = 0.55; cam.azimuth = 235
            cam.elevation = -28
            self.renderer.update_scene(self.d, camera=cam)
            close = self.renderer.render().copy()
            self.frames.append(np.concatenate([wide, close], 1))

    # --------------------------------------------------------------- metrics
    def success(self, lift=0.10, hold_frames=15):
        h = np.array(self.heights)
        return bool(len(h) >= hold_frames and (h[-hold_frames:] > lift).all()), float(h.max() if len(h) else 0.0)

    def arm_object_contacts(self):
        """Number of contacts between UR10e links (not the hand) and any object."""
        n = 0
        objs = set(self.obj_body)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for x, y in ((b1, b2), (b2, b1)):
                if x in objs and self.m.body(y).name.startswith('arm_') and not self.m.body(y).name.startswith('arm_hand_'):
                    n += 1
        return n

    def contacts_with_target(self):
        """Number of hand geoms touching the target object."""
        n = 0
        tb = self.obj_body[self.target_k]
        hand_root = self.m.body(scene.A + scene.P + 'r_mount').id
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            for x, y in ((b1, b2), (b2, b1)):
                if x == tb and self.m.body_rootid[y] == self.m.body_rootid[hand_root] and y != tb:
                    n += 1
        return n

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
