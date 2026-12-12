"""MuJoCo tabletop scene: table + UR10e (Menagerie) + Wuji hand 2 (beta2, right) + DexYCB objects.

World frame = DexYCB table (AprilTag) frame, z up, table top at z = 0.
"""
import json
import os

import mujoco
import numpy as np

REPO = '/scratch/sy3535/code/SparrowWAM'
UR_XML = f'{REPO}/thirdparty/mujoco_menagerie/universal_robots_ur10e/ur10e.xml'
HAND_XML = f'{REPO}/thirdparty/wuji-description/hand2_beta2/body/mjcf/right_with_mount.xml'
YCB_DIR = f'{REPO}/data/dexycb/models'
CVX_DIR = f'{REPO}/data/sim_assets'
YCB = ['', '002_master_chef_can', '003_cracker_box', '004_sugar_box', '005_tomato_soup_can', '006_mustard_bottle',
       '007_tuna_fish_can', '008_pudding_box', '009_gelatin_box', '010_potted_meat_can', '011_banana',
       '019_pitcher_base', '021_bleach_cleanser', '024_bowl', '025_mug', '035_power_drill', '036_wood_block',
       '037_scissors', '040_large_marker', '051_large_clamp', '052_extra_large_clamp', '061_foam_brick']
# YCB benchmark masses (kg), Calli et al. 2015
MASS = {1: 0.414, 2: 0.411, 3: 0.514, 4: 0.349, 5: 0.603, 6: 0.171, 7: 0.187, 8: 0.097, 9: 0.370, 10: 0.066,
        11: 0.178, 12: 1.131, 13: 0.147, 14: 0.118, 15: 0.895, 16: 0.729, 17: 0.082, 18: 0.016, 19: 0.125,
        20: 0.102, 21: 0.028}

ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint',
              'wrist_3_joint']
HAND_JOINTS = ['r_thumb_cmc_flex', 'r_thumb_cmc_abd', 'r_thumb_mcp', 'r_thumb_ip',
               'r_index_finger_mcp_flex', 'r_index_finger_mcp_abd', 'r_index_finger_pip', 'r_index_finger_dip',
               'r_middle_finger_mcp_flex', 'r_middle_finger_mcp_abd', 'r_middle_finger_pip', 'r_middle_finger_dip',
               'r_ring_finger_mcp_flex', 'r_ring_finger_mcp_abd', 'r_ring_finger_pip', 'r_ring_finger_dip',
               'r_pinky_mcp_flex', 'r_pinky_mcp_abd', 'r_pinky_pip', 'r_pinky_dip']
# robot points corresponding to the 21 DexYCB/MANO joints (wrist, thumb CMC-MCP-IP-tip, then 4 fingers MCP-PIP-DIP-tip)
KP_BODIES = ['kp_wrist',
             'r_thumb_proximal', 'r_thumb_middle', 'r_thumb_distal', 'r_thumb_tip',
             'r_index_finger_proximal', 'r_index_finger_middle', 'r_index_finger_distal', 'r_index_finger_tip',
             'r_middle_finger_proximal', 'r_middle_finger_middle', 'r_middle_finger_distal', 'r_middle_finger_tip',
             'r_ring_finger_proximal', 'r_ring_finger_middle', 'r_ring_finger_distal', 'r_ring_finger_tip',
             'r_pinky_proximal', 'r_pinky_middle', 'r_pinky_distal', 'r_pinky_tip']
HAND_SCALE = float(os.environ.get('SPARROW_HAND_SCALE', 1.15))   # robot / human hand size, about the wrist
P = 'hand_'                # name prefix of attached hand elements
A = 'arm_'


def _abs_meshes(spec, xml_path):
    base = os.path.dirname(xml_path)
    md = spec.compiler.meshdir or ''
    for m in spec.meshes:
        if m.file and not os.path.isabs(m.file):
            m.file = os.path.normpath(os.path.join(base, md, m.file))
    spec.compiler.meshdir = ''


def build(objects, robot_base=(0.55, 1.15, 0.0), robot_yaw=-np.pi / 2, table_center=(0.55, 0.35), friction=1.0,
          render_size=(640, 480), cvx=True, adapter=0.15, noslip=0, solref=None):
    """objects: list of (ycb_id, 4x4 pose). Returns MjSpec."""
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = noslip
    if solref is not None:
        spec.option.o_solref = solref
        spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_OVERRIDE
    spec.visual.global_.offwidth, spec.visual.global_.offheight = render_size
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    w = spec.worldbody
    # floor and table
    spec.add_texture(name='grid', type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.82, 0.80], rgb2=[0.74, 0.74, 0.72], width=512, height=512)
    spec.add_material(name='floor', textures=['', 'grid'], texrepeat=[6, 6])
    w.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.75], material='floor')
    tc = list(table_center)
    w.add_geom(name='table', type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.75, 0.6, 0.02], pos=[tc[0], tc[1], -0.02],
               rgba=[0.62, 0.52, 0.42, 1], friction=[friction, 0.005, 0.0001])
    for sx in (-1, 1):
        for sy in (-1, 1):
            w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.365],
                       pos=[tc[0] + sx * 0.68, tc[1] + sy * 0.53, -0.405], rgba=[0.4, 0.33, 0.27, 1],
                       contype=0, conaffinity=0)
    w.add_light(pos=[tc[0], tc[1] - 0.5, 1.6], dir=[0, 0.3, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    # robot: UR10e with the Wuji hand on the tool flange; base on a pedestal at the table edge
    arm = mujoco.MjSpec.from_file(UR_XML); _abs_meshes(arm, UR_XML)
    hand = mujoco.MjSpec.from_file(HAND_XML); _abs_meshes(hand, HAND_XML)
    # virtual wrist keypoint: on the palm axis, behind the middle MCP by the human wrist->MCP length (scaled)
    mount = hand.body('r_mount')
    kp = mount.add_body(name='kp_wrist', pos=[0.004, -0.008, -0.1024 + 0.0944 * HAND_SCALE])
    kp.add_site(name='kp_wrist_site', size=[0.004, 0, 0], rgba=[1, 0, 0, 1], group=3)
    site = arm.site('attachment_site')
    # tool adapter between the UR flange and the hand (optional length; keeps the bulky UR wrist away from objects).
    # The Wuji fingers point along -z of r_mount, the flange site's +z points out of the tool: rotate 180 deg about x.
    w3 = arm.body('wrist_3_link')
    ad = w3.add_body(name='adapter', pos=site.pos, quat=site.quat)
    if adapter > 0:
        ad.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, fromto=[0, 0, 0, 0, 0, adapter], size=[0.035, 0, 0],
                    rgba=[0.25, 0.25, 0.27, 1], mass=0.3)
    site = ad.add_site(name='hand_site', pos=[0, 0, adapter], quat=[0, 1, 0, 0])
    site.attach_body(mount, P, '')
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.09, 0.375, 0], pos=[robot_base[0], robot_base[1], -0.375],
               rgba=[0.3, 0.3, 0.32, 1])
    fr = w.add_frame(pos=list(robot_base), quat=[np.cos(robot_yaw / 2), 0, 0, np.sin(robot_yaw / 2)])
    fr.attach_body(arm.body('base'), A, '')
    # objects
    for k, (oid, pose) in enumerate(objects):
        add_object(spec, k, oid, pose, friction, cvx)
    # cameras
    w.add_camera(name='front', pos=[tc[0] + 0.0, tc[1] - 0.95, 0.75], xyaxes=[1, 0, 0, 0, 0.62, 0.78])
    w.add_camera(name='side', pos=[tc[0] + 1.0, tc[1] + 0.05, 0.6], xyaxes=[0, 1, 0, -0.5, 0, 0.87])
    return spec


TACO_OBJ = os.environ.get('GNR_TACO_OBJ', '/scratch/sy3535/code/GNR/out/taco/objects.json')
_taco = None


def add_taco_object(spec, k, oid, pose, friction=1.0):
    """TACO tool (object id >= len(YCB), GNR TACO runs): SuperDex sim_objects asset = visual.obj + convex
    collision_*.obj parts in the body frame; density = measured/assumed mass / total part volume (objects.json)."""
    global _taco
    if _taco is None:
        _taco = json.load(open(TACO_OBJ))
    o = _taco[oid - len(YCB)]
    assert o['oid'] == oid, (o['oid'], oid)
    q = _mat2quat(pose[:3, :3])         # most assets have no visual.obj: the collision parts are drawn (group 1)
    b = spec.worldbody.add_body(name=f'obj{k}', pos=pose[:3, 3].tolist(), quat=q.tolist())
    b.add_freejoint(name=f'obj{k}_free')
    for j, f in enumerate(o['parts']):
        spec.add_mesh(name=f'col{k}_{j}', file=os.path.join(o['dir'], f))
        b.add_geom(name=f'obj{k}_col{j}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'col{k}_{j}', group=1,
                   density=o['density'], friction=[friction, 0.005, 0.0001], rgba=[0.85, 0.55, 0.25, 1], condim=4)


def add_object(spec, k, oid, pose, friction=1.0, cvx=True):
    if oid >= len(YCB):
        return add_taco_object(spec, k, oid, pose, friction)
    name = YCB[oid]
    tex = spec.add_texture(name=f'tex{k}', type=mujoco.mjtTexture.mjTEXTURE_2D,
                           file=os.path.join(YCB_DIR, name, 'texture_map.png'))
    spec.add_material(name=f'mat{k}', textures=['', f'tex{k}'])
    spec.add_mesh(name=f'vis{k}', file=os.path.join(YCB_DIR, name, 'textured_simple.obj'))
    q = _mat2quat(pose[:3, :3])
    b = spec.worldbody.add_body(name=f'obj{k}', pos=pose[:3, 3].tolist(), quat=q.tolist())
    b.add_freejoint(name=f'obj{k}_free')
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'vis{k}', material=f'mat{k}', contype=0, conaffinity=0,
               group=1, density=0)
    meta = json.load(open(os.path.join(CVX_DIR, name, 'meta.json'))) if cvx else None
    parts = [os.path.join(CVX_DIR, name, f'convex_{j:02d}.obj') for j in range(meta['n'])] if cvx else \
        [os.path.join(YCB_DIR, name, 'textured_simple.obj')]
    vols = meta['volumes'] if cvx else [1.0]
    dens = MASS[oid] / max(sum(vols), 1e-6)
    for j, pth in enumerate(parts):
        spec.add_mesh(name=f'col{k}_{j}', file=pth)
        b.add_geom(name=f'obj{k}_col{j}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'col{k}_{j}', group=3,
                   density=dens, friction=[friction, 0.005, 0.0001], rgba=[0.5, 0.8, 0.5, 0.3], condim=4)


def _mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).ravel())
    return q


class Robot:
    """Index helper for a compiled model."""

    def __init__(self, model):
        m = model
        self.m = m
        self.arm_q = np.array([m.joint(A + j).qposadr[0] for j in ARM_JOINTS])
        self.arm_dof = np.array([m.joint(A + j).dofadr[0] for j in ARM_JOINTS])
        self.hand_q = np.array([m.joint(A + P + j).qposadr[0] for j in HAND_JOINTS])
        self.hand_dof = np.array([m.joint(A + P + j).dofadr[0] for j in HAND_JOINTS])
        self.q = np.concatenate([self.arm_q, self.hand_q])
        self.dof = np.concatenate([self.arm_dof, self.hand_dof])
        self.arm_act = np.array([m.actuator(A + n).id for n in
                                 ['shoulder_pan', 'shoulder_lift', 'elbow', 'wrist_1', 'wrist_2', 'wrist_3']])
        acts = []
        for j in HAND_JOINTS:
            jid = m.joint(A + P + j).id
            acts.append([i for i in range(m.nu) if m.actuator_trnid[i, 0] == jid][0])
        self.hand_act = np.array(acts)
        self.act = np.concatenate([self.arm_act, self.hand_act])
        # keypoints: (type, id, local offset); tips are sites, the rest are body origins
        self.kp = []
        for n in KP_BODIES:
            if n.endswith('_tip'):
                self.kp.append(('site', m.site(A + P + n).id))
            else:
                self.kp.append(('body', m.body(A + P + n).id))
        self.lo = np.concatenate([m.jnt_range[m.joint(A + j).id][None] for j in ARM_JOINTS] +
                                 [m.jnt_range[m.joint(A + P + j).id][None] for j in HAND_JOINTS])
        self.obj_bodies = [i for i in range(m.nbody) if m.body(i).name.startswith('obj')]
        self.palm_body = m.body(A + P + 'r_wrist').id

    def keypoints(self, d):
        return np.stack([d.site_xpos[i] if t == 'site' else d.xpos[i] for t, i in self.kp])

    def kp_jac(self, d, k):
        jp = np.zeros((3, self.m.nv))
        t, i = self.kp[k]
        if t == 'site':
            mujoco.mj_jacSite(self.m, d, jp, None, i)
        else:
            mujoco.mj_jacBody(self.m, d, jp, None, i)
        return jp[:, self.dof]
