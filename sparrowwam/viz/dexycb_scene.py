"""DexYCB sequence loader for visualisation: MANO hand meshes (smplx, DexYCB conventions) and textured YCB meshes,
all in the table (AprilTag) frame used by data/dexycb_proc."""
import os

import numpy as np
import smplx
import torch
import trimesh
import yaml
from scipy.spatial.transform import Rotation

ROOT = '/scratch/sy3535/code/SparrowWAM/data/dexycb'
MANO_DIR = '/scratch/sy3535/code/SparrowWAM/thirdparty/mano/models'
YCB = ['', '002_master_chef_can', '003_cracker_box', '004_sugar_box', '005_tomato_soup_can', '006_mustard_bottle',
       '007_tuna_fish_can', '008_pudding_box', '009_gelatin_box', '010_potted_meat_can', '011_banana',
       '019_pitcher_base', '021_bleach_cleanser', '024_bowl', '025_mug', '035_power_drill', '036_wood_block',
       '037_scissors', '040_large_marker', '051_large_clamp', '052_extra_large_clamp', '061_foam_brick']
NAME_ZH = {1: '大罐头', 2: '饼干盒', 3: '糖盒', 4: '番茄汤罐', 5: '芥末瓶', 6: '金枪鱼罐', 7: '布丁盒', 8: '果冻盒',
           9: '午餐肉罐', 10: '香蕉', 11: '水壶', 12: '漂白剂瓶', 13: '碗', 14: '马克杯', 15: '电钻', 16: '木块',
           17: '剪刀', 18: '马克笔', 19: '大夹子', 20: '特大夹子', 21: '泡沫砖'}


def tuple_loader(path):
    class L(yaml.SafeLoader):
        pass
    L.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n)))
    return yaml.load(open(path), Loader=L)


_mesh_cache = {}


def ycb_mesh(i):
    if i not in _mesh_cache:
        _mesh_cache[i] = trimesh.load(os.path.join(ROOT, 'models', YCB[i], 'textured_simple.obj'), force='mesh',
                                      process=False)
    return _mesh_cache[i]


class Sequence:
    def __init__(self, name):
        self.name, self.dir = name, os.path.join(ROOT, name)
        self.meta = yaml.safe_load(open(os.path.join(self.dir, 'meta.yml')))
        ext = tuple_loader(os.path.join(ROOT, 'calibration', f'extrinsics_{self.meta["extrinsics"]}', 'extrinsics.yml'))
        tag = np.array(ext['extrinsics']['apriltag'], np.float64).reshape(3, 4)
        self.Rt, self.tt = tag[:, :3], tag[:, 3]
        self.ext = ext
        p = np.load(os.path.join(self.dir, 'pose.npz'))
        self.pose_y, self.pose_m = p['pose_y'], p['pose_m']                 # master frame
        self.T = self.meta['num_frames']
        self.ids = self.meta['ycb_ids']
        self.grasp = self.meta['ycb_grasp_ind']
        self.side = self.meta['mano_sides'][0]
        calib = yaml.safe_load(open(os.path.join(ROOT, 'calibration', f'mano_{self.meta["mano_calib"][0]}', 'mano.yml')))
        self.betas = np.array(calib['betas'], np.float32)
        self._mano = None

    def to_table(self, p_master):
        return (p_master - self.tt) @ self.Rt

    def object_pose(self, f, k):
        """4x4 pose of object k at frame f in the table frame."""
        q = self.pose_y[f, k]
        R = Rotation.from_quat(q[:4]).as_matrix()
        M = np.eye(4); M[:3, :3] = self.Rt.T @ R; M[:3, 3] = (q[4:] - self.tt) @ self.Rt
        return M

    def mano(self):
        """smplx MANO without PCA (this smplx version ignores use_pca); DexYCB's 45 PCA coefficients are mapped
        through MANO's hands_components by hand. Matches DexYCB joints exactly for right hands, ~5 mm for left."""
        if self._mano is None:
            import pickle
            isr = self.side == 'right'
            self._mano = smplx.create(MANO_DIR, model_type='mano', is_rhand=isr, use_pca=False, flat_hand_mean=False)
            dd = pickle.load(open(os.path.join(MANO_DIR, 'mano', 'MANO_%s.pkl' % ('RIGHT' if isr else 'LEFT')), 'rb'),
                             encoding='latin1')
            self._comps = np.array(dd['hands_components'], np.float32)
        return self._mano

    def hand(self, f):
        """(verts (778,3), joints (21,3), faces) in the table frame, or None if the hand is not annotated."""
        pm = self.pose_m[f, 0]
        if not np.any(pm):
            return None
        m = self.mano()
        with torch.no_grad():
            aa = (pm[3:48] @ self._comps).astype(np.float32)
            out = m(betas=torch.tensor(self.betas)[None], global_orient=torch.tensor(pm[None, :3]),
                    hand_pose=torch.tensor(aa[None]), transl=torch.tensor(pm[None, 48:51]))
        v = out.vertices[0].numpy(); j = out.joints[0].numpy()
        # smplx MANO returns 16 joints; add fingertips from vertex ids (same as manopth) and reorder to DexYCB order
        tips = v[[745, 317, 444, 556, 673]]
        j21 = np.concatenate([j, tips])
        order = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
        return self.to_table(v), self.to_table(j21[order]), m.faces.astype(np.int64)
