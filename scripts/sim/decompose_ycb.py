"""Convex decomposition (CoACD) of the 21 DexYCB/YCB meshes for MuJoCo collision. Writes
data/sim_assets/<name>/convex_XX.obj and meta.json (count, volume)."""
import json
import os
import sys
from multiprocessing import Pool

import coacd
import numpy as np
import trimesh

ROOT = '/scratch/sy3535/code/SparrowWAM/data/dexycb/models'
OUT = '/scratch/sy3535/code/SparrowWAM/data/sim_assets'
sys.path.insert(0, '/scratch/sy3535/code/SparrowWAM')
from sparrowwam.viz.dexycb_scene import YCB  # noqa: E402


def run(i):
    name = YCB[i]
    od = os.path.join(OUT, name)
    if os.path.exists(os.path.join(od, 'meta.json')):
        return name, 'cached'
    os.makedirs(od, exist_ok=True)
    m = trimesh.load(os.path.join(ROOT, name, 'textured_simple.obj'), force='mesh', process=True)
    coacd.set_log_level('error')
    parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), threshold=0.04, max_convex_hull=24,
                            preprocess_resolution=50, resolution=2000, mcts_iterations=150)
    vols = []
    for k, (v, f) in enumerate(parts):
        t = trimesh.Trimesh(v, f)
        t.export(os.path.join(od, f'convex_{k:02d}.obj'))
        vols.append(float(t.volume))
    json.dump(dict(n=len(parts), volumes=vols, mesh_volume=float(abs(m.volume)) if m.is_volume else None,
                   extents=m.extents.tolist()), open(os.path.join(od, 'meta.json'), 'w'))
    return name, len(parts)


if __name__ == '__main__':
    with Pool(21) as p:
        for r in p.imap_unordered(run, range(1, 22)):
            print(r, flush=True)
