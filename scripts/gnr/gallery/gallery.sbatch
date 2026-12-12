#!/bin/bash
#SBATCH --job-name=gnr-gallery
#SBATCH --account=torch_pr_52_general
#SBATCH --qos=cpu48
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/sy3535/code/GNR/logs/%x-%j.out
# GNR comparison gallery (8 videos: 2 nominal scenes x human / IK / MPC / GNR), CPU only.
# Software OpenGL: osmesa from /scratch/sy3535/envs/mesa, else EGL (mesa llvmpipe). Exit 1 if any video fails.
set -uo pipefail
cd /scratch/sy3535/code/GNR
PY=/scratch/sy3535/envs/sparrowwam/bin/python
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384 SPARROW_FRICTION_SCALE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export FFMPEG=/scratch/sy3535/envs/polaris/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
echo "node $(hostname) start $(date)"
probe='import torch, PIL.Image, mujoco, numpy as np
m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos=\"0 0 1\"/><geom type=\"box\" size=\".1 .1 .1\"/></worldbody></mujoco>")
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 64, 64); r.update_scene(d); img = r.render()
print("render ok", img.shape, int(img.max()))'
GLOK=
for gl in osmesa egl; do
  if [ $gl = osmesa ]; then
    env MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LD_LIBRARY_PATH=/scratch/sy3535/envs/mesa/lib $PY -c "$probe" && GLOK=$gl && break
  else
    env MUJOCO_GL=egl PYOPENGL_PLATFORM=egl $PY -c "$probe" && GLOK=$gl && break
  fi
done
if [ -z "$GLOK" ]; then echo "no working OpenGL backend"; exit 1; fi
echo "using MUJOCO_GL=$GLOK"
export MUJOCO_GL=$GLOK PYOPENGL_PLATFORM=$GLOK
[ $GLOK = osmesa ] && export LD_LIBRARY_PATH=/scratch/sy3535/envs/mesa/lib
$PY scripts/gnr/gallery/build_gallery.py --out out/gallery --workers 8
rc=$?
n=$(ls out/gallery/scene*_*.mp4 2>/dev/null | wc -l)
echo "exit $rc, videos $n, end $(date)"
if [ $rc -ne 0 ] || [ "$n" -ne 8 ]; then exit 1; fi
