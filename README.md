# Neural Human2Robot Retargeting with Flow Matching Models

Code for the UCSD ECE 285 (Deep Generative Models, Fall 2026) course project report.

GNR is a flow-matching model that generates a whole open-loop robot hand motion (26 joints: 20 finger joints and a
6-DoF floating wrist) from a retargeted human hand-object reference. In the final report we distill a closed-loop
world-model tracking policy on TACO-L into GNR. The midterm part studies self-training of GNR on DexYCB grasping.

## Layout

| Path | What it is | Report section |
|---|---|---|
| `scripts/gnr/wm/wmd.py` | Distillation pipeline: `collect` (noisy teacher rollouts + open-loop replay check), `demo` (videos), `bench` (teacher timing), `train` (GNR), `eval` (pass@k vs. teacher), `report` | Final: TACO-L distillation |
| `slurm/wmd/` | Slurm jobs used for the final runs (`more2.sbatch`: data, `gnr8.sbatch`: training + eval) | Final |
| `scripts/gnr/taco/` | Earlier TACO setup with sampling-based MPC data; regression vs. GNR comparison | Final: "Why a generative model" |
| `scripts/gnr/*.py` | GNR model, training, evaluation, data collection and self-training (flywheel) on DexYCB | Midterm |
| `sparrowwam/` | Shared package: MuJoCo scene, retargeting, rollout pool, tracker utilities | all |
| `scripts/sim/` | MuJoCo closed-loop evaluation tools for the DexYCB setup | Midterm |
| `slurm/*.sbatch` | Slurm jobs for the DexYCB and TACO-MPC experiments | Midterm / Final |

## Teacher policy

The teacher is the world-model tracking policy from [ImagiDex](https://github.com/FlappyBob/ImagiDex): a policy
trained by backpropagating the tracking return through imagined steps of a learned world model, in mjlab / MuJoCo
Warp. `wmd.py` imports its environment and checkpoint read-only; set the path at the top of `wmd.py` (`SD`).

## Running the distillation

```bash
python scripts/gnr/wm/wmd.py collect --out out/wmd/data8 --passes 8 --repeats 2 --sigmas 0.05 0.1 0.2 --gate 0.5
python scripts/gnr/wm/wmd.py train   --data out/wmd/data8 --out out/wmd/gnr8_60k --steps 60000
python scripts/gnr/wm/wmd.py eval    --data out/wmd/data8 --ckpt out/wmd/gnr8_60k/ema.pt --out out/wmd/data8/eval_all60k.json
python scripts/gnr/wm/wmd.py report  --data out/wmd/data8
```

Paths in the scripts point to the cluster used for the project (`/scratch/...`); change them for another machine.
Datasets (TACO, DexYCB), MANO and robot models are not included; get them from their original sources.
