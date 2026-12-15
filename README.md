# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Our submission (Training track)

Zhuoyang Pan, Ruoxi Zhang. The report is in [`report/report.pdf`](report/report.pdf).

The agent is `SubgoalPlanner` in [`assignment/planning/planner.py`](assignment/planning/planner.py) with a goal-conditioned policy ([`assignment/training/training/policy_goal.py`](assignment/training/training/policy_goal.py)) fine-tuned with DAgger ([`assignment/training/data/collect_onpolicy_goal.py`](assignment/training/data/collect_onpolicy_goal.py)). The policy checkpoint `checkpoints/policy/gc-dagger/policy.pt` is stored with Git LFS, so run `git lfs pull` after cloning. The world model is the released one.

```bash
bash scripts/setup.sh
git lfs pull
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "goals/*"

MUJOCO_GL=egl .venv/bin/python -m assignment.training.planning.evaluate checkpoints/policy/gc-dagger/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind plan --target-count 4 --horizon 1795 \
  --configs '{"candidates":16,"temp":0.1,"tau":0.25,"patience":16,"layout":true,"coherence":1.0}' \
  --goals dataset/goals/scripted-val300-every80/goals.npz --scenes 300 --sample-seeds 0 2 3 \
  --gpus 0,1,2,3 --workers 32
```

For the held-out scenes, replace `--goals` and the scene arguments with the ones the staff post. The `evaluate.py` JSONs behind the numbers in the report are in [`results/`](results): `baseline/` (released policy and baseline planner), `planning/` (planner with the released policy and its ablations), `training/` (our policies; `dg256-val300-t01` is the submitted agent on the 300 validation scenes) and `unseen100/`. [`EXPERIMENTS.md`](EXPERIMENTS.md) maps every number in the report to its command and files, and `python scripts/check_report_numbers.py` recomputes them.

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
