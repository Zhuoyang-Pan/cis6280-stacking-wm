# Experiments behind the report

Every number in `report/report.pdf`, with the `evaluate.py` JSON files it comes from.
`python scripts/check_report_numbers.py` recomputes the table at the bottom from `results/`.

## Evaluation command

```bash
MUJOCO_GL=egl python -m assignment.training.planning.evaluate POLICY \
  --world-model checkpoints/jepa/smwm-c3/model.pt --target-count 4 --horizon 1795 \
  --gpus 0,1,2,3 --workers 32 --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --sample-seeds 0 2 3 --kind KIND --configs 'CONFIG' --out-dir OUT
```

`KIND` and `CONFIG` of each number are in the last table; `POLICY` and the world model are recorded
in each JSON (`policy`, `world_model`). Unseen-100 runs use
`--goals runs/heldout/goals-val-103241-n100-every80/goals.npz --start-seed 103241 --scenes 100`.
Runs with one seed pass a single value to `--sample-seeds`.

## Where the runs were made

- `results/baseline`, `results/planning`, `results/unseen100`, `results/training/*` except the two
  folders below: one machine with four V100s, 32 workers. All timings in the report are from these.
- `results/training/screening` and `results/training/cluster`: single-seed screening runs. The
  `cluster` runs were made on a second cluster (A40/L40 nodes) and the `screening` runs at a
  different machine load, so their `agent_s` is not comparable and is not used. In `cluster`, only the folders under `n300` and those listed in the table below
  have 300 scenes; a few early ones have 100 and are not used unless marked.
- The JSON field `policy` shows the path the checkpoint had when it was evaluated. The submitted
  checkpoint `checkpoints/policy/gc-dagger/policy.pt` is the file that appears as
  `runs/loop/dg1-b256/policy.pt` or `runs/dg1-b256/policy.pt`; `gc-c3` appears as
  `runs/train/grasp/gc-c3/policy.pt`.

## Goal files

```bash
# unseen-100
python -m assignment.training.planning.goals --split val --start-seed 103241 --scenes 100 --every 80 \
  --out runs/heldout/goals-val-103241-n100-every80
# training scenes, for DAgger and on-policy collection
python -m assignment.training.planning.goals --split train --start-seed 0 --scenes 1200 --every 80 \
  --out runs/loop/goals-train-n1200
```

## Training runs

All runs use `python -m assignment.training.training.policy_goal --cache dataset/derived/jepa-cache-4cube-20k
--latents dataset/derived/latents-smwm-c3 --max-sigma 0.04 --batch 1024` plus the arguments below
(`df-c3` uses `assignment.training.training.train_policy`). Fine-tuning runs start from `gc-c3`
unless noted. `lr 3e-4, warmup 2000` is the default; `ft` stands for `--lr 1e-4 --warmup 500`.

| Run | Arguments | In the report as |
|---|---|---|
| `gc` | `--context 1 --steps 60000` | goal-conditioned, one context frame |
| `gc-c3` | `--context 3 --steps 100000` | goal-conditioned policy |
| `df-c3` | `--context 3 --steps 100000` | same network without the goal token |
| `gc-op` | `--context 1 --steps 60000 --onpolicy dataset/onpolicy-smwm-c3` | one frame + hindsight imitation of the released rollouts |
| `gc-wm` | `gc-op` + `--wm checkpoints/jepa/smwm-c3/model.pt --wm-weight 0.3 --no-hindsight` | WM gradient, released model |
| `gc-op-wm` | `gc-op` + `--wm checkpoints/jepa/smwm-c3/model.pt --wm-weight 0.3` | WM gradient, released model |
| `dg1-b256` (**submitted**, `gc-dagger`) | `--context 3 --steps 15000 --init gc-c3 --onpolicy dataset/dagger-gc-c3 --onpolicy-batch 256`, ft | + DAgger |
| `dg2-b256`, `dg2-b512` | as `dg1-b256` with all three collection parts (2504 shards), batch 256 / 512, default lr | DAgger, three times more data |
| `dg3-b256`, `dg3-b512` | `--init dg1-b256 --onpolicy dataset/dagger-r12` (first-round data plus teacher labels on `dg1-b256` rollouts) | DAgger, second round |
| `dg3-gc512` | `--init gc-c3 --onpolicy dataset/dagger-r12 --onpolicy-batch 512` | DAgger, second round |
| `l1-rw0`, `l1-rw05`, `l1-rw0-b1k` | `--onpolicy dataset/onpolicy-gc-c3 --reward-temp 0` / `0.5` / `0 --onpolicy-batch 1024`, ft, 15000 steps | imitation of the best of 16 |
| `l1-rw0-b1k-30k` | as `l1-rw0-b1k`, 30000 steps, default lr | imitation of the best of 16 (T=0.1) |
| `l1-sub03-oldwm` | `--onpolicy dataset/onpolicy-gc-c3 --wm checkpoints/jepa/smwm-c3/model.pt --wm-weight 0.3 --wm-target subgoal --wm-start 0`, ft, 15000 steps | WM gradient, released model |
| `l1-sub03`, `l1-sub10`, `l1-hind03`, `l1-sub03-nh` | same with `--wm` the first refit (snapshot taken during the refit); weight 0.3 / 1.0; target subgoal / hindsight; `-nh` adds `--no-hindsight` | WM gradient, refit once |
| `l2-sub003` | same with the finished first refit, `--wm-weight 0.03 --wm-target subgoal` | WM gradient, refit once, weight 0.03 |
| `l3-hind03` | same with the second refit, `--wm-weight 0.3 --wm-target hindsight`, default lr | WM gradient, refit twice |

DAgger data: `python -m assignment.training.data.collect_onpolicy_goal --policy gc-c3/policy.pt
--world-model checkpoints/jepa/smwm-c3/model.pt --teacher checkpoints/bc/step-050000.pt
--goals runs/loop/goals-train-n1200/goals.npz --offset 900 --keep 0.25 --out dataset/dagger-gc-c3`
(784 shards, 24,466 states; the submitted policy was trained on these). On-policy rollouts for the
world-model experiments: the same command without `--teacher` and with `--keep 0.05`.

World-model refits: `python -m assignment.training.training.finetune_onpolicy --init
checkpoints/jepa/smwm-c3/model.pt --goals runs/loop/goals-train-n1200/goals.npz --data DATA`, with
`DATA` the released on-policy shards plus the rollouts of `gc-c3` (first refit, 46k states at the
start) and plus the rollouts of `l1-sub03` (second refit, 61k states). The remaining flags of the
two refit commands were not saved; the refit models are not part of the submitted agent.

## Numbers

<!-- numbers -->
| Where | What | Report | From files | Per seed | Runs x episodes | `--kind`, `--configs` | Files under `results/` |
|---|---|---|---|---|---|---|---|
| Tab. 1 | policy only, val-300 | 1.27 | 1.267 | 1.24 / 1.24 / 1.32 | 3 x 300 | `df` `{"generate": 16, "execute": 1}` | `baseline/df-smwm-c1-sigma04.policy.df.*` |
| Tab. 1 | policy only, agent s | 51 | 51.073 |  | 3 x 300 | `df` `{"generate": 16, "execute": 1}` | `baseline/df-smwm-c1-sigma04.policy.df.*` |
| Tab. 1 | baseline planner, val-300 | 1.38 | 1.384 | 1.45 / 1.34 / 1.37 | 3 x 300 | `goal` `{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}` | `baseline/df-smwm-c1-sigma04.policy.goal.*` |
| Tab. 1 | baseline planner, agent s | 160 | 160.301 |  | 3 x 300 | `goal` `{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}` | `baseline/df-smwm-c1-sigma04.policy.goal.*` |
| Tab. 1 | baseline planner, unseen-100 | 1.38 | 1.377 | 1.44 / 1.29 / 1.40 | 3 x 100 | `goal` `{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}` | `unseen100/planning/df-smwm-c1-sigma04.policy.goal.*` |
| Tab. 1 | planner with recovery, val-300 | 2.34 | 2.341 | 2.34 / 2.43 / 2.25 | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Tab. 1 | planner with recovery, agent s | 151 | 151.578 |  | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Tab. 1 | planner with recovery, unseen-100 | 2.27 | 2.273 | 2.31 / 2.33 / 2.18 | 3 x 100 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `unseen100/planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.*` |
| Tab. 1 | goal-conditioned T=0.1, val-300 | 3.58 | 3.580 | 3.55 / 3.59 / 3.60 | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01/*` |
| Tab. 1 | goal-conditioned T=0.1, agent s | 142 | 141.781 |  | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01/*` |
| Tab. 1 | goal-conditioned T=0.1, unseen-100 | 3.61 | 3.613 | 3.62 / 3.64 / 3.58 | 3 x 100 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/held-t01/*` |
| Tab. 1 | submitted, val-300 | 3.65 | 3.648 | 3.64 / 3.65 / 3.65 | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01/*` |
| Tab. 1 | submitted, agent s | 143 | 142.981 |  | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01/*` |
| Tab. 1 | submitted, unseen-100 | 3.63 | 3.630 | 3.59 / 3.67 / 3.63 | 3 x 100 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-held-t01/*` |
| Sec. 4.1 | submitted, four boxes | 0.72 | 0.722 |  | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01/*` |
| Sec. 4.1 | baseline planner, four boxes | 0.02 | 0.020 |  | 3 x 300 | `goal` `{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}` | `baseline/df-smwm-c1-sigma04.policy.goal.*` |
| Tab. 2 | submitted, one candidate, val-300 | 3.65 | 3.652 | 3.66 / 3.62 / 3.68 | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01-c1/*` |
| Tab. 2 | submitted, one candidate, unseen-100 | 3.66 | 3.663 | 3.61 / 3.72 / 3.66 | 3 x 100 | `plan` `{"candidates": 1, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-held-t01-c1/*` |
| Tab. 2 | released policy, one candidate | 1.88 | 1.882 | 1.87 / 1.90 / 1.88 | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates1_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.*` |
| Tab. 5 | goal-conditioned T=0.7, val-300 (3 seeds) | 3.18 | 3.176 | 3.24 / 3.14 / 3.15 | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/temp07/gc-c3.*` |
| Tab. 5 | goal-conditioned T=0.7, unseen-100 | 3.07 | 3.073 | 2.93 / 3.15 / 3.14 | 3 x 100 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `unseen100/training-temp07/gc-c3.*` |
| Tab. 3 | one context frame, seed 0 | 3.15 | 3.153 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/gc.policy.plan.candidates16*` |
| Tab. 3 | three context frames, seed 0, same cluster | 3.22 | 3.217 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/gc-c3.policy.plan.candidates16*` |
| Tab. 3 | no goal token, seed 0 | 2.71 | 2.707 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/df-c3.*` |
| Tab. 3 | goal token, seed 0, T=0.7 | 3.24 | 3.243 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/temp07/gc-c3.*` |
| Tab. 3 | goal-conditioned, seed 0, T=0.1 | 3.55 | 3.547 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01/*` |
| Tab. 3 | world-model gradient, refit twice, T=0.1 | 2.98 | 2.983 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/l3-hind03-t01/*` |
| Tab. 6 | temperature 1.0 | 1.97 | 1.974 | 1.98 / 2.04 / 1.91 | 3 x 300 | `plan` `{"candidates": 16, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25.val-t4*scripted-val300*` |
| Tab. 6 | no patience, no layout check | 2.23 | 2.228 | 2.16 / 2.30 / 2.23 | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Tab. 6 | no coherence (seeds 2, 3) | 2.18 | 2.182 | 2.18 / 2.18 | 2 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Tab. 6 | temperature only (seeds 2, 3) | 2.1 | 2.103 | 2.13 / 2.08 | 2 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Tab. 6 | no world-model score (seeds 2, 3) | 2.07 | 2.072 | 2.10 / 2.05 | 2 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0, "wm_weight": 0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7_wm_weight0.val-t4*scripted-val300*` |
| Tab. 6 | CEM, seed 0 | 1.73 | 1.727 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0, "cem": 1}` | `planning/ideas/*cem1*` |
| Tab. 6 | later subgoals, seed 0 | 2.19 | 2.190 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0, "lookahead": 1}` | `planning/ideas/*lookahead1*` |
| Tab. 6 | two blocks per plan, seed 0 | 2.18 | 2.180 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0, "execute": 2}` | `planning/ideas/*execute2*` |
| Tab. 4/7 | DAgger, T=0.1 | 3.64 | 3.640 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01/*` |
| Tab. 7 | DAgger, T=0.7, first 100 scenes | 3.33 | 3.330 |  | 1 x 100 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/dg1-b256/*` |
| Tab. 7 | DAgger, more data (batch 256) | 3.67 | 3.670 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/dg2b256-t01/*` |
| Tab. 7 | DAgger, more data (batch 512) | 3.65 | 3.650 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/dg2b512-t01/*` |
| Tab. 7 | DAgger, second round (batch 256) | 3.65 | 3.653 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/dg3-b256-t01/*` |
| Tab. 7 | DAgger, second round (batch 512) | 3.62 | 3.623 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/dg3-b512-t01/*` |
| Tab. 7 | DAgger, both rounds from the goal-conditioned policy | 3.66 | 3.663 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/dg3-gc512-t01/*` |
| Tab. 7 | one frame + hindsight imitation, T=0.7 | 3.24 | 3.243 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/temp07/gc-op.*` |
| Tab. 7 | one frame + hindsight imitation, T=0.2 | 3.02 | 3.017 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/gcop-t02/*` |
| Tab. 7 | best of 16, T=0.7 (reward temp 0) | 3.18 | 3.177 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/l1-rw0.policy*` |
| Tab. 7 | best of 16, T=0.7 (reward temp 0.5) | 3.2 | 3.203 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/l1-rw05.policy*` |
| Tab. 7 | best of 16, T=0.7 (batch 1024) | 3.32 | 3.317 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/l1-rw0-b1k.policy*` |
| Tab. 4/7 | best of 16, T=0.2 | 3.53 | 3.533 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/rw-t02/*` |
| Tab. 7 | best of 16, 30k steps, T=0.1 | 3.51 | 3.510 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/rw30k-t01/*` |
| Tab. 7 | WM gradient, released model, one frame | 2.8 | 2.800 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/gc-wm.policy.plan.candidates16*` |
| Tab. 7 | WM gradient, released model, one frame, + imitation | 2.6 | 2.600 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/gc-op-wm.policy.plan.candidates16*` |
| Tab. 7 / Sec. 4.4 | WM gradient, released model, fine-tune | 2.39 | 2.390 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/l1-sub03-oldwm/*` |
| Tab. 7 / Sec. 4.4 | WM gradient, refit once, subgoal target | 2.57 | 2.567 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/l1-sub03/*` |
| Tab. 7 | WM gradient, refit once, hindsight target | 2.85 | 2.853 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/l1-hind03/*` |
| Tab. 7 | WM gradient, refit once, no imitation term | 2.45 | 2.450 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/l1-sub03-nh/*` |
| Tab. 7 | WM gradient, refit once, weight 1.0 | 2.47 | 2.473 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/screening/l1-sub10.*` |
| Tab. 4/7 | WM gradient, refit once, T=0.2 | 2.91 | 2.910 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/l1hind-t02/*` |
| Tab. 7 | WM gradient, refit once, weight 0.03, T=0.7 | 2.57 | 2.573 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/l2s003-t07/*` |
| Tab. 7 | WM gradient, refit once, weight 0.03, T=0.2 | 2.64 | 2.640 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/l2s003-t02/*` |
| Tab. 7 | WM gradient, refit twice, T=0.7 | 2.85 | 2.850 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/l3-hind03-t07/*` |
| Tab. 7 | action gain 1.15 | 3.05 | 3.053 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0, "speed": 1.15}` | `training/cluster/sw-speed115/*` |
| Tab. 7 | action gain 1.3 | 1.22 | 1.223 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0, "speed": 1.3}` | `training/cluster/sw-speed130/*` |
| Sec. 4.4 | goal-conditioned policy ranked by the refit model | 3.57 | 3.570 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/gcc3-wm2-t01/*` |
| Sec. 4.4 | same policy ranked by the released model, same cluster | 3.57 | 3.567 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/n300/gc-t01-s0/*` |
| Fig. 2 left | T=0 | 3.523 | 3.523 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.0, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/sw-temp00/*` |
| Fig. 2 left | T=0.1 | 3.547 | 3.547 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01/*` |
| Fig. 2 left | T=0.2 | 3.553 | 3.553 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t02/*` |
| Fig. 2 left | T=0.3 | 3.503 | 3.503 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.3, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/sw-temp03/*` |
| Fig. 2 left | T=0.4 | 3.403 | 3.403 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.4, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/sw-temp04/*` |
| Fig. 2 left | T=0.5 | 3.333 | 3.333 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.5, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/sw-temp05/*` |
| Fig. 2 left | T=0.7 | 3.243 | 3.243 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/temp07/gc-c3.*` |
| Fig. 2 left | T=1.0 | 3.02 | 3.020 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 1.0, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/cluster/sw-temp10/*` |
| Fig. 2 left | released policy, T=0.7 | 2.34 | 2.340 |  | 1 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 left | released policy, T=1.0 | 1.977 | 1.977 |  | 1 x 300 | `plan` `{"candidates": 16, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 1 candidates | 1.882 | 1.882 | 1.87 / 1.90 / 1.88 | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates1_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 2 candidates | 1.955 | 1.954 | 1.95 / 1.96 / 1.96 | 3 x 300 | `plan` `{"candidates": 2, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates2_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 4 candidates | 2.153 | 2.153 | 2.12 / 2.22 / 2.11 | 3 x 300 | `plan` `{"candidates": 4, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates4_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 8 candidates | 2.256 | 2.257 | 2.25 / 2.22 / 2.29 | 3 x 300 | `plan` `{"candidates": 8, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates8_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 32 candidates | 2.372 | 2.372 | 2.32 / 2.41 / 2.38 | 3 x 300 | `plan` `{"candidates": 32, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates32_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 64 candidates | 2.405 | 2.405 | 2.36 / 2.45 | 2 x 300 | `plan` `{"candidates": 64, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates64_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 1 candidates, agent s | 48.7 | 48.695 |  | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates1_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 2 candidates, agent s | 103.5 | 103.549 |  | 3 x 300 | `plan` `{"candidates": 2, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates2_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 4 candidates, agent s | 106.4 | 106.387 |  | 3 x 300 | `plan` `{"candidates": 4, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates4_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 8 candidates, agent s | 115.5 | 115.551 |  | 3 x 300 | `plan` `{"candidates": 8, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates8_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 32 candidates, agent s | 245.7 | 245.741 |  | 3 x 300 | `plan` `{"candidates": 32, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates32_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | released policy, 64 candidates, agent s | 477.0 | 476.883 |  | 2 x 300 | `plan` `{"candidates": 64, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates64_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
| Fig. 2 right | goal-conditioned, 1 candidate | 3.588 | 3.588 | 3.60 / 3.57 / 3.60 | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01-c1/*` |
| Fig. 2 right | goal-conditioned, 1 candidate, agent s | 45.1 | 45.055 |  | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01-c1/*` |
| Fig. 2 right | goal-conditioned, 4 candidates (seed 0) | 3.57 | 3.570 |  | 1 x 300 | `plan` `{"candidates": 4, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01-c4/*` |
| Fig. 2 right | goal-conditioned, 4 candidates, agent s | 97.9 | 97.933 |  | 1 x 300 | `plan` `{"candidates": 4, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t01-c4/*` |
| Fig. 2 right | DAgger, 1 candidate, agent s | 44.7 | 44.680 |  | 3 x 300 | `plan` `{"candidates": 1, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01-c1/*` |
| Fig. 2 right | DAgger, 4 candidates (seed 0) | 3.697 | 3.697 |  | 1 x 300 | `plan` `{"candidates": 4, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01-c4/*` |
| Fig. 2 right | DAgger, 4 candidates, agent s | 96.2 | 96.187 |  | 1 x 300 | `plan` `{"candidates": 4, "temp": 0.1, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/dg256-val300-t01-c4/*` |
| Sec. 4.5 | goal-conditioned T=0.2, 900 episodes | 3.56 | 3.560 | 3.55 / 3.58 / 3.54 | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t02/*` |
| Sec. 4.5 | goal-conditioned T=0.2, four boxes | 0.67 | 0.672 |  | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.2, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `training/val300-t02/*` |
| Sec. 4.5 | planner with recovery, four boxes | 0.18 | 0.180 |  | 3 x 300 | `plan` `{"candidates": 16, "temp": 0.7, "tau": 0.25, "patience": 16, "layout": true, "coherence": 1.0}` | `planning/df-smwm-c1-sigma04.policy.plan.candidates16_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.val-t4*scripted-val300*` |
