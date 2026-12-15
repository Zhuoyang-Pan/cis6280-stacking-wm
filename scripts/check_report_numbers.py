"""Recompute every number in the report from the evaluate.py JSONs under results/.

  python scripts/check_report_numbers.py              # print each number next to the report's value
  python scripts/check_report_numbers.py --markdown   # also rewrite the table in EXPERIMENTS.md

Each entry: (where in the report, what, value in the report, statistic, files, sample seeds or None).
Statistics: mean = mean_max_placed over all episodes of the files; agent_s = mean agent seconds
per episode; ge4 = fraction of episodes with four boxes.
"""
import glob
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]/'results'
REL = 'df-smwm-c1-sigma04.policy'
FULL = 'candidates16_coherence1.0_layoutTrue_patience16_tau0.25'
VAL = 'val-t4*scripted-val300*'

E = [
    # Table 1 and Table 3 (per-seed values are the three files of each row)
    ('Tab. 1', 'policy only, val-300', 1.27, 'mean', f'baseline/{REL}.df.*', None),
    ('Tab. 1', 'policy only, agent s', 51, 'agent_s', f'baseline/{REL}.df.*', None),
    ('Tab. 1', 'baseline planner, val-300', 1.38, 'mean', f'baseline/{REL}.goal.*', None),
    ('Tab. 1', 'baseline planner, agent s', 160, 'agent_s', f'baseline/{REL}.goal.*', None),
    ('Tab. 1', 'baseline planner, unseen-100', 1.38, 'mean', f'unseen100/planning/{REL}.goal.*', None),
    ('Tab. 1', 'planner with recovery, val-300', 2.34, 'mean', f'planning/{REL}.plan.{FULL}_temp0.7.{VAL}', None),
    ('Tab. 1', 'planner with recovery, agent s', 151, 'agent_s', f'planning/{REL}.plan.{FULL}_temp0.7.{VAL}', None),
    ('Tab. 1', 'planner with recovery, unseen-100', 2.27, 'mean', f'unseen100/planning/{REL}.plan.{FULL}_temp0.7.*', None),
    ('Tab. 1', 'goal-conditioned T=0.1, val-300', 3.58, 'mean', 'training/val300-t01/*', None),
    ('Tab. 1', 'goal-conditioned T=0.1, agent s', 142, 'agent_s', 'training/val300-t01/*', None),
    ('Tab. 1', 'goal-conditioned T=0.1, unseen-100', 3.61, 'mean', 'training/held-t01/*', None),
    ('Tab. 1', 'submitted, val-300', 3.65, 'mean', 'training/dg256-val300-t01/*', None),
    ('Tab. 1', 'submitted, agent s', 143, 'agent_s', 'training/dg256-val300-t01/*', None),
    ('Tab. 1', 'submitted, unseen-100', 3.63, 'mean', 'training/dg256-held-t01/*', None),
    ('Sec. 4.1', 'submitted, four boxes', .72, 'ge4', 'training/dg256-val300-t01/*', None),
    ('Sec. 4.1', 'baseline planner, four boxes', .02, 'ge4', f'baseline/{REL}.goal.*', None),
    ('Tab. 2', 'submitted, one candidate, val-300', 3.65, 'mean', 'training/dg256-val300-t01-c1/*', None),
    ('Tab. 2', 'submitted, one candidate, unseen-100', 3.66, 'mean', 'training/dg256-held-t01-c1/*', None),
    ('Tab. 2', 'released policy, one candidate', 1.88, 'mean', f'planning/{REL}.plan.candidates1_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.*', None),
    ('Tab. 5', 'goal-conditioned T=0.7, val-300 (3 seeds)', 3.18, 'mean', 'training/temp07/gc-c3.*', None),
    ('Tab. 5', 'goal-conditioned T=0.7, unseen-100', 3.07, 'mean', 'unseen100/training-temp07/gc-c3.*', None),
    # Table 3 (Experiment B)
    ('Tab. 3', 'one context frame, seed 0', 3.15, 'mean', 'training/screening/gc.policy.plan.candidates16*', None),
    ('Tab. 3', 'three context frames, seed 0, same cluster', 3.22, 'mean', 'training/screening/gc-c3.policy.plan.candidates16*', None),
    ('Tab. 3', 'no goal token, seed 0', 2.71, 'mean', 'training/screening/df-c3.*', None),
    ('Tab. 3', 'goal token, seed 0, T=0.7', 3.24, 'mean', 'training/temp07/gc-c3.*', [0]),
    ('Tab. 3', 'goal-conditioned, seed 0, T=0.1', 3.55, 'mean', 'training/val300-t01/*', [0]),
    ('Tab. 3', 'world-model gradient, refit twice, T=0.1', 2.98, 'mean', 'training/cluster/n300/l3-hind03-t01/*', None),
    # Table 6 (planner ablation, per seed in the report; three-seed or two-seed mean here)
    ('Tab. 6', 'temperature 1.0', 1.97, 'mean', f'planning/{REL}.plan.{FULL}.{VAL}', None),
    ('Tab. 6', 'no patience, no layout check', 2.23, 'mean', f'planning/{REL}.plan.candidates16_coherence1.0_tau0.25_temp0.7.{VAL}', None),
    ('Tab. 6', 'no coherence (seeds 2, 3)', 2.18, 'mean', f'planning/{REL}.plan.candidates16_layoutTrue_patience16_tau0.25_temp0.7.{VAL}', None),
    ('Tab. 6', 'temperature only (seeds 2, 3)', 2.10, 'mean', f'planning/{REL}.plan.candidates16_tau0.25_temp0.7.{VAL}', None),
    ('Tab. 6', 'no world-model score (seeds 2, 3)', 2.07, 'mean', f'planning/{REL}.plan.{FULL}_temp0.7_wm_weight0.{VAL}', None),
    ('Tab. 6', 'CEM, seed 0', 1.73, 'mean', 'planning/ideas/*cem1*', None),
    ('Tab. 6', 'later subgoals, seed 0', 2.19, 'mean', 'planning/ideas/*lookahead1*', None),
    ('Tab. 6', 'two blocks per plan, seed 0', 2.18, 'mean', 'planning/ideas/*execute2*', None),
    # Tables 4 and 7 (fine-tuning variants, seed 0)
    ('Tab. 4/7', 'DAgger, T=0.1', 3.64, 'mean', 'training/dg256-val300-t01/*', [0]),
    ('Tab. 7', 'DAgger, T=0.7, first 100 scenes', 3.33, 'mean', 'training/cluster/dg1-b256/*', None),
    ('Tab. 7', 'DAgger, more data (batch 256)', 3.67, 'mean', 'training/cluster/n300/dg2b256-t01/*', None),
    ('Tab. 7', 'DAgger, more data (batch 512)', 3.65, 'mean', 'training/cluster/n300/dg2b512-t01/*', None),
    ('Tab. 7', 'DAgger, second round (batch 256)', 3.65, 'mean', 'training/cluster/n300/dg3-b256-t01/*', None),
    ('Tab. 7', 'DAgger, second round (batch 512)', 3.62, 'mean', 'training/cluster/n300/dg3-b512-t01/*', None),
    ('Tab. 7', 'DAgger, both rounds from the goal-conditioned policy', 3.66, 'mean', 'training/cluster/n300/dg3-gc512-t01/*', None),
    ('Tab. 7', 'one frame + hindsight imitation, T=0.7', 3.24, 'mean', 'training/temp07/gc-op.*', [0]),
    ('Tab. 7', 'one frame + hindsight imitation, T=0.2', 3.02, 'mean', 'training/cluster/n300/gcop-t02/*', None),
    ('Tab. 7', 'best of 16, T=0.7 (reward temp 0)', 3.18, 'mean', 'training/screening/l1-rw0.policy*', None),
    ('Tab. 7', 'best of 16, T=0.7 (reward temp 0.5)', 3.20, 'mean', 'training/screening/l1-rw05.policy*', None),
    ('Tab. 7', 'best of 16, T=0.7 (batch 1024)', 3.32, 'mean', 'training/screening/l1-rw0-b1k.policy*', None),
    ('Tab. 4/7', 'best of 16, T=0.2', 3.53, 'mean', 'training/cluster/n300/rw-t02/*', None),
    ('Tab. 7', 'best of 16, 30k steps, T=0.1', 3.51, 'mean', 'training/cluster/n300/rw30k-t01/*', None),
    ('Tab. 7', 'WM gradient, released model, one frame', 2.80, 'mean', 'training/screening/gc-wm.policy.plan.candidates16*', None),
    ('Tab. 7', 'WM gradient, released model, one frame, + imitation', 2.60, 'mean', 'training/screening/gc-op-wm.policy.plan.candidates16*', None),
    ('Tab. 7 / Sec. 4.4', 'WM gradient, released model, fine-tune', 2.39, 'mean', 'training/cluster/l1-sub03-oldwm/*', None),
    ('Tab. 7 / Sec. 4.4', 'WM gradient, refit once, subgoal target', 2.57, 'mean', 'training/cluster/l1-sub03/*', None),
    ('Tab. 7', 'WM gradient, refit once, hindsight target', 2.85, 'mean', 'training/cluster/l1-hind03/*', None),
    ('Tab. 7', 'WM gradient, refit once, no imitation term', 2.45, 'mean', 'training/cluster/l1-sub03-nh/*', None),
    ('Tab. 7', 'WM gradient, refit once, weight 1.0', 2.47, 'mean', 'training/screening/l1-sub10.*', None),
    ('Tab. 4/7', 'WM gradient, refit once, T=0.2', 2.91, 'mean', 'training/cluster/n300/l1hind-t02/*', None),
    ('Tab. 7', 'WM gradient, refit once, weight 0.03, T=0.7', 2.57, 'mean', 'training/cluster/n300/l2s003-t07/*', None),
    ('Tab. 7', 'WM gradient, refit once, weight 0.03, T=0.2', 2.64, 'mean', 'training/cluster/n300/l2s003-t02/*', None),
    ('Tab. 7', 'WM gradient, refit twice, T=0.7', 2.85, 'mean', 'training/cluster/n300/l3-hind03-t07/*', None),
    ('Tab. 7', 'action gain 1.15', 3.05, 'mean', 'training/cluster/sw-speed115/*', None),
    ('Tab. 7', 'action gain 1.3', 1.22, 'mean', 'training/cluster/sw-speed130/*', None),
    ('Sec. 4.4', 'goal-conditioned policy ranked by the refit model', 3.57, 'mean', 'training/cluster/n300/gcc3-wm2-t01/*', None),
    ('Sec. 4.4', 'same policy ranked by the released model, same cluster', 3.57, 'mean', 'training/cluster/n300/gc-t01-s0/*', None),
    # Figure 2, left (seed 0)
    ('Fig. 2 left', 'T=0', 3.523, 'mean', 'training/cluster/sw-temp00/*', None),
    ('Fig. 2 left', 'T=0.1', 3.547, 'mean', 'training/val300-t01/*', [0]),
    ('Fig. 2 left', 'T=0.2', 3.553, 'mean', 'training/val300-t02/*', [0]),
    ('Fig. 2 left', 'T=0.3', 3.503, 'mean', 'training/cluster/sw-temp03/*', None),
    ('Fig. 2 left', 'T=0.4', 3.403, 'mean', 'training/cluster/sw-temp04/*', None),
    ('Fig. 2 left', 'T=0.5', 3.333, 'mean', 'training/cluster/sw-temp05/*', None),
    ('Fig. 2 left', 'T=0.7', 3.243, 'mean', 'training/temp07/gc-c3.*', [0]),
    ('Fig. 2 left', 'T=1.0', 3.020, 'mean', 'training/cluster/sw-temp10/*', None),
    ('Fig. 2 left', 'released policy, T=0.7', 2.340, 'mean', f'planning/{REL}.plan.{FULL}_temp0.7.{VAL}', [0]),
    ('Fig. 2 left', 'released policy, T=1.0', 1.977, 'mean', f'planning/{REL}.plan.{FULL}.{VAL}', [0]),
    # Figure 2, right (score, then agent seconds)
    *[(f'Fig. 2 right', f'released policy, {n} candidates', v, 'mean',
       f'planning/{REL}.plan.candidates{n}_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.{VAL}', None)
      for n, v in ((1, 1.882), (2, 1.955), (4, 2.153), (8, 2.256), (32, 2.372), (64, 2.405))],
    *[(f'Fig. 2 right', f'released policy, {n} candidates, agent s', v, 'agent_s',
       f'planning/{REL}.plan.candidates{n}_coherence1.0_layoutTrue_patience16_tau0.25_temp0.7.{VAL}', None)
      for n, v in ((1, 48.7), (2, 103.5), (4, 106.4), (8, 115.5), (32, 245.7), (64, 477.0))],
    ('Fig. 2 right', 'goal-conditioned, 1 candidate', 3.588, 'mean', 'training/val300-t01-c1/*', None),
    ('Fig. 2 right', 'goal-conditioned, 1 candidate, agent s', 45.1, 'agent_s', 'training/val300-t01-c1/*', None),
    ('Fig. 2 right', 'goal-conditioned, 4 candidates (seed 0)', 3.570, 'mean', 'training/val300-t01-c4/*', None),
    ('Fig. 2 right', 'goal-conditioned, 4 candidates, agent s', 97.9, 'agent_s', 'training/val300-t01-c4/*', None),
    ('Fig. 2 right', 'DAgger, 1 candidate, agent s', 44.7, 'agent_s', 'training/dg256-val300-t01-c1/*', None),
    ('Fig. 2 right', 'DAgger, 4 candidates (seed 0)', 3.697, 'mean', 'training/dg256-val300-t01-c4/*', None),
    ('Fig. 2 right', 'DAgger, 4 candidates, agent s', 96.2, 'agent_s', 'training/dg256-val300-t01-c4/*', None),
    # Failure analysis
    ('Sec. 4.5', 'goal-conditioned T=0.2, 900 episodes', 3.56, 'mean', 'training/val300-t02/*', None),
    ('Sec. 4.5', 'goal-conditioned T=0.2, four boxes', .67, 'ge4', 'training/val300-t02/*', None),
    ('Sec. 4.5', 'planner with recovery, four boxes', .18, 'ge4', f'planning/{REL}.plan.{FULL}_temp0.7.{VAL}', None),
]


def load(pattern, seeds):
    out = []
    for f in sorted(glob.glob(str(ROOT/pattern))):
        if not f.endswith('.json'):
            continue
        d = json.load(open(f))
        if seeds is None or d['sample_seed'] in seeds:
            out.append((f, d))
    return out


def main():
    rows, bad = [], 0
    for where, what, value, stat, pattern, seeds in E:
        runs = load(pattern, seeds)
        eps = [e for _, d in runs for e in d['episodes']]
        if not eps:
            got = float('nan')
        elif stat == 'mean':
            got = sum(e['max_placed'] for e in eps)/len(eps)
        elif stat == 'agent_s':
            got = sum(e['agent_s'] for e in eps)/len(eps)
        else:
            got = sum(e['max_placed'] >= 4 for e in eps)/len(eps)
        tol = .6 if stat == 'agent_s' and value >= 50 and value == int(value) else .06 if stat == 'agent_s' else .0051
        ok = abs(got-value) <= tol
        bad += not ok
        d = runs[0][1] if runs else {}
        per = ' / '.join(f"{r['summary']['mean_max_placed']:.2f}" for _, r in runs) if stat == 'mean' and len(runs) > 1 else ''
        rows.append((where, what, value, got, len(runs), len(eps), per, d.get('kind', ''), json.dumps(d.get('config', {})),
                     pattern, ok))
        print(f"{'ok ' if ok else 'BAD'} {where:18s} {what:52s} report {value:<7} files {got:8.3f}  ({len(runs)} runs, {len(eps)} episodes)")
    print(f'{len(rows)} numbers, {bad} mismatches')
    if '--markdown' in sys.argv:
        md = ROOT.parent/'EXPERIMENTS.md'
        head = md.read_text().split('<!-- numbers -->')[0]
        lines = ['| Where | What | Report | From files | Per seed | Runs x episodes | `--kind`, `--configs` | Files under `results/` |',
                 '|---|---|---|---|---|---|---|---|']
        for where, what, value, got, n, m, per, kind, cfg, pattern, ok in rows:
            lines.append(f'| {where} | {what} | {value} | {got:.3f} | {per} | {n} x {m//max(n, 1)} | `{kind}` `{cfg}` | `{pattern}` |')
        md.write_text(head+'<!-- numbers -->\n'+'\n'.join(lines)+'\n')
    return bad


if __name__ == '__main__':
    sys.exit(main())
