"""Print one line per evaluate.py report: python scripts/summarize_runs.py runs/dev/*.json"""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    r = json.load(open(f)); e = r['episodes']; s = r['summary']
    print(f"{s['mean_max_placed']:.3f}", ' '.join(f"{v*100:5.1f}" for v in s['reached'].values()),
          f"grasp {s['grasped']*100:5.1f} agent_s {np.mean([x['agent_s'] for x in e]):6.1f} n {len(e)} seed {r['sample_seed']}",
          r['kind'], json.dumps(r['config']))
