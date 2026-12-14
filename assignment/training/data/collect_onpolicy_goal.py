"""On-policy chunk rollouts with the subgoal planner in the loop (training scenes only).

Same record layout as collect_onpolicy.py, but the scene is driven by SubgoalPlanner (so a
goal-conditioned policy sees the active subgoal), and the candidates stored at a recorded block
boundary are the ones the planner sampled there. Extra keys: goal (active subgoal index, int16)
and goal_z (its unnormalized latent, float16). The simulator is used here to roll out every
candidate from the saved state; this is training-time data collection only.

python -m assignment.training.data.collect_onpolicy_goal --policy runs/train/grasp/gc-c3/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --goals runs/loop/goals-train-n1200/goals.npz \
  --out dataset/onpolicy-gc-c3 --gpus 0,1,2,3 --workers 36
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

CONFIG = dict(candidates=16, temp=.7, tau=.25, patience=16, layout=True, coherence=1.)


def worker(rank, args, gpu, seeds):
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    try:
        import numpy as np
        import torch
        import mujoco
        torch.set_num_threads(1)
        from assignment.planning.planner import SubgoalPlanner
        from assignment.training.data.cache import STRIDE
        from assignment.training.data.recording import STATE_SPEC
        from assignment.training.data.task import StackTaskEnv, TaskConfig
        agent = SubgoalPlanner(args.policy, 'cuda', world_model=args.world_model, **{**CONFIG, **json.loads(args.config)})
        context = agent.encoder.cfg.context
        with np.load(args.goals) as f:
            index = {s: i for i, s in enumerate(f['seeds'].tolist())}
            sub_frames, sub_count, init_frames = f['sub_frames'], f['sub_count'], f['init_frames']
            goals = {s: (sub_frames[index[s], :sub_count[index[s]]], init_frames[index[s]]) for s in seeds}

        def save(sim):
            state = np.empty(mujoco.mj_stateSize(sim.model, STATE_SPEC), np.float64)
            mujoco.mj_getState(sim.model, sim.data, state, STATE_SPEC)
            return dict(state=state, targets=sim.targets.copy(), elapsed=sim.elapsed_steps, status=sim.status,
                        stop=sim.stop_reason, fin=sim.finalization_steps, hlen=len(sim.history))

        def restore(sim, snap):
            mujoco.mj_setState(sim.model, sim.data, snap['state'], STATE_SPEC)
            mujoco.mj_forward(sim.model, sim.data)
            sim.targets = snap['targets'].copy()
            sim.data.ctrl[:] = sim.targets
            sim.elapsed_steps = snap['elapsed']
            sim.status, sim.stop_reason = snap['status'], snap['stop']
            sim.finalization_steps = snap['fin']
            while len(sim.history) > snap['hlen']:
                sim.history.pop()
            sim.data.warning.number[:] = 0

        teacher = None
        if args.teacher:
            from assignment.training.data.teacher import BCPolicy

        def tile(sim):
            return np.concatenate(list(sim.render()), axis=1)

        buf, shard_id, total = [], 0, 0
        out = Path(args.out)

        def flush():
            nonlocal buf, shard_id
            if not buf:
                return
            name = f'train-r{rank:03d}-{shard_id:05d}.npz'
            with open(out / f'.tmp-{name}', 'wb') as f:
                np.savez(f, **{key: np.stack([b[key] for b in buf]) for key in buf[0]})
            os.replace(out / f'.tmp-{name}', out / name)
            buf, shard_id = [], shard_id + 1

        for seed in seeds:
            env = StackTaskEnv(TaskConfig(target_count=4, horizon=args.horizon, terminate_on_ground=False), seed)
            env.reset(('init', seed))
            env.env.resolution = 128
            sim = env.env
            agent.reset(*goals[seed], seed)
            if args.teacher:
                teacher = BCPolicy(sim, dict(checkpoint=str(args.teacher), execute=STRIDE))
            block = None
            for step in range(args.horizon):
                if step % STRIDE == 0:
                    block = agent.step(tile(sim))
                    if len(agent.frames) == context and np.random.default_rng([seed, step]).random() < args.keep:
                        snap = save(sim)
                        ok = True
                        if teacher is not None:
                            # DAgger label: what the privileged teacher does from this state for 16 blocks.
                            k = 1
                            shots = np.zeros((k, 16, 128, 256, 3), np.uint8)
                            acts = np.zeros((16, STRIDE, block.shape[-1]), np.float32)
                            teacher.queue = []
                            try:
                                for b in range(16):
                                    for i in range(STRIDE):
                                        acts[b, i] = teacher.action(sim, sim.elapsed_steps)[0]
                                        sim.step(acts[b, i])
                                    shots[0, b] = tile(sim)
                            except RuntimeError:
                                ok = False
                            blocks = torch.from_numpy((acts.reshape(1, 16, -1)-agent.a_mean)/agent.a_std)
                        else:
                            blocks = agent.sampled.float()
                            k = len(blocks)
                            raw = np.clip(blocks.cpu().numpy()*agent.a_std+agent.a_mean, -1, 1).reshape(k, 16, STRIDE, -1)
                            shots = np.zeros((k, 16, 128, 256, 3), np.uint8)
                            for c in range(k):
                                restore(sim, snap)
                                try:
                                    for b in range(16):
                                        for a in raw[c, b]:
                                            sim.step(a)
                                        shots[c, b] = tile(sim)
                                except RuntimeError:
                                    ok = False
                                    break
                        restore(sim, snap)
                        if ok:
                            with torch.no_grad():
                                tz = torch.cat([agent._encode(s) for s in shots])
                            past = agent.executed[len(agent.executed)-context:-1]
                            buf.append(dict(seed=np.int32(seed), step=np.int32(step), goal=np.int16(agent.index),
                                            goal_z=agent.goals[agent.index].cpu().numpy().astype(np.float16),
                                            past=torch.stack(past).cpu().numpy().astype(np.float16),
                                            chunks=blocks.cpu().numpy().astype(np.float16),
                                            ctx=torch.stack(agent.frames).cpu().numpy().astype(np.float16),
                                            tgt=tz.reshape(k, 16, -1).float().cpu().numpy().astype(np.float16)))
                            total += 1
                            if len(buf) >= args.shard:
                                flush()
                _, _, terminated, truncated, _ = env.step(block[step % STRIDE])
                if terminated or truncated:
                    break
            env.close()
        flush()
        print(json.dumps(dict(rank=rank, states=total, done=True)), flush=True)
    except Exception:
        print(json.dumps(dict(rank=rank, error=traceback.format_exc())), flush=True)
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True, help='Subgoal file for the training scenes to roll out')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--teacher', type=Path, default=None,
                   help='privileged BC teacher checkpoint: store its 16-block continuation of each recorded '
                        'state (DAgger labels) instead of the planner candidates')
    p.add_argument('--config', default='{}', help='JSON overrides of the planner config')
    p.add_argument('--gpus', default='0')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--scenes', type=int, default=0, help='Use only the first N scenes of the goal file (0 = all)')
    p.add_argument('--offset', type=int, default=0, help='Skip this many scenes of the goal file')
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--keep', type=float, default=0.08, help='Fraction of block boundaries recorded')
    p.add_argument('--shard', type=int, default=32)
    p.add_argument('--rank-offset', type=int, default=0)
    args = p.parse_args()
    import numpy as np
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.goals) as f:
        seeds = f['seeds'].tolist()
    seeds = seeds[args.offset:args.offset+args.scenes] if args.scenes else seeds[args.offset:]
    gpus = [int(g) for g in args.gpus.split(',')]
    o = args.rank_offset
    (args.out / f'meta-{o}.json').write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    ctx = mp.get_context('spawn')
    procs = [ctx.Process(target=worker, args=(o+r, args, gpus[r % len(gpus)], seeds[r::args.workers]))
             for r in range(args.workers)]
    t0 = time.time()
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
        if proc.exitcode:
            raise SystemExit(f'collector worker failed with exit code {proc.exitcode}')
    print(json.dumps(dict(done=True, wall_s=round(time.time()-t0))), flush=True)


if __name__ == '__main__':
    main()
