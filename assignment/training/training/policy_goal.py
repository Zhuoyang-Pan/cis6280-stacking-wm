"""Goal-conditioned diffusion-forcing policy (Training track).

Same network as DFPolicy plus one extra conditioning token: the latent of a future frame of
the same episode (hindsight relabelling), 1..goal_max blocks ahead. At test time the token is
the latent of the planner's active subgoal image. The goal is dropped with probability
goal_drop during training, so the model can also run unconditionally or with guidance.

Two optional extra training signals, both on the released on-policy rollouts (Stage 4 data: states
the released policy visited, 16 candidate chunks per state, and the latents each chunk really led to):

  --onpolicy DIR   hindsight imitation: a candidate chunk is a correct label for "reach the latent
                   this chunk reached after j blocks", so it is added to the flow-matching loss.
  --wm-weight W    analytic gradient through the frozen world model (in the spirit of SuperMimic,
                   arXiv 2610.28480): sample a chunk from the policy with a few Euler steps, roll it
                   out in the world model, and backpropagate the latent distance to the goal at the
                   block where the goal is due.

Train:
  python -m assignment.training.training.policy_goal --cache dataset/derived/jepa-cache-4cube-20k \
    --latents dataset/derived/latents-smwm-c3 --out gc-c1 --context 1 --max-sigma 0.04 --steps 100000
"""
import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
import glob
from pathlib import Path
import time

import numpy as np

import torch
from torch import nn

from assignment.training.training.jepa import amp_dtype, autocast, modulate
from assignment.training.training.policy import DFPolicy, LatentData, PolicyConfig, save_policy, timestep_embedding


@dataclass
class GoalPolicyConfig(PolicyConfig):
    goal_drop: float = .15
    goal_min: int = 1
    goal_max: int = 24


class GoalLatentData(LatentData):
    def sample(self, generator, batch, goal_min=1, goal_max=24):
        g = self.anchors[torch.randint(len(self.anchors), (batch,), device=self.device, generator=generator)]
        back = torch.arange(self.context-1, -1, -1, device=self.device)
        ctx = torch.maximum(g[:, None]-back, self.first[g][:, None])
        steps = g[:, None]+torch.arange(self.horizon, device=self.device)
        mask = steps < self.limit[g][:, None]
        steps = torch.minimum(steps, self.limit[g][:, None]-1)
        k = torch.randint(goal_min, goal_max+1, (batch,), device=self.device, generator=generator)
        goal = torch.minimum(g+k, self.limit[g])
        return self.normalize(self.z[ctx]), self.normalize(self.z[goal]), self.actions[steps].float(), mask


class GoalDFPolicy(DFPolicy):
    """Tokens: goal, `context` latents, `horizon` noisy action blocks."""

    def __init__(self, cfg):
        super().__init__(cfg)
        d, c, h = cfg.dim, cfg.context+1, cfg.horizon
        self.goal_in = nn.Sequential(nn.Linear(cfg.latent_dim, d), nn.GELU(), nn.Linear(d, d))
        self.null_goal = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, c+h, d)*.02)
        q, k = torch.arange(c+h)[:, None], torch.arange(c+h)[None]
        self.register_buffer('mask', (k < c) | (k <= q), persistent=False)

    def forward(self, z, x, t, goal=None, drop=None):
        """goal: (B, latent) or None (unconditional); drop: (B,) bool, goals to replace by the null token."""
        b, h = len(z), x.size(1)
        g = self.null_goal.expand(b, 1, -1)
        if goal is not None:
            g_in = self.goal_in(goal)[:, None]
            g = g_in if drop is None else torch.where(drop[:, None, None], g.to(g_in.dtype), g_in)
        c = z.size(1)+1
        tokens = torch.cat([g, self.obs_in(z), self.act_in(x)], 1)+self.pos[:, :c+h]
        cond = torch.cat([self.obs_cond.expand(b, c, -1), self.t_embed(timestep_embedding(t, 256))], 1)
        mask = self.mask[:c+h, :c+h]
        for block in self.blocks:
            tokens = block(tokens, cond, mask)
        shift, scale = self.out_ada(cond[:, c:]).chunk(2, -1)
        return self.out(modulate(self.norm(tokens[:, c:]), shift, scale))

    def loss(self, z, goal, actions, mask, generator=None):
        t = torch.rand(actions.shape[:2], device=actions.device, generator=generator)
        eps = torch.randn(actions.shape, device=actions.device, generator=generator)
        drop = torch.rand(len(z), device=z.device, generator=generator) < self.cfg.goal_drop
        x = (1-t[..., None])*actions+t[..., None]*eps
        err = (self(z, x, t, goal, drop).float()-(eps-actions)).square().mean(-1)
        return (err*mask).sum()/mask.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, z, steps=None, n_steps=10, lag=0, generator=None, goal=None, guidance=0., noise=None):
        """Euler sampler (lag 0). guidance w > 0: v = v_goal + w (v_goal - v_uncond)."""
        h = steps or self.cfg.horizon
        x = noise if noise is not None else torch.randn(len(z), h, self.cfg.action_dim, device=z.device,
                                                        generator=generator)
        for s in range(n_steps):
            t = torch.full((len(z), h), 1-s/n_steps, device=z.device)
            v = self(z, x, t, goal).float()
            if goal is not None and guidance:
                v = v+guidance*(v-self(z, x, t).float())
            x = x-v/n_steps
        return x


class OnPolicyData:
    """On-policy states with candidate chunks and their true latent outcomes, resident on the GPU."""

    def __init__(self, root, split, device):
        parts = {}
        for f in sorted(glob.glob(str(Path(root)/f'{split}-r*.npz'))):
            with np.load(f) as d:
                for k in ('past', 'chunks', 'ctx', 'tgt')+(('goal_z',) if 'goal_z' in d.files else ()):
                    parts.setdefault(k, []).append(d[k])
        self.past, self.chunks, self.ctx, self.tgt = (torch.from_numpy(np.concatenate(parts[k])).to(device)
                                                      for k in ('past', 'chunks', 'ctx', 'tgt'))
        self.n, self.k, self.h = self.chunks.shape[:3]
        self.device = device
        # Latent of the subgoal that was active at each state (only in collect_onpolicy_goal shards).
        self.goal_z = torch.from_numpy(np.concatenate(parts['goal_z'])).to(device) if 'goal_z' in parts else None

    def sample(self, generator, batch, min_step=4):
        """ctx (B,3,D) raw latents, past (B,2,A), chunk (B,h,A), goal (B,D) raw latent, j (B,) block index."""
        r = lambda hi: torch.randint(hi, (batch,), device=self.device, generator=generator)  # noqa: E731
        i, c = r(self.n), r(self.k)
        self.index = i
        j = min_step-1+r(self.h-min_step+1)
        return self.ctx[i].float(), self.past[i].float(), self.chunks[i, c].float(), self.tgt[i, c, j].float(), j


def sample_rewarded(op, generator, batch, temp):
    """Reward-weighted pick among the K executed candidates of a state (advantage-weighted regression).

    Reward = minus the true squared latent distance to the active subgoal after the chunk, measured in the
    simulator rollouts (no world model). Candidate c is drawn with probability softmax(-z-scored distance/temp);
    temp 0 takes the best one. Returns ctx, past, chunk, goal (the active subgoal latent).
    """
    if not hasattr(op, 'cost'):
        d = (op.tgt[:, :, -1].float()-op.goal_z[:, None].float()).square().sum(-1)
        op.cost = (d-d.mean(1, keepdim=True))/d.std(1, keepdim=True).clamp(min=1e-6)
    i = torch.randint(op.n, (batch,), device=op.device, generator=generator)
    cost = op.cost[i]
    c = cost.argmin(1) if temp <= 0 else torch.multinomial(torch.softmax(-cost/temp, 1), 1, generator=generator)[:, 0]
    return op.ctx[i].float(), op.past[i].float(), op.chunks[i, c].float(), op.goal_z[i].float()


def wm_rollout(wm, ctx, acts, steps, dtype):
    """Differentiable autoregressive rollout of the frozen world model (same as Stage 4's rollout)."""
    c = wm.cfg.context
    with autocast(dtype):
        act_emb = wm.action_encoder(acts)
    hist, preds = ctx, []
    for _ in range(steps):
        window = hist[:, -c:]
        first = hist.size(1)-window.size(1)
        with autocast(dtype):
            pred = wm.predict(window, act_emb[:, first:first+window.size(1)])[:, -1:]
        preds.append(pred.float())
        hist = torch.cat([hist, preds[-1]], 1)
    return torch.cat(preds, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=1)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--goal-drop', type=float, default=.15)
    p.add_argument('--goal-max', type=int, default=24)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=20000)
    p.add_argument('--max-sigma', type=float, default=None)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--onpolicy', type=Path, default=None, help='Stage 4 on-policy shards (hindsight imitation)')
    p.add_argument('--onpolicy-batch', type=int, default=256)
    p.add_argument('--wm', type=Path, default=None, help='frozen world model for the analytic-gradient term')
    p.add_argument('--wm-weight', type=float, default=0.)
    p.add_argument('--wm-start', type=int, default=10000, help='step at which the world-model term switches on')
    p.add_argument('--wm-steps', type=int, default=4, help='Euler steps of the differentiable sampler')
    p.add_argument('--wm-temp', type=float, default=.7)
    p.add_argument('--no-hindsight', action='store_true', help='use on-policy states for the WM term only')
    p.add_argument('--wm-target', choices=('hindsight', 'subgoal'), default='hindsight',
                   help="WM term target: a latent another candidate reached, or the state's active subgoal "
                        "(final predicted latent, the quantity the planner ranks by)")
    p.add_argument('--reward-temp', type=float, default=None,
                   help='imitate on-policy candidates weighted by their true outcome (0 = best of K); '
                        'needs collect_onpolicy_goal shards')
    p.add_argument('--init', type=Path, default=None, help='warm-start from this policy checkpoint')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda'
    dtype = amp_dtype(training=True)
    train = GoalLatentData(args.cache, args.latents, 'train', args.context, args.horizon, device, args.max_sigma)
    val = GoalLatentData(args.cache, args.latents, 'val', args.context, args.horizon, device, args.max_sigma)
    stats = json.loads((args.latents/'latents.json').read_text())
    cfg = GoalPolicyConfig(latent_dim=stats['dim'], context=args.context, horizon=args.horizon,
                           goal_drop=args.goal_drop, goal_max=args.goal_max)
    model = GoalDFPolicy(cfg).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)['state_dict'])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay, other = [], []
    for name, prm in model.named_parameters():
        (decay if prm.ndim >= 2 and name not in ('pos', 'null_goal') else other).append(prm)
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=args.weight_decay), dict(params=other, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, goal=True,
                encoder=stats['model'], latents=str(args.latents), z_mean=stats['mean'], z_std=stats['std'],
                action_mean=train.a_mean.tolist(), action_std=train.a_std.tolist(),
                train_anchors=len(train.anchors), val_anchors=len(val.anchors))
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    print(json.dumps(dict(stage='start', train_anchors=len(train.anchors), val_anchors=len(val.anchors))), flush=True)
    op = OnPolicyData(args.onpolicy, 'train', device) if args.onpolicy else None
    wm = None
    if args.wm_weight:
        from assignment.training.training.jepa import load_model
        wm, _ = load_model(args.wm, device)
        wm.requires_grad_(False)
    z_mean, z_std = train.z_mean, train.z_std
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)
    log = open(args.out/'train-log.jsonl', 'a')
    t0, running = time.time(), []
    for step in range(1, args.steps+1):
        z, goal, actions, mask = train.sample(gen, args.batch, cfg.goal_min, cfg.goal_max)
        wm_loss = 0.
        if op is not None:
            if args.reward_temp is not None:
                ctx, past, chunk, g_raw = sample_rewarded(op, gen, args.onpolicy_batch, args.reward_temp)
                j = None
            else:
                ctx, past, chunk, g_raw, j = op.sample(gen, args.onpolicy_batch)
            z_op, g_op = ((ctx[:, -cfg.context:]-z_mean)/z_std), (g_raw-z_mean)/z_std
            if not args.no_hindsight:
                z, goal = torch.cat([z, z_op]), torch.cat([goal, g_op])
                actions, mask = torch.cat([actions, chunk]), torch.cat([mask, mask.new_ones(len(chunk), mask.shape[1])])
        with autocast(dtype):
            loss = model.loss(z, goal, actions, mask, gen)
        if wm is not None and step > args.wm_start:
            if args.wm_target == 'subgoal':
                g_raw, j = op.goal_z[op.index].float(), torch.full_like(j, chunk.size(1)-1)
            g_wm = (g_raw-z_mean)/z_std
            x = torch.randn(chunk.shape, device=device, generator=gen)*args.wm_temp
            for k in range(args.wm_steps):
                t = torch.full(x.shape[:2], 1-k/args.wm_steps, device=device)
                with autocast(dtype):
                    v = model(z_op, x, t, g_wm)
                x = x-v.float()/args.wm_steps
            pred = wm_rollout(wm, ctx, torch.cat([past, x], 1), x.size(1), dtype)
            reached = pred[torch.arange(len(j), device=device), j]
            wm_loss = ((reached-g_raw)/z_std).square().mean()
            loss = loss+args.wm_weight*wm_loss
            wm_loss = float(wm_loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        opt.step()
        sched.step()
        with torch.no_grad():
            d = min(args.ema, (1+step)/(10+step))
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-d)
        running.append((loss.item(), grad, wm_loss))
        if step % 100 == 0 or step == args.steps:
            row = dict(step=step, loss=sum(r[0] for r in running)/len(running),
                       grad_norm=sum(r[1] for r in running)/len(running),
                       wm_loss=sum(r[2] for r in running)/len(running), lr=sched.get_last_lr()[0],
                       steps_per_s=len(running)/(time.time()-t0))
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps:
                val_gen.manual_seed(1234)
                with torch.no_grad(), autocast(dtype):
                    z, goal, actions, mask = val.sample(val_gen, 4096, cfg.goal_min, cfg.goal_max)
                    cond = ema.sample(z, goal=goal, generator=val_gen)
                    unc = ema.sample(z, generator=val_gen)
                    row['eval'] = dict(val_loss=float(ema.loss(z, goal, actions, mask, val_gen)),
                                       mse_goal=float(((cond-actions).square().mean(-1)*mask).sum()/mask.sum()),
                                       mse_nogoal=float(((unc-actions).square().mean(-1)*mask).sum()/mask.sum()))
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
