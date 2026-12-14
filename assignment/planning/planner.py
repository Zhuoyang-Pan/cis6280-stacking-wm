"""Planning-track agent: GoalPlanningAgent with a subgoal pointer that can recover.

The frozen world model, policy and goals are used as released. Everything here runs on the
two camera views (the live frame and the provided subgoal frames); no simulator state.

Switches (all off reproduces GoalPlanningAgent exactly):
  patience  advance the subgoal pointer after this many blocks without progress (0 = never)
  floor     absolute lower bound on the advance threshold tau*gap, as a fraction of the
            median gap of the episode (0 = off)
  layout    pixel check of which boxes still rest at their initial spot; moves the pointer
            back to the pre-grasp subgoal when it has passed a pick that did not happen
  score     'final' | 'min' | 'mean' distance of the predicted latents to the subgoal
  lookahead also score the final predicted latent against the next subgoals
  cem       CEM refinement iterations over the candidate chunks
  temp      scale of the policy sampler's initial noise
  coherence weight of the penalty for deviating from the previously chosen plan
  speed     gain on the executed actions
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent

# Box hues (orange, blue, purple) in [0, 1); the goal zone (green, ~0.43) is left out.
HUES = ((.02, .14), (.52, .66), (.70, .86))


def box_labels(frames):
    """uint8 (N, H, W, 3) tensor -> (labels (N, H, W) in 0..3, hand mask (N, H, W) bool)."""
    x = frames.float()/255
    mx, mn = x.max(-1).values, x.min(-1).values
    d = mx-mn
    sat = d/mx.clamp(min=1e-6)
    r, g, b = x.unbind(-1)
    hue = torch.where(mx == r, ((g-b)/d.clamp(min=1e-6)) % 6,
                      torch.where(mx == g, (b-r)/d.clamp(min=1e-6)+2, (r-g)/d.clamp(min=1e-6)+4))/6
    colored = (sat > .45) & (mx > .25)
    labels = torch.zeros(x.shape[:-1], dtype=torch.uint8, device=x.device)
    for k, (lo, hi) in enumerate(HUES):
        labels[colored & (hue >= lo) & (hue <= hi)] = k+1
    hand = (sat < .2) & (mx > .6)
    return labels, hand


def dilate(mask, r):
    return F.max_pool2d(mask.float()[:, None], 2*r+1, 1, r)[:, 0] > 0


def origin_regions(labels, hand, min_px=12):
    """Connected box-coloured blobs of one frame, per camera view: (masks (C, H, W) bool, colours (C,))."""
    from scipy import ndimage
    lab = (labels*(~hand)).cpu().numpy()
    half = lab.shape[1]//2
    masks, colors = [], []
    for lo in (0, half):
        for k in range(1, len(HUES)+1):
            comp, n = ndimage.label(lab[:, lo:lo+half] == k)
            for c in range(1, n+1):
                m = np.zeros(lab.shape, bool)
                m[:, lo:lo+half] = comp == c
                if m.sum() >= min_px:
                    masks.append(m)
                    colors.append(k)
    return torch.from_numpy(np.array(masks)).to(labels.device), torch.tensor(colors, device=labels.device)


class SubgoalPlanner(GoalPlanningAgent):
    def __init__(self, policy_path, device='cuda', candidates=16, tau=.25, patience=0, floor=0.,
                 layout=False, hold=3, hand_radius=6, ahead=1, back=1, score='final', temp=1., fixed_noise=False,
                 coherence=0., decay=.5, wm_weight=1., goal_weight=0.,
                 lookahead=0, lookahead_weight=.5, cem=0, elites=4, cem_std=1., speed=1.,
                 **kwargs):
        super().__init__(policy_path, device, candidates=candidates, tau=tau, **kwargs)
        self.patience, self.floor, self.score = patience, floor, score
        self.layout, self.hold, self.hand_radius, self.ahead, self.back = layout, hold, hand_radius, ahead, back
        self.temp, self.fixed_noise = temp, fixed_noise
        self.coherence, self.decay, self.wm_weight = coherence, decay, wm_weight
        self.lookahead, self.lookahead_weight = lookahead, lookahead_weight
        self.cem, self.elites, self.cem_std = cem, elites, cem_std
        self.speed = speed  # gain on the executed actions (they are target increments, so >1 moves faster)
        self.goal_weight = goal_weight  # guidance for a goal-conditioned policy; None = run it unconditionally
        self.debug = os.environ.get('PLAN_DEBUG')

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.stalled = self.t = self.rewinds = 0
        self.log = []
        self.seed = seed
        self.noise = self.plan = None
        if goal_frames is None:
            return
        if self.floor:
            self.gap = self.gap.clamp(min=self.floor*self.gap.median())
        if self.layout:
            frames = np.concatenate([np.asarray(init_frame)[None], np.asarray(goal_frames)])
            labels, hand = box_labels(torch.from_numpy(np.ascontiguousarray(frames)).to(self.device))
            hand = dilate(hand, self.hand_radius)
            self.regions, self.colors = origin_regions(labels[0], hand[0])
            # Reference pick index of each region: first subgoal from which the box is gone for good.
            pres = self.presence(labels[1:], hand[1:]).cpu().numpy()        # (M, C), nan = occluded
            self.pick = np.full(pres.shape[1], np.inf)
            for c in range(pres.shape[1]):
                known = np.flatnonzero(~np.isnan(pres[:, c]))
                gone = [j for j in known if pres[j, c] < .5]
                while gone and not all(pres[j, c] < .5 for j in known if j >= gone[0]):
                    gone.pop(0)
                if gone:
                    self.pick[c] = gone[0]
            self.present = np.ones(len(self.pick), bool)
            self.flip = np.zeros(len(self.pick), int)

    def presence(self, labels, hand):
        """Fraction of each origin region still showing its box colour, nan where the hand hides it."""
        vis = self.regions[None] & ~hand[:, None]
        same = (vis & (labels[:, None] == self.colors[None, :, None, None])).sum((2, 3)).float()
        seen = vis.sum((2, 3)).float()
        frac = same/seen.clamp(min=1)
        frac[seen < .4*self.regions.sum((1, 2))[None]] = float('nan')
        return frac

    def goal_index(self, z, frame=None):
        before = self.index
        if self.tau:
            super().goal_index(z)
        last = len(self.goals)-1
        if self.index != before:
            self.stalled = 0
        else:
            self.stalled += 1
            if self.patience and self.stalled >= self.patience and self.index < last:
                self.index += 1
                self.stalled = 0
        if self.layout and len(self.pick):
            labels, hand = box_labels(torch.from_numpy(np.ascontiguousarray(frame)).to(self.device)[None])
            p = self.presence(labels, dilate(hand, self.hand_radius))[0].cpu().numpy()
            now = np.where(np.isnan(p), self.present, p > .5)
            self.flip = np.where(now != self.present, self.flip+1, 0)
            change = self.flip >= self.hold
            self.present = np.where(change, now, self.present)
            self.flip[change] = 0
            nxt = self.pick[self.present].min() if self.present.any() else np.inf
            if self.index >= nxt+self.ahead:
                self.index = int(max(nxt-self.back, 0))
                self.stalled = 0
                self.rewinds += 1
        if self.debug:
            self.log.append((self.t, self.index, float((z-self.goals[self.index]).square().sum()),
                             float(self.tau*self.gap[self.index]),
                             self.present.copy() if self.layout else None))
        self.t += 1
        return self.index

    def rank(self, blocks):
        """Lower is better: standardized world-model distance to the subgoal(s) plus plan coherence."""
        n = len(blocks)
        score = torch.zeros(n, device=blocks.device)
        if n > 1 and self.candidates_scored():
            past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
            acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
            with self._autocast():
                pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                            self.encoder.action_encoder(acts), self.generate)
            dist = (pred.float()-self.goals[self.index]).square().sum(-1)
            self.last_distance = dict(final=dist[:, -1], min=dist.min(1).values, mean=dist.mean(1))[self.score]
            for j in range(1, self.lookahead+1):
                # Look-ahead: also reward ending near the following subgoals, with geometric weights.
                nxt = self.goals[min(self.index+j, len(self.goals)-1)]
                self.last_distance = self.last_distance+self.lookahead_weight**j*(pred[:, -1].float()-nxt).square().sum(-1)
            score = score+self.standardize(self.last_distance)
        if n > 1 and self.coherence and self.plan is not None:
            # Backward coherence (as in Bidirectional Decoding): stay close to the plan chosen last time.
            k = min(self.generate-self.execute, len(self.plan)-self.execute)
            w = self.decay**torch.arange(k, device=blocks.device)
            diff = (blocks[:, :k]-self.plan[self.execute:self.execute+k]).square().mean(-1)
            score = score+self.coherence*self.standardize((diff*w).sum(-1))
        return score

    def candidates_scored(self):
        return self.wm_weight > 0

    @staticmethod
    def standardize(x):
        return (x-x.mean())/x.std().clamp(min=1e-6)

    def sample(self, z, goal=None):
        """policy.sample (lag 0) with the initial noise scaled by `temp` and optionally reused all episode.

        A goal-conditioned policy (Training track) also gets the z-scored latent of the active subgoal.
        """
        conditioned = hasattr(self.policy, 'goal_in') and self.goal_weight is not None
        if self.temp == 1 and not self.fixed_noise and not conditioned:
            return self.policy.sample(z, self.generate, self.n_steps, self.lag, self.generator)
        shape = (len(z), self.generate, self.policy.cfg.action_dim)
        if self.noise is None or not self.fixed_noise:
            self.noise = torch.randn(shape, device=z.device, generator=self.generator)
        x = self.noise*self.temp
        if conditioned:
            g = ((goal-self.z_mean)/self.z_std)[None].expand(len(z), -1)
            return self.policy.sample(z, self.generate, self.n_steps, goal=g, guidance=self.goal_weight, noise=x)
        for s in range(self.n_steps):
            t = torch.full(shape[:2], 1-s/self.n_steps, device=z.device)
            x = x-self.policy(z, x, t).float()/self.n_steps
        return x

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        ctx = self.encoder.cfg.context
        self.frames = (self.frames+[z])[-ctx:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z, frame)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n = self.candidates
            blocks = self.sample(torch.stack(pctx)[None].expand(n, -1, -1), goal)
            score = self.rank(blocks)
            for _ in range(self.cem):
                # CEM refinement in (z-scored) action space: refit a Gaussian to the elites, resample, re-rank.
                elite = blocks[score.topk(self.elites, largest=False).indices]
                std = elite.std(0, keepdim=True)*self.cem_std
                fresh = elite.mean(0, keepdim=True)+std*torch.randn(blocks.shape, device=blocks.device,
                                                                     generator=self.generator)
                blocks = torch.cat([elite, fresh[self.elites:]])
                score = self.rank(blocks)
            best = int(score.argmin())
            self.plan, self.sampled = blocks[best], blocks
            raw = np.clip((blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean)*self.speed, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        if self.debug and self.t == 358:
            os.makedirs(self.debug, exist_ok=True)
            np.save(f'{self.debug}/{self.seed}.npy', np.array(self.log, dtype=object), allow_pickle=True)
        return block
