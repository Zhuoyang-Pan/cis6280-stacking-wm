"""Figures for the report: python report/figures.py (numbers are the evaluate.py results listed in the report tables)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
# mean boxes on val-300, sample seed 0, goal-conditioned policy, 16 candidates
temp = [0, .1, .2, .3, .4, .5, .7, 1.]
score = [3.523, 3.547, 3.553, 3.503, 3.403, 3.333, 3.243, 3.020]
ax[0].plot(temp, score, 'o-', color='C0', label='goal-conditioned policy')
# released policy, same planner (val-300, seed 0)
ax[0].plot([.7, 1.], [2.340, 1.977], 's--', color='C1', label='released policy')
ax[0].set_xlabel('sampler temperature'); ax[0].set_ylabel('mean boxes (val-300, seed 0)')
ax[0].legend(frameon=False, fontsize=8); ax[0].grid(alpha=.3)

# score vs agent seconds per episode, 32 workers on 4 V100
ax[1].plot([48.7, 103.5, 106.4, 115.5, 151.0, 245.7, 477.0], [1.882, 1.955, 2.153, 2.256, 2.341, 2.372, 2.405],
           's--', color='C1', label='released policy, 1-64 cand.')
ax[1].plot([45.1, 97.9, 141.8], [3.588, 3.570, 3.580], 'o-', color='C0', label='goal-conditioned, 1/4/16 cand.')
ax[1].plot([44.7, 96.2, 143.0], [3.652, 3.697, 3.648], 'd-', color='C2', label='+ DAgger, 1/4/16 cand.')
ax[1].plot([160.3], [1.385], 'k^', label='baseline planner')
ax[1].axvline(3*160.3, color='gray', ls=':', lw=1)
ax[1].set_xlabel('agent seconds per episode'); ax[1].set_ylabel('mean boxes (val-300)')
ax[1].set_xscale('log'); ax[1].set_xticks([50, 100, 200, 400]); ax[1].set_xticklabels(['50', '100', '200', '400'])
ax[1].minorticks_off(); ax[1].set_ylim(1.2, 3.9)
ax[1].legend(frameon=False, fontsize=7, loc='center right', bbox_to_anchor=(1., .62)); ax[1].grid(alpha=.3)
fig.tight_layout()
fig.savefig('report/curves.pdf')


def rollouts():
    """Frames of the submitted agent (videos from evaluate.py --videos 16 --scenes 16 --sample-seeds 0 --out-dir runs/vid/entry)."""
    import glob
    import imageio.v3 as iio
    rows = [(100072, [0, 314, 649, 1009, 1300, 1478], 'success'), (100060, [993, 1013, 1033, 1073, 1113, 1253], 'failure')]
    fig, ax = plt.subplots(2, 6, figsize=(7.2, 2.55))
    for r, (seed, steps, tag) in enumerate(rows):
        v = iio.imread(glob.glob(f'runs/vid/entry/videos/*s{seed}.mp4')[0])
        for c, s in enumerate(steps):
            ax[r, c].imshow(v[min(s//5, len(v)-1)][:128, 128:])
            ax[r, c].set_title(f'step {s}', fontsize=7, pad=2); ax[r, c].axis('off')
        ax[r, 0].text(-.08, .5, tag, rotation=90, va='center', ha='center', fontsize=8, transform=ax[r, 0].transAxes)
    fig.subplots_adjust(left=.03, right=1, top=.94, bottom=0, wspace=.03, hspace=.14)
    fig.savefig('report/rollouts.pdf', dpi=200)


rollouts()
