"""Plot the measured force history through the first physical opposition failure."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    with np.load(HERE / 'observations.npz') as data:
        release = data['upper_release']
        hold = data['hold'][:len(release)]
        live = data['live_release']
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.0), sharex=True)
    plt.subplots_adjust(top=.89, bottom=.08, left=.10, right=.97, hspace=.45)
    fig.suptitle('Right-hand release after the two-foot hold', fontsize=17, x=.1, y=.98, ha='left')
    fig.text(.10, .925, 'Continuous lower launch  ·  25.000 s capture  ·  native contact samples every 1 ms', color='#4c5968', fontsize=10)
    source_clear = 26.049
    last = release[-1, 0]
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#d7dce0', lw=.6)
        ax.axvline(source_clear, linestyle=':', color='#526270', lw=1.1)
        ax.axvline(last, linestyle='--', color='#83333b', lw=.95)
        ax.margins(x=.01)
    ax = axes[0]
    ax.set_title('Right-hand unloading', loc='left', fontweight='bold', fontsize=11)
    ax.plot(hold[:, 0], hold[:, 2], color='#738291', lw=1.2, label='Closed hold')
    ax.plot(live[:, 0], live[:, 2], color='#cf7342', lw=1.0, label='Live four-support servo')
    ax.plot(release[:, 0], release[:, 2], color='#105a73', lw=1.0, label='Aligned upper-hand servo')
    ax.set_ylabel('Signed force (N)')
    ax.set_ylim(-30, 95)
    ax.legend(loc='upper left', ncol=3, fontsize=8, frameon=False)
    ax = axes[1]
    ax.set_title('Vertical support from both soles', loc='left', fontweight='bold', fontsize=11)
    for i, (name, color) in enumerate([('Left sole', '#8e4975'), ('Right sole', '#24776f')], 3):
        ax.plot(hold[:, 0], hold[:, i], ls='--', alpha=.7, color=color, lw=1.1)
        ax.plot(release[:, 0], release[:, i], color=color, lw=1.1, label=name)
    ax.plot([], [], ls='--', color='#62717f', label='Closed hold')
    ax.legend(loc='center left', ncol=3, fontsize=8, frameon=False)
    ax.set_ylabel('Signed force (N)')
    ax = axes[2]
    ax.set_title('Left-hand opposition during the aligned release', loc='left', fontweight='bold', fontsize=11)
    for i, (name, color) in enumerate([('Thumb', '#a03445'), ('Index', '#3476aa'), ('Middle', '#b48a22'), ('Ring', '#7b699d'), ('Little', '#368275')], 15):
        ax.plot(release[:, 0], release[:, i], color=color, lw=1 if i != 15 else 1.6, label=name)
    ax.set_ylim(-1.0, 24.0)
    ax.scatter([last], [release[-1, 15]], s=24, color='#a03445', zorder=5)
    ax.axhline(1, color='#393e40', lw=.8, ls=':')
    ax.legend(loc='upper left', frameon=False, ncol=5, fontsize=8)
    ax.set_ylabel('Pad normal force (N)')
    ax.set_xlabel('Time from the lower launch (s)')
    ax.set_xlim(25, 26.345)
    ax.set_xticks([25, 25.2, 25.4, 25.6, 25.8, 26, 26.2, 26.322], labels=['25.0', '25.2', '25.4', '25.6', '25.8', '26.0', '26.2', '26.322'])
    fig.savefig(HERE / 'first_failure.png', dpi=175, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
