"""Overview and calibration figures of the link-update study, from the CSV outputs.

    python reproduce/sandwich/plot_link.py [--main main_v1] [--calibration truthcal_v1]

Reads results/sandwich/link_update/<main>/{block,decomposition,contrasts}.csv
(summarize_link.py) and <calibration>/calibration.csv (link_truth_calibration.py
summarize) and writes

  results/sandwich/link_update/link_update.{pdf,png}       eight-panel overview
  results/sandwich/link_update/<calibration>/calibration.pdf

Every point is a coverage (or SE/SD) over 200 datasets with +-1.96 Monte-Carlo
SE, except the truth-only calibration's fresh seeds (4,800 datasets).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_link as sl  # noqa: E402  (also applies the house rcParams)
from summarize_link import COLORS, LABELS, MARKERS, PANEL, REF_LINE, Z, n_axis, plt  # noqa: E402

RESULTS = HERE.parents[1]/'results'/'sandwich'/'link_update'
SETTINGS_A = [('binary', 'sigmoid'), ('binary', 'threshold'), ('cox', 'sigmoid'), ('cox', 'threshold')]
SETTINGS_B = [('binary', 'linear_dep'), ('binary', 'even_dep'), ('cox', 'linear_dep'), ('cox', 'even_dep')]
SHORT = {'sigmoid': 'sigmoid', 'threshold': 'thresh.', 'linear_dep': 'linear', 'even_dep': 'even'}
CAL_SERIES = [('pilot', 'AdamW pilot, seeds 0–199', '#D55E00', 'D', 'full'),
              ('truth_0', 'truth, same seeds', '#444444', 'o', 'full'),
              ('truth_new', 'truth, 4,800 fresh seeds', '#444444', 'o', 'none')]


def letter(ax, text):
    ax.text(-0.16, 1.06, text, transform=ax.transAxes, fontsize=13, fontweight='bold', va='bottom')


def category_dots(ax, frame, keys, key_cols, methods, value='coverage', err='coverage_mcse'):
    for k, method in enumerate(methods):
        xs, ys, es = [], [], []
        for i, key in enumerate(keys):
            row = frame[(frame.method == method) & np.all([frame[c] == v for c, v in zip(key_cols, key)], axis=0)]
            if len(row):
                xs.append(i+0.15*(k-(len(methods)-1)/2))
                ys.append(row[value].iloc[0])
                es.append(Z*row[err].iloc[0])
        ax.errorbar(xs, ys, yerr=es, fmt=MARKERS[method], ms=5, elinewidth=1.0, color=COLORS[method],
                    mfc='white' if method == 'fixed' else COLORS[method], label=LABELS[method])
    ax.set_xticks(range(len(keys)))
    ax.set_xlim(-0.6, len(keys)-0.4)
    for i in range(1, len(keys)):
        ax.axvline(i-0.5, color='#e5e5e5', lw=0.6, zorder=0)


def calibration_frame(main, calibration):
    """gamma_par of the output arm: main_v1 pilot vs the truth-only runs."""
    contr = pd.read_csv(RESULTS/main/'contrasts.csv')
    pilot = contr[(contr.study == 'A') & (contr.contrast == 'gamma_par') & (contr.method == 'output')
                  & contr.n.isin([20000, 100000])].copy()
    pilot['series'] = 'pilot'
    pilot['se_sd_mcse'] = pilot.se_sd/np.sqrt(2*(pilot.n_valid-1))
    cal = pd.read_csv(RESULTS/calibration/'calibration.csv')
    cal = cal[(cal.arm == 'output') & (cal.target == 'gamma_par') & (cal.interval == 'procedure')
              & cal.seeds.isin(['0-199', '200+'])].copy()
    cal['series'] = cal.seeds.map({'0-199': 'truth_0', '200+': 'truth_new'})
    cols = ['series', 'outcome', 'link', 'n', 'coverage', 'coverage_mcse', 'se_sd', 'se_sd_mcse']
    return pd.concat([pilot[cols], cal[cols]], ignore_index=True)


def calibration_panel(ax, frame, n, value, keys=SETTINGS_A):
    for k, (series, label, color, marker, fill) in enumerate(CAL_SERIES):
        part = frame[(frame.series == series) & (frame.n == n)]
        xs, ys, es = [], [], []
        for i, (o, g) in enumerate(keys):
            row = part[(part.outcome == o) & (part.link == g)]
            if len(row):
                xs.append(i+0.2*(k-1))
                ys.append(row[value].iloc[0])
                es.append(Z*row[value+'_mcse'].iloc[0])
        ax.errorbar(xs, ys, yerr=es, fmt=marker, ms=5, elinewidth=1.0, color=color,
                    mfc=color if fill == 'full' else 'white', label=label)
    ax.axhline(0.95 if value == 'coverage' else 1.0, **REF_LINE)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f'{PANEL[o]}\n{SHORT[g]}' for o, g in keys])
    ax.set_xlim(-0.6, len(keys)-0.4)
    for i in range(1, len(keys)):
        ax.axvline(i-0.5, color='#e5e5e5', lw=0.6, zorder=0)


def overview(main, calibration, out_base):
    block = pd.read_csv(RESULTS/main/'block.csv')
    decomp = pd.read_csv(RESULTS/main/'decomposition.csv')
    contr = pd.read_csv(RESULTS/main/'contrasts.csv')
    contr = contr[contr.status == 'ok']
    cal = calibration_frame(main, calibration)
    fig, axes = plt.subplots(2, 4, figsize=(15, 8.2))
    # A-D: gamma coverage against n, width 512
    gamma = block[(block.study == 'A') & (block.coordinate == 'gamma_block')]
    methods = ['native_frozen', 'input', 'output', 'both']
    for ax, (outcome, link), tag in zip(axes[0], SETTINGS_A, 'ABCD'):
        part = gamma[(gamma.outcome == outcome) & (gamma.link == link)]
        for k, method in enumerate(methods):
            m = part[part.method == method].sort_values('n')
            sl.series(ax, m.n, m.coverage, Z*m.coverage_mcse, method, k, len(methods))
        ax.axhline(0.95, **REF_LINE)
        n_axis(ax, sorted(part.n.unique()))
        ax.set_ylim(0.62, 1.0)
        ax.set_title(f'{PANEL[outcome]}, {PANEL[link]}')
        ax.set_xlabel('sample size $n$')
        letter(ax, tag)
    axes[0][0].set_ylabel('$\\gamma$ coverage, width 512\n(mean of 3 coordinates)')
    for ax in axes[0][1:]:
        ax.set_yticklabels([])
    # E: link-induced spread, sigmoid g
    ax = axes[1][0]
    sens = decomp[(decomp.study == 'A') & (decomp.link == 'sigmoid') & decomp.coordinate.isin(['gamma1', 'gamma2', 'gamma3'])]
    sens = sens.groupby(['outcome', 'method', 'n'], as_index=False).sd_L_over_se.mean()
    for method in ('native_frozen', 'output'):
        for outcome, ls in (('binary', '-'), ('cox', '--')):
            m = sens[(sens.method == method) & (sens.outcome == outcome)].sort_values('n')
            ax.plot(m.n, m.sd_L_over_se, ls=ls, marker=MARKERS[method], ms=5, lw=1.2, color=COLORS[method])
            if method == 'native_frozen':
                ax.annotate(PANEL[outcome], (m.n.iloc[-1], m.sd_L_over_se.iloc[-1]), xytext=(6, 0),
                            textcoords='offset points', va='center', fontsize=9, color='#333333')
    ax.axhline(0, color='#999999', lw=0.6)
    n_axis(ax, [2000, 20000, 100000])
    ax.set_xlim(1200, 260000)
    ax.set_ylabel('SD(link term) / median SE\n($\\gamma$, sigmoid $g$)')
    ax.set_xlabel('sample size $n$')
    ax.set_title('Link error in SE units')
    letter(ax, 'E')
    # F: index sum at n = 100,000
    ax = axes[1][1]
    part = contr[(contr.study == 'A') & (contr.contrast == 'beta_sum') & (contr.n == 100000)]
    category_dots(ax, part, SETTINGS_A, ['outcome', 'link'], ['fixed', 'input', 'output', 'both'])
    ax.set_xticklabels([f'{PANEL[o]}\n{SHORT[g]}' for o, g in SETTINGS_A])
    ax.axhline(0.95, **REF_LINE)
    ax.set_ylabel('coverage, $n$ = 100,000')
    ax.set_title('Index sum $\\mathbf{1}^\\top\\beta$, width 512')
    ax.set_xlabel('outcome, link')
    letter(ax, 'F')
    # G: gamma_perp under dependence, n = 100,000
    ax = axes[1][2]
    part = contr[(contr.study == 'B') & (contr.contrast == 'gamma_perp') & (contr.n == 100000)]
    category_dots(ax, part, SETTINGS_B, ['outcome', 'design'], ['fixed', 'output', 'both', 'both_shape'])
    ax.set_xticklabels([f'{PANEL[o]}\n{SHORT[g]}' for o, g in SETTINGS_B])
    ax.axhline(0.95, **REF_LINE)
    ax.set_title('$\\gamma_\\perp$ under dependence, width 32')
    ax.set_xlabel('outcome, dependence design')
    ax.set_ylabel('coverage, $n$ = 100,000')
    letter(ax, 'G')
    # H: truth-only calibration of gamma_par at n = 100,000
    ax = axes[1][3]
    calibration_panel(ax, cal, 100000, 'coverage')
    ax.set_title('$\\gamma_\\parallel$, $n$ = 100,000: pilot vs truth')
    ax.set_ylim(0.86, 1.0)
    ax.set_ylabel('coverage of $\\gamma_\\parallel$')
    ax.set_xlabel('outcome, link ($\\gamma_\\parallel$ of the output arm)')
    letter(ax, 'H')
    for a in axes[1][1:3]:
        a.set_ylim(0.56, 1.0)
    found = {}
    for a in (axes[0][0], axes[1][1], axes[1][2]):
        for h, label in zip(*a.get_legend_handles_labels()):
            found.setdefault(label, h)
    order = [LABELS[m] for m in sl.ORDER if LABELS[m] in found]
    fig.legend([found[label] for label in order], order, loc='lower center', ncol=6, frameon=False,
               handletextpad=0.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.025))
    handles, labels = axes[1][3].get_legend_handles_labels()
    fig.legend(handles, ['panel H: '+labels[0]]+labels[1:], loc='lower center', ncol=3, frameon=False,
               handletextpad=0.4, columnspacing=1.4, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=2.4)
    for suffix in ('pdf', 'png'):
        fig.savefig(f'{out_base}.{suffix}', bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def calibration_figure(main, calibration, out_path):
    cal = calibration_frame(main, calibration)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True)
    for row, n in enumerate((20000, 100000)):
        for col, value in enumerate(('coverage', 'se_sd')):
            ax = axes[row][col]
            calibration_panel(ax, cal, n, value)
            ax.set_ylabel(('coverage of the 95% interval' if value == 'coverage' else 'median SE / empirical SD')
                          + f'\n$n$ = {n:,}')
            if row == 0:
                ax.set_title('Coverage' if value == 'coverage' else 'SE / SD')
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False)
    fig.suptitle('$\\gamma_\\parallel$ (direction of $\\gamma_0$), output-scale arm: the same scoring step started from the '
                 'AdamW pilot and from the truth\n(truth-only runs are post hoc; $\\pm$1.96 Monte-Carlo SE)', fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.93))
    fig.savefig(out_path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--main', default='main_v1')
    parser.add_argument('--calibration', default='truthcal_v1')
    args = parser.parse_args(argv)
    overview(args.main, args.calibration, RESULTS/'link_update')
    calibration_figure(args.main, args.calibration, RESULTS/args.calibration/'calibration.pdf')
    print(f'wrote {RESULTS/"link_update"}.{{pdf,png}} and {RESULTS/args.calibration/"calibration.pdf"}')


if __name__ == '__main__':
    main()
