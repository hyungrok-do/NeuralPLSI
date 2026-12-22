"""The scoring step over the whole historical scale grid: main_v1's Stage A (width
512, binary and Cox) together with grid_v1's study G (the other 42 cells) and its
fresh-seed study F.

Reads results/sandwich/link_update/{main_v1,grid_v1}/{block,contrasts}.csv (from
summarize_link.py) and writes, in results/sandwich/link_update/grid_v1/:
    grid_coverage.pdf   gamma-block coverage against n, outcome x width, one page per link
    grid_contrasts.pdf  gamma_par and the index sum at n = 100,000, against width
    grid_gamma.csv      gamma-block coverage, every cell and method, A and G together
    fresh.csv           study F: blocks and contrasts on seeds 200-999
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import summarize_link as sl  # noqa: E402

RES = ROOT/'results'/'sandwich'/'link_update'
OUT = RES/'grid_v1'
ARMS = ['native_frozen', 'fixed', 'output', 'input', 'both']
OUTCOMES = ['continuous', 'binary', 'cox']
WIDTHS = [32, 128, 512]
NS = [2000, 20000, 100000]
Z = sl.Z


def load(name):
    """Stage A rows of main_v1 with study G of grid_v1 (one grid), and study F."""
    parts = [pd.read_csv(RES/'main_v1'/f'{name}.csv').query("study == 'A'")]
    path = OUT/f'{name}.csv'
    fresh = pd.DataFrame()
    if path.exists():
        g = pd.read_csv(path)
        parts.append(g[g.study == 'G'])
        fresh = g[g.study == 'F']
    return pd.concat(parts, ignore_index=True), fresh


def plot_coverage(block, out_path):
    gam = block[block.coordinate == 'gamma_block']
    with PdfPages(out_path) as pdf:
        for link in ('sigmoid', 'threshold'):
            fig, axes = plt.subplots(3, 3, figsize=(9.6, 8.6), sharex=True)
            for r, outcome in enumerate(OUTCOMES):
                for c, width in enumerate(WIDTHS):
                    ax = axes[r, c]
                    part = gam[(gam.outcome == outcome) & (gam.width == width) & (gam.link == link)]
                    methods = [m for m in ARMS if m in set(part.method)]
                    for k, method in enumerate(methods):
                        m = part[part.method == method].sort_values('n')
                        sl.series(ax, m.n, m.coverage, Z*m.coverage_mcse, method, k, len(methods))
                    ax.axhline(0.95, **sl.REF_LINE)
                    sl.n_axis(ax, NS)
                    if part.empty:
                        ax.text(0.5, 0.5, 'not run', transform=ax.transAxes, ha='center', va='center', color='0.5')
                    if r == 0:
                        ax.set_title(f'width {width}')
                    if r == 2:
                        ax.set_xlabel('sample size $n$')
                    if c == 0:
                        ax.set_ylabel(f'{sl.PANEL[outcome]}\n$\\gamma$ coverage')
                lo = min(min(a.get_ylim()[0] for a in axes[r]), 0.9)
                for a in axes[r]:
                    a.set_ylim(lo, 1.0)
            fig.suptitle(f'{link.capitalize()} $g$: $\\gamma$ coverage (mean of 3 coordinates), seeds 0–199, '
                         '$\\pm$1.96 Monte-Carlo SE\nwidth 512 binary and Cox from main_v1, the rest from grid_v1',
                         fontsize=10.5)
            sl.bottom_legend(fig, axes, ncol=5)
            fig.tight_layout(rect=(0, 0.045, 1, 0.95), h_pad=1.2)
            pdf.savefig(fig)
            plt.close(fig)


def plot_contrasts(contr, out_path):
    ok = contr[(contr.status == 'ok') & (contr.n == 100000)]
    targets = [('gamma_par', r'$\gamma_\parallel$ (along $\gamma_0$)'), ('beta_sum', r'index sum $\mathbf{1}^\top\beta$')]
    methods = ['fixed', 'output', 'input', 'both']
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.2), sharey='row')
    for r, (target, label) in enumerate(targets):
        for c, outcome in enumerate(OUTCOMES):
            ax = axes[r, c]
            part = ok[(ok.contrast == target) & (ok.outcome == outcome)]
            ticks = []
            for i, (width, link) in enumerate([(w, g) for g in ('sigmoid', 'threshold') for w in WIDTHS]):
                x = i+(0.4 if link == 'threshold' else 0)
                ticks.append((x, f'{width}\n{"sig." if link == "sigmoid" else "thr."}'))
                for k, method in enumerate(methods):
                    m = part[(part.width == width) & (part.link == link) & (part.method == method)]
                    if m.empty:
                        continue
                    ax.errorbar(x+0.16*(k-1.5), m.coverage, yerr=Z*m.coverage_mcse, marker=sl.MARKERS[method],
                                ms=5, lw=0, elinewidth=1.0, color=sl.COLORS[method],
                                mfc='white' if method == 'fixed' else sl.COLORS[method],
                                label=sl.LABELS[method] if (r, c, i) == (0, 0, 0) else None)
            ax.axhline(0.95, **sl.REF_LINE)
            ax.axvline(2.7, color='0.88', lw=0.8, zorder=0)
            ax.set_xticks([t[0] for t in ticks])
            ax.set_xticklabels([t[1] for t in ticks], fontsize=8.5)
            if r == 0:
                ax.set_title(sl.PANEL[outcome])
            if r == 1:
                ax.set_xlabel('width, link')
            if c == 0:
                ax.set_ylabel(f'{label}\ncoverage, $n$ = 100,000')
    fig.suptitle('Contrasts at $n$ = 100,000, seeds 0–199 ($\\pm$1.96 Monte-Carlo SE; the native routine has no '
                 'joint covariance)', fontsize=10.5)
    sl.bottom_legend(fig, axes, ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(out_path)
    plt.close(fig)


def main():
    plt.rcParams.update(sl.RC)
    OUT.mkdir(parents=True, exist_ok=True)
    block, fresh_block = load('block')
    contr, fresh_contr = load('contrasts')
    gam = block[block.coordinate == 'gamma_block']
    cols = ['study', 'outcome', 'link', 'width', 'n', 'method', 'coverage', 'coverage_mcse', 'se_sd', 'n_valid']
    gam[cols].sort_values(['outcome', 'link', 'width', 'n', 'method']).to_csv(OUT/'grid_gamma.csv', index=False,
                                                                             float_format='%.6g')
    if not fresh_block.empty:
        keep = ['outcome', 'link', 'width', 'n', 'method', 'target', 'coverage', 'coverage_mcse', 'se_sd', 'n_valid']
        fb = fresh_block.assign(target=fresh_block.coordinate)
        fc = fresh_contr[fresh_contr.status == 'ok'].assign(target=fresh_contr.contrast)
        pd.concat([fb[keep], fc[keep]]).sort_values(['outcome', 'link', 'target', 'method']).to_csv(
            OUT/'fresh.csv', index=False, float_format='%.6g')
    plot_coverage(block, OUT/'grid_coverage.pdf')
    plot_contrasts(contr, OUT/'grid_contrasts.pdf')
    print(f'wrote {OUT}/grid_coverage.pdf, grid_contrasts.pdf, grid_gamma.csv'
          + (', fresh.csv' if not fresh_block.empty else ''))


if __name__ == '__main__':
    main()
