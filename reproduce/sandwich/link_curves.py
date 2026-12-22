"""Fitted link curves of the main simulation (run curves_v1), for a figure like arXiv v1's Figure 2.

    python reproduce/sandwich/link_curves.py run       --run-id curves_v1 --n 2000 --workers 40
    python reproduce/sandwich/link_curves.py summarize --run-id curves_v1

The main simulation saved its fits but not their link curves. For every independent cell of
the core run (core_v1) with the given n and every seed 0-499, `run` regenerates the dataset
(link_design.make_data, as the pilot was fitted on it) and evaluates on GRID:

- **AdamW** the core run's AdamW + frozen-correction pilot (its own, or the saved pilot it
  reuses: link_bootstrap.pilot_dir), loaded with NeuralPLSI.load, no refit;
- **L-BFGS** the full-batch run's L-BFGS pilot (fullbatch_v1), loaded, no refit;
- **PLSI** SplinePLSI(family=outcome) with the package defaults, refitted with random_state =
  the data seed exactly as link_fullbatch.plsi_fit (fullbatch_v1 kept its estimates but not
  its curve). The refit's estimates are compared with the stored ones.

Each pilot's data fingerprint is checked against the regenerated data. Every curve is kept
(<root>/<run_id>/<cell_id>.npz: seeds x grid points, float64, NaN where a fit is missing),
so the figure can show any band. `summarize` writes, per cell and method, the mean curve and
the pointwise 2.5% and 97.5% quantiles over datasets (the spread of the fitted curves across
simulated datasets, not a per-fit confidence band), the tables and the figures.
Cox links are anchored at g(0) = 0 by both estimators and by the truth.
"""
import argparse
import datetime
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/'python'), str(HERE)]

import numpy as np  # noqa: E402

import link_bootstrap as lb  # noqa: E402
import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402
import results_layout as rl  # noqa: E402

GRID = np.linspace(-3.0, 3.0, 601)   # step 0.01, as arXiv v1's Figure 2 (index -3 to 3)
METHODS = ('adamw', 'lbfgs', 'plsi')
SEEDS = (0, 500)


def curve_cells(root, core_run, n):
    core = le.load_manifest(root, core_run)
    study = le.core_study(core)
    return [c for c in core['studies'][study]['cells'] if c['design'] == 'independent' and c['n'] == n]


def load_curve(d, fingerprint):
    """(curve, beta, problem) of a saved NeuralPLSI pilot in directory d."""
    fit = le.read_json(d/'fit.json')
    if fit is None or fit.get('status') != 'ok':
        return None, None, f'no usable pilot in {d}'
    if fit.get('data_fingerprint') != fingerprint:
        return None, None, f'pilot data differ from the regenerated data ({d})'
    from neuralplsi import NeuralPLSI
    model = NeuralPLSI.load(d/'pilot.model')
    beta = np.r_[model.beta, model.gamma].astype(np.float64)
    diff = float(np.abs(beta-np.r_[fit['beta'], fit['gamma']]).max())
    problem = None if diff == 0 else f'loaded pilot differs from its fit.json by {diff:.3g} ({d})'
    return np.asarray(model.g_function(GRID), dtype=np.float64), beta, problem


def process_seed(task):
    root, config, cell, seed = task
    out = dict(seed=seed, problems=[])
    start = time.perf_counter()
    try:
        X, Z, y, _ = ld.make_data(cell, seed, le.RHO)
        fingerprint = le.array_fingerprint(X, Z, y)
        out['adamw'], out['adamw_est'], problem = load_curve(lb.pilot_dir(root, dict(core_run=config['core_run']), cell, seed),
                                                             fingerprint)
        if problem:
            out['problems'].append(problem)
        fb_dir = Path(root)/config['fullbatch_run']/cell['study']/cell['cell_id']/str(seed)
        out['lbfgs'], out['lbfgs_est'], problem = load_curve(fb_dir, fingerprint)
        if problem:
            out['problems'].append(problem)
        from neuralplsi import SplinePLSI
        m = SplinePLSI(family=cell['outcome'])
        m.fit(X, Z, y, random_state=seed)
        out['plsi'] = np.asarray(m.g_function(GRID), dtype=np.float64)
        out['plsi_est'] = np.r_[m.beta, m.gamma].astype(np.float64)
        stored = (le.read_json(fb_dir/'fullbatch.json') or {}).get('plsi') or {}
        if stored.get('status') == 'ok':
            out['plsi_stored_diff'] = float(np.abs(out['plsi_est']-np.r_[stored['beta'], stored['gamma']]).max())
        else:
            out['problems'].append(f'no stored PLSI fit for seed {seed}')
    except Exception as err:
        out['problems'].append(f'{type(err).__name__}: {err}\n{traceback.format_exc(limit=4)}')
    out['time'] = time.perf_counter()-start
    return out


def cmd_run(args):
    root = Path(args.root)
    config = dict(core_run=args.core_run, fullbatch_run=args.fullbatch_run, n=args.n, seeds=list(SEEDS),
                  grid=dict(lo=float(GRID[0]), hi=float(GRID[-1]), points=len(GRID)), engine_sha256=le.engine_sha())
    run_dir = root/args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cells = curve_cells(root, args.core_run, args.n)
    if args.cells is not None:
        cells = [c for i, c in enumerate(cells) if i in args.cells]
    seeds = list(range(*SEEDS)) if args.seeds is None else args.seeds
    from neuralplsi.native import library
    library()
    cap = int(os.environ.get('SLURM_CPUS_PER_TASK', args.workers))
    workers = max(1, min(args.workers, cap))
    pool = None if workers == 1 else get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers)
    report = dict(run_id=args.run_id, config=config, git=le.git_info(), software=le.versions(),
                  started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), cells={})
    try:
        for cell in cells:
            t0 = time.time()
            tasks = [(str(root), config, cell, seed) for seed in seeds]
            results = sorted((map if pool is None else pool.imap_unordered)(process_seed, tasks), key=lambda r: r['seed'])
            arrays = {}
            for name in METHODS:
                arrays[name] = np.vstack([r.get(name) if r.get(name) is not None else np.full(len(GRID), np.nan)
                                          for r in results])
                arrays[name+'_est'] = np.vstack([r.get(name+'_est') if r.get(name+'_est') is not None
                                                 else np.full(len(ld.truth_vector()), np.nan) for r in results])
            np.savez(run_dir/f'{cell["cell_id"]}.npz', grid=GRID, truth=ld.g0(cell['link'], GRID),
                     seeds=np.array(seeds), **arrays)
            diffs = [r['plsi_stored_diff'] for r in results if 'plsi_stored_diff' in r]
            problems = [f'seed {r["seed"]}: {p}' for r in results for p in r['problems']]
            report['cells'][cell['cell_id']] = dict(
                outcome=cell['outcome'], link=cell['link'], n=cell['n'], seeds=len(seeds),
                curves={name: int(np.isfinite(arrays[name]).all(axis=1).sum()) for name in METHODS},
                plsi_compared=len(diffs), plsi_stored_max_diff=max(diffs) if diffs else None,
                problems=problems[:20], n_problems=len(problems), time=time.time()-t0)
            c = report['cells'][cell['cell_id']]
            print(f'{cell["cell_id"]}: curves {c["curves"]}, PLSI vs stored max diff {c["plsi_stored_max_diff"]}, '
                  f'{c["n_problems"]} problems, {c["time"]:.0f}s', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    report['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    report['complete'] = all(c['n_problems'] == 0 and min(c['curves'].values()) == c['seeds']
                             and (c['plsi_stored_max_diff'] or 0) == 0 for c in report['cells'].values())
    le.atomic_json(run_dir/'report.json', le.clean(report))
    print('complete:', report['complete'])


# ------------------------------------------------------------------------------- summary

OUTCOMES = ('continuous', 'binary', 'cox')
LINKS = ('linear', 'sigmoid', 'threshold')
LINK_TITLES = {'linear': 'Linear', 'sigmoid': 'Sigmoid', 'threshold': 'Threshold'}
OUTCOME_TITLES = {'continuous': 'Continuous outcome', 'binary': 'Binary outcome', 'cox': 'Time-to-event outcome'}
# arXiv v1 Figure 2's colours (matplotlib's pastel blue and orange); swap here for the paper's.
STYLE = {'adamw': dict(color='#a1c9f4', label='NeuralPLSI'), 'plsi': dict(color='#ffb482', label='PLSI'),
         'lbfgs': dict(color='#8de5a1', label='NeuralPLSI (full-batch L-BFGS)')}


def band_table(run_dir, cells):
    import pandas as pd
    rows = []
    for cell in cells:
        with np.load(run_dir/f'{cell["cell_id"]}.npz') as f:
            grid, truth = f['grid'], f['truth']
            for name in METHODS:
                curves = f[name]
                ok = np.isfinite(curves).all(axis=1)
                if not ok.any():
                    continue
                c = curves[ok]
                rows.append(pd.DataFrame(dict(outcome=cell['outcome'], link=cell['link'], n=cell['n'], method=name,
                                              u=grid, truth=truth, mean=c.mean(0), median=np.median(c, 0),
                                              q025=np.quantile(c, 0.025, axis=0), q975=np.quantile(c, 0.975, axis=0),
                                              rmse=np.sqrt(((c-truth)**2).mean(0)), datasets=int(ok.sum()))))
    return pd.concat(rows, ignore_index=True)


def draw(table, outcome, path, methods=('adamw', 'plsi')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    for ax, link in zip(axes, LINKS):
        sub = table[(table.outcome == outcome) & (table.link == link)]
        for name in methods:
            s = sub[sub.method == name]
            ax.fill_between(s.u, s.q025, s.q975, color=STYLE[name]['color'], alpha=0.25, lw=0)
            ax.plot(s.u, s['mean'], color=STYLE[name]['color'], lw=2.2, label=STYLE[name]['label'])
        s = sub[sub.method == methods[0]]
        ax.plot(s.u, s.truth, 'k--', lw=1.6, label='True', zorder=5)
        ax.set_title(LINK_TITLES[link])
        ax.set_xlabel('index')
        ax.grid(True, ls=':', lw=0.6)
    axes[0].set_ylabel('g(index)')
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index('True')]+[i for i, lab in enumerate(labels) if lab != 'True']
    axes[0].legend([handles[i] for i in order], [labels[i] for i in order], loc='upper left')
    fig.tight_layout()
    fig.savefig(path.with_suffix('.pdf'))
    fig.savefig(path.with_suffix('.png'), dpi=200)
    plt.close(fig)


def cmd_summarize(args):
    root = Path(args.root)
    run_dir = root/args.run_id
    report = le.read_json(run_dir/'report.json')
    cells = [dict(cell_id=k, outcome=v['outcome'], link=v['link'], n=v['n']) for k, v in report['cells'].items()]
    out = rl.make_dirs(args.out or rl.results_dir(args.run_id))
    table = band_table(run_dir, cells)
    table.to_csv(out/'tables'/'link_curves.csv', index=False, float_format='%.6g')
    n = cells[0]['n']
    for outcome in OUTCOMES:
        if (table.outcome == outcome).any():
            draw(table, outcome, out/'figures'/f'link_curves_{outcome}_n{n}')
    le.atomic_json(out/'tables'/'report.json', le.clean(report))
    print(f'{len(cells)} cells -> {out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(le.OUTPUT))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--run-id', required=True)
    p.add_argument('--core-run', default='core_v1')
    p.add_argument('--fullbatch-run', default='fullbatch_v1')
    p.add_argument('--n', type=int, default=2000)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--cells', type=int, nargs='+', help='only these cells, by position (a smoke run)')
    p.add_argument('--seeds', type=int, nargs='+', help='only these seeds (a smoke run)')
    p = sub.add_parser('summarize')
    p.add_argument('--run-id', required=True)
    p.add_argument('--out')
    args = parser.parse_args(argv)
    {'run': cmd_run, 'summarize': cmd_summarize}[args.command](args)


if __name__ == '__main__':
    main()
