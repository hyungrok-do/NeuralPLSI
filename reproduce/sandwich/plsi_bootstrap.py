"""PLSI (SplinePLSI) pairs bootstrap on the main simulation's datasets (run plsi_boot_v1).

    python reproduce/sandwich/plsi_bootstrap.py manifest --run-id plsi_boot_v1 --n 2000 --replicates B --start S --stop T
    python reproduce/sandwich/plsi_bootstrap.py run      --run-id plsi_boot_v1 --cell 0 --workers 40
    python reproduce/sandwich/plsi_bootstrap.py validate --run-id plsi_boot_v1 [--require-complete]

The main simulation reports PLSI's estimates only (fullbatch_v1, arm plsi). This driver adds
its standard errors and intervals: for every independent cell of the core run (core_v1) with
the given n, and every seed in [start, stop), it regenerates the dataset
(link_design.make_data), fits SplinePLSI(family=outcome) with the package defaults and
random_state = the data seed (exactly link_fullbatch.plsi_fit), and runs the package's native
pairs bootstrap, SplinePLSI.inference_bootstrap(n_samples=B, random_state=data seed,
n_jobs=1), with the link evaluated on link_curves.GRID (thinned to every 5th point). Every
replicate refits from its own seeded random direction; the rows drawn are the ones
NeuralPLSI's bootstrap draws for the same random_state.

The replicate count, seeds and cells are arguments: the run's plan fixes them.

Per dataset, under <root>/<run_id>/U/<cell_id>/<seed>/:

    boot.npz    the B x (p + q) replicate estimates, the original estimate, and the link's
                bootstrap mean, SD and 2.5% / 97.5% quantiles on the grid
    boot.json   status, timings, data fingerprint and the original fit (written last)

The validator compares each original fit with fullbatch_v1's stored PLSI fit of the same
dataset (they must agree exactly) and writes records.jsonl with, per coordinate and named
contrast, the estimate, bootstrap SD and percentile interval (link_bootstrap.summarize_draws).
A failed bootstrap (the native call raises when any draw fails) is recorded with its reason
and stays in every denominator. Coverage is computed by the summary, which knows the truth.
"""
import argparse
import datetime
import io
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
import link_curves as lc  # noqa: E402
import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402

G_GRID = lc.GRID[::5]   # -3 to 3 by 0.05, 121 points
BOOT = dict(engine='SplinePLSI.inference_bootstrap (native, cold start)', estimator='SplinePLSI package defaults',
            fit_seed='data seed', random_state='data seed', ci=0.95, quantile_method='linear', n_jobs=1)


def boot_settings(replicates):
    return dict(replicates=replicates, bootstrap=BOOT, g_grid=dict(lo=float(G_GRID[0]), hi=float(G_GRID[-1]),
                points=len(G_GRID)), data_version=ld.DATA_VERSION, rho=le.RHO)


def seed_dir(root, run_id, cell, seed):
    return Path(root)/run_id/cell['study']/cell['cell_id']/str(seed)


def process_seed(task):
    root, run_id, cell, seed, settings, retry = task
    d = seed_dir(root, run_id, cell, seed)
    d.mkdir(parents=True, exist_ok=True)
    done = le.read_json(d/'boot.json')
    if done is not None and (done.get('status') == 'ok' or not retry):
        return dict(seed=seed, status='skipped', previous=done.get('status'))
    start = time.perf_counter()
    X, Z, y, _ = ld.make_data(cell, seed, settings['rho'])
    base = dict(study=cell['study'], cell_id=cell['cell_id'], task=cell['task'], seed=seed,
                replicates=settings['replicates'], random_state=seed, data_fingerprint=le.array_fingerprint(X, Z, y),
                data=le.data_counts(cell['outcome'], y), versions=le.versions())
    from neuralplsi import SplinePLSI
    try:
        model = SplinePLSI(family=cell['outcome'])
        model.fit(X, Z, y, random_state=seed)
    except Exception as err:
        out = dict(base, status='failed', stage='fit', error_type=type(err).__name__, error=str(err),
                   time=time.perf_counter()-start)
        le.atomic_json(d/'boot.json', le.clean(out))
        return dict(seed=seed, status='failed', reason=str(err))
    original = np.r_[model.beta, model.gamma].astype(np.float64)
    fit = dict(converged=bool(model.converged_), iterations=int(model.n_iter_), loss=float(model.loss_))
    time_fit = time.perf_counter()-start
    tick = time.perf_counter()
    try:
        res = model.inference_bootstrap(X, Z, y, n_samples=settings['replicates'], random_state=seed,
                                        ci=BOOT['ci'], g_grid=G_GRID, n_jobs=BOOT['n_jobs'])
    except Exception as err:
        out = dict(base, status='failed', stage='bootstrap', error_type=type(err).__name__, error=str(err),
                   traceback=traceback.format_exc(limit=5), original=original, fit=fit, time_fit=time_fit,
                   time=time.perf_counter()-start)
        le.atomic_json(d/'boot.json', le.clean(out))
        return dict(seed=seed, status='failed', reason=str(err))
    draws = np.column_stack([res['beta_samples'], res['gamma_samples']]).astype(np.float64)
    buffer = io.BytesIO()
    np.savez(buffer, draws=draws, original=original, g_grid=G_GRID, g_hat=np.asarray(model.g_function(G_GRID)),
             g_mean=res['g_mean'], g_se=res['g_se'], g_lb=res['g_lb'], g_ub=res['g_ub'])
    le.atomic_write(d/'boot.npz', buffer.getvalue())
    out = dict(base, status='ok', original=original, fit=fit, finite=bool(np.isfinite(draws).all()),
               n_workers=res['n_workers'], bootstrap_rng=res['bootstrap_rng'], npz_sha256=le.file_sha256(d/'boot.npz'),
               time_fit=time_fit, time_bootstrap=time.perf_counter()-tick, time=time.perf_counter()-start,
               peak_rss_bytes=le.peak_rss_bytes())
    le.atomic_json(d/'boot.json', le.clean(out))
    return dict(seed=seed, status='ok', time=out['time'])


def records_name(B, config):
    """records.jsonl for the run's full replicate count, records_b<B>.jsonl for the first B draws."""
    return 'records.jsonl' if B == config['settings']['replicates'] else f'records_b{B}.jsonl'


def cmd_manifest(args):
    run_dir = Path(args.root)/args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config = dict(core_run=args.core_run, fullbatch_run=args.fullbatch_run, n=args.n, seeds=[args.start, args.stop],
                  cells=lc.curve_cells(args.root, args.core_run, args.n), settings=boot_settings(args.replicates),
                  engine_sha256=le.engine_sha())
    existing = le.read_json(run_dir/'manifest.json')
    if existing is not None and existing['config'] != json.loads(le.canonical(config)):
        raise SystemExit('The existing manifest has a different configuration: use a new run id')
    manifest = dict(run_id=args.run_id, label=f'PLSI pairs bootstrap on {args.core_run} datasets, n = {args.n}',
                    created_utc=existing['created_utc'] if existing else
                    datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    git=le.git_info(), file_sha256={p: le.file_sha256(le.ROOT/p) for p in
                                                    ['core/src/neuralplsi.cpp', 'core/src/spline.cpp',
                                                     'python/neuralplsi/spline.py',
                                                     'python/neuralplsi/native.py',
                                                     'reproduce/sandwich/plsi_bootstrap.py']},
                    software=le.versions(), config=config)
    le.atomic_json(run_dir/'manifest.json', le.clean(manifest))
    print(f'{len(config["cells"])} cells x seeds [{args.start}, {args.stop}) x {args.replicates} replicates')
    for i, cell in enumerate(config['cells']):
        print(f'  cell {i}  {cell["cell_id"]}')


def cmd_run(args):
    config = le.load_manifest(args.root, args.run_id)['config']
    if config['engine_sha256'] != le.engine_sha():
        raise SystemExit('core/src/neuralplsi.cpp changed since the manifest was written: use a new run id')
    if json.loads(le.canonical(config['settings'])) != json.loads(le.canonical(boot_settings(config['settings']['replicates']))):
        raise SystemExit('The bootstrap configuration changed since the manifest was written')
    cell = config['cells'][args.cell]
    start, stop = config['seeds']
    seeds = list(range(start, stop)) if args.seeds is None else [s for s in args.seeds if start <= s < stop]
    from neuralplsi.native import library
    library()
    cap = int(os.environ.get('SLURM_CPUS_PER_TASK', args.workers))
    workers = max(1, min(args.workers, cap, len(seeds)))
    tasks = [(str(args.root), args.run_id, cell, seed, config['settings'], args.retry_failed) for seed in seeds]
    print(f'PLSI bootstrap {args.run_id} cell {args.cell} {cell["cell_id"]}: {len(seeds)} seeds, {workers} workers, '
          f'{datetime.datetime.now().isoformat(timespec="seconds")}', flush=True)
    counts, t0 = {}, time.time()
    pool = None if workers == 1 else get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers)
    try:
        for res in (map if pool is None else pool.imap_unordered)(process_seed, tasks):
            counts[res['status']] = counts.get(res['status'], 0)+1
            print(f"seed {res['seed']}: {res['status']} {res.get('reason', '')}"
                  f"{'' if 'time' not in res else ' %.1fs' % res['time']}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(f'done in {time.time()-t0:.0f}s: {counts}', flush=True)


def cmd_validate(args):
    root = Path(args.root)
    config = le.load_manifest(root, args.run_id)['config']
    start, stop = config['seeds']
    report = dict(run_id=args.run_id, checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                  cells={}, problems=[])
    rows, complete = [], True
    seeds = list(range(start, stop)) if args.seeds is None else [s for s in args.seeds if start <= s < stop]
    B = config['settings']['replicates'] if args.replicates is None else args.replicates
    if not 2 <= B <= config['settings']['replicates']:
        raise SystemExit(f'--replicates must be between 2 and {config["settings"]["replicates"]}')
    report['replicates_used'] = B
    for i, cell in enumerate(config['cells']):
        if args.cells is not None and i not in args.cells:
            continue
        counts = dict(expected=0, ok=0, failed=0, missing=0, stored_compared=0, stored_max_diff=0.)
        for seed in seeds:
            counts['expected'] += 1
            d = seed_dir(root, args.run_id, cell, seed)
            rec = le.read_json(d/'boot.json')
            if rec is None:
                counts['missing'] += 1
                complete = False
                continue
            row = dict(cell_id=cell['cell_id'], task=cell['task'], seed=seed, **{k: cell[k] for k in ld.CELL_FIELDS},
                       status=rec['status'], data=rec.get('data'), time=rec.get('time'))
            if rec['status'] != 'ok':
                counts['failed'] += 1
                row.update(stage=rec.get('stage'), error=rec.get('error'))
                rows.append(row)
                continue
            counts['ok'] += 1
            if le.file_sha256(d/'boot.npz') != rec['npz_sha256']:
                report['problems'].append(f'{cell["cell_id"]}/{seed}: boot.npz does not match its recorded hash')
            with np.load(d/'boot.npz') as stored:
                draws = stored['draws'][:B]
            fb = le.read_json(Path(root)/config['fullbatch_run']/cell['study']/cell['cell_id']/str(seed)/'fullbatch.json')
            plsi = (fb or {}).get('plsi') or {}
            if plsi.get('status') == 'ok':
                diff = float(np.abs(np.r_[plsi['beta'], plsi['gamma']]-np.asarray(rec['original'])).max())
                counts['stored_compared'] += 1
                counts['stored_max_diff'] = max(counts['stored_max_diff'], diff)
                if fb.get('data_fingerprint') != rec['data_fingerprint']:
                    report['problems'].append(f'{cell["cell_id"]}/{seed}: data differ from {config["fullbatch_run"]}')
            row.update(original=rec['original'], fit=rec.get('fit'),
                       boot=lb.summarize_draws(draws, np.asarray(rec['original'])), finite=rec['finite'],
                       time_bootstrap=rec.get('time_bootstrap'), peak_rss_bytes=rec.get('peak_rss_bytes'))
            rows.append(row)
        if counts['stored_compared'] and counts['stored_max_diff'] > 0:
            report['problems'].append(f'{cell["cell_id"]}: the original fit differs from the stored PLSI fit '
                                      f'(max {counts["stored_max_diff"]:.3g})')
        report['cells'][cell['cell_id']] = counts
    report['complete'] = bool(complete and not report['problems'])
    report['scope'] = dict(cells=args.cells, seeds=args.seeds)
    le.atomic_write(root/args.run_id/records_name(B, config),
                    ''.join(json.dumps(le.clean(r), sort_keys=True)+'\n'
                            for r in sorted(rows, key=lambda r: (r['task'], r['seed']))).encode())
    le.atomic_json(root/args.run_id/records_name(B, config).replace('records', 'validation').replace('.jsonl', '.json'),
                   le.clean(report))
    print(json.dumps(le.clean(report), indent=1))
    if args.require_complete and not report['complete']:
        raise SystemExit(1)


def cmd_summarize(args):
    """Per cell and target (the 11 coordinates, the blocks and the named contrasts): the mean
    bootstrap SE, the SD of the estimates over datasets, SE/SD, and the coverage of the
    percentile and bootstrap-Wald (estimate +- 1.96 SE) intervals, each with its Monte Carlo SE.
    A failed bootstrap counts as a miss. Uses summarize_core's bootstrap code and truth."""
    import pandas as pd
    import results_layout as rl
    import summarize_core as sc
    root = Path(args.root)
    config = le.load_manifest(root, args.run_id)['config']
    B = config['settings']['replicates'] if args.replicates is None else args.replicates
    name = records_name(B, config)
    validation = le.read_json(root/args.run_id/name.replace('records', 'validation').replace('.jsonl', '.json'))
    rows = [json.loads(line) for line in open(root/args.run_id/name)]
    by_cell = {}
    for r in rows:
        by_cell.setdefault(r['cell_id'], []).append(r)
    out_rows = []
    for cell_id, cell_rows in by_cell.items():
        cell_rows.sort(key=lambda r: r['seed'])
        meta = sc.with_cell_meta(cell_rows[0])
        R = len(cell_rows)
        valid, _, _ = sc.boot_intervals(cell_rows, 'percentile')
        est = np.full((R, sc.P+sc.Q+3), np.nan)
        se = np.full((R, sc.P+sc.Q+3), np.nan)
        for i, rec in enumerate(cell_rows):
            if rec['status'] != 'ok':
                continue
            b = rec['boot']
            parts = [b['coordinates']]+[b[k] for k in sc.CONTRAST_NAMES]
            est[i] = np.concatenate([np.atleast_1d(np.asarray(x['estimate'], dtype=float)) for x in parts])
            se[i] = np.concatenate([np.atleast_1d(np.asarray(x['sd'], dtype=float)) for x in parts])
        hits = {kind: sc.boot_hits(*sc.boot_intervals(cell_rows, kind)) for kind in ('percentile', 'boot_wald')}
        names = sc.COORDS+sc.CONTRAST_NAMES
        for target in sc.TARGETS:
            cols = [names.index(t) for t in (sc.block_members(target) if target.endswith('_block') else [target])]
            entry = dict(meta, target=target, R=R, replicates=B, n_failed=int((~valid).sum()),
                         se_mean=float(np.nanmean(np.nanmean(se[valid][:, cols], axis=0))),
                         sd=float(np.mean([np.std(est[valid][:, c], ddof=1) for c in cols])))
            entry['se_over_sd'] = entry['se_mean']/entry['sd']
            for kind in ('percentile', 'boot_wald'):
                h, L = hits[kind][0][target], hits[kind][1][target]
                entry[f'coverage_{kind}'] = float(h.mean())
                entry[f'coverage_{kind}_mcse'] = sc.mcse(h)
                entry[f'length_{kind}'] = float(np.nanmean(L))
            out_rows.append(entry)
    table = pd.DataFrame(out_rows)
    out = rl.make_dirs(args.out or rl.results_dir(args.run_id), figures=False)
    table.to_csv(out/'tables'/f'plsi_bootstrap_b{B}.csv', index=False, float_format='%.6g')
    le.atomic_json(out/'tables'/f'validation_b{B}.json', le.clean(validation))
    show = table[table.target.isin(['beta_block', 'gamma_block', 'gamma_par', 'gamma_perp', 'beta_sum'])]
    print(show[['outcome', 'link', 'target', 'R', 'n_failed', 'se_mean', 'sd', 'coverage_percentile',
                'coverage_boot_wald']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    print(f'-> {out}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(le.OUTPUT))
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('manifest')
    p.add_argument('--run-id', required=True)
    p.add_argument('--core-run', default='core_v1')
    p.add_argument('--fullbatch-run', default='fullbatch_v1')
    p.add_argument('--n', type=int, default=2000)
    p.add_argument('--replicates', type=int, required=True)
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--stop', type=int, required=True)
    p = sub.add_parser('run')
    p.add_argument('--run-id', required=True)
    p.add_argument('--cell', type=int, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--retry-failed', action='store_true')
    p = sub.add_parser('validate')
    p.add_argument('--run-id', required=True)
    p.add_argument('--cells', type=int, nargs='+')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--replicates', type=int, help='use the first B replicates (default: all)')
    p.add_argument('--require-complete', action='store_true')
    p = sub.add_parser('summarize')
    p.add_argument('--run-id', required=True)
    p.add_argument('--replicates', type=int, help='the records of the first B replicates (default: all)')
    p.add_argument('--out')
    args = parser.parse_args(argv)
    {'manifest': cmd_manifest, 'run': cmd_run, 'validate': cmd_validate, 'summarize': cmd_summarize}[args.command](args)


if __name__ == '__main__':
    main()
