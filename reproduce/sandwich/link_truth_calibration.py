"""Truth-only calibration of the scoring sandwich (post hoc, not part of the original plan).

Why: in run main_v1 the Cox gamma_par = e'gamma_{1:2} interval of the `output`
arm covered 0.915 (SE/SD 0.89) at n = 100,000. The Stage A Cox cells and the
two Stage B Cox cells share their data seeds, X and y, so that is one sample of
200 datasets. This study asks whether the scoring sandwich is itself short for
Cox at large n, with no neural fit: it runs the same scoring step from the
TRUE beta0, gamma0 and link g0 (on a 4,001-point grid, as for a pilot) on many
fresh datasets, and records

  procedure   score_from_grid from truth: estimates and sandwich covariance
              (arms `fixed` and `output`), exactly the feasible code path;
  truth       the decomposition's oracle term O = J A0^-1 S0 at truth with the
              exact g0', and the model-based (A0^-1) and sandwich
              (A0^-1 C0 A0^-1) covariances of gamma.

Seeds 0-199 reproduce main_v1's datasets in the cluster container (the
generator's X depends on the LAPACK build) and their O must equal main_v1's
stored O: `summarize` checks this when main_v1's diagnostics.jsonl is present.

Usage
  python link_truth_calibration.py run --run-id truthcal_v1 [--start 0 --stop 2000] [--workers N]
  python link_truth_calibration.py summarize --run-id truthcal_v1 [--main main_v1]
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import numpy as np  # noqa: E402

import link_design as ld  # noqa: E402
import link_update as lu  # noqa: E402

OUTPUT = ROOT/'output'/'sandwich'/'link_update'
RESULTS = ROOT/'results'/'sandwich'/'link_update'
ARMS = ('fixed', 'output')
def make_cells(outcomes):
    return [dict(n=n, width=512, outcome=o, link=g, design='independent')
            for n in (20000, 100000) for o in outcomes for g in ('sigmoid', 'threshold')]


def parse_cell_id(cell_id):
    n, width, outcome, link, design = cell_id.split('_', 4)
    return dict(n=int(n[1:]), width=int(width[1:]), outcome=outcome, link=link, design=design)


CELLS = make_cells(('binary', 'cox'))   # truthcal_v1; continuous (truthcal_v2) with --outcomes continuous
GRID_POINTS = 4001
E, D = ld.E_DIR, ld.D_DIR
Z_CRIT = lu.Z_CRIT


def one(task):
    cell, seed = task
    tick = time.perf_counter()
    X, Z, y, u = ld.make_data(cell, seed, rho=0.0)
    a = max(10.0, float(np.abs(u).max())+0.05)
    grid = np.linspace(-a, a, GRID_POINTS)
    values = ld.g0(cell['link'], grid)
    fitted = lu.score_from_grid(X, Z, y, cell['outcome'], ld.BETA0, ld.GAMMA0, grid, values, arms=ARMS)['arms']
    p, q = X.shape[1], Z.shape[1]
    out = dict(cell_id=ld.cell_id(cell), seed=seed, procedure={}, truth={})
    for arm in ARMS:
        res = fitted[arm]
        if res['status'] == 'failed':
            out['procedure'][arm] = dict(status='failed', reason=res.get('reason'))
            continue
        cov = np.asarray(res['cov'])
        out['procedure'][arm] = dict(status=res['status'], gamma=res['gamma'],
                                     cov_gamma=cov[p:p+q, p:p+q].tolist(), step_se_max=res['step_se_max'])
    # exact truth design: [Z, g0'(u0) X T0, v0]
    _, v0, _, D0, (v_col,) = ld.truth_design(X, Z, cell['link'], 'independent', ['v'])
    F0 = np.column_stack([D0, v_col])
    S0, A0, C0, _ = lu.family_terms(cell['outcome'], F0, v0+Z @ ld.GAMMA0, y)
    k = D0.shape[1]
    for arm, cols in (('fixed', k), ('output', k+1)):
        A, S, C = A0[:cols, :cols], S0[:cols], C0[:cols, :cols]
        Ainv = np.linalg.inv(A)
        sandwich = Ainv @ C @ Ainv.T
        out['truth'][arm] = dict(O=(Ainv @ S)[:q].tolist(), model_cov=((Ainv+Ainv.T)/2)[:q, :q].tolist(),
                                 sandwich_cov=((sandwich+sandwich.T)/2)[:q, :q].tolist())
    if cell['outcome'] == 'cox':
        out['events'] = int(y[:, 1].sum())
    out['time'] = time.perf_counter()-tick
    return out


def git_revision():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cmd_run(args):
    root = OUTPUT/args.run_id
    root.mkdir(parents=True, exist_ok=True)
    cells = make_cells(args.outcomes)
    manifest = dict(run_id=args.run_id, label='post hoc truth-only calibration (added after the plan)',
                    seeds=[args.start, args.stop], cells=[ld.cell_id(c) for c in cells], arms=list(ARMS),
                    grid_points=GRID_POINTS, created=datetime.datetime.now().isoformat(timespec='seconds'),
                    git=git_revision(), python=platform.python_version(), numpy=np.__version__,
                    host=platform.node(), score_version=lu.SCORE_VERSION, data_version=ld.DATA_VERSION)
    (root/'manifest.json').write_text(json.dumps(manifest, indent=1)+'\n')
    workers = args.workers or int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    context = get_context('fork' if sys.platform != 'darwin' else 'spawn')
    with context.Pool(workers) as pool:
        for cell in cells:
            path = root/f'{ld.cell_id(cell)}.jsonl'
            if path.exists():
                print(f'{path.name}: exists, skipped', flush=True)
                continue
            tick = time.time()
            tasks = [(cell, seed) for seed in range(args.start, args.stop)]
            rows = sorted(pool.imap_unordered(one, tasks, chunksize=4), key=lambda r: r['seed'])
            temporary = path.with_suffix('.tmp')
            temporary.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))
            os.replace(temporary, path)
            print(f'{path.name}: {len(rows)} seeds in {time.time()-tick:.0f}s', flush=True)


def contrast(est, cov, c):
    return float(c @ est), float(np.sqrt(c @ cov @ c))


TARGETS = {'gamma1': np.array([1., 0, 0]), 'gamma2': np.array([0, 1., 0]), 'gamma3': np.array([0, 0, 1.]),
           'gamma_par': np.r_[E, 0.], 'gamma_perp': np.r_[D, 0.]}


def summarize_rows(rows, label):
    """Coverage and SE/SD of each target for the procedure and the truth-based
    intervals (O with the model-based and with the sandwich covariance)."""
    import pandas as pd
    out = []
    for arm in ARMS:
        for name, c in TARGETS.items():
            truth = float(c @ ld.GAMMA0)
            series = dict(procedure=[], O_model=[], O_sandwich=[])
            for r in rows:
                pr = r['procedure'].get(arm, {})
                if pr.get('status') in ('ok', 'reduced_rank'):
                    est, se = contrast(np.asarray(pr['gamma']), np.asarray(pr['cov_gamma']), c)
                    series['procedure'].append((est-truth, se))
                t = r['truth'][arm]
                o = float(c @ np.asarray(t['O']))
                series['O_model'].append((o, float(np.sqrt(c @ np.asarray(t['model_cov']) @ c))))
                series['O_sandwich'].append((o, float(np.sqrt(c @ np.asarray(t['sandwich_cov']) @ c))))
            for kind, values in series.items():
                if not values:
                    continue
                err, se = np.array(values).T
                hit = np.abs(err) <= Z_CRIT*se
                sd = err.std(ddof=1)
                out.append(dict(seeds=label, arm=arm, target=name, interval=kind, n_datasets=len(err),
                                coverage=hit.mean(), coverage_mcse=np.sqrt(hit.mean()*(1-hit.mean())/len(err)),
                                bias=err.mean(), empirical_sd=sd, median_se=np.median(se),
                                se_sd=np.median(se)/sd,
                                # MC error of SE/SD from the SD estimate alone (normal approximation)
                                se_sd_mcse=np.median(se)/sd/np.sqrt(2*(len(err)-1))))
    return pd.DataFrame(out)


def cmd_summarize(args):
    import pandas as pd
    root = OUTPUT/args.run_id
    out_dir = Path(args.out) if args.out else RESULTS/args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, checks = [], []
    main_diag = OUTPUT/args.main/'diagnostics.jsonl'
    main_rec = OUTPUT/args.main/'records.jsonl'
    stored_O, feasible = {}, {}
    if main_diag.exists() and main_rec.exists():
        for line in open(main_diag):
            r = json.loads(line)
            if r['study'] in ('A', 'G') and r['status'] == 'ok':
                for arm in ARMS:
                    stored_O[r['cell_id'], r['seed'], arm] = np.asarray(r['arms'][arm]['O'])[8:11]
        for line in open(main_rec):
            r = json.loads(line)
            if r['study'] in ('A', 'G'):
                a = r['arms']['output']
                cov = np.asarray(a['cov'])[8:11, 8:11]
                feasible[r['cell_id'], r['seed']] = {k: contrast(np.asarray(a['gamma']), cov, c)[1]
                                                     for k, c in TARGETS.items()}
    manifest = json.loads((root/'manifest.json').read_text())
    for cid in manifest['cells']:
        cell = parse_cell_id(cid)
        path = root/f'{cid}.jsonl'
        if not path.exists():
            print(f'missing {path}')
            continue
        rows = [json.loads(line) for line in open(path)]
        for label, sel in (('all', rows), ('0-199', [r for r in rows if r['seed'] < 200]),
                           ('200+', [r for r in rows if r['seed'] >= 200])):
            if sel:
                df = summarize_rows(sel, label)
                frames.append(df.assign(cell_id=cid, **{k: cell[k] for k in ('n', 'outcome', 'link')}))
        # checks against main_v1 (seeds 0-199): stored O and the feasible output SE
        for arm in ARMS:
            diffs = []
            for r in rows:
                key = (cid, r['seed'], arm)
                if key in stored_O:
                    se = np.sqrt(np.diag(np.asarray(r['truth'][arm]['sandwich_cov'])))
                    diffs.append(np.max(np.abs(np.asarray(r['truth'][arm]['O'])-stored_O[key])/se))
            ratios = {k: [] for k in TARGETS}
            if arm == 'output':
                for r in rows:
                    if (cid, r['seed']) in feasible:
                        t = r['truth'][arm]
                        for k, c in TARGETS.items():
                            ratios[k].append(feasible[cid, r['seed']][k]/np.sqrt(c @ np.asarray(t['sandwich_cov']) @ c))
            checks.append(dict(cell_id=cid, n=cell['n'], outcome=cell['outcome'], link=cell['link'], arm=arm,
                               seeds_matched=len(diffs), max_O_diff_in_se=max(diffs) if diffs else None,
                               **{f'feasible_over_truth_se_{k}': (np.median(v) if v else None)
                                  for k, v in ratios.items()}))
    table = pd.concat(frames, ignore_index=True)
    lead = ['cell_id', 'n', 'outcome', 'link', 'seeds', 'arm', 'target', 'interval']
    table = table[lead+[c for c in table.columns if c not in lead]]
    table.to_csv(out_dir/'calibration.csv', index=False, float_format='%.6g')
    pd.DataFrame(checks).to_csv(out_dir/'checks.csv', index=False, float_format='%.6g')
    (out_dir/'manifest.json').write_text(json.dumps(manifest, indent=1)+'\n')
    print(f'wrote {out_dir}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--run-id', required=True)
    run.add_argument('--start', type=int, default=0)
    run.add_argument('--stop', type=int, default=2000)
    run.add_argument('--workers', type=int, default=0)
    run.add_argument('--outcomes', nargs='+', default=['binary', 'cox'], choices=['continuous', 'binary', 'cox'])
    summ = sub.add_parser('summarize')
    summ.add_argument('--run-id', required=True)
    summ.add_argument('--main', default='main_v1')
    summ.add_argument('--out')
    args = parser.parse_args(argv)
    {'run': cmd_run, 'summarize': cmd_summarize}[args.command](args)


if __name__ == '__main__':
    main()
