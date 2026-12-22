"""Post hoc (written after the norefine_v1 results): the interval at the unrefined fit, with no
Newton or scoring step, on the fits of run norefine_v1 (AdamW, then gamma refit given beta-hat
and g-hat; no Newton refinement). No refits: it reads the saved per-dataset files.

    python reproduce/sandwich/posthoc_norefine_naive.py [--workers W] [--tables DIR] [--out FILE]

Per dataset (output/sandwich/link_update/norefine_v1/NR/<cell>/<seed>/):

    center    theta0 = (b, gamma0): b = the score file's common.pilot_b, gamma0 = fit.json's gamma
    V         arms.fixed.cov_full of the score file (Naive's sandwich, the link held fixed, at
              theta0); its order is gamma (3), then the tangent coordinates d (7)
    SE        gamma: sqrt(diag(V_gg)); beta: sqrt(diag(T V_dd T')), T = tangent_basis(b). (The
              arm's own `se` is mapped at its stepped beta and is not used.) The contrasts
              (sum of beta, gamma along and across the exposures) use c' cov0 c with
              cov0 = [[T V_dd T', T V_dg], [V_gd T', V_gg]].
    interval  center +- 1.96 SE; a failed interval counts as not covered

Checks (written to unrefined_interval.json next to the table):
    - V's layout: rebuilding the fixed arm's own covariance from V with its Jacobian at the
      stepped beta (link_update.solve_arm) reproduces the stored arms.fixed.cov;
    - gamma0 equals the fixed arm's gamma minus its step;
    - the bias and SD of the center equal the native_frozen rows of --tables' estimation.csv and
      sesd.csv (summarize_norefine.py), since both use theta0 (to the float32 rounding of the saved
      beta, about 1e-6).

Writes results/sandwich/link_update/checks/no_refinement/posthoc/unrefined_interval.csv: one row per
outcome, link, n and target, with R, n_failed, coverage, coverage_mcse, bias, sd, mean_se, se_sd,
se_sd_mcse (summarize_core's definitions and Monte Carlo SEs).
"""
import argparse
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/'python'), str(HERE)]

import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402
import results_layout as rl  # noqa: E402
import summarize_core as sc  # noqa: E402
from link_update import tangent_basis  # noqa: E402

STUDY = 'NR'
KEYS = ['outcome', 'link', 'n', 'target']
COLUMNS = KEYS+['R', 'n_failed', 'coverage', 'coverage_mcse', 'bias', 'sd', 'mean_se', 'se_sd', 'se_sd_mcse']
P, Q = len(ld.BETA0), len(ld.GAMMA0)


def unrefined_interval(score, fit):
    """(theta0, cov0, layout_check, gamma_check) for one dataset."""
    fixed = score['arms']['fixed']
    b = np.asarray(score['common']['pilot_b'], dtype=np.float64)
    V = np.asarray(fixed['cov_full'], dtype=np.float64)
    delta = np.asarray(fixed['delta'], dtype=np.float64)
    q = V.shape[0]-(P-1)
    if q != Q:
        raise ValueError(f'cov_full is {V.shape[0]} x {V.shape[0]}: expected gamma ({Q}) then d ({P-1})')
    T = tangent_basis(b)
    gamma0 = np.asarray(fit['gamma'], dtype=np.float64)
    # layout check: the fixed arm's own covariance, Jacobian at its stepped beta (solve_arm)
    a = b+T @ delta[q:]
    a_norm = np.linalg.norm(a)
    beta_new = a/a_norm
    J = np.zeros((P+q, V.shape[0]))
    J[:P, q:] = (np.eye(P)-np.outer(beta_new, beta_new)) @ T/a_norm
    J[P:, :q] = np.eye(q)
    stored = np.asarray(fixed['cov'], dtype=np.float64)
    rebuilt = J @ V @ J.T
    layout = float(np.abs((rebuilt+rebuilt.T)/2-stored).max()/max(np.abs(stored).max(), 1e-300))
    gamma_gap = float(np.abs(gamma0-(np.asarray(fixed['gamma'], dtype=np.float64)-delta[:q])).max())
    # no step: beta stays b
    J0 = np.zeros((P+q, V.shape[0]))
    J0[:P, q:] = T
    J0[P:, :q] = np.eye(q)
    cov0 = J0 @ V @ J0.T
    return np.r_[b, gamma0], (cov0+cov0.T)/2, layout, gamma_gap


def cell_rows(task):
    root, run_id, cell, seeds, score_hash = task
    arm = sc.Arm(len(seeds))
    layout, gamma_gap, failed = [], [], 0
    for i, seed in enumerate(seeds):
        d = le.seed_dir(Path(root), run_id, STUDY, cell, seed)
        score, fit = le.read_json(d/f'scores.{score_hash}.json'), le.read_json(d/'fit.json')
        fixed = ((score or {}).get('arms') or {}).get('fixed') or {}
        if (fit or {}).get('status') != 'ok' or (score or {}).get('status') != 'ok' \
                or fixed.get('status') not in ('ok', 'reduced_rank') or 'cov_full' not in fixed:
            failed += 1
            continue
        est, cov0, lay, gap = unrefined_interval(score, fit)
        layout.append(lay)
        gamma_gap.append(gap)
        se = np.sqrt(np.clip(np.diag(cov0), 0, None))
        contrasts = {name: (float(c @ est), float(np.sqrt(max(c @ cov0 @ c, 0.))))
                     for name, (c, _) in ld.CONTRASTS.items()}
        arm.set(i, est, se, contrasts)
    meta = dict(outcome=cell['outcome'], link=cell['link'], n=cell['n'])
    rows = []
    for target in sc.TARGETS:
        psi, missing = sc.coverage_psi(arm, target)
        row = dict(meta, target=target, R=len(seeds), n_failed=missing, coverage=float(psi.mean()),
                   coverage_mcse=sc.mcse(psi))
        n_ok, bias, _, _, _ = sc.estimation_values(arm, target)
        s = sc.sesd_values(arm, target)
        row.update(bias=bias if n_ok >= 2 else None, sd=s[2] if s else None, mean_se=s[1] if s else None,
                   se_sd=s[3] if s else None, se_sd_mcse=sc.mcse(s[4]) if s else None)
        rows.append(row)
    return dict(rows=rows, failed=failed, checked=len(layout), layout=max(layout, default=None),
                gamma_gap=max(gamma_gap, default=None))


def run_pool(tasks, workers):
    workers = max(1, min(workers, int(os.environ.get('SLURM_CPUS_PER_TASK', workers)), len(tasks)))
    if workers == 1:
        return [cell_rows(t) for t in tasks]
    with get_context('spawn' if sys.platform == 'darwin' else 'fork').Pool(workers) as pool:
        return pool.map(cell_rows, tasks)


def native_check(out, tables):
    """Largest |difference| of bias and SD from the native_frozen rows of the run's tables."""
    est = pd.read_csv(tables/'estimation.csv').query("arm == 'native_frozen'")[KEYS+['bias']]
    sd = pd.read_csv(tables/'sesd.csv').query("arm == 'native_frozen'")[KEYS+['sd']]
    m = out[KEYS+['bias', 'sd']].merge(est, on=KEYS, suffixes=('', '_native')).merge(sd, on=KEYS, suffixes=('', '_native'))
    return dict(rows_compared=len(m), bias_max_diff=float((m.bias-m.bias_native).abs().max()),
                sd_max_diff=float((m.sd-m.sd_native).abs().max()),
                sd_max_relative_diff=float(((m.sd-m.sd_native).abs()/m.sd_native).max()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(le.OUTPUT))
    parser.add_argument('--run-id', default='norefine_v1')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--tables', default=str(rl.results_dir('norefine_v1')/'tables'),
                        help="the run's tables from summarize_norefine.py, for the native_frozen check")
    parser.add_argument('--out', default=str(rl.results_dir('norefine_v1')/'posthoc'/'unrefined_interval.csv'))
    args = parser.parse_args(argv)
    root = Path(args.root)
    config = le.load_manifest(root, args.run_id)['studies'][STUDY]
    score_hash = config['score_hash']
    score_hash = score_hash['independent'] if isinstance(score_hash, dict) else score_hash
    seeds = list(range(*config['seeds']))
    results = run_pool([(str(root), args.run_id, cell, seeds, score_hash) for cell in config['cells']], args.workers)
    out = pd.DataFrame([row for r in results for row in r['rows']])[COLUMNS]
    order = {'continuous': 0, 'binary': 1, 'cox': 2}
    out = out.sort_values(KEYS, key=lambda c: c.map(order) if c.name == 'outcome' else c).reset_index(drop=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format='%.6g')
    report = dict(run_id=args.run_id, cells=len(results), datasets=len(results)*len(seeds),
                  checked=sum(r['checked'] for r in results), failed=sum(r['failed'] for r in results),
                  fixed_cov_rebuilt_max_relative_diff=max(r['layout'] for r in results if r['layout'] is not None),
                  gamma0_vs_fixed_minus_step_max_diff=max(r['gamma_gap'] for r in results if r['gamma_gap'] is not None),
                  native_frozen=native_check(out, Path(args.tables)), rows=len(out))
    path.with_suffix('.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps(report, indent=1))
    problems = []
    if report['fixed_cov_rebuilt_max_relative_diff'] > 1e-8:
        problems.append('the rebuilt fixed covariance differs from the stored one')
    if report['gamma0_vs_fixed_minus_step_max_diff'] > 1e-6:
        problems.append("fit.json's gamma differs from the fixed arm's gamma minus its step")
    if report['native_frozen']['bias_max_diff'] > 1e-5 or report['native_frozen']['sd_max_relative_diff'] > 1e-4:
        problems.append('the bias or SD of the center differs from the native_frozen rows')
    if problems:
        raise SystemExit('; '.join(problems))
    print(f'{len(out)} rows: {path}')


if __name__ == '__main__':
    main()
