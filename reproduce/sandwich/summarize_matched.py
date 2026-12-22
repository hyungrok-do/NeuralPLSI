"""Tables and figure of Study M (run matched_v1).

    python reproduce/sandwich/summarize_matched.py --run-id matched_v1

Reads output/sandwich/link_update/<run_id>/{manifest,validation}.json and records.jsonl
(link_matched.py validate), the AdamW route of the same datasets from the records of
smalln_v1 (n <= 2,000) and proj_v1 Study G (n = 20,000), and the bootstrap rows of
results/sandwich/link_update/checks/matched_sandwiches/tables/input_bootstrap_n800.csv (boot800_v1, n = 800, sigmoid).
Writes to results/sandwich/link_update/checks/matched_sandwiches/ (tables/ and figures/):

    spectrum.csv      per cell, route and sandwich: coverage (MCSE), SE/SD and mean length for the
                      beta and gamma blocks, the named contrasts and every coordinate
    se_ratio.csv      per cell and sandwich, the per-fit median over coordinates of SE / the engine
                      full sandwich's SE: on the same L-BFGS fit (same_fit) or on the same dataset
    scale_steps.csv   both's scale steps (coefficient / SE for v and j) and the largest move of
                      both's estimate from fixed's, in fixed's SEs, at L-BFGS fits and AdamW pilots
    lbfgs_fits.csv    the engine's remaining Newton step and smallest Hessian eigenvalue at the
                      L-BFGS fits, and the full sandwich's coverage by Newton step
    failures.csv      status counts per cell, route and sandwich
  post hoc (not in the plan; added after the run):
    spline_flags.csv  SplinePLSI fits recorded ok whose polished gradient norm exceeds the
                      fitter's own tolerance (SPLINE_TOL); spectrum.csv also carries the
                      sandwich 'fixed_knot_at_root', SplinePLSI without them
    estimator.csv     per cell and route, beta root-mean-square error, norm of the mean error
                      and sum of coordinate SDs (L-BFGS, AdamW, SplinePLSI and SplinePLSI at root)
    full_tail.csv     per cell, the engine full SE over the engine frozen SE per coordinate:
                      median, share of fits with any coordinate above 3, largest
    spectrum.pdf      beta- and gamma-block coverage by sandwich, ordered by link directions
    summary.md        the main tables
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import link_design as ld  # noqa: E402
import summarize_proj as sp  # noqa: E402
import results_layout as rl  # noqa: E402

OUTPUT = ROOT/'output'/'sandwich'/'link_update'
# (route, sandwich) in the order of the link directions they include
SPECTRUM = [('L-BFGS', 'native_frozen'), ('L-BFGS', 'fixed'), ('L-BFGS', 'output'), ('L-BFGS', 'input'),
            ('L-BFGS', 'both'), ('L-BFGS', 'both_full6'), ('L-BFGS', 'native_full'),
            ('AdamW', 'native_frozen'), ('AdamW', 'fixed'), ('AdamW', 'both'), ('AdamW', 'both_spline6'),
            ('AdamW', 'both_full6'), ('AdamW', 'both_full10'), ('AdamW', 'auto'),
            ('SplinePLSI', 'fixed_knot'), ('SplinePLSI', 'fixed_knot_at_root'), ('bootstrap', 'percentile'),
            ('bootstrap', 'boot_wald')]
# Post hoc flag: a SplinePLSI fit is not at a root when its gradient norm after the Newton polish
# exceeds the fitter's own tolerance, link_matched.SPLINE['tol'] (fixed before the run).
SPLINE_TOL = 1e-6
ADAM_ARMS = ['fixed', 'output', 'input', 'both', 'both_spline4', 'both_spline6', 'both_spline10', 'both_dspline6',
             'both_full6', 'both_full10', 'auto']


def base_of(rec):
    return dict(study='M', design='independent', link=rec['link'], outcome=rec['outcome'], width=32, n=rec['n'],
                x_dist='normal', cell_id=f"n{rec['n']}_{rec['outcome']}_{rec['link']}", seed=rec['seed'])


def row(base, route, method, est, se, contrasts=None):
    return dict(base, route=route, method=f'{route}:{method}', sandwich=method, est=np.asarray(est, dtype=float),
                se=np.asarray(se, dtype=float), contrasts=contrasts)


def matched_rows(records):
    rows, status = [], []
    for rec in records:
        base = base_of(rec)
        if rec['status'] != 'ok':
            status.append(dict(base, route='L-BFGS', sandwich='(fit)', status=rec['status'], reason=rec.get('error')))
            continue
        for name in ('native_full', 'native_frozen'):
            s = rec[name]
            status.append(dict(base, route='L-BFGS', sandwich=name, status=s['status'], reason=s.get('error')))
            if s['status'] == 'ok':
                rows.append(row(base, 'L-BFGS', name, np.r_[s['beta'], s['gamma']], s['se']))
        for name, arm in (rec.get('arms') or {}).items():
            status.append(dict(base, route='L-BFGS', sandwich=name, status=arm['status'], reason=arm.get('reason')))
            if arm['status'] in ('ok', 'reduced_rank'):
                rows.append(row(base, 'L-BFGS', name, np.r_[arm['beta'], arm['gamma']], arm['se'], arm['contrasts']))
        s = rec['spline']
        status.append(dict(base, route='SplinePLSI', sandwich='fixed_knot', status=s['status'],
                           reason=s.get('error') or s.get('reason')))
        if s['status'] == 'ok':
            rows.append(row(base, 'SplinePLSI', 'fixed_knot', np.r_[s['beta'], s['gamma']], s['se'], s['contrasts']))
            if spline_at_root(s):
                rows.append(row(base, 'SplinePLSI', 'fixed_knot_at_root', np.r_[s['beta'], s['gamma']], s['se'],
                                s['contrasts']))
    return rows, status


def spline_at_root(s):
    g = s.get('grad_norm_polished')
    return g is not None and np.isfinite(g) and g <= SPLINE_TOL and np.all(np.isfinite(s['se']))


def spline_flag_table(matched):
    out = []
    for rec in matched:
        s = rec.get('spline') or {}
        if rec['status'] == 'ok' and s.get('status') == 'ok' and not spline_at_root(s):
            out.append(dict(outcome=rec['outcome'], link=rec['link'], n=rec['n'], seed=rec['seed'],
                            converged=s.get('converged'), iterations=s.get('iterations'),
                            grad_norm_fit=s.get('grad_norm_fit'), grad_norm_polished=s.get('grad_norm_polished'),
                            max_abs_gamma=float(np.max(np.abs(s['gamma']))), max_se=float(np.max(s['se']))))
    return pd.DataFrame(out, columns=['outcome', 'link', 'n', 'seed', 'converged', 'iterations', 'grad_norm_fit',
                                      'grad_norm_polished', 'max_abs_gamma', 'max_se'])


def estimator_table(rows):
    """Post hoc: the beta estimators' error by route on the same datasets (fits whose
    sandwich is ok; the L-BFGS estimate is the engine full sandwich's)."""
    b0 = np.asarray(ld.BETA0, dtype=float)
    keep = {'L-BFGS:native_full': 'L-BFGS', 'AdamW:native_frozen': 'AdamW', 'SplinePLSI:fixed_knot': 'SplinePLSI',
            'SplinePLSI:fixed_knot_at_root': 'SplinePLSI at root'}
    df = pd.DataFrame([r for r in rows if r['method'] in keep])
    out = []
    for (outcome, link, n, method), g in df.groupby(['outcome', 'link', 'n', 'method']):
        B = np.vstack(g.est)[:, :len(b0)]
        err = B-b0
        out.append(dict(outcome=outcome, link=link, n=n, route=keep[method], fits=len(B),
                        beta_rmse=float(np.sqrt(np.mean(np.sum(err**2, axis=1)))),
                        beta_mean_error_norm=float(np.linalg.norm(err.mean(axis=0))),
                        beta_sd_sum=float(B.std(axis=0, ddof=1).sum())))
    return pd.DataFrame(out)


def full_tail_table(matched):
    """Post hoc: how often the engine full sandwich is far wider than the engine frozen one."""
    out = []
    for (outcome, link, n), recs in pd.DataFrame(matched).groupby(['outcome', 'link', 'n']):
        ratio = [np.asarray(r['native_full']['se'])/np.asarray(r['native_frozen']['se'])
                 for r in recs.to_dict('records') if r['status'] == 'ok' and r['native_full']['status'] == 'ok'
                 and r['native_frozen']['status'] == 'ok']
        R = np.vstack(ratio)
        out.append(dict(outcome=outcome, link=link, n=n, fits=len(R), median_ratio=float(np.median(R)),
                        share_any_coord_above_3=float(np.mean((R > 3).any(axis=1))), max_ratio=float(R.max())))
    return pd.DataFrame(out)


def adam_rows(path, wanted, study, n_ok):
    """The AdamW route of the matched datasets from a link_experiment records.jsonl: only
    the given study's records with n_ok(n) (Study N for n <= 2,000; Study G of proj_v1 for
    n = 20,000, whose run also holds n = 2,000 cells of the same datasets)."""
    rows, status, raw, seen = [], [], {}, set()
    with open(path) as stream:
        for line in stream:
            rec = json.loads(line)
            key = (rec['n'], rec['outcome'], rec['link'], rec['seed'])
            if (rec.get('study') != study or not n_ok(rec['n']) or rec.get('width') != 32
                    or rec.get('design') != 'independent' or key not in wanted):
                continue
            if key in seen:
                raise ValueError(f'two AdamW records for {key} in {path}')
            seen.add(key)
            base = base_of(rec)
            if rec.get('fit_status') != 'ok':
                status.append(dict(base, route='AdamW', sandwich='(fit)', status='fit_failed', reason=rec.get('fit_error')))
                continue
            native = rec.get('native') or {}
            status.append(dict(base, route='AdamW', sandwich='native_frozen', status=native.get('status'),
                               reason=native.get('error')))
            if native.get('status') == 'ok':
                rows.append(row(base, 'AdamW', 'native_frozen', np.r_[native['beta'], native['gamma']], native['se']))
            for name in ADAM_ARMS:
                arm = (rec.get('arms') or {}).get(name)
                if arm is None:
                    continue
                status.append(dict(base, route='AdamW', sandwich=name, status=arm['status'], reason=arm.get('reason')))
                if arm['status'] in ('ok', 'reduced_rank'):
                    rows.append(row(base, 'AdamW', name, np.r_[arm['beta'], arm['gamma']], arm['se'],
                                    arm.get('contrasts')))
            raw[key] = rec
    return rows, status, raw


def spectrum_table(rows, boot):
    df = pd.DataFrame(rows)
    df['study'] = df['method']        # coverage_table groups by CELL + method; study carries the route
    cov = sp.coverage_table(df.to_dict('records'))
    cov['route'] = cov['method'].str.split(':').str[0]
    cov['sandwich'] = cov['method'].str.split(':').str[1]
    cov = cov.drop(columns=['study'])
    if boot is not None and len(boot):
        b = boot[boot.method.isin(['bootstrap_percentile', 'bootstrap_boot_wald'])].copy()
        b['route'] = 'bootstrap'
        b['sandwich'] = b['method'].str.replace('bootstrap_', '', regex=False)
        b['method'] = 'bootstrap:'+b['sandwich']
        cov = pd.concat([cov, b[[c for c in b.columns if c in cov.columns or c == 'failed']]], ignore_index=True)
    order = {f'{r}:{s}': i for i, (r, s) in enumerate(SPECTRUM)}
    cov['order'] = cov['method'].map(order).fillna(len(order))
    return cov.sort_values(['outcome', 'link', 'n', 'target', 'order']).drop(columns='order')


def se_ratio_table(rows):
    df = pd.DataFrame(rows)
    full = {(r['cell_id'], r['seed']): r['se'] for r in rows if r['method'] == 'L-BFGS:native_full'}
    out = []
    for (cell_id, method), g in df.groupby(['cell_id', 'method'], sort=False):
        if method == 'L-BFGS:native_full':
            continue
        ratios = [float(np.median(r['se']/full[(cell_id, r['seed'])])) for r in g.to_dict('records')
                  if (cell_id, r['seed']) in full]
        beta = [float(np.median(r['se'][:sp.P]/full[(cell_id, r['seed'])][:sp.P])) for r in g.to_dict('records')
                if (cell_id, r['seed']) in full]
        if not ratios:
            continue
        first = g.iloc[0]
        out.append(dict(outcome=first['outcome'], link=first['link'], n=first['n'], route=first['route'],
                        sandwich=first['sandwich'], same_fit=first['route'] == 'L-BFGS', fits=len(ratios),
                        median=float(np.median(ratios)), q10=float(np.quantile(ratios, .1)),
                        q90=float(np.quantile(ratios, .9)), beta_median=float(np.median(beta)),
                        beta_q10=float(np.quantile(beta, .1)), beta_q90=float(np.quantile(beta, .9))))
    order = {f'{r}:{s}': i for i, (r, s) in enumerate(SPECTRUM)}
    t = pd.DataFrame(out)
    t['order'] = (t['route']+':'+t['sandwich']).map(order).fillna(len(order))
    return t.sort_values(['outcome', 'link', 'n', 'order']).drop(columns='order')


def scale_step_table(matched, adam_raw):
    out = []

    def steps(base, route, arms):
        both, fixed = arms.get('both'), arms.get('fixed')
        if not both or both.get('status') != 'ok' or not fixed or fixed.get('status') != 'ok':
            return
        scale = both.get('scale') or {}
        v = scale.get('v') or [None, None]
        j = scale.get('j') or [None, None]
        move = np.abs(np.r_[both['beta'], both['gamma']]-np.r_[fixed['beta'], fixed['gamma']])/np.asarray(fixed['se'])
        out.append(dict(base, route=route, step_output=v[0]/v[1] if v[1] else np.nan,
                        step_input=j[0]/j[1] if j[1] else np.nan, move_max=float(move.max()),
                        move_median=float(np.median(move))))
    for rec in matched:
        if rec['status'] == 'ok' and rec.get('arms'):
            steps(base_of(rec), 'L-BFGS', rec['arms'])
    for rec in adam_raw.values():
        steps(base_of(rec), 'AdamW', rec.get('arms') or {})
    df = pd.DataFrame(out)
    agg = []
    for key, g in df.groupby(['outcome', 'link', 'n', 'route']):
        entry = dict(zip(['outcome', 'link', 'n', 'route'], key), fits=len(g))
        for col in ('step_output', 'step_input'):
            x = g[col].to_numpy()
            entry.update({f'{col}_median': float(np.nanmedian(x)), f'{col}_median_abs': float(np.nanmedian(np.abs(x))),
                          f'{col}_share_abs_gt1': float(np.nanmean(np.abs(x) > 1)),
                          f'{col}_share_abs_gt2': float(np.nanmean(np.abs(x) > 2)),
                          f'{col}_max_abs': float(np.nanmax(np.abs(x)))})
        entry.update(move_max_median=float(g.move_max.median()), move_max_q90=float(g.move_max.quantile(.9)))
        agg.append(entry)
    return pd.DataFrame(agg)


def lbfgs_table(matched):
    out = []
    for rec in matched:
        if rec['status'] != 'ok':
            continue
        full = rec['native_full']
        if full.get('status') != 'ok':
            continue
        est, se = np.r_[full['beta'], full['gamma']], np.asarray(full['se'])
        hit = np.abs(est-sp.TRUTH) <= sp.Z*se
        out.append(dict(outcome=rec['outcome'], link=rec['link'], n=rec['n'], seed=rec['seed'],
                        newton_beta=full['newton_beta'], newton_gamma=full['newton_gamma'],
                        min_eigenvalue=full['min_eigenvalue'], iterations=(rec['lbfgs'].get('fit_diagnostics') or {})
                        .get('iterations'), beta_hit=float(hit[:sp.P].mean()), gamma_hit=float(hit[sp.P:].mean())))
    df = pd.DataFrame(out)
    agg = []
    for key, g in df.groupby(['outcome', 'link', 'n']):
        big = g.newton_beta > 0.5
        agg.append(dict(zip(['outcome', 'link', 'n'], key), fits=len(g), newton_beta_median=g.newton_beta.median(),
                        newton_beta_q90=g.newton_beta.quantile(.9), share_newton_gt_0_5=float(big.mean()),
                        share_negative_eigenvalue=float((g.min_eigenvalue < 0).mean()),
                        iterations_median=g.iterations.median(),
                        full_beta_coverage=g.beta_hit.mean(), full_gamma_coverage=g.gamma_hit.mean(),
                        full_beta_coverage_newton_le_0_5=g.beta_hit[~big].mean() if (~big).any() else np.nan,
                        full_beta_coverage_newton_gt_0_5=g.beta_hit[big].mean() if big.any() else np.nan))
    return pd.DataFrame(agg)


def plot_spectrum(cov, out_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sp.style()
    methods = [f'{r}:{s}' for r, s in SPECTRUM if f'{r}:{s}' in set(cov.method)]
    outcomes = ['continuous', 'binary', 'cox']
    targets = ['beta_block', 'gamma_block']
    fig, axes = plt.subplots(len(targets), len(outcomes), figsize=(11, 6.4), sharey='row', squeeze=False)
    fig.patch.set_facecolor('#ffffff')
    colors = {800: '#0072B2', 2000: '#D55E00', 20000: '#009E73'}
    x = {m: i for i, m in enumerate(methods)}
    for i, target in enumerate(targets):
        for j, outcome in enumerate(outcomes):
            ax = axes[i][j]
            sub = cov[(cov.target == target) & (cov.outcome == outcome)]
            for (n, link), g in sub.groupby(['n', 'link']):
                g = g[g.method.isin(methods)]
                shift = (0.12 if link == 'threshold' else -0.12)+{800: -0.06, 2000: 0., 20000: 0.06}[n]
                ax.errorbar([x[m]+shift for m in g.method], g.coverage, yerr=sp.Z*g.coverage_mcse, fmt='o', ms=3,
                            lw=0.6, color=colors[n], mfc=colors[n] if link == 'sigmoid' else 'none',
                            label=f'n = {n:,}, {link}' if i == 0 and j == 0 else None)
            ax.axhline(0.95, **sp.REF)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels([m.replace(':', '\n') for m in methods] if i == len(targets)-1 else [], rotation=90,
                               fontsize=6)
            if i == 0:
                ax.set_title(outcome)
            if j == 0:
                ax.set_ylabel(f'coverage, {target}')
    fig.legend(loc='lower center', ncol=6, bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-id', default='matched_v1')
    parser.add_argument('--root', default=str(OUTPUT))
    parser.add_argument('--source-root', default=str(OUTPUT), help='where smalln_v1 and proj_v1 records are')
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    out = rl.make_dirs(args.out if args.out else rl.results_dir(args.run_id))
    validation = json.load(open(root/args.run_id/'validation.json'))
    matched = sp.read_jsonl(root/args.run_id/'records.jsonl')
    wanted = {(r['n'], r['outcome'], r['link'], r['seed']) for r in matched}
    rows, status = matched_rows(matched)
    adam_raw = {}
    for source, study, n_ok in (('smalln_v1', 'N', lambda n: n <= 2000), ('proj_v1', 'G', lambda n: n == 20000)):
        r, s, raw = adam_rows(Path(args.source_root)/source/'records.jsonl', wanted, study, n_ok)
        rows += r
        status += s
        adam_raw.update(raw)
    missing = len(wanted-set(adam_raw))
    boot = pd.read_csv(rl.MATCHED_BOOTSTRAP) if rl.MATCHED_BOOTSTRAP.exists() else None
    cov = spectrum_table(rows, boot)
    cov.to_csv(out/'tables'/'spectrum.csv', index=False)
    ratio = se_ratio_table(rows)
    ratio.to_csv(out/'tables'/'se_ratio.csv', index=False)
    steps = scale_step_table(matched, adam_raw)
    steps.to_csv(out/'tables'/'scale_steps.csv', index=False)
    fits = lbfgs_table(matched)
    fits.to_csv(out/'tables'/'lbfgs_fits.csv', index=False)
    st = pd.DataFrame(status)
    failures = st.groupby(['outcome', 'link', 'n', 'route', 'sandwich', 'status'], dropna=False).size().rename('count')
    failures.reset_index().to_csv(out/'tables'/'failures.csv', index=False)
    flags = spline_flag_table(matched)
    flags.to_csv(out/'tables'/'spline_flags.csv', index=False)
    estimator_table(rows).to_csv(out/'tables'/'estimator.csv', index=False)
    full_tail_table(matched).to_csv(out/'tables'/'full_tail.csv', index=False)
    plot_spectrum(cov[cov.method != 'SplinePLSI:fixed_knot_at_root'], out/'figures'/'spectrum.pdf')
    lines = [f'# {rl.label(args.run_id)}: summary', '', f"Validation complete: {validation.get('complete')}; problems: "
             f"{validation.get('problems')}; matched datasets without an AdamW record: {missing}.", '']
    for target in ('beta_block', 'gamma_block', 'gamma_par', 'beta_sum'):
        t = cov[cov.target == target].pivot_table(index=['outcome', 'link', 'n'], columns='method', values='coverage')
        cols = [f'{r}:{s}' for r, s in SPECTRUM if f'{r}:{s}' in t.columns]
        lines += [f'## Coverage, {target}', '', t[cols].round(3).to_markdown(), '']
    lines += ['## SE / engine full SE (median over coordinates, median over fits)', '',
              ratio.pivot_table(index=['outcome', 'link', 'n'], columns=['route', 'sandwich'], values='median')
              .round(3).to_markdown(), '', '## Scale steps', '', steps.round(3).to_markdown(index=False), '',
              '## L-BFGS fits', '', fits.round(3).to_markdown(index=False), '']
    (out/'tables'/'summary.md').write_text('\n'.join(lines))
    print('wrote', sorted(p.name for p in out.iterdir()))


if __name__ == '__main__':
    main()
