"""NHANES with the link-update inference (run inference_v4, results in
results/sandwich/link_update/checks/nhanes/). It replaced run inference_v3, which used retinyl
stearate (a4) where Wang et al. (2020) used retinyl palmitate (a3); inference_v3 had replaced
inference_v2, which fitted route A at seed 1337 and 0-19 with the frozen correction before its
safeguards.

    python reproduce/nhanes_inference.py [--out results/sandwich/link_update/checks/nhanes]

Two fitting routes on the data of reproduce/nhanes_comparison.py (same preprocessing,
line by line): L, the published L-BFGS fit, and A, AdamW + frozen correction with the
simulation pilot settings at width 32; each at training seeds 0-19 (20 fits, seed 0 the
primary), with add_intercept=True. Route A's frozen correction is the safeguarded one
(damped, checked and restarted: see NeuralPLSI's docstring); a route A fit whose correction
does not pass its test, or a route L fit whose native frozen sandwich still has a Newton
step above 1 SE, is unconverged and left out of the seed-sensitivity columns so marked. Per pilot: the native frozen sandwich, the native full sandwich
(route L), and the scoring arms of link_update.py (ARMS2) with the intercept in the base
design, and their arm-comparison diagnostics. Also the SplinePLSI fixed-knot sandwich and the
stored bootstrap, as comparisons.

Before any new inference, route L's primary fit must reproduce the stored estimates
(acceptance test 7, relative 1e-6), and for both routes 'fixed' must match the native
frozen sandwich (estimates within 0.01 SE, SEs within 1%); both checks are written to
nhanes_checks.json and the run stops if the first fails.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'python'), str(ROOT/'reproduce'/'sandwich')]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import link_basis as lb  # noqa: E402
import link_experiment as le  # noqa: E402
import link_update as lu  # noqa: E402
import results_layout as rl  # noqa: E402

DATA = ROOT/'NHANES'/'12940_2020_644_MOESM2_ESM.csv'
STORED = ROOT/'results'/'nhanes'/'nhanes_nplsi_results.csv'
STORED_BOOT = ROOT/'results'/'nhanes'/'nhanes_comparison.csv'
EXPOSURES = ["normed_a7.a.Tocopherol", "normed_a6.g.tocopherol", "normed_a3.Retinyl.palmitate", "normed_a5.Retinol",
             "normed_a20.3.3.4.4.5.pncb", "normed_a17.PCB194", "normed_a22.2.3.4.6.7.8.hxcdf",
             "normed_a1.trans.b.carotene"]
COVARIATES = ["age", "sex", "race1", "race2", "race3", "race4"]
# Names as in results/nhanes/nhanes_comparison.csv
NAMES = [n.replace('normed_', '').replace('.', ' ') for n in EXPOSURES] + [
    "Age", "Sex (Female)", "Non-Hispanic Black", "Mexican American", "Other Race", "Other Hispanic"]
# Proposed exposure classes (to be confirmed by the authors)
MICRO = [0, 1, 2, 3, 7]
POP = [4, 5, 6]
ROUTE_L = dict(family='continuous', add_intercept=True, activation='ELU')            # nhanes_comparison.py
ROUTE_A = dict(family='continuous', hidden_units=32, **dict(le.TRAIN, add_intercept=True))
PRIMARY = {'L': 0, 'A': 0}
TRAINING_SEEDS = list(range(20))
ARMS = list(lu.ARMS2)
SPLINE = dict(family='continuous', num_knots=5, spline_degree=3, random_state=42)  # nhanes_comparison.py


def load_nhanes(standardize_age=False):
    """The data of reproduce/nhanes_comparison.py, preprocessed exactly as there; with
    standardize_age, age (the first covariate) z-scored over the rows used (inference_v5)."""
    nhanes = pd.read_csv(DATA)
    exposure_cols = nhanes.columns[2:24].tolist()
    no_log_name = "a5.Retinol"
    df = nhanes.copy()

    def zscore(s):
        scaler = StandardScaler()
        arr = s.to_numpy().reshape(-1, 1)
        mask = np.isfinite(arr[:, 0])
        out = np.full_like(arr, np.nan, dtype=float)
        if mask.sum() > 0:
            out[mask, 0] = scaler.fit_transform(arr[mask]).flatten()
        return pd.Series(out[:, 0], index=s.index)

    for col in exposure_cols:
        new_col = f"normed_{col}"
        if col == no_log_name:
            df[new_col] = zscore(df[col].astype(float))
        else:
            vals = pd.to_numeric(df[col], errors="coerce")
            vals = vals.where(vals > 0, np.nan)
            df[new_col] = zscore(np.log(vals))
    y_raw = pd.to_numeric(df["triglyceride"], errors="coerce")
    y_log = y_raw.where(y_raw > 0, np.nan)
    df["normed_triglyceride"] = zscore(np.log(y_log))
    for k in range(2, 6):
        df[f"race{k-1}"] = (df["race"] == k).astype(int)
    y_name = "normed_triglyceride"
    valid = (np.isfinite(df[EXPOSURES+COVARIATES+[y_name]].to_numpy(dtype=float)).all(axis=1)
             & df['race'].isin(range(1, 6)).to_numpy() & df['sex'].isin([1, 2]).to_numpy())
    df = df.loc[valid].copy()
    y = df[y_name].to_numpy(dtype=float)
    x = df[EXPOSURES].copy().values
    z = df[COVARIATES].copy().values
    z[:, 1] = z[:, 1] - 1
    z = np.asarray(z, dtype=np.float64)
    age = dict(standardized=bool(standardize_age))
    if standardize_age:
        age.update(mean=float(z[:, 0].mean()), sd=float(z[:, 0].std()))      # StandardScaler's (ddof 0)
        z[:, 0] = (z[:, 0]-age['mean'])/age['sd']
    retinyl = [c for c in nhanes.columns if 'Retinyl' in c]
    return np.asarray(x, dtype=np.float64), z, y, dict(
        n=int(valid.sum()), excluded=int((~valid).sum()), retinyl_columns_in_file=retinyl,
        retinyl_column_used='a3.Retinyl.palmitate', age=age)


def contrasts(p, q):
    """Named contrasts on (beta, gamma, intercept), length p + q + 1."""
    out = {}
    for name, idx in (('micronutrients', MICRO), ('pollutants', POP)):
        c = np.zeros(p+q+1)
        c[idx] = 1.
        out[name] = c
    out['micro_minus_pop'] = out['micronutrients']-out['pollutants']
    return out


def fit(route, seed, x, z, y):
    from neuralplsi import NeuralPLSI
    settings = ROUTE_L if route == 'L' else ROUTE_A
    start = time.perf_counter()
    model = NeuralPLSI(**settings).fit(x, z, y, random_state=seed)
    return model, time.perf_counter()-start


def native(model, x, z, y, method):
    res = model.inference_sandwich(x, z, y, adjust='none', method=method, n_jobs=1)
    est = np.r_[res['beta_hat'], res['gamma_hat'], np.atleast_1d(res['intercept_hat'])].astype(np.float64)
    se = np.r_[res['beta_se'], res['gamma_se'], np.atleast_1d(res['intercept_se'])].astype(np.float64)
    return est, se, dict(newton_beta=res['newton_beta'], newton_gamma=res['newton_gamma'],
                         min_eigenvalue=res['min_eigenvalue'], gradient_norm=res['gradient_norm'])


def rows_for(route, seed, primary, method, est, se, cov, names_all, named):
    """Inference rows: every coordinate (intercept included, flagged) and, with a joint
    covariance, the named contrasts."""
    out = []
    for i, name in enumerate(names_all):
        out.append(dict(route=route, seed=seed, primary=primary, method=method, parameter=name,
                        kind='intercept' if name == 'Intercept' else ('beta' if i < 8 else 'gamma'),
                        estimate=float(est[i]), se=float(se[i]), lower=float(est[i]-lu.Z_CRIT*se[i]),
                        upper=float(est[i]+lu.Z_CRIT*se[i])))
    for name, c in named.items():
        if cov is None:
            out.append(dict(route=route, seed=seed, primary=primary, method=method, parameter=name, kind='contrast',
                            estimate=float(c @ est), se=np.nan, lower=np.nan, upper=np.nan))
            continue
        s = float(np.sqrt(max(c @ cov @ c, 0.)))
        e = float(c @ est)
        out.append(dict(route=route, seed=seed, primary=primary, method=method, parameter=name, kind='contrast',
                        estimate=e, se=s, lower=e-lu.Z_CRIT*s, upper=e+lu.Z_CRIT*s))
    return out


def observed_bread(model, x, z, y, grid, values, se_native):
    """Post hoc (added 2026-12-17 after the 'fixed' check failed): the frozen sandwich of
    'fixed' rebuilt with the observed Hessian in place of the Gauss-Newton information,
    i.e. with the link-curvature term -sum e g''(u) x~x~' and the sphere-retraction term
    (sum e r u) I in the tangent block (x~ = T'x; sum e r u is the score of the input
    scale j). If these SEs match the native frozen sandwich, the scoring design (with
    its intercept) is right and the check fails only through the bread."""
    b = np.asarray(model.beta, dtype=np.float64)
    b = b/np.linalg.norm(b)
    T = lu.tangent_basis(b)
    u = x @ b
    values = np.asarray(values, dtype=np.float64)
    g1 = np.gradient(values, grid)
    g2 = np.gradient(g1, grid)
    g, r, rr = np.interp(u, grid, values), np.interp(u, grid, g1), np.interp(u, grid, g2)
    Zc = np.column_stack([z, np.ones(len(z))])
    e = y-g-Zc @ np.r_[model.gamma, model.intercept_val].astype(np.float64)
    xt = x @ T
    D = np.column_stack([Zc, r[:, None]*xt])
    S = -e[:, None]*D
    q1, k, p = Zc.shape[1], xt.shape[1], x.shape[1]
    H = D.T @ D
    H[q1:, q1:] += -(xt.T*(e*rr)) @ xt+np.sum(e*r*u)*np.eye(k)
    J = np.zeros((p+q1, q1+k))
    J[:p, q1:] = T
    J[p:, :q1] = np.eye(q1)
    Hi = np.linalg.inv(H)
    se = np.sqrt(np.diag(J @ Hi @ (S.T @ S) @ Hi @ J.T))
    return dict(input_scale_score=float(np.sum(e*r*u)), max_abs_g2=float(np.abs(rr).max()),
                max_se_relative_diff=float(np.max(np.abs(se/se_native-1))))


def posthoc_rows(route, seed, primary, res, x, model, grid, values, p, q):
    """Post hoc (added 2026-12-17, after the first results): per arm, the conditioning of the
    scaled information; the spread of r = g'(u) at the data (a nearly constant r puts r S_m
    almost inside span(S_m)); and the block H of each pair on gamma without the intercept
    (the last gamma coordinate), since in the basis arms the intercept is the coefficient
    of the S_m member removed by construction."""
    b = np.asarray(model.beta, dtype=np.float64)
    u = x @ (b/np.linalg.norm(b))
    g1 = np.gradient(np.asarray(values, dtype=np.float64), grid)
    r = np.interp(u, grid, g1)
    rr = np.interp(u, grid, np.gradient(g1, grid))
    base = dict(route=route, seed=seed, primary=primary)
    v, j = np.interp(u, grid, np.asarray(values, dtype=np.float64)), r*u

    def resid(target, cols):
        # share of the centred target outside span(cols) (cols include the constant via sum_k S_k = 1)
        t = target-target.mean()
        coef = np.linalg.lstsq(cols, t, rcond=None)[0]
        return float(np.linalg.norm(t-cols @ coef)/np.linalg.norm(t))
    shape = dict(r_mean=float(r.mean()), r_sd=float(r.std()), r_cv=float(r.std()/abs(r.mean())),
                 r_min=float(r.min()), r_max=float(r.max()), max_abs_g2=float(np.abs(rr).max()))
    for m in (6, 10):
        S = lb.index_basis(u, m)
        shape[f'v_outside_S{m}'] = resid(v, S)
        shape[f'j_outside_S{m}_rS{m}'] = resid(j, np.column_stack([S, r[:, None]*S]))
    out = [dict(base, quantity='link_shape', arm='', **shape)]
    for arm, a in res['arms'].items():
        out.append(dict(base, quantity='conditioning', arm=arm, status=a.get('status'), reason=a.get('reason'),
                        cond_scaled=a.get('cond_scaled'), eig_min_scaled=a.get('eig_min_scaled'),
                        n_retained=a.get('n_retained', len(a.get('retained', []) or []))))
    keep = slice(p, p+q)        # gamma without the intercept (coordinate p + q)
    for pair, (small, big) in lb.PAIRS.items():
        s_, b_ = res['arms'].get(small), res['arms'].get(big)
        if not s_ or not b_ or s_.get('status') == 'failed' or b_.get('status') == 'failed':
            out.append(dict(base, quantity='H_gamma_no_intercept', arm=pair, status='unavailable'))
            continue
        Ms, Mb = np.asarray(s_['cov_model']), np.asarray(b_['cov_model'])
        delta = np.r_[b_['beta'], b_['gamma']]-np.r_[s_['beta'], s_['gamma']]
        h = lb.block_hausman(delta[keep], Ms[keep, keep], Mb[keep, keep])
        out.append(dict(base, quantity='H_gamma_no_intercept', arm=pair, status='ok', H=h['H'], df=h['df'],
                        p_value=h['p_value'], reject=h['reject']))
    return out


def score_pilot(route, seed, model, x, z, y, named, names_all):
    primary = seed == PRIMARY[route]
    rows, diag, checks = [], [], {}
    est, se, info = native(model, x, z, y, 'frozen')
    rows += rows_for(route, seed, primary, 'native_frozen', est, se, None, names_all, named)
    checks['native_frozen'] = info
    if route == 'L':
        est_f, se_f, info_f = native(model, x, z, y, 'full')
        rows += rows_for(route, seed, primary, 'native_full', est_f, se_f, None, names_all, named)
        checks['native_full'] = info_f
    a, grid = le.make_grid(model, x)
    values = le.link_values(model, grid)
    res = lu.score_from_grid(x, z, y, 'continuous', model.beta, model.gamma, grid, values, arms=ARMS,
                             contrasts=named, intercept=model.intercept_val)
    for arm, r in res['arms'].items():
        if r.get('status') == 'failed':
            rows.append(dict(route=route, seed=seed, primary=primary, method=arm, parameter='(all)', kind='failed',
                             estimate=np.nan, se=np.nan, lower=np.nan, upper=np.nan, error=r.get('reason')))
            continue
        e = np.r_[r['beta'], r['gamma']]
        rows += rows_for(route, seed, primary, arm, e, np.asarray(r['se']), np.asarray(r['cov']), names_all, named)
    fixed = res['arms']['fixed']
    fe = np.r_[fixed['beta'], fixed['gamma']]
    checks['fixed_vs_native_frozen'] = dict(
        max_estimate_diff_in_se=float(np.max(np.abs(fe-est)/se)),
        max_se_relative_diff=float(np.max(np.abs(np.asarray(fixed['se'])/se-1))),
        passed=bool(np.max(np.abs(fe-est)/se) <= 0.01 and np.max(np.abs(np.asarray(fixed['se'])/se-1)) <= 0.01))
    checks['observed_bread_vs_native_frozen'] = observed_bread(model, x, z, y, grid, values, se)
    both = res['arms']['both']
    steps = {k: dict(coef=both['direction_coef'].get(k), se=both['direction_se'].get(k)) for k in ('v', 'j')}
    auto = res['arms']['auto']
    for pair, d in res['common']['diagnostics'].items():
        base = dict(route=route, seed=seed, primary=primary, pair=pair, status=d.get('status'))
        if d.get('status') != 'ok':
            diag.append(base)
            continue
        for block in ('H_gamma', 'H_tangent'):
            h = d[block]
            diag.append(dict(base, quantity=block, parameter='(block)', value=h.get('H'), df=h.get('df'),
                             p_value=h.get('p_value'), reject=h.get('reject')))
        labels = {f'coord{i}': name for i, name in enumerate(names_all)}
        for key, value in d['vi'].items():
            diag.append(dict(base, quantity='VI', parameter=labels.get(key, key), value=value))
        for key, value in d['H_contrast'].items():
            diag.append(dict(base, quantity='H_c', parameter=labels.get(key, key), value=value))
    for k, s in steps.items():
        diag.append(dict(route=route, seed=seed, primary=primary, pair='both', status='ok',
                         quantity='scale_step_' + ('output' if k == 'v' else 'input'), parameter=k,
                         value=None if s['coef'] is None or not s['se'] else s['coef']/s['se'], coef=s['coef'],
                         se=s['se']))
    diag.append(dict(route=route, seed=seed, primary=primary, pair='auto', status='ok', quantity='auto_selected',
                     parameter=auto.get('selected'), value=None, **{k: v for k, v in auto.get('selection', {}).items()}))
    checks['retained'] = {arm: dict(n=len(r.get('retained', [])), dropped=r.get('dropped'),
                                    by_construction=[c['name'] for c in r.get('dropped_by_construction', [])])
                          for arm, r in res['arms'].items() if r.get('status') != 'failed'}
    checks['link_grid'] = dict(a=a, points=len(grid))
    checks['posthoc'] = posthoc_rows(route, seed, primary, res, x, model, grid, values, x.shape[1], z.shape[1])
    return rows, diag, checks


def spline_rows(x, z, y, named):
    from neuralplsi import SplinePLSI
    from spline_sandwich import SplineObjective
    import torch
    torch.set_num_threads(1)
    settings = dict(SPLINE)
    seed = settings.pop('random_state')
    m = SplinePLSI(**settings)
    m.fit(x, z, y, random_state=seed)
    obj = SplineObjective(m, x, z, y).polish()
    beta, gamma, cov = obj.covariance()
    est = np.r_[beta, gamma]
    se = np.sqrt(np.diag(cov))
    p, q = x.shape[1], z.shape[1]
    out = []
    for i in range(p+q):
        out.append(dict(route='SplinePLSI', seed=seed, primary=True, method='spline_fixed_knot', parameter=NAMES[i],
                        kind='beta' if i < p else 'gamma', estimate=float(est[i]), se=float(se[i]),
                        lower=float(est[i]-lu.Z_CRIT*se[i]), upper=float(est[i]+lu.Z_CRIT*se[i])))
    for name, c in named.items():
        c = c[:p+q]
        s, e = float(np.sqrt(max(c @ cov @ c, 0.))), float(c @ est)
        out.append(dict(route='SplinePLSI', seed=seed, primary=True, method='spline_fixed_knot', parameter=name,
                        kind='contrast', estimate=e, se=s, lower=e-lu.Z_CRIT*s, upper=e+lu.Z_CRIT*s))
    return out, dict(grad_norm=obj.gradient_norm(), stored_beta=np.asarray(m.beta).tolist(),
                     polished_beta=beta.tolist())


def stored_bootstrap_rows():
    st = pd.read_csv(STORED_BOOT, index_col=0)
    out = []
    for name in NAMES:
        r = st.loc[name]
        out.append(dict(route='L', seed=PRIMARY['L'], primary=True, method='bootstrap_stored', parameter=name,
                        kind='beta' if NAMES.index(name) < 8 else 'gamma', estimate=float(r['Neural_Est']),
                        se=float(r['Neural_SE']), lower=float(r['Neural_LB']), upper=float(r['Neural_UB'])))
    return out


def seed_sensitivity(inf, unconverged=()):
    """SD of each estimate across training seeds over its own median SE. Post hoc columns
    (added 2026-12-17): the same SD without the unconverged pilots (see the module docstring),
    and both SDs over one common SE per parameter,
    route L's primary 'fixed' SE, so that methods and routes share a denominator."""
    keep = inf[(inf['kind'] != 'failed') & inf['route'].isin(['L', 'A'])]
    common = keep[(keep['route'] == 'L') & keep['primary'] & (keep['method'] == 'fixed')].set_index('parameter')['se']
    rows = []
    for (route, method, parameter), g in keep.groupby(['route', 'method', 'parameter'], sort=False):
        g = g.drop_duplicates('seed')
        if len(g) < 2:
            continue
        sd = float(np.std(g['estimate'], ddof=1))
        med = float(np.nanmedian(g['se'])) if g['se'].notna().any() else np.nan
        gc = g[[(route, s) not in unconverged for s in g['seed']]]
        sd_c = float(np.std(gc['estimate'], ddof=1)) if len(gc) > 1 else np.nan
        c = float(common.get(parameter, np.nan))
        rows.append(dict(route=route, method=method, parameter=parameter, kind=g['kind'].iloc[0], pilots=len(g),
                         sd_estimate=sd, median_se=med, sd_over_median_se=sd/med if med and med > 0 else np.nan,
                         pilots_converged=len(gc), sd_estimate_converged=sd_c, common_se=c,
                         sd_over_common_se=sd/c if c > 0 else np.nan,
                         sd_converged_over_common_se=sd_c/c if c > 0 else np.nan))
    return pd.DataFrame(rows)


def forest(inf, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods = [('L', 'native_full', 'L-BFGS full sandwich'), ('L', 'native_frozen', 'L-BFGS frozen sandwich'),
               ('L', 'both', 'L-BFGS, both'), ('L', 'bootstrap_stored', 'L-BFGS bootstrap (stored, B = 1,000)'),
               ('A', 'native_frozen', 'AdamW frozen sandwich'), ('A', 'both', 'AdamW, both'),
               ('A', 'both_full6', 'AdamW, both_full6'), ('SplinePLSI', 'spline_fixed_knot', 'SplinePLSI fixed-knot sandwich')]
    params = NAMES+['micronutrients', 'pollutants', 'micro_minus_pop']
    prim = inf[inf['primary'] & (inf['kind'] != 'failed')]
    colors = ['#0072B2', '#56B4E9', '#009E73', '#000000', '#D55E00', '#E69F00', '#CC79A7', '#999999']
    fig, ax = plt.subplots(figsize=(7.2, 9.5))
    fig.patch.set_facecolor('#ffffff')
    k = len(methods)
    for j, ((route, method, label), color) in enumerate(zip(methods, colors)):
        sub = prim[(prim['route'] == route) & (prim['method'] == method)].set_index('parameter')
        ys, xs, lo, hi = [], [], [], []
        for i, name in enumerate(params):
            if name not in sub.index or not np.isfinite(sub.loc[name, 'lower']):
                continue
            ys.append(i+(j-(k-1)/2)*0.1)
            xs.append(sub.loc[name, 'estimate'])
            lo.append(sub.loc[name, 'lower'])
            hi.append(sub.loc[name, 'upper'])
        ax.hlines(ys, lo, hi, color=color, lw=1.1)
        ax.plot(xs, ys, 'o', color=color, ms=3, label=label)
    ax.axvline(0, color='#555555', lw=0.7, ls=(0, (4, 3)))
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels(params)
    ax.invert_yaxis()
    ax.set_xlabel('Estimate and 95% interval')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default=str(rl.results_dir('inference_v4')))
    parser.add_argument('--standardize-age', action='store_true',
                        help='run inference_v5: age z-scored for fitting, its rows reported per year')
    parser.add_argument('--index-arm', action='store_true', help="also score the arm both_index (link_update/3)")
    args = parser.parse_args(argv)
    out = rl.make_dirs(args.out)
    global ARMS
    if args.index_arm and 'both_index' not in ARMS:
        ARMS = ARMS+['both_index']
    x, z, y, data_info = load_nhanes(args.standardize_age)
    p, q = x.shape[1], z.shape[1]
    named = contrasts(p, q)
    names_all = NAMES+['Intercept']
    checks = dict(data=data_info, code=le.code_hashes(), versions=le.versions(), git=le.git_info(),
                  primary=PRIMARY, training_seeds=TRAINING_SEEDS, route_settings=dict(L=ROUTE_L, A=ROUTE_A),
                  arms=ARMS, score_version=lu.SCORE_VERSION, pilots={})
    # acceptance test 7: the published fit first
    model, t = fit('L', PRIMARY['L'], x, z, y)
    stored = pd.read_csv(STORED, index_col=0)['coefs'].to_numpy(dtype=np.float64)
    mine = np.r_[model.beta, model.gamma, model.intercept_val].astype(np.float64)
    if args.standardize_age:
        # The stored fit used age in years. Standardizing age changes the fit itself (L-BFGS and
        # AdamW take different paths), so the gate cannot apply: the difference of the per-year
        # estimates (intercept excluded) is recorded instead, and the run goes on.
        mine[8] /= data_info['age']['sd']
        rel = float(np.max(np.abs(mine[:14]-stored[:14])/np.abs(stored[:14])))
        checks['route_L_reproduces_stored'] = dict(max_relative_diff=rel, passed=None, stored=str(STORED.relative_to(ROOT)),
                                                   note='age standardized: recorded, not a gate')
        print(f'route L primary vs stored estimates (age per year, no gate): max relative difference {rel:.2e}', flush=True)
        rel = 0.
    else:
        rel = float(np.max(np.abs(mine-stored)/np.abs(stored)))
        checks['route_L_reproduces_stored'] = dict(max_relative_diff=rel, passed=rel <= 1e-6, stored=str(STORED.relative_to(ROOT)))
        print(f'route L primary vs stored estimates: max relative difference {rel:.2e}', flush=True)
    if rel > 1e-6:
        le.atomic_json(out/'tables'/'nhanes_checks.json', le.clean(checks))
        raise SystemExit('route L does not reproduce the stored estimates: stopping before any new inference')
    inference, diagnostics = [], []
    for route in ('L', 'A'):
        seeds = list(dict.fromkeys([PRIMARY[route]]+TRAINING_SEEDS))
        for seed in seeds:
            if not (route == 'L' and seed == PRIMARY['L']):
                model, t = fit(route, seed, x, z, y)
            rows, diag, chk = score_pilot(route, seed, model, x, z, y, named, names_all)
            chk.update(time_fit=t, epochs=model.fit_diagnostics.get('iterations'),
                       refinement={k: model.fit_diagnostics.get(k) for k in (
                           'correction_iterations', 'restarts', 'refinement_converged', 'remaining_newton_beta',
                           'remaining_newton_gamma', 'positive_definite', 'damped_steps')} if route == 'A' else None)
            inference += rows
            diagnostics += diag
            checks['pilots'][f'{route}{seed}'] = chk
            print(f"route {route} seed {seed}: fixed vs native frozen {chk['fixed_vs_native_frozen']}; observed bread "
                  f"{chk['observed_bread_vs_native_frozen']}; native newton {chk['native_frozen']['newton_beta']:.3g}",
                  flush=True)
    rows, spline_info = spline_rows(x, z, y, named)
    inference += rows + stored_bootstrap_rows()
    checks['spline'] = spline_info
    passed = [c['fixed_vs_native_frozen']['passed'] for c in checks['pilots'].values()]
    checks['fixed_matches_native_frozen'] = dict(passed=all(passed), pilots=len(passed), failed=passed.count(False))
    rebuilt = [c['observed_bread_vs_native_frozen']['max_se_relative_diff'] for c in checks['pilots'].values()]
    checks['observed_bread_matches_native_frozen'] = dict(
        post_hoc=True, max_se_relative_diff=max(rebuilt), within_2_percent=sum(v <= 0.02 for v in rebuilt),
        pilots=len(rebuilt))
    inf = pd.DataFrame(inference)
    if args.standardize_age:
        # age per year: every fitted method's age row (the stored bootstrap is already per year)
        rows = (inf.parameter == 'Age') & (inf.method != 'bootstrap_stored')
        for col in ('estimate', 'se', 'lower', 'upper'):
            inf.loc[rows, col] = inf.loc[rows, col]/data_info['age']['sd']
    inf.to_csv(out/'tables'/'nhanes_inference.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(out/'tables'/'nhanes_diagnostics.csv', index=False)
    unconverged = {(k[0], int(k[1:])) for k, c in checks['pilots'].items()
                   if (c['refinement']['refinement_converged'] is False if k[0] == 'A'
                       else c['native_frozen']['newton_beta'] > 1)}
    checks['unconverged'] = dict(
        rule='route A: the frozen correction failed its test after three restarts; route L: native frozen newton_beta > 1',
        pilots=sorted(f'{r}{s}' for r, s in unconverged))
    restarts = [c['refinement']['restarts'] for k, c in checks['pilots'].items() if k[0] == 'A']
    checks['route_A_refinement'] = dict(fits=len(restarts), restarted=sum(r > 0 for r in restarts),
                                        damped=sum(c['refinement']['damped_steps'] > 0 for k, c in checks['pilots'].items()
                                                   if k[0] == 'A'))
    seed_sensitivity(inf, unconverged).to_csv(out/'tables'/'nhanes_seed_sensitivity.csv', index=False)
    pd.DataFrame([row for c in checks['pilots'].values() for row in c.pop('posthoc')]).to_csv(
        out/'tables'/'nhanes_posthoc.csv', index=False)
    forest(inf, out/'figures'/'nhanes_forest.pdf')
    le.atomic_json(out/'tables'/'nhanes_checks.json', le.clean(checks))
    print(json.dumps(le.clean({k: checks[k] for k in ('route_L_reproduces_stored', 'fixed_matches_native_frozen',
                                                       'observed_bread_matches_native_frozen')})))


if __name__ == '__main__':
    main()
