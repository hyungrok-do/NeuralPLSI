"""Population checks by Monte Carlo at the truth.

11.1, joint overlap. For each design, outcome and link, n = 10^6 rows are generated
(seeds 0-2). With u0 = X beta0, the target columns are P = [Z, g0'(u0) X T0], the arm
columns at truth V = (v0, j0, S_m(u0), g0'(u0) S_m(u0)) as the scoring arms use them
(the same exact redundancies removed by construction), and R_K(u0) is a cubic B-spline
basis with K functions at quantile knots (plus a knot at 0 for the threshold link; for
Cox its last member, a constant, is removed) standing in for all functions of U.
A = family_terms(family, [P, V, R], eta0, y)/n. For a column set Q,

    I_Q = A_PP - A_PQ A_QQ^-1 A_QP,

with Q's columns admitted one by one by the rank policy (relative residual information
above 1e-12, as link_update.select_columns). For the gamma target P = Z and Q holds the
tangent columns; for the tangent target P = the tangent columns and Q holds Z. Arm L adds
its V columns to Q; F adds R_K. K_L = I_L - I_F. Reported per arm: the eigenvalues and
trace of K_L, the fraction of trace(K_fixed) the arm removes, and the population variance
inflation VI_c = c'I_F^-1 c / c'I_L^-1 c - 1 for every coordinate and named contrast
(beta coordinates through T0).

Two estimators of each I_Q are reported (a deviation from the plan, fixed before any
cluster run): the plug-in the plan specifies, and the delete-half jackknife
2 I_Q(all rows) - (I_Q(half 1) + I_Q(half 2))/2, halves from a fixed permutation, with the
full-sample rank decisions. The in-sample projection on the K columns of R_K biases the
plug-in by O(K/n) (it removes noise as if it were signal); in a local check it moved the
output trace fraction for binary sigmoid from the quadrature's 0.99936 to 0.99835 at
K = 60 and 0.99740 at K = 120, about 20 Monte Carlo SEs. The jackknife removes the O(1/n)
term for any of the three families.

11.2, slopes. d' L_{gamma 1:2}(h) at the truth for the link perturbation h = h_design(W0)
in each dependence design (link_design.perpendicular_slope), n = 10^6, seeds 0-2, every
outcome, sigmoid link, for the scale, spline and shape arms. Also the acceptance-test-3
fixtures (seed 0, n = 100,000, binary, sigmoid, even_dep and kink_dep).

Usage (in the container; X depends on the LAPACK build):
    python reproduce/sandwich/link_population_mc.py --run-id population_v2 --workers 8
"""
import argparse
import datetime
import json
import os
import platform
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import numpy as np  # noqa: E402

import link_basis as lb  # noqa: E402
import link_design as ld  # noqa: E402
import link_update as lu  # noqa: E402
import results_layout as rl  # noqa: E402

N = 1_000_000
SEEDS = (0, 1, 2)
K_SIZES = (60, 120)
TOL = lu.RANK_POLICY['redundant_relative_information']
JACKKNIFE_SEED = 10_000
DESIGNS = [('normal', 'independent'), ('t', 'independent'), ('uniform', 'independent'), ('skewed', 'independent'),
           ('normal', 'linear_dep'), ('normal', 'even_dep'), ('normal', 'kink_dep'), ('normal', 'step_dep')]
OUTCOMES = ('continuous', 'binary', 'cox')
LINKS = ('sigmoid', 'threshold')
ARMS = ('fixed', 'output', 'input', 'both', 'both_spline4', 'both_spline6', 'both_spline10', 'both_dspline6',
        'both_full6', 'both_full10')
SLOPE_ARMS = list(ARMS)+['both_shape']
P_DIM, Q_DIM = len(ld.BETA0), len(ld.GAMMA0)
T0 = lu.tangent_basis(ld.BETA0)
GAMMA_DIRECTIONS = {f'gamma{i+1}': np.eye(Q_DIM)[i] for i in range(Q_DIM)}
GAMMA_DIRECTIONS.update(gamma_par=np.r_[ld.E_DIR, 0.], gamma_perp=np.r_[ld.D_DIR, 0.])
BETA_DIRECTIONS = {f'beta{i+1}': np.eye(P_DIM)[i] for i in range(P_DIM)}
BETA_DIRECTIONS['beta_sum'] = np.ones(P_DIM)
RANK_CSV = rl.RANK_CSV


# ------------------------------------------------------------------- columns

def build(X, Z, link, family, K):
    """F = [P, V, R_K] at the truth and the column layout."""
    u0 = X @ ld.BETA0
    v0, r0 = ld.g0(link, u0), ld.g0_prime(link, u0)
    names = []
    for arm in ARMS:
        for name in lu.expand(arm, family)[0]:
            if name not in names:
                names.append(name)
    order = [name for name in ['v', 'j']+lu.EXTENDED_ORDER if name in names]
    columns = dict(v=v0, j=u0*r0)
    columns.update(lu.basis_columns(order, u0, r0))
    R = lb.index_basis(u0, K, extra=(0.0,) if link == 'threshold' else ())
    if family == 'cox':
        R = R[:, :-1]                                     # the constant, removed by construction
    F = np.column_stack([Z, r0[:, None]*(X @ T0)]+[columns[name] for name in order]+[R])
    k0 = Q_DIM+P_DIM-1
    layout = dict(Z=list(range(Q_DIM)), tangent=list(range(Q_DIM, k0)),
                  V={name: k0+i for i, name in enumerate(order)},
                  R=list(range(k0+len(order), F.shape[1])))
    return F, layout, v0


def arm_columns(arm, family, layout):
    return [layout['V'][name] for name in lu.expand(arm, family)[0]]


def admit(A, Q, tol=TOL):
    """The rank policy on Q alone: columns in order, each kept if its residual information
    after the kept ones, relative to its own, exceeds tol. Returns (kept, dropped)."""
    keep, dropped = [], []
    L = np.zeros((0, 0))
    for col in Q:
        a = A[col, col]
        if not a > 0:
            dropped.append(col)
            continue
        w = np.linalg.solve(L, A[keep, col]) if keep else np.zeros(0)
        rel = (a-w @ w)/a
        if rel <= tol:
            dropped.append(col)
            continue
        L = np.block([[L, np.zeros((len(keep), 1))], [w[None, :], np.array([[np.sqrt(a-w @ w)]])]])
        keep.append(col)
    return keep, dropped


def projected(A, target, keep):
    """I_Q = A_PP - A_PQ A_QQ^-1 A_QP on the admitted columns."""
    App = A[np.ix_(target, target)]
    if not keep:
        return App
    Aqq, Aqp = A[np.ix_(keep, keep)], A[np.ix_(keep, target)]
    s = 1/np.sqrt(np.diag(Aqq))
    Ls = np.linalg.cholesky(Aqq*np.outer(s, s))
    B = np.linalg.solve(Ls, Aqp*s[:, None])
    out = App-B.T @ B
    return (out+out.T)/2


def information(F, eta, y, family, idx):
    return lu.family_terms(family, F[idx], eta[idx], y[idx])[1]/len(idx)


# -------------------------------------------------------------------- one unit

def overlap_unit(task):
    """One design x outcome x link x seed: every K, target, arm and estimator."""
    x_dist, design, outcome, link, seed, n = task
    start = time.perf_counter()
    cell = dict(n=n, outcome=outcome, link=link, design=design, x_dist=x_dist)
    X, Z, y, u_true = ld.make_data(cell, seed, 0.6)
    perm = np.random.default_rng(JACKKNIFE_SEED+seed).permutation(n)
    subsets = dict(all=np.arange(n), half1=np.sort(perm[::2]), half2=np.sort(perm[1::2]))
    rows = []
    meta = dict(x_dist=x_dist, design=design, outcome=outcome, link=link, seed=seed, n=n,
                index_sd=float(np.std(X @ ld.BETA0)), events=float(np.mean(y[:, 1])) if outcome == 'cox' else None)
    for K in K_SIZES:
        F, layout, v0 = build(X, Z, link, outcome, K)
        eta0 = v0+Z @ ld.GAMMA0
        As = {name: information(F, eta0, y, outcome, idx) for name, idx in subsets.items()}
        del F
        for target in ('gamma', 'tangent'):
            tcols = layout['Z'] if target == 'gamma' else layout['tangent']
            nuisance = layout['tangent'] if target == 'gamma' else layout['Z']
            sets = {arm: nuisance+arm_columns(arm, outcome, layout) for arm in ARMS}
            sets['F'] = nuisance+layout['R']
            kept = {key: admit(As['all'], Q) for key, Q in sets.items()}
            I = {sub: {key: projected(As[sub], tcols, kept[key][0]) for key in sets} for sub in subsets}
            estimators = dict(plugin=I['all'],
                              jackknife={key: 2*I['all'][key]-(I['half1'][key]+I['half2'][key])/2 for key in sets})
            directions = GAMMA_DIRECTIONS if target == 'gamma' else {k: T0.T @ c for k, c in BETA_DIRECTIONS.items()}
            # continuous outcomes, independent design, gamma target: K = 0 in the population
            # (link_population.py), so a trace fraction is undefined there
            undefined = outcome == 'continuous' and design == 'independent' and target == 'gamma'
            for estimator, Ie in estimators.items():
                IF_inv = np.linalg.inv(Ie['F'])
                K_fixed = Ie['fixed']-Ie['F']
                trace_fixed = float(np.trace(K_fixed))
                for arm in ARMS:
                    Kl = Ie[arm]-Ie['F']
                    eig = np.sort(np.linalg.eigvalsh((Kl+Kl.T)/2))[::-1]
                    IL_inv = np.linalg.inv(Ie[arm])
                    row = dict(meta, K=K, estimator=estimator, target=target, arm=arm,
                               trace=float(np.trace(Kl)), trace_fixed=trace_fixed,
                               fraction_removed=None if undefined or not trace_fixed > 0 else
                               1-float(np.trace(Kl))/trace_fixed,
                               trace_I_F=float(np.trace(Ie['F'])), dropped_L=len(kept[arm][1]),
                               dropped_F=len(kept['F'][1]), eigenvalues=eig.tolist())
                    for i in range(3):
                        row[f'eig{i+1}'] = float(eig[i])
                    for name, c in directions.items():
                        row[f'vi_{name}'] = float(c @ IF_inv @ c/(c @ IL_inv @ c)-1)
                    rows.append(row)
    return dict(task=task, rows=rows, time=time.perf_counter()-start)


def slope_unit(task):
    design, outcome, seed, n = task
    start = time.perf_counter()
    cell = dict(n=n, outcome=outcome, link='sigmoid', design=design)
    X, Z, y, _ = ld.make_data(cell, seed, 0.6)
    slopes = ld.perpendicular_slope(X, Z, y, outcome, 'sigmoid', design, SLOPE_ARMS)
    return dict(task=task, row=dict(design=design, outcome=outcome, seed=seed, n=n,
                                    **{f'slope_{k}': v for k, v in slopes.items()}),
                time=time.perf_counter()-start)


# ------------------------------------------------------------------ summaries

def summarize(table):
    import pandas as pd
    keys = ['x_dist', 'design', 'outcome', 'link', 'K', 'estimator', 'target', 'arm']
    value_cols = ['trace', 'fraction_removed', 'eig1', 'eig2', 'eig3']+[c for c in table if c.startswith('vi_')]
    out = []
    for key, g in table.groupby(keys, sort=False):
        row = dict(zip(keys, key), seeds=len(g))
        for c in value_cols:
            vals = pd.to_numeric(g[c], errors='coerce').dropna()
            if len(vals) == 0:
                continue
            row[c] = vals.mean()
            row[f'{c}_mcse'] = vals.std(ddof=1)/np.sqrt(len(vals)) if len(vals) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def validate(summary):
    """The validation: (a) normal exposures, independent design, gamma target:
    trace fractions within three Monte Carlo SEs of rank.csv (binary and Cox; the
    continuous fixed trace is zero); (b) the tangent target under both removes at least
    99% with normal exposures (every design with normal exposures)."""
    import pandas as pd
    ref = pd.read_csv(RANK_CSV)
    checks = []
    sub = summary[(summary.x_dist == 'normal') & (summary.design == 'independent') & (summary.target == 'gamma')]
    for _, r in ref[ref.outcome != 'continuous'].iterrows():
        if r.arm == 'fixed':
            continue
        for (K, estimator), g in sub.groupby(['K', 'estimator']):
            m = g[(g.outcome == r.outcome) & (g.link == r.link) & (g.arm == r.arm)]
            if m.empty:
                continue
            m = m.iloc[0]
            mcse = m['fraction_removed_mcse']
            dev = m['fraction_removed']-r.trace_fraction_removed
            checks.append(dict(check='gamma trace fraction vs rank.csv', outcome=r.outcome, link=r.link, arm=r.arm, K=K,
                               estimator=estimator, quadrature=r.trace_fraction_removed, mc=m['fraction_removed'],
                               mcse=mcse, deviation=dev, z=dev/mcse if mcse > 0 else None,
                               passed=bool(abs(dev) <= 3*mcse)))
    tan = summary[(summary.x_dist == 'normal') & (summary.target == 'tangent') & (summary.arm == 'both')]
    for _, m in tan.iterrows():
        checks.append(dict(check='tangent target removal under both >= 99%', design=m.design, outcome=m.outcome,
                           link=m.link, K=m.K, estimator=m.estimator, mc=m['fraction_removed'],
                           mcse=m['fraction_removed_mcse'], passed=bool(m['fraction_removed'] >= 0.99)))
    return checks


def write_readme_tables(out, summary, slopes, checks):
    """Machine-generated tables (summary.md); the hand-written README holds the plan."""
    import pandas as pd
    lines = ['# Population calculation: generated tables', '',
             'Means over seeds 0-2 (Monte Carlo SE in parentheses). Jackknife-corrected unless noted.', '']
    for estimator in ('jackknife', 'plugin'):
        for target in ('gamma', 'tangent'):
            sub = summary[(summary.estimator == estimator) & (summary.target == target) & (summary.K == 60)]
            if sub.empty:
                continue
            lines += [f'## Trace fraction removed, {target} target, K = 60, {estimator}', '']
            arms = [a for a in ARMS if a != 'fixed']
            lines.append('| exposures | design | outcome | link | ' + ' | '.join(arms) + ' |')
            lines.append('|' + '---|'*(4+len(arms)))
            for key, g in sub.groupby(['x_dist', 'design', 'outcome', 'link'], sort=False):
                vals = []
                for arm in arms:
                    m = g[g.arm == arm]
                    v = m['fraction_removed'].iloc[0] if not m.empty and 'fraction_removed' in m else np.nan
                    vals.append('—' if pd.isna(v) else f'{v:.5f}')
                lines.append('| ' + ' | '.join(map(str, key)) + ' | ' + ' | '.join(vals) + ' |')
            lines.append('')
    if slopes is not None:
        lines += ['## Perpendicular slopes (11.2), mean over seeds', '']
        cols = [c for c in slopes if c.startswith('slope_')]
        mean = slopes.groupby(['design', 'outcome'], sort=False)[cols].mean().reset_index()
        lines.append('| design | outcome | ' + ' | '.join(c[6:] for c in cols) + ' |')
        lines.append('|' + '---|'*(2+len(cols)))
        for _, r in mean.iterrows():
            lines.append(f'| {r.design} | {r.outcome} | ' + ' | '.join(f'{r[c]:.4g}' for c in cols) + ' |')
        lines.append('')
    failed = [c for c in checks if not c['passed']]
    lines += ['## Validation', '', f'{len(checks)-len(failed)} of {len(checks)} checks passed.', '']
    for c in failed:
        lines.append('- FAILED: ' + json.dumps({k: v for k, v in c.items() if k != 'passed'}, default=str))
    (out/'tables'/'summary.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-id', default='population_v2')
    parser.add_argument('--out', default=None)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--part', choices=['all', 'overlap', 'slopes', 'fixtures'], default='all')
    parser.add_argument('--designs', nargs='+', help='restrict to x_dist:design pairs (smoke)')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--outcomes', nargs='+', default=list(OUTCOMES))
    parser.add_argument('--links', nargs='+', default=list(LINKS))
    parser.add_argument('--n', type=int, default=N, help='rows per dataset (smoke runs only; the study uses 10^6)')
    args = parser.parse_args(argv)
    out = rl.make_dirs(args.out if args.out else rl.results_dir(args.run_id), figures=False)
    designs = DESIGNS if not args.designs else [tuple(d.split(':')) for d in args.designs]
    ctx = get_context('fork' if sys.platform != 'darwin' else 'spawn')
    info = dict(run_id=args.run_id, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                host=platform.node(), python=platform.python_version(), numpy=np.__version__, n=args.n, seeds=args.seeds,
                K=K_SIZES, tol=TOL, jackknife_seed=JACKKNIFE_SEED, designs=designs, arms=ARMS, part=args.part,
                threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                code={p: __import__('hashlib').sha256((ROOT/p).read_bytes()).hexdigest()[:12] for p in
                      ('reproduce/sandwich/link_population_mc.py', 'reproduce/sandwich/link_update.py',
                       'reproduce/sandwich/link_basis.py', 'reproduce/sandwich/link_design.py',
                       'python/neuralplsi/simulation.py')})
    summary = slopes = None
    checks = []
    if args.part in ('all', 'fixtures'):
        fixtures = {}
        for design in ('even_dep', 'kink_dep'):
            res = slope_unit((design, 'binary', 0, 100_000))
            fixtures[design] = {k[6:]: v for k, v in res['row'].items() if k.startswith('slope_')}
        (out/'tables'/'slope_fixtures.json').write_text(json.dumps(dict(
            note='acceptance test 3: seed 0, n = 100,000, binary, sigmoid, d\' L_gamma(h) at the truth; '
                 'recorded in the container, no threshold', **fixtures), indent=1)+'\n')
        print('fixtures', json.dumps(fixtures), flush=True)
    with ctx.Pool(max(1, args.workers)) as pool:
        if args.part in ('all', 'overlap'):
            tasks = [(x, d, o, l, s, args.n) for x, d in designs for o in args.outcomes for l in args.links
                     for s in args.seeds]
            rows = []
            for res in pool.imap_unordered(overlap_unit, tasks):
                rows += res['rows']
                print(f"overlap {res['task']} {res['time']:.0f}s", flush=True)
            table = pd.DataFrame(rows)
            table['eigenvalues'] = table['eigenvalues'].map(json.dumps)
            table.to_csv(out/'tables'/'population_mc.csv', index=False, float_format='%.10g')
            summary = summarize(table)
            summary.to_csv(out/'tables'/'population_mc_summary.csv', index=False, float_format='%.10g')
            checks = validate(summary)
        if args.part in ('all', 'slopes'):
            tasks = [(d, o, s, args.n) for d in ('linear_dep', 'even_dep', 'kink_dep', 'step_dep')
                     for o in args.outcomes for s in args.seeds]
            srows = []
            for res in pool.imap_unordered(slope_unit, tasks):
                srows.append(res['row'])
                print(f"slope {res['task']} {res['time']:.0f}s", flush=True)
            slopes = pd.DataFrame(srows).sort_values(['design', 'outcome', 'seed'])
            slopes.to_csv(out/'tables'/'slopes.csv', index=False, float_format='%.10g')
    info['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    info['validation'] = dict(checks=len(checks), failed=sum(not c['passed'] for c in checks))
    (out/'tables'/'validation.json').write_text(json.dumps(dict(info=info, checks=checks), indent=1, default=str)+'\n')
    if summary is not None or slopes is not None:
        write_readme_tables(out, summary if summary is not None else pd.DataFrame(columns=['estimator', 'target', 'K']),
                            slopes, checks)
    print(json.dumps(info['validation']), flush=True)


if __name__ == '__main__':
    main()
