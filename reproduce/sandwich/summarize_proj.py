"""Tables and figures of a score-version-2 run (Study P and later studies).

    python reproduce/sandwich/summarize_proj.py --run-id proj_v1

Reads output/sandwich/link_update/<run_id>/{manifest,validation}.json, records.jsonl and
diagnostics.jsonl (written by link_experiment.py validate) and writes to the run's results folder
(results_layout.results_dir: checks/nonnormal_exposures for xdist_v1, else link_update/<run_id>),
tables in tables/ and figures in figures/:

    coverage.csv      per cell and method: coverage (MCSE), SE/SD and mean length for the beta and
                      gamma blocks, every coordinate and the named contrasts
    length.csv        paired interval-length ratio and coverage difference of each arm against both
    diagnostics.csv   per cell and pair: VI distribution and Hausman rejection rates (5%)
    selection.csv     auto's choices
    scale_steps.csv   the scale steps of both (Delta/SE for alpha and tau)
    failures.csv      arm status counts, reasons and rank-policy drops; rows with method '(data)' give
                      fit failures, Cox events, binary positives and separation indicators per cell
    decomposition.csv link-induced SD in SE units (truth decomposition) per arm and contrast
    summary.md        the main tables
    cost.pdf, dependence_B.pdf, scale_steps.pdf
    dependence.pdf    (with --dependence-from RUN: gamma_perp coverage at n = 100,000 by design and arm,
                      this run's cells plus study B of RUN's coverage.csv)
    bootstrap.csv, bootstrap_paired.csv, smalln.pdf
                      (with --bootstrap RUN: the bootstrap run paired with this run's datasets)

    python reproduce/sandwich/summarize_proj.py --run-id dep_v1 --dependence-from proj_v1
    python reproduce/sandwich/summarize_proj.py --run-id smalln_v1 --bootstrap boot800_v1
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
import results_layout as rl  # noqa: E402

Z = 1.959964
CHI2_1 = 3.841458820694124
TRUTH = ld.truth_vector()
P, Q = len(ld.BETA0), len(ld.GAMMA0)
CELL = ['study', 'design', 'link', 'outcome', 'width', 'n', 'x_dist']
X_DISTS = ('t', 'uniform', 'skewed')
ORDER = ['native_frozen', 'fixed', 'output', 'input', 'both', 'both_spline4', 'both_spline6', 'both_spline10',
         'both_dspline6', 'both_full6', 'both_full10', 'auto', 'both_shape']
NEW = ['both_spline4', 'both_spline6', 'both_spline10', 'both_dspline6', 'both_full6', 'both_full10', 'auto']
TARGETS = ['beta_block', 'gamma_block', 'gamma_par', 'gamma_perp', 'beta_sum']
COLORS = {'native_frozen': '#000000', 'fixed': '#9E9E9E', 'output': '#D55E00', 'input': '#009E73', 'both': '#0072B2',
          'both_spline4': '#E69F00', 'both_spline6': '#CC79A7', 'both_spline10': '#882255', 'both_dspline6': '#56B4E9',
          'both_full6': '#117733', 'both_full10': '#44AA99', 'auto': '#AA4499', 'both_shape': '#661100'}


def read_jsonl(path):
    """Records with an x_dist field: the exposure law (Study X) is an optional cell
    field that only the cell id carries (suffix _t, _uniform or _skewed); 'normal' otherwise."""
    with open(path) as stream:
        out = [json.loads(line) for line in stream if line.strip()]
    for rec in out:
        if 'x_dist' not in rec and 'cell_id' in rec:
            suffix = rec['cell_id'].rsplit('_', 1)[-1]
            rec['x_dist'] = suffix if suffix in X_DISTS else 'normal'
    return out


def method_rows(records):
    rows = []
    for rec in records:
        if rec.get('fit_status') != 'ok':
            continue
        base = {k: rec[k] for k in CELL+['cell_id', 'seed']}
        native = rec.get('native') or {}
        if native.get('status') == 'ok':
            rows.append(dict(base, method='native_frozen', est=np.r_[native['beta'], native['gamma']],
                             se=np.asarray(native['se'], dtype=float), contrasts=None))
        for name, arm in (rec.get('arms') or {}).items():
            if arm.get('status') in ('ok', 'reduced_rank'):
                rows.append(dict(base, method=name, est=np.r_[arm['beta'], arm['gamma']],
                                 se=np.asarray(arm['se'], dtype=float), contrasts=arm.get('contrasts')))
    return rows


def target_value(row, target):
    """(hit, length) of one dataset for a block (mean over its coordinates) or a contrast."""
    if target in ('beta_block', 'gamma_block'):
        idx = slice(0, P) if target == 'beta_block' else slice(P, P+Q)
        hit = np.abs(row['est'][idx]-TRUTH[idx]) <= Z*row['se'][idx]
        return float(hit.mean()), float(np.mean(2*Z*row['se'][idx]))
    if not row['contrasts']:
        return None
    est, se = row['contrasts'][target]
    return float(abs(est-ld.CONTRASTS[target][1]) <= Z*se), 2*Z*se


def coverage_table(rows):
    df = pd.DataFrame(rows)
    out = []
    for key, g in df.groupby(CELL+['method'], sort=False):
        cell = dict(zip(CELL+['method'], key))
        E, S = np.vstack(g.est), np.vstack(g.se)
        sd = E.std(axis=0, ddof=1)
        for target in TARGETS:
            vals = [target_value(r, target) for r in g.to_dict('records')]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            hit = np.array([v[0] for v in vals])
            entry = dict(cell, target=target, n_valid=len(vals), coverage=hit.mean(),
                         coverage_mcse=hit.std(ddof=1)/np.sqrt(len(hit)), mean_length=np.mean([v[1] for v in vals]))
            if target in ('beta_block', 'gamma_block'):
                idx = slice(0, P) if target == 'beta_block' else slice(P, P+Q)
                entry['se_sd'] = float(np.mean(np.median(S[:, idx], axis=0)/sd[idx]))
            else:
                c, truth = ld.CONTRASTS[target]
                est = np.array([r['contrasts'][target][0] for r in g.to_dict('records')])
                se = np.array([r['contrasts'][target][1] for r in g.to_dict('records')])
                entry.update(se_sd=float(np.median(se)/est.std(ddof=1)), bias=float(est.mean()-truth))
            out.append(entry)
        for j in range(P+Q):
            hit = np.abs(E[:, j]-TRUTH[j]) <= Z*S[:, j]
            out.append(dict(cell, target=f'coord{j}', n_valid=len(g), coverage=hit.mean(),
                            coverage_mcse=hit.std(ddof=1)/np.sqrt(len(hit)), mean_length=np.mean(2*Z*S[:, j]),
                            se_sd=float(np.median(S[:, j])/sd[j])))
    return pd.DataFrame(out)


def length_table(rows):
    df = pd.DataFrame(rows)
    out = []
    for key, g in df.groupby(CELL, sort=False):
        cell = dict(zip(CELL, key))
        per = {m: {r['seed']: r for r in sub.to_dict('records')} for m, sub in g.groupby('method')}
        if 'both' not in per:
            continue
        for method, by_seed in per.items():
            if method == 'both':
                continue
            shared = sorted(set(by_seed) & set(per['both']))
            for target in TARGETS:
                pairs = [(target_value(by_seed[s], target), target_value(per['both'][s], target)) for s in shared]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                if not pairs:
                    continue
                d = np.array([a[0]-b[0] for a, b in pairs])
                ratio = np.array([a[1]/b[1] for a, b in pairs])
                out.append(dict(cell, method=method, target=target, n_paired=len(pairs),
                                length_ratio_mean=float(np.mean([a[1] for a, _ in pairs])/np.mean([b[1] for _, b in pairs])),
                                length_ratio_median=float(np.median(ratio)), coverage_diff_pp=100*d.mean(),
                                coverage_diff_mcse_pp=100*d.std(ddof=1)/np.sqrt(len(d)) if len(d) > 1 else np.nan))
    return pd.DataFrame(out)


def diagnostics_table(records):
    out = []
    by_cell = {}
    for rec in records:
        if rec.get('pairs'):
            by_cell.setdefault(tuple(rec[k] for k in CELL), []).append(rec)
    for key, recs in by_cell.items():
        cell = dict(zip(CELL, key))
        for pair in ('spline6', 'dspline6', 'full6'):
            ok = [r['pairs'][pair] for r in recs if r['pairs'].get(pair, {}).get('status') == 'ok']
            entry = dict(cell, pair=pair, n_ok=len(ok), n_unavailable=len(recs)-len(ok))
            for block in ('H_gamma', 'H_tangent'):
                flags = [p[block]['reject'] for p in ok if p[block].get('reject') is not None]
                dfs = [p[block]['df'] for p in ok]
                entry[f'{block}_reject'] = float(np.mean(flags)) if flags else np.nan
                entry[f'{block}_df_median'] = float(np.median(dfs)) if dfs else np.nan
            names = list(ok[0]['vi']) if ok else []
            for name in names:
                vi = np.array([p['vi'][name] for p in ok if p['vi'].get(name) is not None], dtype=float)
                hc = np.array([p['H_contrast'][name] for p in ok if p['H_contrast'].get(name) is not None], dtype=float)
                label = name if not name.startswith('coord') else (
                    f'beta{int(name[5:])+1}' if int(name[5:]) < P else f'gamma{int(name[5:])-P+1}')
                entry[f'vi_median_{label}'] = float(np.median(vi)) if len(vi) else np.nan
                entry[f'vi_p90_{label}'] = float(np.quantile(vi, 0.9)) if len(vi) else np.nan
                entry[f'H_reject_{label}'] = float(np.mean(hc > CHI2_1)) if len(hc) else np.nan
            out.append(entry)
    return pd.DataFrame(out)


def selection_table(records):
    out = []
    by_cell = {}
    for rec in records:
        auto = (rec.get('arms') or {}).get('auto')
        if auto and auto.get('status') != 'failed':
            by_cell.setdefault(tuple(rec[k] for k in CELL), []).append(auto.get('selected'))
    for key, picks in by_cell.items():
        picks = pd.Series(picks)
        out.append(dict(zip(CELL, key), n_seeds=len(picks), **{f'share_{a}': float((picks == a).mean())
                                                            for a in ('both', 'both_spline6', 'both_dspline6', 'both_full6')}))
    return pd.DataFrame(out)


def scale_step_table(records):
    rows = []
    for rec in records:
        both = (rec.get('arms') or {}).get('both')
        if not both or both.get('status') == 'failed' or not both.get('scale'):
            continue
        s = both['scale']
        rows.append(dict({k: rec[k] for k in CELL}, route='adam_frozen', seed=rec['seed'],
                         step_out=s['v'][0]/s['v'][1] if 'v' in s and s['v'][1] else np.nan,
                         step_in=s['j'][0]/s['j'][1] if 'j' in s and s['j'][1] else np.nan))
    df = pd.DataFrame(rows)
    out = []
    for key, g in df.groupby(CELL+['route'], sort=False):
        entry = dict(zip(CELL+['route'], key), n_seeds=len(g))
        for col in ('step_out', 'step_in'):
            x = g[col].dropna()
            entry.update({f'{col}_median': x.median(), f'{col}_mean_abs': x.abs().mean(),
                          f'{col}_q10': x.quantile(0.1), f'{col}_q90': x.quantile(0.9),
                          f'{col}_share_abs_gt2': float((x.abs() > 2).mean())})
        out.append(entry)
    return pd.DataFrame(out), df


def failure_table(records):
    out = {}
    for rec in records:
        key = tuple(rec[k] for k in CELL)
        if rec.get('fit_status') != 'ok' or not rec.get('arms'):
            out.setdefault((key, 'all'), dict(missing=0))['missing'] = out.get((key, 'all'), {}).get('missing', 0)+1
            continue
        for name, arm in rec['arms'].items():
            entry = out.setdefault((key, name), dict(ok=0, reduced_rank=0, failed=0, reasons={}, policy_drops=0))
            entry[arm['status']] = entry.get(arm['status'], 0)+1
            if arm['status'] == 'failed':
                reason = arm.get('reason', '?')
                entry['reasons'][reason] = entry['reasons'].get(reason, 0)+1
            entry['policy_drops'] += len(arm.get('dropped') or [])
    rows = []
    for (key, name), entry in out.items():
        rows.append(dict(zip(CELL, key), method=name, **{k: (json.dumps(v) if isinstance(v, dict) else v)
                                                       for k, v in entry.items()}))
    return pd.DataFrame(rows+edge_rows(records))


def contrast_median_se(rows):
    """{(cell..., method, contrast): median SE} from method_rows (arms with contrasts)."""
    out = {}
    for r in rows:
        if r['contrasts']:
            for name, (_, se) in r['contrasts'].items():
                out.setdefault(tuple(r[k] for k in CELL)+(r['method'], name), []).append(se)
    return {k: float(np.median(v)) for k, v in out.items()}


def edge_rows(records):
    """Edge cases per cell: fit failures, Cox events, binary positives and
    the separation indicators of the pilot."""
    by_cell = {}
    for rec in records:
        by_cell.setdefault(tuple(rec[k] for k in CELL), []).append(rec)
    rows = []
    for key, recs in by_cell.items():
        data = [r.get('data') or {} for r in recs]
        fitted = [r.get('fitted') for r in recs if r.get('fitted')]
        entry = dict(zip(CELL, key), method='(data)', n_seeds=len(recs),
                     fit_failed=sum(r.get('fit_status') != 'ok' for r in recs),
                     scores_failed=sum(r.get('fit_status') == 'ok' and r.get('scores_status') != 'ok' for r in recs))
        events = [d['events'] for d in data if 'events' in d]
        positives = [d['positives'] for d in data if 'positives' in d]
        if events:
            entry.update(events_min=min(events), events_median=float(np.median(events)))
        if positives:
            prev = [d['prevalence'] for d in data if 'prevalence' in d]
            entry.update(positives_min=min(positives), prevalence_min=min(prev), prevalence_max=max(prev))
        if fitted:
            entry.update(max_abs_eta_max=max(f['max_abs_eta'] for f in fitted),
                         seeds_with_extreme_fitted_probability=sum(f['extreme_fraction'] > 0 for f in fitted),
                         seeds_perfectly_classified=sum(bool(f['perfect_classification']) for f in fitted))
        rows.append(entry)
    return rows


def decomposition_table(diags, median_se=None):
    """Link-induced spread per arm: SD over datasets of c'L (link term) divided by the
    median SE, for the named contrasts, and of the oracle term O."""
    out = {}
    for d in diags:
        if d.get('status') != 'ok':
            continue
        key = tuple(d[k] for k in CELL)
        for name, arm in (d.get('arms') or {}).items():
            if 'L' not in arm:
                continue
            out.setdefault((key, name), []).append(arm)
    rows = []
    for (key, name), arms in out.items():
        L, O = np.array([a['L'] for a in arms]), np.array([a['O'] for a in arms])
        entry = dict(zip(CELL, key), method=name, n_seeds=len(arms))
        for cname, (c, _) in ld.CONTRASTS.items():
            entry[f'L_sd_{cname}'] = float((L @ c).std(ddof=1))
            entry[f'L_mean_{cname}'] = float((L @ c).mean())
            entry[f'O_sd_{cname}'] = float((O @ c).std(ddof=1))
            se = (median_se or {}).get(key+(name, cname))
            entry[f'L_sd_over_se_{cname}'] = entry[f'L_sd_{cname}']/se if se else np.nan
            entry[f'L_mean_over_se_{cname}'] = entry[f'L_mean_{cname}']/se if se else np.nan
        rows.append(entry)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- figures

def style():
    import matplotlib as mpl
    mpl.rcParams.update(mpl.rcParamsDefault)
    mpl.rcParams.update({'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff', 'savefig.facecolor': '#ffffff',
                         'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9,
                         'axes.titlesize': 9, 'legend.fontsize': 8, 'legend.frameon': False, 'pdf.fonttype': 42})


REF = dict(color='#555555', lw=0.7, ls=(0, (4, 3)), zorder=0)


def n_ticks(ax, ns):
    ns = sorted(set(int(n) for n in ns))
    ax.set_xticks([np.log10(n) for n in ns], [f'{n/1000:g}k' for n in ns])


def plot_cost(length, out_path):
    import matplotlib.pyplot as plt
    style()
    sub = length[(length.design == 'independent') & length.method.isin(NEW)]
    if sub.empty:
        return
    targets = ['gamma_block', 'beta_block', 'gamma_par', 'beta_sum']
    outcomes = [o for o in ('continuous', 'binary', 'cox') if o in set(sub.outcome)]
    fig, axes = plt.subplots(len(targets), len(outcomes), figsize=(2.6*len(outcomes), 1.9*len(targets)),
                             sharex=True, squeeze=False)
    for i, target in enumerate(targets):
        for j, outcome in enumerate(outcomes):
            ax = axes[i, j]
            g = sub[(sub.target == target) & (sub.outcome == outcome)]
            for k, method in enumerate(NEW):
                m = g[g.method == method]
                if m.empty:
                    continue
                x = np.log10(m.n.astype(float))+0.03*(k-3)
                ax.plot(x, m.length_ratio_mean, ls='none', marker='o', ms=2.5, color=COLORS[method],
                        label=method if i == 0 and j == 0 else None)
            ax.axhline(1.0, **REF)
            n_ticks(ax, sub.n)
            if i == 0:
                ax.set_title(outcome)
            if j == 0:
                ax.set_ylabel(f'{target}\nlength / both')
    fig.legend(loc='lower center', ncol=len(NEW), bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def plot_dependence(coverage, out_path):
    import matplotlib.pyplot as plt
    style()
    sub = coverage[(coverage.study == 'B') & (coverage.target == 'gamma_perp')]
    if sub.empty:
        return
    methods = [m for m in ORDER if m in set(sub.method)]
    outcomes = [o for o in ('binary', 'cox') if o in set(sub.outcome)]
    ns = sorted(set(sub.n))
    fig, axes = plt.subplots(len(ns), len(outcomes), figsize=(3.4*len(outcomes), 2.3*len(ns)), sharey=True,
                             squeeze=False)
    for i, n in enumerate(ns):
        for j, outcome in enumerate(outcomes):
            ax = axes[i, j]
            g = sub[(sub.n == n) & (sub.outcome == outcome)]
            for d, design in enumerate(['linear_dep', 'even_dep']):
                for k, method in enumerate(methods):
                    m = g[(g.design == design) & (g.method == method)]
                    if m.empty:
                        continue
                    x = d+0.06*(k-len(methods)/2)
                    ax.errorbar(x, m.coverage.iloc[0], yerr=Z*m.coverage_mcse.iloc[0], fmt='o', ms=3, lw=0.8,
                                color=COLORS[method], label=method if i == 0 and j == 0 and d == 0 else None)
            ax.axhline(0.95, **REF)
            ax.set_xticks([0, 1], ['linear_dep', 'even_dep'])
            ax.set_title(f'{outcome}, n = {n:,}')
            if j == 0:
                ax.set_ylabel('coverage of γ⊥')
    fig.legend(loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def plot_scale_steps(steps, out_path):
    import matplotlib.pyplot as plt
    style()
    sub = steps[steps.design == 'independent']
    if sub.empty:
        return
    outcomes = [o for o in ('continuous', 'binary', 'cox') if o in set(sub.outcome)]
    fig, axes = plt.subplots(2, len(outcomes), figsize=(2.8*len(outcomes), 4.0), sharex=True, squeeze=False)
    widths = sorted(set(sub.width))
    marks = {32: 'o', 128: 's', 512: '^'}
    for i, col in enumerate(['step_out', 'step_in']):
        for j, outcome in enumerate(outcomes):
            ax = axes[i, j]
            g = sub[sub.outcome == outcome]
            for w in widths:
                for link, color in (('sigmoid', '#0072B2'), ('threshold', '#D55E00')):
                    m = g[(g.width == w) & (g.link == link)].sort_values('n')
                    if m.empty:
                        continue
                    ax.plot(np.log10(m.n.astype(float)), m[f'{col}_median'], marker=marks.get(w, 'o'), ms=3,
                            lw=0.8, color=color, label=f'{link}, width {w}' if i == 0 and j == 0 else None)
            ax.axhline(0, **REF)
            n_ticks(ax, sub.n)
            if i == 0:
                ax.set_title(outcome)
            if j == 0:
                ax.set_ylabel('median Δ/SE, ' + ('output (α)' if col == 'step_out' else 'input (τ)'))
    fig.legend(loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def plot_dependence_all(coverage, out_path, n=100000):
    """Coverage of gamma_perp by design and arm at n = 100,000, one panel per outcome."""
    import matplotlib.pyplot as plt
    style()
    sub = coverage[(coverage.target == 'gamma_perp') & (coverage.n == n) & (coverage.design != 'independent')]
    designs = [d for d in ld.DESIGNS[1:] if d in set(sub.design)]
    outcomes = [o for o in ('continuous', 'binary', 'cox') if o in set(sub.outcome)]
    methods = [m for m in ORDER if m in set(sub.method)]
    fig, axes = plt.subplots(1, len(outcomes), figsize=(3.2*len(outcomes), 3.2), sharey=True, squeeze=False)
    for j, outcome in enumerate(outcomes):
        ax = axes[0, j]
        for d, design in enumerate(designs):
            for k, method in enumerate(methods):
                m = sub[(sub.outcome == outcome) & (sub.design == design) & (sub.method == method)]
                if m.empty:
                    continue
                ax.errorbar(d+0.055*(k-(len(methods)-1)/2), m.coverage.iloc[0], yerr=Z*m.coverage_mcse.iloc[0],
                            fmt='o', ms=2.5, lw=0.7, color=COLORS[method], label=method if j == 0 and d == 0 else None)
        ax.axhline(0.95, **REF)
        ax.set_xticks(range(len(designs)), [d.replace('_dep', '') for d in designs])
        ax.set_title(f'{outcome}, n = {n:,}')
        if j == 0:
            ax.set_ylabel('coverage of γ⊥ (± 1.96 MCSE)')
    fig.legend(loc='lower center', ncol=7, bbox_to_anchor=(0.5, -0.01), columnspacing=0.8, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def bootstrap_tables(boot_records, rows):
    """Coverage and length of the bootstrap intervals (percentile; Wald with the bootstrap
    SE), and their paired comparison with this run's arms on the same datasets."""
    by_key = {}
    for r in rows:
        by_key.setdefault((r['cell_id'], r['seed']), {})[r['method']] = r
    per, failed = [], {}
    for rec in boot_records:
        cell = {k: rec[k] for k in ('design', 'link', 'outcome', 'width', 'n')}
        if rec['status'] != 'ok':
            failed[rec['cell_id']] = failed.get(rec['cell_id'], 0)+1
            continue
        b = rec['boot']
        co = b['coordinates']
        est, sd, lo, hi = (np.asarray(co[k], dtype=float) for k in ('estimate', 'sd', 'lower', 'upper'))
        for kind in ('percentile', 'boot_wald'):
            if kind == 'percentile':
                L, U = lo, hi
            else:
                L, U = est-Z*sd, est+Z*sd
            hit = (L <= TRUTH) & (TRUTH <= U)
            entry = dict(cell, cell_id=rec['cell_id'], seed=rec['seed'], method=f'bootstrap_{kind}')
            for target, idx in (('beta_block', slice(0, P)), ('gamma_block', slice(P, P+Q))):
                entry[f'hit_{target}'] = float(hit[idx].mean())
                entry[f'len_{target}'] = float(np.mean((U-L)[idx]))
            for name, (c, truth) in ld.CONTRASTS.items():
                cb = b[name]
                l, u = (cb['lower'], cb['upper']) if kind == 'percentile' else (
                    cb['estimate']-Z*cb['sd'], cb['estimate']+Z*cb['sd'])
                entry[f'hit_{name}'] = float(l <= truth <= u)
                entry[f'len_{name}'] = float(u-l)
            for j in range(P+Q):
                entry[f'hit_coord{j}'] = float(L[j] <= TRUTH[j] <= U[j])
            per.append(entry)
    per = pd.DataFrame(per)
    targets = TARGETS+[f'coord{j}' for j in range(P+Q)]
    cov = []
    for key, g in per.groupby(['design', 'link', 'outcome', 'width', 'n', 'method'], sort=False):
        cell = dict(zip(['design', 'link', 'outcome', 'width', 'n', 'method'], key))
        for t in targets:
            h = g[f'hit_{t}']
            cov.append(dict(cell, target=t, n_valid=len(g), failed=failed.get(g.cell_id.iloc[0], 0),
                            coverage=h.mean(), coverage_mcse=h.std(ddof=1)/np.sqrt(len(h)),
                            mean_length=g[f'len_{t}'].mean() if f'len_{t}' in g else np.nan))
    # the arms on the bootstrap's own datasets (same seeds), so coverages share a denominator
    for cell_id, g in per[per.method == 'bootstrap_percentile'].groupby('cell_id', sort=False):
        cell = {k: g[k].iloc[0] for k in ('design', 'link', 'outcome', 'width', 'n')}
        for arm in ('native_frozen', 'fixed', 'both', 'both_full6'):
            rs = [by_key.get((cell_id, seed), {}).get(arm) for seed in g.seed]
            rs = [r for r in rs if r is not None]
            for t in targets:
                vals = [target_value(r, t) if not t.startswith('coord') else
                        (float(abs(r['est'][int(t[5:])]-TRUTH[int(t[5:])]) <= Z*r['se'][int(t[5:])]),
                         2*Z*r['se'][int(t[5:])]) for r in rs]
                vals = [v for v in vals if v is not None]
                if not vals:
                    continue
                h = np.array([v[0] for v in vals])
                cov.append(dict(cell, method=f'{arm}@boot_seeds', target=t, n_valid=len(vals), failed=0,
                                coverage=h.mean(), coverage_mcse=h.std(ddof=1)/np.sqrt(len(h)),
                                mean_length=np.mean([v[1] for v in vals])))
    paired = []
    for (cell_id, method), g in per.groupby(['cell_id', 'method'], sort=False):
        for arm in ('native_frozen', 'fixed', 'both', 'both_full6', 'auto'):
            pairs = [(r, by_key.get((cell_id, r['seed']), {}).get(arm)) for r in g.to_dict('records')]
            pairs = [(r, a) for r, a in pairs if a is not None]
            for t in TARGETS:
                vals = [(r[f'hit_{t}'], r[f'len_{t}'], target_value(a, t)) for r, a in pairs]
                vals = [v for v in vals if v[2] is not None]
                if not vals:
                    continue
                d = np.array([v[0]-v[2][0] for v in vals])
                paired.append(dict(cell_id=cell_id, method=method, arm=arm, target=t, n_paired=len(vals),
                                   length_ratio_boot_to_arm=float(np.mean([v[1] for v in vals])/np.mean([v[2][1] for v in vals])),
                                   coverage_diff_pp=100*d.mean(), coverage_diff_mcse_pp=100*d.std(ddof=1)/np.sqrt(len(d))))
    return pd.DataFrame(cov), pd.DataFrame(paired)


def plot_smalln(coverage, boot, out_path):
    """Coverage against n for native_frozen, both and both_full6 (seeds 0-499),
    and the bootstrap at n = 800 (seeds 0-199) with both on the same seeds (open square)
    (sigmoid: filled, solid; threshold: open, dashed)."""
    import matplotlib.pyplot as plt
    style()
    targets = ['gamma_block', 'beta_block', 'gamma_par', 'beta_sum']
    outcomes = [o for o in ('continuous', 'binary', 'cox') if o in set(coverage.outcome)]
    methods = ['native_frozen', 'both', 'both_full6']
    fig, axes = plt.subplots(len(targets), len(outcomes), figsize=(2.7*len(outcomes), 1.9*len(targets)), sharex=True,
                             sharey='row', squeeze=False)
    for i, t in enumerate(targets):
        for j, outcome in enumerate(outcomes):
            ax = axes[i, j]
            for k, method in enumerate(methods):
                for link, ls, face in (('sigmoid', '-', None), ('threshold', '--', 'none')):
                    m = coverage[(coverage.target == t) & (coverage.outcome == outcome) & (coverage.method == method)
                                 & (coverage.link == link)].sort_values('n')
                    if m.empty:
                        continue
                    ax.plot(np.log10(m.n.astype(float))+0.008*(k-1), m.coverage, ls=ls, marker='o', ms=3, lw=0.8,
                            color=COLORS[method], mfc=face,
                            label=f'{method}' if i == 0 and j == 0 and link == 'sigmoid' else None)
            for method, marker, color in (('bootstrap_percentile', 's', '#000000'), ('bootstrap_boot_wald', 'D', '#777777'),
                                          ('both@boot_seeds', 's', COLORS['both'])):
                m = boot[(boot.target == t) & (boot.outcome == outcome) & (boot.method == method)]
                if not m.empty:
                    shift = 0.035 if method.startswith('both') else 0.02
                    label = {'bootstrap_percentile': 'bootstrap percentile (seeds 0-199)',
                             'bootstrap_boot_wald': 'bootstrap Wald (seeds 0-199)',
                             'both@boot_seeds': 'both on seeds 0-199'}[method]
                    ax.errorbar(np.log10(m.n.astype(float))+shift, m.coverage, yerr=Z*m.coverage_mcse, fmt=marker, ms=3,
                                lw=0.7, color=color, mfc='none' if method.startswith('both') else color,
                                label=label if i == 0 and j == 0 else None)
            ax.axhline(0.95, **REF)
            n_ticks(ax, coverage.n)
            if i == 0:
                ax.set_title(outcome)
            if j == 0:
                ax.set_ylabel(f'coverage, {t}')
    fig.legend(loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------- report

def plot_exposures(coverage, out_path):
    """1'beta and beta-block coverage by x_dist and arm (Study X),
    one panel per outcome; n = 100,000 filled, n = 2,000 open; sigmoid left of threshold."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style()
    sub = coverage[coverage.x_dist.isin(X_DISTS)]
    if sub.empty:
        return
    arms = [m for m in ['native_frozen', 'fixed', 'input', 'both', 'both_dspline6', 'both_full6', 'auto']
            if m in set(sub.method)]
    outcomes = [o for o in ('continuous', 'binary', 'cox') if o in set(sub.outcome)]
    targets = ['beta_block', 'beta_sum']
    fig, axes = plt.subplots(len(targets), len(outcomes), figsize=(3.6*len(outcomes), 6.0), sharey='row',
                             squeeze=False)
    fig.patch.set_facecolor('#ffffff')
    width = 0.8/len(arms)
    for i, target in enumerate(targets):
        for j, outcome in enumerate(outcomes):
            ax = axes[i][j]
            for k, arm in enumerate(arms):
                for n, fill in ((100000, True), (2000, False)):
                    for li, link in enumerate(('sigmoid', 'threshold')):
                        g = sub[(sub.target == target) & (sub.outcome == outcome) & (sub.method == arm)
                                & (sub.n == n) & (sub.link == link)]
                        if g.empty:
                            continue
                        xs = [X_DISTS.index(x)+(k-(len(arms)-1)/2)*width+(li-0.5)*width*0.4 for x in g.x_dist]
                        ax.errorbar(xs, g.coverage, yerr=Z*g.coverage_mcse, fmt='o', ms=3, lw=0.6,
                                    color=COLORS[arm], mfc=COLORS[arm] if fill else 'none',
                                    label=arm if (i, j, n, li) == (0, 0, 100000, 0) else None)
            ax.axhline(0.95, **REF)
            ax.set_xticks(range(len(X_DISTS)))
            ax.set_xticklabels(X_DISTS)
            if i == 0:
                ax.set_title(outcome)
            if j == 0:
                ax.set_ylabel(f'coverage, {target}')
    fig.legend(loc='lower center', ncol=len(arms), bbox_to_anchor=(0.5, 0.0), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)


def markdown(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|'*len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt[c].format(v) if c in fmt and pd.notna(v) else ('' if pd.isna(v) else str(v)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def write_summary(out, run_id, validation, coverage, length, diag, selection, steps):
    lines = [f'# {rl.label(run_id)}: generated summary', '',
             'Machine-generated from records.jsonl and diagnostics.jsonl; see README.md for the plan.', '']
    lines += ['## Validation', '', '```', json.dumps({k: v for k, v in validation.items() if k in
                                                     ('complete', 'problems', 'code_versions', 'files')}, indent=1)[:3000],
              '```', '']
    for study, counts in validation.get('studies', {}).items():
        lines.append(f"- {study}: {json.dumps({k: v for k, v in counts.items() if k not in ('arms',)})}")
    lines.append('')
    for target in ('gamma_block', 'beta_block', 'gamma_par', 'gamma_perp', 'beta_sum'):
        sub = coverage[coverage.target == target]
        if sub.empty:
            continue
        wide = sub.pivot_table(index=CELL, columns='method', values='coverage').reset_index()
        methods = [m for m in ORDER if m in wide.columns]
        lines += [f'## Coverage: {target}', '', markdown(wide, CELL+methods, {m: '{:.3f}' for m in methods}), '']
    if not length.empty:
        sub = length[(length.design == 'independent') & length.method.isin(NEW)]
        wide = sub.pivot_table(index=['outcome', 'n'], columns=['method', 'target'], values='length_ratio_mean',
                               aggfunc='median')
        lines += ['## Interval-length ratio to both (independent cells; median over cells)', '',
                  wide.round(3).to_markdown() if hasattr(wide, 'to_markdown') else wide.round(3).to_string(), '']
    if not diag.empty:
        cols = ['study', 'design', 'outcome', 'n', 'pair', 'H_gamma_reject', 'H_tangent_reject',
                'vi_median_gamma_perp', 'vi_median_beta_sum']
        lines += ['## Diagnostics (rejection at 5%, median VI)', '',
                  markdown(diag.groupby(['study', 'design', 'outcome', 'n', 'pair'], as_index=False)[cols[5:]].mean(), cols,
                           {c: '{:.3f}' for c in cols[5:]}), '']
    if not selection.empty:
        cols = ['study', 'design', 'outcome', 'n', 'share_both', 'share_both_spline6', 'share_both_dspline6',
                'share_both_full6']
        lines += ['## auto selections', '', markdown(selection.groupby(cols[:4], as_index=False)[cols[4:]].mean(), cols,
                                                    {c: '{:.3f}' for c in cols[4:]}), '']
    if not steps.empty:
        cols = ['study', 'design', 'outcome', 'link', 'width', 'n', 'step_out_median', 'step_out_share_abs_gt2',
                'step_in_median', 'step_in_share_abs_gt2']
        lines += ['## Scale steps of both (Δ/SE)', '', markdown(steps[cols], cols, {c: '{:.2f}' for c in cols[6:]}), '']
    (out/'tables'/'summary.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--root', default=str(ROOT/'output'/'sandwich'/'link_update'))
    parser.add_argument('--out', default=None)
    parser.add_argument('--dependence-from', help="a run whose coverage.csv holds study B (proj_v1), for dependence.pdf")
    parser.add_argument('--bootstrap', help='a bootstrap run (link_bootstrap.py) paired with this run')
    args = parser.parse_args(argv)
    src = Path(args.root)/args.run_id
    out = rl.make_dirs(args.out if args.out else rl.results_dir(args.run_id))
    validation = json.loads((src/'validation.json').read_text())
    records = read_jsonl(src/'records.jsonl')
    rows = method_rows(records)
    coverage = coverage_table(rows)
    coverage.to_csv(out/'tables'/'coverage.csv', index=False, float_format='%.6g')
    length = length_table(rows)
    length.to_csv(out/'tables'/'length.csv', index=False, float_format='%.6g')
    median_se = contrast_median_se(rows)
    if args.bootstrap:
        boot, paired = bootstrap_tables(read_jsonl(Path(args.root)/args.bootstrap/'records.jsonl'), rows)
        boot.to_csv(out/'tables'/'bootstrap.csv', index=False, float_format='%.6g')
        paired.to_csv(out/'tables'/'bootstrap_paired.csv', index=False, float_format='%.6g')
        plot_smalln(coverage, boot, out/'figures'/'smalln.pdf')
    del rows
    diag = diagnostics_table(records)
    diag.to_csv(out/'tables'/'diagnostics.csv', index=False, float_format='%.6g')
    selection = selection_table(records)
    selection.to_csv(out/'tables'/'selection.csv', index=False, float_format='%.6g')
    steps, step_rows = scale_step_table(records)
    steps.to_csv(out/'tables'/'scale_steps.csv', index=False, float_format='%.6g')
    failure_table(records).to_csv(out/'tables'/'failures.csv', index=False)
    del records
    if (src/'diagnostics.jsonl').exists():
        decomposition_table(read_jsonl(src/'diagnostics.jsonl'), median_se).to_csv(
            out/'tables'/'decomposition.csv', index=False, float_format='%.6g')
    write_summary(out, args.run_id, validation, coverage, length, diag, selection, steps)
    plot_cost(length, out/'figures'/'cost.pdf')
    plot_dependence(coverage, out/'figures'/'dependence_B.pdf')
    if args.dependence_from:
        other = pd.read_csv(rl.results_dir(args.dependence_from)/'tables'/'coverage.csv')
        plot_dependence_all(pd.concat([coverage, other[other.study == 'B']], ignore_index=True), out/'figures'/'dependence.pdf')
    plot_scale_steps(steps, out/'figures'/'scale_steps.pdf')
    if coverage.x_dist.isin(X_DISTS).any():
        plot_exposures(coverage, out/'figures'/'exposures.pdf')
    print('wrote', sorted(p.name for p in out.iterdir()))


if __name__ == '__main__':
    main()
