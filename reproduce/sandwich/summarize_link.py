"""Tables, paired comparisons and figures of the link-update experiment.

    python reproduce/sandwich/summarize_link.py --run-id main_v1 [--root output/sandwich/link_update]

Reads <root>/<run_id>/{manifest.json, validation.json, records.jsonl,
diagnostics.jsonl} (written by link_experiment.py validate) and writes, under
results/sandwich/link_update/<run_id>/:

    coordinate.csv, block.csv, contrasts.csv     estimates, precision and coverage
    paired.csv, substitutions.csv                matched changes with Monte-Carlo SEs; estimate-only / SE-only checks
    decomposition.csv, stability.csv, failures.csv
    coverage.pdf, sensitivity.pdf, contrasts.pdf
    summary.md                                   generated tables (README.md is written by hand)

Coverage uses two-sided pointwise Wald intervals (z = 1.959964). The MCSE of a
block coverage is SD(H_r)/sqrt(N), H_r the mean hit of dataset r over the
block's coordinates; a paired gain uses d_r = H_r,m - H_r,base on the datasets
where both methods succeeded. Substitutions that use the empirical SD or the
mean bias are diagnostics, not estimators.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import link_design as ld  # noqa: E402

Z = 1.959964
TRUTH = ld.truth_vector()
P, Q = len(ld.BETA0), len(ld.GAMMA0)
COORDS = [f'beta{i+1}' for i in range(P)]+[f'gamma{i+1}' for i in range(Q)]
BLOCKS = {'beta': list(range(P)), 'gamma': list(range(P, P+Q))}
CELL = ['study', 'design', 'link', 'outcome', 'width', 'n']
ORDER = ['native_frozen', 'fixed', 'output', 'input', 'both', 'both_shape']
# House style of reproduce/plot_inference.py; Okabe-Ito colours.
RC = {'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 10,
      'axes.titlesize': 11, 'axes.labelsize': 10.5, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
      'legend.fontsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
      'axes.linewidth': 0.8, 'axes.edgecolor': '#444444', 'xtick.color': '#444444', 'ytick.color': '#444444',
      'figure.dpi': 110, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42}
plt.rcParams.update(RC)
COLORS = {'native_frozen': '#000000', 'fixed': '#56B4E9', 'output': '#D55E00', 'input': '#009E73',
          'both': '#CC79A7', 'both_shape': '#E69F00'}
MARKERS = {'native_frozen': 'o', 'fixed': 's', 'output': 'D', 'input': '^', 'both': 'v', 'both_shape': 'P'}
LABELS = {'native_frozen': 'native frozen sandwich', 'fixed': 'scoring step, link fixed',
          'output': r'+ output scale $\hat g(u)$', 'input': r"+ input scale $u\,\hat g'(u)$",
          'both': '+ both scales', 'both_shape': '+ both scales + true shape (control)'}
PANEL = {'continuous': 'Continuous', 'binary': 'Binary', 'cox': 'Cox', 'sigmoid': 'sigmoid $g$', 'threshold': 'threshold $g$',
         'linear_dep': 'linear dependence', 'even_dep': 'even dependence'}
CONTRAST_LABEL = {'gamma_par': r'$\gamma_\parallel$ (along $\gamma_0$)', 'gamma_perp': r'$\gamma_\perp$',
                  'beta_sum': r'index sum $\mathbf{1}^\top\beta$'}
REF_LINE = dict(color='#333333', lw=1.0, ls=(0, (4, 2.5)), zorder=0)
COMPARISONS = [   # (target, method, baseline)
    ('gamma', 'output', 'native_frozen'), ('gamma', 'output', 'fixed'), ('gamma', 'both', 'native_frozen'),
    ('gamma', 'input', 'native_frozen'), ('gamma', 'both_shape', 'both'),
    ('beta', 'both', 'fixed'), ('beta', 'input', 'fixed'), ('beta', 'output', 'fixed'),
    ('beta', 'both', 'native_frozen'), ('beta', 'input', 'native_frozen'),
    ('beta_sum', 'both', 'fixed'), ('beta_sum', 'input', 'fixed'), ('beta_sum', 'output', 'fixed'),
    ('gamma_par', 'output', 'fixed'), ('gamma_perp', 'output', 'fixed'), ('gamma_perp', 'both', 'fixed'),
    ('gamma_perp', 'both_shape', 'both'),
]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def method_rows(records):
    """One row per (dataset, method) with estimates, SEs and the covariance when available."""
    rows = []
    for rec in records:
        base = {k: rec[k] for k in CELL+['task', 'cell_id', 'seed']}
        if rec.get('fit_status') != 'ok':
            continue
        native = rec.get('native') or {}
        if native.get('status') == 'ok':
            rows.append(dict(base, method='native_frozen', status='ok', est=np.r_[native['beta'], native['gamma']],
                             se=np.asarray(native['se'], dtype=float), cov=None))
        for name, arm in (rec.get('arms') or {}).items():
            if arm.get('status') in ('ok', 'reduced_rank'):
                rows.append(dict(base, method=name, status=arm['status'], est=np.r_[arm['beta'], arm['gamma']],
                                 se=np.asarray(arm['se'], dtype=float), cov=np.asarray(arm['cov'], dtype=float),
                                 alpha=arm.get('alpha'), tau=arm.get('tau'), step=arm.get('step_se_max'),
                                 large_step=arm.get('large_step'), sign_flag=arm.get('sign_flag')))
    return rows


def group(rows, keys):
    out = {}
    for row in rows:
        out.setdefault(tuple(row[k] for k in keys), []).append(row)
    return out


def hits_matrix(rows):
    E = np.vstack([r['est'] for r in rows])
    S = np.vstack([r['se'] for r in rows])
    return E, S, np.abs(E-TRUTH) <= Z*S


def coordinate_table(rows):
    out = []
    for key, items in sorted(group(rows, CELL+['method']).items()):
        E, S, H = hits_matrix(items)
        cell = dict(zip(CELL+['method'], key))
        sd = E.std(axis=0, ddof=1) if len(items) > 1 else np.full(P+Q, np.nan)
        med = np.median(S, axis=0)
        for j, name in enumerate(COORDS):
            out.append(dict(cell, coordinate=name, truth=TRUTH[j], mean=E[:, j].mean(), bias=E[:, j].mean()-TRUTH[j],
                            sd=sd[j], median_se=med[j], se_sd=med[j]/sd[j], rmse=np.sqrt(np.mean((E[:, j]-TRUTH[j])**2)),
                            coverage=H[:, j].mean(), mean_length=np.mean(2*Z*S[:, j]), n_valid=len(items)))
        for block, idx in BLOCKS.items():
            Hr = H[:, idx].mean(axis=1)
            out.append(dict(cell, coordinate=f'{block}_block', truth=np.nan, mean=np.nan,
                            bias=np.mean(np.abs(E[:, idx].mean(axis=0)-TRUTH[idx])), sd=np.mean(sd[idx]),
                            median_se=np.mean(med[idx]), se_sd=np.mean(med[idx]/sd[idx]),
                            rmse=np.mean(np.sqrt(np.mean((E[:, idx]-TRUTH[idx])**2, axis=0))),
                            coverage=Hr.mean(), coverage_mcse=Hr.std(ddof=1)/np.sqrt(len(Hr)) if len(Hr) > 1 else np.nan,
                            mean_length=np.mean(2*Z*S[:, idx]), n_valid=len(items)))
    return pd.DataFrame(out)


def contrast_values(row, name):
    c, truth = ld.CONTRASTS[name]
    if row['cov'] is None:
        return None
    return float(c @ row['est']), float(np.sqrt(max(c @ row['cov'] @ c, 0.))), truth


def contrast_table(rows):
    out = []
    for key, items in sorted(group(rows, CELL+['method']).items()):
        cell = dict(zip(CELL+['method'], key))
        for name in ld.CONTRASTS:
            vals = [contrast_values(r, name) for r in items]
            vals = [v for v in vals if v is not None]
            if not vals:
                out.append(dict(cell, contrast=name, status='unavailable (no joint covariance)'))
                continue
            est, se, truth = np.array([v[0] for v in vals]), np.array([v[1] for v in vals]), vals[0][2]
            hit = np.abs(est-truth) <= Z*se
            sd = est.std(ddof=1) if len(est) > 1 else np.nan
            out.append(dict(cell, contrast=name, status='ok', truth=truth, mean=est.mean(), bias=est.mean()-truth, sd=sd,
                            median_se=np.median(se), se_sd=np.median(se)/sd, coverage=hit.mean(),
                            coverage_mcse=hit.std(ddof=1)/np.sqrt(len(hit)) if len(hit) > 1 else np.nan,
                            mean_length=np.mean(2*Z*se), n_valid=len(est)))
    return pd.DataFrame(out)


def target_hits(row, target):
    """Per-dataset hit (mean over a block, or one contrast) and interval length."""
    if target in BLOCKS:
        idx = BLOCKS[target]
        hit = np.abs(row['est'][idx]-TRUTH[idx]) <= Z*row['se'][idx]
        return hit.mean(), np.mean(2*Z*row['se'][idx])
    vals = contrast_values(row, target)
    if vals is None:
        return None
    return float(abs(vals[0]-vals[2]) <= Z*vals[1]), 2*Z*vals[1]


def paired_table(rows):
    by_cell = group(rows, CELL)
    out = []
    for key, items in sorted(by_cell.items()):
        cell = dict(zip(CELL, key))
        per = {m: {r['seed']: r for r in g} for (m,), g in group(items, ['method']).items()}
        for target, method, base in COMPARISONS:
            if method not in per or base not in per:
                continue
            shared = sorted(set(per[method]) & set(per[base]))
            pairs = [(target_hits(per[method][s], target), target_hits(per[base][s], target)) for s in shared]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            if not pairs:
                continue
            hm, hb = np.array([a[0] for a, _ in pairs]), np.array([b[0] for _, b in pairs])
            lm, lb = np.array([a[1] for a, _ in pairs]), np.array([b[1] for _, b in pairs])
            d = hm-hb
            out.append(dict(cell, target=target, method=method, baseline=base, n_paired=len(d),
                            coverage_method=hm.mean(), coverage_baseline=hb.mean(), gain_pp=100*d.mean(),
                            gain_mcse_pp=100*d.std(ddof=1)/np.sqrt(len(d)) if len(d) > 1 else np.nan,
                            length_ratio=np.mean(lm)/np.mean(lb)))
    return pd.DataFrame(out)


def substitution_table(rows):
    """gamma block: estimate-only and SE-only swaps between output and native_frozen,
    and the bias-removed and empirical-SD substitutions (diagnostics only)."""
    out = []
    idx = BLOCKS['gamma']
    for key, items in sorted(group(rows, CELL).items()):
        cell = dict(zip(CELL, key))
        per = {m: {r['seed']: r for r in g} for (m,), g in group(items, ['method']).items()}
        for method in [m for m in ('output', 'both', 'fixed') if m in per]:
            if 'native_frozen' not in per:
                continue
            shared = sorted(set(per[method]) & set(per['native_frozen']))
            if len(shared) < 2:
                continue
            En = np.vstack([per['native_frozen'][s]['est'][idx] for s in shared])
            Sn = np.vstack([per['native_frozen'][s]['se'][idx] for s in shared])
            Em = np.vstack([per[method][s]['est'][idx] for s in shared])
            Sm = np.vstack([per[method][s]['se'][idx] for s in shared])
            t = TRUTH[idx]
            cov = lambda E, S: float((np.abs(E-t) <= Z*S).mean())
            debias = lambda E: E-(E.mean(axis=0)-t)
            emp = lambda E: np.broadcast_to(E.std(axis=0, ddof=1), E.shape)
            out.append(dict(cell, method=method, n_paired=len(shared),
                            native=cov(En, Sn), estimate_only=cov(Em, Sn), se_only=cov(En, Sm), both_updated=cov(Em, Sm),
                            native_bias_removed=cov(debias(En), Sn), method_bias_removed=cov(debias(Em), Sm),
                            native_empirical_sd=cov(En, emp(En)), method_empirical_sd=cov(Em, emp(Em)),
                            se_ratio_method_native=float(np.median(Sm/Sn))))
    return pd.DataFrame(out)


def decomposition_tables(diags, rows):
    se_lookup = {(r['study'], r['task'], r['seed'], r['method']): r['se'] for r in rows}
    out, scale_out = [], []
    for key, items in sorted(group(diags, CELL).items()):
        cell = dict(zip(CELL, key))
        items = [d for d in items if d.get('status') == 'ok']
        if not items:
            continue
        for arm in ORDER:
            sel = [d for d in items if d['arms'].get(arm, {}).get('status') in ('ok', 'reduced_rank')
                   and 'error' in d['arms'][arm]]
            if len(sel) < 2:
                continue
            O = np.array([d['arms'][arm]['O'] for d in sel])
            L = np.array([d['arms'][arm]['L'] for d in sel])
            err = np.array([d['arms'][arm]['error'] for d in sel])
            rem = np.array([d['arms'][arm]['remainder'] for d in sel])
            se = np.array([se_lookup[(d['study'], d['task'], d['seed'], arm)] for d in sel])
            med = np.median(se, axis=0)
            for j, name in enumerate(COORDS):
                c = np.cov(O[:, j], L[:, j])
                out.append(dict(cell, method=arm, coordinate=name, n_datasets=len(sel), sd_O=O[:, j].std(ddof=1),
                                sd_L=L[:, j].std(ddof=1), sd_O_plus_L=(O[:, j]+L[:, j]).std(ddof=1),
                                sd_actual=err[:, j].std(ddof=1), cov_O_L=c[0, 1],
                                corr_O_L=c[0, 1]/np.sqrt(c[0, 0]*c[1, 1]) if c[0, 0]*c[1, 1] > 0 else np.nan,
                                rms_remainder_se=np.sqrt(np.mean(rem[:, j]**2))/med[j],
                                sd_L_over_se=L[:, j].std(ddof=1)/med[j], median_se=med[j]))
        # scale fractions on the datasets where the fixed arm and every other arm succeeded
        fixed = [d for d in items if d['arms'].get('fixed', {}).get('status') in ('ok', 'reduced_rank')]
        if fixed:
            g = BLOCKS['gamma']
            Lf = np.array([np.asarray(d['arms']['fixed']['L'])[g] for d in fixed])
            Lv = np.array([np.asarray(d['arms']['fixed']['L_v0'])[g] for d in fixed])
            a = np.array([d['scale']['a_h'] for d in fixed])
            ac = np.array([d['scale']['a_h_centered'] for d in fixed])
            denom = np.sum(Lf**2)
            row = dict(cell, n_datasets=len(fixed),
                       raw_scale_share=sum(d['scale']['scale_sq'] for d in fixed)/sum(d['scale']['h_sq'] for d in fixed),
                       centered_scale_share=sum(d['scale']['scale_sq_centered'] for d in fixed)
                       / sum(d['scale']['h_sq_centered'] for d in fixed),
                       frozen_shift_reproduced_by_scale=1-np.sum((Lf-a[:, None]*Lv)**2)/denom if denom > 0 else np.nan,
                       # with the centred projection coefficient: the Cox version (an additive constant in h is not identified)
                       frozen_shift_reproduced_by_scale_centered=1-np.sum((Lf-ac[:, None]*Lv)**2)/denom if denom > 0 else np.nan,
                       h_rms_median=float(np.median([d['scale']['h_rms'] for d in fixed])))
            for arm in ORDER[2:]:
                both_ok = [d for d in fixed if d['arms'].get(arm, {}).get('status') in ('ok', 'reduced_rank')]
                if both_ok:
                    num = np.sum([np.asarray(d['arms'][arm]['L'])[g]**2 for d in both_ok])
                    den = np.sum([np.asarray(d['arms']['fixed']['L'])[g]**2 for d in both_ok])
                    row[f'shift_reduction_{arm}'] = 1-num/den if den > 0 else np.nan
            scale_out.append(row)
    return pd.DataFrame(out), pd.DataFrame(scale_out)


def stability_table(diags):
    out = []
    for d in diags:
        for arm, s in (d.get('stability') or {}).items():
            out.append(dict({k: d[k] for k in CELL+['seed']}, method=arm, **s))
    return pd.DataFrame(out)


def failure_table(manifest, records, rows):
    out = []
    recs = group(records, ['study', 'task'])
    for study, config in manifest['studies'].items():
        start, stop = config['seeds']
        for cell in config['cells']:
            items = recs.get((study, cell['task']), [])
            attempted = stop-start
            fit_ok = sum(r.get('fit_status') == 'ok' for r in items)
            fit_failed = sum(r.get('fit_status') == 'failed' for r in items)
            base = dict(study=study, design=cell['design'], link=cell['link'], outcome=cell['outcome'],
                        width=cell['width'], n=cell['n'], cell_id=cell['cell_id'])
            for method in ['native_frozen']+config['methods']:
                ok = [r for r in rows if r['study'] == study and r['task'] == cell['task'] and r['method'] == method]
                reduced = sum(r['status'] == 'reduced_rank' for r in ok)
                reasons = {}
                for rec in items:
                    if method == 'native_frozen':
                        nat = rec.get('native') or {}
                        if rec.get('fit_status') == 'ok' and nat.get('status') != 'ok':
                            reasons[nat.get('error', 'missing')] = reasons.get(nat.get('error', 'missing'), 0)+1
                    else:
                        arm = (rec.get('arms') or {}).get(method)
                        if rec.get('fit_status') == 'ok' and (arm is None or arm.get('status') == 'failed'):
                            why = (arm or {}).get('reason') or rec.get('scores_error') or 'missing'
                            reasons[why] = reasons.get(why, 0)+1
                hits = sum(np.mean(np.abs(r['est'][BLOCKS['gamma']]-TRUTH[BLOCKS['gamma']]) <= Z*r['se'][BLOCKS['gamma']])
                           for r in ok)
                missing = attempted-len(ok)
                out.append(dict(base, method=method, attempted=attempted, fit_ok=fit_ok, fit_failed=fit_failed,
                                valid=len(ok), reduced_rank=reduced, failed_or_missing=missing,
                                large_step=sum(bool(r.get('large_step')) for r in ok),
                                sign_flag=sum(bool(r.get('sign_flag')) for r in ok),
                                gamma_coverage_lower=hits/attempted, gamma_coverage_upper=(hits+missing)/attempted,
                                reasons=json.dumps(reasons) if reasons else ''))
    return pd.DataFrame(out)


def n_axis(ax, values):
    ax.set_xscale('log')
    ax.set_xticks(values)
    ax.set_xticklabels([f'{v:,}' for v in values])
    ax.minorticks_off()
    ax.set_xlim(min(values)/1.6, max(values)*1.6)


def series(ax, x, y, err, method, k, count, spread=0.07):
    """One method's points, dodged in log x so that coinciding methods stay visible."""
    shift = np.exp(spread*(k-(count-1)/2))
    ax.errorbar(np.asarray(x)*shift, y, yerr=err, marker=MARKERS[method], ms=5, lw=1.2, elinewidth=1.0,
                capsize=0, color=COLORS[method], mfc='white' if method == 'fixed' else COLORS[method],
                label=LABELS[method])


def bottom_legend(fig, axes, ncol=3):
    handles, labels = {}, []
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in handles:
                handles[l] = h
                labels.append(l)
    fig.legend([handles[l] for l in labels], labels, loc='lower center', ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.6)


def panels_of(study, sub):
    second = 'link' if study == 'A' else 'design'
    order = ['sigmoid', 'threshold'] if study == 'A' else ['linear_dep', 'even_dep']
    return second, [(o, g) for o in ('binary', 'cox') for g in order if ((sub.outcome == o) & (sub[second] == g)).any()]


def plot_coverage(block, out_path):
    """Per study: gamma (top) and beta (bottom) block coverage against n."""
    with PdfPages(out_path) as pdf:
        for study in ('A', 'B'):
            sub = block[block.study == study]
            if sub.empty:
                continue
            second, panels = panels_of(study, sub)
            fig, axes = plt.subplots(2, len(panels), figsize=(3.3*len(panels), 6.4), squeeze=False)
            for row, target in enumerate(('gamma_block', 'beta_block')):
                for ax, (outcome, g) in zip(axes[row], panels):
                    part = sub[(sub.coordinate == target) & (sub.outcome == outcome) & (sub[second] == g)]
                    methods = [m for m in ORDER if m in set(part.method)]
                    for k, method in enumerate(methods):
                        m = part[part.method == method].sort_values('n')
                        series(ax, m.n, m.coverage, Z*m.coverage_mcse, method, k, len(methods))
                    ax.axhline(0.95, **REF_LINE)
                    n_axis(ax, sorted(part.n.unique()))
                    if row == 0:
                        ax.set_title(f'{PANEL[outcome]}, {PANEL[g]}')
                    else:
                        ax.set_xlabel('sample size $n$')
                lo = min(a.get_ylim()[0] for a in axes[row])
                hi = max(a.get_ylim()[1] for a in axes[row])
                for a in axes[row]:
                    a.set_ylim(lo, hi)
                symbol = r'$\gamma$' if row == 0 else r'$\beta$'
                axes[row][0].set_ylabel(symbol+' coverage\n(mean over coordinates)')
            width = sub.width.iloc[0]
            fig.suptitle(f'Study {study} (width {width}): coverage of 95% Wald intervals, 200 datasets per point, '
                         '$\\pm$1.96 Monte-Carlo SE', fontsize=11)
            bottom_legend(fig, axes)
            fig.tight_layout(rect=(0, 0.07, 1, 0.96))
            pdf.savefig(fig)
            plt.close(fig)


def plot_sensitivity(decomp, out_path):
    """SD of the first-order link term in units of each method's median SE (gamma).
    `fixed` has the native design by construction and is left out."""
    with PdfPages(out_path) as pdf:
        for study in ('A', 'B'):
            sub = decomp[(decomp.study == study) & decomp.coordinate.isin(['gamma1', 'gamma2', 'gamma3'])]
            if sub.empty:
                continue
            sub = sub.groupby(CELL+['method'], as_index=False)[['sd_L_over_se', 'sd_O_plus_L', 'sd_actual']].mean()
            second, panels = panels_of(study, sub)
            fig, axes = plt.subplots(1, len(panels), figsize=(3.3*len(panels), 3.6), sharey=True, squeeze=False)
            for ax, (outcome, g) in zip(axes[0], panels):
                part = sub[(sub.outcome == outcome) & (sub[second] == g)]
                methods = [m for m in ORDER if m in set(part.method) and m != 'fixed']
                for method in methods:
                    m = part[part.method == method].sort_values('n')
                    ax.plot(m.n, m.sd_L_over_se, marker=MARKERS[method], ms=5, lw=1.2, color=COLORS[method],
                            label=LABELS[method])
                ax.axhline(0, color='#999999', lw=0.6)
                n_axis(ax, sorted(part.n.unique()))
                ax.set_title(f'{PANEL[outcome]}, {PANEL[g]}')
                ax.set_xlabel('sample size $n$')
            axes[0][0].set_ylabel('SD(link term $L$) / median SE\n($\\gamma$, mean over coordinates)')
            fig.suptitle(f'Study {study}: spread of the first-order link term, in units of the reported SE', fontsize=11)
            bottom_legend(fig, axes)
            fig.tight_layout(rect=(0, 0.13, 1, 0.94))
            pdf.savefig(fig)
            plt.close(fig)


def plot_contrasts(contr, out_path):
    ok = contr[contr.status == 'ok'] if 'status' in contr else contr
    with PdfPages(out_path) as pdf:
        for study in ('A', 'B'):
            sub = ok[ok.study == study]
            if sub.empty:
                continue
            second = 'link' if study == 'A' else 'design'
            rank = {g: i for i, g in enumerate(('sigmoid', 'threshold', 'linear_dep', 'even_dep'))}
            keys = sorted(sub.drop_duplicates(['outcome', second, 'n'])[['outcome', second, 'n']].values.tolist(),
                          key=lambda k: (k[0], rank[k[1]], k[2]))
            fig, axes = plt.subplots(1, 3, figsize=(12, 0.36*len(keys)+2.0), sharey=True)
            for ax, name in zip(axes, ld.CONTRASTS):
                part = sub[sub.contrast == name]
                methods = [m for m in ORDER if m in set(part.method)]
                for k, method in enumerate(methods):
                    m = part[part.method == method]
                    ypos = [keys.index([r.outcome, r[second], r.n])+0.14*(k-(len(methods)-1)/2) for _, r in m.iterrows()]
                    ax.errorbar(m.coverage, ypos, xerr=Z*m.coverage_mcse, fmt=MARKERS[method], ms=4, elinewidth=1.0,
                                color=COLORS[method], mfc='white' if method == 'fixed' else COLORS[method],
                                label=LABELS[method])
                ax.axvline(0.95, **REF_LINE)
                for y in range(1, len(keys)):
                    if keys[y][:2] != keys[y-1][:2]:
                        ax.axhline(y-0.5, color='#dddddd', lw=0.6, zorder=0)
                ax.set_title(CONTRAST_LABEL[name])
                ax.set_xlabel('coverage of the 95% interval')
            axes[0].set_yticks(range(len(keys)))
            axes[0].set_yticklabels([f'{PANEL[o]}, {PANEL[g]}, n = {n:,}' for o, g, n in keys])
            axes[0].invert_yaxis()
            fig.suptitle(f'Study {study}: contrasts from the joint covariance of each scoring arm '
                         '($\\pm$1.96 Monte-Carlo SE)', fontsize=11)
            bottom_legend(fig, axes, ncol=5 if study == 'B' else 4)
            fig.tight_layout(rect=(0, 0.5/(0.36*len(keys)+2.0), 1, 0.95))
            pdf.savefig(fig)
            plt.close(fig)


def markdown(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ['| '+' | '.join(cols)+' |', '|'+'---|'*len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append('' if np.isnan(v) else (fmt.get(c, '{:.3f}').format(v)))
            else:
                cells.append(str(v))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def write_readme(out, run_id, manifest, validation, block, paired, subs, scale, failures, stability):
    lines = [f'# Link-update experiment: run `{run_id}`', '',
             'Generated by `reproduce/sandwich/summarize_link.py` from the machine-readable outputs in this directory. '
             'Every number below comes from fresh AdamW + frozen-correction fits of this run (not the historical '
             'archive, unless a column says so), scored from the saved pilots.', '']
    lines += ['## What ran', '']
    for study, config in manifest['studies'].items():
        counts = (validation.get('studies') or {}).get(study, {})
        lines.append(f"- Study {study}: {config['label']}. {len(config['cells'])} cells, seeds "
                     f"[{config['seeds'][0]}, {config['seeds'][1]}), methods {', '.join(config['methods'])}. "
                     f"Fits ok {counts.get('fit_ok')}/{counts.get('expected')}, failed {counts.get('fit_failed')}, "
                     f"missing {counts.get('missing_pilot')}.")
        if 'archive_comparison' in counts:
            a = counts['archive_comparison']
            lines.append(f"  Native rows against the historical archive (same seeds and settings): "
                         f"{a['identical_gamma_and_epochs']}/{a['compared']} identical in gamma (1e-6) and epochs, "
                         f"max |gamma diff| {a['max_gamma_diff']:.2g}.")
    sw = manifest.get('software', {})
    lines += [f"- Engine `core/src/neuralplsi.cpp` sha256 `{manifest['common']['engine_sha256'][:16]}…`; "
              f"Python {sw.get('python')}, NumPy {sw.get('numpy')} ({(sw.get('blas') or {}).get('name')}), "
              f"SciPy {sw.get('scipy')}, host {sw.get('host')}.",
              f"- Validation complete: {validation.get('complete')}; problems: {len(validation.get('problems', []))}.", '']
    g = block[block.coordinate == 'gamma_block']
    if not g.empty:
        lines += ['## Primary endpoint: gamma coverage (mean of the three marginal coverages)', '']
        piv = g.pivot_table(index=['study', 'design', 'outcome', 'link', 'n'], columns='method', values='coverage').reset_index()
        cols = ['study', 'design', 'outcome', 'link', 'n']+[m for m in ORDER if m in piv.columns]
        lines += [markdown(piv, cols), '']
    if not paired.empty:
        lines += ['## Paired gains (percentage points, ± Monte-Carlo SE, shared datasets)', '']
        pr = paired[paired.target.isin(['gamma', 'beta', 'beta_sum', 'gamma_perp'])].copy()
        pr['gain'] = pr.apply(lambda r: f"{r.gain_pp:+.2f} ± {r.gain_mcse_pp:.2f}", axis=1)
        lines += [markdown(pr, ['study', 'design', 'outcome', 'link', 'n', 'target', 'method', 'baseline', 'n_paired',
                                'coverage_baseline', 'coverage_method', 'gain', 'length_ratio']), '']
    if not subs.empty:
        lines += ['## Estimate-only and SE-only substitutions (gamma block, diagnostics)', '',
                  '`estimate_only`: the method\'s estimate with the native SE; `se_only`: the native estimate with the '
                  'method\'s SE. The bias-removed and empirical-SD columns use quantities unavailable in an application.', '']
        lines += [markdown(subs, ['study', 'design', 'outcome', 'link', 'n', 'method', 'native', 'estimate_only', 'se_only',
                                  'both_updated', 'native_bias_removed', 'native_empirical_sd', 'method_empirical_sd',
                                  'se_ratio_method_native']), '']
    if not scale.empty:
        lines += ['## How much of the link error is scale (at truth)', '']
        cols = ['study', 'design', 'outcome', 'link', 'n', 'raw_scale_share', 'centered_scale_share',
                'frozen_shift_reproduced_by_scale', 'frozen_shift_reproduced_by_scale_centered']+[c for c in scale.columns if c.startswith('shift_reduction')]
        lines += [markdown(scale, cols), '']
    if not failures.empty:
        f = failures[(failures.failed_or_missing > 0) | (failures.reduced_rank > 0) | (failures.large_step > 0)]
        lines += ['## Failures, reduced rank and flags', '']
        lines += [markdown(f, ['study', 'cell_id', 'method', 'attempted', 'valid', 'reduced_rank', 'failed_or_missing',
                               'large_step', 'sign_flag', 'reasons']) if not f.empty else 'None.', '']
    if not stability.empty:
        warn = int(stability['warning'].fillna(False).astype(bool).sum()) if 'warning' in stability else 0
        lines += ['## Grid stability (4,001 vs 8,001 points, seeds 0, 1, 30)', '',
                  f"Max estimate drift {stability['max_drift_se'].max():.2g} SE, max relative SE change "
                  f"{stability['max_relative_se_change'].max():.2g}, hit changes {int(stability['hit_changes'].sum())}, "
                  f"numerical warnings {warn} of {len(stability)}.", '']
    lines += ['## Files', '', 'coordinate.csv, block.csv (the block rows of coordinate.csv), contrasts.csv, paired.csv, '
              'substitutions.csv, decomposition.csv, scale.csv, stability.csv, failures.csv; coverage.pdf, '
              'sensitivity.pdf, contrasts.pdf; manifest.json and validation.json as written by the run.', '']
    (out/'summary.md').write_text('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--root', default=str(ROOT/'output'/'sandwich'/'link_update'))
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    run_dir = Path(args.root)/args.run_id
    out = Path(args.out) if args.out else ROOT/'results'/'sandwich'/'link_update'/args.run_id
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run_dir/'manifest.json').read_text())
    validation = json.loads((run_dir/'validation.json').read_text())
    records = read_jsonl(run_dir/'records.jsonl')
    diags = read_jsonl(run_dir/'diagnostics.jsonl')
    rows = method_rows(records)
    coordinate = coordinate_table(rows)
    block = coordinate[coordinate.coordinate.str.endswith('_block')]
    contr = contrast_table(rows)
    paired = paired_table(rows)
    subs = substitution_table(rows)
    decomp, scale = decomposition_tables(diags, rows)
    stability = stability_table(diags)
    failures = failure_table(manifest, records, rows)
    for name, df in (('coordinate', coordinate), ('block', block), ('contrasts', contr), ('paired', paired),
                     ('substitutions', subs), ('decomposition', decomp), ('scale', scale), ('stability', stability),
                     ('failures', failures)):
        df.to_csv(out/f'{name}.csv', index=False, float_format='%.6g')
    if block.study.isin(['A', 'B']).any():   # the note's studies; plot_grid.py draws G and F
        plot_coverage(block, out/'coverage.pdf')
        if not decomp.empty:
            plot_sensitivity(decomp, out/'sensitivity.pdf')
        if not contr.empty:
            plot_contrasts(contr, out/'contrasts.pdf')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=1))
    (out/'validation.json').write_text(json.dumps(validation, indent=1))
    write_readme(out, args.run_id, manifest, validation, block, paired, subs, scale, failures, stability)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
