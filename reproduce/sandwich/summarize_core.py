"""Tables of core_v1 (Study U) with its checks fullbatch_v1 and bootgrid_v1, with exact Monte
Carlo SEs (core_v1 plan, "Summaries and exact Monte Carlo SEs").

    python reproduce/sandwich/summarize_core.py [--run-id safeguard_v1 ...] [--fullbatch fullbatch_v1 ...]
                                                [--bootstrap bootgrid_v1 safeguard_boot_v1 ...] [--figures-only]

The defaults give the main tables: safeguard_v1 (core_v1 with every fit that fails the frozen
correction's test re-refined: link_safeguard.py), and bootgrid_v1 with the cells
rerun by safeguard_boot_v1 in place of its own. --run-id core_v1 --bootstrap bootgrid_v1 gives the
tables as they were before the safeguard.

Reads output/sandwich/link_update/<run>/records.jsonl (and core_v1's diagnostics.jsonl), written
by the validators, and writes to results/sandwich/link_update/main/ (tables/ and figures/):

    coverage.csv       per cell, arm and target: coverage and MCSE over all R datasets of the cell
                       (a dataset whose arm failed counts as not covered: decision 4)
    length.csv         mean interval length and the ratio to `both` (paired datasets), with MCSEs
    estimation.csv     bias and RMSE (datasets where the arm succeeded), and the link RMSE of each
                       fit route (arm adamw_pilot for the AdamW pilots, lbfgs_full and plsi)
    sesd.csv           mean SE / SD of the estimates, with MCSE
    diagnostics.csv    VI and Hausman rejection rates per pair (as summarize_proj.py), and the
                       full-batch route's Newton steps, Hessian eigenvalues and rotation check
    selection.csv      auto's choices
    failures.csv       arm status counts, reasons and rank-policy drops per cell, fit failures and
                       data edge cases, and the full-batch failures
    decomposition.csv  the link-induced spread of each arm's error (truth decomposition)
    bootstrap.csv, bootstrap_paired.csv
                       the bootstrap's coverage and length, and its paired comparison with the arms
    summary.md         the main tables (fixed = Naive, both = Scale, both_full6 = Spline)
    figures/: coverage_independent, coverage_dependence_gamma_perp and coverage_dependence_gamma_par,
                       as .pdf and .png (from coverage.csv and bootstrap.csv); the rest in tables/

Every summary is a mean over datasets of a per-dataset value psi, with MCSE = SD(psi)/sqrt(R)
(SD with ddof = 1, R the number of datasets the summary uses):

    coverage   1{covered}
    bias       e = estimate - truth
    RMSE       (e^2 - MSE)/(2 RMSE)
    SE/SD      (SE - m)/s - (m/s) {(estimate - mean estimate)^2 - s^2}/(2 s^2),  m the mean SE, s the SD
    link RMSE  (d - mean d)/(2 RMSE),  d the mean of (ghat - g0)^2 over the evaluation grid
    ratio      (L - m_L)/m_b - (m_L/m_b^2)(L_both - m_b)

Block values (beta_block, gamma_block) average a coordinate summary over the block, and their
psi is the average of the coordinates' psi within a dataset. Records are streamed one cell at a
time; every cell must hold exactly the seeds of its run's manifest.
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
import summarize_proj as sp  # noqa: E402

Z = 1.959964
TRUTH = ld.truth_vector()
P, Q = len(ld.BETA0), len(ld.GAMMA0)
CONTRAST_NAMES = list(ld.CONTRASTS)
CONTRAST_TRUTH = np.array([ld.CONTRASTS[k][1] for k in CONTRAST_NAMES])
CELL = ['design', 'link', 'outcome', 'width', 'n']
COORDS = [f'beta{j+1}' for j in range(P)]+[f'gamma{j+1}' for j in range(Q)]
TARGETS = COORDS+['beta_block', 'gamma_block']+CONTRAST_NAMES
MAIN = {'fixed': 'Naive', 'both': 'Scale', 'both_full6': 'Spline'}
OUTPUT = ROOT/'output'/'sandwich'/'link_update'
RESULTS = rl.results_dir('core_v1')


# --------------------------------------------------------------- per-dataset values

def mcse(psi):
    psi = np.asarray(psi, dtype=float)
    return float(psi.std(ddof=1)/np.sqrt(len(psi))) if len(psi) > 1 else np.nan


def ratio_psi(est, se):
    """(m/s, psi) of SE/SD for one coordinate over the datasets given."""
    m, s = se.mean(), est.std(ddof=1)
    psi = (se-m)/s-(m/s)*((est-est.mean())**2-s*s)/(2*s*s)
    return m/s, psi


def rmse_psi(e):
    mse = np.mean(e*e)
    rmse = np.sqrt(mse)
    return rmse, (e*e-mse)/(2*rmse) if rmse > 0 else np.zeros_like(e)


class Arm:
    """One arm's per-dataset values in a cell: estimates and SEs of the 11 coordinates and the
    3 contrasts (NaN where unavailable), and whether the arm succeeded."""

    def __init__(self, R, intervals=True, contrast_intervals=True):
        self.est, self.se = np.full((R, P+Q), np.nan), np.full((R, P+Q), np.nan)
        self.cest, self.cse = np.full((R, 3), np.nan), np.full((R, 3), np.nan)
        self.valid = np.zeros(R, dtype=bool)
        self.intervals, self.contrast_intervals = intervals, contrast_intervals

    def set(self, i, est, se=None, contrasts=None):
        self.valid[i] = True
        self.est[i] = est
        if se is not None:
            self.se[i] = se
        if contrasts:
            for k, name in enumerate(CONTRAST_NAMES):
                value, cse = contrasts.get(name, (None, None))
                self.cest[i, k] = np.nan if value is None else value
                self.cse[i, k] = np.nan if cse is None else cse
        else:
            self.cest[i] = [float(c @ est) for c, _ in ld.CONTRASTS.values()]

    def target_arrays(self, target):
        """(estimate, SE, truth, ok) per dataset for a coordinate or a contrast."""
        if target in COORDS:
            j = COORDS.index(target)
            return self.est[:, j], self.se[:, j], TRUTH[j], self.valid & np.isfinite(self.est[:, j])
        k = CONTRAST_NAMES.index(target)
        return self.cest[:, k], self.cse[:, k], CONTRAST_TRUTH[k], self.valid & np.isfinite(self.cest[:, k])


def block_members(target):
    return COORDS[:P] if target == 'beta_block' else COORDS[P:]


def coverage_psi(arm, target):
    """psi = 1{covered} for every dataset of the cell (0 where the arm or its SE is missing),
    or None if the arm gives no interval for the target."""
    if target in ('beta_block', 'gamma_block'):
        parts = [coverage_psi(arm, t) for t in block_members(target)]
        return None if parts[0] is None else (np.mean([p[0] for p in parts], axis=0), parts[0][1])
    if not arm.intervals or (target in CONTRAST_NAMES and not arm.contrast_intervals):
        return None
    est, se, truth, ok = arm.target_arrays(target)
    ok = ok & np.isfinite(se)
    hit = np.zeros(len(est))
    hit[ok] = np.abs(est[ok]-truth) <= Z*se[ok]
    return hit, int((~ok).sum())


def _estimation(arm, target, ok=None):
    est, _, truth, own = arm.target_arrays(target)
    ok = own if ok is None else ok
    e = est[ok]-truth
    rmse, psi_rmse = rmse_psi(e)
    return int(ok.sum()), float(e.mean()), e, float(rmse), psi_rmse


def estimation_values(arm, target, ok=None):
    """(n, bias, psi_bias, rmse, psi_rmse) over the datasets where the target's estimate exists."""
    if target in ('beta_block', 'gamma_block'):
        members = block_members(target)
        ok = np.all([arm.target_arrays(t)[3] for t in members], axis=0)
        parts = [_estimation(arm, t, ok) for t in members]
        return (int(ok.sum()), float(np.mean([p[1] for p in parts])), np.mean([p[2] for p in parts], axis=0),
                float(np.mean([p[3] for p in parts])), np.mean([p[4] for p in parts], axis=0))
    return _estimation(arm, target, ok)


def sesd_values(arm, target, ok=None):
    """(n, mean SE, SD, SE/SD, psi) over the datasets where the target's estimate and SE exist."""
    if target in ('beta_block', 'gamma_block'):
        members = block_members(target)
        ok = np.all([arm.target_arrays(t)[3] & np.isfinite(arm.target_arrays(t)[1]) for t in members], axis=0)
        parts = [sesd_values(arm, t, ok) for t in members]
        if any(p is None for p in parts):
            return None
        return (int(ok.sum()), float(np.mean([p[1] for p in parts])), float(np.mean([p[2] for p in parts])),
                float(np.mean([p[3] for p in parts])), np.mean([p[4] for p in parts], axis=0))
    if not arm.intervals or (target in CONTRAST_NAMES and not arm.contrast_intervals):
        return None
    est, se, _, own = arm.target_arrays(target)
    ok = (own & np.isfinite(se)) if ok is None else ok
    if ok.sum() < 3:
        return None
    ratio, psi = ratio_psi(est[ok], se[ok])
    return int(ok.sum()), float(se[ok].mean()), float(est[ok].std(ddof=1)), float(ratio), psi


def _interval_ok(arm, target):
    if not arm.intervals or (target in CONTRAST_NAMES and not arm.contrast_intervals):
        return np.zeros(len(arm.valid), dtype=bool)
    _, se, _, ok = arm.target_arrays(target)
    return ok & np.isfinite(se)


def _length(arm, both, target, ok=None):
    ok = (_interval_ok(arm, target) & _interval_ok(both, target)) if ok is None else ok
    if ok.sum() < 2:
        return None
    L, Lb = 2*Z*arm.target_arrays(target)[1][ok], 2*Z*both.target_arrays(target)[1][ok]
    mL, mb = L.mean(), Lb.mean()
    return int(ok.sum()), float(mL), L-mL, float(mL/mb), (L-mL)/mb-(mL/mb**2)*(Lb-mb)


def length_values(arm, both, target, ok=None):
    """(n paired, mean length, psi_length, ratio to both, psi_ratio) over datasets where both
    arms give an interval for the target."""
    if target in ('beta_block', 'gamma_block'):
        members = block_members(target)
        ok = np.all([_interval_ok(arm, t) & _interval_ok(both, t) for t in members], axis=0)
        parts = [_length(arm, both, t, ok) for t in members]
        if any(p is None for p in parts):
            return None
        return (int(ok.sum()), float(np.mean([p[1] for p in parts])), np.mean([p[2] for p in parts], axis=0),
                float(np.mean([p[3] for p in parts])), np.mean([p[4] for p in parts], axis=0))
    return _length(arm, both, target, ok)


def link_rows(meta, route, d):
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)], dtype=float)
    if len(d) < 2:
        return []
    rmse = np.sqrt(d.mean())
    psi = (d-d.mean())/(2*rmse)
    return [dict(meta, arm=route, target='link', n_valid=len(d), bias=np.nan, bias_mcse=np.nan, rmse=float(rmse),
                 rmse_mcse=mcse(psi))]


def cell_tables(meta, arms, R, links):
    cov, length, est, sesd = [], [], [], []
    both = arms.get('both')
    for name, arm in arms.items():
        for target in TARGETS:
            c = coverage_psi(arm, target)
            if c is not None:
                psi, missing = c
                cov.append(dict(meta, arm=name, target=target, R=R, n_failed=missing, coverage=float(psi.mean()),
                                coverage_mcse=mcse(psi)))
            n_ok, bias, psi_b, rmse, psi_r = estimation_values(arm, target)
            if n_ok >= 2:
                est.append(dict(meta, arm=name, target=target, n_valid=n_ok, bias=bias, bias_mcse=mcse(psi_b),
                                rmse=rmse, rmse_mcse=mcse(psi_r)))
            s = sesd_values(arm, target)
            if s is not None:
                sesd.append(dict(meta, arm=name, target=target, n_valid=s[0], mean_se=s[1], sd=s[2], se_sd=s[3],
                                 se_sd_mcse=mcse(s[4])))
            if both is not None:
                lv = length_values(arm, both, target)
                if lv is not None:
                    length.append(dict(meta, arm=name, target=target, n_paired=lv[0], mean_length=lv[1],
                                       mean_length_mcse=mcse(lv[2]), ratio_to_both=lv[3], ratio_mcse=mcse(lv[4])))
    for route, d in links.items():
        est += link_rows(meta, route, d)
    return cov, length, est, sesd


# ------------------------------------------------------------------ reading cells

def stream_cells(path):
    """Yield the records of one cell at a time (records.jsonl is sorted by study, task, seed)."""
    current, rows = None, []
    with open(path) as stream:
        for line in stream:
            rec = json.loads(line)
            if rec['cell_id'] != current and rows:
                yield rows
                rows = []
            current = rec['cell_id']
            rows.append(rec)
    if rows:
        yield rows


def core_arms(rows, methods):
    R = len(rows)
    arms = {'native_frozen': Arm(R, contrast_intervals=False)}
    arms.update({m: Arm(R) for m in methods})
    link = []
    for i, rec in enumerate(rows):
        link.append((rec.get('link_error') or {}).get('d'))
        if rec.get('fit_status') != 'ok':
            continue
        native = rec.get('native') or {}
        if native.get('status') == 'ok':
            arms['native_frozen'].set(i, np.r_[native['beta'], native['gamma']], np.asarray(native['se'], dtype=float))
        for name, arm in (rec.get('arms') or {}).items():
            if name in arms and arm.get('status') in ('ok', 'reduced_rank'):
                arms[name].set(i, np.r_[arm['beta'], arm['gamma']], np.asarray(arm['se'], dtype=float),
                               arm.get('contrasts'))
    return arms, link


def fullbatch_arms(rows):
    R = len(rows)
    arms = {'lbfgs_full': Arm(R), 'plsi': Arm(R, intervals=False)}
    links = {'lbfgs_full': [], 'plsi': []}
    for i, rec in enumerate(rows):
        full, plsi = rec.get('lbfgs_full') or {}, rec.get('plsi') or {}
        links['lbfgs_full'].append(((rec.get('lbfgs') or {}).get('link') or {}).get('d'))
        links['plsi'].append((plsi.get('link') or {}).get('d'))
        if full.get('status') == 'ok':
            arms['lbfgs_full'].set(i, np.r_[full['beta'], full['gamma']], np.asarray(full['se'], dtype=float),
                                   full.get('contrasts') or {name: (None, None) for name in CONTRAST_NAMES})
        if plsi.get('status') == 'ok':
            arms['plsi'].set(i, np.r_[plsi['beta'], plsi['gamma']])
    return arms, links


def check_seeds(rows, seeds, label):
    got = [r['seed'] for r in rows]
    if len(got) != len(set(got)) or sorted(got) != list(range(*seeds)):
        raise ValueError(f'{label} {rows[0]["cell_id"]}: seeds {len(got)} (unique {len(set(got))}), '
                         f'expected [{seeds[0]}, {seeds[1]})')


def with_cell_meta(rec):
    return {k: rec[k] for k in CELL}


# ------------------------------------------------------------------ other tables

def fullbatch_diagnostics(rows):
    meta = with_cell_meta(rows[0])
    full = [r['lbfgs_full'] for r in rows if (r.get('lbfgs_full') or {}).get('status') == 'ok']
    plsi = [r['plsi'] for r in rows if (r.get('plsi') or {}).get('status') == 'ok']
    if not full:
        return [dict(meta, kind='fullbatch', n_ok=0)]
    nb = np.array([f['newton_beta'] for f in full], dtype=float)
    ng = np.array([f['newton_gamma'] for f in full], dtype=float)
    eig = np.array([f['min_eigenvalue'] for f in full], dtype=float)
    rot = [f['rotation'] for f in full if (f.get('rotation') or {}).get('status') == 'ok']
    tr = np.array([max(abs(r['trace_rel_beta']), abs(r['trace_rel_gamma'])) for r in rot], dtype=float)
    return [dict(meta, kind='fullbatch', n_ok=len(full), newton_beta_median=float(np.median(nb)),
                 newton_beta_q90=float(np.quantile(nb, .9)), newton_beta_share_gt1=float(np.mean(nb > 1)),
                 newton_gamma_median=float(np.median(ng)), newton_gamma_share_gt1=float(np.mean(ng > 1)),
                 min_eigenvalue_median=float(np.median(eig)), min_eigenvalue_share_nonpositive=float(np.mean(eig <= 0)),
                 rotation_ok=len(rot), rotation_trace_rel_median=float(np.median(tr)) if len(tr) else np.nan,
                 rotation_trace_rel_max=float(tr.max()) if len(tr) else np.nan,
                 rotation_share_trace_rel_gt_1e3=float(np.mean(tr > 1e-3)) if len(tr) else np.nan,
                 plsi_ok=len(plsi), plsi_share_converged=float(np.mean([p['converged'] for p in plsi])) if plsi else np.nan)]


def fullbatch_failures(rows):
    meta = with_cell_meta(rows[0])
    count = lambda f: sum(bool(f(r)) for r in rows)
    return [dict(meta, method='(fullbatch)', n_seeds=len(rows),
                 lbfgs_fit_failed=count(lambda r: (r.get('lbfgs') or {}).get('status') != 'ok'),
                 full_failed=count(lambda r: (r.get('lbfgs_full') or {}).get('status') != 'ok'),
                 rotation_failed=count(lambda r: (r.get('lbfgs_full') or {}).get('status') == 'ok'
                                       and (r['lbfgs_full'].get('rotation') or {}).get('status') != 'ok'),
                 plsi_failed=count(lambda r: (r.get('plsi') or {}).get('status') != 'ok'),
                 plsi_not_converged=count(lambda r: (r.get('plsi') or {}).get('status') == 'ok'
                                          and not r['plsi'].get('converged')))]


def boot_intervals(rows, kind):
    """(valid, lower, upper) per dataset for the 11 coordinates and the 3 contrasts."""
    R = len(rows)
    valid = np.zeros(R, dtype=bool)
    lo, hi = np.full((R, P+Q+3), np.nan), np.full((R, P+Q+3), np.nan)
    for i, rec in enumerate(rows):
        if rec['status'] != 'ok':
            continue
        valid[i] = True
        b = rec['boot']
        parts = [b['coordinates']]+[b[name] for name in CONTRAST_NAMES]
        est = np.concatenate([np.atleast_1d(np.asarray(x['estimate'], dtype=float)) for x in parts])
        sd = np.concatenate([np.atleast_1d(np.asarray(x['sd'], dtype=float)) for x in parts])
        if kind == 'percentile':
            lo[i] = np.concatenate([np.atleast_1d(np.asarray(x['lower'], dtype=float)) for x in parts])
            hi[i] = np.concatenate([np.atleast_1d(np.asarray(x['upper'], dtype=float)) for x in parts])
        else:
            lo[i], hi[i] = est-Z*sd, est+Z*sd
    return valid, lo, hi


def boot_hits(valid, lo, hi):
    """psi (covered; 0 for a failed bootstrap) and interval length (NaN if failed) per target."""
    truth = np.r_[TRUTH, CONTRAST_TRUTH]
    names = COORDS+CONTRAST_NAMES
    hits, lens = {}, {}
    for j, t in enumerate(names):
        h = np.zeros(len(valid))
        h[valid] = (lo[valid, j] <= truth[j]) & (truth[j] <= hi[valid, j])
        hits[t], lens[t] = h, np.where(valid, hi[:, j]-lo[:, j], np.nan)
    for block in ('beta_block', 'gamma_block'):
        members = block_members(block)
        hits[block] = np.mean([hits[t] for t in members], axis=0)
        lens[block] = np.mean([lens[t] for t in members], axis=0)
    return hits, lens


def bootstrap_tables(boot_rows, core_arm_lookup):
    """Coverage (failed bootstraps count as misses) and length of the percentile and
    bootstrap-Wald intervals per cell and target, and the paired comparison with the arms
    native_frozen, fixed, both and both_full6 on the same datasets (coverage difference and
    length ratio, each with its MCSE)."""
    by_cell = {}
    for r in boot_rows:
        by_cell.setdefault(r['cell_id'], []).append(r)
    cov, paired = [], []
    for cell_id, rows in by_cell.items():
        rows.sort(key=lambda r: r['seed'])
        meta = with_cell_meta(rows[0])
        R = len(rows)
        for kind in ('percentile', 'boot_wald'):
            valid, lo, hi = boot_intervals(rows, kind)
            hits, lens = boot_hits(valid, lo, hi)
            method = f'bootstrap_{kind}'
            for target in TARGETS:
                psi, L = hits[target], lens[target]
                okL = np.isfinite(L)
                cov.append(dict(meta, arm=method, target=target, R=R, n_failed=int((~valid).sum()),
                                coverage=float(psi.mean()), coverage_mcse=mcse(psi),
                                mean_length=float(L[okL].mean()) if okL.any() else np.nan,
                                mean_length_mcse=mcse(L[okL]-L[okL].mean()) if okL.sum() > 1 else np.nan))
            for other in ('native_frozen', 'fixed', 'both', 'both_full6'):
                ref = core_arm_lookup.get((cell_id, other))
                if ref is None:
                    continue
                ref_arm, ref_seeds = ref
                index = {s: i for i, s in enumerate(ref_seeds)}
                take = np.array([index[r['seed']] for r in rows])
                for target in TARGETS:
                    c = coverage_psi(ref_arm, target)
                    if c is None:
                        continue
                    d = hits[target]-c[0][take]
                    entry = dict(meta, arm=method, compared_with=other, target=target, n_paired=R,
                                 coverage_diff_pp=100*float(d.mean()), coverage_diff_mcse_pp=100*mcse(d))
                    ok = np.isfinite(lens[target]) & _interval_ok_targets(ref_arm, target)[take]
                    if ok.sum() > 1:
                        L, Lb = lens[target][ok], ref_lengths(ref_arm, target)[take][ok]
                        mL, mb = L.mean(), Lb.mean()
                        entry.update(n_length=int(ok.sum()), length_ratio_boot_to_arm=float(mL/mb),
                                     ratio_mcse=mcse((L-mL)/mb-(mL/mb**2)*(Lb-mb)))
                    paired.append(entry)
    return pd.DataFrame(cov), pd.DataFrame(paired)


def _interval_ok_targets(arm, target):
    if target in ('beta_block', 'gamma_block'):
        return np.all([_interval_ok(arm, t) for t in block_members(target)], axis=0)
    return _interval_ok(arm, target)


def ref_lengths(arm, target):
    if target in ('beta_block', 'gamma_block'):
        return np.mean([ref_lengths(arm, t) for t in block_members(target)], axis=0)
    return 2*Z*arm.target_arrays(target)[1]


# ------------------------------------------------------------------------- report

LINKS = ('linear', 'sigmoid', 'threshold')


def links_in(table):
    return [link for link in LINKS if link in set(table.link)]


def fmt(c, m):
    return '' if pd.isna(c) else f'{c:.3f} ({m:.3f})'


def summary_md(cov, est, length, boot_paired, fail, validation, out):
    """validation: a list of {run_id, complete, problems, records} per run."""
    run_id = validation[0]['run_id'] if validation else 'core_v1'
    lines = [f'# {rl.label(run_id)}: summary (generated by summarize_core.py)', '',
             'Coverage with its MCSE in parentheses; failed datasets count as not covered. '
             'Methods: ' + ', '.join(f'`{k}` ({v})' for k, v in MAIN.items()) + '.', '']
    for v in validation or []:
        lines.append(f"Validation of {rl.label(v['run_id'])}: complete = {v.get('complete')}"
                     + (f", problems = {v['problems']}, records = {v['records']}" if 'problems' in v else '') + '.')
    lines.append('')
    ns = sorted(cov.n.unique())
    for design in ['independent']+[d for d in ld.DESIGNS[1:] if d in set(cov.design)]:
        sub = cov[(cov.design == design)]
        targets = ['beta_block', 'gamma_block', 'gamma_par', 'gamma_perp', 'beta_sum']
        arms = list(MAIN)+(['both_shape'] if design != 'independent' else [])
        if design == 'independent':
            arms = arms+['lbfgs_full']
        lines += [f'## {design}', '']
        for target in targets:
            lines += [f'### {target}', '', '| outcome | link | arm | '+' | '.join(f'n = {n:,}' for n in ns)+' |',
                      '|---|---|---|'+'---:|'*len(ns)]
            for outcome in ('continuous', 'binary', 'cox'):
                for link in links_in(cov):
                    for arm in arms:
                        g = sub[(sub.outcome == outcome) & (sub.link == link) & (sub.arm == arm) & (sub.target == target)]
                        if g.empty:
                            continue
                        vals = {int(r.n): fmt(r.coverage, r.coverage_mcse) for r in g.itertuples()}
                        lines.append(f'| {outcome} | {link} | {arm} | '+' | '.join(vals.get(n, '') for n in ns)+' |')
            lines.append('')
    if not est.empty:
        lines += ['## Estimation: beta block RMSE and link RMSE (MCSE)', '',
                  '| outcome | link | n | AdamW pilot link | L-BFGS link | PLSI link | AdamW `both` beta RMSE | L-BFGS beta RMSE | PLSI beta RMSE |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        ind = est[est.design == 'independent']
        for (outcome, link, n), g in ind.groupby(['outcome', 'link', 'n'], sort=True):
            get = lambda arm, target: g[(g.arm == arm) & (g.target == target)]
            cellv = lambda arm, target: '' if get(arm, target).empty else fmt(get(arm, target).rmse.iloc[0], get(arm, target).rmse_mcse.iloc[0])
            lines.append(f'| {outcome} | {link} | {n:,} | {cellv("adamw_pilot", "link")} | {cellv("lbfgs_full", "link")} | '
                         f'{cellv("plsi", "link")} | {cellv("both", "beta_block")} | {cellv("lbfgs_full", "beta_block")} | '
                         f'{cellv("plsi", "beta_block")} |')
        lines.append('')
    if boot_paired is not None and not boot_paired.empty:
        lines += ['## Bootstrap (percentile) against `both` on the same datasets', '',
                  '| outcome | link | n | target | coverage difference, points (MCSE) | length ratio (MCSE) |',
                  '|---|---|---:|---|---:|---:|']
        sub = boot_paired[(boot_paired.arm == 'bootstrap_percentile') & (boot_paired.compared_with == 'both')
                          & boot_paired.target.isin(['beta_block', 'gamma_block', 'gamma_par', 'beta_sum'])]
        for r in sub.sort_values(['outcome', 'link', 'n', 'target']).itertuples():
            lines.append(f'| {r.outcome} | {r.link} | {int(r.n):,} | {r.target} | {r.coverage_diff_pp:+.1f} ({r.coverage_diff_mcse_pp:.1f}) | '
                         f'{getattr(r, "length_ratio_boot_to_arm", np.nan):.3f} ({getattr(r, "ratio_mcse", np.nan):.3f}) |')
        lines.append('')
    if fail is not None and not fail.empty and 'failed' in fail:
        bad = fail[(fail.get('failed', 0) > 0)]
        lines += ['## Arm failures (datasets), by arm, link and n', '']
        if bad.empty:
            lines.append('No arm failed in any dataset.')
        else:
            tab = bad.groupby(['arm', 'link', 'n']).failed.sum().reset_index()
            lines += ['| arm | link | n | failed datasets |', '|---|---|---:|---:|']
            lines += [f'| {r.arm} | {r.link} | {int(r.n):,} | {int(r.failed)} |' for r in tab.itertuples()]
        lines.append('')
    (out/'tables'/'summary.md').write_text('\n'.join(lines)+'\n')


# ------------------------------------------------------------------------- figures

COLORS = {'fixed': '#9E9E9E', 'both': '#0072B2', 'both_full6': '#117733', 'both_shape': '#661100',
          'lbfgs_full': '#D55E00', 'bootstrap_percentile': '#CC79A7'}
# Plain names in the figures (the tables keep the arm and target codes).
ARM_LABELS = {'fixed': 'Naive (link held fixed)', 'both': 'Scale-adjusted: scale', 'both_full6': 'Scale-adjusted: spline',
              'both_shape': 'Scale + true dependence shape', 'lbfgs_full': 'Full-batch L-BFGS, full sandwich',
              'bootstrap_percentile': 'Bootstrap (percentile)'}
TARGET_LABELS = {'beta_block': r'$\beta$ (mean over 8 coordinates)', 'gamma_par': r'$\gamma_\parallel$',
                 'gamma_perp': r'$\gamma_\perp$', 'beta_sum': r'$\sum_j \beta_j$'}
DESIGN_LABELS = {'linear_dep': 'linear dependence', 'even_dep': 'even dependence', 'kink_dep': 'kink dependence',
                 'step_dep': 'step dependence'}


def _n_ticks(ax, ns):
    ns = sorted(set(int(n) for n in ns))
    ax.set_xticks([np.log10(n) for n in ns], [f'{n//1000}k' if n >= 1000 else str(n) for n in ns], fontsize=6)


def _coverage_panel(ax, sub, arms):
    ax.axhline(0.95, color='#555555', lw=0.7, ls=(0, (4, 3)), zorder=0)
    for arm in arms:
        g = sub[sub.arm == arm].sort_values('n')
        if not g.empty:
            ax.errorbar(np.log10(g.n), g.coverage, yerr=1.96*g.coverage_mcse, color=COLORS[arm], lw=1, ms=2.5,
                        marker='o', capsize=0, label=ARM_LABELS[arm])
    ax.set_ylim(0.6, 1.0)


def _legend(fig, axes, ncol=None):
    seen = {}
    for ax in axes.flat:
        for h, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, h)
    if seen:
        fig.legend(list(seen.values()), list(seen), loc='upper center', ncol=ncol or len(seen), bbox_to_anchor=(0.5, 1.0))


def figures(out):
    """coverage_independent.pdf: rows outcome x link, columns the targets; arms fixed, both,
    both_full6, lbfgs_full and the percentile bootstrap. coverage_dependence_<target>.pdf for
    gamma_perp and gamma_par: rows the dependence designs, columns outcome x link; arms fixed,
    both, both_full6 and both_shape. Bars are +-1.96 MCSE."""
    import matplotlib.pyplot as plt
    sp.style()
    cov = pd.read_csv(out/'tables'/'coverage.csv')
    if (out/'tables'/'bootstrap.csv').exists():
        cov = pd.concat([cov, pd.read_csv(out/'tables'/'bootstrap.csv')], ignore_index=True)
    combos = [(o, l) for o in ('continuous', 'binary', 'cox') for l in links_in(cov)]
    targets = ['beta_block', 'gamma_par', 'gamma_perp', 'beta_sum']
    ind = cov[cov.design == 'independent']
    fig, axes = plt.subplots(len(combos), len(targets), figsize=(2.2*len(targets), 1.45*len(combos)),
                             sharex=True, sharey=True, squeeze=False)
    for r, (outcome, link) in enumerate(combos):
        for c, target in enumerate(targets):
            ax = axes[r, c]
            _coverage_panel(ax, ind[(ind.outcome == outcome) & (ind.link == link) & (ind.target == target)],
                            ['fixed', 'both', 'both_full6', 'lbfgs_full', 'bootstrap_percentile'])
            if r == 0:
                ax.set_title(TARGET_LABELS[target])
            if c == 0:
                ax.set_ylabel(f'{outcome}\n{link}', fontsize=7)
    for ax in axes[-1]:
        _n_ticks(ax, ind.n.unique())
        ax.set_xlabel('sample size n')
    fig.supylabel('coverage of the 95% interval', fontsize=9)
    _legend(fig, axes, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for ext in ('pdf', 'png'):
        fig.savefig(out/'figures'/f'coverage_independent.{ext}', dpi=200)
    plt.close(fig)
    dep = cov[cov.design != 'independent']
    designs = [d for d in ld.DESIGNS[1:] if d in set(dep.design)]
    for target in ('gamma_perp', 'gamma_par'):
        fig, axes = plt.subplots(len(designs), len(combos), figsize=(1.6*len(combos), 1.6*len(designs)),
                                 sharex=True, sharey=True, squeeze=False)
        for r, design in enumerate(designs):
            for c, (outcome, link) in enumerate(combos):
                ax = axes[r, c]
                _coverage_panel(ax, dep[(dep.design == design) & (dep.outcome == outcome) & (dep.link == link)
                                        & (dep.target == target)], ['fixed', 'both', 'both_full6', 'both_shape'])
                if r == 0:
                    ax.set_title(f'{outcome}\n{link}', fontsize=7)
                if c == 0:
                    ax.set_ylabel(DESIGN_LABELS.get(design, design), fontsize=7)
        for ax in axes[-1]:
            _n_ticks(ax, dep.n.unique())
        _legend(fig, axes)
        fig.suptitle(f'Coverage of {TARGET_LABELS[target]} when exposures and covariates are dependent', y=0.955,
                     fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        for ext in ('pdf', 'png'):
            fig.savefig(out/'figures'/f'coverage_dependence_{target}.{ext}', dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------------------- main

def core_run_tables(root, run_id, boot_cells, acc):
    """Stream one core run (Study U) into the accumulators acc."""
    manifest = json.loads((root/run_id/'manifest.json').read_text())
    study = next(st for st in manifest['studies'] if st in ld.CORE_STUDIES)
    config = manifest['studies'][study]
    seeds = config['seeds']
    groups = {g: c['methods'] for g, c in config['score_config'].items()}
    diag_stream = stream_cells(root/run_id/'diagnostics.jsonl')
    pending_diag = next(diag_stream, None)
    n_cells = n_diag_cells = 0
    for rows in stream_cells(root/run_id/'records.jsonl'):
        check_seeds(rows, seeds, run_id)
        meta = with_cell_meta(rows[0])
        methods = groups['independent' if meta['design'] == 'independent' else 'dependence']
        arms, link = core_arms(rows, methods)
        c, l_, e, s = cell_tables(meta, arms, len(rows), {'adamw_pilot': link})
        acc['cov'] += c
        acc['length'] += l_
        acc['est'] += e
        acc['sesd'] += s
        for rec in rows:
            rec['x_dist'] = 'normal'
            rec['study'] = study
        acc['fail'].append(sp.failure_table(rows))
        acc['diag'].append(sp.diagnostics_table(rows))
        acc['sel'].append(sp.selection_table(rows))
        if rows[0]['cell_id'] in boot_cells:
            for name in ('native_frozen', 'fixed', 'both', 'both_full6'):
                acc['core_lookup'][(rows[0]['cell_id'], name)] = (arms[name], [r['seed'] for r in rows])
        diags = []
        while pending_diag is not None and pending_diag[0]['cell_id'] == rows[0]['cell_id']:
            diags += pending_diag
            pending_diag = next(diag_stream, None)
        if diags:
            for d in diags:
                d['x_dist'] = 'normal'
                d['study'] = study
            method_rows = sp.method_rows(rows)
            acc['deco'].append(sp.decomposition_table(diags, sp.contrast_median_se(method_rows)))
            n_diag_cells += 1
        n_cells += 1
        print(f'{run_id} {n_cells:3d} {rows[0]["cell_id"]}: {len(rows)} datasets', flush=True)
    if pending_diag is not None or n_diag_cells != n_cells:
        raise ValueError(f'{run_id}: diagnostics.jsonl is not in the order of records.jsonl: {n_diag_cells} of '
                         f'{n_cells} cells matched, next unread {pending_diag and pending_diag[0]["cell_id"]}')
    print(f'{run_id}: {n_cells} cells, diagnostics for {n_diag_cells}', flush=True)
    validation = json.loads((root/run_id/'validation.json').read_text())
    return dict(run_id=run_id, study=study, complete=validation.get('complete'),
                problems=len(validation.get('problems', [])), records=validation.get('files', {}).get('records'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(OUTPUT))
    parser.add_argument('--run-id', nargs='+', default=['safeguard_v1'], help='core runs (default safeguard_v1)')
    parser.add_argument('--fullbatch', nargs='*', default=['fullbatch_v1'])
    parser.add_argument('--bootstrap', nargs='*', default=['bootgrid_v1', 'safeguard_boot_v1'],
                        help='bootstrap runs; a cell of a later run replaces the same cell of an earlier one')
    parser.add_argument('--out', default=str(RESULTS))
    parser.add_argument('--figures-only', action='store_true')
    args = parser.parse_args(argv)
    out = rl.make_dirs(args.out)
    if args.figures_only:
        figures(out)
        return
    root = Path(args.root)
    acc = dict(cov=[], length=[], est=[], sesd=[], fail=[], diag=[], sel=[], deco=[], core_lookup={})
    boot_rows = []
    for run in args.bootstrap:
        rows = [json.loads(line) for line in open(root/run/'records.jsonl')]
        boot_seeds = json.loads((root/run/'manifest.json').read_text())['config']['seeds']
        for cell_id in {r['cell_id'] for r in rows}:
            check_seeds([r for r in rows if r['cell_id'] == cell_id], boot_seeds, run)
        # a cell of a later bootstrap run (safeguard_boot_v1) replaces the same cell of an earlier one
        boot_rows = [r for r in boot_rows if r['cell_id'] not in {x['cell_id'] for x in rows}] + rows
    boot_cells = {r['cell_id'] for r in boot_rows}
    validations = [core_run_tables(root, run, boot_cells, acc) for run in args.run_id]
    fb_diag, fb_fail = [], []
    for run in args.fullbatch:
        fb_seeds = json.loads((root/run/'manifest.json').read_text())['config']['seeds']
        validations.append(dict(run_id=run, **{k: v for k, v in json.loads((root/run/'validation.json').read_text()).items()
                                             if k == 'complete'}))
        for rows in stream_cells(root/run/'records.jsonl'):
            check_seeds(rows, fb_seeds, run)
            meta = with_cell_meta(rows[0])
            arms, links = fullbatch_arms(rows)
            c, l_, e, s = cell_tables(meta, arms, len(rows), links)
            acc['cov'] += c
            acc['est'] += e
            acc['sesd'] += s
            fb_diag += fullbatch_diagnostics(rows)
            fb_fail += fullbatch_failures(rows)
            print(f'{run} {rows[0]["cell_id"]}: {len(rows)} datasets', flush=True)
    for run in args.bootstrap:
        validations.append(dict(run_id=run, **{k: v for k, v in json.loads((root/run/'validation.json').read_text()).items()
                                             if k == 'complete'}))
    cov, length, est, sesd = (pd.DataFrame(acc[k]) for k in ('cov', 'length', 'est', 'sesd'))
    cov.to_csv(out/'tables'/'coverage.csv', index=False, float_format='%.6g')
    length.to_csv(out/'tables'/'length.csv', index=False, float_format='%.6g')
    est.to_csv(out/'tables'/'estimation.csv', index=False, float_format='%.6g')
    sesd.to_csv(out/'tables'/'sesd.csv', index=False, float_format='%.6g')
    fail = pd.concat(acc['fail']+[pd.DataFrame(fb_fail)], ignore_index=True)
    fail = fail.rename(columns={'method': 'arm'}) if 'method' in fail else fail
    fail.to_csv(out/'tables'/'failures.csv', index=False)
    pd.concat(acc['diag']+[pd.DataFrame(fb_diag)], ignore_index=True).to_csv(out/'tables'/'diagnostics.csv', index=False,
                                                                            float_format='%.6g')
    pd.concat(acc['sel'], ignore_index=True).to_csv(out/'tables'/'selection.csv', index=False, float_format='%.6g')
    pd.concat(acc['deco'], ignore_index=True).to_csv(out/'tables'/'decomposition.csv', index=False, float_format='%.6g')
    boot_paired = None
    if boot_rows:
        boot_cov, boot_paired = bootstrap_tables(boot_rows, acc['core_lookup'])
        boot_cov.to_csv(out/'tables'/'bootstrap.csv', index=False, float_format='%.6g')
        boot_paired.to_csv(out/'tables'/'bootstrap_paired.csv', index=False, float_format='%.6g')
    summary_md(cov, est, length, boot_paired, fail, validations, out)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
