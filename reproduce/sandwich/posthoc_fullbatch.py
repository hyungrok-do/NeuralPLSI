"""Post hoc (written after the fullbatch_v1 results): two splits of `lbfgs_full`
coverage, per cell. Neither is a method; the second conditions on the truth.

1. Rotation: datasets whose rotated sandwich changed a block's variance trace by more than 1e-3 (the
   recorded `trace_rel_beta` / `trace_rel_gamma`, zero in exact arithmetic) against the rest; also the
   median contrast SE of the flagged datasets over that of the others.
2. Link distance: datasets whose L-BFGS link error d (mean of (g_hat - g0)^2 over the main simulation's
   grid, |u| <= 2) is at most 1 ("near") against above 1 ("far"); and, for every far fit, d, the largest
   |g_hat - g0| on the grid, g_hat(0) and beta_hat_1.

Usage: posthoc_fullbatch.py RUN [RUN ...] (reads output/sandwich/link_update/RUN/records.jsonl and writes
posthoc_rotation.csv, posthoc_lbfgs_far.csv and posthoc_lbfgs_far_fits.csv next to it).
"""
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_core as sc  # noqa: E402

TARGETS = ('beta_block', 'gamma_block', 'gamma_par', 'gamma_perp', 'beta_sum')
FAR = 1.0
FLAG = 1e-3


def trace_rel(r):
    full = r.get('lbfgs_full') or {}
    if full.get('status') != 'ok':
        return np.nan
    rot = full.get('rotation') or {}
    return max(abs(rot.get('trace_rel_beta', np.nan)), abs(rot.get('trace_rel_gamma', np.nan)))


def split(psi, mask):
    return (psi[~mask].mean(), sc.mcse(psi[~mask]), psi[mask].mean() if mask.any() else np.nan)


def run(path):
    rows = [json.loads(line) for line in open(path)]
    rows.sort(key=lambda r: (r['cell_id'], r['seed']))
    rot, far_cov, far_fits = [], [], []
    for _, grp in groupby(rows, key=lambda r: r['cell_id']):
        grp = list(grp)
        arms, _ = sc.fullbatch_arms(grp)
        arm = arms['lbfgs_full']
        meta = {k: grp[0][k] for k in ('link', 'outcome', 'n')}
        flag = ~(np.array([trace_rel(r) for r in grp]) <= FLAG)
        d = np.array([r['lbfgs']['link']['d'] if r['lbfgs'].get('status') == 'ok' else np.nan for r in grp])
        far = d > FAR
        for r, f in zip(grp, far):
            if f:
                link = r['lbfgs']['link']
                far_fits.append(dict(meta, seed=r['seed'], d=link['d'], max_abs=link['max_abs'], ghat0=link['ghat0'],
                                     beta1=r['lbfgs']['beta'][0]))
        for target in TARGETS:
            psi, _ = sc.coverage_psi(arm, target)
            base = dict(meta, target=target, R=len(grp), cov_all=psi.mean(), mcse_all=sc.mcse(psi))
            row = dict(base, flagged=int(flag.sum()))
            row['cov_unflagged'], row['mcse_unflagged'], row['cov_flagged'] = split(psi, flag)
            if target in sc.CONTRAST_NAMES:
                se = arm.cse[:, sc.CONTRAST_NAMES.index(target)]
                row['se_flagged_over_unflagged_median'] = (np.nanmedian(se[flag])/np.nanmedian(se[~flag])
                                                           if flag.any() else np.nan)
            rot.append(row)
            row = dict(base, far=int(far.sum()))
            row['cov_near'], row['mcse_near'], row['cov_far'] = split(psi, far)
            far_cov.append(row)
    out = Path(path).parent
    pd.DataFrame(rot).to_csv(out/'posthoc_rotation.csv', index=False)
    pd.DataFrame(far_cov).to_csv(out/'posthoc_lbfgs_far.csv', index=False)
    pd.DataFrame(far_fits, columns=['link', 'outcome', 'n', 'seed', 'd', 'max_abs', 'ghat0', 'beta1']).to_csv(
        out/'posthoc_lbfgs_far_fits.csv', index=False)
    r, f = pd.DataFrame(rot), pd.DataFrame(far_cov)
    c = r[r.target.isin(sc.CONTRAST_NAMES)]
    print(f'{out.name}: flagged {r.groupby(["link", "outcome", "n"]).flagged.first().sum()} of '
          f'{r.groupby(["link", "outcome", "n"]).R.first().sum()}; contrast coverage change at most '
          f'{(c.cov_unflagged - c.cov_all).abs().max():.3f}; far L-BFGS fits {len(far_fits)}')
    print(f[f.far > 0].to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    for run_id in sys.argv[1:]:
        run(Path('output/sandwich/link_update')/run_id/'records.jsonl')
