"""Post hoc (written after the core_v1 results): how far each AdamW pilot's
fitted link and index land from the truth, per cell, and coverage split by that distance.

For every dataset: d (the recorded link error, mean of (g_hat - g0)^2 over the main simulation's grid) and
cos = <beta_hat, beta0>/(|beta_hat||beta0|) from the native fit. Per cell: quantiles of d and cos, the share
of pilots with d > 0.1 and d > 1, and the coverage of `fixed`, `both` and `both_full6` among datasets with
d <= 1 and d > 1. The split conditions on the truth, so it describes the runs and is not a method.

Usage: posthoc_link_spread.py RUN [RUN ...] (reads output/sandwich/link_update/RUN/records.jsonl and writes
posthoc_link_spread.csv next to it).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_core as sc  # noqa: E402

ARMS = ('fixed', 'both', 'both_full6')
TARGETS = ('beta_block', 'gamma_block', 'gamma_par', 'gamma_perp', 'beta_sum')
FAR = 1.0


def cell_row(rows):
    meta = {k: rows[0][k] for k in sc.CELL}
    arms, link = sc.core_arms(rows, list(ARMS))
    d = np.array([np.nan if v is None else v for v in link], dtype=float)
    b0 = sc.TRUTH[:sc.P]
    est = arms['native_frozen'].est[:, :sc.P]
    with np.errstate(all='ignore'):
        cos = est @ b0/(np.linalg.norm(est, axis=1)*np.linalg.norm(b0))
    far = d > FAR
    out = dict(meta, R=len(rows), d_missing=int(np.isnan(d).sum()), d_median=np.nanmedian(d),
               d_q90=np.nanquantile(d, 0.9), d_q99=np.nanquantile(d, 0.99), d_max=np.nanmax(d),
               share_d_gt_0p1=float(np.mean(d > 0.1)), share_d_gt_1=float(np.mean(far)),
               cos_min=np.nanmin(cos), cos_q01=np.nanquantile(cos, 0.01), cos_median=np.nanmedian(cos),
               share_cos_lt_0p9=float(np.mean(cos < 0.9)))
    for name in ARMS:
        for target in TARGETS:
            psi, _ = sc.coverage_psi(arms[name], target)
            out[f'{name}_{target}_near'] = psi[~far].mean() if (~far).any() else np.nan
            out[f'{name}_{target}_far'] = psi[far].mean() if far.any() else np.nan
    return out


def main(runs):
    for run in runs:
        path = sc.OUTPUT/run/'records.jsonl'
        table = pd.DataFrame([cell_row(rows) for rows in sc.stream_cells(path)])
        table.to_csv(sc.OUTPUT/run/'posthoc_link_spread.csv', index=False)
        cols = ['link', 'outcome', 'design', 'n', 'd_median', 'd_q99', 'd_max', 'share_d_gt_1', 'cos_min']
        print(run, len(table), 'cells; cells with any d > 1:', int((table.share_d_gt_1 > 0).sum()))
        print(table[table.share_d_gt_1 > 0][cols].to_string(index=False, float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main(sys.argv[1:])
