"""Post hoc (written after the norefine_v1 results): are the n <= 1,000 differences between
norefine_v1 (no refinement) and safeguard_v1 driven by a few datasets?

    python reproduce/sandwich/posthoc_norefine.py [--root output/sandwich/link_update]

For every independent cell at n = 500 and 1,000, and the arms native_frozen, fixed, both and
both_full6, on the beta block (8 coordinates) of both runs on the same datasets:

    rmse, rmse_trim          sqrt(mean ||beta_hat - beta0||^2 / 8) over all datasets, and without the
                             5 datasets (1%) with the largest error in that run
    median_error             the median of ||beta_hat - beta0|| / sqrt(8)
    se_sd, se_sd_robust      mean SE over SD per coordinate, averaged; and the robust version,
                             median SE over 1.4826 MAD
    worse_2x                 datasets whose no-refinement error is more than twice the other run's

and, per cell, the native frozen sandwich's largest beta SE in norefine_v1 (with its seed and the
cell's median). Writes results/sandwich/link_update/checks/no_refinement/posthoc/robust.csv and
native_outliers.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/'python'), str(HERE)]

import results_layout as rl  # noqa: E402
import summarize_core as sc  # noqa: E402

ARMS = ('native_frozen', 'fixed', 'both', 'both_full6')
P = 8


def load(path, ns, suffix=''):
    """{(cell_id without suffix, seed): {arm: (beta, se)}} for the independent cells at the given n.
    Records are ordered by n, so reading stops 5,000 lines after the last wanted one."""
    out, since = {}, 0
    tags = [f'"n": {n},' for n in ns]
    with open(path) as f:
        for line in f:
            if not ('_independent' in line and any(t in line for t in tags)):
                since += 1
                if out and since > 5000:
                    break
                continue
            rec = json.loads(line)
            if rec.get('design') != 'independent' or rec.get('n') not in ns:
                continue
            since = 0
            key = (rec['cell_id'].removesuffix(suffix), rec['seed'])
            arms = {}
            native = rec.get('native') or {}
            if rec.get('fit_status') == 'ok' and native.get('status') == 'ok':
                arms['native_frozen'] = (np.asarray(native['beta'], float), np.asarray(native['se'], float)[:P])
            for name in ARMS[1:]:
                arm = (rec.get('arms') or {}).get(name) or {}
                if rec.get('fit_status') == 'ok' and arm.get('status') in ('ok', 'reduced_rank'):
                    arms[name] = (np.asarray(arm['beta'], float), np.asarray(arm['se'], float)[:P])
            out[key] = dict(arms=arms, n=rec['n'], outcome=rec['outcome'], link=rec['link'])
    return out


def stats(est, se, truth):
    err = np.linalg.norm(est-truth, axis=1)/np.sqrt(P)
    keep = np.argsort(err)[:-5]
    sd = est.std(axis=0, ddof=1)
    mad = 1.4826*np.median(np.abs(est-np.median(est, axis=0)), axis=0)
    return err, dict(rmse=float(np.sqrt(np.mean(err**2))), rmse_trim=float(np.sqrt(np.mean(err[keep]**2))),
                     median_error=float(np.median(err)), se_sd=float(np.mean(se.mean(axis=0)/sd)),
                     se_sd_robust=float(np.mean(np.median(se, axis=0)/mad)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(sc.OUTPUT))
    parser.add_argument('--run-id', default='norefine_v1')
    parser.add_argument('--compare', default='safeguard_v1')
    parser.add_argument('--n', type=int, nargs='+', default=[500, 1000])
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    nr = load(root/args.run_id/'records.jsonl', args.n, '_adam_exact_gamma')
    sg = load(root/args.compare/'records.jsonl', args.n)
    truth = np.asarray(sc.TRUTH[:P])
    rows, outliers = [], []
    for cell in sorted({k[0] for k in nr}):
        keys = sorted(k for k in nr if k[0] == cell)
        meta = nr[keys[0]]
        for arm in ARMS:
            both = [k for k in keys if arm in nr[k]['arms'] and k in sg and arm in sg[k]['arms']]
            a = np.array([nr[k]['arms'][arm][0] for k in both]), np.array([nr[k]['arms'][arm][1] for k in both])
            b = np.array([sg[k]['arms'][arm][0] for k in both]), np.array([sg[k]['arms'][arm][1] for k in both])
            ea, sa = stats(*a, truth)
            eb, sb = stats(*b, truth)
            rows.append(dict(n=meta['n'], outcome=meta['outcome'], link=meta['link'], arm=arm, datasets=len(both),
                             **{f'{k}_norefine': v for k, v in sa.items()}, **{f'{k}_main': v for k, v in sb.items()},
                             worse_2x=int(np.sum(ea > 2*eb))))
        se = [(nr[k]['arms']['native_frozen'][1].max(), k[1]) for k in keys if 'native_frozen' in nr[k]['arms']]
        top, seed = max(se)
        outliers.append(dict(n=meta['n'], outcome=meta['outcome'], link=meta['link'], max_se=float(top), seed=seed,
                             median_max_se=float(np.median([s for s, _ in se]))))
    out = rl.make_dirs(args.out or rl.results_dir('norefine_v1'))/'posthoc'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'robust.csv', index=False, float_format='%.6g')
    pd.DataFrame(outliers).to_csv(out/'native_outliers.csv', index=False, float_format='%.6g')
    print(f'{len(rows)} rows; {out}')


if __name__ == '__main__':
    main()
