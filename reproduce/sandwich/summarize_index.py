"""Tables of the index-term test: index_v1 (safeguard_v1's saved fits, 270 cells) and joint_v1
(design joint_dep, 36 cells), arms fixed, both and both_index; and the NHANES table of
inference_v5.

    python reproduce/sandwich/summarize_index.py tables [--runs index_v1 joint_v1]
    python reproduce/sandwich/summarize_index.py nhanes

tables  results/sandwich/link_update/checks/index_term/tables/ (columns as in main/tables):
    coverage.csv    coverage and its MCSE over all R datasets (a failed arm counts as not covered)
    sesd.csv        mean SE, SD of the estimates, SE/SD and its MCSE
    estimation.csv  bias, SD and RMSE of the estimates, with MCSEs for bias and RMSE
    length.csv      mean interval length and the paired ratio to `both`, with MCSEs
    paired.csv      both_index against both on the same datasets: coverage difference (points)
                    with its paired MCSE, and the ratio of mean SEs
    failures.csv    per cell and arm: datasets, ok, reduced rank, failed; failures by reason
                    (condition limit = 'ill-conditioned information'); datasets with a dropped
                    column and the number of dropped columns; fits that failed
    Targets: beta1-beta8, gamma1-gamma3, beta_sum, gamma_par, gamma_perp (joint_dep: the
    coordinates and beta_sum only).
nhanes  results/sandwich/link_update/checks/index_term/tables/nhanes_index.csv from inference_v5's
        nhanes_inference.csv (checks/index_term/nhanes/tables/): the 20 AdamW fits (route A) under `both`
        and `both_index`, per coefficient: the mean estimate (beta: the mean vector rescaled to
        unit norm, its SEs divided by the same norm), W = mean squared SE, B = variance across
        fits, the combined SE sqrt(W + (1 + 1/m) B) (Rubin's rule) and estimate +- 1.96 combined
        SE. Rows in the order of the NHANES table; columns <arm>_Est, _SE, _LB, _UB, _within_SE
        (sqrt W) and _between_SD (sqrt B).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/'python'), str(HERE)]

import results_layout as rl  # noqa: E402
import summarize_core as sc  # noqa: E402

ARMS = ['fixed', 'both', 'both_index']
COORDS = [f'beta{i}' for i in range(1, 9)]+[f'gamma{i}' for i in range(1, 4)]
TARGETS = COORDS+['beta_sum', 'gamma_par', 'gamma_perp']
JOINT_TARGETS = COORDS+['beta_sum']
OUT = rl.results_dir('index_v1')


def dropped_count(a):
    d = a.get('dropped')
    return len(d) if isinstance(d, (list, tuple)) else int(d or 0)


def failures_rows(meta, rows):
    out = []
    for arm in ARMS:
        st = [((r.get('arms') or {}).get(arm) or {}) for r in rows]
        reasons = Counter(a.get('reason') for a in st if a.get('status') == 'failed')
        out.append(dict(meta, arm=arm, R=len(rows), fit_failed=sum(r.get('fit_status') != 'ok' for r in rows),
                        ok=sum(a.get('status') == 'ok' for a in st),
                        reduced_rank=sum(a.get('status') == 'reduced_rank' for a in st),
                        failed=sum(a.get('status') == 'failed' for a in st),
                        condition_limit=reasons.get('ill-conditioned information', 0),
                        indefinite=reasons.get('indefinite information', 0),
                        other_failures=sum(v for k, v in reasons.items()
                                           if k not in ('ill-conditioned information', 'indefinite information')),
                        datasets_with_dropped=sum(dropped_count(a) > 0 for a in st),
                        dropped_columns=sum(dropped_count(a) for a in st),
                        reasons=json.dumps(dict(reasons), sort_keys=True) if reasons else ''))
    return out


def sd_values(arm, target):
    est, _, _, ok = arm.target_arrays(target)
    v = est[ok]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def run_tables(root, run_id):
    manifest = json.loads((root/run_id/'manifest.json').read_text())
    seeds = next(iter(manifest['studies'].values()))['seeds']
    cov, sesd, est, length, fail, paired = [], [], [], [], [], []
    for rows in sc.stream_cells(root/run_id/'records.jsonl'):
        sc.check_seeds(rows, seeds, run_id)
        meta = dict(design=rows[0]['design'], link=rows[0]['link'], outcome=rows[0]['outcome'],
                    width=rows[0]['width'], n=rows[0]['n'])
        targets = JOINT_TARGETS if meta['design'] == 'joint_dep' else TARGETS
        arms, _ = sc.core_arms(rows, ARMS)
        arms = {a: arms[a] for a in ARMS}
        c, l_, e, s = sc.cell_tables(meta, arms, len(rows), {})
        keep = lambda table: [r for r in table if r['target'] in targets]
        cov += keep(c)
        length += keep(l_)
        sesd += keep(s)
        for r in keep(e):
            r['sd'] = sd_values(arms[r['arm']], r['target'])
            est.append(r)
        fail += failures_rows(meta, rows)
        for target in targets:
            a, b = sc.coverage_psi(arms['both_index'], target), sc.coverage_psi(arms['both'], target)
            d = a[0]-b[0]
            sa, sb = arms['both_index'].target_arrays(target)[1], arms['both'].target_arrays(target)[1]
            paired.append(dict(meta, target=target, R=len(rows), coverage_both=float(b[0].mean()),
                               coverage_both_index=float(a[0].mean()), diff_points=100*float(d.mean()),
                               diff_mcse_points=100*sc.mcse(d), se_ratio=float(np.nanmean(sa)/np.nanmean(sb))))
        print(f'{run_id} {meta["design"]} n={meta["n"]} {meta["outcome"]} {meta["link"]}: {len(rows)}', flush=True)
    return cov, sesd, est, length, fail, paired


def cmd_tables(args):
    root = Path(args.root)
    out = rl.make_dirs(args.out or OUT)
    tables = dict(coverage=[], sesd=[], estimation=[], length=[], failures=[], paired=[])
    for run_id in args.runs:
        for name, part in zip(tables, run_tables(root, run_id)):
            tables[name] += part
    order = ['design', 'link', 'outcome', 'width', 'n']
    for name, rows in tables.items():
        frame = pd.DataFrame(rows)
        first = [c for c in order+['arm', 'target'] if c in frame]
        if name == 'estimation':
            first += ['n_valid', 'bias', 'bias_mcse', 'sd', 'rmse', 'rmse_mcse']
        frame = frame[first+[c for c in frame.columns if c not in first]]
        frame.to_csv(out/'tables'/f'{name}.csv', index=False, float_format='%.6g')
    print(f'tables in {out/"tables"}')


def cmd_nhanes(args):
    out = rl.make_dirs(args.out or OUT)
    inf = pd.read_csv(Path(args.nhanes)/'tables'/'nhanes_inference.csv')
    a = inf[(inf.route == 'A') & inf.method.isin(['both', 'both_index']) & inf.kind.isin(['beta', 'gamma'])]
    names = list(dict.fromkeys(a.parameter))
    table = pd.DataFrame(index=names)
    for arm in ('both', 'both_index'):
        d = a[a.method == arm]
        est = d.pivot_table(index='seed', columns='parameter', values='estimate')[names]
        se = d.pivot_table(index='seed', columns='parameter', values='se')[names]
        m = len(est)
        beta = [p for p in names if (d[d.parameter == p].kind == 'beta').all()]
        mean = est.mean()
        W, B = (se**2).mean(), est.var(ddof=1)
        norm = float(np.linalg.norm(mean[beta]))
        mean[beta] = mean[beta]/norm
        W[beta], B[beta] = W[beta]/norm**2, B[beta]/norm**2
        combined = np.sqrt(W+(1+1/m)*B)
        table[f'{arm}_Est'] = mean
        table[f'{arm}_SE'] = combined
        table[f'{arm}_LB'] = mean-1.959964*combined
        table[f'{arm}_UB'] = mean+1.959964*combined
        table[f'{arm}_within_SE'] = np.sqrt(W)
        table[f'{arm}_between_SD'] = np.sqrt(B)
        table[f'{arm}_fits'] = m
    table.index.name = 'parameter'
    table.to_csv(out/'tables'/'nhanes_index.csv', float_format='%.6g')
    print(table.round(4).to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(sc.OUTPUT))
    parser.add_argument('--out', default=None)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('tables')
    p.add_argument('--runs', nargs='+', default=['index_v1', 'joint_v1'])
    p = sub.add_parser('nhanes')
    p.add_argument('--nhanes', default=str(OUT/'nhanes'))
    args = parser.parse_args(argv)
    dict(tables=cmd_tables, nhanes=cmd_nhanes)[args.command](args)


if __name__ == '__main__':
    main()
