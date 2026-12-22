"""Post hoc (written after the core_v1 results): how many AdamW pilots' frozen correction stopped short.

The frozen correction (core/src/neuralplsi.cpp, frozen_correction) takes Newton steps on beta and
gamma with the network held fixed, each halved until the loss falls. It stops when no coordinate
moves by more than 1e-8 or the loss falls by less than a relative 1e-12, after 50 iterations, or when
no halved step lowers the loss. The package's frozen sandwich at the corrected fit (native.json)
then reports the Newton step that remains, in SE units: newton_beta and newton_gamma, the largest
|step| / SE over beta's and over gamma's coordinates. remaining = max(newton_beta, newton_gamma).
It also reports min_eigenvalue, the eigenvalue of that Hessian (beta's tangent coordinates and
gamma) nearest zero, found by inverse iteration and signed. min_eigenvalue <= 0 marks a Hessian that
is not positive definite; a negative eigenvalue farther from zero than the smallest positive one
would be missed, so that count is a lower bound.

Per cell, with every dataset in the denominator: datasets, fits that failed, native sandwiches that
failed or are missing, fits that used all 50 iterations, fits with remaining above 0.01, 0.1 and 1 SE,
fits with min_eigenvalue <= 0, fits with any of these (at the cap, remaining above 0.01 SE or
min_eigenvalue <= 0), and quantiles of remaining and of the iterations. The last rows total by n over
the independent design, by n over all designs, and overall.

Usage: posthoc_correction.py RUN (streams output/sandwich/link_update/RUN/records.jsonl and writes
posthoc_correction_RUN.csv next to it). Standard library only.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAP = 50
THRESHOLDS = (0.01, 0.1, 1.0)
CELL = ('n', 'outcome', 'link', 'design')


def quantile(values, q):
    if not values:
        return math.nan
    values = sorted(values)
    pos = q*(len(values)-1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo]+(values[hi]-values[lo])*(pos-lo)


def summarize(key, recs):
    remaining = [r['remaining'] for r in recs if r['remaining'] is not None]
    iterations = [r['iterations'] for r in recs if r['iterations'] is not None]
    row = dict(zip(CELL, key), datasets=len(recs),
               fit_failed=sum(r['fit_status'] != 'ok' for r in recs),
               native_failed_or_missing=sum(r['remaining'] is None for r in recs),
               iterations_at_cap=sum(i >= CAP for i in iterations),
               iterations_median=quantile(iterations, .5), iterations_max=max(iterations, default=math.nan))
    eigen = [r['eigenvalue'] for r in recs if r['eigenvalue'] is not None]
    for t in THRESHOLDS:
        row[f'remaining_above_{t:g}'] = sum(v > t for v in remaining)
    row.update(remaining_median=quantile(remaining, .5), remaining_q99=quantile(remaining, .99),
               remaining_max=max(remaining, default=math.nan),
               eigenvalue_nonpositive=sum(v <= 0 for v in eigen), eigenvalue_min=min(eigen, default=math.nan),
               any_flag=sum((r['iterations'] or 0) >= CAP or (r['remaining'] or 0) > THRESHOLDS[0]
                            or (r['eigenvalue'] is not None and r['eigenvalue'] <= 0) for r in recs))
    return row


def main(run):
    path = ROOT/'output'/'sandwich'/'link_update'/run/'records.jsonl'
    cells = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            native = r.get('native') or {}
            ok = native.get('status') == 'ok' and native.get('newton_beta') is not None
            cells[tuple(r[k] for k in CELL)].append(dict(
                fit_status=r.get('fit_status'), iterations=r.get('correction_iterations'),
                remaining=max(native['newton_beta'], native['newton_gamma']) if ok else None,
                eigenvalue=native.get('min_eigenvalue') if ok else None))
    rows = [summarize(key, recs) for key, recs in sorted(cells.items())]
    by_n, by_n_independent = defaultdict(list), defaultdict(list)
    for key, recs in cells.items():
        by_n[key[0]] += recs
        if key[3] == 'independent':
            by_n_independent[key[0]] += recs
    rows += [summarize((n, 'all', 'all', 'independent'), recs) for n, recs in sorted(by_n_independent.items())]
    rows += [summarize((n, 'all', 'all', 'all'), recs) for n, recs in sorted(by_n.items())]
    rows.append(summarize(('all', 'all', 'all', 'all'), [r for recs in cells.values() for r in recs]))
    out = path.parent/f'posthoc_correction_{run}.csv'
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total = rows[-1]
    print(f'{out}: {total["datasets"]} datasets; at the cap {total["iterations_at_cap"]}; remaining above '
          + ', '.join(f'{t:g} SE {total[f"remaining_above_{t:g}"]}' for t in THRESHOLDS)
          + f'; min_eigenvalue <= 0 {total["eigenvalue_nonpositive"]}; any {total["any_flag"]}'
          + f'; native failed or missing {total["native_failed_or_missing"]}; fits failed {total["fit_failed"]}')


if __name__ == '__main__':
    for run_id in sys.argv[1:] or ['core_v1']:
        main(run_id)
