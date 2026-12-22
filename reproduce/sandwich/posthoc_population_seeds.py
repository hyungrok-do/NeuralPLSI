"""Post hoc (2026-12-17), acceptance test 6 recheck: population MC (link_population_mc.overlap_unit, unchanged) for the four
normal/independent binary and Cox cells, seeds 0-19, locally. Decision rule fixed before running: the
input-arm gamma-target fraction passes if |mean - rank.csv| <= 3 MCSE with the MCSE from 20 seeds."""
import sys, warnings
from multiprocessing import get_context
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import link_population_mc as m  # noqa: E402

def unit(task):
    warnings.filterwarnings('ignore')
    r = m.overlap_unit(task)
    return [dict(outcome=row['outcome'], link=row['link'], seed=row['seed'], K=row['K'], arm=row['arm'],
                 fraction=row['fraction_removed'], trace=row['trace'], trace_fixed=row['trace_fixed'])
            for row in r['rows'] if row['estimator'] == 'jackknife' and row['target'] == 'gamma']

if __name__ == '__main__':
    tasks = [('normal', 'independent', o, l, s, 1_000_000) for o in ('cox', 'binary') for l in ('sigmoid', 'threshold')
             for s in range(20)]
    with get_context('spawn').Pool(5) as pool:
        rows = sum(pool.map(unit, tasks, chunksize=1), [])
    pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
    print('rows', len(rows))
