"""summarize_norefine.py on the tiny core run of test_core_study and a one-cell no-refinement run
of the same datasets: the main tables' columns, the paired comparison and the Newton steps."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import link_design as ld  # noqa: E402
from test_core_study import TINY, core, run  # noqa: E402,F401


def test_no_refinement_summary_pairs_with_the_core_run(core, monkeypatch, tmp_path):
    import summarize_norefine as sn
    root, _ = core
    for cell in (0, 1):
        run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', str(cell))
    run(root, 'validate', '--run-id', 'core', '--require-complete')
    exact = (('route', 'adam_exact_gamma'),)
    cells = dict(TINY, NR=[c+(exact,) for c in TINY['U'] if c[4] == 'independent'])
    monkeypatch.setattr(ld, 'cells', lambda study: cells[study])
    run(root, 'manifest', '--run-id', 'nr', '--studies', 'NR', '--start', '0', '--stop', '3')
    run(root, 'run', '--run-id', 'nr', '--study', 'NR', '--cell', '0')
    run(root, 'validate', '--run-id', 'nr', '--require-complete')
    out = tmp_path/'nr'
    sn.main(['--root', str(root), '--run-id', 'nr', '--compare', 'core', '--out', str(out)])
    main = pd.read_csv(out/'tables'/'coverage.csv')
    assert set(main.R) == {3} and {'native_frozen', 'fixed', 'both', 'both_full6'} <= set(main.arm)
    paired = pd.read_csv(out/'tables'/'paired.csv')
    assert set(paired.arm) == {'native_frozen', 'fixed', 'both', 'both_full6'} and set(paired.R) == {3}
    row = paired[(paired.arm == 'both') & (paired.target == 'beta1')].iloc[0]
    assert abs(row.coverage-row.coverage_compared-row.coverage_diff) < 1e-12
    newton = pd.read_csv(out/'tables'/'newton.csv')
    assert len(newton) == 1 and newton.newton_beta_n.iloc[0] == 3 and newton.newton_beta_max.iloc[0] > 0
    assert (out/'tables'/'summary.md').read_text().startswith('# nr against core')
    import posthoc_norefine_naive as pnn
    pnn.main(['--root', str(root), '--run-id', 'nr', '--tables', str(out/'tables'), '--out', str(out/'unrefined_interval.csv')])
    naive = pd.read_csv(out/'unrefined_interval.csv')
    report = json.loads((out/'unrefined_interval.json').read_text())
    assert list(naive.columns) == pnn.COLUMNS and len(naive) == 16 and set(naive.R) == {3}
    assert report['checked'] == 3 and report['failed'] == 0 and report['fixed_cov_rebuilt_max_relative_diff'] < 1e-10
    assert report['gamma0_vs_fixed_minus_step_max_diff'] < 1e-6 and report['native_frozen']['rows_compared'] >= 11
    assert report['native_frozen']['bias_max_diff'] < 1e-5 and report['native_frozen']['sd_max_relative_diff'] < 1e-4
    assert not naive[['coverage', 'bias', 'sd', 'mean_se', 'se_sd']].isna().any().any()
    import posthoc_norefine as pn
    pn.main(['--root', str(root), '--run-id', 'nr', '--compare', 'core', '--n', '300', '--out', str(out)])
    robust = pd.read_csv(out/'posthoc'/'robust.csv')
    assert len(robust) == 4 and set(robust.datasets) == {3}
    both = robust[robust.arm == 'both'].iloc[0]
    assert both.rmse_main > 0 and both.median_error_norefine > 0
    assert len(pd.read_csv(out/'posthoc'/'native_outliers.csv')) == 1
