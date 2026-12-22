"""safeguard_v1 (link_safeguard.py) on the tiny core run of test_core_study: every dataset's
saved pilot is tested in place (reused seeds read from their source run), the failing
independent-design datasets are re-refined and scored by the core pipeline, and the merged
run is core_v1's records with only those rows replaced, readable by summarize_core."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import link_experiment as le  # noqa: E402
import link_safeguard as ls  # noqa: E402
from test_core_study import core, run, snapshot  # noqa: E402,F401


def test_safeguard_tests_re_refines_and_merges(core, monkeypatch, tmp_path):
    import summarize_core as sc
    root, _ = core
    for cell in (0, 1):
        run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', str(cell))
    run(root, 'validate', '--run-id', 'core', '--require-complete')
    monkeypatch.setattr(ls, 'SOURCE', 'core')
    monkeypatch.setattr(ls, 'RUN_ID', 'sg')
    safeguard = lambda *args: ls.main(['--root', str(root)]+list(args))
    safeguard('manifest')
    safeguard('identity', '--seeds', '3')                 # the same engine here: every fit identical
    identity = [json.loads(line) for line in (root/'sg'/'identity.jsonl').read_text().splitlines()]
    assert len(identity) == 3 and all(r['identical'] and r['max_coef_diff'] == 0 for r in identity)
    before = {name: snapshot(root/name) for name in ('src', 'core')}
    for task in (0, 1):
        safeguard('check', '--task', str(task))
    rows = ls.check_rows(root)
    assert [(r['task'], r['seed'], r['status']) for r in rows] == [(t, s, 'ok') for t in (0, 1) for s in range(3)]
    assert [r['source'].split('/')[0] for r in rows] == ['src', 'src', 'core', 'core', 'core', 'core']
    for r in rows:
        assert r['positive_definite'] in (True, False) and r['remaining_newton_beta'] >= 0
    # Whatever the tiny fits give, re-refine one independent dataset that is not reused (seed 2)
    # and one dependence-design dataset (even_dep seed 0).
    forced = {('n300_w4_binary_sigmoid_independent', 2), ('n300_w4_cox_linear_even_dep', 0)}
    monkeypatch.setattr(ls, 'check_rows', lambda root_: [
        dict(r, refinement_converged=False) if (r['cell_id'], r['seed']) in forced else r for r in rows])
    todo = ls.failing(ls.check_rows(root))
    assert [(r['cell_id'], r['seed']) for r in todo] == [('n300_w4_binary_sigmoid_independent', 2),
                                                         ('n300_w4_cox_linear_even_dep', 0)]
    safeguard('refine')
    d = root/'sg'/'U'/'n300_w4_binary_sigmoid_independent'/'2'
    fit = json.loads((d/'fit.json').read_text())
    assert fit['status'] == 'ok' and fit['engine_sha256'] == le.engine_sha()
    assert fit['fit_diagnostics']['restarts'] in range(4) and fit['fit_diagnostics']['refinement_converged']
    h = le.score_hash('U')['independent']
    assert json.loads((d/f'scores.{h}.json').read_text())['status'] == 'ok'
    assert sorted(p.name for p in (root/'sg'/'U').iterdir()) == ['n300_w4_binary_sigmoid_independent',
                                                                 'n300_w4_cox_linear_even_dep']
    dep = root/'sg'/'U'/'n300_w4_cox_linear_even_dep'/'0'
    hd = le.score_hash('U')['dependence']
    assert json.loads((dep/f'scores.{hd}.json').read_text())['status'] == 'ok'
    assert {name: snapshot(root/name) for name in ('src', 'core')} == before      # the sources are only read
    safeguard('refine')                                                           # resumable: nothing refitted
    assert json.loads((d/'fit.json').read_text()) == fit
    safeguard('merge')
    old = (root/'core'/'records.jsonl').read_text().splitlines()
    new = (root/'sg'/'records.jsonl').read_text().splitlines()
    assert len(new) == len(old) == 6
    changed = [i for i in range(6) if new[i] != old[i]]
    assert changed == [2, 3]
    record = json.loads(new[2])
    assert record['safeguard']['re_refined'] and record['model_sha256'] == fit['model_sha256']
    assert record['safeguard']['source_model_sha256'] == json.loads(old[2])['model_sha256']
    assert np.allclose(record['native']['beta'], fit['beta'])
    diag_old = (root/'core'/'diagnostics.jsonl').read_text().splitlines()
    diag_new = (root/'sg'/'diagnostics.jsonl').read_text().splitlines()
    # only the re-refined dataset's row can change (a re-refinement that returns the same pilot
    # gives the same diagnostics)
    assert all(diag_new[i] == diag_old[i] for i in range(6) if i not in (2, 3)) and len(diag_new) == 6
    assert (json.loads(diag_new[2])['cell_id'], json.loads(diag_new[2])['seed']) == ('n300_w4_binary_sigmoid_independent', 2)
    report = json.loads((root/'sg'/'validation.json').read_text())
    assert report['complete'] and report['safeguard']['re_refined'] == 2 and report['safeguard']['datasets'] == 6
    assert report['safeguard']['tests']['even_dep']['tested'] == 3
    assert len((root/'sg'/'check.jsonl').read_text().splitlines()) == 6
    ls.main(['--root', str(root), 'table', '--out', str(tmp_path/'safeguard.csv')])
    import pandas as pd
    table = pd.read_csv(tmp_path/'safeguard.csv')
    assert table.tested.sum() == 6 and table.re_refined.sum() == 2 and table.passed_after.sum() == 2
    out = tmp_path/'tables'
    sc.main(['--root', str(root), '--run-id', 'sg', '--fullbatch', '--bootstrap', '--out', str(out)])
    import pandas as pd
    assert set(pd.read_csv(out/'tables'/'coverage.csv').R) == {3}
    # The bootstrap rerun pairs with the re-refined pilot where there is one, core's otherwise
    # (seeds 0-1 of this cell are reused from the source run), and replaces the earlier run's cell.
    import link_bootstrap as lb
    monkeypatch.setattr(lb, 'core_boot_cells', lambda cells: [c for c in cells if c['design'] == 'independent'])
    boot = lambda *args: lb.main(['--root', str(root)]+list(args))
    boot('manifest', '--run-id', 'bg', '--core-run', 'core', '--replicates', '3', '--stop', '3')
    boot('run', '--run-id', 'bg', '--cell', '0')
    boot('validate', '--run-id', 'bg', '--require-complete')
    boot('manifest', '--run-id', 'sgb', '--core-run', 'sg', '--replicates', '3', '--stop', '3', '--cells', '0')
    config = json.loads((root/'sgb'/'manifest.json').read_text())['config']
    cell = config['cells'][0]
    assert [str(lb.pilot_dir(root, config, cell, seed).relative_to(root)).split('/')[0] for seed in range(3)] == \
        ['src', 'src', 'sg']
    boot('run', '--run-id', 'sgb', '--cell', '0')
    boot('validate', '--run-id', 'sgb', '--require-complete')
    counts = json.loads((root/'sgb'/'validation.json').read_text())['cells'][cell['cell_id']]
    assert counts['ok'] == 3 and counts['pilot_compared'] == 3
    sc.main(['--root', str(root), '--run-id', 'sg', '--fullbatch', '--bootstrap', 'bg', 'sgb', '--out', str(out)])
    assert set(pd.read_csv(out/'tables'/'bootstrap.csv').R) == {3}
    # index_v1 (link_index.py) on the safeguarded run: every saved fit located (re-refined, own or
    # reused), checked and scored with fixed, both and both_index; fixed and both reproduce the
    # safeguarded run's numbers on the same fits.
    import link_index as li
    monkeypatch.setattr(li, 'SOURCE', 'sg')
    monkeypatch.setattr(li, 'RUN_ID', 'ix')
    index = lambda *args: li.main(['--root', str(root)]+list(args))
    before = {name: snapshot(root/name) for name in ('src', 'core', 'sg')}
    index('manifest')
    index('expected')
    index('score', '--task', '0', '--seeds', '2')
    index('merge', '--tasks', '0', '--seeds', '2')
    smoke = json.loads((root/'ix'/'validation.smoke.json').read_text())
    assert smoke['datasets'] == 1 and not smoke['problems'] and not smoke['complete']
    for task in (0, 1):
        index('score', '--task', str(task))
    index('merge')
    report = json.loads((root/'ix'/'validation.json').read_text())
    assert report['complete'] and report['datasets'] == 6 and not report['problems']
    assert report['checks']['check1_fixed']['compared'] == 6 and report['checks']['check1_both']['estimate'] < 1e-6
    records = [json.loads(line) for line in (root/'ix'/'records.jsonl').read_text().splitlines()]
    assert {tuple(sorted(r['arms'])) for r in records} == {('both', 'both_index', 'fixed')}
    assert [r['pilot_dir'].split('/')[0] for r in records] == ['src', 'src', 'sg', 'sg', 'core', 'core']
    assert {name: snapshot(root/name) for name in ('src', 'core', 'sg')} == before      # nothing refitted or written
    import summarize_index as sx
    sx.main(['--root', str(root), '--out', str(tmp_path/'ix_tables'), 'tables', '--runs', 'ix'])
    cov = pd.read_csv(tmp_path/'ix_tables'/'tables'/'coverage.csv')
    assert set(cov.arm) == {'fixed', 'both', 'both_index'} and set(cov.R) == {3} and set(cov.target) == set(sx.TARGETS)
    fails = pd.read_csv(tmp_path/'ix_tables'/'tables'/'failures.csv')
    assert len(fails) == 6 and fails.R.sum() == 18 and (fails.ok+fails.reduced_rank+fails.failed == fails.R).all()
    assert {'sd', 'bias', 'rmse'} <= set(pd.read_csv(tmp_path/'ix_tables'/'tables'/'estimation.csv').columns)
    # a missing saved fit stops the run
    (root/'core'/'U'/records[4]['cell_id']/'1'/'fit.json').rename(root/'fit.json.away')
    import pytest
    with pytest.raises(SystemExit):
        index('score', '--task', '1', '--seeds', '1')
