"""core_v1 (Study U) and its checks fullbatch_v1 and bootgrid_v1, on tiny fits: the cell
grid and reuse map of the plan, reused seeds read in place (never refit, never written),
the reuse check, link errors, the merged validation, the full-batch driver's rotated
contrast SEs and the bootstrap's pairing with core and source pilots."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402

PLAN_NEW = {500: (1500, 18000), 1000: (1500, 18000), 2000: (1500, 15600), 5000: (4500, 18000),
            20000: (2700, 18000), 100000: (1500, 15600)}


def run(root, *args):
    le.main(['--root', str(root)]+list(args))


def snapshot(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(directory).rglob('*')) if p.is_file()}


def test_core_cells_match_the_plan():
    import link_bootstrap as lb
    import link_fullbatch as lf
    cells = [ld.cell_dict('U', t) for t in range(len(ld.cells('U')))]
    assert len(cells) == 270 and len({c['cell_id'] for c in cells}) == 270
    new, reused = Counter(), Counter()
    for c in cells:
        group = 'independent' if c['design'] == 'independent' else 'dependence'
        new[(c['n'], group)] += sum(ld.core_source(c, s) is None for s in range(500))
        for seg in c['sources']:
            reused[(seg['scores_run'], seg['study'])] += seg['seeds'][1]-seg['seeds'][0]
            assert seg['cell_id'] == c['cell_id']
    assert {n: (new[(n, 'independent')], new[(n, 'dependence')]) for n in ld.CORE_N} == PLAN_NEW
    assert sum(new.values()) == 116400 and sum(reused.values()) == 18600
    assert reused == {('smalln_v1', 'N'): 9000, ('proj_v1', 'G'): 2400, ('proj_v1', 'F'): 1200,
                      ('proj_v1', 'FC'): 1200, ('proj_v1', 'B'): 1600, ('dep_v1', 'D'): 3200}
    # memory groups: consecutive tasks by n
    assert {c['n'] for c in cells[:135]} == {500, 1000, 2000} and {c['n'] for c in cells[135:225]} == {5000, 20000}
    assert {c['n'] for c in cells[225:]} == {100000}
    # every reused cell exists in its source study with the same id
    for c in cells:
        for seg in c['sources']:
            ids = {ld.cell_dict(seg['study'], t)['cell_id'] for t in range(len(ld.cells(seg['study'])))}
            assert c['cell_id'] in ids
    assert le.score_hash('U') == {'independent': le.score_hash('N'), 'dependence': le.score_hash('D')}
    boot = lb.core_boot_cells(cells)
    assert len(boot) == 27 and boot[25]['cell_id'] == 'n2000_w32_cox_sigmoid_independent'
    full = lf.fullbatch_cells(cells)
    assert len(full) == 45 and full[43]['cell_id'] == 'n20000_w32_cox_sigmoid_independent'
    assert {c['n'] for c in full[36:]} == {20000} and max(c['n'] for c in full[:36]) == 5000


TINY = {'N': [(300, 4, 'binary', 'sigmoid', 'independent')],
        'U': [(300, 4, 'binary', 'sigmoid', 'independent'), (300, 4, 'cox', 'linear', 'even_dep')]}


@pytest.fixture
def core(monkeypatch, tmp_path):
    """A source run (study N, seeds 0-1) and a core run whose first cell reuses it."""
    monkeypatch.setattr(ld, 'cells', lambda study: TINY[study])
    monkeypatch.setattr(le, 'TRAIN', dict(le.TRAIN, max_iter=3))
    monkeypatch.setattr(le, 'STABILITY', dict(points=8001, seeds=[1]))
    monkeypatch.setattr(ld, 'core_sources', lambda cell: [
        dict(pilot_run='src', scores_run='src', study='N', cell_id=ld.cell_id(cell), seeds=[0, 2])]
        if cell['outcome'] == 'binary' and cell['study'] == 'U' else [])
    root = tmp_path/'runs'
    run(root, 'manifest', '--run-id', 'src', '--studies', 'N', '--start', '0', '--stop', '2')
    run(root, 'run', '--run-id', 'src', '--study', 'N', '--cell', '0')
    fits = []
    original = le.fit_pilot

    def counted(cell, *args):
        fits.append(cell['cell_id'])
        return original(cell, *args)
    monkeypatch.setattr(le, 'fit_pilot', counted)
    run(root, 'manifest', '--run-id', 'core', '--studies', 'U', '--start', '0', '--stop', '3')
    return root, fits


def test_core_reuses_source_pilots_and_validates(core):
    root, fits = core
    before = snapshot(root/'src')
    run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', '0')
    run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', '1')
    assert fits == ['n300_w4_binary_sigmoid_independent'] + ['n300_w4_cox_linear_even_dep']*3
    assert snapshot(root/'src') == before
    manifest = le.load_manifest(root, 'core')
    cell0, cell1 = manifest['studies']['U']['cells']
    reused = le.seed_dir(root, 'core', 'U', cell0, 0)
    assert sorted(p.name for p in reused.iterdir()) == ['link.json']
    link = json.loads((reused/'link.json').read_text())
    assert link['status'] == 'ok' and link['reuse']['score_hash_equal'] and link['link']['points'] == 666
    new = json.loads((le.seed_dir(root, 'core', 'U', cell0, 2)/'link.json').read_text())
    assert new['status'] == 'ok' and not new['reused']
    h = le.score_hash('U')
    shape = json.loads((le.seed_dir(root, 'core', 'U', cell1, 0)/f'scores.{h["dependence"]}.json').read_text())
    assert 'both_shape' in shape['arms']
    plain = json.loads((le.seed_dir(root, 'core', 'U', cell0, 2)/f'scores.{h["independent"]}.json').read_text())
    assert 'both_shape' not in plain['arms'] and set(plain['arms']) == set(le.ARMS2)
    run(root, 'reuse-check', '--run-id', 'core')
    check = json.loads((root/'core'/'reuse_check.json').read_text())
    assert check['all_passed'] and check['checked'] == 2 and check['max_estimate'] == 0 and check['max_se'] == 0
    run(root, 'validate', '--run-id', 'core', '--require-complete', '--workers', '2')
    report = json.loads((root/'core'/'validation.json').read_text())
    counts = report['studies']['U']
    assert counts['expected'] == 6 and counts['reused'] == 2 and counts['link_ok'] == 6 and counts['fit_ok'] == 6
    assert report['code_versions'] == 1 and report['files'] == dict(records=6, diagnostics=6)
    rows = [json.loads(line) for line in (root/'core'/'records.jsonl').read_text().splitlines()]
    assert [(r['task'], r['seed']) for r in rows] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert [r['source'] is not None for r in rows] == [True, True, False, False, False, False]
    assert all(r['link_error']['d'] >= 0 and r['link_status'] == 'ok' for r in rows) and 'both_shape' in rows[3]['arms']
    # the reused record is the source's record
    src_cell = le.load_manifest(root, 'src')['studies']['N']['cells'][0]
    stored = json.loads((le.seed_dir(root, 'src', 'N', src_cell, 1)/f'scores.{h["independent"]}.json').read_text())
    assert rows[1]['arms']['both']['beta'] == stored['arms']['both']['beta']


def test_core_reuse_check_catches_a_changed_source(core):
    root, _ = core
    src_cell = le.load_manifest(root, 'src')['studies']['N']['cells'][0]
    d = le.seed_dir(root, 'src', 'N', src_cell, 1)
    fit = json.loads((d/'fit.json').read_text())
    fit['data_fingerprint'] = '0'*64
    (d/'fit.json').write_text(json.dumps(fit))
    with pytest.raises(SystemExit):
        run(root, 'reuse-check', '--run-id', 'core')
    check = json.loads((root/'core'/'reuse_check.json').read_text())
    assert check['passed'] == 1 and 'data_fingerprint differs' in check['failures'][0]['problem']
    run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', '0')
    with pytest.raises(SystemExit):
        run(root, 'validate', '--run-id', 'core', '--tasks', '0', '--require-complete')
    report = json.loads((root/'core'/'validation.json').read_text())
    assert report['studies']['U']['reuse_failed'] == 1


def test_fullbatch_and_bootstrap_pair_with_core(core, monkeypatch):
    import link_bootstrap as lb
    import link_fullbatch as lf
    root, _ = core
    for cell in (0, 1):
        run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', str(cell))
    monkeypatch.setattr(lf, 'fullbatch_cells', lambda cells: cells)
    monkeypatch.setattr(lf, 'LBFGS', dict(lf.LBFGS, max_iter=50))
    full = lambda *args: lf.main(['--root', str(root)]+list(args))
    full('manifest', '--run-id', 'fb', '--core-run', 'core', '--stop', '3')
    full('run', '--run-id', 'fb', '--cell', '0')
    full('run', '--run-id', 'fb', '--cell', '1', '--seeds', '0')
    full('validate', '--run-id', 'fb', '--cells', '0')
    report = json.loads((root/'fb'/'validation.json').read_text())
    counts = report['cells']['n300_w4_binary_sigmoid_independent']
    assert counts['ok'] == 3 and counts['core_compared'] == 3 and counts['data_mismatch'] == 0 and report['complete']
    rows = [json.loads(line) for line in (root/'fb'/'records.jsonl').read_text().splitlines()]
    for row in rows:
        full_arm = row['lbfgs_full']
        assert full_arm['status'] == 'ok' and set(full_arm['contrasts']) == set(ld.CONTRASTS)
        assert full_arm['rotation']['status'] == 'ok'
        assert abs(full_arm['rotation']['trace_rel_gamma']) < 1e-3
        assert row['plsi']['status'] == 'ok' and row['plsi']['link']['d'] >= 0 and row['lbfgs']['link']['d'] >= 0
    monkeypatch.setattr(lb, 'core_boot_cells', lambda cells: cells)
    boot = lambda *args: lb.main(['--root', str(root)]+list(args))
    boot('manifest', '--run-id', 'bg', '--core-run', 'core', '--replicates', '3', '--stop', '3')
    boot('run', '--run-id', 'bg', '--cell', '0')
    boot('run', '--run-id', 'bg', '--cell', '1', '--seeds', '0', '1', '2')
    boot('validate', '--run-id', 'bg', '--require-complete')
    report = json.loads((root/'bg'/'validation.json').read_text())
    for counts in report['cells'].values():
        assert counts['ok'] == 3 and counts['pilot_compared'] == 3 and counts['pilot_max_diff'] == 0
    assert report['pilot_run'] == 'core'
    with pytest.raises(SystemExit):
        boot('manifest', '--run-id', 'bad', '--core-run', 'core', '--pilot-run', 'src')


def test_summary_mcse_matches_a_bootstrap_over_datasets():
    """The plan's per-dataset psi give the delta-method MCSE: compare with a nonparametric
    bootstrap of the datasets for SE/SD, RMSE, the length ratio and the link RMSE."""
    import summarize_core as sc
    rng = np.random.default_rng(0)
    R = 2000
    est = 0.05+0.2*rng.standard_normal(R)
    se = 0.2*(1+0.15*rng.standard_normal(R))+0.05*(est-0.05)**2
    se_b = se*(1.1+0.05*rng.standard_normal(R))
    d = rng.gamma(2.0, 0.01, R)
    ratio, psi = sc.ratio_psi(est, se)
    rmse, psi_r = sc.rmse_psi(est)
    mL, mb = se.mean(), se_b.mean()
    psi_l = (se-mL)/mb-(mL/mb**2)*(se_b-mb)
    link = sc.link_rows({}, 'x', d)[0]
    boots = {k: [] for k in ('ratio', 'rmse', 'length', 'link')}
    for _ in range(1000):
        i = rng.integers(0, R, R)
        boots['ratio'].append(se[i].mean()/est[i].std(ddof=1))
        boots['rmse'].append(np.sqrt(np.mean(est[i]**2)))
        boots['length'].append(se[i].mean()/se_b[i].mean())
        boots['link'].append(np.sqrt(d[i].mean()))
    for name, value in (('ratio', sc.mcse(psi)), ('rmse', sc.mcse(psi_r)), ('length', sc.mcse(psi_l)),
                        ('link', link['rmse_mcse'])):
        assert np.isclose(value, np.std(boots[name]), rtol=0.1, atol=0), name
    assert np.isclose(ratio, se.mean()/est.std(ddof=1)) and np.isclose(rmse, np.sqrt(np.mean(est**2)))


def test_summarize_core_end_to_end(core, monkeypatch, tmp_path):
    import link_bootstrap as lb
    import link_fullbatch as lf
    import summarize_core as sc
    root, _ = core
    for cell in (0, 1):
        run(root, 'run', '--run-id', 'core', '--study', 'U', '--cell', str(cell))
    run(root, 'validate', '--run-id', 'core', '--require-complete')
    monkeypatch.setattr(lf, 'fullbatch_cells', lambda cells: [c for c in cells if c['design'] == 'independent'])
    monkeypatch.setattr(lf, 'LBFGS', dict(lf.LBFGS, max_iter=50))
    lf.main(['--root', str(root), 'manifest', '--run-id', 'fb', '--core-run', 'core', '--stop', '3'])
    lf.main(['--root', str(root), 'run', '--run-id', 'fb', '--cell', '0'])
    lf.main(['--root', str(root), 'validate', '--run-id', 'fb', '--require-complete'])
    monkeypatch.setattr(lb, 'core_boot_cells', lambda cells: [c for c in cells if c['design'] == 'independent'])
    lb.main(['--root', str(root), 'manifest', '--run-id', 'bg', '--core-run', 'core', '--replicates', '3', '--stop', '3'])
    lb.main(['--root', str(root), 'run', '--run-id', 'bg', '--cell', '0'])
    lb.main(['--root', str(root), 'validate', '--run-id', 'bg', '--require-complete'])
    out = tmp_path/'tables'
    sc.main(['--root', str(root), '--run-id', 'core', '--fullbatch', 'fb', '--bootstrap', 'bg', '--out', str(out)])
    import pandas as pd
    cov = pd.read_csv(out/'tables'/'coverage.csv')
    assert set(cov.R) == {3} and {'lbfgs_full', 'native_frozen', 'both', 'both_shape'} <= set(cov.arm)
    assert set(cov.link) == {'sigmoid', 'linear'}
    assert 'plsi' not in set(cov.arm)                                   # estimation only
    assert not cov[(cov.arm == 'native_frozen') & cov.target.isin(list(ld.CONTRASTS))].shape[0]
    assert cov[(cov.arm == 'lbfgs_full') & (cov.target == 'gamma_par')].shape[0] == 1   # one per full-batch cell
    # a failed arm stays in the denominator as a miss
    failed = json.loads((root/'core'/'records.jsonl').read_text().splitlines()[4])['arms']['both_full10']['status']
    row = cov[(cov.arm == 'both_full10') & (cov.target == 'beta1') & (cov.link == 'linear')].iloc[0]
    assert row.n_failed == (1 if failed == 'failed' else 0)
    est = pd.read_csv(out/'tables'/'estimation.csv')
    assert {'adamw_pilot', 'lbfgs_full', 'plsi'} <= set(est[est.target == 'link'].arm)
    assert (pd.read_csv(out/'tables'/'length.csv').query("arm == 'both'").ratio_to_both == 1).all()
    boot = pd.read_csv(out/'tables'/'bootstrap.csv')
    assert set(boot.arm) == {'bootstrap_percentile', 'bootstrap_boot_wald'} and set(boot.R) == {3}
    paired = pd.read_csv(out/'tables'/'bootstrap_paired.csv')
    assert {'both', 'fixed', 'both_full6', 'native_frozen'} == set(paired.compared_with)
    for name in ('sesd.csv', 'diagnostics.csv', 'selection.csv', 'failures.csv', 'decomposition.csv', 'summary.md'):
        assert (out/'tables'/name).exists(), name
    sc.main(['--out', str(out), '--figures-only'])
    assert (out/'figures'/'coverage_independent.pdf').exists() and (out/'figures'/'coverage_dependence_gamma_perp.pdf').exists()
