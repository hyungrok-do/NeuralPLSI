"""Study P end to end on tiny fits: rescoring reads the saved pilots in place,
never trains, never writes into the pilot run, reproduces the stored version-1 arms and
counts every missing pilot."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402

TINY = {'A': [(300, 4, 'binary', 'sigmoid', 'independent'), (300, 4, 'cox', 'sigmoid', 'independent')],
        'B': [(300, 4, 'continuous', 'sigmoid', 'even_dep')]}


def run(root, *args):
    le.main(['--root', str(root)]+list(args))


def snapshot(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(directory).rglob('*')) if p.is_file()}


@pytest.fixture
def source(monkeypatch, tmp_path):
    """A pilot run scored with the version-1 methods and keyed with the version-1 data
    version, as main_v1, grid_v1 and cfresh_v1 were."""
    monkeypatch.setattr(ld, 'cells', lambda study: TINY[study])
    monkeypatch.setattr(le, 'TRAIN', dict(le.TRAIN, max_iter=3))
    monkeypatch.setattr(le, 'STABILITY', dict(points=8001, seeds=[1]))
    root = tmp_path/'runs'
    with monkeypatch.context() as m:
        m.setattr(le, 'METHODS', le.METHODS_V1)
        m.setattr(ld, 'DATA_VERSION', ld.DATA_VERSION_1)
        run(root, 'manifest', '--run-id', 'src', '--studies', 'A', 'B', '--start', '0', '--stop', '3')
        for study, cells in TINY.items():
            for cell in range(len(cells)):
                run(root, 'run', '--run-id', 'src', '--study', study, '--cell', str(cell))

    def forbidden(*args):
        raise AssertionError('a rescoring study trained a model')
    monkeypatch.setattr(le, 'fit_pilot', forbidden)
    return root


def test_rescoring_reads_pilots_in_place_and_reproduces_version_one(source):
    root = source
    before = snapshot(root/'src')
    run(root, 'manifest', '--run-id', 'proj', '--pilot-run', 'src', '--studies', 'A', 'B')
    manifest = le.load_manifest(root, 'proj')
    assert manifest['studies']['A']['pilot_run'] == 'src'
    assert manifest['studies']['A']['methods'] == le.METHODS['A']
    assert manifest['common']['data_version'] == ld.DATA_VERSION_1
    for study, cells in TINY.items():
        for cell in range(len(cells)):
            run(root, 'score-only', '--run-id', 'proj', '--study', study, '--cell', str(cell),
                '--pilot-run', 'src', '--score-version', 'link_update/3')
    assert snapshot(root/'src') == before                     # nothing written into the pilot run
    produced = {p.name for p in (root/'proj').rglob('*') if p.is_file()}
    assert not produced & {'fit.json', 'pilot.model', 'pilot.npz', 'native.json'}
    run(root, 'validate', '--run-id', 'proj', '--require-complete')
    report = json.loads((root/'proj'/'validation.json').read_text())
    for study in TINY:
        reg = report['studies'][study]['regression']
        assert reg['passed'] and reg['compared'] == 3*len(TINY[study]) and reg['max_estimate'] == 0
    rows = [json.loads(line) for line in (root/'proj'/'records.jsonl').read_text().splitlines()]
    assert len(rows) == 9 and all(r['fit_status'] == 'ok' for r in rows)
    row = rows[0]
    assert set(row['arms']) == set(le.METHODS['A']) and 'cov' not in row['arms']['both']
    assert set(row['arms']['both']['contrasts']) == set(ld.CONTRASTS)
    assert set(row['pairs']) == {'spline6', 'dspline6', 'full6'} and row['regression']['max_se'] == 0
    assert row['arms']['auto']['selected'] in ('both', 'both_spline6', 'both_dspline6', 'both_full6')
    b_row = [r for r in rows if r['study'] == 'B'][0]
    assert 'both_shape' in b_row['arms']
    diag = [json.loads(line) for line in (root/'proj'/'diagnostics.jsonl').read_text().splitlines()]
    assert all(d['status'] == 'ok' for d in diag) and 'O' in diag[0]['arms']['both_spline6']


def test_rescoring_counts_missing_pilots_and_refuses_to_train(source):
    root = source
    run(root, 'manifest', '--run-id', 'proj', '--pilot-run', 'src', '--studies', 'A')
    cell = le.load_manifest(root, 'proj')['studies']['A']['cells'][1]
    (le.seed_dir(root, 'src', 'A', cell, 2)/'fit.json').unlink()
    with pytest.raises(SystemExit):
        run(root, 'run', '--run-id', 'proj', '--study', 'A', '--cell', '1')
    run(root, 'score-only', '--run-id', 'proj', '--study', 'A', '--cell', '1')
    assert not le.seed_dir(root, 'proj', 'A', cell, 2).joinpath(f'scores.{le.score_hash("A")}.json').exists()
    with pytest.raises(SystemExit):
        run(root, 'validate', '--run-id', 'proj', '--studies', 'A', '--require-complete')
    report = json.loads((root/'proj'/'validation.json').read_text())
    assert report['studies']['A']['missing_pilot'] == 1 and report['studies']['A']['expected'] == 6
    with pytest.raises(SystemExit):
        run(root, 'score-only', '--run-id', 'proj', '--study', 'A', '--cell', '0', '--pilot-run', 'other')


def test_rescoring_diagnostics_ignore_the_truth(source, monkeypatch):
    """Acceptance test 9: a different diagnostic truth leaves every feasible estimate, SE,
    variance inflation, Hausman statistic and auto choice unchanged."""
    root = source
    run(root, 'manifest', '--run-id', 'proj', '--pilot-run', 'src', '--studies', 'A')
    run(root, 'score-only', '--run-id', 'proj', '--study', 'A', '--cell', '1', '--seeds', '0')
    cell = le.load_manifest(root, 'proj')['studies']['A']['cells'][1]
    d = le.seed_dir(root, 'proj', 'A', cell, 0)
    h = le.score_hash('A')
    scores = json.loads((d/f'scores.{h}.json').read_text())
    for name in (f'scores.{h}.json', f'diagnostics.{h}.json'):
        (d/name).unlink()
    other = np.array([0.2, -0.4, 0.1, 0.8, 0.0, 0.3, -0.2, 0.1])
    monkeypatch.setattr(ld, 'BETA0', other/np.linalg.norm(other))
    monkeypatch.setattr(ld, 'GAMMA0', np.array([0.3, 0.2, -1.0]))
    monkeypatch.setattr(ld, 'g0', lambda link, u: np.sin(u))
    monkeypatch.setattr(ld, 'g0_prime', lambda link, u: np.cos(u))
    run(root, 'score-only', '--run-id', 'proj', '--study', 'A', '--cell', '1', '--seeds', '0')
    again = json.loads((d/f'scores.{h}.json').read_text())
    strip = lambda obj: (obj if not isinstance(obj, (dict, list)) else
                         [strip(v) for v in obj] if isinstance(obj, list) else
                         {k: strip(v) for k, v in obj.items() if not k.startswith('time') and k != 'peak_rss_bytes'})
    assert strip(again) == strip(scores)
    assert again['common']['diagnostics']['spline6']['status'] == 'ok'


def test_stage_two_cells():
    """Studies D and N and the bootstrap cells; the cells of
    earlier studies keep their ids."""
    d = [ld.cell_dict('D', t) for t in range(len(ld.cells('D')))]
    assert len(d) == 16 and {c['width'] for c in d} == {32} and {c['link'] for c in d} == {'sigmoid'}
    stage_b = {ld.cell_dict('B', t)['cell_id'] for t in range(len(ld.cells('B')))}
    assert not stage_b & {c['cell_id'] for c in d}
    assert {(c['outcome'], c['design']) for c in d} == (
        {('continuous', s) for s in ld.DESIGNS[1:]} | {(o, s) for o in ('binary', 'cox') for s in ('kink_dep', 'step_dep')})
    n = [ld.cell_dict('N', t) for t in range(len(ld.cells('N')))]
    assert len(n) == 24 and {c['n'] for c in n} == {500, 800, 1000, 2000} and {c['design'] for c in n} == {'independent'}
    assert n[0]['cell_id'] == 'n500_w32_continuous_sigmoid_independent'
    import link_bootstrap as lb
    assert [c['task'] for c in lb.boot_cells()] == [6, 8, 10]
    assert {c['outcome'] for c in lb.boot_cells()} == {'continuous', 'binary', 'cox'}


def test_bootstrap_is_paired_with_the_pilot_run(monkeypatch, tmp_path):
    """N-boot refits from scratch; its original fit must equal Study N's pilot of the same
    dataset, the replicates are reproducible, and a rerun skips finished datasets."""
    import link_bootstrap as lb
    monkeypatch.setattr(ld, 'cells', lambda study: [(800, 4, 'binary', 'sigmoid', 'independent')])
    monkeypatch.setattr(le, 'TRAIN', dict(le.TRAIN, max_iter=3))
    monkeypatch.setattr(le, 'METHODS', dict(le.METHODS, N=['fixed', 'both']))
    root = tmp_path/'runs'
    run(root, 'manifest', '--run-id', 'small', '--studies', 'N', '--start', '0', '--stop', '2')
    run(root, 'run', '--run-id', 'small', '--study', 'N', '--cell', '0')
    boot = lambda *args: lb.main(['--root', str(root)]+list(args))
    boot('manifest', '--run-id', 'bt', '--pilot-run', 'small', '--replicates', '4', '--start', '0', '--stop', '2')
    boot('run', '--run-id', 'bt', '--cell', '0')
    cell = lb.boot_cells()[0]
    first = (lb.seed_dir(root, 'bt', cell, 1)/'boot.npz').read_bytes()
    boot('run', '--run-id', 'bt', '--cell', '0')                     # skipped: nothing rewritten
    assert (lb.seed_dir(root, 'bt', cell, 1)/'boot.npz').read_bytes() == first
    boot('validate', '--run-id', 'bt', '--require-complete')
    report = json.loads((root/'bt'/'validation.json').read_text())
    counts = report['cells'][cell['cell_id']]
    assert counts['ok'] == 2 and counts['pilot_compared'] == 2 and counts['pilot_max_diff'] == 0
    rows = [json.loads(line) for line in (root/'bt'/'records.jsonl').read_text().splitlines()]
    assert set(rows[0]['boot']) == {'coordinates'} | set(ld.CONTRASTS)
    (lb.seed_dir(root, 'bt', cell, 1)/'boot.json').unlink()
    boot('run', '--run-id', 'bt', '--cell', '0', '--seeds', '1')     # the same draws again
    assert (lb.seed_dir(root, 'bt', cell, 1)/'boot.npz').read_bytes() == first


def test_matched_cells_share_the_pilot_datasets():
    """Study M: 16 L-BFGS cells, each matched to the AdamW cell with
    the same data (Study N for n <= 2,000, Study G width 32 for n = 20,000); the route is
    an optional field, so it changes the id and pilot key but not the data."""
    import link_matched as lm
    cells = lm.matched_cells()
    assert len(cells) == 16 and all(c['cell_id'].endswith('_lbfgs') for c in cells)
    assert sorted({c['n'] for c in cells}) == [800, 2000, 20000]
    assert {c['outcome'] for c in cells if c['n'] == 20000} == {'continuous', 'binary'}
    sources = [lm.pilot_source(c) for c in cells]
    assert [s['cell']['task'] for s in sources] == list(range(6, 12))+list(range(18, 24))+list(range(6, 10))
    assert [s['run'] for s in sources] == ['smalln_v1']*12+['grid_v1']*4
    for c, s in zip(cells, sources):
        assert c['cell_id'] == s['cell']['cell_id']+'_lbfgs'
        assert ld.key_fields(c) == dict(ld.key_fields(s['cell']), route='lbfgs')
    small = dict(cells[0], n=300)
    np.testing.assert_array_equal(ld.make_data(small, 3, le.RHO)[0], ld.make_data(dict(sources[0]['cell'], n=300), 3,
                                                                                   le.RHO)[0])


@pytest.mark.skipif(importlib.util.find_spec('torch') is None,
                    reason="needs torch (SplinePLSI's fixed-knot sandwich in link_matched.py)")
def test_matched_seed_runs_and_reruns(tmp_path):
    """One matched dataset end to end at n = 300: the L-BFGS pilot, both engine sandwiches,
    the five scoring arms and the SplinePLSI sandwich; a rerun skips it, and the
    validator counts the missing AdamW pilot instead of failing."""
    import link_matched as lm
    cell = dict(lm.matched_cells()[2], n=300)          # binary, sigmoid
    settings = lm.matched_settings()
    res = lm.process_seed((str(tmp_path), 't', cell, 0, settings, False))
    assert res['status'] == 'ok'
    rec = json.loads((lm.seed_dir(tmp_path, 't', cell, 0)/'matched.json').read_text())
    assert rec['native_full']['status'] == 'ok' and rec['native_frozen']['status'] == 'ok'
    assert set(rec['scores']['arms']) == set(lm.ARMS)
    assert all(a['status'] in ('ok', 'reduced_rank') for a in rec['scores']['arms'].values())
    assert rec['spline']['status'] == 'ok' and len(rec['spline']['se']) == 11
    fit = json.loads((lm.seed_dir(tmp_path, 't', cell, 0)/'fit.json').read_text())
    assert fit['train_seed'] == 0 and fit['train']['optimizer'] == 'lbfgs'
    assert rec['model_sha256'] == fit['model_sha256']
    assert lm.process_seed((str(tmp_path), 't', cell, 0, settings, False))['status'] == 'skipped'
    cox = dict(lm.matched_cells()[4], n=300)
    assert lm.process_seed((str(tmp_path), 't', cox, 1, settings, False))['status'] == 'ok'
    rec = json.loads((lm.seed_dir(tmp_path, 't', cox, 1)/'matched.json').read_text())
    assert rec['spline']['status'] == 'unavailable'


def test_exposure_cells_keep_their_law_in_the_id():
    """Study X: 36 cells, the exposure law as an optional field in the
    id and pilot key, the n = 2,000 cells first; the summarizer recovers x_dist from the id."""
    x = [ld.cell_dict('X', t) for t in range(len(ld.cells('X')))]
    assert len(x) == 36 and [c['n'] for c in x] == [2000]*18+[100000]*18
    assert {c['x_dist'] for c in x} == {'t', 'uniform', 'skewed'} and {c['design'] for c in x} == {'independent'}
    assert all(c['cell_id'].endswith('_'+c['x_dist']) for c in x)
    assert len({c['cell_id'] for c in x}) == 36
    assert all(ld.key_fields(c)['x_dist'] == c['x_dist'] for c in x)
    import summarize_proj as sp
    path = Path(__file__).parent/'_tmp_records.jsonl'
    try:
        path.write_text('\n'.join(json.dumps(dict(cell_id=c)) for c in
                                  (x[0]['cell_id'], 'n2000_w32_cox_sigmoid_independent')))
        assert [r['x_dist'] for r in sp.read_jsonl(path)] == ['t', 'normal']
    finally:
        path.unlink()


def test_population_sweep_defaults_and_symmetric_constant():
    """The sweep's parameters default to the design (same K as before),
    and with b0 = 0 the constant is orthogonal to Z, so adding it removes nothing."""
    import link_population as lp
    import link_popsweep as ps
    nodes = dict(u_per_panel=60, p_count=20, t_points=200)
    for outcome in ('binary', 'cox'):
        a = lp.Population(outcome, 'sigmoid', **nodes).K('output')
        b = lp.Population(outcome, 'sigmoid', amplitude=1.0, effect_scale=1.0, censoring_rate=0.3, **nodes).K('output')
        assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        lp.Population('cox', 'sigmoid', intercept=-2.0, **nodes)
    config = dict(outcome='binary', amplitude=2.0, effect_scale=0.5, intercept=0.0, censoring_rate=None)
    row = ps.intercept_posthoc(config, nodes)
    assert abs(row['removed_constant']) < 1e-10
    assert abs(row['removed_output+constant']-ps.evaluate(config, nodes)['removed_output']) < 1e-10
    shifted = ps.intercept_posthoc(dict(config, intercept=-2.0), nodes)
    assert shifted['prevalence'] < 0.45 and shifted['removed_constant'] > 0


def test_no_refinement_study_fits_adam_exact_gamma():
    """norefine_v1: the independent cells of Study U, each fitted by AdamW + exact gamma with the
    run's other training settings; the default route still fits AdamW + frozen correction."""
    import numpy as np
    import link_design as ld
    import link_experiment as le
    cells = [ld.cell_dict('NR', t) for t in range(len(ld.cells('NR')))]
    core = [c for c in (ld.cell_dict('U', t) for t in range(len(ld.cells('U')))) if c['design'] == 'independent']
    assert [ld.key_fields(c) for c in cells] == [dict(ld.key_fields(c), route='adam_exact_gamma') for c in core]
    assert le.score_hash('NR') == le.score_hash('U')['independent']
    rng = np.random.default_rng(0)
    X, Z = rng.normal(size=(200, 8)), rng.normal(size=(200, 3))
    y = X @ np.r_[1., np.zeros(7)] + Z @ np.ones(3) + rng.normal(size=200)
    settings = dict(train=dict(le.TRAIN, max_iter=3), train_seed=le.TRAIN_SEED)
    exact = le.fit_pilot(dict(cells[0], n=200), X, Z, y, settings)
    frozen = le.fit_pilot(dict(core[0], n=200), X, Z, y, settings)
    assert exact.optimizer == 'adam_exact_gamma' and frozen.optimizer == 'adam_frozen'
    assert exact.fit_diagnostics['best_epoch'] == frozen.fit_diagnostics['best_epoch']
    assert 'correction_iterations' in frozen.fit_diagnostics and 'correction_iterations' not in exact.fit_diagnostics
