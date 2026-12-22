"""The experiment driver: saving, resume, score-only, failures and validation.
Tiny fits (width 4, a few epochs) on small data."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'sandwich'))

import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402

TINY = {'A': [(300, 4, 'binary', 'sigmoid', 'independent'), (300, 4, 'cox', 'sigmoid', 'independent')],
        'B': [(300, 4, 'binary', 'sigmoid', 'even_dep')]}


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    monkeypatch.setattr(ld, 'cells', lambda study: TINY[study])
    monkeypatch.setattr(le, 'TRAIN', dict(le.TRAIN, max_iter=3))
    monkeypatch.setattr(le, 'STABILITY', dict(points=8001, seeds=[1]))
    calls = []
    original = le.fit_pilot

    def counted(cell, X, Z, y, settings):
        calls.append((cell['cell_id'], len(y)))
        return original(cell, X, Z, y, settings)
    monkeypatch.setattr(le, 'fit_pilot', counted)
    root = tmp_path/'runs'
    le.main(['--root', str(root), 'manifest', '--run-id', 'smoke', '--studies', 'A', 'B', '--start', '0', '--stop', '3'])
    return root, calls


def run(root, *args):
    le.main(['--root', str(root)]+list(args))


def seed_path(root, study, task, seed, run_id='smoke'):
    cell = ld.cell_dict(study, task)
    return le.seed_dir(root, run_id, study, cell, seed)


def task(root, study, task_id, seed, mode='run', retry=False):
    settings = le.settings_for(le.load_manifest(root, 'smoke'), study)
    return (str(root), 'smoke', study, ld.cell_dict(study, task_id), seed, mode, retry, settings)


def strip_times(obj):
    if isinstance(obj, dict):
        return {k: strip_times(v) for k, v in obj.items() if not k.startswith('time') and k != 'peak_rss_bytes'}
    if isinstance(obj, list):
        return [strip_times(v) for v in obj]
    return obj


def test_run_saves_pilot_then_scores_and_validates(tiny):
    root, calls = tiny
    run(root, 'run', '--run-id', 'smoke', '--study', 'A', '--cell', '0')
    run(root, 'run', '--run-id', 'smoke', '--study', 'B', '--cell', '0')
    assert len(calls) == 6
    d = seed_path(root, 'A', 0, 1)
    h = le.score_hash('A')
    for name in ('pilot.model', 'pilot.npz', 'fit.json', 'native.json', f'scores.{h}.json', f'diagnostics.{h}.json'):
        assert (d/name).exists(), name
    fit = json.loads((d/'fit.json').read_text())
    assert fit['status'] == 'ok' and fit['roundtrip_max_diff'] == 0 and fit['grid']['points'] == 4001
    assert fit['grid']['a'] >= 10
    scores = json.loads((d/f'scores.{h}.json').read_text())
    assert set(scores['arms']) == set(le.METHODS['A']) >= {'fixed', 'output', 'input', 'both', 'auto'}
    diag = json.loads((d/f'diagnostics.{h}.json').read_text())
    assert set(diag['arms']) == {'native_frozen'} | set(le.METHODS['A']) and 'stability' in diag
    assert 'O' not in diag['arms']['auto'] and 'O' in diag['arms']['both_full6']
    b_scores = json.loads((seed_path(root, 'B', 0, 0)/f'scores.{le.score_hash("B")}.json').read_text())
    assert 'both_shape' in b_scores['arms']
    run(root, 'validate', '--run-id', 'smoke', '--studies', 'A', 'B')
    report = json.loads((root/'smoke'/'validation.json').read_text())
    assert report['studies']['A']['expected'] == 6 and report['studies']['A']['missing_pilot'] == 3
    assert report['studies']['A']['scores_ok'] == 3 and report['studies']['B']['scores_ok'] == 3
    rows = [json.loads(line) for line in (root/'smoke'/'records.jsonl').read_text().splitlines()]
    assert [(r['study'], r['task'], r['seed']) for r in rows] == sorted((r['study'], r['task'], r['seed']) for r in rows)
    with pytest.raises(SystemExit):
        run(root, 'validate', '--run-id', 'smoke', '--require-complete')


def test_interrupted_run_resumes_without_refitting(tiny, monkeypatch):
    root, calls = tiny
    original_native = le.run_native

    def crash(*args, **kwargs):
        raise KeyboardInterrupt('simulated interruption after the pilot was saved')
    monkeypatch.setattr(le, 'run_native', crash)
    with pytest.raises(KeyboardInterrupt):
        run(root, 'run', '--run-id', 'smoke', '--study', 'A', '--cell', '1', '--seeds', '0')
    d = seed_path(root, 'A', 1, 0)
    assert (d/'fit.json').exists() and not (d/'native.json').exists()
    monkeypatch.setattr(le, 'run_native', original_native)

    def forbidden(*args):
        raise AssertionError('a saved pilot was refitted')
    monkeypatch.setattr(le, 'fit_pilot', forbidden)
    run(root, 'run', '--run-id', 'smoke', '--study', 'A', '--cell', '1', '--seeds', '0')
    assert (d/'native.json').exists() and (d/f'scores.{le.score_hash("A")}.json').exists()


def test_score_only_never_trains_and_is_worker_invariant(tiny, monkeypatch):
    root, calls = tiny
    run(root, 'run', '--run-id', 'smoke', '--study', 'A', '--cell', '0', '--seeds', '0', '1')

    def forbidden(*args):
        raise AssertionError('score-only trained a model')
    monkeypatch.setattr(le, 'fit_pilot', forbidden)
    run(root, 'score-only', '--run-id', 'smoke', '--study', 'A', '--cell', '0')   # seed 2 has no pilot
    assert not (seed_path(root, 'A', 0, 2)/'fit.json').exists()
    h = le.score_hash('A')
    first = {s: json.loads((seed_path(root, 'A', 0, s)/f'scores.{h}.json').read_text()) for s in (0, 1)}
    copy = root.parent/'copy'
    shutil.copytree(root, copy)
    for s in (0, 1):
        (le.seed_dir(copy, 'smoke', 'A', ld.cell_dict('A', 0), s)/f'scores.{h}.json').unlink()
    run(copy, 'score-only', '--run-id', 'smoke', '--study', 'A', '--cell', '0', '--workers', '2', '--seeds', '0', '1')
    for s in (0, 1):
        again = json.loads((le.seed_dir(copy, 'smoke', 'A', ld.cell_dict('A', 0), s)/f'scores.{h}.json').read_text())
        assert strip_times(again) == strip_times(first[s])


def test_bad_inputs_are_detected_and_counted(tiny, monkeypatch):
    root, calls = tiny
    original = le.fit_pilot
    attempts = []

    def flaky(cell, X, Z, y, settings):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError('simulated optimizer failure')
        return original(cell, X, Z, y, settings)
    monkeypatch.setattr(le, 'fit_pilot', flaky)
    run(root, 'run', '--run-id', 'smoke', '--study', 'A', '--cell', '0')
    h = le.score_hash('A')
    # a changed data fingerprint makes the pilot incompatible: it is reported, never overwritten
    d0 = seed_path(root, 'A', 0, 1)
    fit = json.loads((d0/'fit.json').read_text())
    tampered = dict(fit, data_fingerprint='0'*64)
    (d0/'fit.json').write_text(json.dumps(tampered))
    (d0/f'scores.{h}.json').unlink()
    res = le.process_seed(task(root, 'A', 0, 1))
    assert res['status'] == 'incompatible_pilot' and 'data_fingerprint' in res['reason']
    (d0/'fit.json').write_text(json.dumps(fit))
    le.process_seed(task(root, 'A', 0, 1))
    # a truncated record and a record from another seed are reported by validate
    d2 = seed_path(root, 'A', 0, 2)
    text = (d2/f'scores.{h}.json').read_text()
    (d2/f'scores.{h}.json').write_text(text[:len(text)//2])
    native = json.loads((d0/'native.json').read_text())
    diag = json.loads((d0/f'diagnostics.{h}.json').read_text())
    (d0/f'diagnostics.{h}.json').write_text(json.dumps(dict(diag, seed=2)))
    run(root, 'validate', '--run-id', 'smoke', '--studies', 'A')
    report = json.loads((root/'smoke'/'validation.json').read_text())
    problems = '\n'.join(report['problems'])
    assert 'is not valid JSON' in problems and 'belongs to' in problems
    assert report['studies']['A']['fit_failed'] == 1 and report['complete'] is False
    assert native['status'] == 'ok'
    # the recorded failure is retried only on request
    res = le.process_seed(task(root, 'A', 0, 0))
    assert res['status'] == 'fit_failed'
    res = le.process_seed(task(root, 'A', 0, 0, retry=True))
    assert res['status'] == 'ok' and res['fitted']


def test_cox_without_events_is_a_recorded_scoring_failure(tiny):
    root, _ = tiny
    cell = ld.cell_dict('A', 1)
    X, Z, y, u0 = ld.make_data(cell, 0, 0.6)
    y = np.column_stack([y[:, 0], np.zeros(len(y))])
    pilot = dict(grid=np.linspace(-10, 10, 4001), values=np.tanh(np.linspace(-10, 10, 4001)),
                 beta=ld.BETA0, gamma=ld.GAMMA0)
    res = le.run_scores(cell, 0, X, Z, y, pilot, dict(model_sha256='x', fit_key='y'), 'A', le.current_settings('A'))
    assert res['status'] == 'failed' and 'event' in res['error']


def test_manifest_refuses_a_changed_configuration(tiny, monkeypatch):
    root, _ = tiny
    monkeypatch.setattr(le, 'TRAIN', dict(le.TRAIN, max_iter=4))
    with pytest.raises(SystemExit):
        run(root, 'manifest', '--run-id', 'smoke', '--studies', 'A')


def test_feasible_results_ignore_the_diagnostic_truth(tiny, monkeypatch):
    """Acceptance test 9: a different diagnostic truth changes the diagnostics
    but leaves every feasible point estimate and SE unchanged."""
    root, calls = tiny
    run(root, 'run', '--run-id', 'smoke', '--study', 'A', '--cell', '0', '--seeds', '0')
    h = le.score_hash('A')
    d = seed_path(root, 'A', 0, 0)
    scores = json.loads((d/f'scores.{h}.json').read_text())
    diagnostics = json.loads((d/f'diagnostics.{h}.json').read_text())
    for name in (f'scores.{h}.json', f'diagnostics.{h}.json'):
        (d/name).unlink()
    other = np.array([0.2, -0.4, 0.1, 0.8, 0.0, 0.3, -0.2, 0.1])
    monkeypatch.setattr(ld, 'BETA0', other/np.linalg.norm(other))
    monkeypatch.setattr(ld, 'GAMMA0', np.array([0.3, 0.2, -1.0]))
    monkeypatch.setattr(ld, 'g0', lambda link, u: np.sin(u))
    monkeypatch.setattr(ld, 'g0_prime', lambda link, u: np.cos(u))

    def forbidden(*args):
        raise AssertionError('score-only trained a model')
    monkeypatch.setattr(le, 'fit_pilot', forbidden)
    run(root, 'score-only', '--run-id', 'smoke', '--study', 'A', '--cell', '0', '--seeds', '0')
    again = json.loads((d/f'scores.{h}.json').read_text())
    assert strip_times(again) == strip_times(scores)
    changed = json.loads((d/f'diagnostics.{h}.json').read_text())
    assert changed['arms']['fixed']['O'] != diagnostics['arms']['fixed']['O']


def test_grid_study_runs_continuous_and_fixed_matches_native(monkeypatch, tmp_path):
    """Study G adds continuous outcomes: the whole pipeline runs, and the `fixed`
    arm reproduces the native frozen sandwich's estimates, as for binary and Cox."""
    monkeypatch.setattr(ld, 'cells', lambda study: [(400, 8, 'continuous', 'sigmoid', 'independent'),
                                                    (400, 8, 'continuous', 'threshold', 'independent')])
    monkeypatch.setattr(le, 'TRAIN', dict(le.TRAIN, max_iter=20))
    monkeypatch.setattr(le, 'STABILITY', dict(points=8001, seeds=[1]))
    root = tmp_path/'runs'
    run(root, 'manifest', '--run-id', 'smoke', '--studies', 'G', '--start', '0', '--stop', '2')
    for cell in (0, 1):
        run(root, 'run', '--run-id', 'smoke', '--study', 'G', '--cell', str(cell))
    run(root, 'validate', '--run-id', 'smoke', '--require-complete')
    h = le.score_hash('G')
    for cell in (0, 1):
        for seed in (0, 1):
            d = seed_path(root, 'G', cell, seed)
            native = json.loads((d/'native.json').read_text())
            scores = json.loads((d/f'scores.{h}.json').read_text())
            diag = json.loads((d/f'diagnostics.{h}.json').read_text())
            assert native['status'] == 'ok' and scores['status'] == 'ok' and diag['status'] == 'ok'
            assert {arm['status'] for arm in scores['arms'].values()} <= {'ok', 'reduced_rank'}
            fixed = scores['arms']['fixed']
            estimate = np.r_[fixed['beta'], fixed['gamma']]
            reference = np.r_[native['beta'], native['gamma']]
            assert np.abs(estimate-reference).max() < 0.05*np.min(native['se'])
            np.testing.assert_allclose(fixed['se'][-3:], native['gamma_se'], rtol=0.05)
            assert diag['arms']['output']['status'] in ('ok', 'reduced_rank')
