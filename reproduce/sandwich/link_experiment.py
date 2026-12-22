"""Fit once, save the pilot, then score: the driver of the link-update experiment.

    python reproduce/sandwich/link_experiment.py manifest   --run-id ID --studies A B --start 0 --stop 200
    python reproduce/sandwich/link_experiment.py run        --run-id ID --study A --cell 0 --workers 40
    python reproduce/sandwich/link_experiment.py score-only --run-id ID --study A --cell 0 --workers 40
    python reproduce/sandwich/link_experiment.py replay     --ref REF --run-id ID --workers 3
    python reproduce/sandwich/link_experiment.py validate   --run-id ID [--require-complete]

Study P rescores saved pilots in place: a manifest written with
--pilot-run SRC takes the cells and seeds of SRC's studies, and score-only then reads
each pilot (fit.json, pilot.npz, pilot.model, native.json) from SRC without writing
there, and writes scores and diagnostics under the new run id:

    python reproduce/sandwich/link_experiment.py manifest   --run-id proj_v1 --pilot-run main_v1 --studies A B
    python reproduce/sandwich/link_experiment.py score-only --run-id proj_v1 --study A --cell 0 --workers 40

Every dataset gets one AdamW + frozen-correction fit (the pilot), saved with its
link grid before any inference, then the native frozen sandwich, the scoring
arms of link_update.py and the truth-based diagnostics of link_design.py, each
in its own file under <root>/<run_id>/<study>/<cell_id>/<seed>/:

    pilot.model, pilot.npz, fit.json          the pilot (fit.json marks it complete)
    native.json                               native frozen estimates and marginal SEs
    scores.<score_hash>.json                  every scoring arm (estimates, covariance, diagnostics)
    diagnostics.<score_hash>.json             truth: hits, decomposition, grid stability

Each file is written to a temporary name and renamed. A rerun reuses a complete
pilot whose fingerprints match and never trains in score-only mode. Failures are
recorded with their reason and kept in every denominator; --retry-failed retries them.
"""
import argparse
import datetime
import hashlib
import io
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'python'), str(HERE)]

import numpy as np  # noqa: E402

import link_basis  # noqa: E402
import link_design as ld  # noqa: E402
import link_update as lu  # noqa: E402

OUTPUT = ROOT/'output'/'sandwich'/'link_update'
ARCHIVE = ROOT/'output'/'sandwich'/'scale'
TRAIN = dict(optimizer='adam_frozen', n_hidden_layers=2, activation='ELU', add_intercept=False,
             max_iter=200, batch_size=64, learning_rate=1e-3, weight_decay=1e-4, patience=10,
             device='cpu', backend='cpp')
TRAIN_SEED = 1337
GRID = dict(points=4001, half_width_min=10.0, margin=0.05, abscissae='float32-representable')
STABILITY = dict(points=8001, seeds=[0, 1, 30])
RHO = 0.6
# The methods of score version 1 (main_v1, grid_v1, cfresh_v1), kept for the record.
METHODS_V1 = {'A': ['fixed', 'output', 'input', 'both'],
              'B': ['fixed', 'output', 'input', 'both', 'both_shape'],
              'G': ['fixed', 'output', 'input', 'both'],
              'F': ['fixed', 'output', 'input', 'both'],
              'FC': ['fixed', 'output', 'input', 'both']}
# Score version 2: ARMS2 everywhere, with both_shape where a design shape exists.
ARMS2 = list(lu.ARMS2)
METHODS = {'A': ARMS2, 'B': ARMS2+['both_shape'], 'G': ARMS2, 'F': ARMS2, 'FC': ARMS2,
           'D': ARMS2+['both_shape'], 'N': ARMS2, 'X': ARMS2, 'U': ARMS2+['both_shape'], 'NR': ARMS2,
           'J': ['fixed', 'both', 'both_index']}
# Studies whose methods depend on the covariate design (core_v1): one scoring configuration,
# and score hash, per design group, equal to those of the runs whose pilots Study U reuses.
GROUPED_METHODS = {'U': {'independent': ARMS2, 'dependence': ARMS2+['both_shape']}}
GROUPS = ('independent', 'dependence')
# Studies that record each pilot's link error on the main simulation's evaluation grid.
LINK_STUDIES = ('U', 'NR')
REPLAY_METHODS = ['fixed', 'output', 'input', 'both', 'cubic']
STUDY_LABELS = {
    'A': 'main validation: width 512, independent design (historical generator)',
    'B': 'dependence stress test: the designs, rho = 0.6 and the sample sizes are proposed research choices',
    'R': 'reference replay of cached width-32 fits (no training)',
    'G': 'grid completion (added after the plan): the historical scale grid cells A leaves out, '
         'widths 32 and 128 for binary and Cox and continuous outcomes at every width',
    'F': 'fresh seeds (added after the plan): binary and Cox, width 32, n = 100,000, seeds with no archive rows',
    'FC': 'fresh seeds (added after the plan): continuous, width 32, n = 20,000 and 100,000, seeds with no archive rows',
    'D': 'Study D: dependence shapes linear, even, kink and step (rho = 0.6) for continuous, binary and '
         'Cox outcomes, width 32, sigmoid link, without the Stage B cells',
    'N': 'Study N: small samples n = 500, 800, 1,000 and 2,000, width 32, independent design',
    'X': 'Study X: t, uniform and skewed exposures, width 32, independent design, n = 2,000 and 100,000',
    'U': 'core_v1 Study U: every outcome, link (linear, sigmoid, threshold) and covariate design at width 32, '
         'n = 500 to 100,000, seeds 0-499, reusing the saved pilots and scores of smalln_v1, proj_v1 and dep_v1',
    'J': 'joint_v1 (added after the core_v1 results): covariates directly correlated with the exposures '
         '(design joint_dep, link_design.joint_data), every outcome and link at width 32, n = 500, 2,000, '
         '20,000 and 100,000, seeds 0-499, arms fixed, both and both_index',
    'NR': 'norefine_v1 (added after the core_v1 results): the independent cells of Study U fitted by AdamW and '
          'the exact gamma fit, beta and the network not refined (route adam_exact_gamma), seeds 0-499',
}
SOURCES = ['core/src/neuralplsi.cpp', 'python/neuralplsi/neural.py', 'python/neuralplsi/native.py',
           'python/neuralplsi/simulation.py', 'reproduce/sandwich/link_update.py', 'reproduce/sandwich/link_basis.py',
           'reproduce/sandwich/link_design.py', 'reproduce/sandwich/link_experiment.py']
CODE = ['reproduce/sandwich/link_update.py', 'reproduce/sandwich/link_basis.py', 'reproduce/sandwich/link_design.py']
CONTRAST_DIRECTIONS = {name: c for name, (c, _) in ld.CONTRASTS.items()}


# ---------------------------------------------------------------- utilities

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), default=_jsonable)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'not JSON serializable: {type(value)}')


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def array_fingerprint(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        h.update(f'{array.shape}|{array.dtype.str}|'.encode())
        h.update(array.tobytes())
    return h.hexdigest()


def atomic_write(path, data):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.tmp{os.getpid()}')
    with open(temporary, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path, obj):
    atomic_write(path, (json.dumps(obj, indent=1, sort_keys=True, default=_jsonable, allow_nan=False)+'\n').encode())


def read_json(path):
    """The parsed file, None when it is missing; ValueError when it is truncated or invalid."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f'{path} is not valid JSON ({err})') from err


def clean(value):
    """Replace non-finite floats by None (stored as JSON null) recursively."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def peak_rss_bytes(who=resource.RUSAGE_SELF):
    rss = resource.getrusage(who).ru_maxrss
    return int(rss if sys.platform == 'darwin' else rss*1024)


def versions():
    import scipy
    blas = {}
    try:
        blas = {k: v for k, v in np.__config__.CONFIG['Build Dependencies']['blas'].items() if k in ('name', 'version')}
    except Exception:  # pragma: no cover - depends on the NumPy build
        pass
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, blas=blas,
                platform=platform.platform(), machine=platform.machine(), host=socket.gethostname())


def git_info():
    def run(*args):
        try:
            return subprocess.run(['git', '-C', str(ROOT)]+list(args), capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except Exception:
            return None
    return dict(revision=run('rev-parse', 'HEAD'), status=run('status', '--short', '--', 'core', 'python', 'reproduce'))


def engine_sha():
    return file_sha256(ROOT/'core'/'src'/'neuralplsi.cpp')


def code_hashes():
    return {path: file_sha256(ROOT/path) for path in CODE}


def _score_config(methods):
    return dict(score_version=lu.SCORE_VERSION, methods=methods, grid=GRID, stability=STABILITY,
                rank_policy=lu.RANK_POLICY, z=lu.Z_CRIT, rho=RHO, basis=lu.BASIS,
                diagnostics=dict(pairs=link_basis.PAIRS, level=link_basis.LEVEL, rank_tol=link_basis.RANK_TOL,
                                 contrasts=sorted(CONTRAST_DIRECTIONS)))


def score_config(study):
    """The scoring configuration of a study ({group: configuration} for a grouped study)."""
    if study in GROUPED_METHODS:
        return {group: _score_config(methods) for group, methods in GROUPED_METHODS[study].items()}
    return _score_config(METHODS[study])


def score_hash(study):
    config = score_config(study)
    if study in GROUPED_METHODS:
        return {group: sha256(canonical(c))[:12] for group, c in config.items()}
    return sha256(canonical(config))[:12]


def design_group(cell):
    return 'independent' if cell['design'] == 'independent' else 'dependence'


def for_cell(value, cell):
    """A study-level value, or a grouped study's value for the cell's design group."""
    if isinstance(value, dict) and value and set(value) <= set(GROUPS):
        return value[design_group(cell)]
    return value


def cell_settings(settings, cell):
    """The settings a cell is scored with: a grouped study's methods, score hash and scoring
    configuration for the cell's design group (the study's own otherwise)."""
    if not isinstance(settings.get('score_hash'), dict):
        return settings
    config = for_cell(settings['score_config'], cell)
    return dict(settings, methods=config['methods'], score_hash=for_cell(settings['score_hash'], cell),
                score_config=config)


def fit_key(cell, seed, engine, settings):
    """The pilot's key. CELL_FIELDS plus non-default optional fields, and the run's data
    version (from its manifest), so the pilots of earlier runs keep their keys."""
    fields = ld.key_fields(cell)
    return sha256(canonical(dict(data_version=settings['data_version'], cell=fields, data_seed=seed,
                                 rho=settings['rho'] if cell['design'] != 'independent' else None,
                                 train_seed=settings['train_seed'], train=settings['train'], engine=engine)))


def current_settings(study, data_version=None, pilot=None):
    """The settings this code would write into a manifest for a study (pilot: the
    pilot_run and pilot_score_hash of a rescoring study)."""
    return dict(train=TRAIN, train_seed=TRAIN_SEED, rho=RHO, stability=STABILITY, methods=METHODS[study],
                score_hash=score_hash(study), score_config=score_config(study),
                data_version=ld.DATA_VERSION if data_version is None else data_version,
                pilot_run=(pilot or {}).get('pilot_run'), pilot_score_hash=(pilot or {}).get('pilot_score_hash'))


def settings_for(manifest, study):
    """The run's settings, from its manifest: every worker uses these, never module globals.
    pilot_run and pilot_score_hash are set for a rescoring study (Study P)."""
    common, config = manifest['common'], manifest['studies'][study]
    return dict(train=common['train'], train_seed=common['train_seed'], rho=common['rho'],
                stability=common['stability'], methods=config['methods'], score_hash=config['score_hash'],
                score_config=config['score_config'], data_version=common['data_version'],
                pilot_run=config.get('pilot_run'), pilot_score_hash=config.get('pilot_score_hash'))


def seed_dir(root, run_id, study, cell, seed):
    return Path(root)/run_id/study/cell['cell_id']/str(seed)


def make_grid(model, X):
    """4,001 points on [-a, a], a = max(10, max|Xb| + 0.05), at float32-representable
    abscissae (the native link is evaluated in float32)."""
    beta = np.asarray(model.beta, dtype=np.float64)
    u = X @ (beta/np.linalg.norm(beta))
    a = max(GRID['half_width_min'], float(np.abs(u).max())+GRID['margin'])
    return a, np.linspace(-a, a, GRID['points']).astype(np.float32).astype(np.float64)


def link_values(model, grid):
    return np.asarray(model.g_function(grid), dtype=np.float32)


# --------------------------------------------------------- per-seed pipeline

def data_counts(outcome, y):
    """Outcome counts of a dataset (edge cases): events for Cox,
    positives for binary outcomes."""
    y = np.asarray(y, dtype=np.float64)
    if outcome == 'cox':
        return dict(n=len(y), events=int(y[:, 1].sum()), event_fraction=float(y[:, 1].mean()))
    if outcome == 'binary':
        return dict(n=len(y), positives=int(y.sum()), prevalence=float(y.mean()))
    return dict(n=len(y))


def fitted_summary(outcome, X, Z, y, pilot):
    """Separation indicators of a binary pilot (estimation only: data and pilot): the
    largest fitted |eta|, the share of rows with a fitted probability within 1e-6 of 0
    or 1, and whether the pilot classifies every row correctly."""
    if outcome != 'binary':
        return None
    beta = np.asarray(pilot['beta'], dtype=np.float64)
    u = X @ (beta/np.linalg.norm(beta))
    eta = np.interp(u, pilot['grid'], np.asarray(pilot['values'], dtype=np.float64))+Z @ np.asarray(pilot['gamma'])
    extreme = np.abs(eta) > np.log((1-1e-6)/1e-6)
    return dict(max_abs_eta=float(np.abs(eta).max()), extreme_fraction=float(extreme.mean()),
                perfect_classification=bool(np.all((eta > 0) == (np.asarray(y) > 0.5))))


def fit_pilot(cell, X, Z, y, settings):
    """The pilot fit (module level so tests can replace or disable it), with the run's training
    settings. A cell with route 'adam_exact_gamma' (Study NR) is fitted by AdamW + exact gamma
    instead, with every other setting, the training seed included, kept; other routes (L-BFGS
    in link_matched.py, which passes its own settings) are fitted as the settings say."""
    from neuralplsi import NeuralPLSI
    train = settings['train']
    if cell.get('route') == 'adam_exact_gamma':
        train = dict(train, optimizer='adam_exact_gamma')
    return NeuralPLSI(family=cell['outcome'], hidden_units=cell['width'], **train).fit(
        X, Z, y, random_state=settings['train_seed'])


def fit_and_save(d, cell, seed, X, Z, y, key, fingerprints, settings):
    from neuralplsi import NeuralPLSI
    base = dict(fit_key=key, study=cell['study'], task=cell['task'], cell={k: cell[k] for k in ld.CELL_FIELDS},
                cell_id=cell['cell_id'], seed=seed, train_seed=settings['train_seed'], train=settings['train'],
                **fingerprints, engine_sha256=engine_sha(), versions=versions(), data=data_counts(cell['outcome'], y))
    start = time.perf_counter()
    try:
        model = fit_pilot(cell, X, Z, y, settings)
    except Exception as err:
        fit = dict(base, status='failed', stage='fit', error_type=type(err).__name__, error=str(err),
                   traceback=traceback.format_exc(limit=5), time_fit=time.perf_counter()-start)
        atomic_json(d/'fit.json', clean(fit))
        return None, fit
    time_fit = time.perf_counter()-start
    tick = time.perf_counter()
    temporary = d/f'.pilot.model.tmp{os.getpid()}'
    model.save(temporary)
    os.replace(temporary, d/'pilot.model')
    time_save = time.perf_counter()-tick
    tick = time.perf_counter()
    a, grid = make_grid(model, X)
    values = link_values(model, grid)
    time_grid = time.perf_counter()-tick
    beta, gamma, _ = model.net.coefficients()
    buffer = io.BytesIO()
    np.savez(buffer, grid=grid, values=values, beta=np.asarray(model.beta), gamma=np.asarray(model.gamma),
             raw_beta=beta, raw_gamma=gamma, data_fingerprint=np.array(fingerprints['data_fingerprint']))
    atomic_write(d/'pilot.npz', buffer.getvalue())
    reloaded = NeuralPLSI.load(d/'pilot.model')
    roundtrip = max(float(np.abs(reloaded.beta-model.beta).max()), float(np.abs(reloaded.gamma-model.gamma).max()),
                    float(np.abs(link_values(reloaded, grid)-values).max()))
    diagnostics = {k: (v.item() if hasattr(v, 'item') else v) for k, v in model.fit_diagnostics.items()}
    fit = dict(base, status='ok', model_sha256=file_sha256(d/'pilot.model'), npz_sha256=file_sha256(d/'pilot.npz'),
               beta=np.asarray(model.beta, dtype=np.float64), gamma=np.asarray(model.gamma, dtype=np.float64),
               beta_norm=float(np.linalg.norm(np.asarray(model.beta, dtype=np.float64))),
               fit_diagnostics=diagnostics, params=int(model.net.config[7]),
               grid=dict(a=a, points=len(grid), lo=float(grid[0]), hi=float(grid[-1])),
               roundtrip_max_diff=roundtrip, time_fit=time_fit, time_save=time_save, time_grid=time_grid,
               peak_rss_bytes=peak_rss_bytes())
    atomic_json(d/'fit.json', clean(fit))
    return model, fit


def pilot_usable(d, fit, key, fingerprints):
    """None if the saved pilot can be reused, else the reason it cannot."""
    if fit.get('fit_key') != key:
        return 'fit key differs (a different pilot configuration needs a new run id)'
    for name in ('data_fingerprint', 'cast_fingerprint'):
        if fit.get(name) != fingerprints[name]:
            return f'{name} differs from the regenerated data'
    for name, field in (('pilot.model', 'model_sha256'), ('pilot.npz', 'npz_sha256')):
        if not (d/name).exists():
            return f'{name} is missing'
        if file_sha256(d/name) != fit.get(field):
            return f'{name} does not match its recorded hash'
    return None


def run_native(model, X, Z, y, fit):
    start = time.perf_counter()
    try:
        res = model.inference_sandwich(X, Z, y, adjust='none', method='frozen')
    except Exception as err:
        return dict(status='failed', error_type=type(err).__name__, error=str(err), model_sha256=fit['model_sha256'],
                    time=time.perf_counter()-start)
    estimate = np.r_[res['beta_hat'], res['gamma_hat']].astype(np.float64)
    se = np.r_[res['beta_se'], res['gamma_se']].astype(np.float64)
    return dict(status='ok', method='frozen', model_sha256=fit['model_sha256'],
                beta=res['beta_hat'], gamma=res['gamma_hat'], beta_se=res['beta_se'], gamma_se=res['gamma_se'],
                se=se, lower=estimate-lu.Z_CRIT*se, upper=estimate+lu.Z_CRIT*se,
                newton_beta=res['newton_beta'], newton_gamma=res['newton_gamma'],
                min_eigenvalue=res['min_eigenvalue'], gradient_norm=res['gradient_norm'],
                time=time.perf_counter()-start)


def run_scores(cell, seed, X, Z, y, pilot, fit, study, settings, grid=None, values=None):
    methods = settings['methods']
    start = time.perf_counter()
    grid = pilot['grid'] if grid is None else grid
    values = pilot['values'] if values is None else values
    shape = ld.feasible_shape(X, pilot['beta'], cell['design']) if 'both_shape' in methods else None
    base = dict(score_hash=settings['score_hash'], score_config=settings['score_config'], code=code_hashes(),
                model_sha256=fit['model_sha256'], fit_key=fit['fit_key'], study=study, task=cell['task'],
                cell_id=cell['cell_id'], seed=seed, coefficient_order=['beta%d' % (i+1) for i in range(X.shape[1])]
                + ['gamma%d' % (i+1) for i in range(Z.shape[1])])
    try:
        res = lu.score_from_grid(X, Z, y, cell['outcome'], pilot['beta'], pilot['gamma'], grid, values,
                                 arms=methods, shape=shape, contrasts=CONTRAST_DIRECTIONS)
    except lu.ScoreError as err:
        return dict(base, status='failed', error_type='ScoreError', error=str(err), time=time.perf_counter()-start)
    return dict(base, status='ok', arms=res['arms'], common=res['common'], time=time.perf_counter()-start,
                fitted=fitted_summary(cell['outcome'], X, Z, y, pilot), peak_rss_bytes=peak_rss_bytes())


def arm_estimates(name, scores, native):
    if name == 'native_frozen':
        if native is None or native.get('status') != 'ok':
            return None
        return np.r_[native['beta'], native['gamma']], np.asarray(native['se'], dtype=np.float64)
    arm = (scores or {}).get('arms', {}).get(name)
    if arm is None or arm.get('status') == 'failed':
        return None
    return np.r_[arm['beta'], arm['gamma']], np.asarray(arm['se'], dtype=np.float64)


def run_diagnostics(cell, seed, X, Z, y, u0, pilot, fit, study, scores, native, load_model, settings):
    start = time.perf_counter()
    methods, stability_cfg = settings['methods'], settings['stability']
    grid = pilot['grid']
    if u0.min() >= grid[0] and u0.max() <= grid[-1]:
        ghat_u0, source = np.interp(u0, grid, np.asarray(pilot['values'], dtype=np.float64)), 'grid'
    else:
        ghat_u0, source = np.asarray(load_model().g_function(u0), dtype=np.float64), 'model'
    truth = ld.truth_vector()
    terms, scale = ld.decompose(X, Z, y, cell['outcome'], cell['link'], cell['design'], ghat_u0,
                                ['native_frozen']+methods)
    arms = {}
    for name in ['native_frozen']+methods:
        entry = dict(terms.get(name, {}))
        found = arm_estimates(name, scores, native)
        if found is not None:
            estimate, se = found
            error = estimate-truth
            entry.update(hits=ld.hits(estimate, se), error=error.tolist())
            if entry.get('status') in ('ok', 'reduced_rank'):
                entry['remainder'] = (error-np.asarray(entry['O'])-np.asarray(entry['L'])).tolist()
        arms[name] = entry
    out = dict(status='ok', score_hash=settings['score_hash'], model_sha256=fit['model_sha256'], study=study,
               task=cell['task'], cell_id=cell['cell_id'], seed=seed, truth=truth.tolist(), ghat_source=source,
               arms=arms, scale=scale, index_sd=float(np.std(X @ ld.BETA0)))
    if seed in stability_cfg['seeds'] and scores and scores.get('status') == 'ok':
        model = load_model()
        a = fit['grid']['a']
        fine = np.linspace(-a, a, stability_cfg['points']).astype(np.float32).astype(np.float64)
        alt = run_scores(cell, seed, X, Z, y, pilot, fit, study, settings, grid=fine, values=link_values(model, fine))
        stability = {}
        for name in methods:
            base, other = arm_estimates(name, scores, None), arm_estimates(name, alt, None)
            if base is None or other is None:
                stability[name] = dict(status='unavailable')
                continue
            with np.errstate(divide='ignore', invalid='ignore'):
                drift = np.abs(other[0]-base[0])/base[1]
                rel = np.abs(other[1]/base[1]-1)
            stability[name] = dict(points=stability_cfg['points'], max_drift_se=float(np.nanmax(drift)),
                                   max_relative_se_change=float(np.nanmax(rel)),
                                   hit_changes=int(np.sum(np.array(ld.hits(*base)) != np.array(ld.hits(*other)))),
                                   warning=bool(np.nanmax(drift) > 0.01 or np.nanmax(rel) > 0.01))
        out['stability'] = stability
    out['time'] = time.perf_counter()-start
    return out


def regression(new, old):
    """Acceptance test 1: the version-1 arms of a rescoring against the stored
    version-1 scores of the same pilot (max absolute differences)."""
    if old is None or new.get('status') != 'ok' or old.get('status') != 'ok':
        return dict(status='unavailable', stored=None if old is None else old.get('status'), new=new.get('status'))
    arms, worst = {}, dict(estimate=0., se=0., cov=0.)
    mismatch = []
    for name, before in old['arms'].items():
        after = new['arms'].get(name)
        if after is None:
            mismatch.append(f'{name} not rescored')
            continue
        if before.get('status') != after.get('status') or before.get('retained') != after.get('retained'):
            mismatch.append(f"{name}: status {before.get('status')} -> {after.get('status')}")
            continue
        if before['status'] == 'failed':
            continue
        diff = dict(estimate=float(np.abs(np.r_[after['beta'], after['gamma']]-np.r_[before['beta'], before['gamma']]).max()),
                    se=float(np.abs(np.subtract(after['se'], before['se'])).max()),
                    cov=float(np.abs(np.subtract(after['cov'], before['cov'])).max()))
        arms[name] = diff
        worst = {k: max(worst[k], diff[k]) for k in worst}
    return dict(status='ok', arms=arms, mismatches=mismatch, **{f'max_{k}': v for k, v in worst.items()})


def pilot_link_error(model, cell):
    """The pilot's link error on the main simulation's evaluation grid (no refit): d, the mean
    of (ghat - g0)^2, and ghat(0)."""
    grid = ld.link_eval_grid()
    out = ld.link_error(cell['link'], cell['outcome'], grid, np.asarray(model.g_function(grid), dtype=np.float64))
    out['ghat0'] = float(np.asarray(model.g_function(np.zeros(1)), dtype=np.float64)[0])
    return out


def reuse_segment(cell, seed):
    """The reuse segment of a Study U cell (from the manifest's cell) that holds a seed, or None."""
    for segment in cell.get('sources') or []:
        if segment['seeds'][0] <= seed < segment['seeds'][1]:
            return segment
    return None


_MANIFESTS = {}


def source_manifest(root, run_id):
    key = (str(root), run_id)
    if key not in _MANIFESTS:
        _MANIFESTS[key] = load_manifest(root, run_id)
    return _MANIFESTS[key]


def source_paths(root, cell, seed, segment):
    """(pilot directory, scores directory, score hash) of a reused seed."""
    config = source_manifest(root, segment['scores_run'])['studies'][segment['study']]
    return (seed_dir(root, segment['pilot_run'], segment['study'], cell, seed),
            seed_dir(root, segment['scores_run'], segment['study'], cell, seed), config['score_hash'])


def check_reuse(root, cell, seed, segment, settings, X, Z, y):
    """core_v1's reuse check for one seed: the source pilot must be usable under this run's
    training settings, train seed and engine with the source run's data version (its fit key),
    the regenerated data must match its fingerprints, and its scores and diagnostics must exist.
    Returns (problem or None, details)."""
    pilot_dir, scores_dir, h = source_paths(root, cell, seed, segment)
    fingerprints = dict(data_fingerprint=array_fingerprint(X, Z, y),
                        cast_fingerprint=array_fingerprint(X.astype(np.float32), Z.astype(np.float32),
                                                           y.astype(np.float32)))
    pilot_version = source_manifest(root, segment['pilot_run'])['common']['data_version']
    key = fit_key(cell, seed, engine_sha(), dict(settings, data_version=pilot_version))
    details = dict(source=segment, source_data_version=pilot_version, source_score_hash=h,
                   score_hash_equal=h == settings['score_hash'], data_fingerprint=fingerprints['data_fingerprint'])
    fit = read_json(pilot_dir/'fit.json')
    if fit is None or fit.get('status') != 'ok':
        return 'the source has no complete pilot', details
    reason = pilot_usable(pilot_dir, fit, key, fingerprints)
    if reason:
        return f'source pilot: {reason}', details
    details['model_sha256'] = fit['model_sha256']
    for label, path in (('native', pilot_dir/'native.json'), ('scores', scores_dir/f'scores.{h}.json'),
                        ('diagnostics', scores_dir/f'diagnostics.{h}.json')):
        record = read_json(path)
        details[f'{label}_status'] = None if record is None else record.get('status')
        if record is None or record.get('status') != 'ok':
            return f'source {label}: {details[label + "_status"]}', details
        if label != 'native' and record.get('model_sha256') != fit['model_sha256']:
            return f'source {label} computed from a different pilot', details
    return None, details


def process_reused(root, run_id, study, cell, seed, segment, settings, retry):
    """A reused seed of Study U: the reuse check and the pilot's link error, written to this
    run's link.json; the source run is only read."""
    d = seed_dir(root, run_id, study, cell, seed)
    d.mkdir(parents=True, exist_ok=True)
    report = dict(study=study, cell_id=cell['cell_id'], seed=seed, fitted=False)
    done = read_json(d/'link.json')
    if done is not None and (done.get('status') == 'ok' or not retry):
        return dict(report, status='reused' if done.get('status') == 'ok' else 'reuse_failed', reason=done.get('error'))
    X, Z, y, _ = ld.make_data(cell, seed, settings['rho'])
    problem, details = check_reuse(root, cell, seed, segment, settings, X, Z, y)
    out = dict(study=study, cell_id=cell['cell_id'], seed=seed, reused=True, reuse=details)
    if problem:
        out.update(status='failed', error=problem)
    else:
        from neuralplsi import NeuralPLSI
        pilot_dir = source_paths(root, cell, seed, segment)[0]
        out.update(status='ok', link=pilot_link_error(NeuralPLSI.load(pilot_dir/'pilot.model'), cell),
                   model_sha256=details['model_sha256'])
    atomic_json(d/'link.json', clean(out))
    return dict(report, status='reused' if not problem else 'reuse_failed', reason=problem)


def process_seed(task):
    """One dataset: reuse or fit the pilot, then native inference, scores and diagnostics.
    For a rescoring study the pilot and native.json are read from the pilot run's
    directory (never written) and the outputs go under this run id."""
    root, run_id, study, cell, seed, mode, retry, settings = task
    settings = cell_settings(settings, cell)
    segment = reuse_segment(cell, seed)
    if segment is not None:
        return process_reused(root, run_id, study, cell, seed, segment, settings, retry)
    pilot_run = settings.get('pilot_run')
    d = seed_dir(root, run_id, study, cell, seed)
    src = seed_dir(root, pilot_run, study, cell, seed) if pilot_run else d
    d.mkdir(parents=True, exist_ok=True)
    report = dict(study=study, cell_id=cell['cell_id'], seed=seed, fitted=False)
    try:
        X, Z, y, u0 = ld.make_data(cell, seed, settings['rho'])
    except Exception as err:
        return dict(report, status='data_failed', reason=f'{type(err).__name__}: {err}')
    fingerprints = dict(data_fingerprint=array_fingerprint(X, Z, y),
                        cast_fingerprint=array_fingerprint(X.astype(np.float32), Z.astype(np.float32),
                                                           y.astype(np.float32)))
    key = fit_key(cell, seed, engine_sha(), settings)
    model = None
    try:
        fit = read_json(src/'fit.json')
    except ValueError as err:
        return dict(report, status='corrupt_pilot', reason=str(err))
    if fit is not None and fit.get('status') == 'ok':
        reason = pilot_usable(src, fit, key, fingerprints)
        if reason:
            return dict(report, status='incompatible_pilot', reason=reason)
    elif fit is not None and (not retry or pilot_run):
        return dict(report, status='fit_failed', reason=fit.get('error', 'recorded failure (use --retry-failed)'))
    else:
        if mode == 'score-only' or pilot_run:
            return dict(report, status='missing_pilot', reason='no complete pilot; score-only never trains')
        model, fit = fit_and_save(d, cell, seed, X, Z, y, key, fingerprints, settings)
        report['fitted'] = True
        if model is None:
            return dict(report, status='fit_failed', reason=fit.get('error'))
    with np.load(src/'pilot.npz') as stored:
        pilot = {k: stored[k] for k in stored.files}

    def load_model():
        nonlocal model
        if model is None:
            from neuralplsi import NeuralPLSI
            model = NeuralPLSI.load(src/'pilot.model')
        return model

    native = read_json(src/'native.json')
    if not pilot_run and (native is None or (native.get('status') != 'ok' and retry)):
        native = clean(run_native(load_model(), X, Z, y, fit))
        atomic_json(d/'native.json', native)
    native = native or dict(status='missing', error='no native.json in the pilot run')
    scores_path = d/f"scores.{settings['score_hash']}.json"
    scores = read_json(scores_path)
    if scores is None or (scores.get('status') != 'ok' and retry):
        scores = run_scores(cell, seed, X, Z, y, pilot, fit, study, settings)
        if pilot_run:
            scores['pilot_run'] = pilot_run
            scores['regression'] = regression(clean(scores), read_json(src/f"scores.{settings['pilot_score_hash']}.json"))
        scores = clean(scores)
        atomic_json(scores_path, scores)
    diagnostics_path = d/f"diagnostics.{settings['score_hash']}.json"
    if read_json(diagnostics_path) is None or retry:
        try:
            diagnostics = run_diagnostics(cell, seed, X, Z, y, u0, pilot, fit, study, scores, native, load_model,
                                          settings)
        except Exception as err:
            diagnostics = dict(status='failed', error_type=type(err).__name__, error=str(err),
                               traceback=traceback.format_exc(limit=5), study=study, cell_id=cell['cell_id'], seed=seed)
        atomic_json(diagnostics_path, clean(diagnostics))
    if study in LINK_STUDIES and (read_json(d/'link.json') is None or retry):
        try:
            link = dict(status='ok', link=pilot_link_error(load_model(), cell))
        except Exception as err:
            link = dict(status='failed', error=f'{type(err).__name__}: {err}')
        atomic_json(d/'link.json', clean(dict(link, study=study, cell_id=cell['cell_id'], seed=seed, reused=False,
                                              model_sha256=fit['model_sha256'])))
    arms = {name: arm.get('status') for name, arm in (scores.get('arms') or {}).items()}
    return dict(report, status='ok', native=native.get('status'), scores=scores.get('status'), arms=arms,
                epochs=fit.get('fit_diagnostics', {}).get('iterations'), time_fit=fit.get('time_fit'),
                peak_rss_bytes=peak_rss_bytes())


# ------------------------------------------------------------- subcommands

def load_manifest(root, run_id):
    manifest = read_json(Path(root)/run_id/'manifest.json')
    if manifest is None:
        raise SystemExit(f'No manifest for run {run_id!r} under {root}: run the manifest subcommand first')
    return manifest


def core_study(manifest):
    """The core study (U or UQ) of a core run's manifest."""
    studies = [s for s in manifest['studies'] if s in ld.CORE_STUDIES]
    if len(studies) != 1:
        raise SystemExit(f"{manifest['run_id']} holds core studies {studies}, not exactly one")
    return studies[0]


def study_config(study, start, stop):
    cells = [ld.cell_dict(study, task) for task in range(len(ld.cells(study)))]
    return dict(label=STUDY_LABELS[study], seeds=[start, stop], methods=METHODS[study],
                score_hash=score_hash(study), score_config=score_config(study), cells=cells)


def rescoring_config(study, pilot_run, source):
    """Study P: the source study's cells and seeds, scored with
    this code's methods; the pilots stay in the source run."""
    return dict(label=f'Study P: rescoring of {pilot_run} study {study} with score version '
                      f'{lu.SCORE_VERSION} [{source["label"]}]',
                seeds=source['seeds'], methods=METHODS[study], score_hash=score_hash(study),
                score_config=score_config(study), cells=source['cells'], pilot_run=pilot_run,
                pilot_score_hash=source['score_hash'])


def cmd_manifest(args):
    run_dir = Path(args.root)/args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.pilot_run:
        source = load_manifest(args.root, args.pilot_run)
        missing = [study for study in args.studies if study not in source['studies']]
        if missing:
            raise SystemExit(f'{args.pilot_run} has no studies {missing}')
        common = dict(source['common'])
        studies = {study: rescoring_config(study, args.pilot_run, source['studies'][study]) for study in args.studies}
    else:
        common = dict(data_version=ld.DATA_VERSION, train=TRAIN, train_seed=TRAIN_SEED, grid=GRID,
                      stability=STABILITY, rho=RHO, engine_sha256=engine_sha())
        studies = {study: study_config(study, args.start, args.stop) for study in args.studies}
    existing = read_json(run_dir/'manifest.json')
    if existing is not None:
        if existing['common'] != json.loads(canonical(common)):
            raise SystemExit('The existing manifest has a different configuration: use a new run id')
        for study, config in studies.items():
            old = existing['studies'].get(study)
            if old is not None and old != json.loads(canonical(config)):
                raise SystemExit(f'Study {study} already exists in this run with a different configuration')
        studies = dict(existing['studies'], **studies)
    manifest = dict(run_id=args.run_id, created_utc=existing['created_utc'] if existing else
                    datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                    git=git_info(), file_sha256={p: file_sha256(ROOT/p) for p in SOURCES}, software=versions(),
                    common=common, studies=studies, z=lu.Z_CRIT)
    atomic_json(run_dir/'manifest.json', clean(manifest))
    for study, config in manifest['studies'].items():
        start, stop = config['seeds']
        planned = len(config['cells'])*(stop-start)
        reusable = sum((seed_dir(args.root, args.run_id, study, cell, seed)/'fit.json').exists()
                       for cell in config['cells'] for seed in range(start, stop))
        if config.get('pilot_run'):
            reusable = sum((seed_dir(args.root, config['pilot_run'], study, cell, seed)/'fit.json').exists()
                           for cell in config['cells'] for seed in range(start, stop))
        print(f'study {study}: {len(config["cells"])} cells x seeds [{start}, {stop}) = {planned} planned fits, '
              f'{reusable} saved pilots{" in " + config["pilot_run"] if config.get("pilot_run") else ""}; '
              f'methods {config["methods"]}; score hash {config["score_hash"]}')
        for cell in config['cells']:
            print(f'  task {cell["task"]:2d}  {cell["cell_id"]}')
    print(f'manifest: {run_dir/"manifest.json"}')


def cmd_run(args, mode):
    manifest = load_manifest(args.root, args.run_id)
    if args.study not in manifest['studies']:
        raise SystemExit(f'Study {args.study} is not in the manifest of {args.run_id}')
    config = manifest['studies'][args.study]
    if manifest['common']['engine_sha256'] != engine_sha():
        raise SystemExit('core/src/neuralplsi.cpp changed since the manifest was written: use a new run id')
    settings = settings_for(manifest, args.study)
    pilot = config if config.get('pilot_run') else None
    expected = current_settings(args.study, manifest['common']['data_version'] if pilot else None, pilot)
    if json.loads(canonical(settings)) != json.loads(canonical(expected)):
        raise SystemExit('The training or scoring configuration changed since the manifest was written: '
                         'use a new run id')
    if getattr(args, 'pilot_run', None) and args.pilot_run != config.get('pilot_run'):
        raise SystemExit(f"--pilot-run {args.pilot_run} differs from the manifest's {config.get('pilot_run')}")
    if getattr(args, 'score_version', None) and args.score_version != lu.SCORE_VERSION:
        raise SystemExit(f'this code scores version {lu.SCORE_VERSION}, not {args.score_version}')
    if pilot and mode != 'score-only':
        raise SystemExit('a rescoring study runs in score-only mode')
    cell = config['cells'][args.cell]
    start, stop = config['seeds']
    seeds = list(range(start, stop)) if args.seeds is None else [s for s in args.seeds if start <= s < stop]
    from neuralplsi.native import library
    library()   # build the native library once, before any worker starts
    cap = int(os.environ.get('SLURM_CPUS_PER_TASK', args.workers))
    workers = max(1, min(args.workers, cap, len(seeds)))
    tasks = [(str(args.root), args.run_id, args.study, cell, seed, mode, args.retry_failed, settings) for seed in seeds]
    print(f'{mode} {args.run_id} study {args.study} task {args.cell} {cell["cell_id"]}: {len(seeds)} seeds, '
          f'{workers} workers, {datetime.datetime.now().isoformat(timespec="seconds")}', flush=True)
    counts = {}
    start_time = time.time()
    if workers == 1:
        results = map(process_seed, tasks)
        pool = None
    else:
        pool = get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers)
        results = pool.imap_unordered(process_seed, tasks)
    try:
        for res in results:
            counts[res['status']] = counts.get(res['status'], 0)+1
            extra = (f" fit {res['time_fit']:.1f}s epochs {res['epochs']} rss {res['peak_rss_bytes']/2**20:.0f}MB "
                     f"arms {res['arms']}" if res['status'] == 'ok' else f" {res.get('reason')}")
            print(f"seed {res['seed']}: {res['status']}{' (fitted)' if res['fitted'] else ''}{extra}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    print(f'done in {time.time()-start_time:.0f}s: {counts}; peak child RSS '
          f'{peak_rss_bytes(resource.RUSAGE_CHILDREN)/2**20:.0f}MB, main {peak_rss_bytes()/2**20:.0f}MB', flush=True)
    if mode == 'score-only' and counts.get('missing_pilot'):
        print(f"{counts['missing_pilot']} seeds have no pilot; score-only did not train them", flush=True)


def _arm_summary(arm, slim=False):
    keep = ('status', 'reason', 'retained', 'dropped', 'beta', 'gamma', 'se', 'cov', 'alpha', 'tau', 'direction_coef',
            'direction_se', 'step_se_max', 'large_step', 'sign_flag', 'cond_scaled', 'cond_raw', 'eig_min_scaled',
            'solve_residual', 'score_norm', 'residual_information', 'time')
    if not slim:
        return {k: arm.get(k) for k in keep if k in arm}
    # score version 2 records: the named contrasts instead of the covariance, the scale
    # coefficients only, and counts instead of column lists (the per-seed files keep everything)
    out = {k: arm.get(k) for k in ('status', 'reason', 'dropped', 'beta', 'gamma', 'se', 'alpha', 'tau', 'step_se_max',
                                   'large_step', 'sign_flag', 'cond_scaled', 'eig_min_scaled', 'solve_residual',
                                   'selected', 'selection', 'time') if k in arm}
    if arm.get('status') != 'failed':
        cov = np.asarray(arm['cov'], dtype=np.float64)
        est = np.r_[arm['beta'], arm['gamma']]
        out['contrasts'] = {name: [float(c @ est), float(np.sqrt(max(c @ cov @ c, 0.)))]
                            for name, c in CONTRAST_DIRECTIONS.items()}
        out['scale'] = {k: [arm['direction_coef'].get(k), arm['direction_se'].get(k)] for k in ('v', 'j')
                        if k in arm.get('direction_coef', {})}
        out['n_retained'] = len(arm.get('retained', []))
    return out


def _pair_summary(pair):
    if pair.get('status') != 'ok':
        return pair
    block = lambda h: {k: h.get(k) for k in ('H', 'df', 'p_value', 'reject', 'min_eigenvalue')}
    return dict(status='ok', vi=pair['vi'], H_contrast=pair['H_contrast'], H_gamma=block(pair['H_gamma']),
                H_tangent=block(pair['H_tangent']), min_eigenvalue_difference=pair['min_eigenvalue_difference'])


def validate_cell(job):
    """Validate one cell of a study: per-seed checks and the cell's records and diagnostics rows,
    written to two files of out_dir (the caller concatenates them in task order). For a reused
    seed of Study U the pilot, native.json, scores and diagnostics are read from the source runs
    (core_v1's plan) and the record names its source."""
    root, run_id, study, config, cell, seeds, manifest_engine, out_dir = job
    root = Path(root)
    pilot_run = config.get('pilot_run')
    h_cell = for_cell(config['score_hash'], cell)
    slim = for_cell(config['score_config'], cell)['score_version'] != 'link_update/1'
    link_study = study in LINK_STUDIES
    counts = dict(expected=0, fit_ok=0, fit_failed=0, missing_pilot=0, native_ok=0, scores_ok=0, diagnostics_ok=0,
                  partial_files=0, arms={}, reused=0, reuse_failed=0, link_ok=0)
    problems, archive_cmp, regressions, code_versions, source_code_versions = [], [], [], set(), set()
    complete = True
    archive = None if pilot_run else load_archive(cell)
    out_dir = Path(out_dir)
    rec_stream = open(out_dir/f'{study}_{cell["task"]:04d}.records.jsonl', 'w')
    diag_stream = open(out_dir/f'{study}_{cell["task"]:04d}.diagnostics.jsonl', 'w')
    for seed in seeds:
        counts['expected'] += 1
        d = seed_dir(root, run_id, study, cell, seed)
        segment = reuse_segment(cell, seed)
        where = f'{study}/{cell["cell_id"]}/{seed}'
        if d.exists() and any(p.name.startswith('.') and '.tmp' in p.name for p in d.iterdir()):
            counts['partial_files'] += 1
            problems.append(f'{where}: temporary file left by an interrupted write')
        try:
            link = read_json(d/'link.json') if link_study else None
            if segment is not None:
                if link is None:
                    complete = False
                    counts['missing_pilot'] += 1
                    continue
                if link.get('status') != 'ok':
                    counts['reuse_failed'] += 1
                    problems.append(f'{where}: reuse check failed ({link.get("error")})')
                    continue
                src, scores_dir, h = source_paths(root, cell, seed, segment)
                counts['reused'] += 1
            else:
                src = seed_dir(root, pilot_run, study, cell, seed) if pilot_run else d
                scores_dir, h = d, h_cell
            fit = read_json(src/'fit.json')
            native = read_json(src/'native.json')
            scores = read_json(scores_dir/f'scores.{h}.json')
            diag = read_json(scores_dir/f'diagnostics.{h}.json')
        except ValueError as err:
            problems.append(f'{where}: {err}')
            complete = False
            continue
        source = None if segment is None else {k: segment[k] for k in ('pilot_run', 'scores_run', 'study')}
        extra = {}
        if link_study:
            extra = dict(source=source, link_error=None if link is None else link.get('link'),
                         link_status=None if link is None else link.get('status'))
            if link is None:
                complete = False
            elif link.get('status') == 'ok':
                counts['link_ok'] += 1
        if fit is None:
            counts['missing_pilot'] += 1
            complete = False
            continue
        if fit.get('status') != 'ok':
            counts['fit_failed'] += 1
            rec_stream.write(json.dumps(clean(dict(
                study=study, task=cell['task'], cell_id=cell['cell_id'], seed=seed,
                **{k: cell[k] for k in ld.CELL_FIELDS}, fit_status='failed', fit_error=fit.get('error'),
                data=fit.get('data'), **extra)), sort_keys=True)+'\n')
            continue
        counts['fit_ok'] += 1
        for record, label in ((fit, 'fit'), (scores, 'scores'), (diag, 'diagnostics')):
            if record is not None and (record.get('seed') != seed or record.get('cell_id') != cell['cell_id']):
                problems.append(f'{where}: {label} record belongs to {record.get("cell_id")}/{record.get("seed")}')
        if fit.get('engine_sha256') != manifest_engine:
            problems.append(f'{where}: pilot built with a different engine')
        if link is not None and link.get('model_sha256') != fit.get('model_sha256'):
            problems.append(f'{where}: link.json was computed from a different pilot')
        if native is not None and native.get('status') == 'ok':
            counts['native_ok'] += 1
        if scores is None or diag is None or native is None:
            complete = False
        if segment is None and scores is not None and scores.get('regression') is not None:
            regressions.append(scores['regression'])
        if scores is not None and scores.get('status') == 'ok':
            counts['scores_ok'] += 1
            (code_versions if segment is None else source_code_versions).add(canonical(scores.get('code')))
            if scores.get('model_sha256') != fit.get('model_sha256'):
                problems.append(f'{where}: scores computed from a different pilot')
            for name, arm in scores['arms'].items():
                counts['arms'].setdefault(name, {})
                counts['arms'][name][arm['status']] = counts['arms'][name].get(arm['status'], 0)+1
        if diag is not None and diag.get('status') == 'ok':
            counts['diagnostics_ok'] += 1
        if archive is not None and native is not None and native.get('status') == 'ok' and seed in archive:
            old = archive[seed]
            archive_cmp.append(dict(
                cell_id=cell['cell_id'], seed=seed,
                gamma_diff=float(np.abs(np.subtract(native['gamma'], old['gamma'])).max()),
                beta_diff=float(np.abs(np.subtract(native['beta'], old['beta'])).max()),
                gamma_se_rel=float(np.abs(np.divide(native['gamma_se'], old['frozen']['gamma_se'])-1).max()),
                epochs_equal=fit['fit_diagnostics'].get('iterations') == old.get('epochs')))
        rec_stream.write(json.dumps(clean(dict(
            study=study, task=cell['task'], cell_id=cell['cell_id'], seed=seed,
            **{k: cell[k] for k in ld.CELL_FIELDS}, fit_status='ok', model_sha256=fit['model_sha256'],
            epochs=fit['fit_diagnostics'].get('iterations'), best_epoch=fit['fit_diagnostics'].get('best_epoch'),
            correction_iterations=fit['fit_diagnostics'].get('correction_iterations'),
            time_fit=fit.get('time_fit'), fit_peak_rss_bytes=fit.get('peak_rss_bytes'), grid=fit.get('grid'),
            data=fit.get('data'), fitted=None if scores is None else scores.get('fitted'),
            native=None if native is None else {k: native.get(k) for k in
                                                ('status', 'beta', 'gamma', 'se', 'newton_beta', 'newton_gamma',
                                                 'min_eigenvalue', 'time', 'error')},
            scores_status=None if scores is None else scores.get('status'),
            scores_error=None if scores is None else scores.get('error'),
            common=None if scores is None else scores.get('common'),
            arms=None if scores is None or scores.get('status') != 'ok' else
            {name: _arm_summary(arm, slim) for name, arm in scores['arms'].items()},
            **({} if not slim or scores is None or scores.get('status') != 'ok' else dict(
                pairs={k: _pair_summary(v) for k, v in scores['common'].get('diagnostics', {}).items()},
                regression=None if scores.get('regression') is None else
                {k: v for k, v in scores['regression'].items() if k != 'arms'})), **extra)), sort_keys=True)+'\n')
        if diag is not None:
            diag_stream.write(json.dumps(clean(dict(
                study=study, task=cell['task'], cell_id=cell['cell_id'], seed=seed,
                **{k: cell[k] for k in ld.CELL_FIELDS},
                **{k: diag.get(k) for k in ('status', 'arms', 'scale', 'stability', 'ghat_source', 'index_sd', 'error')},
                **({} if not link_study else dict(source=source)))), sort_keys=True)+'\n')
    rec_stream.close()
    diag_stream.close()
    return dict(task=cell['task'], counts=counts, problems=problems, archive_cmp=archive_cmp, regressions=regressions,
                code_versions=sorted(code_versions), source_code_versions=sorted(source_code_versions),
                complete=complete)


def cmd_validate(args):
    root, run_id = Path(args.root), args.run_id
    manifest = load_manifest(root, run_id)
    studies = args.studies or sorted(manifest['studies'])
    report = dict(run_id=run_id, checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                  manifest_engine=manifest['common']['engine_sha256'], studies={}, problems=[])
    code_versions, source_code_versions = set(), set()
    complete = True
    run_dir = root/run_id
    parts = run_dir/f'.validate{os.getpid()}'
    parts.mkdir(parents=True, exist_ok=True)
    order = []
    for study in studies:
        config = manifest['studies'][study]
        start, stop = config['seeds']
        cells = [c for c in config['cells'] if args.tasks is None or c['task'] in args.tasks]
        seeds = list(range(start, stop)) if args.seeds is None else [s for s in args.seeds if start <= s < stop]
        jobs = [(str(root), run_id, study, config, cell, seeds, manifest['common']['engine_sha256'], str(parts))
                for cell in cells]
        workers = max(1, min(args.workers, len(jobs)))
        if workers == 1:
            results = list(map(validate_cell, jobs))
        else:
            with get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers) as pool:
                results = list(pool.imap(validate_cell, jobs))
        counts = dict(expected=0, fit_ok=0, fit_failed=0, missing_pilot=0, native_ok=0, scores_ok=0, diagnostics_ok=0,
                      partial_files=0, arms={}, reused=0, reuse_failed=0, link_ok=0)
        archive_cmp, regressions = [], []
        for res in results:
            order.append((study, res['task']))
            complete = complete and res['complete']
            report['problems'].extend(res['problems'])
            archive_cmp.extend(res['archive_cmp'])
            regressions.extend(res['regressions'])
            code_versions.update(res['code_versions'])
            source_code_versions.update(res['source_code_versions'])
            for k, v in res['counts'].items():
                if k == 'arms':
                    for name, by_status in v.items():
                        for status, count in by_status.items():
                            counts['arms'].setdefault(name, {})
                            counts['arms'][name][status] = counts['arms'][name].get(status, 0)+count
                else:
                    counts[k] += v
        if study not in LINK_STUDIES:
            for k in ('reused', 'reuse_failed', 'link_ok'):
                counts.pop(k)
        if regressions:
            ok = [r for r in regressions if r.get('status') == 'ok']
            counts['regression'] = dict(
                compared=len(ok), unavailable=len(regressions)-len(ok),
                with_mismatches=sum(bool(r['mismatches']) for r in ok),
                max_estimate=max((r['max_estimate'] for r in ok), default=None),
                max_se=max((r['max_se'] for r in ok), default=None), max_cov=max((r['max_cov'] for r in ok), default=None),
                passed=bool(ok and len(ok) == len(regressions) and not any(r['mismatches'] for r in ok)
                            and max(r['max_estimate'] for r in ok) <= 1e-12 and max(r['max_se'] for r in ok) <= 1e-12))
            if not counts['regression']['passed']:
                report['problems'].append(f'{study}: version-1 arms do not reproduce the stored scores '
                                          f'(acceptance test 1)')
        if archive_cmp:
            identical = [row for row in archive_cmp if row['gamma_diff'] <= 1e-6 and row['epochs_equal']]
            counts['archive_comparison'] = dict(
                compared=len(archive_cmp), identical_gamma_and_epochs=len(identical),
                max_gamma_diff=max(row['gamma_diff'] for row in archive_cmp),
                max_gamma_se_rel=max(row['gamma_se_rel'] for row in archive_cmp),
                rows=archive_cmp if len(archive_cmp) <= 50 else archive_cmp[:50])
        report['studies'][study] = counts
    report['code_versions'] = len(code_versions)
    report['source_code_versions'] = len(source_code_versions)
    if len(code_versions) > 1:
        report['problems'].append('scores were computed with more than one version of the scoring code')
    report['complete'] = bool(complete and not report['problems'])
    report['scope'] = dict(tasks=args.tasks, seeds=args.seeds)
    for kind in ('records', 'diagnostics'):
        temporary = run_dir/f'.{kind}.jsonl.tmp{os.getpid()}'
        lines = 0
        with open(temporary, 'w') as out:
            for study, task in order:
                part = parts/f'{study}_{task:04d}.{kind}.jsonl'
                with open(part) as stream:
                    for line in stream:
                        out.write(line)
                        lines += 1
                part.unlink()
        os.replace(temporary, run_dir/f'{kind}.jsonl')
        report.setdefault('files', {})[kind] = lines
    parts.rmdir()
    atomic_json(run_dir/'validation.json', clean(report))
    print(json.dumps(clean({k: v for k, v in report.items() if k != 'studies'}), indent=1)[:4000])
    for study, counts in report['studies'].items():
        summary = {k: v for k, v in counts.items() if k not in ('archive_comparison',)}
        print(study, json.dumps(summary))
        if 'archive_comparison' in counts:
            print(study, 'archive', json.dumps({k: v for k, v in counts['archive_comparison'].items() if k != 'rows'}))
    if args.require_complete and not report['complete']:
        raise SystemExit(1)


def load_archive(cell):
    """Per-seed rows of the historical scale study for the same cell, if any (normal
    exposures and the AdamW route only: a cell with a non-default optional field has none)."""
    if cell['design'] != 'independent' or len(ld.key_fields(cell)) != len(ld.CELL_FIELDS):
        return None
    path = ARCHIVE/f"{cell['n']}_{cell['width']}_{cell['outcome']}_{cell['link']}.jsonl"
    if not path.exists():
        return None
    return {row['seed']: row for row in map(json.loads, path.read_text().splitlines())}


# -------------------------------------------------------------- reuse check

def reuse_check_seed(task):
    """core_v1's reuse check for one seed, with a rescoring by this code compared with the
    stored source scores (acceptance test 1's comparison)."""
    root, cell, seed, segment, settings = task
    settings = cell_settings(settings, cell)
    start = time.perf_counter()
    row = dict(cell_id=cell['cell_id'], task=cell['task'], seed=seed, source=segment)
    try:
        X, Z, y, _ = ld.make_data(cell, seed, settings['rho'])
        problem, details = check_reuse(root, cell, seed, segment, settings, X, Z, y)
        row.update(problem=problem, **details)
        if problem is None:
            pilot_dir, scores_dir, h = source_paths(root, cell, seed, segment)
            fit = read_json(pilot_dir/'fit.json')
            with np.load(pilot_dir/'pilot.npz') as stored:
                pilot = {k: stored[k] for k in stored.files}
            new = clean(run_scores(cell, seed, X, Z, y, pilot, fit, cell['study'], settings))
            old = read_json(scores_dir/f'scores.{h}.json')
            row['regression'] = {k: v for k, v in regression(new, old).items() if k != 'arms'}
    except Exception as err:
        row.update(problem=f'{type(err).__name__}: {err}', traceback=traceback.format_exc(limit=5))
    reg = row.get('regression') or {}
    row['passed'] = bool(row.get('problem') is None and row.get('score_hash_equal') and reg.get('status') == 'ok'
                         and not reg.get('mismatches') and reg.get('max_estimate', 1.) <= 1e-12
                         and reg.get('max_se', 1.) <= 1e-12)
    row['time'] = time.perf_counter()-start
    return row


def cmd_reuse_check(args):
    """For a grouped study with reused pilots (Study U): the first and last seed of every reuse
    segment of every cell. Writes reuse_check.json; exits 1 unless every seed passes."""
    manifest = load_manifest(args.root, args.run_id)
    config = manifest['studies'][args.study]
    settings = settings_for(manifest, args.study)
    tasks = [(str(args.root), cell, seed, segment, settings) for cell in config['cells']
             for segment in cell.get('sources') or [] for seed in sorted({segment['seeds'][0], segment['seeds'][1]-1})]
    from neuralplsi.native import library
    library()
    cap = int(os.environ.get('SLURM_CPUS_PER_TASK', args.workers))
    workers = max(1, min(args.workers, cap, len(tasks)))
    print(f'reuse check {args.run_id} study {args.study}: {len(tasks)} seeds, {workers} workers', flush=True)
    if workers == 1:
        rows = list(map(reuse_check_seed, tasks))
    else:
        with get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers) as pool:
            rows = list(pool.imap_unordered(reuse_check_seed, tasks))
    rows.sort(key=lambda r: (r['task'], r['seed']))
    failed = [r for r in rows if not r['passed']]
    regs = [r['regression'] for r in rows if r.get('regression', {}).get('status') == 'ok']
    report = dict(run_id=args.run_id, study=args.study, checked=len(rows), passed=len(rows)-len(failed),
                  all_passed=not failed and bool(rows),
                  sources=sorted({f"{r['source']['scores_run']}/{r['source']['study']}" for r in rows}),
                  max_estimate=max((r['max_estimate'] for r in regs), default=None),
                  max_se=max((r['max_se'] for r in regs), default=None),
                  max_cov=max((r['max_cov'] for r in regs), default=None),
                  failures=[{k: r.get(k) for k in ('cell_id', 'seed', 'problem', 'score_hash_equal', 'regression')}
                            for r in failed], rows=rows)
    atomic_json(Path(args.root)/args.run_id/'reuse_check.json', clean(report))
    print(json.dumps(clean({k: v for k, v in report.items() if k != 'rows'}), indent=1)[:6000], flush=True)
    if failed:
        raise SystemExit(1)


# ------------------------------------------------------------------- replay

REPLAY_CELLS = [('binary', 2000), ('binary', 100000), ('cox', 2000), ('cox', 100000)]


def replay_seed(task):
    """Stage R: score one cached width-32 fit. The cache's `b` is the pilot beta,
    `yhat` the three gamma estimates, `g` the fitted link on `grid` and `se` the
    native marginal gamma SEs; X, Z and y are regenerated from the seed."""
    ref, root, run_id, outcome, n, seed = task
    cell = dict(n=n, width=32, outcome=outcome, link='sigmoid', design='independent', study='R', task=None)
    cell['cell_id'] = ld.cell_id(cell)
    path = Path(ref)/'cache'/f'{outcome}_{n}_32_{seed}_0.001.npz'
    d = seed_dir(root, run_id, 'R', cell, seed)
    d.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return dict(cell_id=cell['cell_id'], seed=seed, status='missing_cache', reason=str(path))
    with np.load(path) as stored:
        cache = {k: stored[k] for k in stored.files}
    X, Z, y, u0 = ld.make_data(cell, seed, RHO)
    beta, gamma = np.asarray(cache['b'], dtype=np.float64), np.asarray(cache['yhat'], dtype=np.float64)
    res = lu.score_from_grid(X, Z, y, outcome, beta, gamma, cache['grid'], cache['g'], arms=REPLAY_METHODS)
    native_se = np.asarray(cache['se'], dtype=np.float64)
    ghat = np.interp(u0, np.asarray(cache['grid'], dtype=np.float64), np.asarray(cache['g'], dtype=np.float64))
    terms, scale = ld.decompose(X, Z, y, outcome, 'sigmoid', 'independent', ghat, ['native_frozen']+REPLAY_METHODS)
    record = dict(status='ok', cache=str(path), cache_sha256=file_sha256(path), cell_id=cell['cell_id'], seed=seed,
                  outcome=outcome, n=n, data_fingerprint=array_fingerprint(X, Z, y), code=code_hashes(),
                  native_frozen=dict(gamma=gamma, gamma_se=native_se, note='no native beta covariance in the cache'),
                  arms=res['arms'], common=res['common'], decomposition=terms, scale=scale,
                  gamma_hits=dict(native_frozen=(np.abs(gamma-ld.GAMMA0) <= lu.Z_CRIT*native_se).tolist()))
    atomic_json(d/'replay.json', clean(record))
    return dict(cell_id=cell['cell_id'], seed=seed, status='ok')


def cmd_replay(args):
    ref = Path(args.ref)
    if not (ref/'cache').is_dir():
        raise SystemExit(f'{ref}/cache not found: unpack NeuralPLSI_inference_source.zip and pass its directory')
    tasks = [(str(ref), str(args.root), args.run_id, o, n, seed) for o, n in REPLAY_CELLS for seed in range(100)]
    workers = max(1, args.workers)
    with get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers) as pool:
        out = list(pool.imap_unordered(replay_seed, tasks))
    counts = {}
    for row in out:
        counts[row['status']] = counts.get(row['status'], 0)+1
    print(f'replay {args.run_id}: {counts}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(OUTPUT), help='output root (default output/sandwich/link_update)')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('manifest')
    p.add_argument('--run-id', required=True)
    p.add_argument('--studies', nargs='+', choices=list(METHODS), required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--stop', type=int, default=200)
    p.add_argument('--pilot-run', help='rescore the saved pilots of this run (Study P); its cells and seeds are used')
    for name in ('run', 'score-only'):
        p = sub.add_parser(name)
        p.add_argument('--run-id', required=True)
        p.add_argument('--study', choices=list(METHODS), required=True)
        p.add_argument('--cell', type=int, required=True)
        p.add_argument('--workers', type=int, default=1)
        p.add_argument('--seeds', type=int, nargs='+')
        p.add_argument('--retry-failed', action='store_true')
        p.add_argument('--pilot-run', help='checked against the manifest (a rescoring study)')
        p.add_argument('--score-version', help=f'checked against this code ({lu.SCORE_VERSION})')
    p = sub.add_parser('reuse-check')
    p.add_argument('--run-id', required=True)
    p.add_argument('--study', choices=sorted(GROUPED_METHODS), default='U')  # reuse-check
    p.add_argument('--workers', type=int, default=1)
    p = sub.add_parser('replay')
    p.add_argument('--ref', required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--workers', type=int, default=1)
    p = sub.add_parser('validate')
    p.add_argument('--run-id', required=True)
    p.add_argument('--studies', nargs='+')
    p.add_argument('--tasks', type=int, nargs='+', help='only these cells (a smoke run)')
    p.add_argument('--seeds', type=int, nargs='+', help='only these seeds (a smoke run)')
    p.add_argument('--workers', type=int, default=1, help='cells validated in parallel')
    p.add_argument('--require-complete', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'manifest':
        cmd_manifest(args)
    elif args.command in ('run', 'score-only'):
        cmd_run(args, args.command)
    elif args.command == 'replay':
        cmd_replay(args)
    elif args.command == 'reuse-check':
        cmd_reuse_check(args)
    else:
        cmd_validate(args)


if __name__ == '__main__':
    main()
