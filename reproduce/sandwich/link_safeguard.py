"""Run safeguard_v1 (added after the core_v1 results): core_v1's AdamW + frozen correction fits
held to the safeguarded frozen correction (NeuralPLSI's docstring), from their saved pilots.

    python reproduce/sandwich/link_safeguard.py manifest
    python reproduce/sandwich/link_safeguard.py check  --task T [--workers W]   (T: a core_v1 cell)
    python reproduce/sandwich/link_safeguard.py refine [--workers W]
    python reproduce/sandwich/link_safeguard.py merge  [--workers W]
    python reproduce/sandwich/link_safeguard.py identity [--seeds K] [--workers W]
    python reproduce/sandwich/link_safeguard.py table [--out FILE]

check   For every dataset of core_v1 (all five designs), the saved pilot (core_v1's own, or
        the source run's it reuses) is loaded, the data regenerated and matched to the pilot's
        fingerprint, and the frozen correction's test run on the pilot as saved
        (NativeModel.refine(correct=False)): the frozen Hessian positive definite (Cholesky)
        and every remaining Newton step below 0.01 of its SE. One row per dataset in
        <root>/safeguard_v1/check/<task>.jsonl.
refine  The datasets that fail, in every design, are re-refined from their saved pilots
        (NativeModel.refine, seeded by the training seed as a fit is): the damped correction
        from the saved state, the test, and up to three restarts from new seeded
        initializations where damping is not enough. Each re-refined pilot is saved and
        scored under <root>/safeguard_v1/U/<cell>/<seed>/ by link_experiment.process_seed,
        as core_v1's pilots were: the native frozen sandwich, every scoring arm, the
        diagnostics and the link error. (Until 2026-12-21 only the independent design was
        re-refined; the user then asked for the four dependence designs too.)
merge   safeguard_v1 as a core run: core_v1's manifest, records.jsonl and diagnostics.jsonl,
        with the rows of the re-refined datasets replaced by this run's
        (link_experiment.validate_cell) and every other row core_v1's line, unchanged, so that
        summarize_core.py reads it as it reads core_v1 (--run-id safeguard_v1). check.jsonl
        gathers every dataset's test; validation.json adds this run's counts to core_v1's.
table   Per cell (design, n, outcome, link): datasets tested, failing the test (not positive
        definite; a remaining step of at least 0.01 SE), and of the re-refined ones how many
        pass, restarted and took a damped step, from check.jsonl and the re-refined fit.json
        files. Written to results/sandwich/link_update/main/tables/safeguard.csv.

identity  The gate before check: core_v1's independent-design datasets, seeds 0 to K-1 of every
        cell, fitted afresh by the current engine (link_experiment.fit_pilot) and compared with
        core_v1's saved pilot: a fit that took no damped step and no restart must give the same
        coefficients and link values, bit for bit; the others are reported with their largest
        change in units of core_v1's native frozen SE. Rows in <root>/safeguard_v1/identity.jsonl.

Run on BigPurple in the container (link_safeguard.slurm): simulate_data depends on LAPACK, so
only the container regenerates core_v1's data.
"""
import argparse
import datetime
import json
import os
import sys
import tempfile
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]/'python'), str(Path(__file__).resolve().parent)]

import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402
import results_layout as rl  # noqa: E402

RUN_ID, SOURCE, STUDY = 'safeguard_v1', 'core_v1', 'U'
REFINED = tuple(ld.DESIGNS)          # the designs whose failing fits are re-refined: all five
IDENTITY_DESIGN = 'independent'      # the identity gate's cells
TEST_FIELDS = ('refinement_converged', 'remaining_newton_beta', 'remaining_newton_gamma', 'positive_definite')
REFINE_FIELDS = ('restarts', 'damped_steps', 'correction_iterations') + TEST_FIELDS


def source_dir(root, cell, seed):
    """The directory of core_v1's pilot of a dataset: its own, or the source run's it reuses."""
    segment = le.reuse_segment(cell, seed)
    if segment is None:
        return le.seed_dir(root, SOURCE, STUDY, cell, seed)
    return le.source_paths(root, cell, seed, segment)[0]


def own_cell(cell):
    """A core_v1 cell as this run's: its datasets are this run's, never a source run's."""
    return dict(cell, sources=[])


def load_run(root):
    manifest = le.load_manifest(root, RUN_ID)
    if manifest['safeguard']['engine_sha256'] != le.engine_sha():
        raise SystemExit('core/src/neuralplsi.cpp changed since the manifest was written: use a new run id')
    core = le.load_manifest(root, SOURCE)
    return manifest, core, le.settings_for(core, STUDY)


# ------------------------------------------------------------------- check

def check_seed(task):
    root, cell, seed, settings = task
    from neuralplsi import NeuralPLSI
    settings = le.cell_settings(settings, cell)
    src = source_dir(root, cell, seed)
    row = dict(task=cell['task'], cell_id=cell['cell_id'], seed=seed, **{k: cell[k] for k in ld.CELL_FIELDS},
               source=str(src.relative_to(root)))
    fit = le.read_json(src/'fit.json')
    if fit is None or fit.get('status') != 'ok':
        return dict(row, status='no_pilot', fit_status=None if fit is None else fit.get('status'))
    X, Z, y, _ = ld.make_data(cell, seed, settings['rho'])
    if le.array_fingerprint(X, Z, y) != fit['data_fingerprint']:
        return dict(row, status='data_mismatch')
    if le.file_sha256(src/'pilot.model') != fit['model_sha256']:
        return dict(row, status='model_mismatch')
    start = time.perf_counter()
    try:
        test = NeuralPLSI.load(src/'pilot.model').net.refine(X, Z, y, correct=False)
    except Exception as err:
        return dict(row, status='failed', error=f'{type(err).__name__}: {err}')
    return dict(row, status='ok', model_sha256=fit['model_sha256'], time=time.perf_counter()-start,
                correction_iterations=fit['fit_diagnostics'].get('correction_iterations'),
                **{k: test[k] for k in TEST_FIELDS})


def check_rows(root):
    rows = []
    for path in sorted((root/RUN_ID/'check').glob('*.jsonl')):
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def failing(rows):
    """The datasets this run re-refines: a pilot that fails the test, in a design of REFINED."""
    return [r for r in rows if r['design'] in REFINED and r['status'] == 'ok' and not r['refinement_converged']]


# ------------------------------------------------------------------ refine

def refine_seed(task):
    """One failing dataset: link_experiment's per-seed pipeline, with the pilot fit replaced by
    the re-refinement of core_v1's saved pilot (resumable: a saved pilot is reused)."""
    root, cell, seed, settings = task
    src = source_dir(root, cell, seed)

    def refined_pilot(cell_, X, Z, y, settings_):
        from neuralplsi import NeuralPLSI
        model = NeuralPLSI.load(src/'pilot.model')
        model.net.refine(X, Z, y, random_state=settings_['train_seed'])
        return model

    original, le.fit_pilot = le.fit_pilot, refined_pilot
    try:
        report = le.process_seed((str(root), RUN_ID, STUDY, own_cell(cell), seed, 'run', False, settings))
    finally:
        le.fit_pilot = original
    fit = le.read_json(le.seed_dir(root, RUN_ID, STUDY, cell, seed)/'fit.json') or {}
    return dict(report, **{k: fit.get('fit_diagnostics', {}).get(k) for k in REFINE_FIELDS})


def run_pool(function, tasks, workers):
    workers = max(1, min(workers, int(os.environ.get('SLURM_CPUS_PER_TASK', workers)), len(tasks)))
    if workers == 1:
        yield from map(function, tasks)
        return
    pool = get_context('fork' if sys.platform != 'darwin' else 'spawn').Pool(workers)
    try:
        yield from pool.imap(function, tasks)
    finally:
        pool.close()
        pool.join()


# ---------------------------------------------------------------- identity

def identity_seed(task):
    root, cell, seed, settings = task
    settings = le.cell_settings(settings, cell)
    src = source_dir(root, cell, seed)
    fit, native = le.read_json(src/'fit.json'), le.read_json(src/'native.json')
    row = dict(task=cell['task'], cell_id=cell['cell_id'], seed=seed, **{k: cell[k] for k in ld.CELL_FIELDS})
    if fit is None or fit.get('status') != 'ok':
        return dict(row, status='no_pilot')
    X, Z, y, _ = ld.make_data(cell, seed, settings['rho'])
    start = time.perf_counter()
    model = le.fit_pilot(cell, X, Z, y, settings)
    seconds = time.perf_counter()-start
    with np.load(src/'pilot.npz') as stored:
        grid, values = stored['grid'], stored['values']
    old = np.r_[fit['beta'], fit['gamma']].astype(np.float64)
    new = np.r_[model.beta, model.gamma].astype(np.float64)
    link = le.link_values(model, grid)
    se = np.asarray(native['se'], dtype=np.float64) if native and native.get('status') == 'ok' else None
    d = model.fit_diagnostics
    return dict(row, status='ok', identical=bool(np.array_equal(old, new) and np.array_equal(values, link)),
                max_coef_diff=float(np.abs(new-old).max()),
                max_diff_in_se=None if se is None else float((np.abs(new-old)/se).max()),
                max_link_diff=float(np.abs(link.astype(np.float64)-values).max()),
                epochs_equal=d.get('iterations') == fit['fit_diagnostics'].get('iterations'),
                correction_iterations=[fit['fit_diagnostics'].get('correction_iterations'), d.get('correction_iterations')],
                time=seconds, **{k: d.get(k) for k in REFINE_FIELDS if k != 'correction_iterations'})


# ------------------------------------------------------------- subcommands

def cmd_manifest(args):
    root = Path(args.root)
    core = le.load_manifest(root, SOURCE)
    run_dir = root/RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    safeguard = dict(source_run=SOURCE, refined_designs=list(REFINED), engine_sha256=le.engine_sha(),
                     source_engine_sha256=core['common']['engine_sha256'], code=le.code_hashes(),
                     driver_sha256=le.file_sha256(Path(__file__)))
    existing = le.read_json(run_dir/'manifest.json')
    if existing is not None and existing.get('safeguard', {}).get('engine_sha256') != safeguard['engine_sha256']:
        raise SystemExit('The existing manifest has a different engine: use a new run id')
    manifest = dict(core, run_id=RUN_ID, safeguard=dict(
        safeguard, created_utc=existing['safeguard']['created_utc'] if existing else
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'), git=le.git_info(),
        software=le.versions()))
    le.atomic_json(run_dir/'manifest.json', le.clean(manifest))
    cells = core['studies'][STUDY]['cells']
    print(f'{RUN_ID}: {len(cells)} cells of {SOURCE} x seeds {core["studies"][STUDY]["seeds"]}; '
          f'engine {safeguard["engine_sha256"][:12]} (core_v1 {safeguard["source_engine_sha256"][:12]})')


def cmd_check(args):
    root = Path(args.root)
    _, core, settings = load_run(root)
    cell = core['studies'][STUDY]['cells'][args.task]
    start, stop = core['studies'][STUDY]['seeds']
    out = root/RUN_ID/'check'
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = list(run_pool(check_seed, [(root, cell, seed, settings) for seed in range(start, stop)], args.workers))
    le.atomic_write(out/f'{args.task:04d}.jsonl', ''.join(json.dumps(le.clean(r), sort_keys=True)+'\n' for r in rows).encode())
    status = {s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})}
    fails = sum(r['status'] == 'ok' and not r['refinement_converged'] for r in rows)
    print(f'task {args.task} {cell["cell_id"]}: {status}; failing the test {fails}; {time.time()-t0:.0f}s')


def cmd_refine(args):
    root = Path(args.root)
    _, core, settings = load_run(root)
    rows = check_rows(root)
    cells = core['studies'][STUDY]['cells']
    if len(rows) != len(cells)*(core['studies'][STUDY]['seeds'][1]-core['studies'][STUDY]['seeds'][0]):
        raise SystemExit(f'check is incomplete: {len(rows)} rows')
    bad = [r for r in rows if r['status'] not in ('ok', 'no_pilot')]
    if bad:
        raise SystemExit(f'{len(bad)} datasets could not be checked, e.g. {bad[0]}')
    todo = failing(rows)
    by_id = {c['cell_id']: c for c in cells}
    from neuralplsi.native import library
    library()
    print(f'{RUN_ID}: re-refining {len(todo)} datasets', flush=True)
    counts, t0 = {}, time.time()
    for res in run_pool(refine_seed, [(root, by_id[r['cell_id']], r['seed'], settings) for r in todo], args.workers):
        counts[res['status']] = counts.get(res['status'], 0)+1
        print(f"{res['cell_id']}/{res['seed']}: {res['status']} {res.get('reason') or ''} restarts {res['restarts']} "
              f"damped {res['damped_steps']} passed {res['refinement_converged']}", flush=True)
    print(f'done in {time.time()-t0:.0f}s: {counts}', flush=True)


def cmd_merge(args):
    root = Path(args.root)
    manifest, core, _ = load_run(root)
    rows = check_rows(root)
    todo = failing(rows)
    config = core['studies'][STUDY]
    cells = {c['cell_id']: c for c in config['cells']}
    seeds = {}
    for r in todo:
        seeds.setdefault(r['cell_id'], []).append(r['seed'])
    run_dir = root/RUN_ID
    replaced, replaced_diag, problems, counts = {}, {}, [], {}
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(str(root), RUN_ID, STUDY, config, own_cell(cells[c]), sorted(s), manifest['safeguard']['engine_sha256'],
                 tmp) for c, s in seeds.items()]
        for res in run_pool(le.validate_cell, jobs, args.workers):
            problems += res['problems']
            if not res['complete']:
                problems.append(f'task {res["task"]}: incomplete')
            for k, v in res['counts'].items():
                if isinstance(v, (int, float)):
                    counts[k] = counts.get(k, 0)+v
        for path in sorted(Path(tmp).glob('*.records.jsonl')):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                fit = le.read_json(le.seed_dir(root, RUN_ID, STUDY, cells[r['cell_id']], r['seed'])/'fit.json')
                r['safeguard'] = dict(re_refined=True, source_model_sha256=next(
                    x['model_sha256'] for x in todo if (x['cell_id'], x['seed']) == (r['cell_id'], r['seed'])),
                    **{k: fit['fit_diagnostics'].get(k) for k in REFINE_FIELDS}, time_refine=fit.get('time_fit'))
                replaced[(r['cell_id'], r['seed'])] = json.dumps(le.clean(r), sort_keys=True)+'\n'
        for path in sorted(Path(tmp).glob('*.diagnostics.jsonl')):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                replaced_diag[(r['cell_id'], r['seed'])] = line+'\n'
    if len(replaced) != len(todo):
        problems.append(f'{len(replaced)} records for {len(todo)} re-refined datasets')
    used = {}
    for name, new in (('records.jsonl', replaced), ('diagnostics.jsonl', replaced_diag)):
        used[name] = 0
        temporary = run_dir/f'.{name}.tmp{os.getpid()}'
        with open(root/SOURCE/name) as source, open(temporary, 'w') as out:
            for line in source:
                r = json.loads(line)
                key = (r['cell_id'], r['seed'])
                if key in new:
                    out.write(new[key])
                    used[name] += 1
                else:
                    out.write(line)
        os.replace(temporary, run_dir/name)
        if used[name] != len(new):
            problems.append(f'{name}: {used[name]} of {len(new)} replacement rows matched a core_v1 row')
    with open(run_dir/'check.jsonl', 'w') as out:
        for r in rows:
            out.write(json.dumps(r, sort_keys=True)+'\n')
    core_validation = json.loads((root/SOURCE/'validation.json').read_text())
    tested = [r for r in rows if r['status'] == 'ok']
    by_design = {}
    for r in tested:
        d = by_design.setdefault(r['design'], dict(tested=0, failing=0, not_positive_definite=0, step_above=0))
        d['tested'] += 1
        d['failing'] += not r['refinement_converged']
        d['not_positive_definite'] += not r['positive_definite']
        d['step_above'] += max(r['remaining_newton_beta'], r['remaining_newton_gamma']) >= .01
    refined = [json.loads(v)['safeguard'] for v in replaced.values()]
    report = dict(core_validation, run_id=RUN_ID, problems=core_validation.get('problems', [])+problems,
                  complete=bool(core_validation.get('complete')) and not problems,
                  safeguard=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                                 datasets=len(rows), no_pilot=sum(r['status'] == 'no_pilot' for r in rows),
                                 tests=by_design, re_refined=len(todo), replaced=used, counts=counts,
                                 passed_after=sum(bool(s['refinement_converged']) for s in refined),
                                 restarted=sum((s['restarts'] or 0) > 0 for s in refined),
                                 restarts={str(k): sum(s['restarts'] == k for s in refined) for k in range(4)},
                                 damped=sum((s['damped_steps'] or 0) > 0 for s in refined), problems=problems))
    le.atomic_json(run_dir/'validation.json', le.clean(report))
    print(json.dumps(le.clean(report['safeguard']), indent=1))
    if problems:
        raise SystemExit(f'{len(problems)} problems, e.g. {problems[0]}')


def cmd_identity(args):
    root = Path(args.root)
    _, core, settings = load_run(root)
    cells = [c for c in core['studies'][STUDY]['cells'] if c['design'] == IDENTITY_DESIGN]
    tasks = [(root, cell, seed, settings) for cell in cells for seed in range(args.seeds)]
    from neuralplsi.native import library
    library()
    t0 = time.time()
    rows = list(run_pool(identity_seed, tasks, args.workers))
    le.atomic_write(root/RUN_ID/'identity.jsonl', ''.join(json.dumps(le.clean(r), sort_keys=True)+'\n' for r in rows).encode())
    ok = [r for r in rows if r['status'] == 'ok']
    clean_fits = [r for r in ok if r['restarts'] == 0 and r['damped_steps'] == 0]
    other = [r for r in ok if r not in clean_fits]
    broken = [r for r in clean_fits if not r['identical']]
    summary = dict(fits=len(rows), no_pilot=len(rows)-len(ok), undamped_unrestarted=len(clean_fits),
                   undamped_identical=len(clean_fits)-len(broken), damped_or_restarted=len(other),
                   damped_or_restarted_identical=sum(r['identical'] for r in other),
                   restarted=sum(r['restarts'] > 0 for r in other), epochs_differ=sum(not r['epochs_equal'] for r in ok),
                   failing_test=sum(not r['refinement_converged'] for r in ok),
                   max_change_in_se_damped_not_restarted=max([r['max_diff_in_se'] or 0 for r in other if r['restarts'] == 0],
                                                            default=0.), seconds=round(time.time()-t0))
    print(json.dumps(summary, indent=1))
    for r in sorted(other, key=lambda r: -(r['max_diff_in_se'] or 0))[:15]:
        print(f"  {r['cell_id']}/{r['seed']}: restarts {r['restarts']} damped {r['damped_steps']} identical "
              f"{r['identical']} change {r['max_diff_in_se']:.3g} SE")
    if broken:
        raise SystemExit(f'{len(broken)} fits without a damped step or restart differ from core_v1, e.g. '
                         f'{broken[0]["cell_id"]}/{broken[0]["seed"]}')


def cmd_table(args):
    import pandas as pd
    root = Path(args.root)
    _, core, _ = load_run(root)
    cells = {c['cell_id']: c for c in core['studies'][STUDY]['cells']}
    rows = [json.loads(line) for line in open(root/RUN_ID/'check.jsonl')]
    out = []
    for r in rows:
        if r['status'] != 'ok':
            raise SystemExit(f'{r["cell_id"]}/{r["seed"]}: {r["status"]}')
        step = max(r['remaining_newton_beta'], r['remaining_newton_gamma'])
        row = dict(design=r['design'], n=r['n'], outcome=r['outcome'], link=r['link'], tested=1,
                   failing=int(not r['refinement_converged']), not_positive_definite=int(not r['positive_definite']),
                   step_above_0_01=int(step >= .01), step_above_1=int(step >= 1), re_refined=0, passed_after=0,
                   restarted=0, damped=0)
        if r['design'] in REFINED and not r['refinement_converged']:
            fit = le.read_json(le.seed_dir(root, RUN_ID, STUDY, cells[r['cell_id']], r['seed'])/'fit.json')
            d = fit['fit_diagnostics']
            row.update(re_refined=1, passed_after=int(bool(d['refinement_converged'])),
                       restarted=int(d['restarts'] > 0), damped=int(d['damped_steps'] > 0))
        out.append(row)
    keys = ['design', 'n', 'outcome', 'link']
    table = pd.DataFrame(out).groupby(keys, sort=False).sum().reset_index()
    order = {d: i for i, d in enumerate(ld.DESIGNS)}
    table = table.sort_values(keys, key=lambda c: c.map(order) if c.name == 'design' else c)
    path = Path(args.out or rl.results_dir('core_v1')/'tables'/'safeguard.csv')
    table.to_csv(path, index=False)
    print(f'{len(table)} cells, {int(table.failing.sum())} failing, {int(table.re_refined.sum())} re-refined: {path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(le.OUTPUT))
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('manifest')
    p = sub.add_parser('check')
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--workers', type=int, default=1)
    for name in ('refine', 'merge'):
        sub.add_parser(name).add_argument('--workers', type=int, default=1)
    p = sub.add_parser('identity')
    p.add_argument('--seeds', type=int, default=10)
    p.add_argument('--workers', type=int, default=1)
    sub.add_parser('table').add_argument('--out')
    args = parser.parse_args(argv)
    dict(manifest=cmd_manifest, check=cmd_check, refine=cmd_refine, merge=cmd_merge,
         identity=cmd_identity, table=cmd_table)[args.command](args)


if __name__ == '__main__':
    main()
