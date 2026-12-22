"""Run index_v1: safeguard_v1's saved fits (the main tables' fits, all 270 cells of Study U)
scored with the arms fixed, both and both_index (score version link_update/3). No fit is redone.

    python reproduce/sandwich/link_index.py manifest
    python reproduce/sandwich/link_index.py expected
    python reproduce/sandwich/link_index.py score --task T [--workers W] [--seeds S ...]
    python reproduce/sandwich/link_index.py merge [--workers W] [--tasks T ...]

manifest  safeguard_v1's manifest with this run's scoring configuration (methods fixed, both and
          both_index; its own score hash).
expected  From safeguard_v1's records.jsonl, each dataset's model hash, one file per cell under
          <root>/index_v1/expected/: the fit every score below must use.
score     For each dataset of cell T: the saved fit (safeguard_v1's re-refined pilot where there is
          one, else core_v1's own or the source run's it reuses), checked before use: fit.json ok,
          its model hash equal to safeguard_v1's record, the regenerated data equal to its
          fingerprints, and pilot.model and pilot.npz equal to their recorded hashes. Then the arms
          are scored from the saved pilot and grid (link_experiment.run_scores) and written to
          <root>/index_v1/U/<cell>/<seed>/scores.<hash>.json. A missing or mismatched fit is
          recorded and scoring of that dataset stops; nothing is refitted.
merge     records.jsonl (one line per dataset: the arms' estimates, SEs, contrasts, status,
          dropped columns and condition number), check.jsonl and validation.json, with the checks
          made before any summary:
            1. fixed and both against safeguard_v1's records of the same fits (largest difference
               of an estimate in SE units and largest relative SE difference, per dataset);
            2. on linear_dep, both_index against safeguard_v1's both_shape (the same span).
          Stops (exit 1) if any dataset is missing, failed its checks or was not scored.

Run on BigPurple in the container (link_index.slurm): simulate_data depends on LAPACK.
"""
import argparse
import datetime
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2]/'python'), str(Path(__file__).resolve().parent)]

import link_design as ld  # noqa: E402
import link_experiment as le  # noqa: E402
import link_safeguard as ls  # noqa: E402
import summarize_core as sc  # noqa: E402

RUN_ID = 'index_v1'
SOURCE = 'safeguard_v1'
STUDY = 'U'
METHODS = ['fixed', 'both', 'both_index']
# check 1: fixed and both must reproduce safeguard_v1's numbers on the same fits. Fixed before the
# run: an estimate within 1e-6 of its SE and an SE within 1e-6 relative (the dependence cells' design
# had a different third column, so the shared blocks may differ at roundoff).
CHECK1_TOL = 1e-6
# check 2: on linear_dep, both_index and both_shape span the same space: within 1e-6 likewise.
CHECK2_TOL = 1e-6


def config():
    cfg = le._score_config(METHODS)
    return cfg, le.sha256(le.canonical(cfg))[:12]


def load(root):
    manifest = le.load_manifest(root, RUN_ID)
    source = le.load_manifest(root, SOURCE)
    settings = le.settings_for(source, STUDY)
    cfg, h = config()
    if manifest['index']['score_hash'] != h:
        raise SystemExit('the scoring configuration changed since the manifest was written: use a new run id')
    settings.update(methods=METHODS, score_config=cfg, score_hash=h)
    return manifest, source, settings


def pilot_dir(root, cell, seed):
    """The saved fit of a dataset in safeguard_v1: its re-refined pilot, else core_v1's (own or reused)."""
    own = le.seed_dir(root, SOURCE, STUDY, cell, seed)
    if (own/'fit.json').exists():
        return own
    return ls.source_dir(root, cell, seed)


# ---------------------------------------------------------------- manifest, expected

def cmd_manifest(args):
    root = Path(args.root)
    source = le.load_manifest(root, SOURCE)
    cfg, h = config()
    study = dict(source['studies'][STUDY], methods=METHODS, score_config=cfg, score_hash=h,
                 label='index_v1: the saved fits of safeguard_v1 scored with fixed, both and both_index')
    existing = le.read_json(root/RUN_ID/'manifest.json')
    manifest = dict(source, run_id=RUN_ID, studies={STUDY: study}, index=dict(
        source_run=SOURCE, score_hash=h, score_version=cfg['score_version'], methods=METHODS,
        check1_tol=CHECK1_TOL, check2_tol=CHECK2_TOL, code=le.code_hashes(), driver_sha256=le.file_sha256(Path(__file__)),
        created_utc=(existing or {}).get('index', {}).get('created_utc') or
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        git=le.git_info(), software=le.versions()))
    (root/RUN_ID).mkdir(parents=True, exist_ok=True)
    le.atomic_json(root/RUN_ID/'manifest.json', le.clean(manifest))
    print(f'{RUN_ID}: {len(study["cells"])} cells of {SOURCE}, methods {METHODS}, score hash {h}')


def cmd_expected(args):
    root = Path(args.root)
    out = root/RUN_ID/'expected'
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for rows in sc.stream_cells(root/SOURCE/'records.jsonl'):
        task = rows[0]['task']
        le.atomic_json(out/f'{task:04d}.json', {str(r['seed']): r.get('model_sha256') for r in rows})
        n += len(rows)
    print(f'{n} datasets in {len(list(out.glob("*.json")))} cells')


# ---------------------------------------------------------------------------- score

def score_seed(task):
    root, cell, seed, settings, expected = task
    root = Path(root)
    row = dict(cell_id=cell['cell_id'], task=cell['task'], seed=seed, design=cell['design'])
    src = pilot_dir(root, cell, seed)
    row['source'] = str(src.relative_to(root))
    fit = le.read_json(src/'fit.json')
    if fit is None:
        return dict(row, status='missing', reason='no fit.json')
    if fit.get('status') != 'ok':
        return dict(row, status='missing', reason=f"the saved fit has status {fit.get('status')}")
    if expected is None or fit.get('model_sha256') != expected:
        return dict(row, status='mismatch', reason="the saved fit's model hash differs from safeguard_v1's record")
    X, Z, y, _ = ld.make_data(cell, seed, settings['rho'])
    prints = dict(data_fingerprint=le.array_fingerprint(X, Z, y),
                  cast_fingerprint=le.array_fingerprint(X.astype(np.float32), Z.astype(np.float32), y.astype(np.float32)))
    for name in prints:
        if fit.get(name) != prints[name]:
            return dict(row, status='mismatch', reason=f'{name} differs from the regenerated data')
    for name, field in (('pilot.model', 'model_sha256'), ('pilot.npz', 'npz_sha256')):
        if not (src/name).exists() or le.file_sha256(src/name) != fit.get(field):
            return dict(row, status='mismatch', reason=f'{name} is missing or differs from its recorded hash')
    d = le.seed_dir(root, RUN_ID, STUDY, cell, seed)
    path = d/f"scores.{settings['score_hash']}.json"
    scores = le.read_json(path)
    if scores is None:
        with np.load(src/'pilot.npz') as stored:
            pilot = {k: stored[k] for k in stored.files}
        scores = le.run_scores(cell, seed, X, Z, y, pilot, fit, STUDY, settings)
        scores['pilot_dir'] = row['source']
        d.mkdir(parents=True, exist_ok=True)
        le.atomic_json(path, le.clean(scores))
    return dict(row, status=scores['status'], arms={k: v.get('status') for k, v in (scores.get('arms') or {}).items()})


def run_pool(function, tasks, workers):
    workers = max(1, min(workers, int(os.environ.get('SLURM_CPUS_PER_TASK', workers)), len(tasks)))
    if workers == 1:
        return [function(t) for t in tasks]
    with get_context('spawn' if sys.platform == 'darwin' else 'fork').Pool(workers) as pool:
        return pool.map(function, tasks, chunksize=1)


def cmd_score(args):
    root = Path(args.root)
    _, source, settings = load(root)
    cell = source['studies'][STUDY]['cells'][args.task]
    start, stop = source['studies'][STUDY]['seeds']
    seeds = args.seeds or list(range(start, stop))
    expected = le.read_json(root/RUN_ID/'expected'/f'{args.task:04d}.json') or {}
    from neuralplsi.native import library
    library()
    t0 = time.time()
    rows = run_pool(score_seed, [(str(root), cell, seed, settings, expected.get(str(seed))) for seed in seeds],
                    args.workers)
    out = root/RUN_ID/'scored'
    out.mkdir(parents=True, exist_ok=True)
    name = f'{args.task:04d}.jsonl' if args.seeds is None else f'{args.task:04d}.smoke.jsonl'
    le.atomic_write(out/name, ''.join(json.dumps(le.clean(r), sort_keys=True)+'\n' for r in rows).encode())
    counts = {s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})}
    print(f'task {args.task} {cell["cell_id"]}: {counts}; {time.time()-t0:.0f}s', flush=True)
    bad = [r for r in rows if r['status'] in ('missing', 'mismatch')]
    if bad:
        raise SystemExit(f'{len(bad)} datasets have no usable saved fit, e.g. {bad[0]}')


# ---------------------------------------------------------------------------- merge

ARM_FIELDS = ('status', 'reason', 'beta', 'gamma', 'se', 'dropped', 'cond_scaled', 'eig_min_scaled', 'retained',
              'step_se_max', 'large_step', 'sign_flag', 'solve_residual')


def arm_record(arm):
    out = {k: arm.get(k) for k in ARM_FIELDS if k in arm}
    if arm.get('status') in ('ok', 'reduced_rank'):
        cov = np.asarray(arm['cov'], dtype=np.float64)
        est = np.r_[arm['beta'], arm['gamma']]
        out['contrasts'] = {name: [float(c @ est), float(np.sqrt(max(c @ cov @ c, 0.)))]
                            for name, c in le.CONTRAST_DIRECTIONS.items()}
    return out


def compare(a, b):
    """Largest |estimate difference| in b's SE units and largest relative SE difference of two arms."""
    if a is None or b is None or a.get('status') not in ('ok', 'reduced_rank') or b.get('status') not in ('ok', 'reduced_rank'):
        return None
    ea, eb = np.r_[a['beta'], a['gamma']], np.r_[b['beta'], b['gamma']]
    sa, sb = np.asarray(a['se'], dtype=np.float64), np.asarray(b['se'], dtype=np.float64)
    return float(np.max(np.abs(ea-eb)/sb)), float(np.max(np.abs(sa/sb-1)))


def merge_cell(task):
    root, rows, score_hash = task
    root = Path(root)
    records, checks = [], []
    for old in rows:
        cell = dict(cell_id=old['cell_id'], study=STUDY)
        d = Path(root)/RUN_ID/STUDY/old['cell_id']/str(old['seed'])
        scores = le.read_json(d/f'scores.{score_hash}.json')
        rec = {k: old[k] for k in ('cell_id', 'task', 'seed', 'n', 'width', 'outcome', 'link', 'design')}
        if scores is None:
            records.append(dict(rec, fit_status='missing', scores_status='missing'))
            checks.append(dict(rec, status='missing'))
            continue
        arms = {k: arm_record(v) for k, v in (scores.get('arms') or {}).items()}
        rec.update(fit_status='ok', scores_status=scores['status'], arms=arms, pilot_dir=scores.get('pilot_dir'),
                   model_sha256=scores.get('model_sha256'), link_error=old.get('link_error'))
        records.append(rec)
        row = dict(rec, status=scores['status'])
        row.pop('arms'), row.pop('link_error')
        row['model_matches'] = scores.get('model_sha256') == old.get('model_sha256')
        for arm in ('fixed', 'both'):
            row[f'check1_{arm}'] = compare(arms.get(arm), (old.get('arms') or {}).get(arm))
        if old['design'] == 'linear_dep':
            row['check2'] = compare(arms.get('both_index'), (old.get('arms') or {}).get('both_shape'))
        checks.append(row)
    return records, checks


def merge_tasks(root, h, wanted, seeds):
    keep_arms = ('fixed', 'both', 'both_shape')
    for rows in sc.stream_cells(root/SOURCE/'records.jsonl'):
        if wanted is not None and rows[0]['task'] not in wanted:
            continue
        rows = [r for r in rows if seeds is None or r['seed'] in seeds]
        yield (str(root), [dict({k: r.get(k) for k in ('cell_id', 'task', 'seed', 'n', 'width', 'outcome', 'link',
                                                       'design', 'model_sha256', 'link_error')},
                                arms={a: v for a, v in (r.get('arms') or {}).items() if a in keep_arms})
                           for r in rows], h)


def cmd_merge(args):
    root = Path(args.root)
    _, source, settings = load(root)
    h = settings['score_hash']
    config = source['studies'][STUDY]
    wanted = set(args.tasks) if args.tasks else None
    seeds = set(args.seeds) if args.seeds else None
    smoke = wanted is not None or seeds is not None
    suffix = '.smoke' if smoke else ''
    workers = max(1, min(args.workers, int(os.environ.get('SLURM_CPUS_PER_TASK', args.workers))))
    n_records, n_cells, status = 0, 0, {}
    worst = {k: [0., 0., 0] for k in ('check1_fixed', 'check1_both', 'check2')}
    missing, model_mismatch = [], 0
    rec_tmp, chk_tmp = root/RUN_ID/f'.records{suffix}.tmp{os.getpid()}', root/RUN_ID/f'.check{suffix}.tmp{os.getpid()}'
    pool = get_context('spawn' if sys.platform == 'darwin' else 'fork').Pool(workers) if workers > 1 else None
    try:
        results = (pool.imap(merge_cell, merge_tasks(root, h, wanted, seeds), chunksize=1) if pool
                   else map(merge_cell, merge_tasks(root, h, wanted, seeds)))
        with open(rec_tmp, 'w') as rec_out, open(chk_tmp, 'w') as chk_out:
            for records, checks in results:
                n_cells += 1
                for r in records:
                    rec_out.write(json.dumps(le.clean(r), sort_keys=True)+'\n')
                    n_records += 1
                    for arm, a in (r.get('arms') or {}).items():
                        status.setdefault(arm, {}).setdefault(a.get('status'), 0)
                        status[arm][a.get('status')] += 1
                for c in checks:
                    chk_out.write(json.dumps(le.clean(c), sort_keys=True)+'\n')
                    if c['status'] == 'missing':
                        missing.append(f"{c['cell_id']}/{c['seed']}")
                        continue
                    model_mismatch += not c.get('model_matches', True)
                    for key, w in worst.items():
                        if c.get(key):
                            w[0], w[1], w[2] = max(w[0], c[key][0]), max(w[1], c[key][1]), w[2]+1
    finally:
        if pool:
            pool.close()
            pool.join()
    os.replace(rec_tmp, root/RUN_ID/f'records{suffix}.jsonl')
    os.replace(chk_tmp, root/RUN_ID/f'check{suffix}.jsonl')
    summary = {k: dict(estimate=v[0], se=v[1], compared=v[2]) for k, v in worst.items()}
    problems = []
    if missing:
        problems.append(f'{len(missing)} datasets were not scored, e.g. {missing[0]}')
    if model_mismatch:
        problems.append(f'{model_mismatch} scored fits differ from safeguard_v1 records')
    for key, tol in (('check1_fixed', CHECK1_TOL), ('check1_both', CHECK1_TOL), ('check2', CHECK2_TOL)):
        v = summary[key]
        if v['compared'] and max(v['estimate'], v['se']) > tol:
            problems.append(f"{key}: largest difference {max(v['estimate'], v['se']):.3g} (tolerance {tol})")
    expected = len(config['cells'])*(config['seeds'][1]-config['seeds'][0])
    report = dict(run_id=RUN_ID, checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                  datasets=n_records, cells=n_cells, scope=dict(tasks=args.tasks, seeds=args.seeds), checks=summary,
                  check1_tol=CHECK1_TOL, check2_tol=CHECK2_TOL, arms=status, problems=problems,
                  complete=not problems and not smoke and n_records == expected)
    le.atomic_json(root/RUN_ID/f'validation{suffix}.json', le.clean(report))
    print(json.dumps(le.clean(report), indent=1))
    if problems:
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=str(le.OUTPUT))
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('manifest')
    sub.add_parser('expected')
    p = sub.add_parser('score')
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seeds', type=int, nargs='+')
    p = sub.add_parser('merge')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--tasks', type=int, nargs='+', help='only these cells (a smoke merge, written as *.smoke.*)')
    p.add_argument('--seeds', type=int, nargs='+', help='only these seeds (a smoke merge)')
    args = parser.parse_args(argv)
    dict(manifest=cmd_manifest, expected=cmd_expected, score=cmd_score, merge=cmd_merge)[args.command](args)


if __name__ == '__main__':
    main()
