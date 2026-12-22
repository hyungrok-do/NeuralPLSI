#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_core_setup
#SBATCH --output=logs/link_core_setup_%j.log
# Before the core_v1 arrays (Study U, fullbatch_v1, bootgrid_v1): every link test in the
# container, the six manifests, and the two-seed smoke of the plan under core_smoke_v1:
#   - Study U: the Cox and continuous cells at n = 100,000 for each design, linear link
#     (tasks 225-229 and 255-259), seeds 0 and 1;
#   - the reuse check: the first and last seed of every reuse segment, regenerated data and
#     pilot settings against the source run, and a rescoring against the stored scores;
#   - fullbatch: the Cox cell at n = 20,000 (sigmoid link, cell 43, whose core pilot is
#     reused from grid_v1, so the data check runs), seeds 0 and 1;
#   - bootstrap: the Cox cell at n = 2,000 (sigmoid link, cell 25, paired with smalln_v1's
#     pilot), seeds 0 and 1, all 500 replicates.
# Gated on complete records, exact bootstrap pairing and the reuse check; exits non-zero if
# any fails. Also prints the linear link's decomposition and the full-batch memory per worker.
#   sbatch reproduce/sandwich/link_core_setup.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
E=reproduce/sandwich/link_experiment.py
F=reproduce/sandwich/link_fullbatch.py
B=reproduce/sandwich/link_bootstrap.py
S=core_smoke_v1
echo "== $(hostname), $(date)"
echo "== link tests in the container"
T=logs/link_core_tests_$SLURM_JOB_ID.txt
# Excluded as in link_stage2_setup.slurm: a toy-fit tolerance test that fails only in the container.
if ! py reproduce/tests/container_pytest.py test_link_update test_link_experiment test_link_basis test_link_studies \
     test_core_study --skip test_grid_study_runs_continuous_and_fixed_matches_native > "$T" 2>&1; then
  grep -A12 "^FAIL" "$T"; tail -1 "$T"; exit 1
fi
grep -E "^(SKIP|FAIL)" "$T" || true
tail -1 "$T"
echo "== manifests"
M=logs/link_core_manifests_$SLURM_JOB_ID.txt
py "$E" manifest --run-id core_v1 --studies U --start 0 --stop 500 > "$M"
py "$E" manifest --run-id "$S" --studies U --start 0 --stop 2 >> "$M"
py "$F" manifest --run-id fullbatch_v1 --core-run core_v1 --start 0 --stop 500 >> "$M"
py "$F" manifest --run-id ${S}_fb --core-run "$S" --start 0 --stop 2 >> "$M"
py "$B" manifest --run-id bootgrid_v1 --core-run core_v1 --start 0 --stop 200 >> "$M"
py "$B" manifest --run-id ${S}_boot --core-run "$S" --start 0 --stop 2 >> "$M"
grep -E "^(study|[0-9]+ cells)" "$M"
echo "== smoke: Study U, linear link, n = 100,000, $(date)"
TASKS="225 226 227 228 229 255 256 257 258 259"
for t in $TASKS; do py "$E" run --run-id "$S" --study U --cell $t --seeds 0 1 --workers 2 | tail -3; done
py "$E" validate --run-id "$S" --tasks $TASKS --seeds 0 1 --require-complete | tail -4
echo "== smoke: reuse check, $(date)"
py "$E" reuse-check --run-id "$S" --workers "$SLURM_CPUS_PER_TASK" > logs/link_core_reuse_$SLURM_JOB_ID.txt \
  || { tail -60 logs/link_core_reuse_$SLURM_JOB_ID.txt; exit 1; }
tail -22 logs/link_core_reuse_$SLURM_JOB_ID.txt
echo "== smoke: fullbatch, $(date)"
py "$F" run --run-id ${S}_fb --cell 43 --seeds 0 1 --workers 2
py "$F" validate --run-id ${S}_fb --cells 43 --seeds 0 1 --require-complete | tail -4
echo "== smoke: bootstrap, $(date)"
py "$B" run --run-id ${S}_boot --cell 25 --seeds 0 1 --workers 2
py "$B" validate --run-id ${S}_boot --cells 25 --seeds 0 1 --require-complete > logs/link_core_boot_validate_$SLURM_JOB_ID.txt
py - "$S" <<'PY'
import json, sys
import numpy as np
run = sys.argv[1]
base = 'output/sandwich/link_update'
rows = [json.loads(line) for line in open(f'{base}/{run}/records.jsonl')]
diags = {(d['cell_id'], d['seed']): d for d in map(json.loads, open(f'{base}/{run}/diagnostics.jsonl'))}
assert len(rows) == 20, f'expected 20 core smoke records, found {len(rows)}'
print('== core smoke records (linear link, n = 100,000)')
for r in rows:
    arms = {k: v['status'] for k, v in (r['arms'] or {}).items()}
    drops = {k: len(v.get('dropped') or []) for k, v in (r['arms'] or {}).items() if v.get('dropped')}
    print(r['cell_id'], r['seed'], 'epochs', r['epochs'], 'native', r['native']['status'], 'link d %.2e' % r['link_error']['d'],
          'arms', arms, 'dropped', drops)
    assert r['fit_status'] == 'ok' and r['native']['status'] == 'ok' and r['scores_status'] == 'ok'
    assert r['link_status'] == 'ok'
    d = diags[(r['cell_id'], r['seed'])]
    assert d['status'] == 'ok', d.get('error')
    deco = {k: (v.get('status'), v.get('retained'), None if 'L' not in v else float(np.linalg.norm(v['L'])),
                None if 'O' not in v else float(np.linalg.norm(v['O']))) for k, v in d['arms'].items()}
    print('   decomposition (status, retained, |L|, |O|):', {k: (s, rt, None if L is None else round(L, 5),
                                                             None if O is None else round(O, 5))
                                                         for k, (s, rt, L, O) in deco.items()})
check = json.load(open(f'{base}/{run}/reuse_check.json'))
print('== reuse check', {k: check[k] for k in ('checked', 'passed', 'all_passed', 'sources', 'max_estimate', 'max_se', 'max_cov')})
assert check['all_passed'] and check['checked'] == 124, check['failures'][:5]
assert all(r['score_hash_equal'] for r in check['rows'])
print('== fullbatch smoke')
fb = [json.loads(line) for line in open(f'{base}/{run}_fb/records.jsonl')]
assert len(fb) == 2
for r in fb:
    full = r['lbfgs_full']
    print(r['cell_id'], r['seed'], 'time %.0fs' % r['time'], 'worker peak RSS %.0f MB' % (r['peak_rss_bytes']/2**20),
          '-> 40 workers %.1f GB' % (40*r['peak_rss_bytes']/2**30), 'L-BFGS iterations', r['lbfgs']['iterations'],
          'full', full['status'], 'newton', full['newton_beta'], full['newton_gamma'], 'min eig', full['min_eigenvalue'],
          'rotation trace rel', full['rotation'].get('trace_rel_beta'), full['rotation'].get('trace_rel_gamma'),
          'plsi', r['plsi']['status'], r['plsi'].get('converged'), 'link d', r['lbfgs']['link']['d'], r['plsi']['link']['d'])
    assert full['status'] == 'ok' and full['rotation']['status'] == 'ok' and r['plsi']['status'] == 'ok'
fbv = json.load(open(f'{base}/{run}_fb/validation.json'))
assert fbv['complete'] and not fbv['problems'], fbv['problems']
print('== bootstrap smoke')
bv = json.load(open(f'{base}/{run}_boot/validation.json'))
counts = list(bv['cells'].values())[0]
print(bv['pilot_run'], counts)
assert bv['complete'] and counts['ok'] == 2 and counts['pilot_compared'] == 2 and counts['pilot_max_diff'] == 0
print('smoke gate passed')
PY
touch "output/sandwich/link_update/$S/GATE_PASSED"
echo "done $(date)"
