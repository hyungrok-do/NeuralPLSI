#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_norefine_setup
#SBATCH --output=logs/link_norefine_setup_%j.log
# Before the norefine_v1 arrays (Study NR: AdamW + exact gamma, no refinement): the link tests in the
# container, the manifests of norefine_v1 (seeds 0-499) and norefine_smoke_v1 (seeds 0-1), a two-seed
# smoke of tasks 0, 26, 45 and 53 (n = 500, 2,000 and 100,000), and the pairing gate: the engine is
# core_v1's, and every smoke fit has the AdamW epochs and best epoch of core_v1's pilot of the same
# dataset (the two routes share the AdamW phase). Exits non-zero if any check fails.
#   sbatch reproduce/sandwich/link_norefine_setup.slurm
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
S=norefine_smoke_v1
echo "== $(hostname), $(date)"
echo "== link tests in the container"
T=logs/link_norefine_tests_$SLURM_JOB_ID.txt
if ! py reproduce/tests/container_pytest.py test_link_update test_link_experiment test_link_basis test_link_studies \
     test_core_study --skip test_grid_study_runs_continuous_and_fixed_matches_native > "$T" 2>&1; then
  grep -A12 "^FAIL" "$T"; tail -1 "$T"; exit 1
fi
tail -1 "$T"
echo "== manifests"
py "$E" manifest --run-id norefine_v1 --studies NR --start 0 --stop 500 | head -1
py "$E" manifest --run-id "$S" --studies NR --start 0 --stop 2 | head -1
echo "== smoke, $(date)"
TASKS="0 26 45 53"
for t in $TASKS; do py "$E" run --run-id "$S" --study NR --cell $t --seeds 0 1 --workers 2 | tail -1; done
py "$E" validate --run-id "$S" --tasks $TASKS --seeds 0 1 --require-complete | tail -2
echo "== pairing gate, $(date)"
py - "$S" <<'PY'
import json, sys
base = 'output/sandwich/link_update'
smoke = [json.loads(line) for line in open(f'{base}/{sys.argv[1]}/records.jsonl')]
assert len(smoke) == 8, f'expected 8 smoke records, found {len(smoke)}'
core_manifest = json.load(open(f'{base}/core_v1/manifest.json'))
smoke_manifest = json.load(open(f'{base}/{sys.argv[1]}/manifest.json'))
assert smoke_manifest['common']['engine_sha256'] == core_manifest['common']['engine_sha256'], 'engine differs from core_v1'
want = {(r['cell_id'].removesuffix('_adam_exact_gamma'), r['seed']): r for r in smoke}
targets = {cell for cell, _ in want}
found = {}
with open(f'{base}/core_v1/records.jsonl') as f:
    for line in f:
        if not any(f'"cell_id": "{t}"' in line for t in targets):
            continue
        r = json.loads(line)
        if (r['cell_id'], r['seed']) in want:
            found[(r['cell_id'], r['seed'])] = r
bad = []
for key, s in sorted(want.items()):
    c = found.get(key)
    ok = c is not None and (s['epochs'], s['best_epoch']) == (c['epochs'], c['best_epoch'])
    print(key, 'no refinement', s['epochs'], s['best_epoch'], 'core_v1', None if c is None else (c['epochs'], c['best_epoch']),
          'newton_beta %.3g' % s['native']['newton_beta'], 'ok' if ok else 'MISMATCH')
    bad += [] if ok else [key]
assert not bad, f'pairing failed for {bad}'
print('pairing gate passed')
PY
echo "done $(date)"
