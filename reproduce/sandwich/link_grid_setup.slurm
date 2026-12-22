#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_dev
#SBATCH --job-name=link_grid_setup
#SBATCH --output=logs/link_grid_setup_%j.log
# Before the grid arrays: the reference-environment fixture and the scoring checks in
# the container, the grid_v1 manifests (G: seeds 0-199, F: seeds 200-999), and a two-seed
# smoke run of continuous cells G 0 (width 32) and G 36 (width 512), validated
# against the archive. Exits non-zero if any step fails, so dependent arrays never start.
#   sbatch reproduce/sandwich/link_grid_setup.slurm <smoke run id> <run id>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
smoke=${1:?smoke run id}; main=${2:?run id}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,LINK_REFERENCE_ENV=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
D=reproduce/sandwich/link_experiment.py
echo "== container checks (pytest is not in the container: the plain test functions are called directly), $(hostname), $(date)"
py - <<'PY'
import sys, types
sys.path[:0] = ['python', 'reproduce/sandwich', 'reproduce/tests']
identity = lambda *a, **k: (lambda f: f)
sys.modules['pytest'] = types.SimpleNamespace(mark=types.SimpleNamespace(parametrize=identity, skipif=identity, skip=identity))
import test_link_update as t
t.test_stress_fixture_reference_values()          # note 11.6, seed-0 data of this container
print('stress fixture: exact match')
for family in ('continuous', 'binary', 'cox'):
    t.test_score_and_information_match_derivatives(family)
    t.test_block_identity_and_solve(family)
print('score/information and block identity: continuous, binary, cox passed')
PY
echo "== manifests"
py "$D" manifest --run-id "$smoke" --studies G --start 0 --stop 2 | head -2
py "$D" manifest --run-id "$main" --studies G --start 0 --stop 200 | head -1
py "$D" manifest --run-id "$main" --studies F --start 200 --stop 1000 | grep -E "^study"
echo "== smoke"
py "$D" run --run-id "$smoke" --study G --cell 0 --workers 2
py "$D" run --run-id "$smoke" --study G --cell 36 --workers 2
py "$D" validate --run-id "$smoke"   # two of 42 cells: incomplete by design
py - "$smoke" <<'PY'
import json, sys
import numpy as np
rows = [json.loads(line) for line in open(f'output/sandwich/link_update/{sys.argv[1]}/records.jsonl')]
for r in rows:
    nat, fx = r['native'], r['arms']['fixed']
    drift = np.abs(np.r_[fx['beta'], fx['gamma']]-np.r_[nat['beta'], nat['gamma']])/np.asarray(nat['se'])
    ratio = np.asarray(fx['se'][-3:])/np.asarray(nat['se'][-3:])
    print(r['cell_id'], r['seed'], 'fixed-native max drift %.4f SE, gamma SE ratio %.3f-%.3f'
          % (drift.max(), ratio.min(), ratio.max()), {k: v['status'] for k, v in r['arms'].items()})
    assert drift.max() < 0.05 and abs(ratio-1).max() < 0.05
print('smoke gate passed')
PY
echo "done $(date)"
