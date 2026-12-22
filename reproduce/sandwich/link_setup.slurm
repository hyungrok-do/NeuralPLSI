#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_dev
#SBATCH --job-name=link_setup
#SBATCH --output=logs/link_setup_%j.log
# Before the link-update arrays: the tests in the container (with the reference-
# environment fixture), the manifests, a two-seed smoke run of A cell 0 and B cell 3
# and its validation (which compares the native rows with the historical archive).
#   sbatch reproduce/sandwich/link_setup.slurm <smoke run id> <main run id> <memory-test run id>
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
smoke=${1:?smoke run id}; main=${2:?main run id}; memtest=${3:?memory-test run id}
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
echo "== versions and data fingerprint, $(hostname), $(date)"
py -c "import numpy, scipy, sys; sys.path[:0]=['python','reproduce/sandwich']; import link_design as ld, link_experiment as le; X,Z,y,u=ld.make_data(ld.cell_dict('A',0),0,0.6); print(le.versions()); print('A0 seed 0 data', le.array_fingerprint(X,Z,y)[:16], 'X[0,:4]', X[0,:4])"
echo "== tests (LINK_REFERENCE_ENV=1)"
py -m pytest -q -p no:cacheprovider reproduce/tests/test_link_update.py reproduce/tests/test_link_experiment.py -rs 2>&1 | tail -15 \
  || echo "pytest unavailable or failed"
echo "== manifests"
py "$D" manifest --run-id "$smoke" --studies A B --start 0 --stop 2 | head -3
py "$D" manifest --run-id "$memtest" --studies A --start 0 --stop 2 | head -2
py "$D" manifest --run-id "$main" --studies A B --start 0 --stop 200
echo "== smoke"
py "$D" run --run-id "$smoke" --study A --cell 0 --workers 2
py "$D" run --run-id "$smoke" --study B --cell 3 --workers 2
py "$D" validate --run-id "$smoke"
echo "done $(date)"
