#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_safeguard_setup
#SBATCH --output=logs/link_safeguard_setup_%j.log
# Before safeguard_v1's check array (link_safeguard.py): the engine and link tests in the
# container, the manifest, and the identity gate (core_v1's independent cells, seeds 0-9, fitted
# afresh: every fit without a damped step or restart must equal core_v1's pilot bit for bit).
# Exits non-zero if any check fails.
#   sbatch reproduce/sandwich/link_safeguard_setup.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONPATH=$PWD/python,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
echo "== $(hostname), $(date)"
echo "== engine tests (python/tests/test_adam.py) in the container"
py -m unittest discover -s python/tests -p test_adam.py 2>&1 | tail -3
echo "== link tests in the container"
T=logs/link_safeguard_tests_$SLURM_JOB_ID.txt
if ! py reproduce/tests/container_pytest.py test_link_safeguard test_core_study test_link_experiment test_link_studies \
     --skip test_grid_study_runs_continuous_and_fixed_matches_native > "$T" 2>&1; then
  grep -A12 "^FAIL" "$T"; tail -1 "$T"; exit 1
fi
tail -1 "$T"
echo "== manifest"
py reproduce/sandwich/link_safeguard.py manifest
echo "== identity gate, $(date)"
py reproduce/sandwich/link_safeguard.py identity --seeds 10 --workers "$SLURM_CPUS_PER_TASK"
echo "done $(date)"
