#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_index_setup
#SBATCH --output=logs/link_index_setup_%j.log
# Before the index_v1 and joint_v1 arrays: the link tests in the container; index_v1's manifest
# and expected model hashes; a smoke of index_v1 (cells 1, 11 and 30, seeds 0, 1 and 277: reused,
# own and re-refined fits, linear_dep with the linear and threshold links) merged with checks 1
# and 2; joint_v1's manifest and a smoke run joint_smoke_v1 (cells 0 and 26, seeds 0-1) through
# its validator. Exits non-zero if any step fails.
#   sbatch reproduce/sandwich/link_index_setup.slurm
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
W=$SLURM_CPUS_PER_TASK
echo "== $(hostname), $(date)"
echo "== link tests in the container"
T=logs/link_index_tests_$SLURM_JOB_ID.txt
if ! py reproduce/tests/container_pytest.py test_link_index test_link_safeguard test_core_study test_link_experiment \
     test_link_studies --skip test_grid_study_runs_continuous_and_fixed_matches_native > "$T" 2>&1; then
  grep -A12 "^FAIL" "$T"; tail -1 "$T"; exit 1
fi
tail -1 "$T"
echo "== index_v1: manifest and expected model hashes, $(date)"
py reproduce/sandwich/link_index.py manifest
py reproduce/sandwich/link_index.py expected
echo "== index_v1 smoke, $(date)"
for task in 1 11 30; do py reproduce/sandwich/link_index.py score --task $task --seeds 0 1 277 --workers $W; done
py reproduce/sandwich/link_index.py merge --tasks 1 11 30 --seeds 0 1 277 --workers $W
echo "== joint_v1: smoke run joint_smoke_v1 and manifest, $(date)"
L=reproduce/sandwich/link_experiment.py
py $L manifest --run-id joint_smoke_v1 --studies J --start 0 --stop 2
for cell in 0 26; do py $L run --run-id joint_smoke_v1 --study J --cell $cell --workers $W; done
py $L validate --run-id joint_smoke_v1 --tasks 0 26 --require-complete | tail -4
py $L manifest --run-id joint_v1 --studies J --start 0 --stop 500
touch output/sandwich/link_update/index_v1/GATE_PASSED
echo "done $(date)"
