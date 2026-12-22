#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_matched
#SBATCH --output=logs/link_matched_%A_%a.log
# Study M (link_matched.py), one matched cell per array ID; the n = 20,000 cells
# (12-15) need 48G for 40 workers (about 0.8 GB each, measured locally):
#   sbatch --array=0-11 reproduce/sandwich/link_matched.slurm matched_v1
#   sbatch --array=12-15 --mem=48G --time=02:00:00 reproduce/sandwich/link_matched.slurm matched_v1
# Write the manifest first (link_matched.py manifest). Submit from the repository root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
run_id=${1:?run id}; shift
cell=${SLURM_ARRAY_TASK_ID:?submit as an array: --array=<cells>}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
echo "task $cell: matched $run_id on $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/link_matched.py \
  run --run-id "$run_id" --cell "$cell" --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "done $(date)"
