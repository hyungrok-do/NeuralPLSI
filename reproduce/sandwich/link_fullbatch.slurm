#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=10G
#SBATCH --time=03:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_fullbatch
#SBATCH --output=logs/link_fullbatch_%A_%a.log
# core_v1 Check 1 (link_fullbatch.py, run fullbatch_v1), one cell per array ID; cells 0-35 have
# n <= 5,000 and cells 36-44 n = 20,000 (core_v1 plan: 10 GB below n = 20,000, 16 GB there):
#   sbatch --array=0-35 reproduce/sandwich/link_fullbatch.slurm fullbatch_v1
#   sbatch --array=36-44 --mem=16G reproduce/sandwich/link_fullbatch.slurm fullbatch_v1
# Write the manifest first (link_fullbatch.py manifest --core-run core_v1). A rerun skips
# finished datasets. Submit from the repository root.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
run_id=${1:?run id}; shift
cell=${SLURM_ARRAY_TASK_ID:?submit as an array: --array=<cells>}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
echo "task $cell: fullbatch $run_id on $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/link_fullbatch.py \
  run --run-id "$run_id" --cell "$cell" --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "done $(date)"
