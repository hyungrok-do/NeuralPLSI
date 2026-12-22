#!/usr/bin/env bash
#SBATCH --job-name=safeguard
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.log
# Run safeguard_v1 (link_safeguard.py). Write the manifest first (link_safeguard.py manifest),
# then, from the repository root:
#   sbatch --array=0-269 reproduce/sandwich/link_safeguard.slurm check   (one core_v1 cell per array ID)
#   sbatch --cpus-per-task=40 --mem=64G reproduce/sandwich/link_safeguard.slurm refine
#   sbatch --cpus-per-task=40 --mem=32G reproduce/sandwich/link_safeguard.slurm merge
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
command=${1:?check, refine or merge}; shift
args=("$command" --workers "$SLURM_CPUS_PER_TASK")
if [ "$command" = check ]; then args+=(--task "${SLURM_ARRAY_TASK_ID:?submit check as an array}"); fi
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
echo "safeguard_v1 ${args[*]} on $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/link_safeguard.py "${args[@]}" "$@"
echo "done $(date)"
