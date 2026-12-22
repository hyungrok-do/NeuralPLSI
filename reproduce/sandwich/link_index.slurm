#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_index
#SBATCH --output=logs/link_index_%A_%a.log
# Run index_v1 (link_index.py), after link_index_setup.slurm:
#   sbatch --array=0-269 reproduce/sandwich/link_index.slurm score
#   sbatch --dependency=afterok:<array> --cpus-per-task=40 --mem=64G reproduce/sandwich/link_index.slurm merge
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
command=${1:?score or merge}; shift
args=("$command" --workers "$SLURM_CPUS_PER_TASK")
if [ "$command" = score ]; then args+=(--task "${SLURM_ARRAY_TASK_ID:?submit score as an array}"); fi
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
echo "index_v1 ${args[*]} on $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/link_index.py "${args[@]}" "$@"
echo "done $(date)"
