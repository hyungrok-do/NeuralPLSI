#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link
#SBATCH --output=logs/link_%A_%a.log
# The link-update experiment (link_experiment.py), one manifest cell per array ID:
#   sbatch --array=0-11 reproduce/sandwich/link_experiment.slurm A main_v1
#   sbatch --array=0-7  reproduce/sandwich/link_experiment.slurm B main_v1
# Extra arguments go to the driver (e.g. --retry-failed, or score-only as a third
# argument: ... link_experiment.slurm A main_v1 score-only). Write the manifest first.
# Submit from the repository root; files go to output/sandwich/link_update/<run_id>.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
study=${1:?study (A or B)}; run_id=${2:?run id}; shift 2
mode=run
if [[ ${1:-} == score-only || ${1:-} == run ]]; then mode=$1; shift; fi
cell=${SLURM_ARRAY_TASK_ID:?submit as an array: --array=<cells>}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
echo "task $cell: $mode $run_id study $study on $(hostname), $(date)"
"$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
  --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
  "$SIF" /ext3/miniconda3/bin/python reproduce/sandwich/link_experiment.py \
  "$mode" --run-id "$run_id" --study "$study" --cell "$cell" --workers "$SLURM_CPUS_PER_TASK" "$@"
echo "done $(date)"
