#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_validate
#SBATCH --output=logs/link_validate_%j.log
# Validate runs after their arrays (records.jsonl, diagnostics.jsonl, validation.json), e.g.
#   sbatch --dependency=afterany:<arrays> reproduce/sandwich/link_validate.slurm experiment:dep_v1 bootstrap:boot800_v1
# experiment:<run> uses link_experiment.py (cells validated in parallel, one per CPU),
# bootstrap:<run> link_bootstrap.py, fullbatch:<run> link_fullbatch.py. Every run is
# validated even if an earlier one is incomplete; the exit status is non-zero if any is.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
status=0
for item in "$@"; do
  driver=${item%%:*}; run=${item#*:}
  echo "== validate $driver $run, $(date)"
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1" \
    "$SIF" /ext3/miniconda3/bin/python "reproduce/sandwich/link_$driver.py" validate --run-id "$run" --require-complete \
    $([[ $driver == experiment ]] && echo "--workers ${SLURM_CPUS_PER_TASK:-1}") | tail -40 || status=1
done
echo "done $(date)"
exit $status
