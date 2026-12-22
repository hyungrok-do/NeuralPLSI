#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=cpu_short
#SBATCH --job-name=link_core_summary
#SBATCH --output=logs/link_core_summary_%j.log
# The core_v1 tables and figures (summarize_core.py) after the validators, on the cluster,
# where the records are (results/sandwich/link_update/main/). Arguments go to
# summarize_core.py (default: core_v1, fullbatch_v1 and bootgrid_v1):
#   sbatch --dependency=afterany:<validate jobs> reproduce/sandwich/link_core_summary.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,MPLCONFIGDIR=$PWD/.cache/mpl" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
mkdir -p .cache/mpl
echo "== $(hostname), $(date)"
ARGS=("$@")
[[ ${#ARGS[@]} -gt 0 ]] || ARGS=(--run-id core_v1 --fullbatch fullbatch_v1 --bootstrap bootgrid_v1)
for run in "${ARGS[@]}"; do
  [[ $run == --* ]] && continue
  python3 -c "import json; v = json.load(open('output/sandwich/link_update/$run/validation.json')); print('$run complete', v['complete'], 'problems', len(v['problems']), v['problems'][:5])"
done
py reproduce/sandwich/summarize_core.py "${ARGS[@]}" | tail -8
py reproduce/sandwich/summarize_core.py --figures-only
ls -la results/sandwich/link_update/main/tables/ results/sandwich/link_update/main/figures/
echo "done $(date)"
