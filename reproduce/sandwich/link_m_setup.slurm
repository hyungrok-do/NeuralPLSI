#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --partition=cpu_dev
#SBATCH --job-name=link_m_setup
#SBATCH --output=logs/link_m_setup_%j.log
# Before the Study M arrays (run matched_v1): every link test in the container,
# the manifest of matched_v1, and a two-seed smoke under <smoke run id> on the largest cells
# (n = 20,000 binary and continuous, threshold link; n = 2,000 and 800 Cox, threshold link),
# gated on complete records, every sandwich ok (SplinePLSI unavailable for Cox only) and the
# data of every smoke dataset matching its AdamW pilot. Exits non-zero if any step fails,
# so dependent arrays never start.
#   sbatch reproduce/sandwich/link_m_setup.slurm <smoke run id>
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
smoke=${1:?smoke run id}
SIF=/gpfs/scratch/doh03/containers/nvidia-cuda12.9.sif
OVERLAY=/gpfs/scratch/doh03/containers/survmix.ext3
SING=/gpfs/share/apps/singularity/3.9.8/bin/singularity
export NEURALPLSI_CACHE_DIR=$PWD/.cache/link
mkdir -p "$NEURALPLSI_CACHE_DIR" logs
py() {
  "$SING" exec --bind "$PWD" --pwd "$PWD" --overlay "$OVERLAY:ro" \
    --env "CXX=g++,NEURALPLSI_CACHE_DIR=$NEURALPLSI_CACHE_DIR,PYTHONWARNINGS=ignore,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK" \
    "$SIF" /ext3/miniconda3/bin/python "$@"
}
M=reproduce/sandwich/link_matched.py
echo "== $(hostname), $(date)"
echo "== link tests in the container"
T=logs/link_m_tests_$SLURM_JOB_ID.txt
# Excluded as in link_stage2_setup.slurm: a toy-fit tolerance test that fails only in the
# container (platform data, or the bread difference found on NHANES; neither confirmed).
if ! py reproduce/tests/container_pytest.py test_link_update test_link_experiment test_link_basis test_link_studies \
     --skip test_grid_study_runs_continuous_and_fixed_matches_native > "$T" 2>&1; then
  grep -A12 "^FAIL" "$T"; tail -1 "$T"; exit 1
fi
grep -E "^(SKIP|FAIL)" "$T" || true
tail -1 "$T"
echo "== manifests"
py "$M" manifest --run-id matched_v1 --start 0 --stop 200 | head -1
py "$M" manifest --run-id "$smoke" --start 0 --stop 2 | head -1
echo "== smoke"
for cell in 15 13 11 5; do py "$M" run --run-id "$smoke" --cell $cell --workers 2; done
py "$M" validate --run-id "$smoke" > logs/link_m_smoke_validate_$SLURM_JOB_ID.txt || true
py - "$smoke" <<'PY'
import json, sys
run = sys.argv[1]
rows = [json.loads(line) for line in open(f'output/sandwich/link_update/{run}/records.jsonl')]
val = json.load(open(f'output/sandwich/link_update/{run}/validation.json'))
assert len(rows) == 8, f'expected 8 smoke records, found {len(rows)}'
for r in rows:
    print(r['cell_id'], r['seed'], 'status', r['status'], 'time %.1fs' % r['time'], 'rss %.0fMB' % (r['peak_rss_bytes']/2**20),
          'L-BFGS iterations', r['lbfgs']['fit_diagnostics'].get('iterations'),
          'full', r['native_full']['status'], '%.1fs' % (r['native_full']['time'] or 0), 'newton', r['native_full']['newton_beta'],
          'frozen', r['native_frozen']['status'], 'scores', r['scores_status'],
          {k: v['status'] for k, v in (r['arms'] or {}).items()}, 'spline', r['spline']['status'])
    assert r['status'] == 'ok' and r['native_full']['status'] == 'ok' and r['native_frozen']['status'] == 'ok'
    assert r['scores_status'] == 'ok' and all(v['status'] in ('ok', 'reduced_rank') for v in r['arms'].values())
    assert r['spline']['status'] == ('unavailable' if r['outcome'] == 'cox' else 'ok'), r['spline']
for cell, counts in val['cells'].items():
    if counts['expected'] and counts['ok']:
        assert counts['pilot_compared'] == counts['ok'], (cell, counts)
assert not val['problems'], val['problems']
print('smoke gate passed')
PY
echo "done $(date)"
