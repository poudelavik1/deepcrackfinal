#!/bin/bash
# Train DeepCrack (final recipe of the ablation) on combined_v1 on the ASL cluster. From the repo folder:
#     DATA=~/combined_v1 OUT=~/deepcrack_runs/combined_v1 sbatch --array=0-2 slurm/train_combined.sbatch     # seeds 0 1 2
#     DATA=~/combined_v1 OUT=~/deepcrack_runs/combined_v1/seed_0 SEED=0 sbatch slurm/train_combined.sbatch    # one seed
# Each task trains, chooses the threshold on val (own data), scores test per source, and (array) summarizes the
# finished seeds in OUT/summary.{csv,json}. Optional: ENV_DIR (conda env, default ~/.conda/envs/swinunet),
# EXTRA_ARGS (e.g. "--sampling uniform", "--no-ignore", "--recipe benchmark", "--epochs 100").
# Resubmitting the same command after a time-out resumes the run from last.pt.
#SBATCH --job-name=deepcrack_v1
#SBATCH --partition=ASL-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=deepcrack_v1_%A_%a.out

set -uo pipefail
: "${DATA:?Set DATA=<combined_v1 folder>}"
: "${OUT:?Set OUT=<run folder>}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
[ -f "$DATA/manifest_all.csv" ] || { echo "No manifest_all.csv in $DATA (DATA must be the combined_v1 folder)" >&2; exit 1; }
ROOT=""
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -z "${SEED:-}" ]; then   # array: one seed per task
    SEED="$SLURM_ARRAY_TASK_ID"
    ROOT="$OUT"
    OUT="$OUT/seed_$SEED"
fi

# Compute nodes have no conda: put the environment on PATH instead of activating it.
ENV_DIR="${ENV_DIR:-$HOME/.conda/envs/swinunet}"
export PATH="$ENV_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export TORCH_HOME="${TORCH_HOME:-$HOME/weights_cache/torch}"   # VGG-16-BN weights, downloaded on the login node
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg

echo "===== deepcrack combined_v1 ${SLURM_JOB_ID:-} seed ${SEED:-0} -> $OUT on $(hostname) | $(date) ====="
echo "code   : $(git rev-parse --short HEAD 2>/dev/null)"
echo "python : $(command -v python)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"

# In the batch step, not srun: an srun step ignores --cpus-per-task.
python -u train_deepcrack_combined.py train --data "$DATA" --out "$OUT" --seed "${SEED:-0}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
STATUS=$?
if [ "$STATUS" -eq 0 ] && [ -n "$ROOT" ]; then
    python -u train_deepcrack_combined.py summarize "$ROOT"     # the seeds finished so far
fi
echo "===== finished $(date) | exit $STATUS ====="
exit $STATUS
