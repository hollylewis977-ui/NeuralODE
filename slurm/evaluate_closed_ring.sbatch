#!/bin/bash
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
runner='/data1/mhl/PDE 心脏代码2/NeuralODE/scripts/evaluate_closed_ring.py'
# A zero-indexed contiguous array shares one immutable output directory. Each task owns disjoint cases.
if test "${1:-}" = run && test -n "${SLURM_ARRAY_TASK_ID:-}"; then
    test "$SLURM_ARRAY_TASK_MIN" -eq 0
    test "$SLURM_ARRAY_TASK_MAX" -eq "$((SLURM_ARRAY_TASK_COUNT-1))"
    set -- "$@" --shard "$SLURM_ARRAY_TASK_ID" --shards "$SLURM_ARRAY_TASK_COUNT"
fi
/opt/miniconda3/bin/python -B -u "$runner" "$@"
