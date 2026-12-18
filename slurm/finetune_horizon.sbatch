#!/usr/bin/env bash
# 提交长窗口微调；默认入口 models/Pure_ODE/finetune_horizon.py，可用 FINETUNE_ENTRY 换成别的入口。
#SBATCH --job-name=pure_long_adapt
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --chdir=/data1/mhl
set -euo pipefail
TASK_PROJECT="${PROJECT_ROOT:-/data1/mhl/PDE 心脏代码2}"
TASK_CODE="${NODE_CODE_ROOT:-$TASK_PROJECT/NeuralODE}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
trap 'TASK_EXIT=$?; printf "EXIT_CODE=%s\n" "$TASK_EXIT"; exit "$TASK_EXIT"' EXIT
srun /opt/miniconda3/bin/python -B -u "$TASK_CODE/${FINETUNE_ENTRY:-models/Pure_ODE/finetune_horizon.py}" \
  --data-dir "${DATA_DIR:-$TASK_PROJECT/dataset}" "$@"
