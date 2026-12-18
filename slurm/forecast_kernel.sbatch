#!/usr/bin/env bash
# 提交轨迹检索代理器预测（models/surrogates/kernel/forecast_kernel.py）。
#SBATCH --job-name=encoded_kernel
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --chdir=/data1/mhl
set -euo pipefail
TASK_PROJECT="${PROJECT_ROOT:-/data1/mhl/PDE 心脏代码2}"
TASK_BASE="$TASK_PROJECT/archive/预测模型/快速预测"
TASK_OUT="$TASK_BASE/预测输出/$SLURM_JOB_ID"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$TASK_OUT"
srun /opt/miniconda3/bin/python -B -u "$TASK_PROJECT/NeuralODE/models/surrogates/kernel/forecast_kernel.py" \
  --trajectory-checkpoint "$TASK_BASE/轨迹库/checkpoint" \
  --encoder-checkpoint "$TASK_BASE/编码器/checkpoint" \
  --data-dir "$TASK_PROJECT/dataset" \
  --batch "${BATCH_FILE:-batch_022.npz}" --sample "${SAMPLE_INDEX:-2}" \
  --start-ms "${START_MS:-1000}" --end-ms "${END_MS:-2000}" \
  --output-dir "$TASK_OUT"
printf 'OUTPUT_DIR=%s\n' "$TASK_OUT"
