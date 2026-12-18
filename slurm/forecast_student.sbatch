#!/usr/bin/env bash
# 提交学生模型预测（models/surrogates/distillation/forecast_student.py）。
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=32G
#SBATCH --time=00:05:00
#SBATCH --chdir=/data1/mhl
set -euo pipefail
CODE_ROOT="${NODE_CODE_ROOT:-/data1/mhl/PDE 心脏代码2/NeuralODE}"
CHECKPOINT="$1"
shift
PROJECT_ROOT="${NODE_PROJECT_ROOT:-/data1/mhl/PDE 心脏代码2}"
OUTPUT_DIR="${NODE_STUDENT_OUTPUT:-$PROJECT_ROOT/archive/历史资料/快速预测/学生输出/$SLURM_JOB_ID}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$OUTPUT_DIR"
sha256sum "$CODE_ROOT/models/surrogates/distillation/forecast_student.py" > "$OUTPUT_DIR/source_sha256.txt"
scontrol show job "$SLURM_JOB_ID" > "$OUTPUT_DIR/slurm_start.txt"
srun /opt/miniconda3/bin/python -B -u "$CODE_ROOT/models/surrogates/distillation/forecast_student.py" \
    --checkpoint "$CHECKPOINT" --data-dir "$PROJECT_ROOT/dataset" --output-dir "$OUTPUT_DIR" "$@"
