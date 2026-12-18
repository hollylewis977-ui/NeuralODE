#!/usr/bin/env bash
# 提交快速推理预测（models/Pure_ODE/acceleration/forecast_fast.py）。
#SBATCH --job-name=node_fast
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=48G
#SBATCH --time=00:08:00
#SBATCH --chdir=/data1/mhl
#SBATCH --output=/data1/mhl/node-fast-%j.out
set -euo pipefail
PROJECT='/data1/mhl/PDE 心脏代码2'
CODE_ROOT="${NODE_CODE_ROOT:-$PROJECT/NeuralODE}"
CHECKPOINT="$1"
shift
RUN="${NODE_FAST_OUTPUT:-$PROJECT/archive/性能实验/推理/融合积分/预测输出/$SLURM_JOB_ID}"
mkdir -p "$RUN/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
tar --exclude='__pycache__' --exclude='*.pyc' -C "$CODE_ROOT" -cf - configs models scripts | tar -C "$RUN/source" -xf -
cp "${BASH_SOURCE[0]}" "$RUN/source/forecast_fast.sbatch"
(cd "$RUN/source" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$RUN/source.sha256"
scontrol show job "$SLURM_JOB_ID" > "$RUN/slurm_start.txt"
trap 'code=$?; echo "EXIT_CODE=$code"; scontrol show job "$SLURM_JOB_ID" > "$RUN/slurm_exit.txt"; exit "$code"' EXIT
srun /opt/miniconda3/bin/python -B -u "$RUN/source/models/Pure_ODE/acceleration/forecast_fast.py" \
  --checkpoint "$CHECKPOINT" --data-dir "$PROJECT/dataset" --output-dir "$RUN" "$@"
