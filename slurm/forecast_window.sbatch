#!/usr/bin/env bash
# 提交自由窗口预测（models/Pure_ODE/forecast_window.py）。
#SBATCH --job-name=node_window
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=12G
#SBATCH --time=00:05:00
#SBATCH --chdir=/data1/mhl
#SBATCH --output=/data1/mhl/node-window-%j.out
set -euo pipefail
PROJECT='/data1/mhl/PDE 心脏代码2'
CODE_ROOT="${NODE_CODE_ROOT:-$PROJECT/NeuralODE}"
CHECKPOINT="$1"
shift
RUN="${NODE_WINDOW_OUTPUT:-$PROJECT/archive/预测模型/长窗口/预测输出/$SLURM_JOB_ID}"
mkdir -p "$RUN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
(cd "$CODE_ROOT" && find configs models scripts -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 | sort -z | xargs -0 sha256sum) > "$RUN/source.sha256"
scontrol show job "$SLURM_JOB_ID" > "$RUN/slurm_start.txt"
trap 'code=$?; echo "EXIT_CODE=$code"; scontrol show job "$SLURM_JOB_ID" > "$RUN/slurm_exit.txt"; exit "$code"' EXIT
COMMAND=(/opt/miniconda3/bin/python -B -u "$CODE_ROOT/models/Pure_ODE/forecast_window.py"
  --checkpoint "$CHECKPOINT" --data-dir "$PROJECT/dataset" --output-dir "$RUN" "$@")
printf '%q ' "${COMMAND[@]}" > "$RUN/command.sh"
printf '\n' >> "$RUN/command.sh"
srun "${COMMAND[@]}"
