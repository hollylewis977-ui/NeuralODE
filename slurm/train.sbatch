#!/usr/bin/env bash
# 提交 Pure ODE 的正式基础训练（500 轮 × 200 次更新）。
#SBATCH --job-name=node_500
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=32G
#SBATCH --time=0
#SBATCH --chdir=/data1/mhl
#SBATCH --output=/data1/mhl/node-train-%j.out
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
: "${CUDA_VISIBLE_DEVICES:?Slurm must allocate a GPU}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1
PROJECT='/data1/mhl/PDE 心脏代码2'
CODE_ROOT="${NODE_CODE_ROOT:-$PROJECT/NeuralODE}"
VARIANT="${1:-baseline}"
MODEL="${2:-pure}"
EXTRA_ARGS=("${@:3}")
case "$MODEL" in
  pure) NAME=neural_ode_pure ;;
  *) printf 'Usage: sbatch train.sbatch [baseline|multi|multi_hard] pure\n' >&2; exit 2 ;;
esac
case "$VARIANT" in
  baseline) MEMORY_ARGS=(--global-memory none --memory-constraint none) ;;
  multi) MEMORY_ARGS=(--global-memory multi --memory-constraint none) ;;
  multi_hard) MEMORY_ARGS=(--global-memory multi --memory-constraint hard) ;;
  *) printf 'Usage: sbatch train.sbatch [baseline|multi|multi_hard] pure\n' >&2; exit 2 ;;
esac
RUN="$PROJECT/results/$NAME/full_500/${VARIANT}_$SLURM_JOB_ID"
mkdir -p "$PROJECT/results/$NAME/full_500"
mkdir "$RUN"
mkdir "$RUN/source"
cp -r "$CODE_ROOT/configs" "$CODE_ROOT/models" "$CODE_ROOT/scripts" "$RUN/source/"
find "$RUN/source" -name __pycache__ -prune -exec rm -rf {} +
cp "$CODE_ROOT/slurm/train.sbatch" "$RUN/source/train.sbatch"
cd "$RUN/source"
find . -type f | sort | xargs sha256sum > "$RUN/source.sha256"
scontrol show job "$SLURM_JOB_ID" > "$RUN/slurm_job.txt"
COMMAND=(/opt/miniconda3/bin/python -B -u scripts/run.py --model "$MODEL"
  --mode train --device cuda --data-dir "$PROJECT/dataset" --output-dir "$RUN"
  --epochs 500 --steps-per-epoch 200 --batch-size 1
  --seed 20260917 --train-batches 20 --val-batches 2 --supervision-end-ms 1000
  --width 64 --graph-layers 2 --history-steps 16 --ode-step-ms 1
  --memory-dim 24 --region-bins 12 --lipschitz-weight 0.001
  --unroll-steps 250 --mixed-unroll-steps 8 16 64 128 250 --warmup-epochs 8
  --loss-nodes 4096 --lr 1e-4 --weight-decay 1e-6 --grad-clip 1
  --delta-weight 0.25 --dynamic-weight 1 --spatial-weight 0.5
  --activation-weight 0.02 --activation-loss bce --event-weight 0.2
  --negative-ca-weight 0.01 --history-noise 0.002
  --checkpoint-steps --val-every 2 --val-cases 4 --save-every 1 --max-seconds 0
  "${MEMORY_ARGS[@]}" "${EXTRA_ARGS[@]}")
printf '%q ' "${COMMAND[@]}" > "$RUN/command.sh"
printf '\n' >> "$RUN/command.sh"
printf '500 epochs x 200 random window updates = 100000 optimizer updates; variant=%s\n' "$VARIANT"
exec srun "${COMMAND[@]}"
