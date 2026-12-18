#!/bin/bash
#SBATCH --job-name=anchor64_delta64
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
set -eu
PROJECT='/data1/mhl/PDE 心脏代码2'
RUN="$PROJECT/archive/方法研究/消融干预/anchor64_delta64_20261114"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PHASE="${1:-audit}"
if [ "$PHASE" = forecast ]; then
  exec /opt/miniconda3/bin/python "$PROJECT/NeuralODE/models/Pure_ODE/run_ablation_anchor.py" \
    --phase forecast --run-dir "$RUN/forecasts/$SLURM_JOB_ID" \
    --reference "$RUN/wave_after_ring_20261118/input_audit/observations" "${@:2}"
fi
set +e
/opt/miniconda3/bin/python "$PROJECT/NeuralODE/models/Pure_ODE/run_ablation_anchor.py" \
  --phase "$PHASE" --run-dir "$RUN" "${@:2}"
status=$?
printf '%s\n' "$status" > "$RUN/exit_${PHASE}_${SLURM_JOB_ID}.txt"
exit "$status"
