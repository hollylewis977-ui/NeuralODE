#!/usr/bin/env bash
# 提交正式画图（visualizetions/plot_snapshot_sci.py）。
#SBATCH --job-name=node_formal_plots
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm on server254}"
TASK_PROJECT="${PROJECT_ROOT:-/data1/mhl/PDE 心脏代码2}"
NEURAL_ROOT="${NODE_CODE_ROOT:-$TASK_PROJECT/NeuralODE}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
exec srun /opt/miniconda3/bin/python -B -u "$NEURAL_ROOT/visualizetions/plot_snapshot_sci.py" "$@"
