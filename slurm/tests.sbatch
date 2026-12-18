#!/usr/bin/env bash
# 提交全部单元测试（只用 CPU）。
#SBATCH --job-name=node_tests
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --chdir=/data1/mhl
#SBATCH --output=/data1/mhl/node-tests-%j.out
set -uo pipefail
: "${SLURM_JOB_ID:?Submit through Slurm}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "${1:-/data1/mhl/PDE 心脏代码2/code/NeuralODE}"
/opt/miniconda3/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v 2>&1 | tail -n 150
