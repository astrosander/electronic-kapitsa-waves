#!/bin/bash
# Phase-diagram sweep on MIT Engaging, preemptable partition: 32 array jobs x 32 CPUs = 1024 CPUs.
# Jobs are requeued on preemption; sweep.py resumes every run from its checkpoint.
#   OUT=/orcd/scratch/orcd/014/$USER/rw_shocks sbatch --export=ALL,OUT engaging/sweep.sbatch
#SBATCH -J rw-shocks
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --mem-per-cpu=2G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-31
#SBATCH -o slurm-%A_%a.out

module load miniforge/24.3.0-0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date) host=$(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
python -u sweep.py work "$OUT" --procs "$SLURM_CPUS_PER_TASK"
echo "$(date) done"
