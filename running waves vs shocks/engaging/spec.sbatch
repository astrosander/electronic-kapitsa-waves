#!/bin/bash
# Spectral study sweep (sweep.py make_spec) on MIT Engaging, preemptable partition: 112 x 8 = 896, hard 1 h limit CPUs.
# Jobs are requeued on preemption; sweep.py resumes every run from its checkpoint.
#   OUT=/orcd/scratch/orcd/014/$USER/rw_spec sbatch --export=ALL,OUT engaging/spec.sbatch
#SBATCH -J rw-spec
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=2G
#SBATCH -t 01:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-111
#SBATCH -o slurm-spec-%A_%a.out

module load miniforge/24.3.0-0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ORDERED=1
echo "$(date) host=$(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
python -u sweep.py work "$OUT" --procs "$SLURM_CPUS_PER_TASK"
echo "$(date) done"
