#!/bin/bash
# Small, short helper jobs for the spectral sweeps (backfill easily); they share OUT's task queue/locks.
#   OUT=... sbatch --export=ALL,OUT engaging/spec_small.sbatch
#SBATCH -J rw-small
#SBATCH -p mit_preemptable,mit_quicktest,mit_normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=2G
#SBATCH -t 00:15:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-63
#SBATCH -o slurm-small-%A_%a.out

module load miniforge/24.3.0-0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ORDERED=1 CKPT_WALL=120 STALE=600
echo "$(date) host=$(hostname) job=$SLURM_JOB_ID partition=$SLURM_JOB_PARTITION restart=${SLURM_RESTART_COUNT:-0}"
timeout 840 bash -c "python -u sweep.py work $OUT --procs $SLURM_CPUS_PER_TASK; python -u sweep.py work /orcd/scratch/orcd/014/$USER/rw_spec --procs $SLURM_CPUS_PER_TASK"
echo "$(date) done"
