#!/bin/bash
# Backfill-friendly preemptable chunks: finish the quick set, then the confirmation set.
# Work survives between chunks through the per-run checkpoints (claims older than STALE are taken over).
#   sbatch engaging/spec_chunks.sbatch
#SBATCH -J rw-chunk
#SBATCH -p mit_preemptable
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=2G
#SBATCH -t 00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --array=0-199
#SBATCH -o slurm-chunk-%A_%a.out

module load miniforge/24.3.0-0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ORDERED=1 CKPT_WALL=120 STALE=600
S=/orcd/scratch/orcd/014/$USER
echo "$(date) host=$(hostname) job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
timeout 1680 bash -c "python -u sweep.py work $S/rw_specq --procs $SLURM_CPUS_PER_TASK; python -u sweep.py work $S/rw_spec --procs $SLURM_CPUS_PER_TASK"
echo "$(date) done"
