#!/bin/bash
# mit_normal helpers (per-user cap 96 CPUs) for the confirmation set rw_spec.
#SBATCH -J rw-nrm2
#SBATCH -p mit_normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=2G
#SBATCH -t 00:40:00
#SBATCH --open-mode=append
#SBATCH -o slurm-nrm2-%A_%a.out
module load miniforge/24.3.0-0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ORDERED=1 CKPT_WALL=120 STALE=600
echo "$(date) host=$(hostname) job=$SLURM_JOB_ID"
timeout $(( $(cat ~/kapitsa_rw/rw_spec_deadline) - $(date +%s) - 60 )) python -u sweep.py work /orcd/scratch/orcd/014/$USER/rw_spec --procs $SLURM_CPUS_PER_TASK
echo "$(date) done"
