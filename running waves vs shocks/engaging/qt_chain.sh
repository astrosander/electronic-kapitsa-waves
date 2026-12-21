#!/bin/bash
# Keep up to 6 mit_quicktest helper jobs (8 CPUs, 15 min) alive on OUT until all its tasks are done.
#   nohup engaging/qt_chain.sh OUT > qt_chain.log 2>&1 &     (run on the login node, inside ~/kapitsa_rw)
OUT=$1
module load miniforge/24.3.0-0
while true; do
  left=$(for d in "$OUT" /orcd/scratch/orcd/014/$USER/rw_spec; do python sweep.py status "$d"; done | awk '{split($2,a,"/"); s+=a[2]-a[1]} END{print s}')
  [ "$left" -le 0 ] && break
  n=$(squeue -u $USER -h -p mit_quicktest | wc -l)
  [ "$n" -lt 6 ] && OUT=$OUT sbatch --export=ALL,OUT -p mit_quicktest -c 8 --array=0-$((5 - n)) -J rw-qt spec_small.sbatch
  sleep 60
done
echo "$(date) all tasks of $OUT done"
