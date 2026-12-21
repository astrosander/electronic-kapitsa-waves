#!/bin/bash
# Keep 12 mit_normal helpers on rw_spec until the deadline in rw_spec_deadline (epoch seconds).
while [ "$(date +%s)" -lt "$(cat rw_spec_deadline)" ]; do
  n=$(squeue -u $USER -h -p mit_normal -o %j | grep -c rw-nrm)
  left=$(( $(cat rw_spec_deadline) - $(date +%s) ))
  if [ "$n" -lt 12 ] && [ "$left" -gt 600 ]; then
    sbatch --array=0-$((11 - n)) -t $(( left / 60 )) spec_normal.sbatch
  fi
  sleep 60
done
echo "$(date) deadline reached"
