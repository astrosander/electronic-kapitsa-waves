#!/bin/bash
# Helper for the Engaging sweep.
#   engaging/sync.sh push     # copy finished local runs (local_sweep/runs) into the cluster run dir
#   engaging/sync.sh summary  # summarize all cluster runs on a compute node and fetch summary.json
#   engaging/sync.sh fetch F  # fetch individual run files (names relative to runs/) into cluster_runs/
set -e
HOST=engaging
REMOTE=/orcd/scratch/orcd/014/amelnich/rw_shocks
HERE="$(cd "$(dirname "$0")/.." && pwd)"
case "$1" in
  push)
    cd "$HERE/local_sweep/runs"
    ls | grep -v ckpt | grep -v '\.Nx' | grep -v tmp > /tmp/rw_push.txt || true
    rsync -a --files-from=/tmp/rw_push.txt . "$HOST:$REMOTE/runs/" ;;
  summary)
    ssh "$HOST" "cd ~/kapitsa_rw && srun -p mit_quicktest -c 32 --mem=32G -t 00:15:00 bash -c 'module load miniforge/24.3.0-0; python sweep.py summarize $REMOTE --procs 32'"
    mkdir -p "$HERE/cluster"
    scp "$HOST:$REMOTE/summary.json" "$HERE/cluster/summary.json" ;;
  fetch)
    shift; mkdir -p "$HERE/cluster_runs"
    for f in "$@"; do scp "$HOST:$REMOTE/runs/$f" "$HERE/cluster_runs/"; done ;;
esac
