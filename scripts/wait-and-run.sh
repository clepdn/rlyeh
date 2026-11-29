#!/usr/bin/env bash
# usage: wait-and-run.sh <command> [args...]
# Polls MemAvailable until modelrun's 20 GiB gate is satisfied, then runs the
# command through modelrun (which takes the GPU lock itself).
set -u
for _ in $(seq 1 720); do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -ge 21 ]; then
    exec /home/callie/code/rlyeh-ref/tools/modelrun flock /tmp/rlyeh-gpu.lock "$@"
  fi
  sleep 10
done
echo "wait-and-run: RAM never freed" >&2
exit 75
