#!/usr/bin/env bash
# Job 3: the given trees beside the installed package and the reference samplers in one
# process, and the line profile of a transition. Usage: job_repair.sh <env> [parts]
set -uo pipefail
ENV=$1
PARTS=${2:-paired profile}
OUT=${OUT:-speed-out/repair}
TREES=${TREES:-V0189=.speed/v0189 Tip=.speed/tip}
PROFILE_TREES=${PROFILE_TREES:-$TREES}
mkdir -p "$OUT"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CPU=$(python3 - <<'PY'
import os, time
def read():
    d = {}
    for line in open('/proc/stat'):
        if line.startswith('cpu') and line[3].isdigit():
            p = line.split()
            d[int(p[0][3:])] = (int(p[4]) + int(p[5]), sum(map(int, p[1:9])))
    return d
a = read(); time.sleep(2); b = read()
print(max(os.sched_getaffinity(0), key=lambda c: (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1])))
PY
)
PIN="taskset -c $CPU"
$PIN true 2>/dev/null || PIN=""
{
  echo "host=$(hostname) date=$(date -Is) kb_cpus=${KB_COMPUTE_CPUS:-?} pin='$PIN'"
  lscpu | grep -E 'Model name|^CPU\(s\)'
  echo "load_start=$(cat /proc/loadavg)"
  echo "parts=$PARTS trees=$TREES"
} >> "$OUT/host.txt" 2>&1
JL="julia --startup-file=no -t1 --project=$ENV"
note() { echo "$1 exit=$2 seconds=$3 load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"; }
has() { [[ " $PARTS " == *" $1 "* ]]; }
if has paired; then
  SECONDS=0
  $PIN $JL benchmark/nuts/speed_native.jl "$OUT/native.json" 20000 $TREES > "$OUT/native.log" 2>&1
  note paired $? $SECONDS
  receipt="$OUT/native.json"; [ -f "$receipt" ] || receipt="$OUT/native.json.partial"
  (cd benchmark/nuts && python3 speed_summary.py "../../$receipt") > "$OUT/native.md" 2>&1
  cat "$OUT/native.md"
fi
if has profile; then
  SECONDS=0
  PROFILE_MODE=chain $PIN $JL benchmark/nuts/profile_native.jl "$OUT/profile" $PROFILE_TREES > "$OUT/profile_chain.log" 2>&1
  note profile_chain $? $SECONDS
  cut -c1-600 "$OUT/profile_chain.log"
fi
cat "$OUT/host.txt"
