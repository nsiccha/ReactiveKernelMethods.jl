#!/usr/bin/env bash
# Job 1 of the speed measurement: compile the comparator env, then the paired native comparison.
set -uo pipefail
ENV=$1
TRANSITIONS=${2:-20000}
OUT=speed-out
mkdir -p "$OUT"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
{
  echo "host=$(hostname) date=$(date -Is) kb_cpus=${KB_COMPUTE_CPUS:-?}"
  lscpu | grep -E 'Model name|^CPU\(s\)|Thread\(s\)|MHz'
  echo "load_start=$(cat /proc/loadavg)"
} > "$OUT/host.txt" 2>&1
# The CPU of this process's affinity mask that was idlest over two seconds.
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
echo "pinned_cpu=$CPU" >> "$OUT/host.txt"
PIN="taskset -c $CPU"
$PIN true 2>/dev/null || { PIN=""; echo "taskset refused; unpinned" >> "$OUT/host.txt"; }
SECONDS=0
julia --startup-file=no --project="$ENV" -e 'using Pkg; Pkg.precompile(; timing=true)' > "$OUT/precompile.log" 2>&1
echo "precompile exit=$? seconds=$SECONDS load=$(cat /proc/loadavg)" >> "$OUT/host.txt"
SECONDS=0
$PIN julia --startup-file=no -t1 --project="$ENV" benchmark/nuts/speed_native.jl "$OUT/native.json" "$TRANSITIONS" V0189=.speed/v0189 > "$OUT/native.log" 2>&1
echo "native exit=$? seconds=$SECONDS load=$(cat /proc/loadavg)" >> "$OUT/host.txt"
receipt="$OUT/native.json"; [ -f "$receipt" ] || receipt="$OUT/native.json.partial"
(cd benchmark/nuts && python3 speed_summary.py "../../$receipt") > "$OUT/native.md" 2>&1
echo "summary exit=$? of $receipt" >> "$OUT/host.txt"
cat "$OUT/host.txt"; tail -5 "$OUT/native.log"; cat "$OUT/native.md"
