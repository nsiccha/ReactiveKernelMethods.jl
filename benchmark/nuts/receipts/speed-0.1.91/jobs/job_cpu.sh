#!/usr/bin/env bash
# Job 2 of the speed measurement, on one CPU: the native profile, native start-up in fresh
# processes, the JAX text, then the JAX arms on the CPU. Usage: job_cpu.sh <env>
set -uo pipefail
ENV=$1
OUT=speed-out
mkdir -p "$OUT/profile" "$OUT/startup" "$OUT/modules"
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
} > "$OUT/host_cpu.txt" 2>&1
JL="julia --startup-file=no -t1 --project=$ENV"
note() { echo "$1 exit=$2 seconds=$3 load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host_cpu.txt"; }
SECONDS=0
$PIN $JL benchmark/nuts/profile_native.jl "$OUT/profile" V0189=.speed/v0189 > "$OUT/profile/log.txt" 2>&1
note profile $? $SECONDS
for case in nuts segment dynamichmc advancedhmc nuts; do
  SECONDS=0
  { /usr/bin/time -f "PROCESS $case elapsed=%e user=%U sys=%S maxrss_kb=%M" $PIN $JL benchmark/nuts/startup_native.jl $case; } >> "$OUT/startup/native.txt" 2>&1
  note startup_$case $? $SECONDS
done
SECONDS=0
$PIN $JL benchmark/nuts/emit_jax.jl "$OUT/modules" > "$OUT/modules/log.txt" 2>&1
note emit_jax $? $SECONDS
cat "$OUT/host_cpu.txt"; cat "$OUT/profile/log.txt" | tail -8; grep -h 'STAGE\|PROCESS\|RESULT\|FAILED\|ERROR' "$OUT/startup/native.txt" "$OUT/modules/log.txt"
bash .speed/job_jax.sh cpu "$OUT/modules" 5
tar czf "$OUT/job2.tgz" "$OUT/host_cpu.txt" "$OUT/profile" "$OUT/startup" "$OUT/modules" "$OUT/jax-cpu"
echo "packed $(du -h "$OUT/job2.tgz" | cut -f1)"
