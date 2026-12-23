#!/usr/bin/env bash
# The precompile workload for the NUTS builders: the package image's build time and a
# first use in a fresh process, before and with the candidate workload.
# Usage: job_precompile.sh <env> <candidate precompile.jl> [parts]
set -uo pipefail
ENV=$1
CANDIDATE=$2
PARTS=${3:-before candidate after}
OUT=${OUT:-speed-out/precompile}
mkdir -p "$OUT"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1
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
  echo "host=$(hostname) date=$(date -Is) kb_cpus=${KB_COMPUTE_CPUS:-?} pin='$PIN' parts='$PARTS' candidate=$CANDIDATE"
  lscpu | grep -E 'Model name|^CPU\(s\)'
  echo "load_start=$(cat /proc/loadavg)"
} >> "$OUT/host.txt" 2>&1
JL="julia --startup-file=no -t1 --project=$ENV"
B=benchmark/nuts
note() { echo "$1 exit=$2 seconds=$3 load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"; }
has() { [[ " $PARTS " == *" $1 "* ]]; }
run() { # label, command...
  local label=$1; shift
  local started=$SECONDS
  "$@" > "$OUT/$label.log" 2>&1
  note "$label" $? $((SECONDS - started))
}
# Build the package image for the source as it stands and say how long that took.
build() { # label
  local started=$(date +%s.%N)
  $PIN $JL -e 'import ReactiveKernelMethods; println("PATH ", pathof(ReactiveKernelMethods))' > "$OUT/$1.log" 2>&1
  local rc=$?
  echo "$1 exit=$rc seconds=$(python3 -c "import time,sys; print(round(time.time() - float(sys.argv[1]), 1))" "$started") load=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"
  tail -3 "$OUT/$1.log" | cut -c1-300
}
first_use() { # prefix
  run "$1_nuts" $PIN $JL $B/startup_native.jl nuts
  run "$1_segment" $PIN $JL $B/startup_native.jl segment
  run "$1_emit" $PIN $JL $B/emit_jax.jl "$OUT/$1_modules"
  run "$1_trace_jax_nuts" $PIN $JL $B/trace_first_use.jl jax_nuts "$OUT/$1_trace_jax_nuts.tsv"
  run "$1_trace_nuts" $PIN $JL $B/trace_first_use.jl nuts "$OUT/$1_trace_nuts.tsv"
}
cp src/precompile.jl "$OUT/precompile_before.jl"
if has before; then
  # The image of the source as committed, built now, so that both builds see the same load.
  touch src/precompile.jl
  build build_before
  run before_nuts $PIN $JL $B/startup_native.jl nuts
  run before_trace_jax_nuts $PIN $JL $B/trace_first_use.jl jax_nuts "$OUT/before_trace_jax_nuts.tsv"
  run before_trace_nuts $PIN $JL $B/trace_first_use.jl nuts "$OUT/before_trace_nuts.tsv"
fi
if has candidate; then
  cp "$CANDIDATE" src/precompile.jl
  rm -f "$OUT/parts.txt"
  export RKM_PRECOMPILE_TRACE="$PWD/$OUT/parts.txt"
  build build_candidate
  unset RKM_PRECOMPILE_TRACE
  cat "$OUT/parts.txt" 2>/dev/null
  ls -la ~/.julia/compiled/v1.10/ReactiveKernelMethods/ 2>/dev/null | sort -k6,8 | tail -4 | awk '{print "IMAGE", $5, $6, $7, $8, $9}' >> "$OUT/host.txt"
fi
if has after; then
  first_use after
fi
# Leave the checkout's source as it came.
cp "$OUT/precompile_before.jl" src/precompile.jl
grep -h '^STAGE\|^TRACE\|^FAILED\|^RESULT' "$OUT"/*.log | cut -c1-200
echo "load_end=$(cat /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
