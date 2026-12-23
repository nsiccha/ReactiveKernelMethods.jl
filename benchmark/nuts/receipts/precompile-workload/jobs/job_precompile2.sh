#!/usr/bin/env bash
# The precompile workload for the NUTS builders, by candidate set: the build of the
# package image (wall and CPU seconds) and a first use in fresh processes.
# Usage: job_precompile2.sh <env> <label>=<precompile.jl> ...
set -uo pipefail
ENV=$1; shift
OUT=${OUT:-speed-out/precompile2}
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
  echo "host=$(hostname) date=$(date -Is) kb_cpus=${KB_COMPUTE_CPUS:-?} pin='$PIN' sets='$*'"
  lscpu | grep -E 'Model name|^CPU\(s\)'
  echo "load_start=$(cat /proc/loadavg)"
} >> "$OUT/host.txt" 2>&1
JL="julia --startup-file=no -t1 --project=$ENV"
B=benchmark/nuts
# Run a command; write its wall seconds, the CPU seconds of it and its children, and the load.
timed() { # label, command...
  local label=$1; shift
  python3 - "$OUT/$label.log" "$@" >> "$OUT/host.txt" <<PY
import resource, subprocess, sys, time
log, command = sys.argv[1], sys.argv[2:]
started = time.time()
with open(log, "w") as out:
    code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT)
wall = time.time() - started
use = resource.getrusage(resource.RUSAGE_CHILDREN)
load = open("/proc/loadavg").read().split()[:3]
print(f"$label exit={code} wall={wall:.1f} cpu={use.ru_utime + use.ru_stime:.1f} maxrss_mib={use.ru_maxrss // 1024} load={' '.join(load)}")
PY
}
# Kept with its time stamp, so that the image built for it below is still valid at the end.
cp -p src/precompile.jl "$OUT/precompile_before.jl"
for spec in "$@"; do
  label=${spec%%=*}; file=${spec#*=}
  if [ "$file" != before ]; then cp "$file" src/precompile.jl; cp "$file" "$OUT/precompile_$label.jl"; fi
  timed "${label}_build" $PIN $JL -e 'import ReactiveKernelMethods as R
    println("PATH ", pathof(R))
    cache = getfield(R, Symbol("#_RuntimeGeneratedFunctions_cache"))
    println("TABLES advance_examples=", length(R._ADVANCE_EXAMPLES), " nuts_variates=", R._NUTS_VARIATES[] === nothing ? "nothing" : "kept",
        " generated_function_bodies=", length(cache), " of which alive=", count(v -> !(v isa WeakRef) || v.value !== nothing, values(cache)))'
  grep -h '^TABLES' "$OUT/${label}_build.log" >> "$OUT/host.txt"
  newest=$(ls -t ~/.julia/compiled/v1.10/ReactiveKernelMethods/*.so 2>/dev/null | head -1)
  [ -n "$newest" ] && echo "${label}_image bytes=$(stat -c %s "$newest") file=$(basename "$newest")" >> "$OUT/host.txt"
  timed "${label}_nuts" $PIN $JL $B/startup_native.jl nuts
  timed "${label}_segment" $PIN $JL $B/startup_native.jl segment
  [ "$file" = before ] && continue
  timed "${label}_emit" $PIN $JL $B/emit_jax.jl "$OUT/${label}_modules"
  timed "${label}_trace_jax_nuts_json" $PIN $JL $B/trace_first_use.jl jax_nuts "$OUT/${label}_trace_jax_nuts_json.tsv" JSON
  # The two below take minutes where the warm-up text is not in the image: only for the full set.
  [ "$label" = all ] || continue
  timed "${label}_emit_json_first" env RKM_EMIT_JSON_FIRST=1 $PIN $JL $B/emit_jax.jl "$OUT/${label}_modules_json_first"
  timed "${label}_trace_warmup_text" $PIN $JL $B/trace_first_use.jl warmup_text "$OUT/${label}_trace_warmup_text.tsv"
done
# Leave the checkout's source as it came.
cp -p "$OUT/precompile_before.jl" src/precompile.jl
rm -f "$OUT"/*_modules*/*.py "$OUT"/*_modules*/warmup_spec.json
grep -h '^STAGE\|^TRACE\|^INVALID' "$OUT"/*.log | cut -c1-220
echo "load_end=$(cat /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
