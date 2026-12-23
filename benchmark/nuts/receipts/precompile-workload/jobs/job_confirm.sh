#!/usr/bin/env bash
# The repair on the stack's tree: the image of a checkout built from the merged
# source, every call of this package into a function that another package's
# method drops from it (test/image_invalidation.jl), and in one process the test
# files that hold the builders the repair touched (six, by the parent's word of 14:12).
# The probe on a new image and test/sampler_programs.jl without Python. Usage: job_confirm.sh <env>
# python: the interpreter with JAX, NumPy, BlackJAX and Diffrax that the test
# files run their emitted JAX modules with (default kb-jax-python; `none` leaves
# those parts skipped, and so does a host that does not have it).
set -uo pipefail
ENV=$1
PY=${2:-kb-jax-python}
OUT=${OUT:-speed-out/confirm3}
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
  echo "host=$(hostname) date=$(date -Is) kb_cpus=${KB_COMPUTE_CPUS:-?} pin='$PIN' commit=$(git rev-parse HEAD 2>/dev/null) checkout_has_git=$([ -e .git ] && echo yes || echo no)"
  lscpu | grep -E 'Model name|^CPU\(s\)'
  echo "load_start=$(cat /proc/loadavg)"
} >> "$OUT/host.txt" 2>&1
JL="julia --startup-file=no -t1 --project=$ENV"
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
timed off_build $PIN $JL -e 'using ReactiveKernelMethods'
$PIN $JL -e 'import ReactiveKernelMethods as R
    println("IMAGE workload=", R._NUTS_WORKLOAD[], " nuts_workload=", something(R._nuts_preference(), "unset"),
        " checkout=", ispath(joinpath(pkgdir(R), ".git")), " version=", pkgversion(R),
        " file=", basename(Base.pkgorigins[Base.PkgId(R)].cachepath))' >> "$OUT/host.txt" 2>&1
ls -t ~/.julia/compiled/v1.10/ReactiveKernelMethods/*.so 2>/dev/null | head -1 | xargs -r stat -c "off_image bytes=%s" >> "$OUT/host.txt"
sha256sum src/*.jl > "$OUT/src.sha256"
timed invalidation_off $PIN $JL test/image_invalidation.jl
timed tests $PIN $JL .speed/round_tests.jl sampler_programs.jl
grep -h '^=== IMAGE\|^=== OWN\|^=== FILE\|Test Summary\|Test Failed\|stale\|^[A-Za-z ].*| *[0-9]' "$OUT/invalidation_off.log" "$OUT/tests.log" | cut -c1-230
echo "load_end=$(cat /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
