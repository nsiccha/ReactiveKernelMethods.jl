#!/usr/bin/env bash
# The repair on the stack's tree: the image of a checkout built from the merged
# source, every call of this package into a function that another package's
# method drops from it (test/image_invalidation.jl), and in one process the test
# files that hold the builders the repair touched.
# Usage: job_round.sh <env> [python]
# python: the interpreter with JAX, NumPy, BlackJAX and Diffrax that the test
# files run their emitted JAX modules with (default kb-jax-python; `none` leaves
# those parts skipped, and so does a host that does not have it).
set -uo pipefail
ENV=$1
PY=${2:-kb-jax-python}
OUT=${OUT:-speed-out/round1}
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
if [ "$PY" != none ] && command -v "$PY" >/dev/null 2>&1 &&
   "$PY" -B -c 'import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ("jax", "numpy", "blackjax", "diffrax")))'; then
  export RK_JAX_PYTHON=$PY PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
  echo "python=$PY (the emitted JAX modules run)" >> "$OUT/host.txt"
else
  echo "python=none (the emitted JAX modules are written and not run)" >> "$OUT/host.txt"
fi
timed tests $PIN $JL .speed/round_tests.jl julia.jl resolve_method.jl resolved_jax.jl update_syntax.jl \
    kernel_methods.jl sampler_programs.jl
grep -h '^=== IMAGE\|^=== SHAPE\|^=== OWN\|^=== FILE\|Test Summary\|^[A-Za-z ].*| *[0-9]' "$OUT/invalidation_off.log" "$OUT/tests.log" | cut -c1-230
echo "load_end=$(cat /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
