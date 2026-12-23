#!/usr/bin/env bash
# The final source, with the repairs that keep the image whole when other packages
# load: both images built (a checkout without a preference, and the preference `true`),
# every call of this package into a function that another package's method drops, a
# first use, the texts and the builders' times beside those of the source before
# (run 5), the tracked sampler programs, the consumer check, and whether the README's
# install route resolves on the landed pins.
# Usage: job_precompile6.sh <env> <texts.sha256 of the source before>
set -uo pipefail
ENV=$1
BEFORE=$2
OUT=${OUT:-speed-out/precompile6}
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
B=benchmark/nuts
# An environment that only sets the package's preference, first on the load path.
ON="$PWD/$OUT/workload_on"
mkdir -p "$ON"
cat > "$ON/Project.toml" <<'TOML'
[extras]
ReactiveKernelMethods = "5337a054-8c84-4baa-b1c0-323172177eff"

[preferences.ReactiveKernelMethods]
precompile_workload = true
TOML
WITH="env JULIA_LOAD_PATH=$ON:@:@v#.#:@stdlib"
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
SAY='import ReactiveKernelMethods as R
println("IMAGE workload=", R._NUTS_WORKLOAD[], " preference=", get(Base.get_preferences(Base.PkgId(R).uuid), "precompile_workload", "unset"),
    " checkout=", ispath(joinpath(pkgdir(R), ".git")), " nuts_variates=", R._NUTS_VARIATES[] === nothing ? "nothing" : "kept",
    " advance_examples=", length(R._ADVANCE_EXAMPLES), " file=", basename(Base.pkgorigins[Base.PkgId(R)].cachepath))
println("GLOBALS ", join(sort!([string(n) for n in names(R; all=true) if !startswith(string(n), "#") && n in (:q, :d, :value, :outputs, :black_box, :target, :inputs, :hints)]), " "))'
image() { ls -t ~/.julia/compiled/v1.10/ReactiveKernelMethods/*.so 2>/dev/null | head -1 | xargs -r stat -c "$1_image bytes=%s file=%n" | sed 's#file=.*/#file=#' >> "$OUT/host.txt"; }
# 1. The rule. A checkout without a preference; then the preference; then each again,
#    which must load in seconds if both images sit side by side.
timed off_build $PIN $JL -e "$SAY"; image off
timed on_build $WITH $PIN $JL -e "$SAY"; image on
timed off_again $PIN $JL -e "$SAY"
timed on_again $WITH $PIN $JL -e "$SAY"
grep -h '^IMAGE\|^GLOBALS' "$OUT"/off_build.log "$OUT"/on_build.log "$OUT"/off_again.log "$OUT"/on_again.log >> "$OUT/host.txt"
sha256sum src/*.jl > "$OUT/src.sha256"
# Loading the package, three fresh processes for each image, in turn.
for i in 1 2 3; do
  $PIN $JL -e 't = @elapsed (import ReactiveKernelMethods); println("LOAD off ", round(t; digits=3))' >> "$OUT/load.txt" 2>&1
  $WITH $PIN $JL -e 't = @elapsed (import ReactiveKernelMethods); println("LOAD on ", round(t; digits=3))' >> "$OUT/load.txt" 2>&1
done
echo "load_after_loading=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"
# 2. What other packages' methods drop from each image.
timed invalidation_off $PIN $JL test/image_invalidation.jl
timed invalidation_on $WITH $PIN $JL test/image_invalidation.jl
# 3. A first use with the workload, and the texts beside those of the source before.
timed on_nuts $WITH $PIN $JL $B/startup_native.jl nuts
timed on_segment $WITH $PIN $JL $B/startup_native.jl segment
timed on_emit $WITH $PIN $JL $B/emit_jax.jl "$OUT/on_modules"
(cd "$OUT/on_modules" && sha256sum *.py) > "$OUT/texts.sha256" 2>&1
if cmp -s "$OUT/texts.sha256" "$BEFORE"; then echo "texts=same_as_before" >> "$OUT/host.txt"; else echo "texts=DIFFER" >> "$OUT/host.txt"; fi
timed builders $WITH $PIN $JL $B/time_builders.jl
timed sampler_programs $WITH $PIN $JL test/sampler_programs.jl
timed on_emit_json_first env RKM_EMIT_JSON_FIRST=1 $WITH $PIN $JL $B/emit_jax.jl "$OUT/on_modules_json_first"
timed on_trace_jax_nuts_json $WITH $PIN $JL $B/trace_first_use.jl jax_nuts "$OUT/on_trace_jax_nuts_json.tsv" JSON
# 4. The consumer check: the one place that builds with the workload on. Both images
#    are in the depot by now, so this is its cost without the two builds.
timed consumer_check $PIN $JL test/precompile_consumer/runtests.jl
# 5. The first install route of the README as it reads once merged with the landed
#    pins, resolved in an environment and a depot of its own: nothing is built and
#    nothing is left in the shared depot.
DEPOT=$(mktemp -d)
JULIA_DEPOT_PATH="$DEPOT:$HOME/.julia" JULIA_PKG_PRECOMPILE_AUTO=0 timeout 600 julia --startup-file=no -e '
    using Pkg, TOML
    block = match(r"```julia\n(using Pkg\n.*?)```"s, read(ARGS[1], String)).captures[1]
    environment = mktempdir()
    block = replace(block, "Pkg.activate(\"rkm-env\")" => "Pkg.activate($(repr(environment)))",
        "using ReactiveKernelMethods\n" => "")
    Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
    include_string(Main, block)
    for (name, entries) in TOML.parsefile(joinpath(environment, "Manifest.toml"))["deps"], entry in entries
        haskey(entry, "repo-url") && println("RESOLVED ", name, " ", get(entry, "version", "?"), " ",
            entry["repo-url"], " ", get(entry, "repo-rev", "?"), " tree=", get(entry, "git-tree-sha1", "?"))
    end
    for (root, _, files) in walkdir(joinpath(first(DEPOT_PATH), "packages", "ReactiveKernelMethods"))
        "Project.toml" in files && isdir(joinpath(root, "src")) || continue
        println("INSTALLED ReactiveKernelMethods ", TOML.parsefile(joinpath(root, "Project.toml"))["version"],
            " has_git=", ispath(joinpath(root, ".git")))
    end' .speed/README_merged.md > "$OUT/readme_route.log" 2>&1
echo "readme_route exit=$?" >> "$OUT/host.txt"
rm -rf "$DEPOT"
rm -f "$OUT"/*_modules*/*.py "$OUT"/*_modules*/warmup_spec.json
rm -rf "$ON"
grep -h '^STAGE\|^TRACE\|^INVALID\|^=== IMAGE\|^=== SHAPE\|^=== OWN\|^BUILD\|Test Summary\|^[A-Za-z ].*| *[0-9]' "$OUT"/*.log | cut -c1-220
grep -h 'RESOLVED\|INSTALLED\|ERROR' "$OUT/readme_route.log" | cut -c1-200
cat "$OUT/load.txt"
echo "load_end=$(cat /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
