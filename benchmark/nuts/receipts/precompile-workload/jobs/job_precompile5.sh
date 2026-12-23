#!/usr/bin/env bash
# Reads the two images run 3 left in the depot, without building: every call of this
# package into a function that another package's method drops (by the compiled callers,
# not by the compiler's record), the consumer check whole, the texts and the builders'
# times before the repairs, the tracked sampler programs, and whether the README's
# install route resolves. Stops at an image that would be rebuilt.
# Usage: job_precompile5.sh <env>
set -uo pipefail
ENV=$1
OUT=${OUT:-speed-out/precompile5}
mkdir -p "$OUT"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JULIA_NUM_PRECOMPILE_TASKS=1
echo "host=$(hostname) date=$(date -Is) commit=$(git rev-parse HEAD 2>/dev/null) load_start=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"
sha256sum src/*.jl > "$OUT/src.sha256"
JL="julia --startup-file=no -t1 --project=$ENV"
ON="$PWD/$OUT/workload_on"
mkdir -p "$ON"
cat > "$ON/Project.toml" <<'TOML'
[extras]
ReactiveKernelMethods = "5337a054-8c84-4baa-b1c0-323172177eff"

[preferences.ReactiveKernelMethods]
precompile_workload = true
TOML
both=true
for mode in off on; do
  if [ $mode = on ]; then export JULIA_LOAD_PATH="$ON:@:@v#.#:@stdlib"; else unset JULIA_LOAD_PATH; fi
  valid=$($JL -e 'print(Base.isprecompiled(Base.identify_package("ReactiveKernelMethods")))' 2>&1 | tail -1)
  echo "${mode}_image_valid=$valid" >> "$OUT/host.txt"
  [ "$valid" = true ] || { both=false; continue; }
  start=$(date +%s.%N)
  $JL test/image_invalidation.jl > "$OUT/invalidation_$mode.log" 2>&1
  echo "invalidation_$mode exit=$? secs=$(echo "$(date +%s.%N) - $start" | bc)" >> "$OUT/host.txt"
done
if [ $both = true ]; then
  # With the workload: the texts and the builders' times of this source state.
  $JL benchmark/nuts/emit_jax.jl "$OUT/modules" > "$OUT/emit.log" 2>&1
  echo "emit exit=$?" >> "$OUT/host.txt"
  (cd "$OUT/modules" && sha256sum *.py) > "$OUT/texts.sha256" 2>&1
  $JL benchmark/nuts/time_builders.jl > "$OUT/builders.txt" 2>&1
  echo "builders exit=$?" >> "$OUT/host.txt"
  start=$(date +%s.%N)
  $JL test/sampler_programs.jl > "$OUT/sampler_programs.log" 2>&1
  echo "sampler_programs exit=$? secs=$(echo "$(date +%s.%N) - $start" | bc)" >> "$OUT/host.txt"
  unset JULIA_LOAD_PATH
  start=$(date +%s.%N)
  $JL test/precompile_consumer/runtests.jl > "$OUT/consumer_check.log" 2>&1
  echo "consumer_check exit=$? secs=$(echo "$(date +%s.%N) - $start" | bc)" >> "$OUT/host.txt"
fi
unset JULIA_LOAD_PATH
rm -rf "$ON" "$OUT/modules"
# The README's first install route, resolved in an environment and a depot of its own:
# nothing is built and nothing is left in the shared depot.
DEPOT=$(mktemp -d)
JULIA_DEPOT_PATH="$DEPOT:$HOME/.julia" JULIA_PKG_PRECOMPILE_AUTO=0 timeout 600 julia --startup-file=no -e '
    using Pkg, TOML
    block = match(r"```julia\n(using Pkg\n.*?)```"s, read("README.md", String)).captures[1]
    environment = mktempdir()
    block = replace(block, "Pkg.activate(\"rkm-env\")" => "Pkg.activate($(repr(environment)))",
        "using ReactiveKernelMethods\n" => "")
    println(block)
    Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true
    include_string(Main, block)
    for (name, entries) in TOML.parsefile(joinpath(environment, "Manifest.toml"))["deps"], entry in entries
        haskey(entry, "repo-url") && println("RESOLVED ", name, " ", get(entry, "version", "?"), " ",
            entry["repo-url"], " ", get(entry, "repo-rev", "?"), " tree=", get(entry, "git-tree-sha1", "?"))
    end
    for (root, _, files) in walkdir(joinpath(first(DEPOT_PATH), "packages", "ReactiveKernelMethods"))
        "Project.toml" in files || continue
        println("INSTALLED ReactiveKernelMethods ", TOML.parsefile(joinpath(root, "Project.toml"))["version"],
            " has_git=", ispath(joinpath(root, ".git")))
    end' > "$OUT/readme_route.log" 2>&1
echo "readme_route exit=$?" >> "$OUT/host.txt"
rm -rf "$DEPOT"
echo "load_end=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$OUT/host.txt"
cat "$OUT/host.txt"
grep -h '=== IMAGE\|=== SHAPE\|Test Summary' "$OUT"/invalidation_*.log
grep -h 'BUILD\|LOAD' "$OUT/builders.txt"
grep -h 'RESOLVED\|INSTALLED\|ERROR' "$OUT/readme_route.log" | cut -c1-200
tail -15 "$OUT/consumer_check.log" | cut -c1-200
