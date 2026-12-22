#!/bin/bash
# Freeze what one version of ReactiveKernelMethods computes for the warm-up
# replay cases, natively and as emitted JAX, to compare two versions bit for bit.
#
#   JULIA_PROJECT=<environment holding that version> RK_JAX_PYTHON=<python with jax> \
#       benchmark/warmup_replay/replay.sh <package path> <output directory> [case ...]
#
# The script itself can come from any version: the package it runs is the one
# at <package path>, which the environment must load. It writes one directory
# per case and <output directory>/results.json, a record per case with its
# rounds, target calls and a SHA-256 of its final values. Without case names
# it runs the nine replay cases; `gpu_ring_d100` and `gpu_online_d100` are
# written only when named, for `gpu_time.py`.
#
# Then, for two versions:
#   $RK_JAX_PYTHON benchmark/warmup_replay/compare.py <old output> <new output>
#
# The comparison is per backend: native against native, JAX against JAX. The
# JAX run's distance from the native run of the same version is reported and
# not judged. In Float64 it stays near 1e-11; in Float32 the two round
# differently, a chain amplifies it, and one chain may take another path.
set -u
[ $# -ge 2 ] || { sed -n '2,21p' "$0"; exit 2; }
[ -n "${RK_JAX_PYTHON:-}" ] || { echo "set RK_JAX_PYTHON to a Python with jax" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
package=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
shift 2
status=0
julia --startup-file=no "$here/freeze.jl" "$package" "$out" "$@" > "$out/freeze.log" 2>&1 || status=1
grep -E '^[a-z0-9_]+: \(' "$out/freeze.log"
directories=()
for case in "$out"/*/; do
    [ -f "$case/method.py" ] && [ -f "$case/case.json" ] || continue
    if [ $# -gt 0 ]; then
        printf '%s\n' "$@" | grep -qx "$(basename "$case")" || continue
    fi
    directories+=("$case")
done
PYTHONPATH="$package/python" "$RK_JAX_PYTHON" -B "$here/jax_final.py" "${directories[@]}" > "$out/jax.log" 2>&1 || status=1
grep -c ERROR "$out/jax.log" | sed 's/^/JAX cases with an error: /'
"$RK_JAX_PYTHON" -B "$here/compare.py" --digest "$out" > "$out/results.json" || status=1
echo "wrote $out/results.json"
exit $status
