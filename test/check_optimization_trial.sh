#!/usr/bin/env bash
# Run with bash test/check_optimization_trial.sh. Only Julia's standard
# library and tiny temporary test files are used, never the package suite.
set -euo pipefail
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp "$(dirname "$0")"/{groups,compare_optimization}.jl "$dir/"
cd "$dir"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GITHUB_STEP_SUMMARY="$dir/summary"
cat > groups.toml <<'EOF'
[groups]
optimization = ["lbfgs_method.jl", "pathfinder_method.jl", "pathfinder_start.jl"]
[skipped]
"pathfinder_method.jl" = 1
EOF
cat > runtests.jl <<'EOF'
using Test
@assert isempty(ARGS) && Threads.nthreads() == 1
include("lbfgs_method.jl")
if ENV["CASE"] != "missing"
    include("pathfinder_method.jl")
end
if ENV["CASE"] == "duplicate"
    include("pathfinder_method.jl")
end
include("pathfinder_start.jl")
EOF
echo '@test true' > lbfgs_method.jl
echo '@test true' > pathfinder_start.jl
cat > pathfinder_method.jl <<'EOF'
@testset "nested" begin
    @test_skip false
    @test_broken false
    @test true
    if ENV["CASE"] == "failure"
        @test false
        error("fixture")
    elseif ENV["CASE"] == "skip"
        @test_skip false
    elseif ENV["CASE"] == "early"
        exit(0)
    elseif ENV["CASE"] == "late"
        atexit(() -> exit(7))
    end
end
EOF

check() {
    local label=$1 expected=$2 counts=$3 status=0
    shift 3
    : > summary
    julia --startup-file=no --project=. --compile=min "$@" > log 2>&1 || status=$?
    if [[ $status != "$expected" || $(grep -c '^=== GROUP END ' log) != 1 ||
          $(grep -c '^### Group ' summary) != 1 ]] ||
       ! grep -Eq "^=== GROUP END $label $counts secs=[0-9.]+ result=$result$" log; then
        cat log summary
        exit 1
    fi
    awk '/^=== FILE END / {if (seen[$4]++) exit 1; n++}
         /^=== GROUP END / {if ($5 != "files=" n) exit 1}' log
    grep '^=== FILE END ' log | sed 's/ secs=.*//' | sort > "$label"
    echo "$label $CASE checked"
}

export CASE
for CASE in pass failure skip missing duplicate early late; do
    result=failed
    code=1
    counts='files=3 pass=3 fail=0 error=0 broken=2 skipped=1'
    case "$CASE" in
        pass) result=passed; code=0 ;;
        failure) counts='files=3 pass=3 fail=1 error=1 broken=2 skipped=1' ;;
        skip) counts='files=3 pass=3 fail=0 error=0 broken=3 skipped=2' ;;
        missing|early) counts='files=2 pass=2 fail=0 error=0 broken=0 skipped=0' ;;
    esac
    check optimization-3 "$code" "$counts" compare_optimization.jl
    [[ $(grep -c '^=== WORKER EXIT ' log) == 2 ]]
    # These two exercise the parent's check of a child's result and exit.
    if [[ $CASE != early && $CASE != late ]]; then
        check optimization "$code" "$counts" groups.jl optimization
        diff -u optimization optimization-3
    fi
done
