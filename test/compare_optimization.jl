# The three-process arm of the hosted optimization comparison. The first
# process runs a file too. Only it writes a group result and step summary.
module CompareOptimization

using TOML
include("groups.jl")
import .TestGroups as Groups

# 330, 215 and 337 seconds respectively in Actions run 52533063080.
# One file per process is the balanced split. Recheck independence and
# timings before changing this set. Use the runner's order, as in serial.
const EXPECTED = Set(["lbfgs_method.jl", "pathfinder_method.jl", "pathfinder_start.jl"])

function worker(file, g)
    println("=== WORKER BEGIN file=$file pid=$(getpid()) threads=$(Threads.nthreads())")
    start = time()
    Groups.run_files([file], g)
    println("=== WORKER END file=$file secs=", round(time() - start; digits = 1))
end

function launch(file, dir)
    log = joinpath(dir, "$file.log")
    result = joinpath(dir, "$file.toml")
    julia = Base.julia_cmd()
    project = dirname(Base.active_project())
    cmd = `$julia --startup-file=no --threads=1 --project=$project $(@__FILE__) $file $result`
    process = open(log, "w") do io
        run(pipeline(cmd; stdout = io, stderr = io); wait = false)
    end
    (; file, log, result, process)
end

function collect_worker(job)
    (; file, log, result, process) = job
    wait(process)
    println("::group::", file)
    open(io -> write(stdout, io), log)
    println("\n::endgroup::")
    println("=== WORKER EXIT file=$file code=$(process.exitcode) signal=$(process.termsignal)")
    # A test can call exit(0). Require a complete result for this exact
    # assignment as well as a successful exit, independently of log text.
    isfile(result) || return false
    data = TOML.parsefile(result)
    data["file"] == file || error("expected a result for $file, received $(data["file"])")
    push!(Groups.ROWS, (; (Symbol(k) => v for (k, v) in data)...))
    success(process)
end

function main(args)
    g = Groups.groups()
    files = g.listed["optimization"]
    Set(files) == EXPECTED || error("optimization changed, review the three-process split")
    Threads.nthreads() == 1 || error("start each Julia process with one thread")
    if length(args) == 2
        file, result = args
        file in files[2:3] || error("unexpected worker file $file")
        worker(file, g)
        row = only(Groups.ROWS)
        open(io -> TOML.print(io, Dict(pairs(row))), result, "w")
        isempty(Groups.DUPLICATES) || exit(1)
        return
    end
    isempty(args) || error("usage: julia --threads=1 test/compare_optimization.jl")
    name = "optimization-3"
    Groups.begin_group(name, files)
    start = time()
    ok = mktempdir() do dir
        jobs = [launch(file, dir) for file in files[2:3]]
        println("::group::", first(files))
        worker(first(files), g)
        println("::endgroup::")
        # Always wait for both and show both logs, even if the first failed.
        all(map(collect_worker, jobs))
    end
    Groups.finish_group(name, files, g, start; processes_ok = ok)
end

end # module CompareOptimization

CompareOptimization.main(copy(ARGS))
