# Everything this directory measures in native Julia, in one process:
#   julia --project=<env> benchmark/single_route/run.jl <output directory>
# The native comparison of each case (`native.jl`), the instructions and call
# sites of each scheduled program, whether a form prepared at one size accepts
# another, then the emitted sources (`emit.jl`). A part that throws is printed
# and the others still run. ENV["RK_PROCEDURES"] adds the structured form, as
# `native.jl` describes. ENV["SINGLE_ROUTE_CASES"] (comma-separated, default
# all of `hmc,nuts,metropolis,riemannian,replica`) and ENV["SINGLE_ROUTE_PARTS"]
# (default `native,statistics,sizes,emit`) select what runs.
const OUT = abspath(ARGS[1])
const ROOT = length(ARGS) > 1 ? abspath(ARGS[2]) : @__DIR__
mkpath(OUT)

function report(f, label)
    try
        t = @elapsed v = f()
        println("== done   ", label, " (", round(t; digits=1), " s)")
        flush(stdout)
        v
    catch err
        println("== THREW  ", label)
        println(first(sprint(showerror, err, catch_backtrace()), 6000))
        flush(stdout)
        nothing
    end
end

println("== loading native.jl"); flush(stdout)
t0 = time()
module Native
include(joinpath(Main.ROOT, "native.jl"))
end
println("== loaded native.jl (", round(time() - t0; digits=1), " s)"); flush(stdout)

# Each case with the two dimensions it runs at. The Jacobian of the Riemannian
# metric has d^3 entries, so that case stays small.
const CASES = ["hmc" => (Native.hmc_case, [10, 100]), "nuts" => (Native.nuts_case, [10, 100]),
    "metropolis" => (Native.metropolis_case, [10, 100]), "riemannian" => (Native.riemannian_case, [10, 30]),
    "replica" => (Native.replica_case, [10, 100])]
selection(variable, all) = (chosen = split(get(ENV, variable, join(all, ",")), ",");
    issubset(chosen, all) || error("$variable is $chosen; choose among $all"); chosen)
const SELECTED = filter(c -> first(c) in selection("SINGLE_ROUTE_CASES", first.(CASES)), CASES)
const PARTS = selection("SINGLE_ROUTE_PARTS", ["native", "statistics", "sizes", "emit"])

"native" in PARTS && for (name, (build, dimensions)) in SELECTED
    report("native $name") do
        Native.main(joinpath(OUT, "native_$name"), dimensions; cases=(build,))
    end
end

# Instructions by kind and call sites per kernel of a scheduled program.
function statistics(program)
    RKM = Native.RKM
    kinds, sites = Dict{Symbol,Int}(), Dict{String,Int}()
    RKM._each_instruction(program.body) do node
        kinds[nameof(typeof(node))] = get(kinds, nameof(typeof(node)), 0) + 1
        if node isa RKM._ResolvedCalling
            k = RKM._resolved_call(program.graph, node).kernel
            name = k isa RKM.BlackBoxKernel ? "black box $(k.name)" : String(nameof(typeof(k)))
            sites[name] = get(sites, name, 0) + 1
        end
    end
    (; instructions=sum(values(kinds)), kinds=sort!(collect(kinds); by=first), sites=sort!(collect(sites); by=first),
        black_box_sites=length(RKM.resolved_kernel_sites(program)))
end

"statistics" in PARTS && report("program statistics") do
    open(joinpath(OUT, "statistics.txt"), "w") do io
        for (name, (build, dimensions)) in SELECTED, d in dimensions
            s = statistics(first(build(d)).program)
            line = "$name d=$d: $(s.instructions) instructions $(s.kinds); call sites $(s.sites); black-box sites $(s.black_box_sites)"
            println(io, line); println(line)
        end
    end
end

# Does a form prepared at the smaller dimension accept entry values of the larger?
"sizes" in PARTS && report("size dependence of prepared forms") do
    open(joinpath(OUT, "sizes.txt"), "w") do io
        for (name, (build, (d_small, d_large))) in SELECTED
            small, large = first(build(d_small)), first(build(d_large))
            want = Native.snapshot(Native.run_resolved(large.program, large.entry(1)...))
            spec = Native.single_kernel(small)
            forms = Pair{String,Any}[
                Native.EMITTER => () -> Native.rkm_route(small),
                Native.DEFAULT => () -> Native.single_route(spec, small.entry(0)),
                Native.REUSED => () -> Native.single_route(spec, small.entry(0); nonallocating=true)]
            for (label, make) in forms
                outcome = try
                    route = make()
                    got = Native.snapshot(Base.invokelatest(route, large.entry(1)))
                    bad = Native.differing(large.names, got, want)
                    isempty(bad) ? "accepts d=$d_large, same bits" : "accepts d=$d_large, differs in $(join(bad, ","))"
                catch err
                    "refuses d=$d_large: " * first(sprint(showerror, err), 300)
                end
                line = "$name, prepared at d=$d_small, $label: $outcome"
                println(io, line); println(line)
            end
        end
    end
end

if "emit" in PARTS
    println("== loading emit.jl"); flush(stdout)
    @eval module Emit
    include(joinpath(Main.ROOT, "emit.jl"))
    end
    report("emit") do
        failed = Emit.main(joinpath(OUT, "emit"), [10, 100])
        println("emit failures: ", isempty(failed) ? "none" : join(failed, ", "))
    end
end
println("== finished"); flush(stdout)
