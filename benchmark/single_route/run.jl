# Everything this directory measures in native Julia, in one process:
#   julia --project=<env> benchmark/single_route/run.jl <output directory>
# The native comparison of each case (`native.jl`), the instructions and call
# sites of each scheduled program, whether a form prepared at one size accepts
# another, then the emitted sources (`emit.jl`). A part that throws is printed
# and the others still run. ENV["RK_PROCEDURES"] adds the structured form, as
# `native.jl` describes.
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

report("native hmc") do
    Native.main(joinpath(OUT, "native_hmc"), [10, 100]; cases=(Native.hmc_case,))
end
report("native nuts") do
    Native.main(joinpath(OUT, "native_nuts"), [10, 100]; cases=(Native.nuts_case,))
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

report("program statistics") do
    open(joinpath(OUT, "statistics.txt"), "w") do io
        for (name, build) in ("hmc" => Native.hmc_case, "nuts" => Native.nuts_case), d in (10, 100)
            s = statistics(first(build(d)).program)
            line = "$name d=$d: $(s.instructions) instructions $(s.kinds); call sites $(s.sites); black-box sites $(s.black_box_sites)"
            println(io, line); println(line)
        end
    end
end

# Does a form prepared at d = 10 accept entry values of d = 100?
report("size dependence of prepared forms") do
    open(joinpath(OUT, "sizes.txt"), "w") do io
        for (name, build) in ("hmc" => Native.hmc_case, "nuts" => Native.nuts_case)
            small, large = first(build(10)), first(build(100))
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
                    isempty(bad) ? "accepts d=100, same bits" : "accepts d=100, differs in $(join(bad, ","))"
                catch err
                    "refuses d=100: " * first(sprint(showerror, err), 300)
                end
                line = "$name, prepared at d=10, $label: $outcome"
                println(io, line); println(line)
            end
        end
    end
end

println("== loading emit.jl"); flush(stdout)
module Emit
include(joinpath(Main.ROOT, "emit.jl"))
end
report("emit") do
    failed = Emit.main(joinpath(OUT, "emit"), [10, 100])
    println("emit failures: ", isempty(failed) ? "none" : join(failed, ", "))
end
println("== finished"); flush(stdout)
