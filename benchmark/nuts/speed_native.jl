# Paired native timing of the installed RKM against DynamicHMC and AdvancedHMC, with
# further RKM source trees as extra arms.
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/speed_native.jl \
#       <receipt.json> <transitions per seed> [Name=<tree>]...
#
# `<env>` is the comparator environment of README.md ("Reproduce the Julia comparison").
# It also needs PrecompileTools and RuntimeGeneratedFunctions as direct dependencies,
# because each `Name=<tree>` loads `<tree>/src` from source into a module of its own, as
# compare_native.jl does for its one baseline. A tree needs the installed package's
# dependency pins. The installed package is the arm `Candidate`.
#
# Sampling targets: the harness's 8D Gaussian and 5D AR(1), and a 50D standard Gaussian
# with the Gaussian's step size. Every arm calls the same out-of-place gradient, and the
# receipt records the cost of that call alone. A second part times one prepared transition
# of exactly 15 leaves at 50 dimensions with a destination-filling gradient, for each RKM
# tree and both stopping rules: the case of the 0.1.91 landing decision.
include("references.jl")
include("candidate.jl")

length(ARGS) >= 2 || error("usage: speed_native.jl <receipt.json> <transitions per seed> [Name=<tree>[=<adapter.jl>]]...")
const OUTPUT = ARGS[1]
const TRANSITIONS = parse(Int, ARGS[2])
# `Name=<tree>` loads the tree with the harness's adapter (candidate.jl);
# `Name=<tree>=<adapter.jl>` loads it with another adapter file instead.
const ADAPTERS = Dict{Symbol,String}()
const TREES = map(ARGS[3:end]) do spec
    parts = split(spec, '='; limit=3)
    length(parts) == 3 && (ADAPTERS[Symbol(parts[1])] = abspath(parts[3]))
    Symbol(parts[1]) => abspath(parts[2])
end
const RKM_MODULES = Pair{Symbol,Module}[:Candidate => RKM]

# A tree that does not load is left out, and the receipt says why.
const TREE_ERRORS = Dict{String,String}()
for (name, root) in TREES
    adapter = get(ADAPTERS, name, joinpath(@__DIR__, "candidate.jl"))
    try
        @eval module $name
        import Main: SETTINGS, LDP
        include(joinpath($root, "src", "ReactiveKernelMethods.jl"))
        const RKM = ReactiveKernelMethods
        Base.include(ex -> ex == :(import ReactiveKernelMethods as RKM) ? nothing : ex,
            @__MODULE__, $adapter)
        end
        tree = getfield(Main, name)
        @eval initialize(::Val{$(QuoteNode(name))}, args...) = $tree.initialize(Val(:Candidate), args...)
        @eval chain_position(state::$tree.CandidateState) = $tree.chain_position(state)
        push!(RKM_MODULES, name => tree.RKM)
    catch err
        TREE_ERRORS[string(name)] = sprint(showerror, err)
        @warn "tree left out" name exception = (err, catch_backtrace())
    end
end

# Median over batches of the out-of-place gradient alone, in seconds per call.
function gradient_seconds(problem, q; calls=200_000, batches=9)
    x = collect(range(-0.7, 0.9; length=length(q)))
    function run(n)
        total = 0.0
        for _ in 1:n
            value, gradient = value_gradient(problem, x)
            total += value + gradient[1]
        end
        total
    end
    run(1000)
    times = map(1:batches) do _
        cpu = thread_cpu_seconds()
        run(calls)
        (thread_cpu_seconds() - cpu) / calls
    end
    median(times)
end

mutable struct FillingGaussian
    calls::Int
end
function (target::FillingGaussian)(g, q, control)
    target.calls += 1
    g .= .-q
    -dot(q, q) / 2
end

# Bytes of one call by a caller that knows the types of the workspace and of the inputs.
# A call that does not know them copies the inputs to the heap, which is not the transition's.
typed_bytes(transition!::F, ws, dest, target, args::T) where {F,T} =
    @allocated transition!(ws, dest, target; inputs=args)

function timed_calls!(times, transition!::F, ws, dest, target, args::T) where {F,T}
    for i in eachindex(times)
        start = time_ns()
        transition!(ws, dest, target; inputs=args)
        times[i] = time_ns() - start
    end
    times
end

# The form in which a module's `transition!` is handed the target, by the environment variable
# `RKM_NUTS_TARGET`. `plain` (the default here) is the target compiled into the transition: what
# every number of this file was of up to 0.1.95, and what `specialize_julia_oracle` gives after
# it. `default` hands the target over as it is, which `transition!` binds after 0.1.95; for a
# module of 0.1.95 or before the two are the same. The receipt's environment names the form.
const TARGET_FORM = get(ENV, "RKM_NUTS_TARGET", "plain")
TARGET_FORM in ("plain", "default") || error("RKM_NUTS_TARGET is `plain` or `default`, not $TARGET_FORM")
handed(M::Module, target) =
    TARGET_FORM == "plain" && isdefined(M, :specialize_julia_oracle) ? M.specialize_julia_oracle(target) : target

# One prepared transition from fixed inputs: depth 4 without a turn, so 15 leaves.
function fixed_transition(M::Module, rule, outputs; d=50, max_depth=4, calls=15_000)
    counted = FillingGaussian(0)
    target = handed(M, counted)
    binding = M.BlackBoxKernel(:eval; native=M.NativeBinding((q, c) -> (-dot(q, q) / 2, -q)),
        jax=M.JAXBinding("rkm_nuts", "value_gradient"))
    method = M.reactive_nuts_method(; rule, value_and_gradient=binding)
    q = collect(range(-0.4, 0.3; length=d))
    entry = (; position=q, key=UInt64(97), control=0.0, max_depth, inverse_mass=ones(d),
        step_size=0.25, logdensity=-dot(q, q) / 2, gradient=-q)
    state = M.reactive_nuts_state(method; entry...)
    names = outputs === :all ? M.nuts_outputs(method) : outputs
    program = M.resolve_method(method, state; outputs=names)
    prototypes = M.reactive_nuts_prototypes(method; entry...)
    prepared = @timed M.prepare_julia(program, prototypes; gradient=:eval)
    ws = prepared.value
    args = M.resolved_inputs(program, state)
    dest = map(n -> prototypes[n] isa AbstractArray ? similar(prototypes[n]) : nothing, names)
    first_call = @timed M.transition!(ws, dest, target; inputs=args)
    typed_bytes(M.transition!, ws, dest, target, args)
    counted.calls = 0
    bytes = typed_bytes(M.transition!, ws, dest, target, args)
    leaves = counted.calls
    times = Vector{UInt64}(undef, calls)
    timed_calls!(times, M.transition!, ws, dest, target, args)
    cpu = thread_cpu_seconds()
    timed_calls!(times, M.transition!, ws, dest, target, args)
    cpu = thread_cpu_seconds() - cpu
    (; rule, outputs=length(names), dimension=d, leaves, bytes, calls,
        fastest_ns=Int(minimum(times)), median_ns=median(times), mean_cpu_ns=1e9cpu / calls,
        prepare_seconds=prepared.time, first_call_seconds=first_call.time)
end

BLAS.set_num_threads(1)
arms = (:DynamicHMC, :AdvancedHMC, (n for (n, _) in RKM_MODULES if n !== :Candidate)..., :Candidate)
targets = (gaussian=(StandardGaussian(), zeros(8), SETTINGS["gaussian"]),
    ar1=(AR1(0.5), zeros(5), SETTINGS["ar1"]),
    gaussian50=(StandardGaussian(), zeros(50), SETTINGS["gaussian"]))
receipt = Dict{String,Any}(
    "environment" => (; julia=string(VERSION), cpu=Sys.cpu_info()[1].model,
        logical_cpu=Int(ccall(:sched_getcpu, Cint, ())), julia_threads=Threads.nthreads(),
        blas_threads=BLAS.get_num_threads(), DynamicHMC=string(pkgversion(DH)),
        AdvancedHMC=string(pkgversion(AH)), precision="Float64", target_form=TARGET_FORM),
    "sources" => package_sources(), "trees" => Dict(string(n) => r for (n, r) in TREES),
    "adapters" => Dict(string(n) => a for (n, a) in ADAPTERS),
    "tree_errors" => TREE_ERRORS,
    "first_seed_arm_order" => arms, "settings" => SETTINGS, "transitions" => TRANSITIONS,
    "samples" => Dict{String,Any}(), "gradient_seconds" => Dict{String,Any}(),
    "load" => Dict{String,Any}("start" => Sys.loadavg()), "fixed" => Dict{String,Any}())
for (name, (problem, q, settings)) in pairs(targets)
    println("Measuring ", name)
    config = merge(settings, Dict("transitions" => TRANSITIONS))
    receipt["gradient_seconds"][string(name)] = gradient_seconds(problem, q)
    receipt["samples"][string(name)] = compare(arms, problem, q, config)
    receipt["load"][string(name)] = Sys.loadavg()
    open(io -> JSON.print(io, receipt, 2), OUTPUT * ".partial", "w")
end
for (name, M) in RKM_MODULES
    println("Timing the fixed transition of ", name)
    rows = Any[]
    for outputs in ((:position, :logdensity, :gradient, :n_states, :diverged), :all), rule in (:dynamichmc, :blackjax)
        try
            push!(rows, fixed_transition(M, rule, outputs))
        catch err
            push!(rows, (; rule, outputs=string(outputs), error=sprint(showerror, err)))
            @warn "fixed transition failed" name rule exception = (err, catch_backtrace())
        end
    end
    receipt["fixed"][string(name)] = rows
    open(io -> JSON.print(io, receipt, 2), OUTPUT * ".partial", "w")
end
receipt["load"]["end"] = Sys.loadavg()
open(io -> JSON.print(io, receipt, 2), OUTPUT, "w")
rm(OUTPUT * ".partial"; force=true)
