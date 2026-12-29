# Where a prepared NUTS transition spends its time, line by line of the emitted driver.
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/profile_native.jl \
#       <output directory> [Name=<tree>]...
#
# For the installed package (`Candidate`) and each `Name=<tree>` (as in speed_native.jl):
# prepare the transition at 50 dimensions with the harness's settings
# (benchmark/nuts/candidate.jl: DynamicHMC's rule, ten doublings allowed, a new key for
# every transition, each transition starting where the last ended, and a target that
# returns a new gradient vector), time a chain with the emitted function, write the
# function's text to `<output>/<Name>_dynamichmc_chain.jl`, load that file so that every
# statement has a line, and profile the same chain. `<output>/<Name>_dynamichmc_chain.tsv`
# lists, per line of the driver, the samples whose innermost driver frame is that line,
# the most frequent leaf functions below it, and the line's text.
# `PROFILE_GIVEN_ONLY=1` leaves the installed package out of a profile of given trees.
# After each profile the driver prints the allocations and the time of that chain per
# gradient evaluation for three ways of handing over the target: through top-level
# functions, through the closure of candidate.jl, and as a target that fills the given
# vector; and the allocations of the harness's target alone.
using LinearAlgebra, Profile, Random, Statistics
import ReactiveKernelMethods

length(ARGS) >= 1 || error("usage: profile_native.jl <output directory> [Name=<tree>]...")
const OUT = mkpath(abspath(ARGS[1]))
const MODULES = Pair{Symbol,Module}[]
# The installed package is left out when only the given trees are wanted.
const GIVEN_ONLY = get(ENV, "PROFILE_GIVEN_ONLY", "") == "1"
GIVEN_ONLY && length(ARGS) > 1 || push!(MODULES, :Candidate => ReactiveKernelMethods)
for spec in ARGS[2:end]
    name, root = split(spec, '='; limit=2)
    tree = Core.eval(Main, :(module $(Symbol(name)) end))
    Base.include(tree, joinpath(abspath(root), "src", "ReactiveKernelMethods.jl"))
    push!(MODULES, Symbol(name) => tree.ReactiveKernelMethods)
end

# Samples by the line of `file` in their innermost frame of that file.
function line_samples(file)
    data, lookup = Profile.retrieve()
    lines = Dict{Int,Int}()
    leaves = Dict{Int,Dict{String,Int}}()
    total = outside = 0
    start = 1
    for i in eachindex(data)
        # A block ends with two zeros after four words of metadata.
        (data[i] == 0 && i > 1 && data[i-1] == 0) || continue
        ips = @view data[start:i-6]
        start = i + 1
        isempty(ips) && continue
        total += 1
        frames = reduce(vcat, (lookup[ip] for ip in ips); init=Base.StackTraces.StackFrame[])
        at = findfirst(f -> String(f.file) == file, frames)
        if at === nothing
            outside += 1
            continue
        end
        line = Int(frames[at].line)
        lines[line] = get(lines, line, 0) + 1
        leaf = string(frames[1].func)
        counts = get!(Dict{String,Int}, leaves, line)
        counts[leaf] = get(counts, leaf, 0) + 1
    end
    (; lines, leaves, total, outside)
end

# The driver's text as a file of the module, so that a profile names its lines.
function load_driver(M, ws, file)
    open(file, "w") do io
        Base.show_unquoted(io, Base.remove_linenums!(deepcopy(M.julia_expr(ws))))
        println(io)
    end
    Base.include(M, file)
end

function write_lines(file, output, header)
    samples = line_samples(file)
    text = readlines(file)
    open(output, "w") do io
        println(io, header, " samples=$(samples.total) outside_driver=$(samples.outside)")
        println(io, "line\tsamples\tleaf functions\ttext")
        for line in sort!(collect(keys(samples.lines)))
            top = sort!(collect(samples.leaves[line]); by=last, rev=true)[1:min(4, end)]
            println(io, line, '\t', samples.lines[line], '\t', join(("$f:$c" for (f, c) in top), ","), '\t',
                strip(get(text, line, "")))
        end
    end
    println("  ", basename(output), ": ", samples.total, " samples, ", samples.outside, " outside the driver")
end

# The harness's adapter (benchmark/nuts/candidate.jl) with a driver that can be exchanged.
harness_joint(q, _) = (-dot(q, q) / 2, -q)
function harness_oracle!(destination, q, control)
    value, gradient = harness_joint(q, control)
    copyto!(destination, gradient)
    value
end
struct Emitted{F}
    transition::F
end
(e::Emitted)(ws, dest, oracle, args) = e.transition(ws, dest, oracle; inputs=args)

function chain_prepared(M::Module, rule; d=50, max_depth=10, step_size=0.25)
    binding = M.BlackBoxKernel(:eval; native=M.NativeBinding(harness_joint),
        jax=M.JAXBinding("rkm_nuts", "value_gradient"))
    method = M.reactive_nuts_method(; value_and_gradient=binding, rule)
    q = zeros(d)
    value, gradient = harness_joint(q, nothing)
    prototypes = M.reactive_nuts_prototypes(method; key=zero(UInt64), position=q, control=0.0, step_size,
        inverse_mass=ones(d), max_depth, logdensity=value, gradient)
    inputs = M.nuts_inputs(method)
    program = M.resolve_method(method; valid=inputs,
        outputs=(:position, :logdensity, :gradient, :n_states, :diverged))
    ws = M.prepare_julia(program, prototypes; gradient=:eval)
    template = NamedTuple{inputs}(prototypes)
    banks = ntuple(_ -> (similar(q), nothing, similar(q), nothing, nothing), 2)
    (; ws, template, banks, start=(q, value, gradient), resolved=M.resolved_inputs)
end

# `n` transitions of a chain from `start`; returns the gradient evaluations.
function run_chain!(driver::F, resolved::R, ws, template, banks, start, seed, n) where {F,R}
    rng = Xoshiro(seed)
    position, logdensity, gradient = start
    bank, leaves = false, 0
    for _ in 1:n
        arguments = resolved(template, (; key=rand(rng, UInt64), position, logdensity, gradient))
        position, logdensity, gradient, k, _ = driver(ws, banks[1 + bank], harness_oracle!, arguments)
        bank = !bank
        leaves += k
    end
    leaves
end

function chain_seconds(driver, c; n=20_000, rounds=5)
    run_chain!(driver, c.resolved, c.ws, c.template, c.banks, c.start, 1, 200)
    leaves = 0
    times = map(1:rounds) do round
        @elapsed leaves = run_chain!(driver, c.resolved, c.ws, c.template, c.banks, c.start, 730 + round, n)
    end
    (; per_transition=minimum(times) / n, median=median(times) / n, leaves=leaves / n)
end

# A target that writes its gradient into the given vector, as the kernel's own contract allows.
function filling_oracle!(destination, q, control)
    destination .= .-q
    -dot(q, q) / 2
end

# `run_chain!` with the target as an argument.
function run_chain_with!(driver::F, oracle::O, resolved::R, ws, template, banks, start, seed, n) where {F,O,R}
    rng = Xoshiro(seed)
    position, logdensity, gradient = start
    bank, leaves = false, 0
    for _ in 1:n
        arguments = resolved(template, (; key=rand(rng, UInt64), position, logdensity, gradient))
        position, logdensity, gradient, k, _ = driver(ws, banks[1 + bank], oracle, arguments)
        bank = !bank
        leaves += k
    end
    leaves
end

function counted_chain(driver::F, oracle::O, c, n) where {F,O}
    before = Base.gc_num()
    started = time_ns()
    leaves = run_chain_with!(driver, oracle, c.resolved, c.ws, c.template, c.banks, c.start, 7, n)
    seconds = (time_ns() - started) / 1e9
    Base.gc_alloc_count(Base.GC_Diff(Base.gc_num(), before)), leaves, seconds
end

function counted_target(q, n)
    before = Base.gc_num()
    total = 0.0
    for _ in 1:n
        value, gradient = harness_joint(q, nothing)
        total += value + gradient[1]
    end
    Base.gc_alloc_count(Base.GC_Diff(Base.gc_num(), before)), total
end

# The target as benchmark/nuts/candidate.jl handed it to the kernel until 23 December 2026:
# a closure that assigns to `value` and `gradient`, which the enclosing function assigns
# too. Julia boxes both, so every call puts a number on the heap and returns `Any`.
function harness_closure_oracle()
    joint(q, _) = harness_joint(q, nothing)
    function oracle!(destination, q, control)
        value, gradient = joint(q, control)
        copyto!(destination, gradient)
        value
    end
    value, gradient = joint(zeros(2), nothing)
    oracle!
end

# Allocations and time of a chain with the emitted function as shipped, by a caller that
# knows the types, for three ways of handing over the target.
function count_allocations(name, M, c; n=20_000)
    driver = Emitted(M.transition!)
    oracles = (("the harness's target through top-level functions", harness_oracle!),
        ("the harness's target through the boxing closure candidate.jl had", harness_closure_oracle()),
        ("a destination-filling target", filling_oracle!))
    for (label, oracle) in oracles
        counted_chain(driver, oracle, c, 200)
        runs = [counted_chain(driver, oracle, c, n) for _ in 1:5]
        count, leaves, _ = first(runs)
        seconds = minimum(last, runs)
        println("$name with $label: $(round(count / leaves; digits=3)) allocations per gradient evaluation, ",
            "$(round(count / n; digits=2)) per transition, $(round(1e9seconds / leaves; digits=1)) ns per gradient evaluation ",
            "(fastest of 5 rounds), $(round(leaves / n; digits=2)) gradients per transition")
    end
    q = collect(range(-0.4, 0.3; length=50))
    counted_target(q, 10)
    count, _ = counted_target(q, 1000)
    println("$name: the harness's target alone allocates $(count / 1000) times per call")
end

function profile_chain(name, M, rule)
    c = chain_prepared(M, rule)
    emitted = chain_seconds(Emitted(M.transition!), c)
    println("$name $rule chain: emitted $(round(1e6emitted.per_transition; digits=2)) µs per transition ",
        "(median round $(round(1e6emitted.median; digits=2))), $(round(emitted.leaves; digits=2)) gradients per transition")
    file = joinpath(OUT, "$(name)_$(rule)_chain.jl")
    # Loading the file defines the driver now, so this function calls it in the latest world. The
    # emitted function above needs none.
    driver = load_driver(M, c.ws, file)
    loaded = Base.invokelatest(chain_seconds, driver, c)
    n = max(20_000, round(Int, 5 / loaded.per_transition))
    Profile.clear()
    Profile.init(; n=10^7, delay=1e-4)
    Profile.@profile Base.invokelatest(run_chain!, driver, c.resolved, c.ws, c.template, c.banks, c.start, 99, n)
    write_lines(file, joinpath(OUT, "$(name)_$(rule)_chain.tsv"),
        "# tree=$name rule=$rule mode=chain gradients_per_transition=$(round(loaded.leaves; digits=3)) " *
        "emitted_us=$(round(1e6emitted.per_transition; digits=3)) loaded_us=$(round(1e6loaded.per_transition; digits=3)) transitions=$n")
    try
        count_allocations(name, M, c)
    catch err
        println("allocation count of $name failed: ", first(sprint(showerror, err, catch_backtrace()), 1500))
    end
end

BLAS.set_num_threads(1)
println("load ", Sys.loadavg(), ", CPU ", Int(ccall(:sched_getcpu, Cint, ())))
for (name, M) in MODULES
    try
        profile_chain(name, M, :dynamichmc)
    catch err
        println("FAILED $name: ", first(sprint(showerror, err, catch_backtrace()), 1500))
    end
    flush(stdout)
end
if !any(==(:Candidate) ∘ first, MODULES)
    # Left out of the profile: count the installed package's allocations all the same.
    try
        count_allocations(:Candidate, ReactiveKernelMethods, chain_prepared(ReactiveKernelMethods, :dynamichmc))
    catch err
        println("allocation count of Candidate failed: ", first(sprint(showerror, err, catch_backtrace()), 1500))
    end
end
