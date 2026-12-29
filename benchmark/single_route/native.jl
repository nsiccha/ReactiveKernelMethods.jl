# Native Julia: RKM's emitter against the single route, on the same entry
# values. For each case and dimension: equal bits of every output, the number
# of target evaluations, warm allocations per transition, time per transition,
# and its ratio to the emitter's with an interval. The single route runs as one
# kernel in ReactiveKernels' default form (`prepare`), and as the method's
# structured form in storage that it keeps (`prepare_nonallocating(procedure)`).
# What a first use costs is measured by `first_use.jl`, in a process for each form.
#
#   julia --project=<env> benchmark/single_route/native.jl <output directory> [dimensions...]
include(joinpath(@__DIR__, "cases.jl"))
using Statistics

const SEEDS = 1:20
const EMITTER, DEFAULT, REUSED = "RKM emitter (`prepare_julia`)", "kernel, default form (`prepare`)",
    "form in kept storage (`prepare_nonallocating`)"

function attempt(f, label)
    try
        seconds = @elapsed value = f()
        @printf("ok     %-52s %6.1f s\n", label, seconds)
        flush(stdout)
        value
    catch err
        println("FAILED ", label, "\n", first(sprint(showerror, err, catch_backtrace()), 5000))
        flush(stdout)
        nothing
    end
end

# Bytes and allocation count of one warm call.
function warm_allocations(f::F, args::A) where {F,A}
    f(args); f(args)
    t = @timed f(args)
    (bytes=Int(t.bytes), count=Int(Base.gc_alloc_count(t.gcstats)))
end

function sample(f::F, args::A, n) where {F,A}
    start = time_ns()
    for _ in 1:n
        f(args)
    end
    (time_ns() - start) / n
end

# Interleaved samples, so drift in the host's load reaches every route alike:
# one of each route in every repetition, in the opposite order every second time.
# Returns the nanoseconds per call of each route, by repetition.
function timings(routes, args; budget_ns=1.5e9, repetitions=45)
    counts = map(routes) do f
        f(args)
        once = sample(f, args, 3)
        clamp(round(Int, budget_ns / repetitions / once), 1, 100_000)
    end
    samples = [Float64[] for _ in routes]
    for repetition in 1:repetitions
        order = isodd(repetition) ? eachindex(routes) : reverse(eachindex(routes))
        for i in order
            push!(samples[i], sample(routes[i], args, counts[i]))
        end
    end
    samples
end

# The median of the ratios `times ./ base`, repetition by repetition, and an
# interval that holds it with at least 95 %: two of the sorted ratios, by the sign
# test, so it assumes nothing about how times are distributed. It covers the noise
# within this process, and not what differs from one process to the next.
function time_ratio(times, base)
    ratios = sort(times ./ base)
    n = length(ratios)
    # `below` is the probability that at most `k` of `n` ratios lie under the median.
    k, below = 0, 0.5^n
    while below <= 0.025
        k += 1
        below += binomial(n, k) * 0.5^n
    end
    k > 0 || throw(ArgumentError("$n repetitions are too few for an interval"))
    (; median=median(ratios), low=ratios[k], high=ratios[n + 1 - k])
end

# Results are copied before the next call: a route may return its own buffers.
snapshot(x) = deepcopy(ordered(x))
differing(names, a, b) = [n for (n, x, y) in zip(names, a, b) if !isequal(x, y)]

# Target evaluations of one call of `route`, by output of the target.
function evaluations(route, args)
    VALUE_CALLS[] = GRADIENT_CALLS[] = 0
    route(args)
    (value=VALUE_CALLS[], gradient=GRADIENT_CALLS[])
end

# Every native form of one case. The kernel and its default form do not depend
# on the dimension, so `shared` carries them from one dimension to the next.
function routes_of(case, label, shared)
    routes = Pair{String,Any}[]
    add!(name, route) = route === nothing || push!(routes, name => route)
    add!(EMITTER, attempt(() -> rkm_route(case), "$label $EMITTER"))
    spec = get!(() -> attempt(() -> single_kernel(case), "$label resolved_kernel"), shared, :spec)
    if spec !== nothing
        add!(DEFAULT, get!(() -> attempt(() -> single_route(spec), "$label $DEFAULT"), shared, :default))
    end
    add!(REUSED, attempt(() -> storage_route(case), "$label $REUSED"))
    routes
end

# The routes are called in the world that built them, as a user's function calls
# them. A form whose first call needs a later world fails there and is reported.
function compare!(rows, build, d, shared; count=false)
    case = first(build(d))
    label = "$(case.name) d=$d"
    routes = routes_of(case, label, shared)
    measure!(rows, build, d, case, label, routes; count)
end

function measure!(rows, build, d, case, label, routes; count=false)
    # A form that fails on its first call is reported and left out.
    filter!(routes) do (name, route)
        attempt(() -> (route(case.entry(0)); true), "$label first call: $name") === true
    end
    isempty(routes) && return

    # Bits against the reference interpreter, and inputs left as they were.
    mismatches = Dict(name => String[] for (name, _) in routes)
    for seed in SEEDS
        want = snapshot(run_resolved(case.program, case.entry(seed)...))
        for (name, route) in routes
            args = case.entry(seed)
            bad = differing(case.names, snapshot(route(args)), want)
            isempty(bad) || push!(mismatches[name], "seed $seed: " * join(bad, ","))
            isequal(args, case.entry(seed)) || push!(mismatches[name], "seed $seed: inputs changed")
        end
    end

    # Target evaluations, on the same program with the counting target.
    counts = Dict{String,Any}()
    if count
        counted = first(build(d; counted=true))
        counters = Pair{String,Any}["interpreter" => (args -> run_resolved(counted.program, args...))]
        append!(counters, routes_of(counted, "$label, counting", Dict{Symbol,Any}()))
        for (name, route) in counters
            totals = attempt(() -> [evaluations(route, counted.entry(seed)) for seed in SEEDS],
                "$label count: $name")
            totals === nothing ||
                (counts[name] = (value=sum(t -> t.value, totals), gradient=sum(t -> t.gradient, totals)))
        end
    end

    args = case.entry(1)
    result = NamedTuple{case.names}(snapshot(first(routes)[2](args)))
    states = haskey(result, :n_states) ? Int(result.n_states) : nothing
    times = timings(last.(routes), args)
    base = findfirst(==(EMITTER), first.(routes))
    for ((name, route), time) in zip(routes, times)
        allocations = warm_allocations(route, args)
        push!(rows, (; case=case.name, d, route=name,
            bits=isempty(mismatches[name]) ? "same" : first(mismatches[name]) * " (+$(length(mismatches[name]) - 1))",
            calls=get(counts, name, nothing), reference=get(counts, "interpreter", nothing), allocations...,
            least_us=minimum(time) / 1e3, median_us=median(time) / 1e3,
            ratio=base === nothing || name == EMITTER ? nothing : time_ratio(time, times[base]), states))
    end
end

calls(c) = c === nothing ? "" : "$(c.value) / $(c.gradient)"
interval(r) = r === nothing ? "" : @sprintf("%.3f (%.3f to %.3f)", r.median, r.low, r.high)

function table(rows)
    io = IOBuffer()
    println(io, "| case | d | form | bits vs. interpreter, $(length(SEEDS)) inputs | value / gradient evaluations ",
        "| interpreter | warm bytes | warm allocations | µs per transition, least | median ",
        "| time over the emitter's (95 % interval) | states |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows
        @printf(io, "| %s | %d | %s | %s | %s | %s | %d | %d | %.2f | %.2f | %s | %s |\n", r.case, r.d, r.route,
            r.bits, calls(r.calls), calls(r.reference), r.bytes, r.count, r.least_us, r.median_us, interval(r.ratio),
            something(r.states, ""))
    end
    String(take!(io))
end

function main(out, dimensions; cases=(hmc_case, nuts_case))
    BLAS.set_num_threads(1)
    mkpath(out)
    rows = NamedTuple[]
    for build in cases
        shared = Dict{Symbol,Any}()
        for (i, d) in enumerate(dimensions)
            compare!(rows, build, d, shared; count=i == 1)
        end
    end
    text = table(rows)
    write(joinpath(out, "native.md"), text)
    print(text)
    rows
end

abspath(PROGRAM_FILE) == @__FILE__() &&
    main(abspath(ARGS[1]), length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [10, 100])
