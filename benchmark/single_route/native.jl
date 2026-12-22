# Native Julia: RKM's emitter against the single route, on the same entry
# values. For each case and dimension: equal bits of every output, the number
# of target evaluations, warm allocations per transition, and time per
# transition. The single route's kernel runs in ReactiveKernels' default form
# (`prepare`) and in its optional form with reused buffers
# (`prepare_nonallocating`).
#
#   julia --project=<env> benchmark/single_route/native.jl <output directory> [dimensions...]
#
# With ENV["RK_PROCEDURES"] set to the `src/procedures.jl` of a ReactiveKernels
# that has the structured method form, the same program also runs through a
# draft converter to that form and its ordinary Julia (`form.jl`).
include(joinpath(@__DIR__, "cases.jl"))
using Statistics

const PROCEDURES = get(ENV, "RK_PROCEDURES", "")
isempty(PROCEDURES) || include(joinpath(@__DIR__, "form.jl"))

const SEEDS = 1:20
const EMITTER, DEFAULT, REUSED = "RKM emitter (`prepare_julia`)", "kernel, default form (`prepare`)",
    "kernel, reused buffers (`prepare_nonallocating`)"
const FORM = "structured form, ordinary Julia (draft converter)"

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

# Interleaved samples, so drift in the host's load reaches every route alike.
# Returns the least and the median nanoseconds per call of each route.
function timings(routes, args; budget_ns=1.5e9, repetitions=15)
    counts = map(routes) do f
        f(args)
        once = sample(f, args, 3)
        clamp(round(Int, budget_ns / repetitions / once), 1, 100_000)
    end
    samples = [Float64[] for _ in routes]
    for _ in 1:repetitions, (i, f) in enumerate(routes)
        push!(samples[i], sample(f, args, counts[i]))
    end
    [(least=minimum(s), median=median(s)) for s in samples]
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
function routes_of(case, label, shared; out=nothing)
    routes = Pair{String,Any}[]
    add!(name, route) = route === nothing || push!(routes, name => route)
    add!(EMITTER, attempt(() -> rkm_route(case), "$label $EMITTER"))
    spec = get!(() -> attempt(() -> single_kernel(case), "$label resolved_kernel"), shared, :spec)
    if spec !== nothing
        add!(DEFAULT, get!(() -> attempt(() -> single_route(spec, case.entry(0)), "$label $DEFAULT"), shared, :default))
        add!(REUSED, attempt(() -> single_route(spec, case.entry(0); nonallocating=true), "$label $REUSED"))
    end
    isempty(PROCEDURES) || add!(FORM, attempt(() -> form_route(case; out), "$label $FORM"))
    routes
end

# A form's function may have been evaluated just now, so everything that calls
# a route runs in a later world.
function compare!(rows, build, d, shared; count=false, out=nothing)
    case = first(build(d))
    label = "$(case.name) d=$d"
    routes = routes_of(case, label, shared; out)
    Base.invokelatest(measure!, rows, build, d, case, label, routes; count)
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
            totals = attempt(() -> [Base.invokelatest(evaluations, route, counted.entry(seed)) for seed in SEEDS],
                "$label count: $name")
            totals === nothing ||
                (counts[name] = (value=sum(t -> t.value, totals), gradient=sum(t -> t.gradient, totals)))
        end
    end

    args = case.entry(1)
    result = NamedTuple{case.names}(snapshot(first(routes)[2](args)))
    states = haskey(result, :n_states) ? Int(result.n_states) : nothing
    times = timings(last.(routes), args)
    for ((name, route), time) in zip(routes, times)
        allocations = warm_allocations(route, args)
        push!(rows, (; case=case.name, d, route=name,
            bits=isempty(mismatches[name]) ? "same" : first(mismatches[name]) * " (+$(length(mismatches[name]) - 1))",
            calls=get(counts, name, nothing), reference=get(counts, "interpreter", nothing), allocations...,
            least_us=time.least / 1e3, median_us=time.median / 1e3, states))
    end
end

calls(c) = c === nothing ? "" : "$(c.value) / $(c.gradient)"

# The commit the structured form was read from: of the checkout that holds it,
# or ENV["RK_PROCEDURES_COMMIT"] for a copy outside one.
form_commit() = get(ENV, "RK_PROCEDURES_COMMIT") do
    try
        readchomp(`git -C $(dirname(PROCEDURES)) log -1 --format=%h\ %s`)
    catch
        "an unversioned copy"
    end
end

function table(rows)
    io = IOBuffer()
    println(io, "| case | d | form | bits vs. interpreter, $(length(SEEDS)) inputs | value / gradient evaluations ",
        "| interpreter | warm bytes | warm allocations | µs per transition, least | median | states |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows
        @printf(io, "| %s | %d | %s | %s | %s | %s | %d | %d | %.2f | %.2f | %s |\n", r.case, r.d, r.route, r.bits,
            calls(r.calls), calls(r.reference), r.bytes, r.count, r.least_us, r.median_us, something(r.states, ""))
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
            compare!(rows, build, d, shared; count=i == 1, out=i == 1 ? out : nothing)
        end
    end
    text = table(rows)
    # The structured form is not in a pinned ReactiveKernels yet: name the commit it was read from.
    isempty(PROCEDURES) || (text *= "\nStructured form read from `" * form_commit() * "`.\n")
    write(joinpath(out, "native.md"), text)
    print(text)
    rows
end

abspath(PROGRAM_FILE) == @__FILE__() &&
    main(abspath(ARGS[1]), length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [10, 100])
