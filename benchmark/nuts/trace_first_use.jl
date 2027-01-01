# What a first use compiles, by the package that owns the compiled method. Run in a fresh
# process:
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/trace_first_use.jl <case> [receipt.tsv [Package...]]
#
# Cases: `jax_nuts` (the first JAX text of NUTS, as `examples/emit_nuts.jl` writes it),
# `nuts` (a method, its program, its driver and one transition, as `startup_native.jl`
# does), `nuts_default` (the same with the target handed over as it is, which `transition!`
# binds after 0.1.95), `warmup_text` (the JAX text of the warm-up module) and `selftest`.
#
# Type inference is timed per method instance with the compiler's own timers
# (`Core.Compiler.Timings`, the mechanism of SnoopCompile's `@snoopi_deep`), native code
# generation per compiled signature with `jl_dump_compiles`. Each is summed by owner:
# this package, ReactiveKernels, and the rest, and for the last two by whether the
# signature names a type of this package. The timers slow the run down and overlap where
# code generation infers a callee, so read the shares of each column; the plain time of
# a first use is `startup_native.jl`'s and `emit_jax.jl`'s.
#
# Packages named after the receipt are loaded after this package and before the first use.
# A package that adds methods can make compiled code of the package image invalid, and
# the session then compiles that code again. The driver counts the method instances that
# loading them made invalid, by owner, names the methods that did it, and lists the
# methods of this package and of ReactiveKernels that made the matched call themselves
# (their callers are dropped with them).
const CASE = ARGS[1]
const RECEIPT = length(ARGS) > 1 ? ARGS[2] : ""
const LOADED_AFTER = ARGS[3:end]

using LinearAlgebra
import ReactiveKernelMethods as RKM
if CASE in ("jax_nuts", "warmup_text")
    import ReactiveKernelsJAX
end

function jax_nuts()
    target = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding((q, c) -> error("supply a model target")),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=target, rule=:blackjax, metric=:diagonal,
        float_type=Float64, randomness=RKM.nuts_randomness(:native), record_leaves=false)
    length(RKM.jax_nuts_source(method))
end

destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(x) = nothing
function gaussian!(g, q, control)
    g .= .-q
    -dot(q, q) / 2
end
# `nuts` compiles the function into the transition, as `transition!` did with a function
# up to 0.1.95; after 0.1.95 that takes `specialize_julia_oracle`. `nuts_default` hands the
# function over as it is, which `transition!` binds after 0.1.95.
nuts_default() = nuts(true)
function nuts(default::Bool=false)
    d = 50
    binding = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding((q, c) -> (-dot(q, q) / 2, -q)),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=binding, rule=:dynamichmc)
    q = collect(range(-0.4, 0.3; length=d))
    prototypes = RKM.reactive_nuts_prototypes(method; key=UInt64(97), position=q, control=0.0,
        step_size=0.25, inverse_mass=ones(d), max_depth=10, logdensity=-dot(q, q) / 2, gradient=-q)
    inputs = RKM.nuts_inputs(method)
    outputs = (:position, :logdensity, :gradient, :n_states, :diverged)
    program = RKM.resolve_method(method; valid=inputs, outputs)
    ws = RKM.prepare_julia(program, prototypes; gradient=:eval)
    target = default || !isdefined(RKM, :specialize_julia_oracle) ? gaussian! : RKM.specialize_julia_oracle(gaussian!)
    RKM.transition!(ws, map(n -> destination(prototypes[n]), outputs), target;
        inputs=map(n -> prototypes[n], inputs))[4]
end

function warmup_text()
    target = RKM.BlackBoxKernel(:value_and_gradient; native=RKM.NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)))
    proto = RKM.warmuphmc_prototype(Float64, 100; n_draws=1000, segment_evaluations=256, segment_length=64,
        max_tree_depth=8)
    method = RKM.warmuphmc_method(; value_and_gradient=target, prototype=proto)
    length(RKM.jax_source(method, RKM.warmuphmc_carried(method)))
end

selftest() = sum(sort!(collect(Iterators.map(x -> x^2 + 1 // 3, 1:10))))

const CASES = (; jax_nuts, nuts, nuts_default, warmup_text, selftest)

root_name(m::Module) = string(nameof(Base.moduleroot(m)))
function owner(mi)
    def = mi.def
    root_name(def isa Method ? def.module : def)
end
function kind(owner_name, signature)
    owner_name == "ReactiveKernelMethods" && return "ReactiveKernelMethods"
    ours = occursin("ReactiveKernelMethods", signature)
    owner_name == "ReactiveKernels" && return ours ? "ReactiveKernels, for a type of this package" : "ReactiveKernels"
    ours ? "other packages and Base, for a type of this package" :
        occursin("ReactiveKernels", signature) ? "other packages and Base, for a type of ReactiveKernels" :
        "other packages and Base"
end

# Exclusive inference time of every frame below the root.
function inference!(totals, counts, node, isroot)
    if !isroot
        mi = node.mi_info.mi
        k = kind(owner(mi), string(mi.specTypes))
        totals[k] = get(totals, k, 0.0) + node.time / 1e9
        counts[k] = get(counts, k, 0) + 1
    end
    foreach(child -> inference!(totals, counts, child, false), node.children)
end

# The owner of a compiled signature, read from its text: `Tuple{typeof(Package.f), ...}`,
# `Tuple{Package.var"#closure", ...}` or `Tuple{Type{Package.T}, ...}`.
function signature_owner(signature)
    m = match(r"^Tuple\{(?:typeof\(|Type\{)?([A-Za-z_][A-Za-z_0-9]*)\.", signature)
    m === nothing ? "Base" : String(m.captures[1])
end

function trace(f)
    path = tempname()
    io = open(path, "w")
    ccall(:jl_dump_compiles, Cvoid, (Ptr{Cvoid},), io.handle)
    Core.Compiler.Timings.reset_timings()
    Core.Compiler.__set_measure_typeinf(true)
    started = time_ns()
    result = try
        Base.invokelatest(f)
    finally
        Core.Compiler.__set_measure_typeinf(false)
        Core.Compiler.Timings.close_current_timer()
        ccall(:jl_dump_compiles, Cvoid, (Ptr{Cvoid},), C_NULL)
        close(io)
    end
    seconds = (time_ns() - started) / 1e9
    inferred, frames = Dict{String,Float64}(), Dict{String,Int}()
    inference!(inferred, frames, Core.Compiler.Timings._timings[1], true)
    generated, signatures = Dict{String,Float64}(), Dict{String,Int}()
    for line in eachline(path)
        parts = split(line, '\t'; limit=2)
        length(parts) == 2 || continue
        signature = strip(parts[2], '"')
        k = kind(signature_owner(signature), signature)
        generated[k] = get(generated, k, 0.0) + parse(Float64, parts[1]) / 1e9
        signatures[k] = get(signatures, k, 0) + 1
    end
    rm(path)
    (; result, seconds, inferred, frames, generated, signatures)
end

# The compiler's record of what a package load made invalid: method instances, and the
# added methods that caused it (each followed by the text "jl_method_table_insert").
function load_after(names)
    record = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    try
        foreach(name -> Base.require(Main, Symbol(name)), names)
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    instances = unique!(Core.MethodInstance[x for x in record if x isa Core.MethodInstance])
    counts = Dict{String,Int}()
    for mi in instances
        k = kind(owner(mi), string(mi.specTypes))
        counts[k] = get(counts, k, 0) + 1
    end
    causes = Dict{String,Int}()
    for (i, x) in enumerate(record)
        x isa Method && i < length(record) && record[i + 1] == "jl_method_table_insert" || continue
        text = string(x.module, ": ", first(string(x.sig), 150))
        causes[text] = get(causes, text, 0) + 1
    end
    # The record counts a chain of callers from 0 where the call matched no method fully
    # (the chain ends with the call's signature) and from 1 where it matched a method
    # that the new one replaces. The first of a chain made the call.
    direct = Dict{String,Int}()
    from_zero = false
    for i in 1:length(record)-1
        mi, depth = record[i], record[i + 1]
        if mi isa Core.MethodInstance && depth isa Integer
            depth == 0 && (from_zero = true)
            depth == (from_zero ? 0 : 1) && mi.def isa Method || continue
            owner(mi) in ("ReactiveKernelMethods", "ReactiveKernels") || continue
            text = string(owner(mi), '\t', mi.def.name, " (", basename(string(mi.def.file)), ":", mi.def.line, ")")
            direct[text] = get(direct, text, 0) + 1
        elseif !(mi isa Integer)
            from_zero = false
        end
    end
    (; counts, causes, direct, instances=length(instances))
end

if !isempty(LOADED_AFTER)
    made_invalid = load_after(LOADED_AFTER)
    println("INVALID ", CASE, " after loading ", join(LOADED_AFTER, ", "), ": ", made_invalid.instances,
        " method instances")
    foreach(k -> println("INVALID ", CASE, " owner\t", k, '\t', made_invalid.counts[k]),
        sort!(collect(keys(made_invalid.counts))))
    foreach(c -> println("INVALID ", CASE, " by\t", c), sort!(collect(keys(made_invalid.causes))))
    foreach(c -> println("INVALID ", CASE, " direct\t", c, '\t', made_invalid.direct[c]),
        sort!(collect(keys(made_invalid.direct))))
end

t = trace(CASES[Symbol(CASE)])
kinds = sort!(collect(union(keys(t.inferred), keys(t.generated))))
rows = ["case\towner\tinference_seconds\tframes\tcodegen_seconds\tsignatures"]
for k in kinds
    push!(rows, join((CASE, k, round(get(t.inferred, k, 0.0); digits=3), get(t.frames, k, 0),
        round(get(t.generated, k, 0.0); digits=3), get(t.signatures, k, 0)), '\t'))
end
inference, codegen = sum(values(t.inferred); init=0.0), sum(values(t.generated); init=0.0)
push!(rows, join((CASE, "all", round(inference; digits=3), sum(values(t.frames); init=0),
    round(codegen; digits=3), sum(values(t.signatures); init=0)), '\t'))
# The two timers overlap where code generation infers a callee, so they are not summed.
push!(rows, join((CASE, "wall time of the first use, with the timers on", round(t.seconds; digits=3), 0, 0.0, 0), '\t'))
foreach(println, rows)
println("TRACE ", CASE, " seconds=", round(t.seconds; digits=3), " result=", t.result, " load=", Sys.loadavg())
isempty(RECEIPT) || write(RECEIPT, join(rows, '\n') * "\n")
