# Emit, without timing anything, every source this comparison reads or runs:
# the JAX module of each case from RKM's emitter and from ReactiveKernels
# (through `resolved_kernel`), the native Julia each route generates, and the
# entry values with the reference interpreter's results.
#
#   julia --project=<env> benchmark/single_route/emit.jl <output directory> [dimensions...]
include(joinpath(@__DIR__, "cases.jl"))
import ReactiveKernelsJAX

# Run one emission into `out`. A failure is printed in full and recorded, so
# one refused source does not hide the others.
struct Emission
    out::String
    failed::Vector{String}
end
function attempt(f, e::Emission, label)
    try
        seconds = @elapsed value = f()
        @printf("ok     %-34s %6.1f s\n", label, seconds)
        flush(stdout)
        value
    catch err
        push!(e.failed, label)
        println("FAILED ", label, "\n", first(sprint(showerror, err, catch_backtrace()), 6000))
        flush(stdout)
        nothing
    end
end
emit(f, e::Emission, file) = attempt(() -> (write(joinpath(e.out, file), f()); nothing), e, file)

# --- Python literals with exact bits ----------------------------------------
hexbytes(x) = bytes2hex(reinterpret(UInt8, vec(collect(x))))
pyshape(dims) = "(" * join(dims, ", ") * (length(dims) == 1 ? ",)" : ")")
pyvalue(x::Bool) = x ? "np.bool_(True)" : "np.bool_(False)"
pyvalue(x::Integer) = "np.int64($x)"
pyvalue(x::Float64) = "np.frombuffer(bytes.fromhex('$(hexbytes([x]))'), dtype='<f8')[0]"
pyvalue(x::AbstractArray{Float64}) =
    "np.frombuffer(bytes.fromhex('$(hexbytes(x))'), dtype='<f8').reshape($(pyshape(size(x))), order='F')"
pyvalue(x::AbstractArray{Bool}) =
    "np.array([$(join(Int.(vec(x)), ","))], dtype=bool).reshape($(pyshape(size(x))), order='F')"
pyvalue(x::AbstractArray{<:Integer}) =
    "np.array([$(join(vec(x), ","))], dtype=np.int64).reshape($(pyshape(size(x))), order='F')"
pyvalue(x::Tuple) = "(" * join(map(pyvalue, x), ", ") * (length(x) == 1 ? ",)" : ")")
# A record goes to a ReactiveKernels module as a tuple in field order.
pyvalue(x::NamedTuple) = pyvalue(Tuple(x))
pynames(names) = "(" * join(("'$n'" for n in names), ", ") * (length(names) == 1 ? ",)" : ")")

# The entry values of `seeds` and the reference interpreter's results for them.
# `static` names the integer inputs a caller fixes for a run, as `bind_nuts` does.
function case_data(case; seeds=1:3, static=())
    io = IOBuffer()
    println(io, "import numpy as np\n\nINPUTS = ", pynames(case.program.inputs), "\nOUTPUTS = ", pynames(case.names),
        "\nSTATIC = ", pynames(static), "\nCASES = [")
    for seed in seeds
        args = case.entry(seed)
        println(io, "    {'inputs': ", pyvalue(args), ",\n     'expected': ",
            pyvalue(ordered(run_resolved(case.program, args...))), "},")
    end
    println(io, "]")
    String(take!(io))
end

function emit_case(e, case, rkm_jax)
    name = case.name
    emit(rkm_jax, e, "$(name)_rkm.py")
    spec = attempt(() -> single_kernel(case), e, "$name resolved_kernel")
    spec === nothing && return
    emit(() -> string(RK.jax_source(spec; want=:result)), e, "$(name)_single.py")
    # The same module with its runtime checks as `checkify` errors (`jax_checks.py` times both).
    emit(() -> string(RK.jax_source(spec; want=:result, runtime_checks=:checkify)), e, "$(name)_single_checkify.py")
    # The native Julia of each route, to read.
    emit(() -> string(julia_expr(prepare_julia(case.program, case.prototypes))), e, "$(name)_rkm.jl.txt")
    emit(() -> string(RK.code_expr(RK.prepare(spec; want=:result))), e, "$(name)_single.jl.txt")
end

# One leapfrog step per call (`nuts_advance_kernel`), with a diagonal and with a
# low-rank metric. The single-route form is the public kernel. The package's
# own JAX route calls that kernel from a method, as below (`test/nuts_advance.jl`
# does the same): RKM's emitter writes the caller and takes the kernel as its
# one child. RKM's emitter cannot write the step itself, because the step reads
# its variates through kernels whose input is a tuple.
const METRICS = (diagonal=(), lowrank=(:metric_directions, :metric_variances))

function advance_values(seed, d, metric; max_depth=10, transitions=4)
    rng = Xoshiro(seed)
    position, control = randn(rng, d), 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    variates = (randn(rng, d, transitions), rand(rng, Bool, max_depth, transitions),
        rand(rng, (1 << max_depth) - 1, transitions), rand(rng, max_depth, transitions))
    a = (; variates, position, logdensity, gradient, step_size=0.05, inverse_mass=0.5 .+ rand(rng, d), control,
       max_depth, divergence_threshold=1000.0)
    metric === :diagonal && return a
    rank = min(d, 5)
    (; a..., metric_directions=Matrix(qr(randn(rng, d, rank)).Q)[:, 1:rank], metric_variances=0.5 .+ rand(rng, rank))
end

@kernel advance_chain(tree0, position0, logdensity0, gradient0) = begin
    tree = tree0
    position = position0
    logdensity = logdensity0
    gradient = gradient0
end
for (metric, extra) in pairs(METRICS)
    @eval @kernel $(Symbol(:advance_, metric, :!))(s; variates, column, step_size, inverse_mass, $(extra...),
            control, max_depth, divergence_threshold) = begin
        result = advance(s.tree, variates, column, s.position, s.logdensity, s.gradient, step_size,
            inverse_mass, $(extra...), control, max_depth, divergence_threshold)
        s.tree = result[1]
        s.position = result[2]
        s.logdensity = result[3]
        s.gradient = result[4]
        done = result[5]
        n_states = result[6]
        depth = result[7]
        diverged = result[8]
        acceptance_rate = result[9]
        return done, n_states, depth, diverged, acceptance_rate
    end
end
advance_update(metric) = getfield(@__MODULE__, Symbol(:advance_, metric, :!))

# The caller's entry values for the kernel's: the state under its entry names.
caller_inputs(a, extra) = (; tree0=a.tree, position0=a.position, logdensity0=a.logdensity, gradient0=a.gradient,
    a.variates, column=a.transition, a.step_size, a.inverse_mass, NamedTuple{extra}(a)..., a.control, a.max_depth,
    a.divergence_threshold)
function advance_caller(kernel, a, extra, metric)
    result = invoke_kernel(kernel, map(n -> a[n], kernel.have)...)
    compile_state_transition(advance_chain, advance_update(metric), caller_inputs(a, extra);
        bindings=(; advance=kernel), hints=(; result), outputs=keys(result))
end

function emit_advance(e, dimensions, metric)
    extra = METRICS[metric]
    # A fresh tree with the entry values of `seed`.
    start(seed, d) = (a = advance_values(seed, d, metric);
        (; a..., tree=nuts_advance_state(a.position, a.max_depth; rule=:dynamichmc, metric), transition=1))
    kernel = attempt(e, "advance kernel, $metric") do
        nuts_advance_kernel(; value_and_gradient=TARGET, rule=:dynamichmc, metric,
            advance_values(0, first(dimensions), metric)...)
    end
    kernel === nothing && return
    emit(() -> string(RK.jax_source(kernel.spec; want=:result)), e, "advance_$(metric)_single.py")
    caller = attempt(() -> advance_caller(kernel, start(0, first(dimensions)), extra, metric), e,
        "advance caller, $metric")
    caller === nothing || emit(() -> jax_source(caller; data=(:max_depth,)), e, "advance_$(metric)_rkm.py")
    # Entry values at each dimension: a fresh tree, in the kernel's order and
    # under the caller's names.
    for d in dimensions
        a = start(1, d)
        called = caller_inputs(a, extra)
        emit(e, "advance_$(metric)_data_$d.py") do
            "import numpy as np\n\nENTRY = " * pynames(kernel.have) * "\nENTRY_VALUES = " *
                pyvalue(map(n -> a[n], kernel.have)) * "\nCALLER = " * pynames(keys(called)) *
                "\nCALLER_VALUES = " * pyvalue(Tuple(called)) * "\nTREE = " * pynames(keys(a.tree)) * "\n"
        end
    end
end

# `seeds` are the entry values written per case and dimension; a run of N chains reads the first N.
function main(out, dimensions; advance=(dimensions..., 2075), seeds=1:3)
    mkpath(out)
    e = Emission(out, String[])
    d = first(dimensions)
    let (case, sampler) = hmc_case(d)
        emit_case(e, case, () -> jax_source(sampler))
    end
    let (case, method) = nuts_case(d)
        emit_case(e, case, rkm_jax_nuts)
        # The portable entry: the caller's nine arguments, workspaces made inside.
        entry = attempt(() -> nuts_transition_kernel(method; nuts_entry(0, d, 6)...), e, "nuts entry kernel")
        entry === nothing || emit(() -> string(RK.jax_source(entry.spec; want=:result)), e, "nuts_entry_single.py")
    end
    for d in dimensions
        emit(() -> case_data(first(hmc_case(d)); seeds), e, "hmc_data_$d.py")
        emit(() -> case_data(first(nuts_case(d)); seeds, static=(:max_depth,)), e, "nuts_data_$d.py")
    end
    foreach(metric -> emit_advance(e, advance, metric), keys(METRICS))
    isempty(e.failed) || println("failed: ", join(e.failed, ", "))
    e.failed
end

abspath(PROGRAM_FILE) == @__FILE__() &&
    (isempty(main(abspath(ARGS[1]), length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [10, 100])) || exit(1))
