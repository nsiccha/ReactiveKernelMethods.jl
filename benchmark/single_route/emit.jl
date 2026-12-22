# Emit, without timing anything, every source this comparison reads or runs:
# the JAX module of each case from RKM's emitter and from ReactiveKernels
# (through `resolved_kernel`), the native Julia each route generates, and the
# entry values with the reference interpreter's results.
#
#   julia --project=<env> benchmark/single_route/emit.jl <output directory> [dimensions...]
include(joinpath(@__DIR__, "cases.jl"))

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
    # The native Julia of each route, to read.
    emit(() -> string(julia_expr(prepare_julia(case.program, case.prototypes))), e, "$(name)_rkm.jl.txt")
    emit(() -> string(RK.code_expr(RK.prepare(spec; want=:result))), e, "$(name)_single.jl.txt")
end

# One leapfrog step per call (`nuts_advance_kernel`). The single-route form is
# the public kernel. RKM's emitter takes the same step as a method, with every
# workspace an entry value.
function advance_values(seed, d; max_depth=10, transitions=4)
    rng = Xoshiro(seed)
    position, control = randn(rng, d), 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    variates = (randn(rng, d, transitions), rand(rng, Bool, max_depth, transitions),
        rand(rng, (1 << max_depth) - 1, transitions), rand(rng, max_depth, transitions))
    (; variates, position, logdensity, gradient, step_size=0.05, inverse_mass=0.5 .+ rand(rng, d), control,
       max_depth, divergence_threshold=1000.0)
end

function emit_advance(e, dimensions)
    a = advance_values(0, first(dimensions))
    kernel = attempt(e, "advance kernel") do
        nuts_advance_kernel(; value_and_gradient=TARGET, rule=:dynamichmc, metric=:diagonal, a...)
    end
    kernel === nothing || emit(() -> string(RK.jax_source(kernel.spec; want=:result)), e, "advance_single.py")
    method = nuts_advance_method(; value_and_gradient=TARGET, rule=:dynamichmc, metric=:diagonal)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs=nuts_advance_outputs(method))
    emit(e, "advance_rkm.py") do
        jax_source(program; float_type=Float64, prototypes=nuts_advance_prototypes(method; a...))
    end
    # Entry values at each dimension: a fresh tree, then the kernel's arguments
    # in its own order. The method's inputs are its prototypes, which hold the
    # same fresh tree with one entry value per field.
    have = kernel === nothing ? () : kernel.have
    for d in dimensions
        a = advance_values(1, d)
        tree = nuts_advance_state(a.position, a.max_depth; rule=:dynamichmc)
        entry = (; tree, a..., transition=1)
        prototypes = nuts_advance_prototypes(method; a...)
        emit(e, "advance_data_$d.py") do
            "import numpy as np\n\nENTRY = " * pynames(have) * "\nENTRY_VALUES = " *
                pyvalue(map(n -> entry[n], have)) * "\nMETHOD_INPUTS = " * pynames(program.inputs) *
                "\nMETHOD_VALUES = " * pyvalue(map(n -> prototypes[n], program.inputs)) *
                "\nMETHOD_OUTPUTS = " * pynames(program.outputs) * "\nTREE = " * pynames(keys(tree)) * "\n"
        end
    end
end

function main(out, dimensions; advance=(dimensions..., 2075))
    mkpath(out)
    e = Emission(out, String[])
    d = first(dimensions)
    let (case, sampler) = hmc_case(d)
        emit_case(e, case, () -> jax_source(sampler))
    end
    let (case, method) = nuts_case(d)
        emit_case(e, case, () -> jax_source(case.program; float_type=Float64, prototypes=case.prototypes))
        # The portable entry: the caller's nine arguments, workspaces made inside.
        entry = attempt(() -> nuts_transition_kernel(method; nuts_entry(0, d, 6)...), e, "nuts entry kernel")
        entry === nothing || emit(() -> string(RK.jax_source(entry.spec; want=:result)), e, "nuts_entry_single.py")
    end
    for d in dimensions
        emit(() -> case_data(first(hmc_case(d))), e, "hmc_data_$d.py")
        emit(() -> case_data(first(nuts_case(d)); static=(:max_depth,)), e, "nuts_data_$d.py")
    end
    emit_advance(e, advance)
    isempty(e.failed) || println("failed: ", join(e.failed, ", "))
    e.failed
end

abspath(PROGRAM_FILE) == @__FILE__() &&
    (isempty(main(abspath(ARGS[1]), length(ARGS) > 1 ? parse.(Int, ARGS[2:end]) : [10, 100])) || exit(1))
