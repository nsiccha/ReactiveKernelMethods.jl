# Targets and helpers that test/lbfgs_method.jl, test/pathfinder_method.jl and test/pathfinder_start.jl share. Each
# includes this file into its own module; it is no test file of its own.
using ReactiveKernelsCpp   # `holds_forms` asks for C++ text
import ReactiveKernelsJAX

# ℓ(θ) = -(θ - m)ᵀP(θ - m) / 2 for control = [P m].
function gaussian(x, control)
    n = length(x)
    residual = x .- view(control, :, n + 1)
    gradient = -(view(control, :, 1:n) * residual)
    dot(residual, gradient) / 2, gradient
end
model(P, m) = hcat(P, m)
spherical(v, m) = model(Matrix(I / v, length(m), length(m)), m)

# The precision of a Gaussian with standard deviations from 0.5 to 2 and the correlations 0.5^|i - j|.
function correlated(n)
    scales = [2.0^(2 * (i - 1) / (n - 1) - 1) for i in 1:n]
    correlation = [0.5^abs(i - j) for i in 1:n, j in 1:n]
    Symmetric(inv(Diagonal(scales) * correlation * Diagonal(scales)))
end

# ℓ(θ) = -θᵀPθ / 2 as a kernel, for the forms that print the target with the method.
@kernel quadratic(x, control) = begin
    value = -dot(x, control * x) / 2
    score = .-(control * x)
    return value, score
end

# The same, finite only where θ₁ > -1. A start drawn from [-2, 2] is drawn again for one stream in four.
@kernel cut_quadratic(x, control) = begin
    inside = -dot(x, control * x) / 2
    value = ifelse(x[1] > -1, inside, oftype(inside, -Inf))
    score = .-(control * x)
    return value, score
end

# What a start that is drawn must be: the `n` uniform numbers of the stream from `counter` on, on [-radius, radius].
uniform_start(key, counter; radius=2.0, n=N) =
    radius .* (2 .* ReactiveKernels.random_uniforms(key, counter, n) .- 1)

# The constructors on a target, which they take in the keyword `value_and_gradient`.
lbfgs(target; settings...) = lbfgs_method(; value_and_gradient=target, settings...)
finite_start(target; settings...) = finite_start_method(; value_and_gradient=target, settings...)
pathfinder(target; settings...) = pathfinder_method(; value_and_gradient=target, settings...)
chain_start(target; settings...) = pathfinder_start_method(; value_and_gradient=target, settings...)

# A result whose arrays stay when the prepared method runs again.
kept(result) = map(x -> x isa AbstractArray ? copy(x) : x, result)
# The interpreter and compiled Julia, each as a function of the inputs of a call.
ways(method, prepared=prepare_julia(method)) =
    (kwargs -> kept(run!(method; kwargs...)), kwargs -> kept(transition!(prepared; kwargs...)))

# The static schedule, the JAX module and the C++ source and header of a method: the program that was built is
# checked, the method resolves again without a cache flag and with no scratch quantity named, and each front end
# emits the method under its name.
function holds_forms(name, method)
    @test check_program(method) === method
    @test resolve_method(method.method; valid=keys(method.inputs), outputs=method.outputs) isa
        ReactiveKernelMethods.ResolvedMethod
    @test occursin("def transition", jax_source(method))
    @test occursin(String(name), cpp_source(method; name))
    @test occursin(String(name), cpp_header(method; name))
end

# A value of a call as Python source: a number of NumPy's own type, an array in rows, and a stream, an entry or
# a result as a dictionary by name. An entry also holds the storage that the method declares, under names that
# are no Python identifiers, so every name is a string.
python_number(x::Bool) = x ? "True" : "False"
python_number(x::Integer) = string(x)
python_number(x::AbstractFloat) =
    isfinite(x) ? repr(Float64(x)) : "float('$(isnan(x) ? "nan" : x > 0 ? "inf" : "-inf")')"
python_type(::Type{Bool}) = "np.bool_"
python_type(::Type{<:Integer}) = "np.int64"
python_type(::Type{Float32}) = "np.float32"
python_type(::Type{Float64}) = "np.float64"
python(x::Number) = python_type(typeof(x)) * "(" * python_number(x) * ")"
python(x::AbstractArray{T}) where {T} = "np.array([" *
    join(python_number.(vec(permutedims(x, ndims(x):-1:1))), ", ") * "], dtype=$(python_type(T))).reshape($(size(x)))"
python(x::Tuple) = "(" * join((python(v) * "," for v in x), " ") * ")"
python(x::NamedTuple) = "{" * join(("\"$k\": $(python(v))" for (k, v) in pairs(x)), ", ") * "}"

# A case of a JAX module: the method, the inputs of one call and what Julia returned for them. A tuple of calls with
# the tuple of their results is one map with a lane for each.
jax_case(method, inputs, result=run!(method; inputs...)) = (method, inputs, kept(result))
# Writes the module and the line of a case, and says whether both could be made. A module that cannot be emitted is
# logged and fails by itself, so the cases beside it run. The module of several lanes is written with
# `runtime_checks = :checkify`, as the README says of a module that is mapped over chains: a failed check is then
# a value of the lane that ran it. With the default, a check calls the host for every lane that JAX computes.
function wrote_jax_case(io, dir, name, make)
    line = try
        method, inputs, expected = make()
        runtime_checks = inputs isa Tuple ? :checkify : :raise
        write(joinpath(dir, name * ".py"), jax_source(method; runtime_checks))
        entry(call) = merge(method.inputs, call)
        python(inputs isa Tuple ? map(entry, inputs) : entry(inputs)) * ", " * python(expected)
    catch err
        @error "the JAX case $name was not made" exception = (err, catch_backtrace())
        return false
    end
    println(io, "    (", repr(name), ", ", line, "),")
    true
end
# A text that is a `String` says nothing of its values. Each JAX module runs in one Python process and is held to
# what Julia returns for the same inputs, floats within the tolerance of `test/optimization_jax.py` and everything
# else exactly. `cases` are pairs of a module's name and a function that makes its case (`jax_case`), which is
# called only where `RK_JAX_PYTHON` names a Python.
function holds_jax_values(cases...)
    python_command = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python_command)
        @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    else
        mktempdir() do dir
            open(joinpath(dir, "optimization_cases.py"), "w") do io
                println(io, "import numpy as np\nCASES = [")
                for (name, make) in cases
                    @test wrote_jax_case(io, dir, name, make)
                end
                println(io, "]")
            end
            script = joinpath(@__DIR__, "optimization_jax.py")
            @test success(pipeline(`$python_command $script $dir`; stdout, stderr))
        end
    end
end

const N = 5
const START = [3.0, -1.0, 0.5, 2.0, -4.0]
const MODE = [1.0, 2.0, -3.0, 0.25, 0.0]
