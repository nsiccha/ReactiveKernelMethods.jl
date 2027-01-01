module TestJAXDeclaredData

# What a JAX module computes when some of a method's entry inputs are declared
# data (`jax_source(...; data)`), held against the interpreter: `run_resolved`
# is what a method means, and a module of it returns the same values.
#
# The cases are written against what `jax_source` gives. Each module is run
# and its results are compared; no function of the printer is named. They are
# meant to outlive the JAX printer that this package has today: whatever
# writes the module is held to them.

using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel
import ReactiveKernelMethods as R

@kernel twice(x) = begin
    y = 2 .* x
end
# A kernel with a specification, which a module can give declared data as
# prepared data.
const double = PureKernel(twice; have=(:x,), want=:y, types=(x=Vector{Float64},))

method(names, inputs, outputs, steps...) = R.ResolvedMethod(
    MethodGraph(Quantity[Quantity(n) for n in names]), inputs, outputs, R.ResolvedSequence(steps...))
doubled(result, read) = R.ResolvedCall((result,), double, (read,))
copied(destination, source) = R.ResolvedPublish((destination,), (source,))

# The values of a case as Python writes them.
python(x::Bool) = x ? "True" : "False"
python(x::Float64) = repr(x)
python(x::Symbol) = repr(String(x))
python(x::AbstractVector) = "[" * join(map(python, x), ", ") * "]"
python(x::Tuple) = "(" * join(map(python, x), ", ") * (length(x) == 1 ? ",)" : ")")

fresh(x) = x isa AbstractArray ? copy(x) : x

# A field `x` of a state is an entry input: at entry it holds what the caller
# gave. A method may set it to another entry input, `start`, which the caller
# declares data. Up to 0.1.95 a module took `x` for `start` wherever a kernel
# read it, also before the method had set it and where the assignment stood in
# an arm that the call did not take.
@testset "a JAX module reads an entry input as the method does, beside declared data" begin
    x, start = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
    in_a_branch = method((:reset, :x, :start, :y), (:reset, :x, :start), (:x, :y),
        R.ResolvedIf(:reset, R.ResolvedSequence(copied(:x, :start)), R.ResolvedSequence(), (:x,)),
        doubled(:y, :x))
    # Each case: the method, its entry values in the order of its inputs, and
    # what it returns.
    cases = (;
        # The field is read, and then set to the start.
        read_then_reset = (method((:x, :start, :y), (:x, :start), (:x, :y),
            doubled(:y, :x), copied(:x, :start)), (x, start), (start, 2 .* x)),
        # The assignment stands in an arm of a branch, and the read follows the branch.
        reset_not_taken = (in_a_branch, (false, x, start), (x, 2 .* x)),
        reset_taken = (in_a_branch, (true, x, start), (start, 2 .* start)),
        # A copy of the field is read, and the field is set after the copy was made.
        copy_then_reset = (method((:x, :start, :held, :y), (:x, :start), (:x, :y),
            copied(:held, :x), doubled(:y, :held), copied(:x, :start)), (x, start), (start, 2 .* x)),
        # Set first and read after: here the read is of the start.
        reset_then_read = (method((:x, :start, :y), (:x, :start), (:x, :y),
            copied(:x, :start), doubled(:y, :x)), (x, start), (start, 2 .* start)),
    )
    declared = (:start,)
    mktempdir() do dir
        lines = String[]
        for (name, (m, entry, expected)) in pairs(cases)
            result = run_resolved(m, map(fresh, entry)...)
            @test result == expected
            write(joinpath(dir, "$name.py"), jax_source(m; data=declared))
            given = Tuple(v for (n, v) in zip(m.inputs, entry) if !(n in declared))
            fixed = Tuple(v for (n, v) in zip(m.inputs, entry) if n in declared)
            push!(lines, python((name, Tuple(n for n in m.inputs if !(n in declared)), declared, m.outputs,
                given, fixed, result)))
        end
        # The module's name, its `INPUTS`, `DATA` and `OUTPUTS`, the values of
        # the first two, and the interpreter's result.
        write(joinpath(dir, "cases.py"), "CASES = [\n" * join(("    " * line * "," for line in lines), "\n") * "\n]\n")
        jax_python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(jax_python)
            @test_skip "set RK_JAX_PYTHON to run the modules"
        else
            script = joinpath(@__DIR__, "jax_declared_data.py")
            @test success(pipeline(`$jax_python $script $dir`; stdout, stderr))
        end
    end
end

end
