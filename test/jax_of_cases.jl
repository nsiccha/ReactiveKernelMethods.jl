# Runs the JAX that is generated for some methods, on the CPU, and compares it with values that the caller wrote down:
# `test_jax(name => (method, outputs), ...)`, where `outputs` is the tuple of them. test/update_syntax.py reads what is written
# here. A file that includes this one skips its JAX part without `RK_JAX_PYTHON`.
module JAXOfCases

using Test, ReactiveKernelMethods, ReactiveKernelsJAX

python(x::Bool) = x ? "True" : "False"
python(x::Integer) = "np.int64($x)"
python(x::AbstractFloat) = "np.float64($(repr(Float64(x))))"
# An array without an entry keeps its axes, as the matrix with no row and three columns.
python(x::AbstractArray) = isempty(x) ? "np.zeros($(size(x)), np.$(numpy_type(eltype(x))))" :
    "np.array([$(join(map(python, ndims(x) == 1 ? x : eachslice(x; dims=1)), ","))])"
numpy_type(::Type{Bool}) = "bool_"
numpy_type(::Type{<:Integer}) = "int64"
numpy_type(::Type{<:AbstractFloat}) = "float64"
python(x::Union{Tuple,NamedTuple}) = "($(join(map(python, Tuple(x)), ","))$(isempty(x) ? "" : ","))"
python(::Nothing) = "None"
# The generated module takes a named tuple as its values, and returns one as a dictionary.
output(x) = python(x)
output(x::Tuple) = "($(join(map(output, x), ","))$(isempty(x) ? "" : ","))"
output(x::NamedTuple) = "{$(join(("\"$k\": $(output(v))" for (k, v) in pairs(x)), ", "))}"

function test_jax(cases...)
    command = get(ENV, "RK_JAX_PYTHON", "")
    isempty(command) && return @test_skip "set RK_JAX_PYTHON to run these methods under JAX"
    mktempdir() do dir
        open(joinpath(dir, "cases.py"), "w") do io
            println(io, "import numpy as np\nCASES = (")
            for (name, (s, expected)) in cases
                write(joinpath(dir, "case_$name.py"), Base.invokelatest(jax_source, s))
                println(io, "    (\"$name\", ", python(s.inputs), ", ", output(expected), ", ()),")
            end
            println(io, ")")
        end
        @test success(pipeline(`$command $(joinpath(@__DIR__, "update_syntax.py")) $dir`; stdout, stderr))
    end
end

end
