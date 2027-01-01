module ResolvedFrontEndTests

# Ordinary Julia in updates on the converter's route. Each construct that the
# front end takes since 0.1.92 is here once as ReactiveKernels' structured
# method form (`resolved_procedure`), which the form's interpreter runs against
# the stated value, once printed as JAX from that form (`jax_source(procedure)`,
# executed in one Python process when `RK_JAX_PYTHON` is set), and once as the
# kernel of that form (`resolved_kernel`) printed as C++ text. The C++ text is
# not compiled, and only the cases that say so compile the kernel for native
# Julia (five do). Each case builds and reports alone, so a form that the
# converter or a printer does not take shows under its name.
#
# The kernels are those of update_syntax.jl, with its inputs and values: the
# ones in front_end_fixtures.jl whole, the ones below with fewer methods. That
# file runs them on this package's interpreter, as native Julia and under JAX.
using Test
using ReactiveKernelMethods
using ReactiveKernelsCpp
import ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel, PureKernel, compile_state_transition, resolved_procedure, resolved_kernel
using LinearAlgebra
import ReactiveKernels
using ReactiveKernels: prepare

const Procedures = ReactiveKernels.Procedures
const ProceduresJAX = ReactiveKernelsJAX.ProceduresJAX

# The kernels this file shares with update_syntax.jl.
include("front_end_fixtures.jl")

# ---- reads and writes at a vector of indices ------------------------------
# Each column of a batch goes to the bin it names, and the new column is
# computed from the one it replaces.
@kernel binned(total, bin, value) = begin
    reflect_columns!() = begin
        for k in eachindex(bin)
            total[:, bin[k]] = 2 .* value[:, k] .- total[:, bin[k]]
        end
    end
end

# The lowering names a loop's number of rounds `count`, and `index` its counter where the author has no name for the
# number of the round. The state's inputs of these names are arrays, and no loop mentions them.
@kernel round_names(count, index, x, X, a) = begin
    entries!() = begin
        for k in eachindex(x)
            a += k * x[k]
        end
    end
    columns!() = begin
        for j in axes(X, 2)
            a += j * X[1, j]
        end
    end
    numbered!() = begin
        for (i, v) in enumerate(x)
            a += i * v
        end
    end
    # The author's name may be assigned in a round, and the next round has its own number.
    reassigned!() = begin
        for k in eachindex(x)
            k = 2k
            a += k
        end
    end
end

# ---- the named results of a function, and a kernel that is given one -------
@kernel traced(x, rate, y) = begin
    by_field!() = begin
        r = curve(x, rate)
        y = r.value + 2 * r.slope
    end
    passed_on!() = begin
        y = tangent(x, rate, curve)
    end
    handed_on!() = begin
        y = doubled_tangent(x, rate, curve)
    end
end
# An array that a function gives under one name, held by an equation of the state and taken in an update. A call with one
# result gives it as it is, so nothing may read the first entry of a tuple there.
ReactiveKernels.@kernel twofold(x) = begin
    value = 2 .* x
end
@kernel one_named_result(x) = begin
    r = twice(x)
    held!() = begin
        x = x .+ r.doubled
    end
    taken!() = begin
        s = twice(x)
        x = x .+ s.doubled
    end
end
@kernel recorded(x, rate, y) = begin
    by_name!() = begin
        (; value, slope) = pair(x, rate)
        y = value + 2 * slope
    end
end

# ---- a kernel at every slice of an axis -----------------------------------
@kernel descent(X, w) = begin
    step!(; rate) = begin
        terms = [projection(X[:, j], w) for j in axes(X, 2)]
        values = [t.value for t in terms]
        X = X .- rate .* stack(t.slope for t in terms)
        return values
    end
end

# ---- loops and sums --------------------------------------------------------
@kernel flow(a, go, n) = begin
    skip_in_nest!() = begin
        for i in 1:n, j in 1:3
            go && iseven(i + j) || continue
            a += i * j
        end
    end
    every_and_some!() = begin
        small = true
        large = false
        for i in 1:n
            small &= i < 3
            large |= i > 3
        end
        a += (small ? 1.0 : 0.0) + (large ? 2.0 : 0.0)
    end
end
@kernel summed(total, A, v) = begin
    weigh_columns!() = begin
        total = sum(A[a, k] * v[k] for a in axes(A, 1), k in eachindex(v); init=zero(eltype(v)))
    end
end

# ---- what the build decides ------------------------------------------------
# `fast` is a constant of the build and `part` is `nothing`.
@kernel choices(a, part) = begin
    constant!() = begin
        if fast
            a += 1
        else
            a += sum(part)
        end
    end
    absent!() = begin
        if isnothing(part)
            a += 2
        else
            a += sum(part.values)
        end
    end
end
# The form checks the size comparisons that decided a branch at build time.
@kernel sizes(a, x, mean) = begin
    # A size compared with an integer.
    size!() = begin
        if size(x, 1) > 0
            a += x[1]
        end
        length(x) == 0 && return
        a += 10
    end
    # A size compared with another size.
    longer!() = begin
        if length(x) < length(mean)
            a += mean[1]
        else
            a += x[1]
        end
    end
    layout!() = begin
        if size(x.values, 1) == length(mean)
            a += x.values[1]
        else
            a += x.offset
        end
    end
    identity!() = begin
        if size(x, 2) === length(mean)
            a += 1
        end
        if size(x, 2) !== size(mean, 1)
            a += 10
        end
    end
    # The size of an array that the method gives a new value is not known before
    # it runs: the array it is made from keeps the size of the example.
    written!() = begin
        x = x .+ 1
        if size(x, 1) > 1
            a += x[1]
        end
    end
end
# A field of the record `bucket` that `constants` fixes, the size of another
# field of it, and an equation of the state whose value is `nothing` or a number.
@kernel parts(a, bucket, prior) = begin
    centering = isnothing(prior) ? nothing : prior.shift
    table!() = begin
        if bucket.structured
            a += sum(bucket.loading)
        else
            a += sum(bucket.dense)
        end
    end
    field_size!() = begin
        if size(bucket.loading, 1) > 1
            a += bucket.loading[2]
        end
    end
    equation!() = begin
        if isnothing(centering)
            a += 1
        else
            a += centering
        end
    end
end

# ---- a function of `bindings` that is given a function of `bindings` -------
# `chord` has no equations: it is ordinary Julia, given in `bindings`. Where an
# update gives it `curve`, a function of `bindings`, the build makes the call a
# kernel of one equation whose bindings hold `chord` as it was given and the
# prepared kernel of `curve` (`_kernel_filled_call`, src/kernel_methods.jl).
# Until now a function of `bindings` reached the converter only as an open
# call. `curve(x, rate)` is the record `(; value, slope)` inside the function.
chord(x, rate, curve) = (r = curve(x, rate); r.value + r.slope * (1 - x))
# Two results, which the update takes by position.
chord_and_height(x, rate, curve) = (r = curve(x, rate); (r.value + r.slope * (1 - x), r.value))
# A callable that holds an array, as a derivative kernel of ReactiveKernels
# holds what it prepared. It is no `Function`, as that kernel is none.
struct Weighted
    weights::Vector{Float64}
end
(f::Weighted)(x, rate, curve) = (r = curve(x, rate); f.weights[1] * r.value + f.weights[2] * r.slope * (1 - x))
@kernel chorded(x, rate, y, height) = begin
    one!() = begin
        y = chord(x, rate, curve)
    end
    two!() = begin
        y, height = chord_and_height(x, rate, curve)
    end
    held!() = begin
        y = weighted(x, rate, curve)
    end
    # `shift` is given no function, so it stays the open call it was.
    moved!() = begin
        y = chord(x, rate, curve)
        height = shift(y, rate)
        y = chord(height, rate, curve)
    end
end

# ---- the route --------------------------------------------------------------
# Where the seconds go, summed over the cases and printed at the end.
const SECONDS = Pair{String,Float64}[]
function timed(f, part::String)
    local value
    spent = @elapsed(value = f())
    i = findfirst(s -> first(s) == part, SECONDS)
    i === nothing ? push!(SECONDS, part => spent) : (SECONDS[i] = part => last(SECONDS[i]) + spent)
    value
end

# The entry inputs in the order of the scheduled program, which is the order of
# the form's inputs and of the kernel's.
arguments(s) = Tuple(deepcopy(s.inputs[n]) for n in s.program.inputs)
# One output is returned bare, several under their names.
outcome(result) = result isa NamedTuple ? values(result) : (result,)
function holds(result, expected::Tuple)
    got = outcome(result)
    @test length(got) == length(expected)
    foreach((a, b) -> (@test a ≈ b), got, expected)
end

# The words with which ReactiveKernels' C++ printer refuses a kernel that calls
# a prepared kernel it was handed as a value, which is what a filled call makes.
const NO_CPP_TEXT_YET = "has no C++ translation or captured source yet"

# Collected procedure JAX modules and entry-check modules, all executed in one
# Python process at the end of the file when RK_JAX_PYTHON is set.
const JAX_CASES = Any[]
const JAX_CHECKS = Any[]

python_value(::Nothing; static::Bool=false) = "None"
python_value(x::Bool; static::Bool=false) = static ? (x ? "True" : "False") : (x ? "np.bool_(True)" : "np.bool_(False)")
python_value(x::Integer; static::Bool=false) = static ? string(Int(x)) : "np.int64($(Int(x)))"
python_value(x::AbstractFloat; static::Bool=false) = "np.float64($(repr(Float64(x))))"
python_value(x::AbstractString; static::Bool=false) = repr(String(x))
python_value(x::Symbol; static::Bool=false) = repr(String(x))
python_dtype(::Type{Bool}) = "np.bool_"
python_dtype(::Type{<:Integer}) = "np.int64"
python_dtype(::Type{<:AbstractFloat}) = "np.float64"
function python_array_data(x::AbstractVector)
    "[" * join((x[i] isa Bool ? (x[i] ? "True" : "False") : repr(x[i]) for i in eachindex(x)), ", ") * "]"
end
function python_array_data(x::AbstractMatrix)
    rows = ("[" * join((x[i, j] isa Bool ? (x[i, j] ? "True" : "False") : repr(x[i, j]) for j in axes(x, 2)), ", ") * "]"
        for i in axes(x, 1))
    "[" * join(rows, ", ") * "]"
end
python_value(x::AbstractArray; static::Bool=false) =
    "np.asarray($(python_array_data(x)), dtype=$(python_dtype(eltype(x))))"
function python_value(x::NamedTuple; static::Bool=false)
    "{" * join(("$(repr(String(k))): $(python_value(v))" for (k, v) in pairs(x)), ", ") * "}"
end
function python_value(x::Tuple; static::Bool=false)
    "(" * join((python_value(v) for v in x), ", ") * (length(x) == 1 ? ",)" : ")")
end
function python_arguments(values::Tuple, static_indices::Set{Int})
    items = (python_value(v; static=(i - 1) in static_indices) for (i, v) in enumerate(values))
    "(" * join(items, ", ") * (length(values) == 1 ? ",)" : ")")
end
function static_argnums(p::Procedures.Procedure)
    fixed = Set{Symbol}(ProceduresJAX.jax_static(p))
    Tuple(i - 1 for (i, n) in enumerate(p.inputs) if n in fixed)
end

# With `refused`, the C++ text of the case is expected to be refused with those
# words. The case then fails as soon as the printer gives a text, so the mark
# does not outlive its reason: take `refused` away there, and the text is held
# like every other. `jax_refused` plays the same role for `jax_source(procedure)`.
function on_route(build, name::String, expected::Tuple; native::Bool=false,
        refused::Union{Nothing,String}=nothing, jax_refused::Union{Nothing,String}=nothing)
    @testset "$name" begin
        s = timed(build, "the build")
        given = arguments(s)
        lowered = nothing
        @testset "the form and its interpreter" begin
            lowered = timed(() -> resolved_procedure(s), "the form")
            @test isempty(Procedures.externals(lowered.procedure))
            holds(timed(() -> Procedures.interpret(lowered.procedure, given...), "the form's interpreter"), expected)
        end
        @testset "the form's JAX text" begin
            printed() = string(ReactiveKernels.jax_source(lowered.procedure; name=Symbol(name)))
            if jax_refused === nothing
                text = timed(printed, "the JAX text")
                @test text isa String && occursin("def $name(", text)
                push!(JAX_CASES, (name, text, Tuple(String.(lowered.procedure.output_names)),
                    static_argnums(lowered.procedure), given, expected))
            else
                @test_throws jax_refused timed(printed, "the JAX text")
            end
        end
        @testset "the kernel and its C++ text" begin
            spec = timed(() -> resolved_kernel(s), "the kernel")
            printed() = ReactiveKernels.cpp_source(spec; want=:result, runtime=:portable, name=Symbol(name))
            if refused === nothing
                text = timed(printed, "the C++ text")
                @test text isa String && occursin(name, text)
            else
                @test_throws refused timed(printed, "the C++ text")
            end
        end
        if native
            @testset "the kernel in native Julia" begin
                kernel = timed(() -> prepare(resolved_kernel(s); want=:result), "the kernel in native Julia")
                holds(timed(() -> kernel(given...), "the kernel in native Julia"), expected)
            end
        end
    end
end

owned(state, update, inputs, outputs; kwargs...) = compile_state_transition(state, update, inputs; outputs, kwargs...)

@testset "the front end's constructs as the method form, and as its kernel in C++ text" begin
    X = [1.0 2.0; 3.0 4.0]
    on_route("index_read", (136.0, [1.0 5.0 9.0 13.0; 3.0 7.0 11.0 15.0], 8.0)) do
        owned(restricted, :evaluate!, (; value=0.0, picked=zeros(2, 4), tail=0.0, x=[1.0, 2.0, 3.0, 4.0],
            A=reshape(collect(1.0:16.0), 4, 4), rows=[1, 3]), (:value, :picked, :tail))
    end
    on_route("index_write", ([1.0, 19.5, 3.0, 9.0],)) do
        owned(placed, :place!, (; point=[1.0, 2.0, 3.0, 4.0], entries=[4, 2], values=[10.0, 20.0], shift=[1.0, 0.5]),
            (:point,))
    end
    on_route("rows_write", ([-1.0 -3.0 -5.0 -7.0; 2.0 5.0 8.0 11.0; -2.0 -4.0 -6.0 -8.0],)) do
        owned(grid, :rows!, (; A=reshape(collect(1.0:12.0), 3, 4), picked=[3, 1],
            V=[-2.0 -4.0 -6.0 -8.0; -1.0 -3.0 -5.0 -7.0]), (:A,))
    end
    on_route("columns_write", ([1.0 -4.0 7.0 -1.0; 2.0 -5.0 8.0 -2.0; 3.0 -6.0 9.0 -3.0],)) do
        owned(grid, :columns!, (; A=reshape(collect(1.0:12.0), 3, 4), picked=[4, 2],
            V=[-1.0 -4.0; -2.0 -5.0; -3.0 -6.0]), (:A,))
    end
    # Bin 2 receives 1e16, 1, -1e16 and 1 in the first row: the value is this one only in this order.
    on_route("column_from_itself", ([6.0 2.0 10.0; 10.0 0.0 6.0],)) do
        owned(binned, :reflect_columns!, (; total=zeros(2, 3), bin=[2, 1, 2, 2, 3, 2],
            value=[1e16 3.0 1.0 -1e16 5.0 1.0; 1.0 5.0 -1e16 1.0 3.0 1e16]), (:total,))
    end
    # Slots 1 and 3 name station 3, slot 2 is skipped, and slot 4 names station 2.
    # Slot 3 reads the column that slot 1 moved: dot([3, 7], [3.5, 8.5]) = 70.
    on_route("slices_in_a_call_and_an_expression", ([1.0 4.0 5.0; 4.0 9.0 12.0], [33.0, 0.0, 70.0, 48.0]);
            native=true) do
        owned(stations, :visit!, (; mean=[1.0 2.0 3.0; 4.0 5.0 6.0], total=zeros(4), station=[3, 1, 3, 2],
            mask=[true, false, true, true], gradient=[1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0], rate=0.5), (:mean, :total))
    end
    rounds = (; count=[7, 8], index=[9, 9, 9], x=[1.0, 2.0, 3.0], X=[1.0 2.0; 3.0 4.0], a=0.0)
    for (update, expected) in ((:entries!, 14.0), (:columns!, 5.0), (:numbered!, 14.0), (:reassigned!, 12.0))
        on_route("round_" * chop(String(update)), (expected,)) do
            owned(round_names, update, rounds, (:a,))
        end
    end

    curve = PureKernel(exponential; have=(:x, :rate), want=(; value=:value, slope=:slope))
    at = (; x=0.5, rate=1.5, y=0.0)
    on_route("results_by_field", (4 * exp(0.75),)) do
        owned(traced, :by_field!, at, (:y,); bindings=(; curve))
    end
    on_route("function_passed_on", (1.75 * exp(0.75),)) do
        owned(traced, :passed_on!, at, (:y,); bindings=(; curve))
    end
    on_route("function_handed_on", (3.5 * exp(0.75),)) do
        owned(traced, :handed_on!, at, (:y,); bindings=(; curve))
    end
    on_route("results_in_kernel", (1.75 * exp(0.75),)) do
        owned(touched, :from_kernel!, at, (:y,); bindings=(; curve))
    end
    on_route("results_in_equation", (1.75 * exp(0.75),)) do
        owned(touched, :from_equation!, at, (:y,); bindings=(; curve))
    end
    twice = PureKernel(twofold; have=(:x,), want=(; doubled=:value))
    on_route("one_result_in_equation", ([3.0, 30.0],); native=true) do
        owned(one_named_result, :held!, (; x=[1.0, 10.0]), (:x,); bindings=(; twice))
    end
    on_route("one_result_in_update", ([3.0, 30.0],); native=true) do
        owned(one_named_result, :taken!, (; x=[1.0, 10.0]), (:x,); bindings=(; twice))
    end
    on_route("results_in_equation_by_place", (4 * exp(0.75),); native=true) do
        owned(results_by_place, :read!, at, (:y,); bindings=(; curve))
    end
    on_route("kernel_results_by_name", (4 * exp(0.75),)) do
        owned(recorded, :by_name!, at, (:y,))
    end

    on_route("mapped_kernel", ([2.5 3.5 4.5; 2.5 3.5 4.5], [4.5, 4.5, 0.5])) do
        owned(descent, :step!, (; X=[1.0 2.0 4.0; 4.0 5.0 5.0], w=[1.0, -1.0], rate=0.5), (:X, :values))
    end
    on_route("mapped_numbers", (24.0,)) do
        owned(ledger, :total, (; v=[1.0, 2.0, 3.0], w=[1.0, -1.0]), (:result,))
    end
    on_route("pure_recurrence", (3.625,)) do
        owned(cascade, :settled, (; x=[1.0, 2.0], L=[0.0 0.0; 0.5 0.0]), (:energy,))
    end
    on_route("pure_with_arguments", (13.0,)) do
        owned(springs, :energy, (; stiffness=2.0, a=[1.0, 2.0], b=[3.0, 5.0]), (:value,))
    end

    on_route("continue_in_nest", (8.0,)) do
        owned(flow, :skip_in_nest!, (; a=0.0, go=true, n=2), (:a,))
    end
    on_route("and_or_update", (1.0,)) do
        owned(flow, :every_and_some!, (; a=0.0, go=true, n=2), (:a,))
    end
    # A kernel that calls a kernel whose equation is a sum over a generator. ReactiveKernels 0.2.267 had no C++ text
    # for it; 0.2.307 is the version in which one was seen, and the first that has one was not looked for.
    on_route("sum_with_init", (16.0,); native=true) do
        owned(summed, :weigh_columns!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,))
    end

    # `part` is an input of the form with the type `Nothing`.
    chosen = (; a=1.0, part=nothing)
    on_route("build_constant", (2.0,)) do
        owned(choices, :constant!, chosen, (:a,); constants=(; fast=true))
    end
    on_route("build_absent", (3.0,)) do
        owned(choices, :absent!, chosen, (:a,); constants=(; fast=true))
    end
    # The form of each of these begins with the reads of the sizes, their
    # comparison and a check, and the C++ text has them.
    sized = (; a=1.0, x=[1.0, 2.0], mean=[4.0, 5.0, 6.0])
    on_route("build_size", (12.0,)) do
        owned(sizes, :size!, sized, (:a,))
    end
    on_route("build_longer", (5.0,)) do
        owned(sizes, :longer!, sized, (:a,); size_comparisons=:static)
    end
    on_route("build_written", (3.0,)) do
        owned(sizes, :written!, sized, (:a,))
    end
    # `bucket` is an input of the form that is a record, and `prior` one that is `nothing` or a record.
    fixed = (; bucket=(; structured=true))
    bucket = (; loading=[1.0, 2.0], weight=0.5)
    on_route("build_table", (4.0,)) do
        owned(parts, :table!, (; a=1.0, bucket, prior=nothing), (:a,); constants=fixed)
    end
    on_route("build_field_size", (3.0,)) do
        owned(parts, :field_size!, (; a=1.0, bucket, prior=nothing), (:a,); constants=fixed)
    end
    on_route("build_equation_value", (5.0,)) do
        owned(parts, :equation!, (; a=1.0, bucket, prior=(; shift=4.0)), (:a,); constants=fixed)
    end
end

# The interpreter, native Julia and JAX test at entry what the build decided
# by a size or a type of its example (update_syntax.jl). The route to one
# kernel has the test in the form: a check for each comparison of sizes, and
# inputs with the types of the example.
@testset "what the build decided is tested ahead of the first step" begin
    # The entry inputs with some of them changed, in the order of the form's inputs.
    given(s; changed...) = Tuple(deepcopy(merge(s.inputs, (; changed...))[n]) for n in s.program.inputs)
    checks(p) = count(step -> step isa Procedures.Check, p.body)
    built = (; a=1.0, x=[1.0, 2.0], mean=[4.0, 5.0, 6.0])
    form(update; kw...) = (s = owned(sizes, update, built, (:a,); kw...); (s, resolved_procedure(s).procedure))

    @testset "a size compared with an integer" begin
        # Built at 2 for `size(x, 1) > 0` and for `length(x) != 0`: 3 is taken, 0 is refused.
        s, p = form(:size!)
        @test checks(p) == 2
        @test Procedures.interpret(p, given(s; x=[1.0, 2.0, 3.0])...) == 12.0
        @test_throws DimensionMismatch Procedures.interpret(p, given(s; x=Float64[])...)
        @test_throws "built for size(x, 1) > 0, which decided a branch when it was built (size(x, 1) was 2 at its example)" Procedures.interpret(
            p, given(s; x=Float64[])...)
        # The kernel of the form has the test as well.
        kernel = timed(() -> prepare(resolved_kernel(s); want=:result), "the kernel in native Julia")
        @test kernel(given(s; x=[1.0, 2.0, 3.0])...) == 12.0
        @test_throws DimensionMismatch kernel(given(s; x=Float64[])...)
        jax_text = timed(() -> string(ReactiveKernels.jax_source(p; name=:check_size)), "the JAX text")
        @test occursin("def check_size(", jax_text)
        push!(JAX_CHECKS, ("check_size", jax_text, Tuple(String.(p.output_names)), static_argnums(p),
            given(s; x=[1.0, 2.0, 3.0]), (12.0,), given(s; x=Float64[]),
            "built for size(x, 1) > 0, which decided a branch when it was built (size(x, 1) was 2 at its example)"))
    end
    @testset "a size compared with another size" begin
        dynamic, both = form(:longer!)
        @test checks(both) == 0
        @test Procedures.interpret(both, given(dynamic)...) == 5.0
        @test Procedures.interpret(both, given(dynamic; mean=[4.0])...) == 2.0
        s, p = form(:longer!; size_comparisons=:static)
        @test checks(p) == 1
        @test Procedures.interpret(p, given(s; x=[1.0], mean=[4.0, 5.0])...) == 5.0
        @test_throws "built for length(x) < length(mean)" Procedures.interpret(p, given(s; mean=[4.0, 5.0])...)
        @test_throws "size_comparisons" form(:longer!; size_comparisons=:auto)
        jax_text = timed(() -> string(ReactiveKernels.jax_source(p; name=:check_longer)), "the JAX text")
        @test occursin("def check_longer(", jax_text)
        push!(JAX_CHECKS, ("check_longer", jax_text, Tuple(String.(p.output_names)), static_argnums(p),
            given(s; x=[1.0], mean=[4.0, 5.0]), (5.0,), given(s; mean=[4.0, 5.0]),
            "built for length(x) < length(mean)"))
    end
    @testset "only a static comparison can omit a read of a missing field" begin
        equal = (; a=1.0, x=(; values=[1.0, 2.0]), mean=[4.0, 5.0])
        @test_throws "offset" owned(sizes, :layout!, equal, (:a,))
        s = owned(sizes, :layout!, equal, (:a,); size_comparisons=:static)
        @test only(run!(s; x=(; values=[7.0],), mean=[8.0])) == 8.0
        @test_throws DimensionMismatch run!(s; mean=[4.0])
    end
    @testset "identity comparisons between integer sizes" begin
        example = merge(built, (; x=zeros(2, 3)))
        s = owned((sizes,), :identity!, example, (:a,))
        @test only(run!(s)) == 2.0
        @test only(run!(s; mean=[4.0])) == 11.0
        fixed = owned(sizes, :identity!, example, (:a,); size_comparisons=:static)
        @test only(run!(fixed)) == 2.0
        @test_throws DimensionMismatch run!(fixed; mean=[4.0])
    end
    @testset "the size of an array that the method gives a new value" begin
        s, p = form(:written!)
        @test checks(p) == 1
        @test_throws DimensionMismatch Procedures.interpret(p, given(s; x=[1.0, 2.0, 3.0])...)
        @test_throws "built for size(x) == (2,): a size of x, which the method computes, decided a branch" Procedures.interpret(
            p, given(s; x=[1.0, 2.0, 3.0])...)
        jax_text = timed(() -> string(ReactiveKernels.jax_source(p; name=:check_written)), "the JAX text")
        @test occursin("def check_written(", jax_text)
        push!(JAX_CHECKS, ("check_written", jax_text, Tuple(String.(p.output_names)), static_argnums(p),
            given(s), (3.0,), given(s; x=[1.0, 2.0, 3.0]),
            "built for size(x) == (2,): a size of x, which the method computes, decided a branch"))
    end
    fixed = (; bucket=(; structured=true))
    bucket = (; loading=[1.0, 2.0], weight=0.5)
    @testset "the size of a field of a record" begin
        # A step reads the field from the record, one its size.
        s = owned(parts, :field_size!, (; a=1.0, bucket, prior=nothing), (:a,); constants=fixed)
        p = resolved_procedure(s).procedure
        @test checks(p) == 1
        @test Procedures.interpret(p, given(s; bucket=(; loading=[1.0, 5.0, 7.0], weight=0.5))...) == 6.0
        @test_throws "built for size(bucket.loading, 1) > 1" Procedures.interpret(
            p, given(s; bucket=(; loading=[1.0], weight=0.5))...)
        jax_text = timed(() -> string(ReactiveKernels.jax_source(p; name=:check_field_size)), "the JAX text")
        @test occursin("def check_field_size(", jax_text)
        push!(JAX_CHECKS, ("check_field_size", jax_text, Tuple(String.(p.output_names)), static_argnums(p),
            given(s; bucket=(; loading=[1.0, 5.0, 7.0], weight=0.5)), (6.0,),
            given(s; bucket=(; loading=[1.0], weight=0.5)),
            "built for size(bucket.loading, 1) > 1"))
    end
    @testset "a type" begin
        # Built with `part = nothing`. The form has no step for it: its input
        # is of the type `Nothing`, and ReactiveKernels refuses any other value.
        absent = owned(choices, :absent!, (; a=1.0, part=nothing), (:a,); constants=(; fast=true))
        p = resolved_procedure(absent).procedure
        @test checks(p) == 0
        @test_throws ArgumentError Procedures.interpret(p, given(absent; part=[5.0])...)
        # The kernel of the form declares the port with the type of the example
        # and takes no other value either. The words are ReactiveKernels' or
        # Julia's, not "this method was built for ...".
        kernel = timed(() -> prepare(resolved_kernel(absent); want=:result), "the kernel in native Julia")
        @test kernel(given(absent)...) == 3.0
        @test_throws Exception kernel(given(absent; part=[5.0])...)
        # Example values of another type decide the branch the other way, so the form is not built from them.
        @test_throws "built for isnothing(part), which decided a branch when it was built" resolved_procedure(
            absent.program, merge(absent.prototypes, (; part=[5.0])))
        # `centering` is computed from `prior.shift`, which keeps the type of the example.
        there = owned(parts, :equation!, (; a=1.0, bucket, prior=(; shift=4.0)), (:a,); constants=fixed)
        @test_throws "built for !isnothing(prior)" resolved_procedure(there.program, merge(there.prototypes, (; prior=nothing)))
        @test_throws "built for typeof(prior.shift) == Float64" resolved_procedure(
            there.program, merge(there.prototypes, (; prior=(; shift=4))))
        @test_throws ArgumentError resolved_kernel(there.program, merge(there.prototypes, (; prior=(; shift=4))))
    end
    @testset "a condition of the state, in a method that does not rest on it" begin
        # `centering` is an equation of the state, and `isnothing(prior)`
        # decided it where the state was built. `table!` reads neither. Its
        # form holds the condition all the same: the conditions are those of
        # everything the method was built from.
        table = owned(parts, :table!, (; a=1.0, bucket, prior=nothing), (:a,); constants=fixed)
        @test Procedures.interpret(resolved_procedure(table).procedure, given(table)...) == 4.0
        @test_throws "built for isnothing(prior), which decided a branch when it was built" resolved_procedure(
            table.program, merge(table.prototypes, (; prior=(; shift=4.0))))
        # A program that does not take that entry as an input cannot test it, and is refused.
        valid = filter(!=(:prior), table.program.inputs)
        locals = Tuple(q.name for q in table.method.graph.quantities if isnothing(q.kernel) && q.name ∉ valid)
        # Resolved as `compile_state_transition` resolves it, with one entry less.
        without = resolve_method(table.method; valid, outputs=table.program.outputs, locals, cache_mode=:auto)
        @test :prior ∉ without.inputs
        @test_throws "prior is no input of this program" resolved_procedure(without, table.prototypes)
        @test_throws ArgumentError resolved_kernel(without, table.prototypes)
    end
end

@testset "a function of `bindings` that is given a function of `bindings`" begin
    curve = PureKernel(exponential; have=(:x, :rate), want=(; value=:value, slope=:slope))
    at = (; x=0.5, rate=1.5, y=0.0, height=0.0)
    # The tangent of the curve at x, read at 1.
    line(x, rate) = exp(rate * x) * (1 + rate * (1 - x))
    # As it is. The form, its interpreter and the kernel take a filled call.
    # The C++ text waits for ReactiveKernels' printer, which refuses the call of
    # the prepared kernel inside the function: `refused` holds the four cases to
    # that refusal until the printer takes them. It was seen for `filled_one`;
    # the other three make the same kind of kernel and had not run when this was
    # written.
    on_route("filled_one", (line(0.5, 1.5),); native=true, refused=NO_CPP_TEXT_YET) do
        owned(chorded, :one!, at, (:y,); bindings=(; curve, chord))
    end
    on_route("filled_two", (line(0.5, 1.5), exp(0.75)); refused=NO_CPP_TEXT_YET) do
        owned(chorded, :two!, at, (:y, :height); bindings=(; curve, chord_and_height))
    end
    # `filled_one` and `filled_two` call plain Julia functions, which
    # ReactiveKernelsJAX lowers directly; `Weighted` is a non-`Function`
    # callable struct without a `ReactiveKernelsJAX.translate_positional`
    # method, so JAX emission refuses it until one is supplied or supported.
    on_route("filled_held", (2.5 * exp(0.75),); refused=NO_CPP_TEXT_YET, jax_refused="has no JAX translation") do
        owned(chorded, :held!, at, (:y,); bindings=(; curve, weighted=Weighted([1.0, 2.0])))
    end
    # In a method that is cut at a call. The filled calls stand before and
    # behind the open call, and the cut is made at the open call: a cut cannot
    # stop inside the function that a filled call names.
    @testset "filled_cut" begin
        calls = Ref(0)
        shift(v, d) = (calls[] += 1; v - 2 * d)
        s = timed(() -> owned(chorded, :moved!, at, (:y, :height); bindings=(; curve, chord, shift)), "the build")
        given = arguments(s)
        height = line(0.5, 1.5) - 3.0
        expected = (line(height, 1.5), height)
        @test_throws "needs an RK graph binding for shift" resolved_kernel(s)
        lowered = timed(() -> resolved_procedure(s), "the form")
        @test [c.name for c in Procedures.externals(lowered.procedure)] == [:shift]
        @testset "the form and its interpreter" begin
            calls[] = 0
            holds(timed(() -> Procedures.interpret(lowered.procedure, given...; externals=(; shift)),
                "the form's interpreter"), expected)
            @test calls[] == 1
        end
        cut = timed(() -> Procedures.cut_at(lowered.procedure, :shift), "the cut")
        @test cut.callee.name === :shift && isempty(Procedures.externals(cut.procedure))
        # The form's interpreter enters the cut procedure, so no kernel is compiled to drive it.
        @testset "the cut, driven to its end" begin
            calls[] = 0
            enter(inputs...) = Procedures.interpret(cut.procedure, inputs...)
            holds(timed(() -> Procedures.run_cut(enter, cut, shift, given...), "the cut's runs"), expected)
            @test calls[] == 1
        end
        @testset "the cut kernel and its C++ text" begin
            closed = timed(() -> Procedures.update_in_place(cut.procedure), "the kernel")
            printed() = ReactiveKernels.cpp_source(ReactiveKernels.KernelSpec(closed); want=:result,
                runtime=:portable, name=:filled_cut)
            # The filled calls stay in the cut procedure, so its text waits as
            # the three above do. When the printer takes it, hold the text:
            # `text = timed(printed, "the C++ text")`, a `String` that names `filled_cut`.
            @test_throws NO_CPP_TEXT_YET timed(printed, "the C++ text")
        end
    end
end

@testset "the form's JAX modules run and match the interpreter" begin
    jax_python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(jax_python)
        @test_skip "set RK_JAX_PYTHON to run the form's JAX modules"
    else
        mktempdir() do dir
            case_lines = String[]
            for (name, text, output_names, statics, given, expected) in JAX_CASES
                write(joinpath(dir, "$name.py"), text)
                sargs = "(" * join(string.(statics), ", ") * (length(statics) == 1 ? ",)" : ")")
                push!(case_lines, "(" * join((
                    repr(name),
                    python_value(output_names),
                    sargs,
                    python_arguments(given, Set{Int}(statics)),
                    python_value(expected),
                ), ", ") * ")")
            end
            check_lines = String[]
            for (name, text, output_names, statics, valid_given, valid_expected, invalid_given, err_msg) in JAX_CHECKS
                write(joinpath(dir, "$name.py"), text)
                sargs = "(" * join(string.(statics), ", ") * (length(statics) == 1 ? ",)" : ")")
                sset = Set{Int}(statics)
                push!(check_lines, "(" * join((
                    repr(name),
                    python_value(output_names),
                    sargs,
                    valid_given === nothing ? "None" : python_arguments(valid_given, sset),
                    valid_expected === nothing ? "None" : python_value(valid_expected),
                    python_arguments(invalid_given, sset),
                    repr(err_msg),
                ), ", ") * ")")
            end
            write(joinpath(dir, "cases.py"),
                "import numpy as np\n\n" *
                "CASES = [\n" * join(("    " * line * "," for line in case_lines), "\n") * "\n]\n\n" *
                "CHECKS = [\n" * join(("    " * line * "," for line in check_lines), "\n") * "\n]\n")
            script = joinpath(@__DIR__, "resolved_front_end.py")
            @test timed(() -> success(pipeline(`$jax_python $script $dir`; stdout, stderr)), "the JAX runs")
        end
    end
end

@info "The front end's constructs on the converter's route, seconds: " *
    join((string(part, " ", round(spent; digits=1)) for (part, spent) in SECONDS), ", ")

end
