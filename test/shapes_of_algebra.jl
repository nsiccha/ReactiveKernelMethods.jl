# The build knows the shape of what an equation calculates with the functions of LinearAlgebra, of arrays that it joins, and
# of a part of an array between two sizes. The first part holds each of these against Julia's own value of the same line, at
# several sizes. The second builds methods from them, with the equations in the text and in kernels that the method is
# given. The expected values are those of the same lines in plain Julia.
module TestShapesOfAlgebra

using Test, LinearAlgebra, ReactiveKernels, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
isdefined(Main, :JAXOfCases) || Base.include(Main, joinpath(@__DIR__, "jax_of_cases.jl"))
const RKM = ReactiveKernelMethods

positive(d) = Matrix{Float64}(I, d, d) .+ 0.1

# Each line with `A` a positive definite d×d matrix, `L` its lower factor, `T` n×d, `x` and `y` of length d, `z` of length n.
const LINES = Any[
    :(LowerTriangular(L) \ x), :(transpose(LowerTriangular(L)) \ x), :(LowerTriangular(L) \ A), :(UpperTriangular(A) \ A),
    :(-(LowerTriangular(L) \ x)), :(LowerTriangular(L) * x), :(LowerTriangular(L) * transpose(LowerTriangular(L))),
    :(Matrix(LowerTriangular(L) * LowerTriangular(L))), :(Matrix(transpose(LowerTriangular(L)))), :(T / UpperTriangular(A)),
    :(A \ x), :(Matrix(2 * LowerTriangular(L))), :(Matrix(inv(LowerTriangular(L)))), :(inv(A)),
    :(tril(A)), :(tril(A, -1)), :(triu(A, 1)), :(tril(A) - Diagonal(x)), :(A * Diagonal(x)), :(T * Diagonal(x) * transpose(T)),
    :(diagm(x)), :(diagm(ones(length(x)))), :(I(length(x)) + A), :((I(size(A, 1)) + 0.5 .* A) * A),
    :(Symmetric(A) + A), :(A + Symmetric(A)), :(Matrix(Symmetric(A))), :(lambda * (x * transpose(x)) .- A),
    :(cholesky(Symmetric(A, :L)).L \ x), :(Matrix(cholesky(A).U)), :(ReactiveKernels.rk_cholesky_lower(A) \ x),
    :(qr(vcat(A, A)).R), :(Matrix(qr(T).Q)), :(Matrix(qr(A).Q) .* transpose(diag(qr(A).R))),
    :(eigen(Symmetric(A)).values), :(eigen(Symmetric(A)).vectors), :(eigvals(Symmetric(A))),
    :(vcat(x, z)), :(vcat(x, 1.0, z)), :(vcat(x, vec(T))), :(vcat(A, T)), :(hcat(A, x)), :(hcat(x, y)),
    :(vcat(transpose(x), T)),
    :(z[1:length(x)]), :(z[length(x)+1:end]), :(z[end-1:end]), :(z[begin+1:length(x)]), :(T[1:length(x), :]), :(T[2:end, 1]),
    :(z[length(x)+1:2]), :(T[:, 2:end]), :(reshape(vec(T), size(T))), :(reshape(vec(T), length(x), length(z))), :(reshape(x, 1, :)),
    :(let d = length(x); z[d+1:end]; end), :(let d = length(x), e = d + 1; vcat(x, z[e:end]); end),
    :(if length(x) == 0; x; else; low = LowerTriangular(L); low \ x; end),
    :(log(hypot(lambda, norm(x)))), :(sum(T; dims=2)), :(vec(sum(T .* T; dims=1))), :(maximum(T; dims=1)), :(all(T .> 2; dims=2)),
    :(sum(x; dims=1)), :(sum(x; dims=2)),
    :(repeat(x, size(T, 1))), :(repeat(x, 2, 3)), :(repeat(T, 2, length(x))), :(0.5 .* repeat(x, 1)),
    :(length(x) == 2 ? x : vcat(x, 1.0)), :(size(T, 2) > 2 && length(z) != 4 ? T : A), :(!(length(x) >= 3) || size(A, 1) == 5 ? 1.0 : x),
    :(let d = length(x); if d == 2; (x, 1.0); elseif d < 2; x; else; (A, x); end; end),
    :(size(T, 2) == 3 ? x[3] : x[1]), :(lambda > 0 && length(x) == 7 ? 1 : x),
    :(x[1] > 0 ? T[1:1, 1:1] : 2 .* T[1:1, 1:1]), :(1 + only(x[1:1])), :(T[2:end, 2:end]), :(T[2:end, 1]), :(x[2:end]),
]
shape(@nospecialize(x)) = x isa AbstractArray ? (eltype(x), size(x)) : x isa Tuple ? map(shape, x) : typeof(x)
function shapes(line, d, n)
    A = positive(d)
    env = Dict{Symbol,Any}(:A => A, :L => Matrix(cholesky(A).L), :T => [1.0 * i + j^2 for i in 1:n, j in 1:d], :x => collect(1.0:d),
        :y => collect(2.0:d+1), :z => collect(1.0:n), :lambda => 0.5)
    value = Core.eval(@__MODULE__, Expr(:let, Expr(:block, (Expr(:(=), k, v) for (k, v) in env)...), line))
    found = RKM._layout_expr(line, merge(env, Dict{Symbol,Any}(RKM._SECOND_PASS => true)), @__MODULE__)
    named = RKM._layout_expr(line, merge(Dict{Symbol,Any}(k => named_axes(k, v) for (k, v) in env), Dict{Symbol,Any}(RKM._SECOND_PASS => true)), @__MODULE__)
    shape(value), shape(found), shape(named)
end
# The same array with the axes that the scheduler follows, which holds no entry.
named_axes(k, x) = x isa AbstractArray ?
    RKM._ShapeArray{eltype(x),ndims(x)}(ntuple(i -> RKM._NamedExtent(size(x, i), (k, i)), ndims(x))) : x

@testset "a shape is Julia's" begin
@testset "$line" for line in Base.remove_linenums!.(deepcopy(LINES))
    for (d, n) in ((3, 5), (2, 4))
        value, found, named = shapes(line, d, n)
        @test found == value
        @test named == value
    end
end
end
# The same with no entry in `x`, `A`, `L` and `T`.
const EMPTY = Any[:(LowerTriangular(L) \ x), :(LowerTriangular(L) \ A), :(diagm(ones(length(x)))), :(vcat(x, z)), :(vcat(x, vec(T))),
    :(z[1:length(x)]), :(z[length(x)+1:end]), :(reshape(vec(T), size(T))), :(Matrix(cholesky(A).U))]
@testset "a shape is Julia's without an entry" begin
    @testset "$line" for line in Base.remove_linenums!.(EMPTY)
        value, found, named = shapes(line, 0, 2)
        @test found == value == named
    end
end
@testset "sizes that do not go together" begin
    A, x = positive(3), ones(2)
    env = Dict{Symbol,Any}(:A => A, :x => x, RKM._SECOND_PASS => true)
    for line in (:(LowerTriangular(A) \ x), :(vcat(A, transpose(x))), :(LowerTriangular(ones(3, 2))), :(reshape(x, size(A))))
        @test_throws DimensionMismatch RKM._layout_expr(line, env, @__MODULE__)
    end
end

ReactiveKernels.@kernel function pair_around(mean, offset)
    result = (mean .+ offset, mean .- offset)
    return result
end
ReactiveKernels.@kernel function offset_of(root, noise)
    result = transpose(LowerTriangular(root)) \ noise
    return result
end
ReactiveKernels.@kernel function scaled_parts(theta, loading, scale)
    d = length(scale)
    first_part = theta[1:d] .* scale
    rest = reshape(theta[d+1:end], size(loading))
    result = vcat(first_part, vec(rest .* scale))
    return result
end
ReactiveKernels.@kernel function precision_step(root, added)
    stack = vcat(Matrix(transpose(LowerTriangular(root))), added)
    upper = qr(stack).R
    signs = ifelse.(diag(upper) .< 0, -1.0, 1.0)
    result = transpose(upper) .* transpose(signs)
    return result
end

# No name here has a shape from a line before, and two calls of one kernel give results of two sizes.
@kernel walker(root, mean, total) = begin
    step!(; noise, theta, loading) = begin
        d = length(mean)
        offset = offset_of(root, noise[1:d])
        both = offset_of(root, loading)
        up, down = pair_around(mean, offset)
        ends = vcat(up, down, noise[d+1:end])
        column = reshape(offset_of(root, noise[1:d]), d, 1)
        parts = scaled_parts(theta, loading, offset)
        root = precision_step(root, transpose(loading))
        mean = LowerTriangular(root) \ up
        total = sum(ends) + sum(parts) + sum(both .^ 2) + 2 * sum(column * reshape(offset, 1, d))
    end
end
function expected(; root, mean, total, noise, theta, loading)
    d = length(mean)
    solve(b) = transpose(LowerTriangular(root)) \ b
    offset, both = solve(noise[1:d]), solve(loading)
    up, down = mean .+ offset, mean .- offset
    ends = vcat(up, down, noise[d+1:end])
    parts = vcat(theta[1:d] .* offset, vec(reshape(theta[d+1:end], size(loading)) .* offset))
    R = qr(vcat(Matrix(transpose(LowerTriangular(root))), transpose(loading))).R
    next = Matrix(transpose(R) .* transpose(ifelse.(diag(R) .< 0, -1.0, 1.0)))
    (; root=next, mean=LowerTriangular(next) \ up, total=sum(ends) + sum(parts) + sum(both .^ 2) + 2 * sum(offset * transpose(offset)))
end
inputs(d, r) = (; root=Matrix(cholesky(positive(d)).L), mean=collect(1.0:d), total=0.0, noise=collect(0.1:0.1:0.1*(d+2)),
    theta=collect(1.0:d+d*r), loading=[0.1 * i + j for i in 1:d, j in 1:r])
const BOUND = (; pair_around, offset_of, scaled_parts, precision_step)
const CASES = [(d, r) => let x = inputs(d, r)
    (compile_state_transition(walker, :step!, x; outputs=(:root, :mean, :total), bindings=BOUND), Tuple(expected(; x...)))
end for (d, r) in ((3, 2), (2, 1))]

@testset "a method of these, d and r $size" for (size, (s, want)) in CASES
    for got in (run!(s), transition!(prepare_julia(s)))
        @test got.root ≈ want[1] && got.mean ≈ want[2] && got.total ≈ want[3]
    end
end
@testset "JAX" begin
    Main.JAXOfCases.test_jax((string("walker_", join(size, "_")) => case for (size, case) in CASES)...)
end

# A choice by a size has the shape of the arm that is taken. The other arm has another size here, and for a loading without a
# column Julia has no decomposition.
ReactiveKernels.@kernel function spread_of(loading)
    result = if size(loading, 2) == 0
        (loading, zeros(0))
    else
        factor = eigen(Symmetric(transpose(loading) * loading))
        (loading * factor.vectors, 1 ./ (1 .+ factor.values))
    end
    return result
end
@kernel spread_state(total) = begin
    step!(; loading) = begin
        basis, weights = spread_of(loading)
        total = (basis .* transpose(weights)) * transpose(basis)
    end
end
const SPREADS = [r => let loading = [0.1 * i + j^2 for i in 1:3, j in 1:r], factor = eigen(Symmetric(transpose(loading) * loading))
    want = r == 0 ? zeros(3, 3) : loading * factor.vectors * Diagonal(1 ./ (1 .+ factor.values)) * transpose(loading * factor.vectors)
    (compile_state_transition(spread_state, :step!, (; total=zeros(3, 3), loading); outputs=(:total,), bindings=(; spread_of)), (want,))
end for r in (0, 1, 2)]
@testset "a choice by a size, $r columns" for (r, (s, want)) in SPREADS
    for got in (run!(s), transition!(prepare_julia(s)))
        @test got.total ≈ only(want)
    end
end
@testset "JAX of a choice by a size" begin
    Main.JAXOfCases.test_jax((string("spread_", r) => case for (r, case) in SPREADS)...)
end

# What Julia keeps in a type of its own has no quantity to stand in.
@kernel holds_factor(root, out) = begin
    step!(; x) = begin
        low = LowerTriangular(root)
        out = low \ x
    end
end
@testset "a name keeps no triangle" begin
    x = [1.0, 2.0]
    root = [2.0 0.0; 0.5 1.0]
    said = try
        run!(compile_state_transition(holds_factor, :step!, (; root, out=x, x); outputs=(:out,))).out
    catch err
        err
    end
    @test said isa ArgumentError ? occursin("`low", sprint(showerror, said)) : said ≈ LowerTriangular(root) \ x
end

end
