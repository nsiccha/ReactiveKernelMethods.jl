using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel
import ReactiveKernelMethods as RKM

@kernel mapped_affine(x, A, b) = begin
    y = A * x .+ b
    s = sum(y)
end
@kernel mapped_quadratic(M, v, c) = begin
    w = M * v
    q = transpose(v) * w + c
end

function mapped_bytes(ws, out, args::T) where {T}
    transition!(ws, out, nothing, args...)
    @allocated transition!(ws, out, nothing, args...)
end

@testset "mapped kernels" begin
    V, Mx = Vector{Float64}, Matrix{Float64}
    affine = PureKernel(mapped_affine; have=(:x, :A, :b), want=(:y, :s), types=(x=V, A=Mx, b=V))
    quadratic = PureKernel(mapped_quadratic; have=(:M, :v, :c), want=(:w, :q),
        types=(M=Mx, v=V, c=Float64))
    @test_throws ArgumentError MappedKernel(affine; mapped=(true, false))
    @test_throws ArgumentError MappedKernel(affine; mapped=(false, false, false))

    xs = [1.0 2 3; 4 5 6]
    A = [1.0 2; 3 4; 5 6]
    b = [0.5, -0.5, 1.0]
    bs = [0.5 0 1; -0.5 2 0; 1 1 -1]
    by_slice = MappedKernel(affine; mapped=(true, false, false))
    ys, ss = invoke_kernel(by_slice, xs, A, b)
    @test ys == stack(A * xs[:, j] .+ b for j in 1:3)
    @test ss == [sum(A * xs[:, j] .+ b) for j in 1:3]
    both = MappedKernel(affine; mapped=(true, false, true))
    @test invoke_kernel(both, xs, A, bs)[1] == stack(A * xs[:, j] .+ bs[:, j] for j in 1:3)
    @test_throws DimensionMismatch invoke_kernel(both, xs, A, bs[:, 1:2])

    Ms = cat([2.0 1; 1 3], [1.0 0; 0 1], [4.0 -1; -1 2], [1.0 2; 2 5]; dims=3)
    vs = [1.0 0 2 -1; 1 1 -1 3]
    cs = [0.0, 1.0, -2.0, 0.5]
    per_unit = MappedKernel(quadratic; mapped=(true, true, true))
    ws, qs = invoke_kernel(per_unit, Ms, vs, cs)
    @test ws == stack(Ms[:, :, j] * vs[:, j] for j in 1:4)
    @test qs ≈ [vs[:, j]' * Ms[:, :, j] * vs[:, j] + cs[j] for j in 1:4]

    graph = MethodGraph([Quantity(:xs), Quantity(:A), Quantity(:b), Quantity(:ys), Quantity(:ss),
        Quantity(:Ms), Quantity(:vs), Quantity(:cs), Quantity(:ws), Quantity(:qs)])
    body = Sequence(Transition((:ys, :ss), by_slice, (:xs, :A, :b)),
        Transition((:ws, :qs), per_unit, (:Ms, :vs, :cs)))
    method = MethodSpec(graph, body)
    state = MethodState(graph; xs, A, b, Ms, vs, cs, ys=zero(ys), ss=zero(ss), ws=zero(ws), qs=zero(qs))
    run!(state, method)
    @test read!(state, :ys) == ys && read!(state, :qs) == qs

    program = resolve_method(method; valid=(:xs, :A, :b, :Ms, :vs, :cs), outputs=(:ys, :ss, :ws, :qs),
        locals=(:ys, :ss, :ws, :qs))
    @test all(map(==, run_resolved(program, xs, A, b, Ms, vs, cs), (ys, ss, ws, qs)))
    prototypes = (; xs, A, b, Ms, vs, cs, ys=zero(ys), ss=zero(ss), ws=zero(ws), qs=zero(qs))
    compiled = prepare_julia(program, prototypes)
    out = transition!(compiled, (zero(ys), zero(ss), zero(ws), zero(qs)), nothing, xs, A, b, Ms, vs, cs)
    @test all(map(==, out, (ys, ss, ws, qs)))
    # The mapped loop copies slices into private buffers: no allocation per call.
    destinations = (zero(ys), zero(ss), zero(ws), zero(qs))
    @test mapped_bytes(compiled, destinations, (xs, A, b, Ms, vs, cs)) == 0

    mktempdir() do dir
        write(joinpath(dir, "mapped.py"), jax_source(program))
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run the emitted module"
        else
            command = `$python $(joinpath(@__DIR__, "mapped_kernel.py")) $dir`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end
