using Test
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel, prepare, vectorize
import ReactiveKernels

@kernel posterior_affine(position, effect, scale) = begin
    prediction = position .* scale .+ effect
    return prediction
end

@testset "stream native posterior draws" begin
    n = 11
    position = reshape(Float32.(1:2n), n, 2)
    effect = reshape(Float32.(2:2:4n), 2, n)
    scale = Float32[2, 3]
    expected = permutedims(position) .* scale .+ effect
    batch = vectorize(prepare(posterior_affine; have=(:position, :effect, :scale),
                              want=:prediction); batched=(:position, :effect), reuse=true)
    widths = Int[]
    function checked_batch(x, b, s)
        push!(widths, size(x, 2))
        batch(x, b, s)
    end
    ranges = UnitRange{Int}[]
    parts = Matrix{Float32}[]
    stats = run_reader(checked_batch, (position, effect), (scale,); in_axes=(1, 2), block_size=4) do r, y
        push!(ranges, r)
        push!(parts, y)
    end
    @test stats == (; draws=n, blocks=3, block_size=4)
    @test widths == [4, 4, 4]
    @test ranges == [1:4, 5:8, 9:11]
    native = hcat(parts...)
    @test native == expected
    sums = zeros(Float32, n)
    run_reader(batch, (position, effect), (scale,); in_axes=(1, 2), block_size=4, reduce=sum) do r, y
        sums[r] .= y
    end
    @test sums == vec(sum(expected; dims=1))
    @test run_reader(error, error, (position[1:0, :], effect[:, 1:0]); in_axes=(1, 2)).draws == 0
    @test_throws DimensionMismatch run_reader(error, batch, (position, effect[:, 1:2]); in_axes=(1, 2))
    empty!(ranges)
    @test_throws ErrorException run_reader(batch, (position, effect), (scale,); in_axes=(1, 2), block_size=4) do r, y
        push!(ranges, r)
        first(r) == 5 && error("sink failure")
    end
    @test ranges == [1:4, 5:8]

    python = get(ENV, "RK_JAX_PYTHON", "")
    if !isempty(python)
        mktempdir() do dir
            source = ReactiveKernels.jax_source(posterior_affine;
                have=(:position, :effect, :scale), functions=(replay=:prediction,), data=(; scale),
                types=(position=Vector{Float32}, effect=Vector{Float32}, scale=Vector{Float32}))
            write(joinpath(dir, "model.py"), source)
            write(joinpath(dir, "native.f32"), native)
            # rkm_fits imports `treebars`, which ships in Treebars.jl's `python` directory.
            treebars = joinpath(pkgdir(ReactiveKernelMethods.Treebars), "python")
            path = join(filter(!isempty, [treebars, get(ENV, "PYTHONPATH", "")]), ':')
            reader = addenv(`$python $(joinpath(@__DIR__, "reader.py")) $dir`, "PYTHONPATH" => path)
            @test success(pipeline(reader; stdout, stderr))
        end
    end
end
