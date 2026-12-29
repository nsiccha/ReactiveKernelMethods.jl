# An update that takes a size from an array's shape into a local, and sizes an
# allocation with it, emits to JAX as the same size written inline does: the
# shape is known while JAX traces.
import ReactiveKernels
module JAXStaticSizes
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable
import ReactiveKernels

@kernel phase(X0) = begin
    lanes = size(X0, 2)
end

@traceable pair_count() = 3
@traceable function filled(n, x)
    v = zeros(n)
    for i in 1:n
        v[i] = x
    end
    v
end

# Locals bound to the sizes of an input and of a copy of a field, integer
# arithmetic on them, an argument-free call and the derived field size the
# allocations, also inside a loop and through a traced helper.
@kernel start!(s, scale, pool) = begin
    starts = s.X0
    d = size(starts, 1)
    n = size(starts, 2)
    capacity = length(pool)
    pairs = pair_count()
    O = zeros(2 * d, n) .+ scale
    tries = 0
    while tries < 2
        O = O .+ zeros(2 * d, n)
        tries += 1
    end
    W = zeros(pairs * d + 2, capacity)
    v = zeros(s.lanes)
    ones_d = filled(d, 1.0)
    return O, W, v, ones_d
end

# A size that adds an entry input is data: JAX has no static length for it.
@kernel data_sized!(s, k) = begin
    d = size(s.X0, 1)
    m = k + d
    O = zeros(m)
    return O
end

# Entry inputs that stay the same for every call of a run, declared data
# (`jax_source(s; data = (:k, :cfg))`), set sizes and loop bounds that JAX knows
# while it traces: a scalar input in integer arithmetic, a record's field, the
# product of a record's integer array, and a field of a record that another
# update builds from them. `k` also bounds a loop of the transition itself.
# An update reads a record's fields through
# helpers: `x.name` there reads a reactive field.
@traceable framed(control, cfg) = (; control, cfg)
@traceable rows_of(cfg) = cfg.n
@traceable cells_of(cfg) = prod(cfg.modes)
@traceable framed_rows(fc) = fc.cfg.n
@traceable framed_fill(fc) = fill(fc.control, fc.cfg.n)
@traceable wrapped_frame(fc) = (; frame=fc)
@traceable wrapped_fill(w) = framed_fill(w.frame)
@traceable changing_size(fc) = zeros(fc.control + fc.cfg.n)

# The fixed size remains available through records of changing state. A
# record captures the state at construction, including across nested scopes.
@kernel mixed!(s, cfg, scale) = begin
    initial = scale + 1.0
    fc = framed(initial, cfg)
    wrapped = wrapped_frame(fc)
    saved = wrapped
    control = initial + 10.0
    A = framed_fill(fc)
    B = wrapped_fill(saved)
    C = A
    rounds = 2
    for i in 1:rounds
        control = control + 1.0
        C = framed_fill(fc)
    end
    next = framed(control, cfg)
    D = framed_fill(next)
    return A, B, C, D, control
end

@kernel mixed_dynamic!(s, cfg, k) = begin
    fc = framed(k, cfg)
    value = changing_size(fc)
    return value
end

# The call alone is refused for its size, which composing the record's
# producer cures; the composed call then stops at a construct RK does not
# translate, the keyword `init` to `maximum` of PreWarmupHMC's online refit.
# The refusal names that construct first.
@traceable function framed_peak(fc)
    v = fill(fc.control, fc.cfg.n)
    maximum(v; init = 0.0)
end
@kernel mixed_blocked!(s, cfg, scale) = begin
    control = scale + 1.0
    fc = framed(control, cfg)
    A = framed_peak(fc)
    return A
end

@kernel mixed_loop!(s, cfg, scale) = begin
    control = scale
    n = rows_of(cfg)
    total = zeros(n)
    rounds = 3
    for i in 1:rounds
        fc = framed(control, cfg)
        value = framed_fill(fc)
        total = total .+ value
        control = control + 1.0
    end
    return total, control
end

# Both arms construct the same record from different state. The join must
# retain the state selected at construction, before either arm changes it.
@kernel mixed_branch!(s, cfg, scale) = begin
    if scale > 0
        control = scale + 1.0
        fc = framed(control, cfg)
        wrapped = wrapped_frame(fc)
        control = control + 100.0
    else
        control = scale - 1.0
        fc = framed(control, cfg)
        wrapped = wrapped_frame(fc)
        control = control - 100.0
    end
    A = framed_fill(fc)
    B = wrapped_fill(wrapped)
    return A, B, control
end

ReactiveKernels.@kernel twins(x::Float64, n::Int64) = begin
    left = fill(x, n)
    right = fill(2x, n)
end
@kernel bundled_branch!(s, n, scale) = begin
    if scale > 0
        pair = twins_left(scale, n)
    else
        pair = twins_right(scale, n)
    end
    return pair
end

@kernel fixed!(s, k, cfg, scale) = begin
    d = size(s.X0, 1)
    m = k + d
    O = zeros(m)
    n = rows_of(cfg)
    W = zeros(n, d)
    P = cells_of(cfg)
    V = filled(P, scale)
    fc = framed(k, cfg)
    c = framed_rows(fc)
    U = zeros(2 * c)
    tries = 0
    while tries < k
        U = U .+ 1.0
        tries += 1
    end
    return O, W, V, U
end

# A record of data with integers and floating-point numbers, which a call reads
# beside the state: `prepare_data` casts the arrays.
@traceable counted_sum(table, scale) = sum(table.counts .* (scale .+ table.weights))
@kernel counted!(s, table, scale) = begin
    total = counted_sum(table, scale)
    return total
end

# A bound kernel that has a name of its own for the data that it is given.
ReactiveKernels.@kernel weighted(x::Float64, weights::Vector{Int64}) = begin
    result = x * sum(weights)
end
@kernel renamed!(s, counts, scale) = begin
    total = weigh(scale, counts)
    return total
end

# Rows of their own lengths, which a caller may give as a generator.
@traceable row_count(rows) = length(rows)
@kernel rowed!(s, rows, scale) = begin
    n = row_count(rows)
    total = scale * n
    return total
end

# Integers of the data on three ways: `shift` is handed to the transition, `prepare_data` computes with `step`, and
# `moves.by` is handed over in its record.
@traceable by_record(x, moves) = x + moves.by
@kernel shifted!(s, shift, step, moves, scale) = begin
    moved = scale + shift
    doubled = 2.0 * step
    stepped = doubled * scale
    recorded = by_record(scale, moves)
    return moved, stepped, recorded
end

# A size written again by the same recipe from the same array is still known
# while JAX traces: the writes agree, since an array keeps its layout.
# A state input copied into a local (`kk = s.k`) is the declared input itself.
@kernel aliased_phase(X0, k) = begin
    lanes = size(X0, 2)
end
@kernel aliased!(s, cfg) = begin
    kk = s.k
    fc = framed(kk, cfg)
    c = framed_rows(fc)
    U = zeros(c + kk)
    return U
end

@kernel repeated!(s, scale) = begin
    d = size(s.X0, 1)
    A = zeros(d)
    if scale > 0
        d = size(s.X0, 1)
        A = zeros(d) .+ scale
    end
    # A slice read is a call to a kernel of RKM's own, not a pure kernel.
    X = s.X0
    j = 2
    col = X[:, j]
    return A, col
end

# A bound kernel whose signature declares its integer arguments.
ReactiveKernels.@kernel tiles(seed::Int64, n::Int64, d::Int64, depth::Int64) = begin
    result = fill(Float64(seed), d * depth, n)
end

# Integer literals size allocations too, inline and through the bound kernel,
# which reads two different literals, a size and an entry input in one call.
@kernel literal_sized!(s, seed) = begin
    d = size(s.X0, 1)
    count = 2
    depth = 3
    L = zeros(d, count)
    T = tiled(seed, count, d, depth)
    return L, T
end

# A closed method that binds the segment's variates draws them in its own
# entry. The literal counts and the array size keep the tapes static, and RK
# keeps the leaf count `(1 << max_depth) - 1` static too (RK 0.1.590).
@kernel draw!(s, seed, t) = begin
    d = size(s.X0, 1)
    count = 2
    depth = 3
    tape = variates(seed, t, count, d, depth)
    normals = tape[1]
    directions = tape[2]
    leaves = tape[3]
    doublings = tape[4]
    return normals, directions, leaves, doublings
end
end

# Python literals of the reference tapes, which the JAX check compares with.
_variates_py(x::Bool) = x ? "True" : "False"
_variates_py(x::Float64) = repr(x)
_variates_py(M::AbstractMatrix) = "[" * join(("[" * join((_variates_py(M[i, j]) for j in axes(M, 2)), ", ") * "]"
    for i in axes(M, 1)), ", ") * "]"

@testset "Sizes taken from shapes are static in JAX" begin
    S = JAXStaticSizes
    X0, scale, pool = zeros(3, 4), 1.5, zeros(5)
    # The size locals need no hints; the allocations are opaque results.
    s = compile_state_transition(S.phase, S.start!, (; X0, scale, pool);
        hints=(; O=zeros(6, 4), W=zeros(11, 5), v=zeros(4), ones_d=zeros(3)),
        outputs=(:O, :W, :v, :ones_d))
    expected = (; O=fill(1.5, 6, 4), W=zeros(11, 5), v=zeros(4), ones_d=ones(3))
    @test run!(s) == expected
    @test transition!(prepare_julia(s)) == expected
    # Before, RK refused these allocations: an array whose length depends on data.
    source = jax_source(s)
    @test source isa String

    data = compile_state_transition(S.phase, S.data_sized!, (; X0, k=2);
        hints=(; O=zeros(5)), outputs=(:O,))
    @test run!(data) == (; O=zeros(5))
    @test_throws "an array whose length depends on data" jax_source(data)
    # The refusal names the entry input the size is computed from, besides the
    # shape of `X0`, which JAX knows.
    @test_throws ["computed from the entry inputs `k`.", "jax_source(...; data = (:k,))"] jax_source(data)
    @test_throws "not an entry input" jax_source(data; data=(:m,))
    # Declared data, `k` sets the size: the transition takes `X0`, and
    # `prepare_data` takes `k` once per run.
    data_source = jax_source(data; data=(:k,))
    @test occursin("DATA = (\"k\",)", data_source) && occursin("INPUTS = (\"X0\",)", data_source)

    cfg = (; n=3, modes=[2, 3])
    fixed = compile_state_transition(S.phase, S.fixed!, (; X0, k=2, cfg, scale);
        hints=(; n=3, P=6, fc=(; control=2, cfg), c=3, O=zeros(5), W=zeros(3, 3), V=zeros(6), U=zeros(6)),
        outputs=(:O, :W, :V, :U))
    @test run!(fixed) == (; O=zeros(5), W=zeros(3, 3), V=fill(1.5, 6), U=fill(2.0, 6))
    @test_throws "length depends on data" jax_source(fixed)
    fixed_source = jax_source(fixed; data=(:cfg, :k))
    aliased = compile_state_transition(S.aliased_phase, S.aliased!, (; X0, k=2, cfg);
        hints=(; fc=(; control=2, cfg), c=3, U=zeros(5)), outputs=(:U,))
    @test run!(aliased) == (; U=zeros(5))
    @test_throws "length depends on data" jax_source(aliased)
    aliased_source = jax_source(aliased; data=(:k, :cfg))

    mixed = compile_state_transition(S.phase, S.mixed!, (; X0, cfg, scale);
        hints=(; fc=(; control=scale, cfg), wrapped=(; frame=(; control=scale, cfg)),
            next=(; control=scale, cfg), A=zeros(3), B=zeros(3), C=zeros(3), D=zeros(3)),
        outputs=(:A, :B, :C, :D, :control))
    @test run!(mixed) == (; A=fill(scale + 1, 3), B=fill(scale + 1, 3), C=fill(scale + 1, 3),
        D=fill(scale + 13, 3), control=scale + 13)
    @test_throws "length depends on data" jax_source(mixed)
    mixed_source = jax_source(mixed; data=(:cfg,))
    mixed_loop = compile_state_transition(S.phase, S.mixed_loop!, (; X0, cfg, scale);
        hints=(; fc=(; control=scale, cfg), n=3, value=zeros(3), total=zeros(3)),
        outputs=(:total, :control))
    @test run!(mixed_loop) == (; total=fill(3scale + 3, 3), control=scale + 3)
    mixed_loop_source = jax_source(mixed_loop; data=(:cfg,))
    mixed_branch = compile_state_transition(S.phase, S.mixed_branch!, (; X0, cfg, scale);
        hints=(; fc=(; control=scale, cfg), wrapped=(; frame=(; control=scale, cfg)),
            A=zeros(3), B=zeros(3)), outputs=(:A, :B, :control))
    @test run!(mixed_branch) == (; A=fill(scale + 1, 3), B=fill(scale + 1, 3), control=scale + 101)
    @test transition!(prepare_julia(mixed_branch)) == run!(mixed_branch)
    mixed_branch_source = jax_source(mixed_branch; data=(:cfg,))
    # One method output can bundle several RK result ports. It stays a
    # materialized tuple, rather than pretending to have one producer port.
    twins_left = PureKernel(S.twins; have=(:x, :n), want=(:left, :right), types=(; x=Float64, n=Int64))
    twins_right = PureKernel(ReactiveKernels.rename(S.twins, :x => :other);
        have=(:other, :n), want=(:left, :right), types=(; other=Float64, n=Int64))
    bundled = compile_state_transition(S.phase, S.bundled_branch!, (; X0, n=3, scale);
        bindings=(; twins_left, twins_right), hints=(; pair=(zeros(3), zeros(3))), outputs=(:pair,))
    @test run!(bundled) == (; pair=(fill(scale, 3), fill(2scale, 3)))
    bundled_source = jax_source(bundled; data=(:n,))
    mixed_dynamic = compile_state_transition(S.phase, S.mixed_dynamic!, (; X0, cfg, k=2);
        hints=(; fc=(; control=2, cfg), value=zeros(5)), outputs=(:value,))
    @test_throws "length depends on data" jax_source(mixed_dynamic; data=(:cfg,))
    mixed_blocked = compile_state_transition(S.phase, S.mixed_blocked!, (; X0, cfg, scale);
        hints=(; fc=(; control=scale, cfg), A=0.0), outputs=(:A,))
    @test run!(mixed_blocked) == (; A=scale + 1)
    blocked = try
        jax_source(mixed_blocked; data=(:cfg,))
    catch err
        err
    end
    @test blocked isa ReactiveKernels.JAXEmissionError
    # The composed call's refusal leads; the call alone's follows it, after
    # the input whose producing call was composed in.
    @test startswith(blocked.message, "keyword arguments init to `maximum` have no JAX translation")
    @test occursin(r"once the calls that produce its input `[^`]*fc` are composed into it", blocked.message)
    @test occursin("The call alone fails with: an array whose length depends on data", blocked.message)
    @test occursin(r"in the transition's call that computes \([^)]*A\) from \([^)]*fc\)", blocked.message)

    # A cast that would change a value of the data is refused, by the types that the call reads.
    table = (; counts=[1, 2, 3], weights=[0.5, 1.0, 1.5])
    counted = compile_state_transition(S.phase, S.counted!, (; X0, table, scale);
        hints=(; total=0.0), outputs=(:total,))
    @test run!(counted) == (; total=16.0)
    counted_source = jax_source(counted; data=(:table,))
    counted_single = jax_source(counted; data=(:table,), float_type=Float32)
    @test occursin("_check_data(\"table\", table, (\"record\", ((\"counts\", (\"numbers\", \"int64\", 1)), " *
        "(\"weights\", (\"numbers\", \"float64\", 1)),)), strict=False)", counted_source)
    # An integer scalar becomes a static one, as `int(1.5)` is 1. A module without data has no word of them.
    @test occursin("_check_data(\"k\", k, (\"numbers\", \"int64\", 0), strict=False)", data_source)
    # A kernel's own name for the data is not the caller's, who is told of the entry by the method's name.
    weigh = ReactiveKernelMethods.PureKernel(S.weighted; have=(:x, :weights), want=:result,
        types=(; x=Float64, weights=Vector{Int64}))
    renamed = compile_state_transition(S.phase, S.renamed!, (; X0, counts=[1, 2], scale);
        bindings=(; weigh), hints=(; total=0.0), outputs=(:total,))
    @test run!(renamed) == (; total=4.5)
    renamed_source = jax_source(renamed; data=(:counts,))
    @test occursin("_check_data(\"counts\", counts, (\"numbers\", \"int64\", 1), strict=False)", renamed_source)
    rowed = compile_state_transition(S.phase, S.rowed!, (; X0, rows=[[1, 2], [3]], scale);
        hints=(; n=2, total=0.0), outputs=(:total,))
    @test run!(rowed) == (; total=3.0)
    rowed_source = jax_source(rowed; data=(:rows,))
    @test occursin("    rows = _check_data(\"rows\", rows, (\"rows\", (\"numbers\", \"int64\", 1)), strict=False)",
        rowed_source)
    shifted = compile_state_transition(S.phase, S.shifted!, (; X0, shift=1, step=2, moves=(; by=3), scale);
        hints=(; recorded=0.0), outputs=(:moved, :stepped, :recorded))
    @test run!(shifted) == (; moved=2.5, stepped=6.0, recorded=4.5)
    shifted_source = jax_source(shifted; data=(:shift, :step, :moves))
    for name in ("shift", "step")
        @test occursin("_check_data(\"$name\", $name, (\"numbers\", \"int64\", 0), strict=False)", shifted_source)
    end
    @test !occursin("_check_data", source)

    X1 = reshape(collect(1.0:12.0), 3, 4)
    repeated = compile_state_transition(S.phase, S.repeated!, (; X0=X1, scale);
        hints=(; A=zeros(3), col=zeros(3)), outputs=(:A, :col))
    @test run!(repeated) == (; A=fill(1.5, 3), col=[4.0, 5.0, 6.0])
    repeated_source = jax_source(repeated)
    @test repeated_source isa String
    # With data declared, the calls of kernels that read no data emit as before.
    repeated_data_source = jax_source(repeated; data=(:scale,))
    @test occursin("DATA = (\"scale\",)", repeated_data_source)
    # In double precision a floating-point scalar is not cast, and in single precision it is.
    @test !occursin("_check_data(\"scale\"", repeated_data_source)
    @test occursin("_check_data(\"scale\", scale, (\"numbers\", \"float64\", 0, \"float32\"), strict=False)",
        jax_source(repeated; data=(:scale,), float_type=Float32))

    # Literal locals are static as well, also for a bound kernel that declares
    # `Int64` arguments.
    tiled = ReactiveKernelMethods.PureKernel(S.tiles; have=(:seed, :n, :d, :depth), want=:result,
        types=(; seed=Int64, n=Int64, d=Int64, depth=Int64))
    literal = compile_state_transition(S.phase, S.literal_sized!, (; X0, seed=7);
        bindings=(; tiled), hints=(; L=zeros(3, 2), T=zeros(9, 2)), outputs=(:L, :T))
    @test run!(literal) == (; L=zeros(3, 2), T=fill(7.0, 9, 2))
    literal_source = jax_source(literal)
    @test literal_source isa String

    # The segment's variates, bound in a closed method, emit inline: the same
    # tapes as `nuts_variates`.
    draws = ((7, 1), (123456789, 40))
    reference = [nuts_variates(seed, t, 2, 3, 3) for (seed, t) in draws]
    draw = compile_state_transition(S.phase, S.draw!, (; X0, seed=7, t=1);
        bindings=(; variates=nuts_variates_kernel()), hints=(; tape=reference[1]),
        outputs=(:normals, :directions, :leaves, :doublings))
    native = run!(draw)
    @test all(i -> isequal(native[i], reference[1][i]), 1:4)
    draw_source = jax_source(draw)
    @test draw_source isa String

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to trace the emitted sizes in JAX"
    else
        mktempdir() do dir
            write(joinpath(dir, "static_sizes.py"), source)
            write(joinpath(dir, "data_sizes.py"), data_source)
            write(joinpath(dir, "fixed_sizes.py"), fixed_source)
            write(joinpath(dir, "aliased_sizes.py"), aliased_source)
            write(joinpath(dir, "mixed_sizes.py"), mixed_source)
            write(joinpath(dir, "mixed_loop_sizes.py"), mixed_loop_source)
            write(joinpath(dir, "mixed_branch_sizes.py"), mixed_branch_source)
            write(joinpath(dir, "bundled_branch_sizes.py"), bundled_source)
            write(joinpath(dir, "counted_data.py"), counted_source)
            write(joinpath(dir, "counted_single.py"), counted_single)
            write(joinpath(dir, "shifted_data.py"), shifted_source)
            write(joinpath(dir, "renamed_data.py"), renamed_source)
            write(joinpath(dir, "rowed_data.py"), rowed_source)
            write(joinpath(dir, "repeated_sizes.py"), repeated_source)
            write(joinpath(dir, "repeated_data_sizes.py"), repeated_data_source)
            write(joinpath(dir, "literal_sizes.py"), literal_source)
            write(joinpath(dir, "variates_draw.py"), draw_source)
            open(joinpath(dir, "variates_expected.py"), "w") do io
                println(io, "DRAWS = ", repr(collect(draws)))
                println(io, "TAPES = [", join(("(" * join(map(_variates_py, tapes), ", ") * ")" for tapes in reference), ", "), "]")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "jax_static_sizes.py")) $dir`; stdout, stderr))
        end
    end
end
