# Ordinary Julia in updates, and records in states. Every case states its
# expected value, and runs on the interpreter, as native Julia and under JAX.
using Test, ReactiveKernelMethods, LinearAlgebra

module UpdateSyntax
using ReactiveKernelMethods: @kernel
using LinearAlgebra
import ReactiveKernels

@kernel point(q, p, target) = begin
    logdensity, gradient = target(q)
    energy = dot(p, p) / 2 - logdensity
end
@kernel leapfrog!(z; stepsize) = begin
    z.p = z.p .+ (stepsize / 2) .* z.gradient
    z.q = z.q .+ stepsize .* z.p
    z.p = z.p .+ (stepsize / 2) .* z.gradient
end

# ---- arguments, defaults and values --------------------------------------
@kernel average(m; rate=0.5) = begin
    scaled = rate * m
    fit!(x) = begin
        m += x
    end
    literal!() = fit!(2.0)
    expression!() = fit!(m / 2)
    default!() = fit!(scaled)
end
@kernel double_step!(z; stepsize) = begin
    leapfrog!(z; stepsize=2stepsize)
end
@kernel passed_step!(z; step_f, stepsize) = begin
    step_f(z; stepsize)
end
@kernel returned(a, b) = begin
    gap(k) = a - k * b
    grow!(d) = begin
        a += d
        return a < 3
    end
    value!() = begin
        a = gap(2.0)
    end
    condition!() = begin
        if grow!(a)
            a += 100
        end
    end
    both!() = begin
        a = grow!(b) && gap(1.0) > 0 ? gap(3.0) : a
    end
end

# ---- control flow --------------------------------------------------------
@kernel flow(a, go, n, X) = begin
    bump!() = begin
        a += 1
    end
    and_call!() = begin
        go && bump!()
    end
    leave!() = begin
        go || return
        a += 1
    end
    stop!() = begin
        for _ in 1:n
            a += 1
            a > 3 && break
        end
    end
    skip!() = begin
        for i in 1:n
            isodd(i) && continue
            a += i
        end
    end
    leave_loop!() = begin
        for i in 1:n
            a += i
            a > 4 && return
        end
        a = -a
    end
    tail!() = begin
        for i in 2:n
            a += i
        end
    end
    longer!() = begin
        for _ in 1:(n + 1)
            a += 1
        end
    end
    columns!() = begin
        for x in eachcol(X)
            a += x[1] * x[2]
        end
    end
end

# ---- records -------------------------------------------------------------
@kernel hmc!(z; uniform, stepsize, n) = begin
    z0 = copy(z)
    for _ in 1:n
        leapfrog!(z; stepsize)
    end
    accepted = log(uniform) < z0.energy - z.energy
    accepted || copy!(z, z0)
    return accepted
end
@kernel aliased_hmc!(z; uniform, stepsize, n) = begin
    z0 = z
    for _ in 1:n
        leapfrog!(z; stepsize)
    end
    log(uniform) < z0.energy - z.energy || copy!(z, z0)
end
@kernel refreshed_hmc!(z; noise, uniform, stepsize, n) = begin
    z.p = 2 .* noise
    accepted = hmc!(z; uniform, stepsize, n)
    return accepted
end
@kernel midpoint!(z; stepsize, n) = begin
    q0, p0 = map(copy, (z.q, z.p))
    for _ in 1:n
        (; p, gradient) = z
        z.q = q0 .+ (stepsize / 2) .* p
        z.p = p0 .+ (stepsize / 2) .* gradient
    end
    z.q = 2 .* z.q .- q0
    z.p = 2 .* z.p .- p0
end
@kernel two_ends(q, p, stepsize, target) = begin
    init = point(q, p, target)
    fwd = deepcopy(init)
    bwd = deepcopy(init)
    gap = fwd.energy - bwd.energy
    extend!() = begin
        leapfrog!(fwd; stepsize)
        leapfrog!(bwd; stepsize=-stepsize)
    end
end
@kernel swapped(a, b) = begin
    swap!() = begin
        a, b = b, a
    end
    bank_swap!() = begin
        a[1], a[2] = a[2], a[1]
    end
    set_entry!() = begin
        a[2] = a[1] + b[1]
    end
end
# `total` follows from `a`: both values below are those held before the line.
@kernel dependent(a, c, d) = begin
    total = sum(a)
    old_total!() = begin
        a, c = 2 .* d, total + 1
    end
    set_total!() = begin
        total, a = 2 * c, 2 .* d
    end
end
@kernel moments(a, x) = begin
    sd = sqrt(a.var)
    push!() = begin
        n = a.n + 1
        d = x - a.mu
        a = (; n, mu=a.mu + d / n, var=a.var + (d * d - a.var) / n)
    end
end
# One column of totals per bin. Each column of a batch goes to the bin it
# names, in order, and several columns can name the same bin.
@kernel binned(total, bin, value) = begin
    add_columns!() = begin
        for k in eachindex(bin)
            total[:, bin[k]] += value[:, k]
        end
    end
    reflect_columns!() = begin
        for k in eachindex(bin)
            total[:, bin[k]] = 2 .* value[:, k] .- total[:, bin[k]]
        end
    end
end
# A function given in `bindings` can name its results: here `curve`, an
# exponential with its slope. Each named result is one number of the update.
ReactiveKernels.@kernel exponential(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
end
# The tangent of a curve at x, read at 1. The curve is a function the kernel is given.
ReactiveKernels.@kernel tangent(x, rate, curve) = begin
    r = curve(x, rate)
    line = r.value + r.slope * (1 - x)
end
@kernel traced(x, rate, y) = begin
    by_field!() = begin
        r = curve(x, rate)
        y = r.value + 2 * r.slope
    end
    by_name!() = begin
        (; value, slope) = curve(x, rate)
        y = value + 2 * slope
    end
    in_expression!() = begin
        y = curve(x, rate).value + 1
    end
    # `tangent` is given the function. Each call has the value of its statement.
    passed_on!() = begin
        y = tangent(x, rate, curve)
    end
    passed_on_twice!() = begin
        y = tangent(x, rate, curve)
        x += 0.5
        y += tangent(x, rate, curve)
    end
    unnamed_argument!() = begin
        y = tangent(x + 0.5, rate, curve)
    end
end
@kernel touched(x, rate, y) = begin
    t = tangent(x, rate, curve)
    r = curve(x, rate)
    from_kernel!() = begin
        y = t.line
    end
    from_equation!() = begin
        y = r.value + r.slope * (1 - x)
    end
end

# ---- refused, with the supported way to write it -------------------------
@kernel endless(a) = begin
    start!(d) = begin
        d > 0 && start!(d - 1)
        a += 1
    end
    step!() = start!(3)
end
end

module UpdateSyntaxPlain
quadratic(q) = (-sum(abs2, q) / 2, -q)
energy(q, p) = sum(abs2, p) / 2 - quadratic(q)[1]
function leapfrog(q, p, h)
    p = p .+ (h / 2) .* quadratic(q)[2]
    q = q .+ h .* p
    q, p .+ (h / 2) .* quadratic(q)[2]
end
function trajectory(q, p, h, n)
    for _ in 1:n
        q, p = leapfrog(q, p, h)
    end
    q, p
end
function hmc(q, p, u, h, n)
    x, v = trajectory(q, p, h, n)
    accepted = log(u) < energy(q, p) - energy(x, v)
    accepted ? (x, v, energy(x, v), true) : (q, p, energy(q, p), false)
end
function midpoint(q0, p0, h, n)
    q, p = q0, p0
    for _ in 1:n
        q, p = q0 .+ (h / 2) .* p, p0 .+ (h / 2) .* quadratic(q)[2]
    end
    2 .* q .- q0, 2 .* p .- p0
end
end

isapprox_record(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(map(isapprox, values(a), values(b)))
isapprox_record(a, b) = isapprox(a, b; atol=1e-14)

_python(x::Bool) = x ? "True" : "False"
_python(x::Integer) = "np.int64($x)"
_python(x::AbstractFloat) = "np.float64($(repr(Float64(x))))"
_python(x::AbstractVector) = "np.array([$(join(map(_python, x), ","))])"
_python(x::AbstractMatrix) = "np.array([$(join(map(_python, eachrow(x)), ","))])"
_python(x::NamedTuple) = "($(join(map(_python, values(x)), ","))$(isempty(x) ? "" : ","))"
# Emitted JAX returns a tuple of outputs, with a record as a dictionary.
_python_output(x) = _python(x)
_python_output(x::NamedTuple) = "{$(join(("\"$k\": $(_python_output(v))" for (k, v) in pairs(x)), ", "))}"

@testset "Updates and states take ordinary Julia" begin
    S, P = UpdateSyntax, UpdateSyntaxPlain
    q, p, h = [0.25, -0.5], [1.0, 0.5], 0.125
    calls = Ref(0)
    target(x) = (calls[] += 1; P.quadratic(x))
    bindings, hints = (; target), (; logdensity=0.0, gradient=q)
    phase = (; q, p)
    twice = P.leapfrog(q, p, 2h)
    fwd, bwd = P.leapfrog(q, p, h), P.leapfrog(q, p, -h)
    X = [1.0 2.0; 3.0 4.0]
    flow = (; a=0.0, go=true, n=10, X)
    moved, stayed = P.hmc(q, p, 0.5, h, 3), (q, p, P.energy(q, p), false)
    mid = P.midpoint(q, p, h, 4)
    record = (; n=2.0, mu=1.0, var=0.5)
    updated = (; n=3.0, mu=1.0 + 2.0 / 3.0, var=0.5 + (4.0 - 0.5) / 3.0)
    # Bin 2 receives 1e16, 1, -1e16 and 1 in the first row: their sum is 1 only in this order.
    binned = (; total=zeros(2, 3), bin=[2, 1, 2, 2, 3, 2], value=[1e16 3.0 1.0 -1e16 5.0 1.0; 1.0 5.0 -1e16 1.0 3.0 1e16])
    curve = PureKernel(S.exponential; have=(:x, :rate), want=(; value=:value, slope=:slope))
    traced(update; state=S.traced) = compile_state_transition(state, update, (; x=0.5, rate=1.5, y=0.0); bindings=(; curve), outputs=(:y,))
    # name => (compiled transition, expected outputs, target calls)
    owned(state, update, inputs, outputs) = compile_state_transition(state, update, inputs; outputs)
    free(update, inputs, outputs; more=(;)) = compile_state_transition(S.point, update, inputs;
        bindings=(; bindings..., more...), hints, outputs)
    cases = [
        "literal_argument" => (owned(S.average, :literal!, (; m=1.0), (:m,)), (3.0,), 0),
        "expression_argument" => (owned(S.average, :expression!, (; m=1.0), (:m,)), (1.5,), 0),
        "default_input" => (owned(S.average, :default!, (; m=1.0), (:m,)), (1.5,), 0),
        "given_default" => (owned(S.average, :default!, (; m=1.0, rate=2.0), (:m,)), (3.0,), 0),
        "expression_keyword" => (free(S.double_step!, (; phase..., stepsize=h), (:q, :p)), twice, 2),
        "passed_update" => (free(S.passed_step!, (; phase..., stepsize=h), (:q, :p); more=(; step_f=S.leapfrog!)), fwd, 2),
        "value_method" => (owned(S.returned, :value!, (; a=1.0, b=0.25), (:a,)), (0.5,), 0),
        "update_condition" => (owned(S.returned, :condition!, (; a=1.0, b=0.25), (:a,)), (102.0,), 0),
        "update_condition_false" => (owned(S.returned, :condition!, (; a=2.0, b=0.25), (:a,)), (4.0,), 0),
        "short_circuit" => (owned(S.returned, :both!, (; a=1.0, b=0.25), (:a,)), (0.5,), 0),
        "and_call" => (owned(S.flow, :and_call!, flow, (:a,)), (1.0,), 0),
        "and_call_false" => (owned(S.flow, :and_call!, (; flow..., go=false), (:a,)), (0.0,), 0),
        "early_return" => (owned(S.flow, :leave!, flow, (:a,)), (1.0,), 0),
        "early_return_taken" => (owned(S.flow, :leave!, (; flow..., go=false), (:a,)), (0.0,), 0),
        "break" => (owned(S.flow, :stop!, flow, (:a,)), (4.0,), 0),
        "break_unused" => (owned(S.flow, :stop!, (; flow..., n=2), (:a,)), (2.0,), 0),
        "continue" => (owned(S.flow, :skip!, (; flow..., n=5), (:a,)), (6.0,), 0),
        "return_in_loop" => (owned(S.flow, :leave_loop!, flow, (:a,)), (6.0,), 0),
        "return_after_loop" => (owned(S.flow, :leave_loop!, (; flow..., n=2), (:a,)), (-3.0,), 0),
        "range_from_two" => (owned(S.flow, :tail!, (; flow..., n=4), (:a,)), (9.0,), 0),
        "range_empty" => (owned(S.flow, :tail!, (; flow..., n=1), (:a,)), (0.0,), 0),
        "range_expression" => (owned(S.flow, :longer!, (; flow..., n=4), (:a,)), (5.0,), 0),
        "each_column" => (owned(S.flow, :columns!, flow, (:a,)), (11.0,), 0),
        "copy_accept" => (free(S.hmc!, (; phase..., uniform=0.5, stepsize=h, n=3), (:q, :p, :energy, :accepted)), moved, 4),
        # exp(-energy error) < 1 for this start, so a uniform of 2 rejects.
        "copy_reject" => (free(S.hmc!, (; phase..., uniform=2.0, stepsize=h, n=3), (:q, :p, :energy, :accepted)), stayed, 4),
        # A supplied density and gradient save the first target call, also through a copy.
        "supplied_fields" => (free(S.hmc!, (; phase..., logdensity=P.quadratic(q)[1], gradient=P.quadratic(q)[2],
            uniform=2.0, stepsize=h, n=3), (:q, :p, :energy, :accepted)), stayed, 3),
        # The update writes p before it reads it, so the transition does not ask for it.
        "written_input" => (free(S.refreshed_hmc!, (; q, noise=p ./ 2, uniform=0.5, stepsize=h, n=3), (:q, :p, :energy, :accepted)), moved, 4),
        "alias_accept" => (free(S.aliased_hmc!, (; phase..., uniform=0.5, stepsize=h, n=3), (:q, :p, :energy)), moved[1:3], 4),
        "alias_reject" => (free(S.aliased_hmc!, (; phase..., uniform=2.0, stepsize=h, n=3), (:q, :p, :energy)), stayed[1:3], 4),
        "unpacked_fields" => (free(S.midpoint!, (; phase..., stepsize=h, n=4), (:q, :p)), mid, 4),
        "owned_points" => (compile_state_transition(S.two_ends, :extend!, (; phase..., stepsize=h);
            bindings, hints=(; init=hints), outputs=(:gap,)), (P.energy(fwd...) - P.energy(bwd...),), 3),
        "swap" => (owned(S.swapped, :swap!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:a, :b)), ([3.0, 4.0], [1.0, 2.0]), 0),
        "swap_entries" => (owned(S.swapped, :bank_swap!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:a,)), ([2.0, 1.0],), 0),
        "set_entry" => (owned(S.swapped, :set_entry!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:a,)), ([1.0, 4.0],), 0),
        "column_sum" => (owned(S.binned, :add_columns!, binned, (:total,)), ([3.0 1.0 5.0; 5.0 0.0 3.0],), 0),
        "column_from_itself" => (owned(S.binned, :reflect_columns!, binned, (:total,)), ([6.0 2.0 10.0; 10.0 0.0 6.0],), 0),
        # value + 2 slope = (1 + 2 rate) exp(rate x) = 4 exp(0.75)
        "results_by_field" => (traced(:by_field!), (4 * exp(0.75),), 0),
        "results_by_name" => (traced(:by_name!), (4 * exp(0.75),), 0),
        # value + slope (1 - x) = (1 + rate (1 - x)) exp(rate x) = 1.75 exp(0.75)
        "results_in_kernel" => (traced(:from_kernel!; state=S.touched), (1.75 * exp(0.75),), 0),
        "results_in_equation" => (traced(:from_equation!; state=S.touched), (1.75 * exp(0.75),), 0),
        "function_passed_on" => (traced(:passed_on!), (1.75 * exp(0.75),), 0),
        # at x = 1 the tangent is read where it touches: exp(1.5)
        "function_passed_on_twice" => (traced(:passed_on_twice!), (1.75 * exp(0.75) + exp(1.5),), 0),
        "old_values" => (owned(S.dependent, :old_total!, (; a=[1.0, 2.0], c=5.0, d=[3.0, 4.0]), (:a, :c, :total)), ([6.0, 8.0], 4.0, 14.0), 0),
        "written_field" => (owned(S.dependent, :set_total!, (; a=[1.0, 2.0], c=5.0, d=[3.0, 4.0]), (:a, :total)), ([6.0, 8.0], 10.0), 0),
        "record_value" => (owned(S.moments, :push!, (; a=record, x=3.0), (:a, :sd)), (updated, sqrt(updated.var)), 0),
    ]
    @test calls[] == 0
    @testset "$name" for (name, (s, expected, n)) in cases
        native = prepare_julia(s)
        calls[] = 0
        @test all(map(isapprox_record, values(run!(s)), expected))
        @test calls[] == n
        @test all(map(isapprox_record, values(transition!(native)), expected))
        @test calls[] == 2n
    end
    @test_throws r"start!.*(recursi|calls itself)" compile_state_transition(S.endless, :step!, (; a=1.0); outputs=(:a,))
    @test_throws r"curve returns the record \(; value, slope\); give it a name of its own" traced(:in_expression!)
    @test_throws r"tangent is given a function of `bindings`; give its other arguments by name" traced(:unnamed_argument!)
    @test_throws r"missing phase-point input p" free(S.hmc!, (; q, uniform=0.5, stepsize=h, n=3), (:q,))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run these updates under JAX"
    else
        mktempdir() do dir
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "import numpy as np\nCASES = (")
                for (name, (s, expected, _)) in cases
                    write(joinpath(dir, "case_$name.py"), jax_source(s))
                    println(io, "    (\"$name\", ", _python(s.inputs), ", (", map(x -> _python_output(x) * ", ", expected)..., ")),")
                end
                println(io, ")")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "update_syntax.py")) $dir`; stdout, stderr))
        end
    end
end
