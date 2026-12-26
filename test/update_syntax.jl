# Ordinary Julia in updates, and records in states. Every case states its
# expected value, and runs on the interpreter, as native Julia and under JAX.
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernels

module UpdateSyntax
using ReactiveKernelMethods: @kernel, _own_value
using ReactiveKernels: @traceable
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
    stop_between!() = begin
        for i in 1:n
            a += i
            a > 4 && break
            a += 10
        end
    end
    skip_and_stop!() = begin
        for i in 1:n
            isodd(i) && continue
            a += i
            a > 5 && break
        end
    end
    skip!() = begin
        for i in 1:n
            isodd(i) && continue
            a += i
        end
    end
    # Over several ranges `continue` goes to the next round of the last one, as in Julia.
    skip_in_nest!() = begin
        for i in 1:n, j in 1:3
            go && iseven(i + j) || continue
            a += i * j
        end
    end
    # `small &= x` is `small = small & x`, and `|=` is the same with `|`.
    every_and_some!() = begin
        small = true
        large = false
        for i in 1:n
            small &= i < 3
            large |= i > 3
        end
        a += (small ? 1.0 : 0.0) + (large ? 2.0 : 0.0)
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
# Steps with a fixed-point solve. The solve does not read the gradient, which
# is still current after it only if its first round ended it. After a step that
# fails it is not, but then no other step reads it.
@kernel solved_step!(z; stepsize, rounds, tolerance) = begin
    z.p = z.p .+ stepsize .* z.gradient
    q0 = copy(z.q)
    settled = false
    for _ in 1:rounds
        q = q0 .+ stepsize .* z.p ./ (1 .+ abs2.(z.q))
        settled = maximum(abs.(q .- z.q)) <= tolerance
        settled && break
        z.q = q
    end
    settled || return false
    z.p = z.p .+ stepsize .* z.gradient
    return true
end
@kernel solved_steps!(z; stepsize, n, rounds, tolerance) = begin
    for _ in 1:n
        solved_step!(z; stepsize, rounds, tolerance) || return false
    end
    return true
end
# The same without the solve: the loop over the steps is the only one.
@kernel guarded_step!(z; stepsize, limit) = begin
    z.p = z.p .+ stepsize .* z.gradient
    z.q = z.q .+ stepsize .* z.p
    maximum(abs.(z.q)) < limit || return false
    z.p = z.p .+ stepsize .* z.gradient
    return true
end
@kernel guarded_steps!(z; stepsize, n, limit) = begin
    for _ in 1:n
        guarded_step!(z; stepsize, limit) || return false
    end
    return true
end
@kernel guarded_trajectory!(z; stepsize, n, limit) = begin
    kept = guarded_steps!(z; stepsize, n, limit)
    return kept
end
# As a statement `doubled!(scale)` would be an update call. After `return` it is
# the Julia function's value. ReactiveKernels takes a call of a name with `!`
# for a write into its first argument and refuses one into an input since
# 0.2.305, so the argument here is a value that the statement makes itself.
@traceable doubled!(x) = 2 * x
@kernel scaled!(z; scale) = begin
    z.q = scale .* z.q
    return doubled!(1 * scale)
end
@kernel scaled_both!(z; scale) = begin
    twice = scaled!(z; scale)
    z.p = twice .* z.p
end
# Each line gives a function `f!` what the line itself makes. The front end gives those parts names of their own: the
# copy where the line calls a function of `bindings`, and a draw, a choice of the build and a method's value always.
@traceable width!(ends) = ends[2] - ends[1]
@traceable lent(v) = v
@traceable applied(f, v) = f(v)
@traceable raise_by!(f, v) = (v .= f.(v); v)
@traceable lower_by_it!(f, v) = (v .-= f.(v); v)
@traceable applied_in(r, v) = r.f(v)
const CHOICES = (applied, applied)
@kernel into_its_own(x, y, t, A, rng, w, order) = begin
    doubled_x() = begin
        return 2 .* x
    end
    copied!() = begin
        x = sort!(copy(x))
    end
    summed!() = begin
        t = sum(sort!(copy(x)))
    end
    multiplied!() = begin
        x = mul!(similar(x), A, x)
    end
    qualified!() = begin
        x = LinearAlgebra.mul!(similar(x), A, x)
    end
    drawn!() = begin
        y = sort!(randn(rng, length(x)))
    end
    multiplied_draw!() = begin
        y = mul!(similar(x), A, randn(rng, length(x)))
    end
    chosen!() = begin
        y = sort!(isnothing(w) ? copy(x) : copy(w))
    end
    returned!() = begin
        y = sort!(doubled_x())
    end
    # A view of what the line makes: a stream draws vectors, so this is how a line gets a matrix of draws.
    matrix_of_draws!() = begin
        A = lmul!(2.0, reshape(randn(rng, length(A)), 3, 3))
    end
    viewed!() = begin
        y = sort!(vec(doubled_x()))
    end
    viewed_choice!() = begin
        y = sort!(vec(isnothing(w) ? copy(x) : copy(w)))
    end
    viewed_by_module!() = begin
        y = sort!(Base.vec(copy(x)))
    end
    # `x[order]` is an array of its own, which the line makes before the draw.
    picked!() = begin
        y = mul!(x[order], A, randn(rng, length(x)))
    end
    # A function that writes into what `sum` gives it.
    columns!() = begin
        t = sum(c -> maximum(sort!(c)), eachcol(copy(A)))
    end
    drawn_columns!() = begin
        t = sum(c -> maximum(sort!(c)), eachcol(reshape(randn(rng, length(A)), 3, 3)))
    end
    chosen_value!() = begin
        y = sort!(isnothing(w) ? doubled_x() : copy(w))
    end
    # A function in a `do` block, also where the line calls a function of `bindings`.
    doubled_by_block!() = begin
        y = map(x) do v
            2v
        end
    end
    largest_by_block!() = begin
        t = sum(eachcol(copy(A))) do c
            maximum(sort!(c))
        end
    end
    bound_by_block!() = begin
        t = sum(same(x)) do v
            2v
        end
    end
    # `same` and `ends` are functions of `bindings`, and `lent` is one of the module. Of the methods, `given` returns what
    # it is given, and `doubled` a new array.
    given(v) = begin
        return v
    end
    doubled(v) = begin
        return 2 .* v
    end
    handed_back!() = begin
        y = sort!(same(x))
    end
    copied_back!() = begin
        y = sort!(copy(same(x)))
    end
    lent_back!() = begin
        y = sort!(lent(x))
    end
    copied_loan!() = begin
        y = sort!(copy(lent(x)))
    end
    given_back!() = begin
        y = sort!(given(x))
    end
    copied_gift!() = begin
        y = sort!(copy(given(x)))
    end
    new_value!() = begin
        y = sort!(doubled(x))
    end
    spread!() = begin
        t = width!(ends(x))
    end
    unshaped!() = begin
        made = sort!(randn(rng, length(x)))
        y = 2 .* made
    end
end
# What `lent` is given in each of these lines can be `x`, or a field of `values`, although one thing or another makes it look
# new: another round of a loop, another entry, another size than that of the example, the left side of an assignment.
@kernel hands_on(x, y, t, values, family) = begin
    found(v) = begin
        for i in 1:3
            if i > 1
                return v
            end
        end
        return 2 .* v
    end
    in_a_loop!() = begin
        y = sort!(found(x))
    end
    one_of_two!() = begin
        t = sum(v -> maximum(sort!(lent(v))), (2 .* x, x))
    end
    last_of_two!() = begin
        y = sort!(lent((2 .* x, x)[end]))
    end
    by_size!() = begin
        t = sum(v -> maximum(sort!(lent(length(v) == 3 ? 2 .* v : v))), (x, y))
    end
    by_kernel!() = begin
        y = sort!(doubled_if_three(x))
    end
    by_entry!() = begin
        t = begin
            lent(x)[1] = 0.0
            sum(x)
        end
    end
    by_name!() = begin
        y = sort!(lent(values[family.scale]))
    end
    # The run answers these conditions, and a method built with three entries runs with four.
    in_an_if!() = begin
        y = begin
            if length(x) == 4
                sort!(lent(x))
            end
            2 .* x
        end
    end
    behind_an_and!() = begin
        y = begin
            length(x) == 4 && sort!(lent(x))
            2 .* x
        end
    end
    counted(v) = begin
        n = length(v)
        if n == 4
            return v
        end
        return 2 .* v
    end
    by_its_count!() = begin
        y = sort!(counted(x))
    end
    picked(v, n) = begin
        if n == 4
            return v
        end
        return 2 .* v
    end
    by_a_count!() = begin
        y = sort!(picked(x, length(x)))
    end
    # Julia's own functions hand on an entry of a tuple too.
    by_a_sum!() = begin
        y = sort!(sum((x,)))
    end
    by_a_list!() = begin
        y = sort!(collect((x, y))[1])
    end
    by_reverse!() = begin
        y = sort!(reverse((x, y))[1])
    end
    by_a_map!() = begin
        y = sort!(map(v -> v, (x, y))[1])
    end
    by_a_dot!() = begin
        y = sort!(lent.((x, y))[1])
    end
    by_reduce!() = begin
        y = sort!(reduce((a, b) -> b, (x, y)))
    end
    by_fill!() = begin
        y = sort!(fill(x, 2)[1])
    end
    by_fields!() = begin
        y = sort!(collect(values)[1])
    end
    # The parser puts the keywords after a `;` in front of the other arguments.
    by_a_fold!() = begin
        t = foldl((a, b) -> a + maximum(sort!(lent(b))), (x, y); init=0.0)
    end
    by_its_start!() = begin
        y = sort!(reduce((a, b) -> b, (x, y); init=nothing))
    end
    by_two_functions!() = begin
        y = sort!(mapreduce(v -> v, (a, b) -> b, (x, y); init=nothing))
    end
    by_a_function!() = begin
        y = sort!((v -> v)(x))
    end
    by_dots!() = begin
        y = sort!((v -> max(v...))((x, y)))
    end
    # A function can stand inside another value, and what is called can be read from one.
    by_a_held_function!() = begin
        t = applied_in((; f=v -> sum(sort!(lent(v)))), x)
    end
    by_a_chosen_call!() = begin
        t = CHOICES[1](v -> sum(sort!(lent(v))), x)
    end
    # The first of two calls is given `x`, and the second a new array.
    by_two_calls!() = begin
        t = ((b, a) -> b(a) + b(2 .* a))(v -> sum(sort!(lent(v))), x)
    end
    by_a_dotted_call!() = begin
        t = sum((v -> sum(sort!(lent(v)))).((x, y)))
    end
    by_what_is_called!() = begin
        y = (v -> copy)(sort!(lent(x)))(y)
    end
    by_a_constant!() = begin
        y = sort!(Returns(x)(1))
    end
    # Only the types say that these hold an array of the text.
    by_a_typed_call!() = begin
        t = applied(v -> sum(sort!(lent(v[1]))), ntuple(i -> x, 2))
    end
    by_the_columns!() = begin
        t = applied(v -> sum(sort!(lent(v[1]))), collect(eachcol(reshape(x, 3, 1))))
    end
    by_a_later_round!() = begin
        t = let v = (2 .* x, 2 .* x), u = 0.0
            for i in 1:2
                u += sum(sort!(lent(v[1])))
                v = ntuple(j -> x, 2)
            end
            u
        end
    end
    by_a_definition!() = begin
        t = applied(v -> function (a) sum(sort!(lent(a))) end, x)
    end
    by_the_first_function!() = begin
        y = sort!(lent(mapreduce(Returns(x), (a, b) -> a, (2 .* x, 2 .* y))))
    end
    # Here a plain argument is written, and no value of a call.
    by_a_composed_one!() = begin
        t = sum((v -> sum(sort!(v))) ∘ (v -> vec(v)), (x, y))
    end
    by_a_first_one!() = begin
        y = foldl((a, v) -> (a .+= v; a), (x, y))
    end
    by_two_arguments!() = begin
        y = sort!((lent ∘ ((p, q) -> q))(2 .* x, x))
    end
    by_a_running_one!() = begin
        y = accumulate((a, v) -> (a .+= v; a), (x, y))[1]
    end
    by_a_typed_list!() = begin
        y = sort!(lent(Any[2 .* x, x][2]))
    end
    # This names the function that writes.
    by_a_composed_name!() = begin
        y = (sort! ∘ lent)(x)
    end
    # `bindings` has a function of this name of Julia's.
    by_a_bound_name!() = begin
        y = sort!(diff(x))
    end
    # The build decides this one, and the method takes no `x` with four entries.
    for_four!() = begin
        y = length(x) == 4 && t > 0 ? sort!(lent(x)) : 2 .* x
    end
    # Both entries are new.
    new_ones!() = begin
        t = sum(v -> maximum(sort!(lent(v))), (2 .* x, 3 .* x))
    end
    # A sum of two arrays is new, and so is what this function returns for each.
    new_entries!() = begin
        t = sum(sort!(sum((x, 2 .* x)))) + sort!(map(v -> 2 .* v, (x, x))[1])[1]
    end
    # Nothing is known of the type of what `s` is after the loop, and of what `applied` gives its function. `.+` makes a new
    # array of it.
    grown(v) = begin
        s = v
        for i in 1:2
            s = 2 .* s
        end
        return s
    end
    after_a_loop!() = begin
        y = sort!(grown(x) .+ 1)
    end
    of_no_type!() = begin
        t = applied(v -> sum(sort!(v .+ 1)), x)
    end
    folded!() = begin
        t = foldl((a, b) -> a + maximum(sort!(copy(b))), (x, 2 .* x); init=0.0)
    end
    joined!() = begin
        y = sort!((v -> +(v...))((x, 2 .* x)))
    end
    held_function!() = begin
        t = applied_in((; f=v -> sum(sort!(lent(v)))), 2 .* x)
    end
    by_a_composed_call!() = begin
        t = applied(lent(v -> sum(sort!(lent(v)))) ∘ (v -> copy(v)), x)
    end
    # The name around the function says which entry is taken.
    by_a_known_place!() = begin
        t = ((k, a, b) -> applied(v -> sum(sort!(lent((a, 2 .* b)[k]))), b))(2, y, x)
    end
    given_a_sum!() = begin
        t = applied(v -> sum(sort!(lent(v))), map((a, b) -> a + b, x, 2 .* x))
    end
    written_argument!() = begin
        t = sum(v -> sum(sort!(v)), (2 .* x, copy(x)))
    end
    # `copyto!` writes into its first argument.
    read_argument!() = begin
        y = copyto!.((zeros(3), zeros(3)), (x, 2 .* x))[2]
    end
    # The first argument has the name of a function of Julia's.
    named_as_julias!() = begin
        y = foldl((last, v) -> (copyto!(last, v); last), (x, 2 .* x); init=zeros(3))
    end
    lent_to_julias!() = begin
        y = foldl((last, v) -> (copyto!(last, lent(v)); last), (x, 2 .* x); init=zeros(3))
    end
    behind_a_function!() = begin
        y = (true ? raise_by! : lower_by_it!)(v -> 2v, copy(x))
    end
    # `foldl` gives `a` first `init`, and then what it returned.
    added_up!() = begin
        y = foldl((a, v) -> (a .+= v; a), (x, 2 .* x); init=zeros(3))
    end
    called_twice!() = begin
        t = ((b, a) -> b(copy(a)) + b(2 .* a))(v -> sum(sort!(lent(v))), x)
    end
    composed!() = begin
        t = sum((v -> sum(sort!(lent(v)))) ∘ (v -> copy(v)), (x, 2 .* x))
    end
end
# `parts[place.at]` is a field of `parts` where the build knows the name `place.at`, one entry where it is a whole number,
# and an array of its own where it holds indices.
@kernel picks_a_part(y, parts, place, A, rng) = begin
    sorted_part!() = begin
        y = sort!(parts[place.at])
    end
    part_before_a_draw!() = begin
        y = mul!(parts[place.at], A, randn(rng, length(y)))
    end
end
@kernel equations_of_its_own(x, t) = begin
    ordered = sort!(copy(x))
    turned = turn!(copy(same(x)))
    smallest!() = begin
        t = ordered[1]
    end
    last_one!() = begin
        t = turned[1]
    end
end
@kernel equation_of_what_is_given(x, t) = begin
    turned = turn!(same(x))
    last_one!() = begin
        t = turned[1]
    end
end
# The factor is computed once, and `F` twice.
@kernel updates_a_factor(A, v, w, t) = begin
    F = lowrankupdate!(cholesky(A), total_of(w) .* v)
    go!() = begin
        t = logdet(F)
        w = 2 .* w
        t += logdet(F)
    end
end
@traceable scaled_field(r) = r.n .* r.a
ReactiveKernels.@kernel reads_a_copy(x::Vector{Float64}, n::Float64) = begin
    y = scaled_field(_own_value((; a=x, n=n)))
end
@kernel doubled_draw(y, rng) = begin
    draw!() = begin
        y = doubled!(randn(rng, length(y)))
    end
end
@kernel solved_trajectory!(z; stepsize, n, rounds, tolerance) = begin
    settled = solved_steps!(z; stepsize, n, rounds, tolerance)
    return settled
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
    # Two fields that start from one value are two values, and a method can
    # take the fields of a named tuple that the calling method makes.
    add(u, v) = u .+ v
    ends_from!(start) = begin
        run = (; first=start, last=start)
        run = (; run.first, last=b)
        total = add(run.first, run.last)
    end
    ends!() = begin
        ends_from!(a)
    end
end
# `x[rows]` with a vector of indices reads those entries, rows or columns.
@kernel restricted(value, picked, tail) = begin
    evaluate!(; x, A, rows) = begin
        v = x[rows]
        B = A[rows, rows]
        value = dot(v, B * v)
        picked = A[rows, :]
        shifted = rows .+ 1
        w = x[shifted]
        tail = sum(w) + A[2, 1]
    end
end
# `x[rows] = v` with a vector of indices writes those entries, rows or columns,
# one after another: the last of two writes to one place stands.
@kernel placed(point) = begin
    place!(; entries, values, shift) = begin
        point[entries] = values
        point[entries] -= shift
    end
end
@kernel grid(A) = begin
    rows!(; picked, V) = begin
        A[picked, :] = V
    end
    columns!(; picked, V) = begin
        A[:, picked] = V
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
# A slice as an argument of a call and inside an expression, in a round that
# skips a slot. Each is read where it stands: the column of `mean` in the
# second line is the one held before that line replaces it, and a station
# named by two slots is moved twice.
@kernel stations(mean, total, station, mask, gradient, rate) = begin
    visit!() = begin
        for k in eachindex(station)
            mask[k] || continue
            i = station[k]
            total[k] = dot(gradient[:, k], mean[:, i])
            mean[:, i] = mean[:, i] .+ rate .* gradient[:, k]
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
# Twice that tangent. The kernel hands the curve it is given on to `tangent`.
ReactiveKernels.@kernel doubled_tangent(x, rate, curve) = begin
    line = tangent(x, rate, curve)
    doubled = 2 * line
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
    # `doubled_tangent` hands the function on to `tangent`.
    handed_on!() = begin
        y = doubled_tangent(x, rate, curve)
    end
    # An argument beside the function is any expression, as in a call without one.
    unnamed_argument!() = begin
        y = tangent(x + 0.5, rate, curve)
    end
    # The results of a function of `bindings` by position, in the order it names them.
    by_position!() = begin
        value, slope = curve(x, rate)
        y = value + 2 * slope
    end
    # A record of results whose call computes an argument first.
    shifted!() = begin
        r = curve(x + 0.5, rate)
        y = r.value + 2 * r.slope
    end
    # A kernel that is given the function and has two results: a record, read
    # by field, by name and by position.
    passed_by_field!() = begin
        t = tangent_at(x, rate, curve)
        y = t.line - t.height
    end
    passed_by_name!() = begin
        (; line, height) = tangent_at(x, rate, curve)
        y = line - height
    end
    passed_by_position!() = begin
        line, height = tangent_at(x, rate, curve)
        y = line - height
    end
    # `ahead` is no kernel of this module. It is given in `bindings`, as `curve` is.
    bound_and_given!() = begin
        r = ahead(x, rate, curve)
        y = r.value + 2 * r.slope
    end
end
# A kernel that the module defines and an update calls by name is the same
# thing as that kernel given in `bindings`: its several results are a record,
# read by field, by name or by position. `pair` returns the value and then the
# slope, and `slope_first` the slope and then the value.
ReactiveKernels.@kernel pair(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
    return value, slope
end
ReactiveKernels.@kernel slope_first(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
    return slope, value
end
# The tangent of a curve the kernel is given, with the height where it touches.
ReactiveKernels.@kernel tangent_at(x, rate, curve) = begin
    r = curve(x, rate)
    height = r.value
    line = height + r.slope * (1 - x)
    return line, height
end
# Half the tangent. Given in `bindings` as `tangent`, it is found before the module's.
ReactiveKernels.@kernel half_tangent(x, rate, curve) = begin
    r = curve(x, rate)
    line = (r.value + r.slope * (1 - x)) / 2
end
@kernel recorded(x, rate, y, at, rates) = begin
    by_field!() = begin
        r = pair(x, rate)
        y = r.value + 2 * r.slope
    end
    by_name!() = begin
        (; value, slope) = pair(x, rate)
        y = value + 2 * slope
    end
    by_position!() = begin
        value, slope = pair(x, rate)
        y = value + 2 * slope
    end
    # By position the order is the kernel's, and by name it does not matter.
    returned_by_position!() = begin
        slope, value = slope_first(x, rate)
        y = value + 2 * slope
    end
    returned_by_name!() = begin
        (; value, slope) = slope_first(x, rate)
        y = value + 2 * slope
    end
    # An argument is an expression, a path of an input record or a slice.
    expression!() = begin
        r = pair(x + 0.5, rate)
        y = r.value + 2 * r.slope
    end
    path!() = begin
        r = pair(at.x, at.rate)
        y = r.value + 2 * r.slope
    end
    slice!() = begin
        r = pair(x, rates[2])
        y = r.value + 2 * r.slope
    end
    # The record takes the results of a second call.
    twice!() = begin
        r = pair(x, rate)
        y = r.value
        r = pair(x + 0.5, rate)
        y += r.value
    end
end
# A sum over a generator. Its variables are names of the generator's own: `k`
# is no quantity of the method. `init` is Julia's keyword: what an empty range
# gives, and the value the terms are added to.
@kernel summed(total, A, v) = begin
    weigh!() = begin
        total = sum(v[k] * k for k in eachindex(v); init=0.5)
    end
    # Over two ranges, with a zero of the terms' type.
    weigh_columns!() = begin
        total = sum(A[a, k] * v[k] for a in axes(A, 1), k in eachindex(v); init=zero(eltype(v)))
    end
    # Only the terms that pass the condition.
    weigh_later!() = begin
        total = sum(v[k] * k for k in eachindex(v) if k > 1; init=0.5)
    end
    # The variable has the name of an input. In the term it is the variable,
    # and in the range, which Julia reads first, it would be the input.
    first_column!() = begin
        total = sum(A[v, 1] for v in axes(A, 1); init=0.0)
    end
    # The variable has the name of the input it runs over. The range, which
    # Julia reads first, is the input, and the term reads the variable.
    squares!() = begin
        total = sum(v * v for v in v; init=0.0)
    end
    # A value that the sum makes: the build has its type from the term at one
    # element of the range, and from `init`.
    halved!() = begin
        half = sum(v[k] / 2 for k in 1:length(v); init=0.0)
        total = half + 1
    end
    # A value that starts from a zero of the terms' type.
    centred!() = begin
        mean = sum(v[k] for k in eachindex(v); init=zero(eltype(v))) / length(v)
        total = sum(abs(x - mean) for x in v; init=zero(mean))
    end
    # Over an empty range this sum would be the integer.
    from_integer!() = begin
        total = sum(v[k] for k in eachindex(v); init=0)
    end
    # A function of `bindings` is called by the build, which a term is not.
    through_function!() = begin
        total = sum(curve(v[k]) for k in eachindex(v); init=0.0)
    end
end
# A comprehension over the values of an array is no kernel at every slice of
# an axis. It is one equation, which Julia owns as it owns a generator under
# `sum`, and its variable is its own.
@kernel squared(v, w) = begin
    square!() = begin
        w = [x^2 for x in v]
    end
end
@kernel given_to_julia(x, y) = begin
    go!() = begin
        y = exp(x, curve)
    end
end
# A kernel of the module with one result, called by its name. Its text and that of the update have a vector
# times a matrix of one row, and no value of the entry has the shape of either result.
ReactiveKernels.@kernel spread(x, y) = begin
    gap = x .- y
    outer = gap * transpose(gap)
    halved = outer ./ 2
end
@kernel spreads(x, y) = begin
    add!() = begin
        total = zero(x * transpose(x))
        added = spread(x, y)
        total = total .+ added
    end
end
# Twice a number: the function that the cases below give in `bindings` under
# the name of a value.
ReactiveKernels.@kernel three_doubled(x) = begin
    value = length(x) == 3 ? 2 .* x : x
end
ReactiveKernels.@kernel two_times(x) = begin
    value = 2 * x
end
# A value of the method that has the name of a function of `bindings`. Among
# the arguments of a call, an operator included, the name is the value. Where
# it is called it is the function. The cases give `bindings` the names `g`,
# `uturn`, `double`, `rate` and `later`.
@kernel named_as_function(a, y) = begin
    turns(p, q) = p * q < 0
    # The value is what an earlier statement assigned.
    assigned!() = begin
        g = a > 0
        flag = g | (a > 2)
    end
    # The join of two subtrees, in small: the result of the tests of a turn
    # has the name of the kernel that tests a turn by another rule.
    join!() = begin
        uturn = turns(a, a - 2)
        if a > 0
            uturn = uturn | turns(a, a - 3) | turns(a - 4, a)
        end
        flag = uturn
    end
    # The result of the function takes the function's name. The call calls
    # the function, and the name among the arguments after it is the result.
    called!() = begin
        double = double(a)
        y = double + 1
    end
    # `tangent` is handed the function `curve`, and the argument beside it is
    # a value with the name of another function.
    beside!() = begin
        rate = a + 0.5
        y = tangent(a, rate, curve)
    end
    # The name is read before the statement that assigns it: the value that an
    # earlier call left.
    carried!() = begin
        flag = later | (a > 2)
        later = a > 0
    end
end
# The value is an input.
@kernel input_named_as_function(a, g, y) = begin
    go!() = begin
        y = g + a
    end
end
# An update is given a value that has the name of a function of `bindings`,
# and writes that field before it reads its argument: the argument is the
# value at the call. The case gives `bindings` the name `rate`.
@kernel held_as_value(a, y) = begin
    redouble!(x) = begin
        rate = 2 * rate
        y = x + rate
    end
    go!() = begin
        rate = a + 0.5
        redouble!(rate)
    end
end
# A free update owns the names that it assigns. A call in it calls the function of that name all the same,
# as in an update of a state: a function of `bindings`, or a kernel of the module.
@kernel doubles_free!(state) = begin
    double = double(state.a)
    state.y = double + 1
end
# The call of the second round meets the value that the first round left.
@kernel doubles_free_twice!(state) = begin
    for _ in 1:2
        double = double(state.a) + 1
        state.a = double
    end
    state.y = state.a
end
# The name becomes the record of the kernel's two results.
@kernel pair_free!(state) = begin
    pair = pair(state.a, state.rate)
    state.y = pair.value + pair.slope
end
@kernel tangent_free!(state) = begin
    tangent_at = tangent_at(state.a, state.rate, curve)
    state.y = tangent_at.line - tangent_at.height
end
# A function of the module, called where `bindings` has none of that name.
trebled(x) = 3x
@kernel trebles_free!(state) = begin
    trebled = trebled(state.a)
    state.y = trebled
end
@kernel calls_own_names(a, rate, y) = begin
    once!() = begin
        doubles_free!(__self__)
    end
    twice!() = begin
        doubles_free_twice!(__self__)
    end
    pair!() = begin
        pair_free!(__self__)
    end
    tangent!() = begin
        tangent_free!(__self__)
    end
    trebles!() = begin
        trebles_free!(__self__)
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
@kernel handed_on(x, rate, y) = begin
    t = doubled_tangent(x, rate, curve)
    from_kernel!() = begin
        y = t.doubled
    end
end

# ---- banks ---------------------------------------------------------------
# A fixed number of values, addressed by an index that the update computes.
@kernel banked(a, x, v, depth, heights) = begin
    # x[1], ..., x[2^depth] combined as a balanced binary tree, one entry at a
    # time: at each height one partial result waits for its neighbour. Halving
    # the left operand makes the result depend on the shape of the tree.
    tree!() = begin
        value = x[1]
        moment = value .* v
        tree = (; value, moment)
        pending = Vector{typeof(tree)}(undef, heights)
        for leaf in 0:(2^depth - 1)
            value = x[leaf + 1]
            moment = value .* v
            tree = (; value, moment)
            level = 1
            rest = leaf
            while isodd(rest)
                left = pending[level]
                value = left.value / 2 + tree.value
                moment = left.moment ./ 2 .+ tree.moment
                tree = (; value, moment)
                level += 1
                rest = div(rest, 2)
            end
            pending[level] = tree
        end
    end
    # The same with heights counted from zero, read off the bits of the index.
    tree_from_zero!() = begin
        value = x[1]
        moment = value .* v
        tree = (; value, moment)
        pending = Vector{typeof(tree)}(undef, heights)
        for leaf in 0:(2^depth - 1)
            value = x[leaf + 1]
            moment = value .* v
            tree = (; value, moment)
            height = 0
            while isodd(leaf >> height)
                left = pending[height + 1]
                value = left.value / 2 + tree.value
                moment = left.moment ./ 2 .+ tree.moment
                tree = (; value, moment)
                height += 1
            end
            pending[height + 1] = (; value, moment)     # an entry given as it is computed
        end
    end
    # One field of an entry.
    field!() = begin
        tree!()
        level = depth + 1
        root_value = pending[level].value
        root_moment = pending[level].moment
    end
    # The same inside larger expressions, as a condition and as an update.
    field_inside!() = begin
        tree!()
        doubled = 2 .* pending[depth + 1].moment
        summed = sum(pending[depth + 1].moment) + pending[1 + depth].value
        beyond = depth > heights && pending[depth + 2].value > 0      # reads no entry
        if pending[depth + 1].value != 0
            pending[1].moment .+= pending[depth + 1].moment
            pending[1].value -= pending[1].value
        end
        first_value = pending[1].value
        first_moment = pending[1].moment
        added = first_moment .- doubled ./ 2
    end
    # Two declarations of one bank have to agree.
    declared_twice!() = begin
        rows = Vector{typeof(v)}(undef, depth)
        rows = Vector{typeof(v)}(undef, heights)
        rows[heights] = v
    end
    whole_inside!() = begin
        rows = Vector{typeof(v)}(undef, heights)
        rows[depth] = v
        v = 2 .* rows[depth]
    end
    # Entries of one value each: the rows of a matrix and the entries of a vector.
    backwards!() = begin
        rows = Vector{typeof(v)}(undef, heights)
        scales = Vector{typeof(a)}(undef, heights)
        for i in 1:heights
            rows[i] = i .* v
            scales[i] = i * a
        end
        folded = zero(a) .* v
        weight = zero(a)
        for j in 1:heights
            back = heights - j
            row = rows[back + 1]
            scale = scales[back + 1]
            folded = folded ./ 2 .+ row
            weight = weight / 2 + scale
        end
    end
    # An index is any expression for one entry.
    indexed!() = begin
        rows = Vector{typeof(v)}(undef, heights)
        scales = Vector{typeof(a)}(undef, heights)
        for i in 1:heights
            rows[heights + 1 - i] = i .* v
            scales[1 + div(2i, 2) - 1] = i * a
        end
        row = rows[2depth - 4]
        scale = scales[3]
    end
    last!() = begin
        rows = Vector{typeof(v)}(undef, heights)
        rows[end] = v
    end
    first!() = begin
        rows = Vector{typeof(v)}(undef, heights)
        rows[begin] = v
    end
    every!() = begin
        rows = Vector{typeof(v)}(undef, heights)
        rows[depth] = v
        v = rows[:]
    end
end
# The entries of a record of arrays that the caller gives.
@kernel given_draws(draws, k) = begin
    drawn = draws[k].position
    before = draws[k - 1].weight
    joined = 2 .* draws[k].position .+ before * draws[k + 1].weight
    entry!() = begin
        around = joined ./ 2
        z = 2 .* draws[k].position
        y = 2 * draws[k].weight
        last_drawn = draws[k + 1].position .+ drawn
    end
end
# A value with an equation that is stale when a loop starts, which every round
# makes current and which is read after the loop.
@kernel speeding(q, p, h, n, limit) = begin
    speed = sum(abs2, p)
    run!() = begin
        p = 2 .* p
        for _ in 1:n
            q = q .+ h .* p
            p = p .- h .* q
            speed > limit && break
        end
        out = speed
    end
end
@kernel banked_points(q, p, target, n) = begin
    init = point(q, p, target)
    keep!() = begin
        kept = Vector{typeof(init)}(undef, n)
    end
end

# ---- states inside a state ------------------------------------------------
# A state written once (`tally`) is held under a name. Its own fields are the
# holder's `<name>_<field>`; an input given where it is held names a quantity
# of the holder. Its updates are called on it, and its fields are read with a dot.
@kernel tally(n, total; scale=2.0) = begin
    mean = total / n
    fit!(x) = begin
        n += 1
        total += scale * x
    end
    empty!() = begin
        n = zero(n)
        total = zero(total)
    end
    refit!(x) = begin
        empty!()
        fit!(x)
    end
end
# A free update takes a held state as a record.
@kernel bump!(t, x) = begin
    t.total += x
end
@kernel two_tallies(count, amount, x) = begin
    whole = tally()
    large = tally(count, amount; scale=x)
    spread = whole.mean - large.mean
    see!() = begin
        fit!(whole, x)
        if x > 1
            fit!(large, whole.mean)
        end
    end
    # `empty!` invalidates the mean that `refit!` was called with.
    again!() = begin
        refit!(whole, whole.mean)
    end
    raise!() = begin
        bump!(whole, x)
    end
end
@kernel holder(x) = begin
    inside = tally()
    take!() = begin
        fit!(inside, x)
    end
end
@kernel holder_of_holder(x) = begin
    held = holder(x)
    deep!() = begin
        take!(held)
        take!(held)
    end
end
@kernel wrong_update(x) = begin
    held = tally()
    go!() = begin
        forget!(held, x)
    end
end

# ---- calls with keywords, and anonymous functions ------------------------
@traceable shifted(x; scale, by=0.0) = scale * x + by
@traceable combined(x, y; more=0.0) = x + 10y + 100more
@traceable weighted(u; scale, w) = scale * u * w
@kernel keyword_calls(x, y, scale, by) = begin
    grown = shifted(x; scale)
    from_equation!() = begin
        x = grown
    end
    short!() = begin
        x = shifted(x; scale)
    end
    long!() = begin
        x = shifted(x; scale=2scale, by=by)
    end
    inside!() = begin
        x = 1 + shifted(x; scale, by=x)
    end
    field!() = begin
        a = (; scale, by)
        x = shifted(x; a.scale, by=a.by)
    end
    mapped!() = begin
        y = map((u, w) -> weighted(u; scale, w), y, y)
    end
    # The function's own x hides the state's.
    hidden!() = begin
        y = map(x -> x * scale, y)
    end
    # Results that no input has the shape of.
    new_values!() = begin
        tripled = shifted.(y; scale=3.0)
        products = map((u, w) -> weighted(u; scale, w), y, tripled)
        total = sum(u -> u^2, products)
        x = total + shifted(x; scale)
    end
    bound!() = begin
        x = given(x; scale)
    end
    bound_inside!() = begin
        y = map(u -> given(u), y)
    end
end

# A named tuple written in the argument of a call is one value. The macro writes an equation for the argument too,
# which a function of `bindings` takes, so a text that has a function of the module alone is read the same way.
@traceable gap_of(ends, scale) = scale * (ends.high - ends.low)
@traceable widened(ends, by) = (; low=ends.low - by, high=ends.high + by)
@kernel record_calls(low, high, scale) = begin
    gap!() = begin
        scale = gap_of((; low=low, high=high), scale)
    end
    gap_short!() = begin
        scale = gap_of((; low, high), scale)
    end
    gap_plain!() = begin
        scale = gap_of((low=low, high=high), scale)
    end
    # The function returns a named tuple of numbers, which has a shape as `divrem(k, 2)` has one.
    widen!() = begin
        (; low, high) = widened((; low=low, high=high), scale)
    end
    # By name: the left side has another order than the function's result.
    widen_other_order!() = begin
        (; high, low) = widened((; low=low, high=high), scale)
    end
    widen_by_place!() = begin
        left, right = widened((; low=low, high=high), scale)
        scale = right - left
    end
    given_gap!() = begin
        scale = given((; low=low, high=high), scale)
    end
    given_moved!() = begin
        scale = given((; low=low - 1, high=2high), scale)
    end
end
# The same in an equation of a state.
@kernel record_equation(low, high, scale) = begin
    width = gap_of((; low, high), scale)
    take!() = begin
        scale = width
    end
    take_more!() = begin
        scale = width + 1
    end
end
@kernel record_equation_plain(low, high, scale) = begin
    width = gap_of((low=low, high=high), scale)
    take!() = begin
        scale = width
    end
end

# The arguments of a call are computed in Julia's order: from left to right, and
# those after a `;` last. A value that one of them has computed stays when a later
# one changes what it was computed from. The methods stand here once, for the state and for
# Julia, where they are functions inside one that has the fields as its variables.
const ORDER = quote
    tick!() = begin
        n += 1
        return 2n
    end
    weigh!(a; k, l=0.0) = begin
        x = a + 10k + 100l
    end
    weigh_defaults!(a=tick!(); k=tick!()) = begin
        x = a + 10k
    end
    # A default after the `;` can read an argument before it.
    weigh_read!(a=tick!(); k=2a) = begin
        x = a + 10k
    end
    # A default before the `;` reads the `n` of the state, and not the argument after it.
    weigh_outside!(a=2n; n=5.0) = begin
        x = a + 10n
    end
    update!() = weigh!(tick!(); k=tick!(), l=tick!())
    computed!() = weigh!(tick!(); k=3n)
    defaults!() = weigh_defaults!()
    default_reads!() = weigh_read!()
    default_outside!() = weigh_outside!()
    read_first!() = begin
        x = shifted(1.0n; scale=tick!())
    end
    # In a call with a keyword, a name that stands alone before the `;` is read when the call is made.
    read_by_call!() = begin
        x = shifted(n; scale=tick!())
    end
    read_by_comma!() = begin
        x = shifted(n, scale=tick!())
    end
    read_two_commas!() = begin
        x = shifted(1.0, by=n, scale=tick!())
    end
    read_beside!() = begin
        x = combined(n, tick!(); more=1.0)
    end
    read_in_order!() = begin
        x = combined(n, tick!())
    end
    read_keyword!() = begin
        x = shifted(1.0; by=n, scale=tick!())
    end
end
# The methods are spliced one by one. `= $ORDER` puts them in a block inside the block of the body, where the
# macro finds no method and takes the text for a kernel without methods.
@eval @kernel argument_order(n, x) = begin
    $(ORDER.args...)
end
@eval function julia_order(method, n, x)
    $(ORDER.args...)
    getfield((; update!, computed!, defaults!, default_reads!, default_outside!, read_first!, read_by_call!, read_by_comma!,
        read_two_commas!, read_beside!, read_in_order!, read_keyword!), method)()
    (x, n)
end
# The same in the header of a state, where a default can take `nothing` from one before it.
const HEADER = :(header_order(n, twice=2n, part=nothing; six=3twice, mine=part))
@eval @kernel $HEADER = begin
    add!() = begin
        n += isnothing(mine) ? six : 1.0
    end
end
@eval $(Expr(:call, :julia_header, HEADER.args[2:end]...)) = (n + (isnothing(mine) ? six : 1.0),)

# ---- what the build decides -----------------------------------------------
# A branch whose condition is known when the method is built has only its
# chosen arm built. `part` is `nothing` here and `fast` is given in `constants`,
# so the other arm of each of these could not be built.
@kernel choices(a, x, part, mean) = begin
    constant!() = begin
        if fast
            a += 1
        else
            a += sum(part)
        end
    end
    constant_value!() = begin
        a = fast ? a + 1 : a + sum(part)
    end
    absent!() = begin
        if isnothing(part)
            a += 2
        else
            a += sum(part.values)
        end
    end
    absent_value!() = begin
        a = isnothing(part) ? a + 2 : a + sum(part.values)
    end
    absent_return!() = begin
        isnothing(part) || return
        a += 3
    end
    type!() = begin
        a = mean isa Number ? a + mean : a + sum(mean)
    end
    size!() = begin
        if size(x, 1) > 0
            a += x[1]
        end
        length(x) == 0 && return
        a += 10
    end
    # A name that an update assigns is a value of the run, also where it is assigned from a size: the
    # build takes no knowledge from an assignment, and the branch on the name has both arms.
    named!() = begin
        d = size(x, 1)
        if d == 2
            a += d
        else
            a += 10
        end
    end
    # `size(x, 1) > 0` is decided at build and `a > 0` when the method runs.
    mixed!() = begin
        if size(x, 1) > 0 && a > 0
            a += 1
        end
        if length(x) == 0 && a > 100
            a += sum(part.values)
        end
    end
    # What a size decides holds for the sizes that decide it the same way. A
    # size compared with another size:
    longer!() = begin
        if length(x) < length(mean)
            a += mean[1]
        else
            a += x[1]
        end
    end
    # A write of one slice keeps the size of its array.
    sliced!() = begin
        x[1] = a + 4
        if size(x, 1) > 1
            a += x[1]
        end
    end
    # An array that the method gives a new value, and a value that it computes:
    # the build cannot test their sizes before the method runs.
    written!() = begin
        x = x .+ 1
        if size(x, 1) > 1
            a += x[1]
        end
    end
    computed!() = begin
        y = x .* mean
        if length(y) > 1
            a += y[2]
        end
    end
    # A literal `true` or `false` that a call gives is a value of the run in the update, which keeps
    # the branch on it.
    add(v; whole) = begin
        r = a + v[1]
        if whole
            r += v[2]
        end
        return r
    end
    literal!() = begin
        a = add(x; whole=true)
    end
    literal_other!() = begin
        a = add(x; whole=false)
    end
    # An argument left out whose default is `nothing` is `nothing` in the update. A literal `nothing`
    # as an argument is refused (`given_nothing!`): an update gives no name a value of the build.
    pick(v, extra=nothing) = begin
        r = isnothing(extra) ? sum(v) : sum(v) + sum(extra)
        return r
    end
    default!() = begin
        a = pick(x)
    end
    given_nothing!() = begin
        a = pick(x, nothing)
    end
    given_value!() = begin
        a = pick(x, x)
    end
end
# `constants=(; bucket=(; structured=true, baseline=false, rounds=3), family=(; scale=:log_scale))`
# fixes these fields. The other fields of `bucket` are values of the run.
# `prior` is `nothing` or a named tuple, and a name or a field can hold `nothing`.
@kernel parts(a, x, bucket, family, values, prior, n) = begin
    centering = isnothing(prior) ? nothing : prior.shift
    table!() = begin
        if bucket.structured
            a += sum(bucket.loading)
        else
            a += sum(bucket.dense)
        end
    end
    table_value!() = begin
        a = bucket.structured && !bucket.baseline ? a + bucket.weight : a - 1
    end
    # The size of a field of a record that is an input.
    field_size!() = begin
        if size(bucket.loading, 1) > 1
            a += bucket.loading[2]
        end
    end
    count!() = begin
        for _ in 1:bucket.rounds
            a += 1
        end
        a += bucket.rounds
    end
    field_name!() = begin
        a += sum(values[family.scale])
    end
    equation!() = begin
        if isnothing(centering)
            a += 1
        else
            a += centering
        end
    end
    # The same field through the receiver: what the equation fixed is fixed there too.
    equation_receiver!() = begin
        if isnothing(self.centering)
            a += 1
        else
            a += self.centering
        end
    end
    # An update gives no name `nothing`, as a name, as a field of a named tuple or under a condition
    # that the build decides: `names!`, `record!`, and `in_loop!` and `forwarded!` where `prior` is
    # `nothing`, are refused where the name would take it.
    names!() = begin
        frame = nothing
        total, extra = a + 1, nothing
        if !isnothing(prior)
            frame = (; shift=prior.shift)
            extra = prior.shift
        end
        a = isnothing(frame) ? total : total + frame.shift
        isnothing(extra) || (a += extra)
    end
    unit(k) = begin
        r = (; mean=x[k], shift=isnothing(prior) ? nothing : prior.shift, scale=isnothing(prior) ? x[k] : nothing)
        return r
    end
    record!() = begin
        u = unit(2)
        a = isnothing(u.shift) ? a + u.mean + u.scale : a + u.mean + u.shift
    end
    in_loop!() = begin
        for i in 1:n
            part = isnothing(prior) ? nothing : prior.shift
            a += isnothing(part) ? x[i] : part
        end
    end
    passed(v; shift=nothing, whole) = begin
        r = whole ? sum(v) : v[1]
        isnothing(shift) && return r
        return r + shift
    end
    forwarded!() = begin
        own = isnothing(prior) ? nothing : prior.shift
        a = passed(x; shift=own, whole=bucket.structured)
    end
    # Refused, each with the form to use instead.
    late!() = begin
        if a > 0
            frame = nothing
        else
            frame = x[1]
        end
        a += isnothing(frame) ? 1 : frame
    end
    changed!() = begin
        frame = x[1]
        for i in 1:n
            frame = nothing
        end
    end
    read_nothing!() = begin
        a += centering
    end
    field_of_nothing!() = begin
        a += prior.shift
    end
    fixed_assigned!() = begin
        flag = bucket.structured
        flag = a > 0
    end
end

# A value that the build fixed, before a step of the same call. Nothing that the step writes changes it, so
# the name in which the syntax pass holds what the call read stands for the value itself (`_hold!`).
@kernel fixed_beside_a_step(a, n, bucket) = begin
    counted!() = begin
        n += 1
        return 1.0n
    end
    before_keyword!() = begin
        a += shifted(bucket.rounds; scale=counted!())
    end
    keyword!() = begin
        a += shifted(a; by=bucket.rounds, scale=counted!())
    end
    operand!() = begin
        a += bucket.rounds * counted!()
    end
    choice!() = begin
        a += shifted(bucket.structured ? bucket.rounds : n; scale=counted!())
    end
    add!(v=shifted(a; by=bucket.rounds, scale=counted!())) = begin
        a += v
    end
    default!() = begin
        add!()
    end
end

# ---- a name that an update assigns is a value of the run -------------------
# The build takes no knowledge from an assignment. In each text below a name is assigned from a size,
# and is written again before the branch reads it, or its assignment does not run. While the build
# knew such a name it built the first arm alone. The branch is the run's: the method has both arms,
# and takes the one that Julia takes.
@kernel counts_up(n) = begin
    one_more!() = begin
        n += 1
    end
end
@kernel add_one!(t) = begin
    t.n += 1
end
# Another state of the same build writes the name.
@kernel sized_beside(a, xs) = begin
    go!() = begin
        n = length(xs)
        one_more!()
        if n == 3
            a += 1
        else
            a += 10
        end
    end
end
# A state that this one holds was given the name, and writes it.
@kernel sized_holding(a, xs, n) = begin
    counter = counts_up(; n)
    go!() = begin
        n = length(xs)
        one_more!(counter)
        if n == 3
            a += 1
        else
            a += 10
        end
    end
end
# A free update that is given the state whole writes it.
@kernel sized_whole(a, xs, n) = begin
    go!() = begin
        n = length(xs)
        add_one!(__self__)
        if n == 3
            a += 1
        else
            a += 10
        end
    end
end
# The assignment stands under a condition of the run, which is false at the example.
@kernel sized_late(a, xs, n, fresh) = begin
    go!() = begin
        if fresh
            n = length(xs)
        end
        if n == 3
            a += 1
        else
            a += 10
        end
    end
end
# The update that is handed the name assigns its parameter.
@kernel sized_stepped(a, xs) = begin
    step!(k) = begin
        k = k + 1
        if k == 3
            a += 1
        else
            a += 10
        end
    end
    go!() = begin
        m = length(xs)
        step!(m)
    end
end
# What an update does with the name of an argument. Each entry hands its update `a`, a value of the state.
@kernel raise_handed!(state) = begin
    state.a = state.a + 1
end
@kernel lose_free!(state, x) = begin
    x = x + state.a
end
@kernel give_free!(x) = begin
    x = x + 1
    return x
end
@kernel told(a, xs) = begin
    lose!(x) = begin
        x = x + 1
    end
    # The next round reads `total` for its own next value alone, and the sum is lost.
    total!(total, terms) = begin
        for i in eachindex(terms)
            total += terms[i]
        end
    end
    # The other arm reads the name, and no path leads there from the assignment.
    other_arm!(x) = begin
        if a > 0
            x = 2x
        else
            a = x
        end
    end
    use!(x) = begin
        x = x + 1
        a = 10x
    end
    round!(x) = begin
        for i in 1:3
            a += x
            x = 2x
        end
    end
    # The build cuts the arm that reads the name. The text is the same in every build, and so is the answer.
    cut!(x) = begin
        x = x + 1
        if isnothing(xs)
            a = x
        else
            a += 5
        end
    end
    give!(x) = begin
        x = x + 1
        return x
    end
    loses!() = begin
        lose!(a)
    end
    totals!() = begin
        total!(a, xs)
    end
    in_other_arm!() = begin
        other_arm!(a)
    end
    frees!() = begin
        lose_free!(__self__, a)
    end
    uses!() = begin
        use!(a)
    end
    rounds!() = begin
        round!(a)
    end
    cuts!() = begin
        cut!(a)
    end
    gives!() = begin
        a = give!(a)
    end
    gives_free!() = begin
        a = give_free!(a)
    end
    hands!() = begin
        raise_handed!(__self__)
    end
end
# What an update does with an entry of an argument, or by a copy onto it. A plain value is held in a copy, and
# a record that is handed whole is not.
@kernel mark_handed!(state) = begin
    state.xs[1] = 10state.a
end
@kernel mark_free!(v, by) = begin
    v[1] = 10by
end
@kernel told_parts(a, xs, ys) = begin
    mark!(v) = begin
        v[1] = 10a
    end
    # The next round reads an entry for the next entry alone.
    sum_up!(v) = begin
        for i in 2:length(v)
            v[i] += v[i - 1]
        end
    end
    onto!(to, from) = begin
        copy!(to, from)
    end
    # What the first statement gives the name is lost with the entry.
    start_anew!(v) = begin
        v = zero(v)
        v[1] = 10a
    end
    mark_and_sum!(v) = begin
        v[1] = 10a
        a = sum(v)
    end
    marked!(v) = begin
        v[1] = 10a
        return v
    end
    taken!(to, from) = begin
        copy!(to, from)
        return to
    end
    marks!() = begin
        mark!(xs)
    end
    sums_up!() = begin
        sum_up!(xs)
    end
    copies!() = begin
        onto!(xs, ys)
    end
    starts_anew!() = begin
        start_anew!(xs)
    end
    marks_free!() = begin
        mark_free!(xs, a)
    end
    marks_and_sums!() = begin
        mark_and_sum!(xs)
    end
    takes_marked!() = begin
        xs = marked!(xs)
    end
    takes_copied!() = begin
        xs = taken!(xs, ys)
    end
    marks_handed!() = begin
        mark_handed!(__self__)
    end
    # An update that is told what a function of Julia's hands on: it reads it, writes its own copy, or loses the write.
    add_all!(v) = begin
        a = a + sum(v)
    end
    adds_either!() = begin
        add_all!(ifelse(a > 0, xs, -ys))
    end
    adds_the_last!() = begin
        add_all!(oftype(xs, ys))
    end
    takes_marked_copy!() = begin
        xs = marked!(oftype(ys, xs))
    end
    marks_either!() = begin
        mark!(ifelse(a > 0, xs, ys))
    end
    # The update of `copies!`, told two records.
    copies_a_record!() = begin
        point = (; first=a, second=2a)
        other = (; first=3a, second=4a)
        onto!(point, other)
        a = point.first + point.second
    end
end
# An update that is told one of two named tuples. What it writes there is the caller's, so it has to be told the name.
@kernel add_second!(r, x) = begin
    x = x + r.second
    return x
end
@kernel told_either(p, q, none, rng, x) = begin
    raise!(r, by) = begin
        r.first = r.first + by
    end
    raised!(r, by) = begin
        r.first = r.first + by
        return r.first
    end
    take_from!(r) = begin
        x = x + r.second
    end
    takes_either!() = begin
        take_from!(ifelse(x > 0, p, q))
    end
    takes_from_either!() = begin
        x = add_second!(ifelse(x > 0, p, q), x)
    end
    raises_either!() = begin
        raise!(ifelse(x > 0, p, q), 2.0)
    end
    raises_the_first!() = begin
        raise!((p, q)[1], 2.0)
    end
    raises_a_branch!() = begin
        raise!(x > 0 ? p : q, 2.0)
    end
    raises_the_same!() = begin
        raise!(identity(p), 2.0)
    end
    # The build knows that `none` is `nothing`. So the first is told a named tuple that the line makes, and the second `p`.
    raises_its_own!() = begin
        x = raised!(isnothing(none) ? (; first=x, second=x) : q, 2.0)
    end
    raises_what_is_there!() = begin
        raise!(isnothing(none) ? p : q, 2.0)
    end
    adds_two!(r) = begin
        raise!(r, 2.0)
    end
    raises_in_two_steps!() = begin
        adds_two!(x > 0 ? last((p, q)) : p)
    end
    raises!() = begin
        raise!(p, 2.0)
    end
    draw!(r) = begin
        x = rand(r)
    end
    draws_from_the_same!() = begin
        draw!(identity(rng))
    end
    # The refusal shows a draw as the text writes it.
    raises_by_a_draw!() = begin
        raise!(ifelse(rand(rng) > 0.5, p, q), 2.0)
    end
    # Each entry of the new tuple is `p` or `q`.
    raises_one_of_two!() = begin
        raise!(reverse((p, q))[1], 2.0)
    end
    raises_one_of_many!() = begin
        raise!(ntuple(i -> p, 2)[1], 2.0)
    end
    # What `lent` returns can be `p`, by its type.
    raises_what_is_lent!() = begin
        raise!(lent(p), 2.0)
    end
    # A number that is read out of a choice is told in a copy.
    bump!(v) = begin
        v = v + 1.0
        x = v
    end
    bumps_a_number!() = begin
        bump!(ifelse(x > 0, p, q).first)
    end
    raises_an_entry!() = begin
        rows = Vector{typeof(p)}(undef, 2)
        rows[1] = p
        raise!(rows[1], 2.0)
    end
    raises_a_named_entry!() = begin
        rows = Vector{typeof(p)}(undef, 2)
        rows[1] = p
        row = rows[1]
        raise!(row, 2.0)
        rows[1] = row
        spare = rows[1]
        x = spare.first
    end
end
# `p` and `q` are held by their fields, since a method writes one of each. As a part of a larger value each is one value.
@traceable both_seconds(pair) = pair[1].second + pair[2].second
@kernel holds_by_fields(p, q, x) = begin
    set!() = begin
        p.first = x
        q.first = x
    end
    takes_a_branch!() = begin
        x = x + (x > 0 ? p : q).second
    end
    names_a_branch!() = begin
        r = x > 0 ? p : q
        x = x + r.second
    end
    takes_both!() = begin
        x = both_seconds((p, q))
    end
end
# An update that is told what a function returns. `same` and `scaled` return a named tuple like `h`, and by the type each can
# be `h` itself. `made` is given a number, and `renamed` returns other fields.
@kernel told_a_value(h, x) = begin
    rescale!(r) = begin
        r.mean = 2 .* r.mean
    end
    rescales_what_is_given!() = begin
        rescale!(same(h))
    end
    rescales_its_own!() = begin
        kept = same(h)
        rescale!(kept)
        x = kept.mean[1]
    end
    rescales_a_new_one!() = begin
        rescale!(scaled(h))
    end
    settle!(r) = begin
        r = (; mean=3 .* r.mean, count=r.count)
        x = r.mean[1]
    end
    settles_what_is_given!() = begin
        settle!(same(h))
    end
    first_rescaled!(r) = begin
        r.mean = 2 .* r.mean
        return r.mean[1]
    end
    rescales_what_a_number_gives!() = begin
        x = first_rescaled!(made(x))
    end
    rescales_other_fields!() = begin
        x = first_rescaled!(renamed(h))
    end
end
# The texts that are refused for a plain value, told a named tuple and a random stream that the state carries. A
# method of the state is handed their fields, so an assignment to the name of the argument writes the state's.
@kernel name_another!(state, to, from) = begin
    to = from
end
@kernel told_records(p, q, rng, x) = begin
    set_to!(to, from) = begin
        to = from
    end
    skip!(r) = begin
        r = (; r..., counter=r.counter + 1)
    end
    onto!(to, from) = begin
        copy!(to, from)
    end
    sets!() = begin
        set_to!(p, q)
    end
    # The draw after the call is the stream's second.
    skips!() = begin
        skip!(rng)
        x = rand(rng)
    end
    copies!() = begin
        onto!(p, q)
    end
    names_another!() = begin
        name_another!(__self__, p, q)
    end
end
# A free update that draws from a stream of its own, beside a number that the call holds for it.
@kernel draws_ahead!(state, rng, shift) = begin
    mine = (; rng..., counter=rng.counter + shift)
    coin = rand(mine)
    state.y += coin
end
# Methods without `!` that assign the name of an argument, or give the new value a name of its own (`onward`). `mine`,
# `coin`, `other` and `total` are names that no method with `!` and no equation assigns. The build holds `rng` as a record
# where an update draws from it by its name, and as one value elsewhere: `given_stream` has no such draw, and
# `given_record` has one.
@kernel given_stream(y, v, rng) = begin
    restarted(r) = begin
        r = (; r..., counter=0)
        coin = rand(r)
        return coin
    end
    replaced(r, other) = begin
        r = other
        coin = rand(r)
        return coin
    end
    late(r) = begin
        coin = rand(r)
        if coin > 2
            r = (; r..., counter=0)
        end
        return coin
    end
    onward(r) = begin
        mine = (; r..., counter=r.counter + 5)
        coin = rand(mine)
        return coin
    end
    # The draw from `mine` leaves `r` where it was.
    both(r) = begin
        mine = (; r..., counter=r.counter + 5)
        coin = rand(mine)
        other = rand(r)
        return coin + 10 * other
    end
    zeroed(r) = begin
        r.counter = 0
        coin = rand(r)
        return coin
    end
    advanced(r) = begin
        coin = rand(r)
        r.counter += 1
        return coin
    end
    spread(r, other) = begin
        r .= other
        coin = rand(r)
        return coin
    end
    copied(r, other) = begin
        copy!(r, other)
        coin = rand(r)
        return coin
    end
    # Another name for the stream is a stream of its own.
    renamed(r) = begin
        mine = r
        coin = rand(mine)
        return coin
    end
    # A named tuple that is made from such a copy.
    rewound(r) = begin
        mine = r
        back = (; mine..., counter=0)
        coin = rand(back)
        return coin
    end
    rewind!() = begin
        y += rewound(rng)
        y += rand(rng)
    end
    # The argument that the call leaves out is the stream.
    defaulted(; r=rng) = begin
        r = (; r..., counter=0)
        coin = rand(r)
        return coin
    end
    default!() = begin
        y += defaulted()
    end
    rename!() = begin
        y += renamed(rng)
        y += renamed(rng)
    end
    halved(x) = begin
        x = x / 2
        return x
    end
    doubled(u) = begin
        u = 2 .* u
        total = sum(u)
        return total
    end
    zero!() = begin
        y += zeroed(rng)
    end
    advance!() = begin
        y += advanced(rng)
    end
    spread!() = begin
        y += spread(rng, rng)
    end
    take!() = begin
        y += copied(rng, rng)
    end
    restart!() = begin
        y += restarted(rng)
    end
    replace!() = begin
        y += replaced(rng, rng)
    end
    late!() = begin
        y += late(rng)
    end
    onward!() = begin
        y += onward(rng)
    end
    onward_twice!() = begin
        y += onward(rng)
        y += onward(rng)
    end
    both!() = begin
        y += both(rng)
    end
    halve!() = begin
        y = halved(y) + y
    end
    double!() = begin
        y = doubled(v) + sum(v)
    end
end
@kernel given_record(y, rng) = begin
    restarted(r) = begin
        r = (; r..., counter=0)
        coin = rand(r)
        return coin
    end
    replaced(r, other) = begin
        r = other
        coin = rand(r)
        return coin
    end
    late(r) = begin
        coin = rand(r)
        if coin > 2
            r = (; r..., counter=0)
        end
        return coin
    end
    zeroed(r) = begin
        r.counter = 0
        coin = rand(r)
        return coin
    end
    advanced(r) = begin
        coin = rand(r)
        r.counter += 1
        return coin
    end
    spread(r, other) = begin
        r .= other
        coin = rand(r)
        return coin
    end
    copied(r, other) = begin
        copy!(r, other)
        coin = rand(r)
        return coin
    end
    onward(r) = begin
        mine = (; r..., counter=r.counter + 5)
        coin = rand(mine)
        return coin
    end
    zero!() = begin
        y += zeroed(rng)
    end
    advance!() = begin
        y += advanced(rng)
    end
    spread!() = begin
        y += spread(rng, rng)
    end
    take!() = begin
        y += copied(rng, rng)
    end
    renamed(r) = begin
        mine = r
        coin = rand(mine)
        return coin
    end
    # A named tuple that is made from such a copy.
    rewound(r) = begin
        mine = r
        back = (; mine..., counter=0)
        coin = rand(back)
        return coin
    end
    rewind!() = begin
        y += rewound(rng)
        y += rand(rng)
    end
    # The argument that the call leaves out is the stream.
    defaulted(; r=rng) = begin
        r = (; r..., counter=0)
        coin = rand(r)
        return coin
    end
    default!() = begin
        y += defaulted()
    end
    rename!() = begin
        y += renamed(rng)
        y += rand(rng)
    end
    # A write into a record of the method's own.
    stepped(r) = begin
        mine = (; r..., counter=r.counter + 4)
        mine.counter += 1
        coin = rand(mine)
        return coin
    end
    step!() = begin
        y += stepped(rng)
        y += rand(rng)
    end
    restart!() = begin
        y += restarted(rng)
        y += rand(rng)
    end
    replace!() = begin
        y += replaced(rng, rng)
    end
    late!() = begin
        y += late(rng)
    end
    # The name with `!`, as the refusal says: the caller's stream begins again.
    zeroed!(r) = begin
        r.counter = 0
    end
    begin_again!() = begin
        zeroed!(rng)
        y += rand(rng)
    end
    onward!() = begin
        y += onward(rng)
        y += rand(rng)
    end
    ahead!() = begin
        draws_ahead!(__self__, rng, rng.counter)
        y += rand(rng)
    end
end
# A stream inside a named tuple. `given_inside` hands `p` to a method, so the build holds it as one value and nothing
# has read `p.rng` when the call of `pulled` is built. `drawn_inside` draws by the name, and `p` is a record there.
@kernel given_inside(y, p) = begin
    pulled(z) = begin
        coin = rand(z.rng)
        return coin
    end
    pull!() = begin
        y += pulled(p)
        y += pulled(p)
    end
end
@kernel drawn_inside(y, p) = begin
    pull!() = begin
        y += rand(p.rng)
        y += rand(p.rng)
    end
end
# The same stream below the state that an update is given whole, beside a number that the call holds.
@kernel draws_below!(state, by) = begin
    state.y += by * rand(state.p.rng)
end
@kernel given_below(y, p) = begin
    pull!() = begin
        draws_below!(__self__, y)
        draws_below!(__self__, y)
    end
end
# The same stream below a state that the state holds and that the text assigns anew after the draw. A held state shares
# what it is given, so the draw is of the caller's stream. (A phase point has a copy.)
@kernel scaled_state(p, x) = begin
    level = p.scale * x
    lift!() = begin
        level += 1
    end
end
@kernel given_in_state(y, p, x) = begin
    noise = scaled_state(p, x)
    spare = scaled_state(p, x)
    jump!(by) = begin
        y += by * rand(noise.p.rng)
        noise = spare
    end
    pull!() = begin
        jump!(y)
        jump!(y)
    end
end
# An argument that the call leaves out, whose default is the state's stream.
@kernel given_default(y, rng) = begin
    noisy(x; r=rng) = x + rand(r)
    pull!() = begin
        y = noisy(y)
        y += rand(rng)
    end
end
# The name is written at the end of a round, and the next round reads it.
@kernel sized_round(a, xs, n, rounds) = begin
    go!() = begin
        n = length(xs)
        for _ in 1:rounds
            if n == 3
                a += 1
            else
                a += 10
            end
            add_one!(__self__)
        end
    end
end

# ---- what the build knows, no update writes --------------------------------
# `constants` gives `fast`. Each update of `writers` down to `whole!` assigns it at another place where
# a write finds its quantity, and each is refused there. `assigned!` built before: with the arm that
# `constants` chooses, whatever the update had assigned.
@kernel unset!(t, v) = begin
    t.fast = v > 100
end
# A free update that assigns its own parameter has a quantity of its own for it, which starts as what
# the call gave. The name of `constants` stays what `constants` gives, and the branch is the run's.
@kernel lift!(t, flag) = begin
    flag = t.a > 100
    if flag
        t.a += 1
    else
        t.a += 10
    end
end
@kernel writers(a, x, n) = begin
    plus_one() = begin
        r = a + 1
        return r
    end
    assigned!() = begin
        fast = a > 100
        if fast
            a += 1
        else
            a += 10
        end
    end
    both() = begin
        big = a > 100
        r = a + 1
        return big, r
    end
    result!() = begin
        fast = plus_one()
    end
    results!() = begin
        fast, a = both()
    end
    index!() = begin
        for fast in 1:n
            a += 1
        end
    end
    copied!() = begin
        copy!(fast, x)
    end
    # A parameter of an update of the state is the name that the call gave.
    set!(flag) = begin
        flag = a > 100
        if flag
            a += 1
        end
    end
    handed!() = begin
        set!(fast)
    end
    whole!() = begin
        unset!(__self__, a)
    end
    own!() = begin
        lift!(__self__, fast)
    end
    # An update gives no name `nothing`. While it did, `find!` wrote the quantity, and the build still
    # took `found` for `nothing` at the branch.
    find!() = begin
        found = x
    end
    found_later!() = begin
        found = nothing
        find!()
        if isnothing(found)
            a += 1
        else
            a += 10
        end
    end
end

# ---- kernels whose methods all change nothing ----------------------------
# A recurrence: each entry adds a share of the entries before it.
@kernel cascade(x, L) = begin
    settled() = begin
        y = zero(x)
        for j in eachindex(x)
            row = L[j, :]
            y[j] = x[j] + dot(row, y)
        end
        energy = sum(abs2, y) / 2
        return energy
    end
end
@kernel springs(stiffness) = begin
    stretch(a, b) = sum(abs2, a .- b)
    energy(a, b) = begin
        value = stiffness * stretch(a, b) / 2
        return value
    end
end

# ---- a kernel at every slice of an axis ----------------------------------
@kernel projection(x, w) = begin
    reach = dot(w, x)
    value = reach^2 / 2
    slope = reach .* w
end
# Every column of X moves down the slope of its own value.
@kernel descent(X, w) = begin
    step!(; rate) = begin
        terms = [projection(X[:, j], w) for j in axes(X, 2)]
        values = [t.value for t in terms]
        X = X .- rate .* stack(t.slope for t in terms)
        return values
    end
    # The kernel of the cell is given where the method is built.
    given!(cell; rate) = begin
        terms = [cell(X[:, j], w) for j in axes(X, 2)]
        X = X .- rate .* stack(t.slope for t in terms)
    end
    misread!() = begin
        terms = [projection(X[:, j], w) for j in axes(X, 2)]
        X = [t.slope for t in terms]
    end
end
# One number a cell, from the entries of a vector and a value all cells share.
@kernel weighed(x, w) = begin
    value = x * sum(w)
end
@kernel ledger(v, w) = begin
    total() = begin
        terms = [weighed(v[j], w .+ 2) for j in eachindex(v)]
        result = sum(stack(t.value for t in terms))
        return result
    end
end

# ---- refused, with the supported way to write it -------------------------
# The first state's `b_c` and the second one's `c` would share a slot.
@kernel adds_once(b_c) = begin
    add!(x) = (b_c += x)
end
@kernel adds_twice(c) = begin
    add!(x) = (c += 2x)
end
@kernel shares_slot(x) = begin
    a = adds_once()
    a_b = adds_twice()
    go!() = begin
        add!(a, x)
        add!(a_b, x)
    end
end
@kernel endless(a) = begin
    start!(d) = begin
        d > 0 && start!(d - 1)
        a += 1
    end
    step!() = start!(3)
end

# ---- a loop over several ranges, a flag that a loop narrows, a result dropped
@kernel nests(a, go, n, v) = begin
    three_ranges!() = begin
        for i in 1:n, j in 1:2, k in 1:2
            iseven(i + j + k) || continue
            a += i * j * k
        end
    end
    # The second range counts up to the index of the first.
    dependent_range!() = begin
        for i in 1:n, j in 1:i
            iseven(j) && continue
            a += i * j
        end
    end
    # `break` leaves the loop that holds the nest.
    inside_a_loop!() = begin
        for r in 1:n
            for i in 1:2, j in 1:2
                i == j && continue
                a += r
            end
            a > 5 && break
        end
    end
    narrowed_field!() = begin
        for i in 1:n
            go &= v[i] > 0
        end
        a += go ? 1.0 : 0.0
    end
end
@kernel narrowed(flags, v, n) = begin
    entries!() = begin
        for i in 1:n
            flags[i] &= v[i] > 0
        end
    end
    whole!() = begin
        flags .&= v .> 0
    end
    widened!() = begin
        flags .|= v .> 0
    end
end
# `_` on the left drops that result.
@kernel dropped(x, rate, y) = begin
    second!() = begin
        value, _ = curve(x, rate)
        y = value
    end
    first!() = begin
        _, slope = curve(x, rate)
        y = slope
    end
end

# ---- refused where the method is built ------------------------------------
# The cell of a comprehension.
@kernel cells(X, w) = begin
    function!() = begin
        terms = [dot(X[:, j], w) for j in axes(X, 2)]
        values = [t.value for t in terms]
        return values
    end
    undefined!() = begin
        terms = [nowhere(X[:, j], w) for j in axes(X, 2)]
        values = [t.value for t in terms]
        return values
    end
    state!() = begin
        terms = [springs(X[:, j], w) for j in axes(X, 2)]
        values = [t.value for t in terms]
        return values
    end
    one_argument!() = begin
        terms = [projection(X[:, j]) for j in axes(X, 2)]
        values = [t.value for t in terms]
        return values
    end
    no_such_result!() = begin
        terms = [projection(X[:, j], w) for j in axes(X, 2)]
        values = [t.height for t in terms]
        return values
    end
    # A method that is given two values under one name hands them to the cell as one.
    cells_of!(pair) = begin
        terms = [projection(X[:, j], pair) for j in axes(X, 2)]
        values = [t.value for t in terms]
        return values
    end
    group!() = begin
        cells_of!((w, w))
    end
end
# Two arrays that a comprehension slices together.
@kernel uneven(X, V) = begin
    step!() = begin
        terms = [projection(X[:, j], V[:, j]) for j in axes(X, 2)]
        values = [t.value for t in terms]
        return values
    end
end
# A kernel that an update calls by name, and a function it is given.
along(x, f; shift=0.0) = x + shift
@kernel called(x, rate, y) = begin
    too_few!() = begin
        y = tangent(x, curve)
    end
    two_names!() = begin
        line, height = tangent(x, rate, curve)
        y = line - height
    end
    other_record!() = begin
        r = (; value=x, other=rate)
        r = curve(x, rate)
        y = r.value
    end
    keywords!() = begin
        y = along(x, curve; shift=rate)
    end
    # Two values under one name, where the call takes one value for each argument.
    tangent_of!(pair) = begin
        y = tangent(pair, rate, curve)
    end
    group_to_a_kernel!() = begin
        tangent_of!((x, rate))
    end
    along_of!(pair) = begin
        y = along(pair, curve)
    end
    group_to_a_function!() = begin
        along_of!((x, rate))
    end
end
# What the build fixed, where a value of the run is asked for, and the other way round.
@kernel recenter!(t, v) = begin
    t.centering = v
end
@kernel recount!(t) = begin
    t.bucket.rounds = t.n
end
@kernel fixed_parts(a, x, bucket, family, values, prior, n) = begin
    centering = isnothing(prior) ? nothing : prior.shift
    count_as_condition!() = begin
        a = bucket.rounds ? a + 1 : a - 1
    end
    state_nothing!() = begin
        centering = x[1]
    end
    fixed_field!() = begin
        bucket.rounds = n
    end
    # A parameter that the call leaves out and whose default is `nothing`.
    own_first!(frame=nothing) = begin
        frame = frame + a
        a = frame
    end
    own_first_value!() = begin
        own_first!()
    end
    field_of_local_nothing!() = begin
        a += centering.shift
    end
    field_of_fixed!() = begin
        a += bucket.rounds.count
    end
    field_takes_nothing!() = begin
        frame = (; shift=x[1])
        frame.shift = centering
    end
    field_takes_fixed!() = begin
        frame = (; shift=x[1])
        frame.shift = bucket.rounds
    end
    record_later!(frame=nothing) = begin
        if a > 0
            frame = (; shift=x[1])
        end
        if !isnothing(frame)
            a += frame.shift
        end
    end
    record_under_condition!() = begin
        record_later!()
    end
    table!() = begin
        if bucket.structured
            a += sum(bucket.loading)
        end
    end
    # A table of `constants` written anew with another value in a field that `constants` fixes, and a
    # name that an equation of the state fixed, as the target of `copy!`.
    table_field_anew!() = begin
        bucket = (; bucket..., rounds=n)
    end
    copy_to_nothing!() = begin
        copy!(centering, x)
    end
    # The state handed whole to a free update that assigns a field which the build fixed.
    whole_state!() = begin
        recenter!(__self__, a)
    end
    whole_table!() = begin
        recount!(__self__)
    end
end
# A free update that is given a state which another state holds, and assigns a field of it that the build
# knows. `centring` of `centred_part` is fixed by its equation where `prior` is `nothing`, and `enabled` of
# `switched` stands for `fast` of `constants`, which its holder gave it. The updates of the held state
# decide by what the build knows, so neither write is taken. A field that the build does not know is
# written as before (`bump!(whole, x)` in `two_tallies`).
@kernel centred_part(a, prior) = begin
    centring = isnothing(prior) ? nothing : prior.shift
    add!() = begin
        if isnothing(centring)
            a += 1
        else
            a += centring
        end
    end
end
@kernel recentre!(t, v) = begin
    t.centring = v
end
@kernel holds_centred(a, prior) = begin
    centre = centred_part(; a, prior)
    go!() = begin
        recentre!(centre, a)
        add!(centre)
    end
end
@kernel switched(a, enabled) = begin
    add!() = begin
        if enabled
            a += 1
        else
            a += 10
        end
    end
end
@kernel switch!(t, v) = begin
    t.enabled = v > 100
end
@kernel holds_switched(a) = begin
    gate = switched(; a, enabled=fast)
    go!() = begin
        switch!(gate, a)
        add!(gate)
    end
end
# A copy of a whole state into a state that another state holds writes each of its fields, so each is asked
# as the write of that one field is. `gate` was given `fast` of `constants` for `enabled` and `spare` a value
# of the run: by `copy!`, by an assignment of the name, and in a free update that was handed the two. Two
# states that were given the same name of `constants` are copied, and `a` takes the other's value.
@kernel take_all!(t, other) = begin
    copy!(t, other)
end
@kernel lower_by!(t, by) = begin
    t.a -= by
end
@kernel holds_two(a, b, flag) = begin
    gate = switched(; a, enabled=fast)
    spare = switched(; a=b, enabled=flag)
    go!() = begin
        copy!(gate, spare)
        add!(gate)
    end
    named!() = begin
        gate = spare
        add!(gate)
    end
    handed!() = begin
        take_all!(gate, spare)
        add!(gate)
    end
    # The second form of a copy, which moves every field by its value.
    by_value!() = begin
        copy!!(gate, spare)
        add!(gate)
    end
end
@kernel holds_twins(a, b) = begin
    gate = switched(; a, enabled=fast)
    spare = switched(; a=b, enabled=fast)
    go!() = begin
        copy!(gate, spare)
        add!(gate)
    end
end
# Two names of `constants`. The build decides by the value, so the copy is built where the two have one value, and
# refused where they have two.
@kernel holds_two_names(a, b) = begin
    gate = switched(; a, enabled=fast)
    spare = switched(; a=b, enabled=quick)
    go!() = begin
        copy!(gate, spare)
        add!(gate)
    end
end
# The other way round: `spare` was given `fast` of `constants` for `enabled`, and `gate` a value of the run,
# `flag`. A copy gives the target the value of every field, and the build knows the one of `spare.enabled`,
# so `flag` takes it: by `copy!`, by an assignment of the name, and in a free update that was handed the two.
@kernel holds_two_back(a, b, flag) = begin
    gate = switched(; a, enabled=flag)
    spare = switched(; a=b, enabled=fast)
    go!() = begin
        copy!(gate, spare)
        add!(gate)
    end
    named!() = begin
        gate = spare
        add!(gate)
    end
    handed!() = begin
        take_all!(gate, spare)
        add!(gate)
    end
    by_value!() = begin
        copy!!(gate, spare)
        add!(gate)
    end
    # `fast` is also told to an update in a branch of the run that is not taken here. What the copy sets does
    # not wait for that call.
    told_elsewhere!() = begin
        if b > 100
            lower_by!(gate, fast)
        end
        copy!(gate, spare)
        add!(gate)
    end
end
# `named` was given `family` of `constants`, a `Symbol`, for `step`, and `plain` a value of the run. No value of
# the run is `:normal`, so no copy can give `plain` the value of the field: refused.
@kernel stepped(a, step) = begin
    add!() = begin
        a += step
    end
end
@kernel holds_stepped(a, b, level) = begin
    plain = stepped(; a, step=level)
    named = stepped(; a=b, step=family)
    go!() = begin
        copy!(plain, named)
        add!(plain)
    end
    named!() = begin
        plain = named
        add!(plain)
    end
    by_value!() = begin
        copy!!(plain, named)
        add!(plain)
    end
end
# The same copies through a name of their own: `snap = spare`, and then `gate` from `snap`. `snap` keeps `true`
# for `enabled`, which `fast` of `constants` gives, as a value of the run, so a text can also assign it.
@traceable chosen(x) = ifelse(x.enabled, 10 * x.a, -x.a)
@kernel holds_copies(a, b, flag) = begin
    gate = switched(; a, enabled=flag)
    spare = switched(; a=b, enabled=fast)
    go!() = begin
        snap = spare
        copy!(gate, snap)
        add!(gate)
    end
    named!() = begin
        snap = spare
        gate = snap
        add!(gate)
    end
    handed!() = begin
        snap = spare
        take_all!(gate, snap)
        add!(gate)
    end
    by_value!() = begin
        snap = spare
        copy!!(gate, snap)
        add!(gate)
    end
    of_copy!() = begin
        snap = spare
        later = snap
        copy!(gate, later)
        add!(gate)
    end
    spread!() = begin
        snap = (; spare..., a=b)
        copy!(gate, snap)
        add!(gate)
    end
    changed!() = begin
        snap = spare
        snap.enabled = b > 100
        copy!(gate, snap)
        add!(gate)
    end
    # A function of the module that takes the state whole has the field too.
    function_of!() = begin
        a = chosen(spare)
    end
    # `fast` is also told to an update in a branch that the run does not take. It has its value all the same, for a
    # function, for a copy under a new name and where the text reads it.
    function_told_elsewhere!() = begin
        if b > 100
            lower_by!(gate, fast)
        end
        a = chosen(spare)
    end
    copy_told_elsewhere!() = begin
        if b > 100
            lower_by!(gate, fast)
        end
        snap = spare
        copy!(gate, snap)
        add!(gate)
        a += chosen(spare)
    end
    read_told_elsewhere!() = begin
        if b > 100
            lower_by!(gate, fast)
        end
        a += fast
    end
end
# An update that is told `fast` and does not read it. The call alone makes a quantity of that name.
@kernel raise_by_one!(t, how) = begin
    t.a += 1
end
# A save and a restore of a state that was given `fast`. What `saved` keeps for `enabled` is what the build knows
# of `gate.enabled`, so the restore leaves that field alone. Where a statement that can run before the restore gives
# `saved.enabled` another value, the restore is refused.
@kernel holds_saved(a, b, flag, n) = begin
    gate = switched(; a, enabled=fast)
    spare = switched(; a=b, enabled=flag)
    go!() = begin
        saved = gate
        a += 5
        copy!(gate, saved)
        add!(gate)
    end
    # The same after a call that is told the name.
    told!() = begin
        raise_by_one!(gate, fast)
        saved = gate
        a += 5
        copy!(gate, saved)
        add!(gate)
    end
    named!() = begin
        saved = gate
        a += 5
        gate = saved
        add!(gate)
    end
    by_value!() = begin
        saved = gate
        a += 5
        copy!!(gate, saved)
        add!(gate)
    end
    of_copy!() = begin
        saved = gate
        older = saved
        a += 5
        copy!(gate, older)
        add!(gate)
    end
    in_loop!() = begin
        for i in 1:n
            saved = gate
            a += 5
            if i > 1
                gate = saved
            end
        end
        add!(gate)
    end
    in_bank!() = begin
        rows = Vector{typeof(gate)}(undef, n)
        rows[1] = gate
        a += 5
        gate = rows[1]
        add!(gate)
    end
    into_spare!() = begin
        rows = Vector{typeof(spare)}(undef, n)
        rows[1] = gate
        spare = rows[1]
        add!(spare)
    end
    changed!() = begin
        saved = gate
        saved.enabled = flag
        copy!(gate, saved)
        add!(gate)
    end
    taken!() = begin
        saved = gate
        saved = spare
        copy!(gate, saved)
        add!(gate)
    end
    changed_later!() = begin
        saved = gate
        for i in 1:n
            copy!(gate, saved)
            saved.enabled = flag
        end
        add!(gate)
    end
    # The other value does not reach the restore: it comes after it, in the other arm, or before the next save.
    changed_after!() = begin
        saved = gate
        a += 5
        copy!(gate, saved)
        add!(gate)
        saved.enabled = flag
        if !saved.enabled
            a += 100
        end
    end
    changed_beside!() = begin
        saved = gate
        a += 5
        if flag
            saved.enabled = flag
        else
            copy!(gate, saved)
        end
        add!(gate)
    end
    saved_again!() = begin
        for i in 1:n
            saved = gate
            a += 5
            copy!(gate, saved)
            add!(gate)
            saved.enabled = flag
        end
    end
    bank_of_others!() = begin
        rows = Vector{typeof(gate)}(undef, n)
        rows[1] = spare
        gate = rows[1]
        add!(gate)
    end
end
# The same with `family`, a `Symbol`, for `step`: a copy keeps it for a restore, a text can give the copy a value
# of the run in its place, and no other field takes it.
@kernel holds_saved_step(a, b, level) = begin
    plain = stepped(; a, step=level)
    named = stepped(; a=b, step=family)
    restored!() = begin
        saved = named
        b += 5
        copy!(named, saved)
    end
    given!() = begin
        snap = named
        snap.step = level
        copy!(plain, snap)
        add!(plain)
    end
    go!() = begin
        snap = named
        copy!(plain, snap)
        add!(plain)
    end
end
# What an equation of the held state fixed is known in the same way: `enabled` of `ruled` is a field of a table of
# `constants`, and `centring` of `centre` is `nothing`.
@kernel ruled_by(a, cfg) = begin
    enabled = cfg.on
    add!() = begin
        if enabled
            a += 1
        else
            a += 10
        end
    end
end
@kernel shifted_by(a, centring) = begin
    add!() = begin
        a += centring
    end
end
@kernel holds_ruled(a, b, flag) = begin
    gate = switched(; a, enabled=flag)
    ruled = ruled_by(; a=b, cfg=rule)
    go!() = begin
        copy!(gate, ruled)
        add!(gate)
    end
    restored!() = begin
        saved = ruled
        b += 5
        copy!(ruled, saved)
        add!(ruled)
    end
    # A function that takes the state whole has the field that the equation fixed.
    function_of!() = begin
        a = chosen(ruled)
    end
end
# `enabled` is `true` in both states: in `gate` by `fast` of `constants`, and in `ruled` by its equation.
@kernel holds_both_ways(a, b) = begin
    gate = switched(; a, enabled=fast)
    ruled = ruled_by(; a=b, cfg=rule)
    go!() = begin
        copy!(ruled, gate)
        add!(ruled)
    end
    of_copy!() = begin
        saved = gate
        copy!(ruled, saved)
        add!(ruled)
    end
    back!() = begin
        copy!(gate, ruled)
        add!(gate)
    end
end
# Two records, each with a field from a table of `constants`. An entry of a bank has the value of the declaration there.
@kernel holds_two_tables(a, b) = begin
    go!() = begin
        kept = (; a, on=left.on)
        other = (; a=b, on=right.on)
        rows = Vector{typeof(kept)}(undef, 2)
        rows[1] = other
        kept = rows[1]
        a = kept.a
    end
end
@kernel holds_unshifted(a, b, shift, prior) = begin
    plain = shifted_by(; a, centring=shift)
    centre = centred_part(; a=b, prior)
    go!() = begin
        copy!(plain, centre)
        add!(plain)
    end
end
# `constants` has a name with the spelling of a value that a held state keeps, `warm_steps` beside `warm.steps`.
# The two have nothing to do with each other.
@kernel paced(n) = begin
    steps = 2 * n
    grow!() = begin
        n += steps
    end
end
@kernel holds_counted(n, k, out) = begin
    warm = paced(; n)
    other = paced(; n=k)
    read!() = begin
        out = warm.steps + warm_steps
    end
    grown!() = begin
        grow!(warm)
        out = n
    end
    copied!() = begin
        copy!(other, warm)
        out = other.steps
    end
end
# An input of a held state that nobody gives is the holder's name with that spelling, one of `constants` among them.
@kernel holds_ungiven_gate(a) = begin
    gate = switched(; a)
    go!() = begin
        add!(gate)
    end
end
# A field through the receiver is what the name alone is in that text: `self.seen` in a method of a state,
# and `t.seen` in a free update that was given the state whole. In a state that another state holds that
# is the held state's own value, here `inner_seen`, and not the holder's `seen`.
@kernel see_one!(t) = begin
    t.seen += 1
end
@kernel sightings(seen) = begin
    by_name!() = begin
        seen += 1
    end
    by_receiver!() = begin
        self.seen += 1
    end
    by_whole!() = begin
        see_one!(__self__)
    end
end
@kernel holds_sightings(seen) = begin
    inner = sightings()
    # The holder's `seen` takes its own ten, and nothing of what the held state counts.
    receiver!() = begin
        by_receiver!(inner)
        by_whole!(inner)
        seen += 10
    end
    # The same count by the three ways, and by the name alone.
    mixed!() = begin
        by_name!(inner)
        by_receiver!(inner)
        by_whole!(inner)
    end
    names!() = begin
        by_name!(inner)
        by_name!(inner)
        by_name!(inner)
    end
end
# A state that hands itself whole to an update of a state it holds. `__self__` is the state in whose text
# it is written, so `whole.seen` in the held state's text is the holder's `seen`, by a read and by a write,
# and `seen` alone there is the held state's own, here `inner_seen`. Whole, it is no value.
@kernel takes_holder(seen) = begin
    absorb!(whole) = begin
        seen += whole.seen
    end
    hand_back!(whole) = begin
        whole.seen = seen
    end
    as_value!(whole) = begin
        seen += whole
    end
    spread!(whole) = begin
        r = (; whole..., k=1.0)
        seen += r.k
    end
end
@kernel hands_itself(seen) = begin
    inner = takes_holder()
    go!() = begin
        absorb!(inner, __self__)
    end
    back!() = begin
        hand_back!(inner, __self__)
    end
    value!() = begin
        as_value!(inner, __self__)
    end
    spreads!() = begin
        spread!(inner, __self__)
    end
end
# The holder given whole where the state is held, as one of its inputs. A field of that input is the holder's
# value of the name, by a read and by a write, whether the held state has a name of that spelling (`seen` of
# `keeps_holder`) or not (`n` of `part`), and whether the holder is the state that the method is built from
# or is held itself (`holds_holder`).
@kernel keeps_holder(whole, seen) = begin
    absorb!() = begin
        seen += whole.seen
    end
    hand_over!() = begin
        whole.seen = seen
    end
end
@kernel gives_itself(seen) = begin
    inner = keeps_holder(__self__)
    go!() = begin
        absorb!(inner)
    end
    back!() = begin
        hand_over!(inner)
    end
end
@kernel part(owner, total) = begin
    take_n!() = begin
        total += owner.n
    end
end
# A function of the module that takes a held state whole gets the values it keeps, and not its holder.
@traceable twice_total(x) = 2 * x.total
@kernel holds_part(n, out) = begin
    inner = part(__self__)
    spare = part(__self__)
    go!() = begin
        take_n!(inner)
    end
    # Both were given the same holder, which is no value that a copy writes.
    copied!() = begin
        take_n!(spare)
        copy!(inner, spare)
    end
    function_of!() = begin
        take_n!(inner)
        out = twice_total(inner)
    end
    # A bank holds numbers and arrays, and no holder.
    banked!() = begin
        rows = Vector{typeof(inner)}(undef, 2)
        rows[1] = inner
    end
end
# Two dots deep, `m.inner.owner` is `m`, for the text that holds `m`: its `n`, and not the outer `n`.
@kernel holds_holder(n, seen) = begin
    m = holds_part()
    outer!() = begin
        go!(m)
    end
    two_dots!() = begin
        seen = m.inner.owner.n
    end
    # `snap` is a copy of `m`, and the holder of `snap.inner` is `snap`.
    copied!() = begin
        snap = m
        m.n = seen
        seen = snap.inner.owner.n
    end
    copy_written!() = begin
        snap = m
        snap.inner.owner.n = 1.0
        seen = snap.n
    end
    # The three have different values of `n` by the time that `seen` takes one.
    copy_of_copy!() = begin
        snap = m
        later = snap
        m.n = 2.0
        snap.n = seen
        seen = later.inner.owner.n
    end
end
# A call with a dot finds the update of the held state, one dot deep in a free update as well. `hoist!` is an
# update of the held state and a free one: `hoist!(t.inner)` is the held state's, as `hoist!(inner)` is.
@kernel hoist!(t) = begin
    t.n += 10
end
@kernel hoisted(n) = begin
    hoist!() = begin
        n += 1
    end
end
@kernel hoist_inner!(t) = begin
    hoist!(t.inner)
end
@kernel holds_hoisted(x) = begin
    inner = hoisted()
    go!() = begin
        hoist_inner!(__self__)
    end
end
# A field two dots deep. `m` holds `inner`, so `m.inner` is that state for the text that holds `m`: a read
# of a field of it, a write of one and a call of its update are the inner state's, and a copy of the whole
# of `m` copies the inner state's values with it.
@kernel two_counts(n, total) = begin
    add!(x) = begin
        n += 1
        total += x
    end
end
@kernel holds_two_counts(x) = begin
    inner = two_counts()
    step!() = begin
        add!(inner, x)
    end
end
@kernel reaches_in(x, out) = begin
    m = holds_two_counts(x)
    other = holds_two_counts(x)
    read!() = begin
        step!(m)
        out = m.inner.total
    end
    write!() = begin
        m.inner.total = x
        out = m.inner.total + 1
    end
    call!() = begin
        add!(m.inner, x)
        out = m.inner.n
    end
    copied!() = begin
        step!(other)
        copy!(m, other)
        out = m.inner.total
    end
end
# The same for a record that the equations of a held state make under a name of its own, as a phase point is:
# `m.reach` is that record for the text that holds `m`, and a copy of the whole of `m` copies its values.
@kernel span(lo, hi) = begin
    width = hi - lo
end
@kernel stretch!(r, x) = begin
    r.hi = r.hi + x
end
@traceable width_of(s) = s.reach.width
@kernel keeps_span(a, b) = begin
    reach = span(a, b)
    wide = reach.hi - reach.lo
    widen!(x) = begin
        stretch!(reach, x)
    end
end
@kernel holds_spans(a, b, x, out) = begin
    m = keeps_span(a, b)
    other = keeps_span(a, b)
    read!() = begin
        widen!(m, x)
        out = m.reach.width
    end
    write!() = begin
        m.reach.hi = x
        out = m.reach.width
    end
    handed!() = begin
        stretch!(m.reach, x)
        out = m.wide
    end
    function_of!() = begin
        widen!(m, x)
        out = width_of(m)
    end
    copied!() = begin
        widen!(other, x)
        copy!(m, other)
        widen!(m, x)
        out = m.wide
    end
    named!() = begin
        widen!(other, x)
        m = other
        widen!(m, x)
        out = m.wide
    end
end
# A named tuple that the caller carries, written by a held state that was given it: by a field, whole, or
# through the free update that is handed it. `out` reads it whole after the write.
@traceable mean_of(s) = s.mu
@traceable moved_mean(s) = (; mu=s.mu + 4.0, n=s.n)
@kernel moves_mean(a) = begin
    nudge!() = begin
        a.mu += 1.0
    end
    replace!() = begin
        a = (; mu=a.mu + 2.0, n=a.n)
    end
    fill_from!(other) = begin
        copy!(a, other)
    end
end
@kernel nudge_mean!(m) = begin
    m.a.mu += 1.0
end
@kernel holds_mean(stats, spare, out) = begin
    m = moves_mean(stats)
    by_field!() = begin
        nudge!(m)
        out = mean_of(stats)
    end
    whole!() = begin
        replace!(m)
        out = mean_of(stats)
    end
    handed!() = begin
        nudge_mean!(m)
        out = mean_of(stats)
    end
    # The held state writes a field, and the holder gives the name a whole value before or after it.
    then_spare!() = begin
        nudge!(m)
        out = mean_of(stats)
        stats = spare
    end
    from_spare!() = begin
        stats = spare
        nudge!(m)
        out = mean_of(stats)
    end
    from_function!() = begin
        nudge!(m)
        moved = moved_mean(stats)
        stats = moved
        out = mean_of(stats)
    end
    # The copy is read whole after the write, so it is the named tuple of the fields as they are.
    kept!() = begin
        nudge!(m)
        spare = stats
        nudge!(m)
        out = mean_of(spare)
    end
    # The value that a call is told is that of the call, also where the call then writes the named tuple.
    told!() = begin
        nudge_and_keep!(m, mean_of(stats))
    end
    nudge_and_keep!(p, before) = begin
        nudge!(p)
        out = before
    end
    # Nothing writes the named tuple.
    only_read!() = begin
        out = mean_of(stats) + m.a.mu
    end
end
# `spare` is a record here, since it is handed to an update, and `stats` is one value.
@kernel fills_mean(stats, spare, out) = begin
    m = moves_mean(stats)
    filled!() = begin
        nudge!(m)
        fill_from!(m, spare)
        out = mean_of(stats)
    end
end
# The named tuple is no value of the caller: an equation of the holder computes it.
@traceable moments_of(x) = (; mu=2 * x, n=x)
@kernel holds_computed(x, out) = begin
    stats = moments_of(x)
    m = moves_mean(stats)
    by_field!() = begin
        nudge!(m)
        out = mean_of(stats)
    end
    whole!() = begin
        replace!(m)
        out = mean_of(stats)
    end
end
# A state with a field that only an update gives a value, `seen`. A copy that is built above the first `note!` of its
# source finds no value for the field and leaves it out.
@kernel noted(total) = begin
    note!(x) = begin
        total += x
        seen = x
    end
end
@kernel holds_noted(sum_a, sum_b, x, n, out) = begin
    a = noted(sum_a)
    b = noted(sum_b)
    # From the second round on, `a.seen` has the value of the round before, and `b` does not get it.
    in_loop!() = begin
        note!(b, x)
        for i in 1:n
            if i > 1
                copy!(b, a)
            end
            note!(a, x + i)
        end
        out = b.seen
    end
    # The same, where the text does not read the field itself.
    returned!() = begin
        note!(b, x)
        for i in 1:n
            if i > 1
                copy!(b, a)
            end
            note!(a, x + i)
        end
        out = b.total
    end
    # Without a loop: `snap` is made before `a.seen` has its first value.
    under_new_name!() = begin
        snap = a
        note!(a, x)
        copy!(snap, a)
        out = snap.seen
    end
    # Built. Another value is there before the field is read.
    given_again!() = begin
        note!(b, x)
        for i in 1:n
            if i > 1
                copy!(b, a)
                note!(b, 10 * x)
            end
            note!(a, x + i)
        end
        out = b.seen
    end
    # Built. The copy runs once, and nothing can have given `a.seen` a value by then.
    before!() = begin
        note!(b, x)
        copy!(b, a)
        for i in 1:n
            note!(a, x + i)
        end
        out = b.seen
    end
    # Built. Both have a value above the loop, as the refusal advises.
    first_values!() = begin
        note!(a, x)
        note!(b, x)
        for i in 1:n
            if i > 1
                copy!(b, a)
            end
            note!(a, x + i)
        end
        out = b.seen
    end
end
# A method without `!` that writes into a named tuple which its caller made.
@kernel resets_mean(stats, out) = begin
    reset(p) = begin
        p.mu = 0.0
        return mean_of(p)
    end
    go!() = begin
        moved = stats
        out = reset(moved)
    end
end
# A value with fields that is no named tuple.
@kernel rescales(a) = begin
    rescale!() = begin
        a.factors = 2 * a.factors
    end
end
@kernel holds_factor(A, out) = begin
    F = cholesky(Symmetric(A))
    m = rescales(F)
    size_of = logdet(F)
    rescale_told!(r) = begin
        r.factors = 2 * r.factors
    end
    rescaled!() = begin
        rescale!(m)
        out = logdet(F)
    end
    # From the second round on the read comes after a write.
    in_rounds!() = begin
        for i in 1:2
            out += logdet(F)
            rescale!(m)
        end
    end
    # Built. The method has a quantity for the field by the first call, and each call writes the caller's.
    told!() = begin
        before = sum(diag(F.factors))
        rescale_told!(F)
        rescale_told!(F)
        out = sum(diag(F.factors)) - before
    end
    # Built. The whole is read before the write.
    read_before!() = begin
        out = logdet(F)
        rescale!(m)
    end
    # Built. `size_of` reads the whole, and nothing reads `size_of`.
    by_field!() = begin
        rescale!(m)
        out = sum(diag(F.factors))
    end
    # Built. `info` is another field, and the write leaves it as it was.
    by_other_field!() = begin
        rescale!(m)
        out = 1.0 + F.info
    end
    # `L` is no field. It is computed from `factors`.
    by_property!() = begin
        rescale!(m)
        out = sum(diag(F.L))
    end
    # A copy of the whole of `m` after the write. Nothing reads the factor from the copy: without the copy this is
    # `by_other_field!`, which is built.
    copied!() = begin
        rescale!(m)
        snap = m
        out = 1.0 + F.info
    end
end
# An update that gives the name of an argument a named tuple with other fields than the one it was told. No method of
# this state hands `stats` to an update by its name, writes a field of it or assigns it a named tuple, so the build
# holds `stats`, and the copy `best`, as one value.
@kernel clears_copy(stats, out) = begin
    clear!(r) = begin
        r = (; mu=0.0)
    end
    widen!(r) = begin
        r = (; mu=r.mu + 1.0, n=r.n, extra=1.0)
        out = r.mu + r.extra
    end
    fewer!() = begin
        best = stats
        clear!(best)
        out = best.mu
    end
    more!() = begin
        best = stats
        widen!(best)
    end
end
# The same two updates in a state that holds `stats` as a record: `settled!` hands it to an update by its name.
@kernel clears_mean(stats, out) = begin
    clear!(r) = begin
        r = (; mu=0.0)
    end
    widen!(r) = begin
        r = (; mu=r.mu + 1.0, n=r.n, extra=1.0)
        out = r.mu + r.extra
    end
    set_mean!(r) = begin
        r = (; mu=0.0, n=r.n)
    end
    settle!(r) = begin
        r = (; r..., mu=r.mu + 1.0)
        out = mean_of(r)
    end
    settled!() = begin
        settle!(stats)
    end
    # Here `r` is the update's own where the call leaves it out.
    widen_own!(; r=moved_mean(stats)) = begin
        r = (; mu=r.mu + 1.0, extra=1.0)
        out = r.mu + r.extra
    end
    fewer!() = begin
        best = stats
        clear!(best)
        out = best.mu
    end
    more!() = begin
        best = stats
        widen!(best)
    end
    # The same two, told the input itself.
    fewer_of_input!() = begin
        clear!(stats)
        out = stats.mu
    end
    more_of_input!() = begin
        widen!(stats)
    end
    # A field more, which nothing reads.
    grow!(r) = begin
        r = (; r..., extra=1.0)
    end
    grown!() = begin
        grow!(stats)
        out = stats.mu
    end
    # Told what a function returned in the call itself.
    fewer_of_result!() = begin
        clear!(moved_mean(stats))
    end
    more_of_result!() = begin
        widen!(moved_mean(stats))
    end
    # The wider named tuple has a name of its own, so the update writes nothing that it was told.
    read_wider!(r) = begin
        wider = (; mu=r.mu + 1.0, n=r.n, extra=1.0)
        out = wider.mu + wider.extra
    end
    wider_than_result!() = begin
        read_wider!(moved_mean(stats))
    end
    same!() = begin
        best = stats
        set_mean!(best)
        out = best.mu
    end
    by_default!() = begin
        widen_own!()
    end
end
# The default of an argument names a phase point, and the update writes it.
@kernel spot(at) = begin
    height = 2 * at
end
@kernel holds_spot(x, out) = begin
    here = spot(x)
    probe!(; z=here) = begin
        z.at = z.at + 1.0
        out = z.height
    end
    go!() = begin
        probe!()
        out += 10 * here.height
    end
end
# `r` is the named tuple of the results of a kernel, which an equation computes, and `spare` another one.
@traceable height_of(r) = r.value + r.slope
@kernel sets_value(r) = begin
    set_value!() = begin
        r.value = 1.0
    end
end
@kernel takes_results(x, rate, spare, flag, out) = begin
    r = curve(x, rate)
    m = sets_value(r)
    replaced!() = begin
        r = spare
        out = r.value
    end
    one_of_whole!() = begin
        r = spare
        set_value!(m)
        out = height_of(r)
    end
    # The others are built.
    whole!() = begin
        r = spare
        out = height_of(r)
    end
    in_an_arm!() = begin
        if flag
            r = spare
        end
        out = height_of(r)
    end
    read_before!() = begin
        out = r.value
        r = spare
    end
    computed_again!() = begin
        r = spare
        x += 1.0
        out = r.value
    end
    one_written!() = begin
        set_value!(m)
        out = height_of(r)
    end
end
# A copy of the whole state after that takes the results and `twice` along.
@kernel takes_whole(x, rate, spare) = begin
    r = curve(x, rate)
    twice = 2 * r.value
    take!() = begin
        r = spare
    end
end
@kernel copies_results(x, rate, spare, out) = begin
    t = takes_whole(x, rate, spare)
    whole!() = begin
        take!(t)
        saved = t
        out = height_of(saved.r)
    end
    unread!() = begin
        take!(t)
        saved = t
        out += saved.x
    end
    result!() = begin
        take!(t)
        saved = t
        out = saved.twice
    end
end
# The update is told a named tuple as `before` and changes it through `p` alone. `holds_keeps_mean` writes no field of
# `stats`, so `stats` is one value.
@kernel keeps_mean(stats, out) = begin
    m = moves_mean(stats)
    nudge_and_keep!(p, before) = begin
        nudge!(p)
        out = mean_of(before)
    end
    go!() = begin
        nudge_and_keep!(m, stats)
    end
end
@kernel holds_keeps_mean(stats, out) = begin
    k = keeps_mean(stats, out)
    go!() = begin
        go!(k)
    end
end
# A write into an array inside the named tuple.
@traceable scaled_sum(a) = a.scale * sum(a.v)
@kernel writes_entries(a, w) = begin
    mark!() = begin
        a.v[1] = 10.0
    end
    take_all!() = begin
        copy!(a.v, w)
    end
end
@kernel holds_entries(a, w, out) = begin
    m = writes_entries(a, w)
    marked!() = begin
        mark!(m)
        out = scaled_sum(a)
    end
    taken!() = begin
        take_all!(m)
        out = scaled_sum(a)
    end
end
# The named tuple as a field of a phase point, one of whose equations reads it whole.
@kernel mean_point(stats) = begin
    centre = mean_of(stats)
end
@kernel nudge_point!(s) = begin
    before = s.centre
    s.stats.mu += 1.0
    after = s.centre
    return before, after
end
# The write two dots deep is asked as the write one dot deep is: `centring` of `centre` is fixed by its
# equation where `prior` is `nothing`.
@kernel holds_centre(a, prior) = begin
    centre = centred_part(; a, prior)
    step!() = begin
        add!(centre)
    end
end
@kernel reaches_centre(a, prior) = begin
    m = holds_centre(; a, prior)
    go!() = begin
        m.centre.centring = a
        step!(m)
    end
end
# A held state that fixed `mode` by its equation, and whose `level` is its holder's quantity `mode`: the
# spelling of a quantity is no name of the state, so the write to `level` is not asked about `mode`.
@kernel levelled(level, prior) = begin
    mode = isnothing(prior) ? nothing : prior.shift
    raise!() = begin
        if isnothing(mode)
            level += 1
        else
            level += mode
        end
    end
end
@kernel holds_levelled(mode, prior) = begin
    inner = levelled(; level=mode, prior)
    go!() = begin
        raise!(inner)
    end
end
# An equation of a state under a name that `constants` gives too, here `fast`. With a value of the run on
# its right the equation is refused, as an update that assigns the name is. With `nothing` on its right it
# is built: from that equation on the name is `nothing`, so the update's `isnothing(fast)` is decided as
# true, and the equation before it, which is built first, has the arm that `constants` chooses.
@kernel constant_named_by_run(a) = begin
    fast = a > 0
    add!() = begin
        a += 1
    end
end
@kernel constant_named_by_build(a, b) = begin
    gain = fast ? 2 * b : 3 * b
    fast = nothing
    add!() = begin
        if isnothing(fast)
            a += gain
        else
            a += 100
        end
    end
end
# A size that no array of an entry gives: it follows from the number `n`.
@kernel counted(a, x, n) = begin
    from_number!() = begin
        buffer = zeros(n)
        if length(buffer) > 2
            a += 1
        end
    end
    from_literal!() = begin
        buffer = zeros(3)
        if length(buffer) > 2
            a += 1
        end
    end
    number_itself!() = begin
        if n > 2
            a += 1
        end
    end
end
@kernel cube(T) = begin
    planes!(; picked, V) = begin
        T[picked, :, :] = V
    end
end
# States that keep nothing of their own. Two that are given the same values have one record, by which a state that is
# handed on is known, so the call of an update on it could mean either. `doubles_named` is `doubles` with another
# name for its input, and its record is another one.
@kernel adds_one(t) = begin
    step!() = begin
        t += 1
    end
    step_and_tell!() = begin
        t += 1
        return t
    end
end
@kernel doubles(t) = begin
    step!() = begin
        t *= 2
    end
    halve!() = begin
        t /= 2
    end
end
@kernel doubles_named(level) = begin
    step!() = begin
        level *= 2
    end
end
# It holds one state, and its update is handed another.
@kernel runs_given(t) = begin
    mine = doubles(t)
    run_given!(p) = begin
        step!(p)
    end
end
@kernel two_rules(t, u, shown) = begin
    up = adds_one(t)
    twice = doubles(t)
    renamed = doubles_named(t)
    far = doubles(u)
    runner = runs_given(t)
    run_it!(p) = begin
        step!(p)
    end
    # Only one of the two states has the update.
    run_halve!(p) = begin
        halve!(p)
    end
    # The call stands in the default of an argument.
    run_first!(p; y=step_and_tell!(p)) = begin
        shown = y
    end
    show!(p) = begin
        shown = 10p.t
    end
    raise!(p) = begin
        p.t += 10
    end
    take!(p, q) = begin
        copy!(p, q)
    end
    hands_up!() = begin
        run_it!(up)
    end
    hands_twice!() = begin
        run_it!(twice)
    end
    hands_across!() = begin
        run_given!(runner, up)
    end
    names_with_a_dot!() = begin
        step!(runner.mine)
    end
    hands_to_halve!() = begin
        run_halve!(twice)
    end
    hands_to_default!() = begin
        run_first!(up)
    end
    names_both!() = begin
        step!(up)
        step!(twice)
    end
    hands_renamed!() = begin
        run_it!(renamed)
    end
    hands_far!() = begin
        run_it!(far)
    end
    shows!() = begin
        show!(twice)
    end
    raises!() = begin
        raise!(twice)
    end
    takes!() = begin
        take!(twice, far)
    end
end
# Two states of one text do the same, so either may answer.
@kernel two_twins(t) = begin
    left = adds_one(t)
    right = adds_one(t)
    run_it!(p) = begin
        step!(p)
    end
    hands_both!() = begin
        run_it!(left)
        run_it!(right)
    end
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
function tree(x, v)
    length(x) == 1 && return (; value=x[1], moment=x[1] .* v)
    half = length(x) ÷ 2
    left, right = tree(x[1:half], v), tree(x[half+1:end], v)
    (; value=left.value / 2 + right.value, moment=left.moment ./ 2 .+ right.moment)
end
function field_inside(x, v)
    root, first = tree(x, v), tree(x[7:7], v)      # the last run of one that waits
    doubled = 2 .* root.moment
    doubled, sum(root.moment) + root.value, false, 0.0, first.moment .+ root.moment .- doubled ./ 2
end
function speeding(q, p, h, n)
    p = 2 .* p
    for _ in 1:n
        q = q .+ h .* p
        p = p .- h .* q
    end
    q, p, sum(abs2, p)
end
function backwards(a, v, n)
    folded, weight = zero(a) .* v, zero(a)
    for i in n:-1:1
        folded, weight = folded ./ 2 .+ i .* v, weight / 2 + i * a
    end
    folded, weight
end
# Also returns the gradients needed: one, and one more each time the position
# moved before a step reads it again.
function solved(q, p, h, n, rounds, tolerance)
    calls, current = 0, false
    slope() = (current || (calls += 1); current = true; quadratic(q)[2])
    for _ in 1:n
        p = p .+ h .* slope()
        q0, settled = q, false
        for _ in 1:rounds
            next = q0 .+ h .* p ./ (1 .+ abs2.(q))
            settled = maximum(abs.(next .- q)) <= tolerance
            settled && break
            q, current = next, false
        end
        settled || return (q, p, false), calls
        p = p .+ h .* slope()
    end
    (q, p, true), calls
end
function guarded(q, p, h, n, limit)
    calls, current = 0, false
    slope() = (current || (calls += 1); current = true; quadratic(q)[2])
    for _ in 1:n
        p = p .+ h .* slope()
        q, current = q .+ h .* p, false
        maximum(abs.(q)) < limit || return (q, p, false), calls
        p = p .+ h .* slope()
    end
    (q, p, true), calls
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
# The values of a case against the values it expects. `map` over two tuples stops at the shorter one,
# so the two lengths are compared first: a case that expects fewer values than it gets does not pass.
isapprox_values(actual, expected) = length(actual) == length(expected) && all(map(isapprox_record, actual, expected))

_python(x::Bool) = x ? "True" : "False"
_python(x::Integer) = "np.int64($x)"
_python(x::AbstractFloat) = "np.float64($(repr(Float64(x))))"
_python(x::AbstractVector) = "np.array([$(join(map(_python, x), ","))])"
_python(x::AbstractMatrix) = "np.array([$(join(map(_python, eachrow(x)), ","))])"
_python(x::NamedTuple) = "($(join(map(_python, values(x)), ","))$(isempty(x) ? "" : ","))"
_python(::Nothing) = "None"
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
    tallies = (; count=1.0, amount=4.0, whole_n=1.0, whole_total=2.0)
    updated = (; n=3.0, mu=1.0 + 2.0 / 3.0, var=0.5 + (4.0 - 0.5) / 3.0)
    # Bin 2 receives 1e16, 1, -1e16 and 1 in the first row: their sum is 1 only in this order.
    binned = (; total=zeros(2, 3), bin=[2, 1, 2, 2, 3, 2], value=[1e16 3.0 1.0 -1e16 5.0 1.0; 1.0 5.0 -1e16 1.0 3.0 1e16])
    # Slots 1 and 3 name station 3, slot 2 is skipped, slot 4 names station 2.
    stations = (; mean=[1.0 2.0 3.0; 4.0 5.0 6.0], total=zeros(4), station=[3, 1, 3, 2], mask=[true, false, true, true],
        gradient=[1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0], rate=0.5)
    curve = PureKernel(S.exponential; have=(:x, :rate), want=(; value=:value, slope=:slope))
    traced(update; state=S.traced) = compile_state_transition(state, update, (; x=0.5, rate=1.5, y=0.0); bindings=(; curve), outputs=(:y,))
    recorded = (; x=0.5, rate=1.5, y=0.0, at=(; x=1.0, rate=0.5), rates=[1.0, 1.5])
    xs = [0.5, -1.25, 2.0, 0.125, 3.0, -0.75, 1.5, 0.25]
    bank = (; a=0.75, x=xs, v=q, depth=3, heights=4)
    draws = (; position=[1.0 10.0; 2.0 20.0; 3.0 30.0], weight=[1.0, 2.0, 3.0])
    columns, descended = (; X=[1.0 2.0 4.0; 4.0 5.0 5.0], w=[1.0, -1.0]), [2.5 3.5 4.5; 2.5 3.5 4.5]
    # name => (compiled transition, expected outputs, target calls)
    owned(state, update, inputs, outputs) = compile_state_transition(state, update, inputs; outputs)
    # A builder below the compiled transition gives a source and `bindings` of its own, as the warm-up does.
    doubling = PureKernel(S.two_times; have=(:x,), want=:value)
    below(state, update, inputs, outputs; bindings=(;)) = begin
        ctx = ReactiveKernelMethods.MethodSource(; inputs)
        method = ReactiveKernelMethods.kernel_method(ctx, state, update; bindings)
        ReactiveKernelMethods._sampler_transition(method, ReactiveKernelMethods.method_prototypes(ctx), keys(inputs), outputs)
    end
    free(update, inputs, outputs; more=(;)) = compile_state_transition(S.point, update, inputs;
        bindings=(; bindings..., more...), hints, outputs)
    # What the build decides. `branches` counts the branches that are left for the run.
    branches(x::ReactiveKernelMethods.Choose) = 1 + branches(x.yes) + branches(x.no)
    branches(x::ReactiveKernelMethods.Sequence) = sum(branches, x.instructions; init=0)
    branches(x::ReactiveKernelMethods.Repeat) = branches(x.body)
    branches(x) = 0
    chosen = (; a=1.0, x=[1.0, 2.0], part=nothing, mean=0.5)
    build(update, inputs=chosen; constants=(; fast=true)) = compile_state_transition(S.choices, update, inputs; outputs=(:a,), constants)
    fixed = (; bucket=(; structured=true, baseline=false, rounds=3), family=(; scale=:log_scale))
    without = (; a=1.0, x=[1.0, 2.0], bucket=(; loading=[1.0, 2.0], weight=0.5),
        values=(; log_scale=[1.0, 3.0], other=[5.0]), prior=nothing, n=2)
    with = (; without..., prior=(; shift=4.0))
    part(update, inputs=without; constants=fixed) = compile_state_transition(S.parts, update, inputs; outputs=(:a,), constants)
    beside_step(update) = compile_state_transition(S.fixed_beside_a_step, update, (; a=1.0, n=2, bucket=(; weight=0.5));
        outputs=(:a,), constants=(; bucket=(; structured=true, rounds=3)))
    under(fast) = compile_state_transition(S.constant_named_by_build, :add!, (; a=1.0, b=5.0); outputs=(:a,), constants=(; fast))
    decided = [
        "build_constant" => (build(:constant!), (2.0,), 0),
        "build_constant_value" => (build(:constant_value!), (2.0,), 0),
        "build_absent" => (build(:absent!), (3.0,), 0),
        "build_absent_value" => (build(:absent_value!), (3.0,), 0),
        "build_absent_return" => (build(:absent_return!), (4.0,), 0),
        "build_type_number" => (build(:type!), (1.5,), 0),
        "build_type_array" => (build(:type!, (; chosen..., mean=[1.0, 2.0])), (4.0,), 0),
        "build_size" => (build(:size!), (12.0,), 0),
        "build_default_nothing" => (build(:default!), (3.0,), 0),
        "build_given_value" => (build(:given_value!), (6.0,), 0),
        "build_table" => (part(:table!), (4.0,), 0),
        "build_table_value" => (part(:table_value!), (1.5,), 0),
        "build_table_count" => (part(:count!), (7.0,), 0),
        "build_field_name" => (part(:field_name!), (5.0,), 0),
        "build_equation_nothing" => (part(:equation!), (2.0,), 0),
        "build_equation_value" => (part(:equation!, with), (5.0,), 0),
        "build_equation_receiver" => (part(:equation_receiver!), (2.0,), 0),
        "build_equation_receiver_value" => (part(:equation_receiver!, with), (5.0,), 0),
        # `fast = nothing` among the equations, where `constants` gives `fast` too: the equation before it
        # takes the arm that `constants` chooses, `2 * b` or `3 * b`, and the update has `nothing` for the name.
        "build_equation_under_constant" => (under(true), (11.0,), 0),
        "build_equation_under_constant_false" => (under(false), (16.0,), 0),
        "build_fixed_before_keyword" => (beside_step(:before_keyword!), (10.0,), 0),
        "build_fixed_keyword" => (beside_step(:keyword!), (7.0,), 0),
        "build_fixed_operand" => (beside_step(:operand!), (10.0,), 0),
        "build_fixed_choice" => (beside_step(:choice!), (10.0,), 0),
        "build_fixed_in_default" => (beside_step(:default!), (7.0,), 0),
        "build_in_loop_value" => (part(:in_loop!, with), (9.0,), 0),
        "build_forwarded_value" => (part(:forwarded!, with), (7.0,), 0),
    ]
    @test all(branches(s.method.body) == 0 for (_, (s, _, _)) in decided)
    # The build takes no knowledge from an assignment, nor from a literal `true` or `false` that a call
    # gives: the branch on such a name is left for the run. Each of the `assigned_` texts was built with
    # its first arm alone while the build knew the name. The run takes the arm that Julia takes.
    three = (; a=0.0, xs=[1.0, 2.0, 3.0], n=0)
    writer(update) = compile_state_transition(S.writers, update, (; a=1.0, x=[1.0, 2.0], n=2); outputs=(:a,), constants=(; fast=true))
    by_name, by_own = build(:named!), writer(:own!)
    beside = below((S.counts_up, S.sized_beside), :go!, three, (:a,))
    holding, through = owned(S.sized_holding, :go!, three, (:a,)), owned(S.sized_whole, :go!, three, (:a,))
    late = owned(S.sized_late, :go!, (; three..., fresh=false), (:a,))
    stepped = owned(S.sized_stepped, :go!, (; a=0.0, xs=[1.0, 2.0, 3.0]), (:a,))
    left = [
        "build_named" => (by_name, (3.0,), 0),
        "build_literal" => (build(:literal!), (4.0,), 0),
        "build_literal_other" => (build(:literal_other!), (2.0,), 0),
        "assigned_by_another_state" => (beside, (10.0,), 0),
        "assigned_by_a_held_state" => (holding, (10.0,), 0),
        "assigned_through_the_state" => (through, (10.0,), 0),
        "assigned_under_a_condition" => (late, (10.0,), 0),
        "assigned_parameter" => (stepped, (10.0,), 0),
        # Three rounds: the first reads 3, the next two read 4 and 5.
        "assigned_in_a_round" => (owned(S.sized_round, :go!, (; three..., rounds=3), (:a,)), (21.0,), 0),
        # A free update that assigns its own parameter, which was handed a name of `constants`.
        "own_parameter_given_a_constant" => (by_own, (11.0,), 0),
    ]
    # `sized_late` has two branches of the run, each of the others one.
    @test all(branches(s.method.body) == (name == "assigned_under_a_condition" ? 2 : 1) for (name, (s, _, _)) in left)
    # The other arm, of the same method.
    @test only(values(run!(by_name; x=[1.0, 2.0, 3.0]))) == 11.0
    @test all(only(values(run!(s; xs=[1.0, 2.0]))) == 1.0 for s in (beside, holding, through, stepped))
    @test only(values(run!(late; fresh=true))) == 1.0
    @test only(values(run!(by_own; a=200.0))) == 201.0
    # One of the two parts of `size(x, 1) > 0 && a > 0` is left for the run, and
    # `length(x) == 0 && a > 100` is false whatever `a` is.
    mixed = build(:mixed!)
    @test branches(mixed.method.body) == 1
    # What a size decided holds for the sizes that decide it the same way. The
    # program prints each such comparison, and every way of running it tests them.
    holds(s) = String[m.captures[1] for m in eachmatch(r"holds at entry: (.*)", program_text(s))]
    sized, longer = build(:size!), build(:longer!, (; chosen..., mean=[4.0, 5.0, 6.0]))
    sliced, written, computed = build(:sliced!), build(:written!), build(:computed!, (; chosen..., mean=[2.0, 3.0]))
    field = part(:field_size!)
    @test holds(sized) == ["size(x, 1) > 0", "length(x) != 0"]
    # A size that is only assigned to a name decided nothing, so nothing of it is tested at entry.
    @test isempty(holds(by_name))
    @test holds(longer) == ["length(x) < length(mean)"]
    @test holds(sliced) == ["size(x, 1) > 1"]
    # The state's equation `centering = isnothing(prior) ? ...` is decided for each of its methods.
    @test holds(field) == ["isnothing(prior)", "size(bucket.loading, 1) > 1"]
    # The size of an array that the method gives a new value, or computes, is
    # not known before it runs: the arrays it is made from keep the example's size.
    @test holds(written) == ["size(x) == (2,)"]
    @test holds(computed) == ["size(x) == (2,)", "size(mean) == (2,)"]
    @test isempty(holds(build(:constant!)))
    # What `isnothing` or `isa` of an example decided is tested in the same way.
    # `centering` is computed from `prior.shift`, which therefore keeps the example's type.
    absent, typed, there = build(:absent!), build(:type!), part(:equation!, with)
    @test holds(absent) == ["isnothing(part)"]
    @test holds(typed) == ["mean isa Number"]
    @test holds(build(:type!, (; chosen..., mean=[1.0, 2.0]))) == ["!(mean isa Number)"]
    @test holds(part(:equation!)) == ["isnothing(prior)"]
    @test holds(there) == ["!isnothing(prior)", "typeof(prior.shift) == Float64"]
    # Built at 2 for `size(x, 1) > 0`: 3 is taken, 0 is refused.
    @test only(values(run!(sized; x=[1.0, 2.0, 3.0]))) == 12.0
    @test only(values(run!(longer; x=[1.0], mean=[4.0, 5.0]))) == 5.0
    # The resolved program, run by its interpreter with the entries in the order of its inputs.
    resolved(s; given...) = run_resolved(s.program, (merge(s.inputs, (; given...))[n] for n in s.program.inputs)...)
    @test only(resolved(sized; x=[1.0, 2.0, 3.0])) == 12.0
    # An entry that a condition names stays an input of the program though no step reads
    # it. The one step of `absent` is `a = a + 2`, and `part` only decided its branch. Each
    # way of running the method finds `part` among the inputs and tests it there.
    @test :part in absent.program.inputs
    @test !occursin("part", last(split(program_text(absent), "\nprogram\n")))
    for run in ((s; given...) -> run!(s; given...), (s; given...) -> transition!(prepare_julia(s); given...), resolved)
        @test_throws DimensionMismatch run(sized; x=Float64[])
        @test_throws DimensionMismatch run(longer; mean=[4.0, 5.0])
        @test_throws DimensionMismatch run(written; x=[1.0, 2.0, 3.0])
        @test_throws DimensionMismatch run(field; bucket=(; loading=[1.0], weight=0.5))
        @test_throws ArgumentError run(absent; part=[5.0])
        @test_throws ArgumentError run(typed; mean=[1.0, 2.0])
        @test_throws ArgumentError run(there; prior=nothing)
        @test_throws ArgumentError run(there; prior=(; shift=4))
    end
    @test_throws r"built for isnothing\(part\), which decided a branch when it was built; build the method with an example of what it runs on" run!(absent; part=[5.0])
    @test_throws r"built for mean isa Number, which decided a branch" run!(typed; mean=[1.0, 2.0])
    @test_throws r"built for !isnothing\(prior\), which decided a branch" run!(there; prior=nothing)
    @test_throws r"built for typeof\(prior.shift\) == Float64: the type of centering, which the method computes, decided a branch" run!(there; prior=(; shift=4))
    @test_throws r"built for size\(x, 1\) > 0, which decided a branch when it was built \(size\(x, 1\) was 2 at its example\); build the method with an example of the sizes it runs at" run!(sized; x=Float64[])
    @test_throws r"built for length\(x\) < length\(mean\).*length\(x\) was 2 and length\(mean\) was 3" run!(longer; mean=[4.0, 5.0])
    @test_throws r"built for size\(x\) == \(2,\): a size of x, which the method computes, decided a branch" run!(written; x=[1.0, 2.0, 3.0])
    @test_throws r"built for size\(mean\) == \(2,\)" run!(computed; x=[1.0, 2.0], mean=[2.0, 3.0, 4.0])
    @test_throws r"built for size\(bucket.loading, 1\) > 1" run!(field; bucket=(; loading=[1.0], weight=0.5))
    # The route to one kernel tests the same ahead of its first step: the form of
    # the method has a check for each comparison of sizes, and its inputs have
    # the types of the example. Its cases are in resolved_front_end.jl.
    refused = [
        ("build_size", merge(sized.inputs, (; x=Float64[])), "built for size(x, 1) > 0"),
        ("build_longer", merge(longer.inputs, (; mean=[4.0, 5.0])), "built for length(x) < length(mean)"),
        ("build_sliced", merge(sliced.inputs, (; x=[1.0])), "built for size(x, 1) > 1"),
        ("build_written", merge(written.inputs, (; x=[1.0, 2.0, 3.0])), "built for size(x) == (2,)"),
        ("build_field_size", merge(field.inputs, (; bucket=(; loading=[1.0], weight=0.5))), "built for size(bucket.loading, 1) > 1"),
        ("build_absent", merge(absent.inputs, (; part=[5.0])), "built for isnothing(part)"),
        ("build_type_number", merge(typed.inputs, (; mean=[1.0, 2.0])), "built for mean isa Number"),
        ("build_equation_value", merge(there.inputs, (; prior=nothing)), "built for !isnothing(prior)"),
    ]
    nested = (; a=0.0, go=true, n=3, v=[1.0, -1.0, 2.0])
    flagged = (; flags=[true, true, false], v=[1.0, -1.0, 2.0], n=3)
    cases = [
        decided...,
        left...,
        # A loop over three ranges, one whose second range counts up to the index
        # of the first, and one inside a loop that `break` leaves.
        "nest_three_ranges" => (owned(S.nests, :three_ranges!, nested, (:a,)), (26.0,), 0),
        "nest_dependent_range" => (owned(S.nests, :dependent_range!, nested, (:a,)), (15.0,), 0),
        "nest_inside_a_loop" => (owned(S.nests, :inside_a_loop!, nested, (:a,)), (6.0,), 0),
        # `&=` on a field and on an entry, `.&=` and `.|=` on a whole array.
        "narrowed_field" => (owned(S.nests, :narrowed_field!, nested, (:a,)), (0.0,), 0),
        "narrowed_entries" => (owned(S.narrowed, :entries!, flagged, (:flags,)), ([true, false, false],), 0),
        "narrowed_whole" => (owned(S.narrowed, :whole!, flagged, (:flags,)), ([true, false, false],), 0),
        "narrowed_widened" => (owned(S.narrowed, :widened!, flagged, (:flags,)), ([true, true, true],), 0),
        # `_` on the left drops that result: the value exp(rate x), then the slope rate exp(rate x).
        "dropped_second" => (traced(:second!; state=S.dropped), (exp(0.75),), 0),
        "dropped_first" => (traced(:first!; state=S.dropped), (1.5 * exp(0.75),), 0),
        "build_longer" => (longer, (5.0,), 0),
        "build_sliced" => (sliced, (6.0,), 0),
        "build_written" => (written, (3.0,), 0),
        "build_computed" => (computed, (7.0,), 0),
        "build_field_size" => (field, (3.0,), 0),
        "build_mixed" => (mixed, (2.0,), 0),
        "build_mixed_false" => (build(:mixed!, (; chosen..., a=-1.0)), (-1.0,), 0),
        "literal_argument" => (owned(S.average, :literal!, (; m=1.0), (:m,)), (3.0,), 0),
        "expression_argument" => (owned(S.average, :expression!, (; m=1.0), (:m,)), (1.5,), 0),
        "default_input" => (owned(S.average, :default!, (; m=1.0), (:m,)), (1.5,), 0),
        "given_default" => (owned(S.average, :default!, (; m=1.0, rate=2.0), (:m,)), (3.0,), 0),
        "expression_keyword" => (free(S.double_step!, (; phase..., stepsize=h), (:q, :p)), twice, 2),
        # `tick!` adds one to n and returns 2n.
        (string("order_", chop(string(method))) => (owned(S.argument_order, method, (; n, x=0.0), (:x, :n)), S.julia_order(method, n, 0.0), 0)
            for (method, n) in ((:update!, 0.0), (:computed!, 0.0), (:defaults!, 0.0), (:default_reads!, 0.0),
                (:default_outside!, 3.0), (:read_first!, 3.0), (:read_by_call!, 3.0), (:read_by_comma!, 3.0),
                (:read_two_commas!, 3.0), (:read_beside!, 3.0), (:read_in_order!, 3.0), (:read_keyword!, 3.0)))...,
        "order_in_a_header" => (owned(S.header_order, :add!, (; n=1.0), (:n,)), S.julia_header(1.0), 0),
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
        "break_no_round" => (owned(S.flow, :stop!, (; flow..., n=0), (:a,)), (0.0,), 0),
        "break_between" => (owned(S.flow, :stop_between!, flow, (:a,)), (13.0,), 0),
        "break_between_at_once" => (owned(S.flow, :stop_between!, (; flow..., a=4.0), (:a,)), (5.0,), 0),
        "continue_and_break" => (owned(S.flow, :skip_and_stop!, (; flow..., n=9), (:a,)), (6.0,), 0),
        "continue" => (owned(S.flow, :skip!, (; flow..., n=5), (:a,)), (6.0,), 0),
        # (1, 1), (1, 3) and (2, 2) are added: 1 + 3 + 4. Skipping the rest of round i would leave 1.
        "continue_in_nest" => (owned(S.flow, :skip_in_nest!, (; flow..., n=2), (:a,)), (8.0,), 0),
        "continue_in_nest_always" => (owned(S.flow, :skip_in_nest!, (; flow..., go=false, n=2), (:a,)), (0.0,), 0),
        # every i below 3 and none above 3; then neither; then not every and some
        "and_or_update" => (owned(S.flow, :every_and_some!, (; flow..., n=2), (:a,)), (1.0,), 0),
        "and_or_update_neither" => (owned(S.flow, :every_and_some!, (; flow..., n=3), (:a,)), (0.0,), 0),
        "and_or_update_some" => (owned(S.flow, :every_and_some!, (; flow..., n=5), (:a,)), (2.0,), 0),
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
        "solved" => (free(S.solved_trajectory!, (; phase..., stepsize=h, n=3, rounds=9, tolerance=1e-4), (:q, :p, :settled)),
            P.solved(q, p, h, 3, 9, 1e-4)...),
        "solved_at_once" => (free(S.solved_trajectory!, (; phase..., stepsize=h, n=3, rounds=9, tolerance=1.0), (:q, :p, :settled)),
            P.solved(q, p, h, 3, 9, 1.0)...),
        "solve_fails" => (free(S.solved_trajectory!, (; phase..., stepsize=h, n=3, rounds=2, tolerance=1e-9), (:q, :p, :settled)),
            P.solved(q, p, h, 3, 2, 1e-9)...),
        "solve_fails_later" => (free(S.solved_trajectory!, (; q, p=zero(p), stepsize=h, n=3, rounds=2, tolerance=3e-4), (:q, :p, :settled)),
            P.solved(q, zero(p), h, 3, 2, 3e-4)...),
        "solve_no_round" => (free(S.solved_trajectory!, (; phase..., stepsize=h, n=3, rounds=0, tolerance=1.0), (:q, :p, :settled)),
            P.solved(q, p, h, 3, 0, 1.0)...),
        "solve_no_step" => (free(S.solved_trajectory!, (; phase..., stepsize=h, n=0, rounds=9, tolerance=1.0), (:q, :p, :settled)),
            P.solved(q, p, h, 0, 9, 1.0)...),
        "returned_call" => (free(S.scaled_both!, (; phase..., scale=1.5), (:q, :p)), (1.5 .* q, 3.0 .* p), 0),
        "guarded" => (free(S.guarded_trajectory!, (; phase..., stepsize=h, n=3, limit=1e3), (:q, :p, :kept)),
            P.guarded(q, p, h, 3, 1e3)...),
        "guard_fails" => (free(S.guarded_trajectory!, (; phase..., stepsize=h, n=3, limit=0.1), (:q, :p, :kept)),
            P.guarded(q, p, h, 3, 0.1)...),
        "guard_no_step" => (free(S.guarded_trajectory!, (; phase..., stepsize=h, n=0, limit=1e3), (:q, :p, :kept)),
            P.guarded(q, p, h, 0, 1e3)...),
        "owned_points" => (compile_state_transition(S.two_ends, :extend!, (; phase..., stepsize=h);
            bindings, hints=(; init=hints), outputs=(:gap,)), (P.energy(fwd...) - P.energy(bwd...),), 3),
        "swap" => (owned(S.swapped, :swap!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:a, :b)), ([3.0, 4.0], [1.0, 2.0]), 0),
        "swap_entries" => (owned(S.swapped, :bank_swap!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:a,)), ([2.0, 1.0],), 0),
        "set_entry" => (owned(S.swapped, :set_entry!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:a,)), ([1.0, 4.0],), 0),
        # Rows 1 and 3 of x = 1:4 and of the 4 by 4 matrix that holds 1:16 by column.
        "index_vector" => (owned(S.restricted, :evaluate!, (; value=0.0, picked=zeros(2, 4), tail=0.0, x=[1.0, 2.0, 3.0, 4.0],
            A=reshape(collect(1.0:16.0), 4, 4), rows=[1, 3]), (:value, :picked, :tail)),
            (136.0, [1.0 5.0 9.0 13.0; 3.0 7.0 11.0 15.0], 8.0), 0),
        # x - y = [0.5, 1.5], and half of its outer product.
        "kernel_with_one_result" => (owned(S.spreads, :add!, (; x=[1.0, 2.0], y=[0.5, 0.5]), (:total,)),
            ([0.125 0.375; 0.375 1.125],), 0),
        # Entries 4 and 2 take 10 and 20, then give up 1 and 0.5.
        "write_index_vector" => (owned(S.placed, :place!, (; point=[1.0, 2.0, 3.0, 4.0], entries=[4, 2],
            values=[10.0, 20.0], shift=[1.0, 0.5]), (:point,)), ([1.0, 19.5, 3.0, 9.0],), 0),
        # Entry 2 is written twice: it holds 20, then 20 - 0.5.
        "write_repeated_index" => (owned(S.placed, :place!, (; point=[1.0, 2.0, 3.0, 4.0], entries=[2, 2],
            values=[10.0, 20.0], shift=[1.0, 0.5]), (:point,)), ([1.0, 19.5, 3.0, 4.0],), 0),
        # The 3 by 4 matrix that holds 1:12 by column: rows 3 and 1, then columns 4 and 2.
        "write_rows" => (owned(S.grid, :rows!, (; A=reshape(collect(1.0:12.0), 3, 4), picked=[3, 1],
            V=[-2.0 -4.0 -6.0 -8.0; -1.0 -3.0 -5.0 -7.0]), (:A,)),
            ([-1.0 -3.0 -5.0 -7.0; 2.0 5.0 8.0 11.0; -2.0 -4.0 -6.0 -8.0],), 0),
        "write_columns" => (owned(S.grid, :columns!, (; A=reshape(collect(1.0:12.0), 3, 4), picked=[4, 2],
            V=[-1.0 -4.0; -2.0 -5.0; -3.0 -6.0]), (:A,)),
            ([1.0 -4.0 7.0 -1.0; 2.0 -5.0 8.0 -2.0; 3.0 -6.0 9.0 -3.0],), 0),
        "column_sum" => (owned(S.binned, :add_columns!, binned, (:total,)), ([3.0 1.0 5.0; 5.0 0.0 3.0],), 0),
        "column_from_itself" => (owned(S.binned, :reflect_columns!, binned, (:total,)), ([6.0 2.0 10.0; 10.0 0.0 6.0],), 0),
        # Slot 3 reads the column that slot 1 moved: dot([3, 7], [3.5, 8.5]) = 70.
        "slices_in_a_call_and_an_expression" => (owned(S.stations, :visit!, stations, (:mean, :total)),
            ([1.0 4.0 5.0; 4.0 9.0 12.0], [33.0, 0.0, 70.0, 48.0]), 0),
        # value + 2 slope = (1 + 2 rate) exp(rate x) = 4 exp(0.75)
        "results_by_field" => (traced(:by_field!), (4 * exp(0.75),), 0),
        "results_by_name" => (traced(:by_name!), (4 * exp(0.75),), 0),
        # value + slope (1 - x) = (1 + rate (1 - x)) exp(rate x) = 1.75 exp(0.75)
        "results_in_kernel" => (traced(:from_kernel!; state=S.touched), (1.75 * exp(0.75),), 0),
        "results_in_equation" => (traced(:from_equation!; state=S.touched), (1.75 * exp(0.75),), 0),
        "function_passed_on" => (traced(:passed_on!), (1.75 * exp(0.75),), 0),
        # at x = 1 the tangent is read where it touches: exp(1.5)
        "function_passed_on_twice" => (traced(:passed_on_twice!), (1.75 * exp(0.75) + exp(1.5),), 0),
        # twice the tangent: 2 (1 + rate (1 - x)) exp(rate x) = 3.5 exp(0.75)
        "function_handed_on" => (traced(:handed_on!), (3.5 * exp(0.75),), 0),
        "function_handed_on_in_equation" => (traced(:from_kernel!; state=S.handed_on), (3.5 * exp(0.75),), 0),
        # the tangent at x + 0.5 = 1, where it is read: exp(1.5)
        "function_expression_argument" => (traced(:unnamed_argument!), (exp(1.5),), 0),
        "results_by_position" => (traced(:by_position!), (4 * exp(0.75),), 0),
        # at x + 0.5 = 1: (1 + 2 rate) exp(rate) = 4 exp(1.5)
        "results_expression_argument" => (traced(:shifted!), (4 * exp(1.5),), 0),
        # line - height = slope (1 - x) = 0.75 exp(0.75)
        "function_results_by_field" => (traced(:passed_by_field!), (0.75 * exp(0.75),), 0),
        "function_results_by_name" => (traced(:passed_by_name!), (0.75 * exp(0.75),), 0),
        "function_results_by_position" => (traced(:passed_by_position!), (0.75 * exp(0.75),), 0),
        # `bindings` is read before the module: half the tangent, 0.875 exp(0.75)
        "function_bound_before_module" => (compile_state_transition(S.traced, :passed_on!, (; x=0.5, rate=1.5, y=0.0);
            bindings=(; curve, tangent=S.half_tangent), outputs=(:y,)), (0.875 * exp(0.75),), 0),
        # A value of the method with the name of a function of `bindings` is the value among the arguments of
        # a call: the method is the same with the function given and without it.
        "function_name_of_a_value" => (compile_state_transition(S.named_as_function, :assigned!, (; a=1.0, y=0.0);
            bindings=(; g=doubling), outputs=(:flag,)), (true,), 0),
        "function_name_of_a_value_not_given" => (owned(S.named_as_function, :assigned!, (; a=1.0, y=0.0), (:flag,)), (true,), 0),
        # at 3 the first two tests are false and the third is true
        "function_name_of_a_value_in_join" => (compile_state_transition(S.named_as_function, :join!, (; a=3.0, y=0.0);
            bindings=(; uturn=doubling), outputs=(:flag,)), (true,), 0),
        # the tangent at x = 0.5 with the rate 1, read at 1: (1 + (1 - x)) exp(x) = 1.5 exp(0.5)
        "function_beside_value_of_that_name" => (compile_state_transition(S.named_as_function, :beside!, (; a=0.5, y=0.0);
            bindings=(; curve, rate=doubling), outputs=(:y,)), (1.5 * exp(0.5),), 0),
        # A compiled transition refuses an input that is also given in `bindings`. A builder's own source takes it.
        "function_name_of_an_input" => (below(S.input_named_as_function, :go!, (; a=1.0, g=2.0, y=0.0), (:y,);
            bindings=(; g=doubling)), (3.0,), 0),
        # The call of an update is a call: the argument is the rate at the call, 1.5, and the update doubles the
        # field before it reads the argument, so 1.5 + 3. The same with the function given and without it.
        "function_name_of_a_value_given_to_a_routine" => (compile_state_transition(S.held_as_value, :go!, (; a=1.0, y=0.0);
            bindings=(; rate=doubling), outputs=(:y,)), (4.5,), 0),
        "function_name_of_a_value_given_to_a_routine_not_given" => (owned(S.held_as_value, :go!, (; a=1.0, y=0.0), (:y,)),
            (4.5,), 0),
        "kernel_results_by_field" => (owned(S.recorded, :by_field!, recorded, (:y,)), (4 * exp(0.75),), 0),
        "kernel_results_by_name" => (owned(S.recorded, :by_name!, recorded, (:y,)), (4 * exp(0.75),), 0),
        "kernel_results_by_position" => (owned(S.recorded, :by_position!, recorded, (:y,)), (4 * exp(0.75),), 0),
        "kernel_results_returned_by_position" => (owned(S.recorded, :returned_by_position!, recorded, (:y,)), (4 * exp(0.75),), 0),
        "kernel_results_returned_by_name" => (owned(S.recorded, :returned_by_name!, recorded, (:y,)), (4 * exp(0.75),), 0),
        "kernel_expression_argument" => (owned(S.recorded, :expression!, recorded, (:y,)), (4 * exp(1.5),), 0),
        # at x = 1 with rate 0.5: (1 + 2 rate) exp(rate x) = 2 exp(0.5)
        "kernel_path_argument" => (owned(S.recorded, :path!, recorded, (:y,)), (2 * exp(0.5),), 0),
        "kernel_slice_argument" => (owned(S.recorded, :slice!, recorded, (:y,)), (4 * exp(0.75),), 0),
        "kernel_called_twice" => (owned(S.recorded, :twice!, recorded, (:y,)), (exp(0.75) + exp(1.5),), 0),
        # 0.5 + 1 * 1 + 2 * 2, and 0.5 alone over an empty range
        "sum_with_init" => (owned(S.summed, :weigh!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (5.5,), 0),
        "sum_with_init_empty" => (owned(S.summed, :weigh!, (; total=1.0, A=zeros(2, 0), v=zeros(0)), (:total,)), (0.5,), 0),
        # (1 + 3) * 1 + (2 + 4) * 2, and the zero over an empty range
        "sum_with_init_two_ranges" => (owned(S.summed, :weigh_columns!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (16.0,), 0),
        "sum_with_init_two_ranges_empty" => (owned(S.summed, :weigh_columns!, (; total=1.0, A=zeros(2, 0), v=zeros(0)), (:total,)),
            (0.0,), 0),
        # 0.5 + 2 * 2; the first column of X; 1 * 1 + 2 * 2; (1 + 2) / 2 + 1
        "sum_with_condition" => (owned(S.summed, :weigh_later!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (4.5,), 0),
        "sum_variable_named_as_input" => (owned(S.summed, :first_column!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (4.0,), 0),
        "sum_over_input_named_as_variable" => (owned(S.summed, :squares!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (5.0,), 0),
        "sum_makes_value" => (owned(S.summed, :halved!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (2.5,), 0),
        # the mean is 1.5, and both entries are 0.5 away from it
        "sum_from_zero_of_terms" => (owned(S.summed, :centred!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,)), (1.0,), 0),
        # One equation that Julia owns, with a variable of its own.
        "comprehension_over_values" => (owned(S.squared, :square!, (; v=[1.0, 2.0], w=zeros(2)), (:w,)), ([1.0, 4.0],), 0),
        "same_value_twice" => (owned(S.swapped, :ends!, (; a=[1.0, 2.0], b=[3.0, 4.0]), (:total,)), ([4.0, 6.0],), 0),
        "old_values" => (owned(S.dependent, :old_total!, (; a=[1.0, 2.0], c=5.0, d=[3.0, 4.0]), (:a, :c, :total)), ([6.0, 8.0], 4.0, 14.0), 0),
        "written_field" => (owned(S.dependent, :set_total!, (; a=[1.0, 2.0], c=5.0, d=[3.0, 4.0]), (:a, :total)), ([6.0, 8.0], 10.0), 0),
        "record_value" => (owned(S.moments, :push!, (; a=record, x=3.0), (:a, :sd)), (updated, sqrt(updated.var)), 0),
        "bank_records" => (owned(S.banked, :tree!, bank, (:tree,)), (P.tree(xs, q),), 0),
        "bank_one_entry" => (owned(S.banked, :tree!, (; bank..., depth=0), (:tree,)), (P.tree(xs[1:1], q),), 0),
        "bank_from_zero" => (owned(S.banked, :tree_from_zero!, bank, (:tree,)), (P.tree(xs, q),), 0),
        "bank_values" => (owned(S.banked, :backwards!, bank, (:folded, :weight)), P.backwards(0.75, q, 4), 0),
        "bank_indexed" => (owned(S.banked, :indexed!, bank, (:row, :scale)), (3 .* q, 2.25), 0),
        "bank_field_inside" => (owned(S.banked, :field_inside!, bank,
            (:doubled, :summed, :beyond, :first_value, :added)), P.field_inside(xs, q), 0),
        "given_entries" => (compile_state_transition(S.given_draws, :entry!, (; draws, k=2); outputs=(:z, :y, :last_drawn, :around)),
            ([4.0, 40.0], 4.0, [5.0, 50.0], [3.5, 21.5]), 0),
        "stale_before_loop" => (owned(S.speeding, :run!, (; q, p, h, n=2, limit=1e3), (:q, :p, :out)), P.speeding(q, p, h, 2), 0),
        "stale_no_round" => (owned(S.speeding, :run!, (; q, p, h, n=0, limit=1e3), (:q, :p, :out)), P.speeding(q, p, h, 0), 0),
        "bank_field" => (owned(S.banked, :field!, bank, (:root_value, :root_moment)), Tuple(P.tree(xs, q)), 0),
        "member_update" => (owned(S.two_tallies, :see!, (; tallies..., x=3.0),
            (:whole_n, :whole_total, :count, :amount, :spread)), (2.0, 8.0, 2.0, 16.0, -4.0), 0),
        "member_update_skipped" => (owned(S.two_tallies, :see!, (; tallies..., x=0.5),
            (:whole_n, :whole_total, :count, :amount, :spread)), (2.0, 3.0, 1.0, 4.0, -2.5), 0),
        "member_argument_held" => (owned(S.two_tallies, :again!, (; tallies..., x=3.0), (:whole_n, :whole_total)), (1.0, 4.0), 0),
        "member_given_default" => (owned(S.two_tallies, :again!, (; tallies..., x=3.0, whole_scale=3.0),
            (:whole_n, :whole_total)), (1.0, 6.0), 0),
        "member_as_argument" => (owned(S.two_tallies, :raise!, (; tallies..., x=3.0), (:whole_n, :whole_total, :spread)),
            (1.0, 5.0, 1.0), 0),
        "member_of_member" => (owned(S.holder_of_holder, :deep!, (; x=3.0, held_inside_n=0.0, held_inside_total=1.0),
            (:held_inside_n, :held_inside_total)), (2.0, 13.0), 0),
        # A field through the receiver in a state that another state holds is the held state's own, by
        # `self.seen` and by `t.seen` in a free update given the state whole. Up to 0.1.94 both were the
        # holder's `seen`.
        "member_through_receiver" => (owned(S.holds_sightings, :receiver!, (; seen=10.0, inner_seen=0.0), (:seen, :inner_seen)),
            (20.0, 2.0), 0),
        # The receiver and the name alone give the same count.
        "member_receiver_and_name" => (owned(S.holds_sightings, :mixed!, (; seen=10.0, inner_seen=0.0), (:inner_seen,)), (3.0,), 0),
        "member_name_alone" => (owned(S.holds_sightings, :names!, (; seen=10.0, inner_seen=0.0), (:inner_seen,)), (3.0,), 0),
        # The held state's `level` is the holder's `mode`, and the held state fixed a `mode` of its own:
        # the write to `level` was refused up to 0.1.94.
        "held_given_a_quantity_spelt_as_its_fixed_name" => (owned(S.holds_levelled, :go!, (; mode=1.0, prior=nothing), (:mode,)),
            (2.0,), 0),
        "pure_recurrence" => (owned(S.cascade, :settled, (; x=[1.0, 2.0], L=[0.0 0.0; 0.5 0.0]), (:energy,)), (3.625,), 0),
        "pure_with_arguments" => (owned(S.springs, :energy, (; stiffness=2.0, a=[1.0, 2.0], b=[3.0, 5.0]), (:value,)), (13.0,), 0),
        "mapped_kernel" => (owned(S.descent, :step!, (; columns..., rate=0.5), (:X, :values)), (descended, [4.5, 4.5, 0.5]), 0),
        "mapped_given_kernel" => (compile_state_transition(S.descent, :given!, (; columns..., rate=0.5);
            bindings=(; cell=S.projection), outputs=(:X,)), (descended,), 0),
        "mapped_numbers" => (owned(S.ledger, :total, (; v=[1.0, 2.0, 3.0], w=[1.0, -1.0]), (:result,)), (24.0,), 0),
    ]
    @test calls[] == 0
    @testset "$name" for (name, (s, expected, n)) in cases
        native = prepare_julia(s)
        calls[] = 0
        @test isapprox_values(values(run!(s)), expected)
        @test calls[] == n
        @test isapprox_values(values(transition!(native)), expected)
        @test calls[] == 2n
    end
    # A state that another state holds, in the texts of the repairs after 0.1.95. Each is built by itself, so
    # that a text which is refused costs its own test and not the list above.
    kept = (; out=0.0, inner_total=0.0, spare_total=1.0)
    held_kept = (; n=7.0, seen=0.0, m_n=5.0, m_out=0.0, m_inner_total=0.0, m_spare_total=1.0)
    reaches(update) = owned(S.reaches_in, update,
        (; x=3.0, out=0.0, m_inner_n=0.0, m_inner_total=1.0, other_inner_n=0.0, other_inner_total=10.0),
        (:out, :m_inner_n, :m_inner_total))
    spans(update) = owned(S.holds_spans, update, (; a=1.0, b=3.0, x=2.0, out=0.0), (:out,))
    mean_inputs = (; stats=(; mu=1.0, n=3), spare=(; mu=9.0, n=8), out=0.0)
    means(update; state=S.holds_mean) = owned(state, update, mean_inputs, (:out, :stats, :spare))
    computed_mean(update) = compile_state_transition(S.holds_computed, update, (; x=1.0, out=0.0); outputs=(:out, :stats),
        hints=(; stats=(; mu=0.0, n=0.0)))
    left_out(update; outputs=(:out,)) = owned(S.holds_noted, update,
        (; sum_a=0.0, sum_b=0.0, x=2.0, n=3, out=0.0), outputs)
    spd = [4.0 1.0; 1.0 3.0]
    # The build knows no shape for a field of the factor, so each field that an update reads has its hint.
    factor(update; outputs=(:out,)) = compile_state_transition(S.holds_factor, update, (; A=spd, out=0.0); outputs,
        hints=(; F_factors=zeros(2, 2), F_info=0))
    results(update; flag=true) = compile_state_transition(S.takes_results, update, (; x=0.5, rate=1.5,
        spare=(; value=5.0, slope=7.0), flag, out=0.0); outputs=(:out,), bindings=(; curve))
    copied_results(update) = compile_state_transition(S.copies_results, update, (; x=0.5, rate=1.5,
        spare=(; value=5.0, slope=7.0), out=0.0); outputs=(:out,), bindings=(; curve))
    clears(update) = owned(S.clears_mean, update, (; stats=(; mu=1.0, n=3), out=0.0), (:out, :stats))
    entries(update) = owned(S.holds_entries, update, (; a=(; v=[1.0, 2.0], scale=2.0), w=[3.0, 4.0], out=0.0), (:out, :a))
    copies_back(update) = compile_state_transition(S.holds_two_back, update, (; a=1.0, b=2.0, flag=false);
        outputs=(:a, :flag), constants=(; fast=true))
    through_copy(update; flag=false, outputs=(:a, :flag)) = compile_state_transition(S.holds_copies, update,
        (; a=1.0, b=2.0, flag); outputs, constants=(; fast=true))
    both_ways(update; outputs=(:b,)) = compile_state_transition(S.holds_both_ways, update, (; a=1.0, b=2.0); outputs,
        constants=(; fast=true, rule=(; on=true)))
    two_tables(on) = compile_state_transition(S.holds_two_tables, :go!, (; a=1.0, b=2.0); outputs=(:a,),
        constants=(; left=(; on=true), right=(; on)))
    saves(update, outputs=(:a,)) = compile_state_transition(S.holds_saved, update, (; a=1.0, b=2.0, flag=false, n=2);
        outputs, constants=(; fast=true))
    steps_of(update, outputs) = compile_state_transition(S.holds_saved_step, update, (; a=1.0, b=2.0, level=4.0);
        outputs, constants=(; family=:normal))
    rules(update, outputs) = compile_state_transition(S.holds_ruled, update, (; a=1.0, b=2.0, flag=false);
        outputs, constants=(; rule=(; on=true)))
    # A name of its own: the set "refused where the method is built" below has a `counts` with keywords too, and one
    # local name for both stops Julia at the first of the two.
    spelt_counts(update; outputs=(:out,)) = compile_state_transition(S.holds_counted, update, (; n=3.0, k=5.0, out=0.0); outputs,
        constants=(; warm_steps=100))
    @testset "$name" for (name, build, expected) in [
            # A copy from a held state whose field stands for a name of `constants` into one whose field is a
            # value of the run sets that value: `flag` is `true` after it, and `add!` takes the arm for it.
            # Up to 0.1.95 the field was left out of the copy without a word, `flag` stayed `false`, and the
            # first three gave (12.0, false). The last two copied from a quantity `fast` that nothing had set.
            ("held_copy_sets_constant", () -> copies_back(:go!), (3.0, true)),
            ("held_assignment_sets_constant", () -> copies_back(:named!), (3.0, true)),
            ("held_copy_in_free_update_sets_constant", () -> copies_back(:handed!), (3.0, true)),
            ("held_copy_by_value_sets_constant", () -> copies_back(:by_value!), (3.0, true)),
            ("held_copy_sets_constant_told_elsewhere", () -> copies_back(:told_elsewhere!), (3.0, true)),
            # A name of `constants` that a call is told where the run does not come. In 0.1.95 the call alone set it, so
            # each of these was refused: a path of the run read a value that nothing on it had given. In the second the
            # copy takes the number by itself, and the function after it reads the name.
            ("held_function_has_constant_told_elsewhere", () -> through_copy(:function_told_elsewhere!), (20.0, false)),
            ("held_copy_of_copy_sets_constant_told_elsewhere", () -> through_copy(:copy_told_elsewhere!), (23.0, true)),
            ("constant_read_told_elsewhere", () -> through_copy(:read_told_elsewhere!), (2.0, false)),
            # The same through a copy under a new name, which was built in 0.1.95 and left the field out: `flag`
            # stayed as it was. Two were right or refused there: `held_copy_of_changed_copy`, where the text assigns
            # the field of the copy, and `held_function_has_constant`, where the function had no such field.
            ("held_copy_of_copy_sets_constant", () -> through_copy(:go!), (3.0, true)),
            ("held_assignment_of_copy_sets_constant", () -> through_copy(:named!), (3.0, true)),
            ("held_copy_of_copy_in_free_update", () -> through_copy(:handed!), (3.0, true)),
            ("held_copy_of_copy_by_value", () -> through_copy(:by_value!), (3.0, true)),
            ("held_copy_of_copy_of_copy", () -> through_copy(:of_copy!), (3.0, true)),
            ("held_copy_of_spread_sets_constant", () -> through_copy(:spread!), (3.0, true)),
            ("held_copy_of_changed_copy", () -> through_copy(:changed!; flag=true), (12.0, false)),
            ("held_function_has_constant", () -> through_copy(:function_of!), (20.0, false)),
            # A save and a restore: `a` is 1.0 again, and `add!` takes the arm for `fast`.
            ("held_saved_and_restored", () -> saves(:go!), (2.0,)),
            ("held_saved_and_restored_after_a_call", () -> saves(:told!), (3.0,)),
            ("held_saved_and_assigned", () -> saves(:named!), (2.0,)),
            ("held_saved_and_restored_by_value", () -> saves(:by_value!), (2.0,)),
            ("held_saved_twice_and_restored", () -> saves(:of_copy!), (2.0,)),
            ("held_saved_and_restored_in_loop", () -> saves(:in_loop!), (7.0,)),
            ("held_saved_and_changed_after", () -> saves(:changed_after!), (102.0,)),
            ("held_saved_and_changed_beside", () -> saves(:changed_beside!), (2.0,)),
            ("held_saved_again_in_loop", () -> saves(:saved_again!), (3.0,)),
            ("held_saved_in_bank", () -> saves(:in_bank!), (2.0,)),
            ("held_from_bank_sets_constant", () -> saves(:into_spare!, (:b, :flag)), (2.0, true)),
            ("held_saved_symbol_restored", () -> steps_of(:restored!, (:a, :b)), (1.0, 2.0)),
            ("held_copy_given_value_for_symbol", () -> steps_of(:given!, (:a, :b)), (6.0, 2.0)),
            # What an equation of the held state fixed. In 0.1.95 the first gave (12.0, false).
            ("held_copy_sets_fixed", () -> rules(:go!, (:a, :flag)), (3.0, true)),
            ("held_fixed_saved_and_restored", () -> rules(:restored!, (:b,)), (3.0,)),
            # In 0.1.95 the function had no field `enabled`.
            ("held_function_has_fixed", () -> rules(:function_of!, (:a,)), (20.0,)),
            # One value that the build knows in two ways is one value: built, as in 0.1.95.
            ("held_copy_constant_onto_fixed", () -> both_ways(:go!), (2.0,)),
            ("held_copy_of_copy_constant_onto_fixed", () -> both_ways(:of_copy!), (2.0,)),
            ("held_copy_fixed_onto_constant", () -> both_ways(:back!; outputs=(:a,)), (3.0,)),
            ("bank_of_two_tables_with_one_value", () -> two_tables(true), (2.0,)),
            # `warm.steps` is 6 and `warm_steps` of `constants` is 100. The first two gave 200 and 103 in 0.1.95.
            ("held_value_spelt_as_constant_read", () -> spelt_counts(:read!), (106.0,)),
            ("held_value_spelt_as_constant_in_update", () -> spelt_counts(:grown!), (9.0,)),
            # The caller has the state's own value as `warm_steps_`.
            ("held_value_spelt_as_constant_returned", () -> spelt_counts(:read!; outputs=(:warm_steps_,)), (6.0,)),
            ("held_value_spelt_as_constant_copied", () -> spelt_counts(:copied!), (6.0,)),
            ("held_input_from_constant_of_its_spelling", () -> compile_state_transition(S.holds_ungiven_gate, :go!, (; a=1.0);
                outputs=(:a,), constants=(; gate_enabled=true)), (2.0,)),
            # The holder handed whole to an update of the state it holds: `whole.seen` there is the holder's
            # `seen`. 0.1.95 read and wrote the held state's own `inner_seen` in its place, so the first
            # gave (5.0, 2.0) and the second left `seen` at 5.0.
            ("holder_handed_to_held_read", () -> owned(S.hands_itself, :go!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (5.0, 6.0)),
            ("holder_handed_to_held_write", () -> owned(S.hands_itself, :back!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (1.0, 1.0)),
            # The holder given whole where the state is held is the holder too. In 0.1.95 the first gave
            # (5.0, 2.0) and the second left `seen` at 5.0, since the held state has a `seen` of its own. The
            # third gave 5.0 there as well: `part` has no `n`, and the name was the quantity of that spelling.
            ("holder_kept_read", () -> owned(S.gives_itself, :go!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (5.0, 6.0)),
            ("holder_kept_write", () -> owned(S.gives_itself, :back!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (1.0, 1.0)),
            ("holder_kept_other_name", () -> owned(S.holds_part, :go!, (; kept..., n=5.0), (:n, :inner_total)), (5.0, 5.0)),
            ("holder_kept_copied", () -> owned(S.holds_part, :copied!, (; kept..., n=5.0), (:inner_total, :spare_total)),
                (6.0, 6.0)),
            ("holder_kept_function", () -> owned(S.holds_part, :function_of!, (; kept..., n=5.0), (:inner_total, :out)),
                (5.0, 10.0)),
            # The holder is itself held: its `n` is `m_n`. In 0.1.95 the first took the outer `n`, and gave 7.0.
            ("held_holder_kept", () -> owned(S.holds_holder, :outer!, held_kept, (:m_inner_total,)), (5.0,)),
            ("held_holder_two_dots", () -> owned(S.holds_holder, :two_dots!, held_kept, (:seen,)), (5.0,)),
            # In a copy of the holder the holder is the copy.
            ("copied_holder_read", () -> owned(S.holds_holder, :copied!, held_kept, (:seen, :m_n)), (5.0, 0.0)),
            ("copied_holder_written", () -> owned(S.holds_holder, :copy_written!, held_kept, (:seen, :m_n)), (1.0, 5.0)),
            ("copied_holder_copied", () -> owned(S.holds_holder, :copy_of_copy!, held_kept, (:seen, :m_n)), (5.0, 2.0)),
            # One dot deep in a free update, where the held state and the module both have the update. In
            # 0.1.95 the free one ran, and gave 12.0.
            ("one_dot_call_own_update", () -> owned(S.holds_hoisted, :go!, (; x=0.0, inner_n=2.0), (:inner_n,)), (3.0,)),
            # A copy between two held states that were given the same name of `constants`, or two names with one value:
            # built, as before.
            ("held_copy_same_constant", () -> compile_state_transition(S.holds_twins, :go!, (; a=1.0, b=2.0); outputs=(:a,),
                constants=(; fast=true)), (3.0,)),
            ("held_copy_two_names_one_value", () -> compile_state_transition(S.holds_two_names, :go!, (; a=1.0, b=2.0);
                outputs=(:a,), constants=(; fast=true, quick=true)), (3.0,)),
            # A field two dots deep is the inner state's: read, written, and its update called. Up to
            # 0.1.95 the first two were a field of a quantity `m_inner` that nothing has, and the build
            # asked for an example of it; the third found no update.
            ("two_dots_read", () -> reaches(:read!), (4.0, 1.0, 4.0)),
            ("two_dots_write", () -> reaches(:write!), (4.0, 0.0, 3.0)),
            ("two_dots_call", () -> reaches(:call!), (1.0, 1.0, 4.0)),
            # A copy of the whole of a state that holds a state copies the inner state's values with it.
            ("two_dots_copy", () -> reaches(:copied!), (13.0, 1.0, 13.0)),
            # A record that the equations of a held state make. The first four were not built up to 0.1.95:
            # `m.reach` was a bare name that no quantity has. The two copies were, and left the record's
            # values out without a word: `m.reach.hi` stayed 3.0, and each gave 4.0.
            ("held_record_read", () -> spans(:read!), (4.0,)),
            ("held_record_write", () -> spans(:write!), (1.0,)),
            ("held_record_handed", () -> spans(:handed!), (4.0,)),
            ("held_record_in_function", () -> spans(:function_of!), (4.0,)),
            ("held_record_copied", () -> spans(:copied!), (6.0,)),
            ("held_record_assigned", () -> spans(:named!), (6.0,)),
            # A named tuple that the caller carries and that only a held state writes comes back as written,
            # and a function that reads it whole after the write gets the written value. Up to 0.1.95
            # `stats` came back as it went in, with `mu = 1.0`, and `out` was 1.0; `whole!` and `filled!` were not
            # built.
            ("carried_by_field", () -> means(:by_field!), (2.0, (; mu=2.0, n=3), (; mu=9.0, n=8))),
            ("carried_whole", () -> means(:whole!), (3.0, (; mu=3.0, n=3), (; mu=9.0, n=8))),
            ("carried_handed", () -> means(:handed!), (2.0, (; mu=2.0, n=3), (; mu=9.0, n=8))),
            ("carried_then_assigned", () -> means(:then_spare!), (2.0, (; mu=9.0, n=8), (; mu=9.0, n=8))),
            ("carried_after_assigned", () -> means(:from_spare!), (10.0, (; mu=10.0, n=8), (; mu=9.0, n=8))),
            ("carried_from_function", () -> means(:from_function!), (6.0, (; mu=6.0, n=3), (; mu=9.0, n=8))),
            ("carried_filled", () -> means(:filled!; state=S.fills_mean), (9.0, (; mu=9.0, n=8), (; mu=9.0, n=8))),
            ("carried_kept", () -> means(:kept!), (2.0, (; mu=3.0, n=3), (; mu=2.0, n=3))),
            ("carried_told", () -> means(:told!), (1.0, (; mu=2.0, n=3), (; mu=9.0, n=8))),
            # Told whole as `before`, it stays the value of the call.
            ("carried_told_whole", () -> owned(S.holds_keeps_mean, :go!, (; stats=(; mu=1.0, n=3), out=0.0), (:out, :stats)),
                (1.0, (; mu=2.0, n=3))),
            ("carried_entry", () -> entries(:marked!), (24.0, (; v=[10.0, 2.0], scale=2.0))),
            ("carried_array", () -> entries(:taken!), (14.0, (; v=[3.0, 4.0], scale=2.0))),
            ("carried_only_read", () -> means(:only_read!), (2.0, (; mu=1.0, n=3), (; mu=9.0, n=8))),
            ("carried_in_phase_point", () -> compile_state_transition(S.mean_point, S.nudge_point!,
                (; stats=(; mu=1.0, n=3)); outputs=(:before, :after, :stats), hints=(; centre=0.0)),
                (1.0, 2.0, (; mu=2.0, n=3))),
            ("carried_computed", () -> computed_mean(:by_field!), (3.0, (; mu=3.0, n=1.0))),
            ("carried_computed_whole", () -> computed_mean(:whole!), (4.0, (; mu=4.0, n=1.0))),
            # A field that a copy leaves out, and that the method does not read as it was left. `b.total` is copied.
            ("left_out_not_read", () -> left_out(:returned!), (7.0,)),
            ("left_out_given_again", () -> left_out(:given_again!), (20.0,)),
            ("left_out_before", () -> left_out(:before!), (2.0,)),
            ("left_out_nowhere", () -> left_out(:first_values!), (4.0,)),
            # A field of a value that is no named tuple is written, and the whole is not read after that: as in 0.1.95.
            ("factor_told", () -> factor(:told!), (3 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_read_before", () -> factor(:read_before!), (logdet(Symmetric(spd)),)),
            ("factor_by_field", () -> factor(:by_field!), (2 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_by_other_field", () -> factor(:by_other_field!), (1.0,)),
            ("told_same_fields", () -> clears(:same!), (0.0, (; mu=1.0, n=3))),
            # The caller's named tuple takes the whole value. In 0.1.95 `stats` stayed as it was.
            ("told_and_assigned", () -> clears(:settled!), (2.0, (; mu=2.0, n=3))),
            # The phase point moves with it. In 0.1.95 a copy of it did, and `out` was 35.0.
            ("default_names_phase_point", () -> owned(S.holds_spot, :go!, (; x=1.5, out=0.0), (:out,)), (55.0,)),
            # The named tuple of a kernel's results takes a whole value, and no result is read by itself after that.
            ("results_given_whole", () -> results(:whole!), (12.0,)),
            ("results_given_whole_in_an_arm", () -> results(:in_an_arm!), (12.0,)),
            ("results_computed_beside_an_arm", () -> results(:in_an_arm!; flag=false), (2.5 * exp(0.75),)),
            ("results_read_before", () -> results(:read_before!), (exp(0.75),)),
            ("results_computed_again", () -> results(:computed_again!), (exp(2.25),)),
            ("results_one_written", () -> results(:one_written!), (1.0 + 1.5 * exp(0.75),)),
            ("results_whole_from_copy", () -> copied_results(:whole!), (12.0,)),
            ("results_copied_and_unread", () -> copied_results(:unread!), (0.5,)),
            ("own_other_fields", () -> clears(:by_default!), (7.0, (; mu=1.0, n=3))),
        ]
        s = build()
        native = prepare_julia(s)
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(native)), expected)
    end
    # Up to 0.1.95 `in_loop!` gave `out = 2.0`, what `b.seen` was before the loop, and `returned!` gave it as `b_seen`.
    # The value of the last copy is 4.0. `under_new_name!` was refused in words about the layout of `snap_seen`.
    @testset "a field that a copy leaves out is not read: $update" for (update, outputs, field) in (
            (:in_loop!, (:out,), "b_seen"), (:returned!, (:out, :b_seen), "b_seen"), (:under_new_name!, (:out,), "snap_seen"))
        @test_throws "a copy leaves out the field `$field`, which is read or returned after it" left_out(update; outputs)
    end
    # `out`, `size_of` or `F` would be that of the factor before the write. So it was for `by_property!` up to 0.1.95.
    # `copied!` reads nothing from its copy of the whole state: the copy counts as a read of the whole.
    @testset "a value that is no named tuple is not read whole after a write: $update, $outputs" for (update, outputs) in (
            (:rescaled!, (:out,)), (:in_rounds!, (:out,)), (:by_field!, (:out, :size_of)), (:read_before!, (:F,)),
            (:by_property!, (:out,)), (:copied!, (:out,)))
        @test_throws "only a named tuple is made of its fields again" factor(update; outputs)
    end
    # Up to 0.1.95 `replaced!` gave `out` the kernel's own result, and `one_of_whole!` that of 1.0 and the kernel's slope.
    @testset "a result of a kernel is not read after its named tuple took a whole value: $update" for (update, read) in (
            (:replaced!, "r_value"), (:one_of_whole!, "r"))
        @test_throws "`r` takes a whole value, and `$read` is read or returned after that" results(update)
    end
    @test_throws "takes a whole value, and `saved_twice` is read or returned after that" copied_results(:result!)
    # An update that gives the name of an argument a named tuple with other fields than the one it was told is refused
    # where the build holds the caller's as one value.
    @testset "the name of an argument takes no other fields: $update" for (update, name, fields) in (
            (:fewer!, "clear!", "(:mu,)"), (:more!, "widen!", "(:mu, :n, :extra)"))
        @test_throws "`r = ...` in `$name` gives a named tuple with the fields $fields to `r`, an argument that was told a " *
            "named tuple with the fields (:mu, :n)" owned(S.clears_copy, update, (; stats=(; mu=1.0, n=3), out=0.0), (:out, :stats))
    end
    # Where the build holds the caller's as a record, this version does not refuse it, and that is a fault: a part of the
    # caller's value stays as it was, or the text stops in words that do not name the cause. The refusal that is wanted is
    # marked broken where the text is built, so that this set turns when the refusal comes. What comes until then is held
    # here.
    @testset "the same where the caller's is held as a record is not refused yet: $update" for (update, name, fields, comes) in (
            # Fewer fields: the fields that the new value has are written into the caller's, and the others stay. `fewer!`
            # hands over a name of its own, and `stats` is as it was.
            (:fewer!, "clear!", "(:mu,)", (0.0, (; mu=1.0, n=3))),
            (:fewer_of_input!, "clear!", "(:mu,)", (0.0, (; mu=0.0, n=3))),
            # More fields: the text stops where it reads the field that the caller's lacks, and is built where nothing
            # reads that field.
            (:more!, "widen!", "(:mu, :n, :extra)", "no reactive field extra declared by the state kernel; available fields: (:mu, :n)"),
            (:more_of_input!, "widen!", "(:mu, :n, :extra)",
                "no reactive field extra declared by the state kernel; available fields: (:mu, :n)"),
            (:grown!, "grow!", "(:mu, :n, :extra)", (1.0, (; mu=1.0, n=3))),
            # What a function returned in the call itself. `clear!` is refused by the rule for an argument that was told as
            # a value and that nothing reads, in that rule's words. `widen!` reads its `r`. Its line is refused since the
            # value has the type of `stats`. An update that writes nothing of what it is told is built.
            (:fewer_of_result!, "clear!", "(:mu,)", "`clear!` assigns `r`, the name of one of its arguments, in " *
                "`r = (; mu = 0.0)`, and nothing else in it reads `r` after that"),
            (:more_of_result!, "widen!", "(:mu, :n, :extra)", "`more_of_result!` calls `widen!` with `moved_mean(stats)`, " *
                "and `widen!` writes what it is told there. The value of `moved_mean(stats)` has no name, so nothing reads " *
                "the write after the call. Call `widen!` with the name of what it is to write, as `stats`; or give the " *
                "value a name first, as in `r = moved_mean(stats)`, and call `widen!` with `r`; or, if `widen!` alone " *
                "needs the new value, give that a name of its own there."),
            (:wider_than_result!, "read_wider!", nothing, (7.0, (; mu=1.0, n=3))))
        wanted = "`r = ...` in `$name` gives a named tuple with the fields $fields to `r`, an argument that was told a " *
            "named tuple with the fields (:mu, :n)"
        built = try
            clears(update)
        catch err
            sprint(showerror, err)
        end
        if comes isa String
            @test built isa String && occursin(comes, built)
        else
            fields === nothing || @test_broken built isa String && occursin(wanted, built)
            @test !(built isa String) && isapprox_values(values(run!(built)), comes)
            @test !(built isa String) && isapprox_values(values(transition!(prepare_julia(built))), comes)
        end
    end
    # What takes a named tuple whole is given the caller's own quantity, unless the method writes a field of it. Then it
    # is given one that is made of the fields.
    takes(x::ReactiveKernelMethods.Transition) = collect(x.inputs)
    takes(x::ReactiveKernelMethods.Sequence) = reduce(vcat, map(takes, x.instructions); init=Symbol[])
    takes(x) = Symbol[]
    @testset "$update takes the named tuple $(made ? "of its fields" : "as it came")" for (update, made) in
            ((:only_read!, false), (:by_field!, true))
        ctx = ReactiveKernelMethods.MethodSource(; inputs=mean_inputs)
        taken = takes(ReactiveKernelMethods.kernel_method(ctx, S.holds_mean, update).body)
        @test (:stats in taken) == !made
        @test any(n -> startswith(String(n), "#record"), taken) == made
    end
    # A state held inside a state is expanded before the method is scheduled,
    # so the scheduled program holds its updates as ordinary instructions and
    # one ReactiveKernels kernel runs them.
    @testset "$name as one kernel" for (name, (s, expected, _)) in cases
        startswith(name, "member_") || continue
        kernel = ReactiveKernels.prepare(resolved_kernel(s); want=:result)
        result = kernel((s.inputs[n] for n in s.program.inputs)...)
        @test isapprox_values(result isa NamedTuple ? values(result) : (result,), expected)
    end
    @test_throws r"start!.*(recursi|calls itself)" compile_state_transition(S.endless, :step!, (; a=1.0); outputs=(:a,))
    # Over an empty range a sum is its `init`, so an `init` of another type than the sum's is named at the build.
    @test_throws "the sum over a generator starts from an `init` of type Int64 and has the type Float64 where its range is not empty; " *
        "give `init` that type, as in `init=zero(Float64)`" owned(S.summed, :from_integer!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,))
    @test_throws "write the bound call to curve as a direct field equation or inside an if statement" compile_state_transition(
        S.summed, :through_function!, (; total=0.0, A=X, v=[1.0, 2.0]); outputs=(:total,), bindings=(; curve=x -> 2x))
    # One value per index: three values do not go to two entries.
    @test_throws DimensionMismatch run!(owned(S.placed, :place!, (; point=[1.0, 2.0, 3.0, 4.0], entries=[4, 2],
        values=[10.0, 20.0, 30.0], shift=[1.0, 0.5]), (:point,)))
    # Each way to read several results, of a function of `bindings` and of a
    # kernel of the module, with and without a function among its arguments,
    # gives a program in which every value is there where it is read.
    @testset "$name is a sound program" for (name, (s, _, _)) in cases
        occursin("results_", name) || startswith(name, "kernel_") || startswith(name, "function_") || continue
        @test check_program(s) === s
    end
    # A kernel given in `bindings` that takes a function of `bindings`. Its
    # results are those of its last line, read by name from the function it is
    # given. The kernel is built here, so a fault of its definition is this
    # set's alone, and it runs on the interpreter and as native Julia.
    @testset "a kernel of `bindings` is given a function of `bindings`" begin
        ahead = ReactiveKernels.KernelSpec(:(ahead(x, rate, curve) = begin
            (; value, slope) = curve(x + 0.5, rate)
        end); mod=S)
        s = compile_state_transition(S.traced, :bound_and_given!, (; x=0.5, rate=1.5, y=0.0);
            bindings=(; curve, ahead), outputs=(:y,))
        @test check_program(s) === s
        @test only(values(run!(s))) ≈ 4 * exp(1.5)
        @test only(values(transition!(prepare_julia(s)))) ≈ 4 * exp(1.5)
    end
    @test_throws r"curve returns the record \(; value, slope\); give it a name of its own" traced(:in_expression!)
    # A function can be given to a kernel, and to nothing else.
    @test_throws r"exp is given a function of `bindings`, which a kernel defined with `@kernel` can take" compile_state_transition(
        S.given_to_julia, :go!, (; x=0.5, y=0.0); bindings=(; curve), outputs=(:y,))
    # The result of a function takes the function's name. The call calls the function, and the name among the
    # arguments of the call after it is the result: twice 1, and 1 more.
    @testset "a value with the name of the function that made it" begin
        s = compile_state_transition(S.named_as_function, :called!, (; a=1.0, y=0.0); bindings=(; double=doubling), outputs=(:y,))
        @test only(values(run!(s))) == 3.0
        @test only(values(transition!(prepare_julia(s)))) == 3.0
    end
    # The same in a free update, whose own the name is. `bindings` is asked before the module, so the last two
    # cases call two functions: three times 1 by the module's, and twice 1 by the one that is given.
    @testset "a free update that calls the function whose name it assigns, $name" for (name, bindings, expected) in (
            (:once!, (; double=doubling), 3.0), (:twice!, (; double=doubling), 7.0), (:pair!, (;), 2.5 * exp(0.75)),
            (:tangent!, (; curve), 0.75 * exp(0.75)), (:trebles!, (;), 3.0), (:trebles!, (; trebled=doubling), 2.0))
        start = name in (:pair!, :tangent!) ? 0.5 : 1.0
        s = compile_state_transition(S.calls_own_names, name, (; a=start, rate=1.5, y=0.0); bindings, outputs=(:y,))
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    # A name that the state's text assigns is the value also where it is read before the statement that
    # assigns it, and the build has no quantity of that name yet: the equation is built, as in 0.1.93.
    @test ReactiveKernelMethods.kernel_method(ReactiveKernelMethods.MethodSource(; inputs=(; a=1.0, y=0.0), hints=(; later=false)),
        S.named_as_function, :carried!; bindings=(; later=doubling)) isa ReactiveKernelMethods.MethodSpec
    # `break` would leave every range in Julia, so it stays refused there, with the form to write.
    @test_throws r"`break` or `return` in a loop over several ranges; write the loops one inside the other" macroexpand(S,
        :(@kernel nest(a, n) = begin
            stop!() = begin
                for i in 1:n, j in 1:3
                    a > 3 && break
                    a += i * j
                end
            end
        end))
    @test P.tree(xs, q).value != P.tree(reverse(xs), q).value
    @test_throws r"bank kept must hold values" compile_state_transition(S.banked_points, :keep!, (; phase..., n=2);
        bindings, hints, outputs=(:q,))
    @test_throws "the bank rows is declared twice, with depth and with heights entries" owned(S.banked, :declared_twice!, bank, (:v,))
    @test_throws "give the entry a name first, as in `entry = rows[i]`" owned(S.banked, :whole_inside!, bank, (:v,))
    @test_throws r"a_b and a would both hold a value as `a_b_c`" compile_state_transition(S.shares_slot, :go!,
        (; x=1.0, a_b_c=0.0); outputs=(:a_b_c,))
    @test_throws "give the entry a name first" ReactiveKernelMethods._kr_expr(:(2 .* draws[k].position), :env, S)
    # An entry that an equation of a state reads inside a larger expression, and an index that is computed,
    # are quantities with a name that the lowering gives them (`given_draws` has both). The build keeps those names.
    @testset "the build keeps the scratch names of a state's equations" begin
        ctx = ReactiveKernelMethods.MethodSource(; inputs=(; draws, k=2))
        ReactiveKernelMethods.kernel_method(ctx, S.given_draws, :entry!)
        scratch = ctx.build.scratch
        @test Set(String(first(split(String(n), '#'; keepempty=false))) for n in scratch) == Set(["entry", "index"])
        scope = ReactiveKernelMethods._KernelScope(ctx, (;), (;), (;), (;), Dict{Symbol,Any}())
        @test all(n -> ReactiveKernelMethods._kernel_is_scratch(scope, n), scratch)
        @test !ReactiveKernelMethods._kernel_is_scratch(scope, :joined)
    end
    @testset "rows[$index] is refused" for (update, index) in ((:last!, "end"), (:first!, "begin"), (:every!, ":"))
        @test_throws "rows[$index]: a bank has no `end`, `begin` or `:`" owned(S.banked, update, bank, (:v,))
    end
    @test_throws "writes every entry at once" ReactiveKernelMethods._kr_entry_write(:(rows[:]), :v, :env, LineNumberNode(1), S,
        :(rows[:] = v))
    @test_throws r"missing phase-point input p" free(S.hmc!, (; q, uniform=0.5, stepsize=h, n=3), (:q,))
    @test_throws r"`held` has no update `forget!`" compile_state_transition(S.wrong_update, :go!,
        (; x=1.0, held_n=1.0, held_total=1.0); outputs=(:held_n,))
    @test_throws r"no value for its input n" compile_state_transition(S.holder, :take!, (; x=1.0, inside_total=1.0);
        outputs=(:inside_total,))
    @test_throws r"collects one number from every cell.*write `stack\(t\.slope" owned(S.descent, :misread!, columns, (:X,))
    @test_throws r"more than one axis" macroexpand(S, :(@kernel grid(X, w) = begin
        step!() = begin
            terms = [projection(X[:, j], w[k]) for j in axes(X, 2), k in eachindex(w)]
            return [t.value for t in terms]
        end
    end))
    # What the build decides: the refusals, each with the form to use instead.
    # An update gives no name a value that is fixed when the method is built: `nothing`, or a value of
    # `constants` taken from another name. Each text is refused where the name would take it. The name is
    # the author's, or the one that the syntax pass gives an argument or a field (left out of the words here).
    not_taken(value) = "takes $value in an update, as a name, as an argument of a call or as a field of a named tuple, and " *
        "$value is fixed when the method is built: that is not taken yet. A name holds such a value where an equation of " *
        "the state gives it, or as a parameter with the default `nothing` that the call leaves out. Leave the argument or " *
        "the field out, or ask where the value is read what decided it"
    @test_throws "`frame` " * not_taken("nothing") part(:names!)
    @test_throws "`frame` " * not_taken("nothing") part(:late!)
    @test_throws "`frame` " * not_taken("nothing") part(:changed!)
    @test_throws "`part` " * not_taken("nothing") part(:in_loop!)
    @test_throws "`own` " * not_taken("nothing") part(:forwarded!)
    @test_throws "`flag` " * not_taken("true") part(:fixed_assigned!)
    @test_throws not_taken("nothing") part(:record!)
    @test_throws not_taken("nothing") build(:given_nothing!)
    @test_throws "`found` " * not_taken("nothing") compile_state_transition(
        S.writers, :found_later!, (; a=1.0, x=[1.0, 2.0], n=2); outputs=(:a,))
    @test_throws r"a part that is `nothing` here is read as a value; read it under `if !isnothing" part(:read_nothing!)
    @test_throws r"`\.shift` is read of `prior`, which is `nothing` here; read it under `if !isnothing\(prior\)`" part(:field_of_nothing!)
    @test_throws "`r.weight = nothing`: an update gives no field `nothing`, and no name: that is not taken yet. A part that is " *
        "not there is an input that is `nothing`, a name that an equation of the state gives `nothing`, or a parameter with " *
        "the default `nothing` that the call leaves out" macroexpand(S, :(@kernel holder(r) = begin
        drop!() = begin
            r.weight = nothing
        end
    end))
    # Among the equations of a state nothing runs: each gives a name its value, and what the equations
    # return is dropped where the state is set up. A call that no name takes and a loop were built there
    # and never ran. Each is refused where the text is read, also in a branch, with the form to write.
    # The form that the words advise is the text of `sized_holding`: the same state held, and its update
    # called inside an update of the holder. It builds and the call runs (`assigned_by_a_held_state` above).
    no_step(what, step) = "$what among the equations of a state, where nothing runs: an equation gives a name its " *
        "value, and this would be built and never run. Write the $step inside an update of the state"
    @test_throws no_step("`one_more!(inner)` stands by itself", "call") macroexpand(S,
        :(@kernel counted_at_setup(a, n) = begin
            inner = counts_up(; n)
            one_more!(inner)
            go!() = begin
                a += 1
            end
        end))
    @test_throws no_step("`one_more!(inner)` stands by itself", "call") macroexpand(S,
        :(@kernel counted_in_a_branch(a, n, fresh) = begin
            inner = counts_up(; n)
            if fresh
                one_more!(inner)
            end
            go!() = begin
                a += 1
            end
        end))
    for loop in (:(for i in 1:3; one_more!(inner); end), :(while a < 3; one_more!(inner); end))
        @test_throws no_step("a `$(loop.head)` loop stands", "loop") macroexpand(S,
            :(@kernel counted_in_a_loop(a, n) = begin
                inner = counts_up(; n)
                $loop
                go!() = begin
                    a += 1
                end
            end))
    end
    # `a += 1` among the equations is no step either: it is `a = a + 1`, which as an equation gives the name
    # its value from the name itself. Up to 0.1.95 the text was read without a word, and the method was
    # refused where it is built, "method dependencies contain a cycle", which names neither the name nor
    # the statement. It is refused where the text is read, also in a branch, with the same form to write.
    no_update(statement, name) = "`$statement` stands among the equations of a state, where nothing runs: an equation " *
        "gives a name its value, and this would give `$name` its value from `$name` itself. Write the statement inside " *
        "an update of the state"
    @test_throws no_update("a += 1", "a") macroexpand(S,
        :(@kernel stepped_at_setup(a) = begin
            a += 1
            go!() = begin
                a += 1
            end
        end))
    @test_throws no_update("a += 1", "a") macroexpand(S,
        :(@kernel stepped_in_a_branch(a, fresh) = begin
            if fresh
                a += 1
            end
            go!() = begin
                a += 1
            end
        end))
    @test_throws r"`constants` fixes bucket.structured to true, and the input gives false" part(:table!,
        (; without..., bucket=(; without.bucket..., structured=false)))
    @test_throws r"`constants` fixes bucket.structured to 1.5; a value fixed when the method is built is a `Bool`, an integer, a `Symbol` or `nothing`" part(:table!;
        constants=(; fixed..., bucket=(; structured=1.5)))
    @test_throws r"a kernel branch constant must be a Bool" build(:constant!; constants=(; fast=1))

    # A definition with methods is a state, and a state is no kernel object of
    # ReactiveKernels (README, "Author a sampler"). Each place that takes a
    # kernel refuses a state with that rule and with what builds its methods.
    @testset "a state where a kernel is expected" begin
        rule = "`springs` is a state of ReactiveKernelMethods because its `@kernel` definition has methods, and a kernel " *
            "object of ReactiveKernels is written with `ReactiveKernels.@kernel`. " *
            "`compile_state_transition(springs, :stretch, inputs)` builds a method of the state"
        @test_throws "`springs(...)` calls a state as a function: $rule" S.springs(2.0)
        @test_throws "`PureKernel` takes a kernel of ReactiveKernels: $rule" PureKernel(S.springs; have=(:stiffness,), want=:value)
        @test_throws "`invoke_kernel` takes a kernel that is bound: $rule" ReactiveKernelMethods.invoke_kernel(S.springs, 2.0)
        @test_throws "`bindings` gives `cell` a state, and takes a function or a kernel there: $rule" compile_state_transition(
            S.descent, :given!, (; columns..., rate=0.5); bindings=(; cell=S.springs), outputs=(:X,))
        @test_throws "the cell of a comprehension calls a kernel: $rule" owned(S.cells, :state!, columns, (:X,))
        # ReactiveKernels has no method for a state. Its `MethodError` ends with the rule, and no other one does.
        @test_throws MethodError ReactiveKernels.prepare(S.springs; want=:value)
        @test_throws rule ReactiveKernels.prepare(S.springs; want=:value)
        @test !occursin("is a state of ReactiveKernelMethods", try
            ReactiveKernels.prepare(1.0)
        catch error
            sprint(showerror, error)
        end)
        # A definition whose signature is no plain call is none of this package's: ReactiveKernels takes it as it is.
        handed = macroexpand(S, :(@kernel shifted(x)::Float64 = begin
            y = x + 1
        end); recursive=false)
        @test Meta.isexpr(handed, :macrocall) && occursin(r"^ReactiveKernels\..*@kernel", string(first(handed.args)))
    end
    # A method's result has the type that its equations give it for the example
    # the method is built from, so a signature that declares a type is refused.
    @testset "refused where the definition is written: $label" for (label, (text, definition)) in (
        "a return type of a method" => ("the return type `Float64` that the method half declares; write `half(...) = ...` without it: a result has the type " *
            "that the method's equations give it for the example it is built from",
            :(@kernel halves(x) = begin
                half(a)::Float64 = a / 2
                double!() = begin
                    x = 4 * half(x)
                end
            end)),
        "a return type, where no method changes the state" => ("the return type `Float64` that the method energy declares",
            :(@kernel typed_springs(stiffness) = begin
                energy(a, b)::Float64 = stiffness * sum(abs2, a .- b) / 2
            end)),
        "`where` in a method's signature" => ("`where` in the signature of the method half; name its arguments without types: a method is built for the " *
            "example values it is given",
            :(@kernel bounded(x) = begin
                half(a::T) where {T} = a / 2
                double!() = begin
                    x = 4 * half(x)
                end
            end)),
        # The cell of a comprehension calls one kernel, with its inputs by position.
        "a cell that calls no kernel" => ("the comprehension `[x[i] ^ 2 for i = eachindex(x)]`; call one kernel in its cell, with its inputs by position, " *
            "as in `[cell(A[:, j], b) for j in axes(A, 2)]`",
            :(@kernel squares(x, y) = begin
                go!() = begin
                    y = [x[i]^2 for i in eachindex(x)]
                end
            end)),
        "a cell with a keyword" => ("the comprehension `[projection(X[:, j]; w) for j = axes(X, 2)]`; call one kernel in its cell, with its inputs by position",
            :(@kernel keyword_cell(X, w) = begin
                go!() = begin
                    terms = [projection(X[:, j]; w) for j in axes(X, 2)]
                    values = [t.value for t in terms]
                    return values
                end
            end)),
        "a method of the state in a cell" => ("the method half in the cell of a comprehension; call a kernel there, as in `[cell(A[:, j], b) for j in axes(A, 2)]`, " *
            "and a method in a loop",
            :(@kernel method_cell(X, w) = begin
                half(x) = x ./ 2
                go!() = begin
                    terms = [half(X[:, j]) for j in axes(X, 2)]
                    X = stack(t.value for t in terms)
                end
            end)),
        "the index outside a slice" => ("`X[1, j]` in the cell of a comprehension; give the cell a whole value, or a slice that counts along the last axis, " *
            "as in `A[:, j]`",
            :(@kernel entry_cell(X, w) = begin
                go!() = begin
                    terms = [projection(X[1, j], w) for j in axes(X, 2)]
                    values = [t.value for t in terms]
                    return values
                end
            end)),
        "an axis that no input slices" => ("`for j in axes(X, 1)` without a slice of that axis in the cell; slice the array it counts",
            :(@kernel other_axis(X, w) = begin
                go!() = begin
                    terms = [projection(X[:, j], w) for j in axes(X, 1)]
                    values = [t.value for t in terms]
                    return values
                end
            end)),
        # The term of a generator is evaluated for every element of its range, so a step has no place in it.
        "a method of the state in a generator" => ("a method, a draw or the field of an entry inside a generator; write a loop over its range and " *
            "make each of them a statement there",
            :(@kernel stepped(total, v) = begin
                add!(k) = begin
                    total += v[k]
                end
                all!() = begin
                    total = sum(add!(k) for k in eachindex(v); init=0.0)
                end
            end)),
        "a draw in a generator" => ("a method, a draw or the field of an entry inside a generator",
            :(@kernel drawn_terms(total, rng, v) = begin
                all!() = begin
                    total = sum(randn(rng) * v[k] for k in eachindex(v); init=0.0)
                end
            end)),
        "the field of an entry in a generator of an equation" => ("`(rows[k]).weight` reads the field of an entry inside a function or a generator; " *
            "read the entries in a loop of a method, as in `entry = rows[i]` there",
            :(@kernel entries_summed(rows) = begin
                energy = sum(rows[k].weight for k in 1:2; init=0.0)
                double!() = begin
                    rows.weight = 2 .* rows.weight
                end
            end)),
        "a variable of a generator that is no name" => ("write the variable of `for v[1] in ...` in a generator as a name, or as names in a tuple",
            :(@kernel indexed_variable(total, v) = begin
                all!() = begin
                    total = sum(v[1] for v[1] in v; init=0.0)
                end
            end)),
        "results that nothing reads" => ("the comprehension `terms` without a read of its results; read each result by name, as in `[t.value for t in terms]` " *
            "or `stack(t.slope for t in terms)`",
            :(@kernel unread(X, w) = begin
                go!() = begin
                    terms = [projection(X[:, j], w) for j in axes(X, 2)]
                    X = 2 .* X
                end
            end)),
        "two comprehensions with one name" => ("two comprehensions with one name; give each a name of its own",
            :(@kernel named_twice(X, w) = begin
                go!() = begin
                    terms = [projection(X[:, j], w) for j in axes(X, 2)]
                    values = [t.value for t in terms]
                    terms = [projection(X[:, j], 2 .* w) for j in axes(X, 2)]
                    return values
                end
            end)),
        "the results read as one value" => ("`terms` as one value; read each result of its cells by name",
            :(@kernel read_whole(X, w) = begin
                go!() = begin
                    terms = [projection(X[:, j], w) for j in axes(X, 2)]
                    values = [t.value for t in terms]
                    X = X .* length(terms)
                    return values
                end
            end)),
        # `return` would leave every range, as `break` would.
        "`return` in a loop over several ranges" => ("`break` or `return` in a loop over several ranges; write the loops one inside the other",
            :(@kernel left_nest(a, n) = begin
                stop!() = begin
                    for i in 1:n, j in 1:3
                        a > 3 && return
                        a += i * j
                    end
                end
            end)),
        # A line that keeps no result computes nothing of the method.
        "`_` for the one result" => ("`_ = ...`, which keeps none of the results; name the result that the line is for, as in `a, _ = f(x)`",
            :(@kernel kept_nothing(x, rate, y) = begin
                go!() = begin
                    _ = curve(x, rate)
                end
            end)),
        "`_` for every result" => ("`(_, _) = ...`, which keeps none of the results",
            :(@kernel kept_neither(x, rate, y) = begin
                go!() = begin
                    _, _ = curve(x, rate)
                end
            end)),
    )
        @test_throws text macroexpand(S, definition)
    end
    @testset "refused where the method is built" begin
        # The cell of a comprehension.
        @test_throws "the cell of a comprehension calls a kernel, and dot is a Julia function; write the cell as a kernel of its own" owned(
            S.cells, :function!, columns, (:X,))
        @test_throws "the cell of a comprehension calls a kernel, and nowhere is not defined" owned(S.cells, :undefined!, columns, (:X,))
        @test_throws "projection takes x, w, and the comprehension gives it 1 values" owned(S.cells, :one_argument!, columns, (:X,))
        @test_throws "projection has no result height to read; it computes reach, value, slope" owned(
            S.cells, :no_such_result!, columns, (:X,))
        @test_throws "the comprehension over projection gives its cell a group of values; give it one value for each of x, w" owned(
            S.cells, :group!, columns, (:X,))
        @test_throws "the slices of the comprehension over projection differ in their numbers [3, 2]" owned(
            S.uneven, :step!, (; X=zeros(2, 3), V=zeros(2, 2)), (:X,))
        @test_throws "the comprehension over projection slices with 2 indices an array with 1 axes; a slice names every axis " *
            "and counts along the last" owned(S.descent, :step!, (; X=[1.0, 2.0], w=[1.0, -1.0], rate=0.5), (:X,))
        @test_throws "the comprehension over projection needs at least one cell" owned(
            S.descent, :step!, (; X=zeros(2, 0), w=[1.0, -1.0], rate=0.5), (:X,))
        # A kernel that an update calls by name, and the function it is given.
        called(update; more...) = compile_state_transition(S.called, update, (; x=0.5, rate=1.5, y=0.0);
            bindings=(; curve), outputs=(:y,), more...)
        @test_throws "tangent takes the arguments (:x, :rate, :curve); the call gives 2" called(:too_few!)
        @test_throws "tangent returns line, but the call assigns 2 names" called(:two_names!)
        @test_throws "curve returns the record (; value, slope), which a record with the fields (:value, :other) cannot take" called(
            :other_record!)
        @test_throws "along is given a function of `bindings`, and such a call takes its arguments by position; write them " *
            "without keywords" called(:keywords!)
        @test_throws "tangent is given a function of `bindings`, and one of its other arguments is a group of values; give it " *
            "one value for each of (:x, :rate, :curve)" called(:group_to_a_kernel!)
        @test_throws "along is given a function of `bindings`, and one of its other arguments is a group of values; give it " *
            "one value for each" called(:group_to_a_function!; bindings=(; curve, along=S.along))
        @test_throws "the hint for curve describes (:value,), but it returns (; value, slope)" compile_state_transition(
            S.traced, :by_field!, (; x=0.5, rate=1.5, y=0.0); bindings=(; curve), hints=(; curve=(; value=0.0)), outputs=(:y,))
        @test_throws "the hint for curve describes Float64, but it returns (; value, slope)" compile_state_transition(
            S.traced, :by_field!, (; x=0.5, rate=1.5, y=0.0); bindings=(; curve), hints=(; curve=1.0), outputs=(:y,))
        @test_throws "tangent is given a function of `bindings`; its results must be values the kernel names, and `bindings` " *
            "selects (both = (:line, :height),)" compile_state_transition(S.traced, :passed_on!, (; x=0.5, rate=1.5, y=0.0);
            bindings=(; curve, tangent=PureKernel(S.tangent_at; have=(:x, :rate, :curve), want=(; both=(:line, :height)))),
            outputs=(:y,))
        # What the build fixed stands where a value of the run is asked for, or the other way round.
        fixes(update) = compile_state_transition(S.fixed_parts, update, without; outputs=(:a,), constants=fixed)
        @test_throws "the condition of `c ? a : b` is 3, fixed when the method is built, and is no `Bool`" fixes(:count_as_condition!)
        @test_throws "`centering` of the state is `nothing`, fixed when the method is built, and an update gives it a value; " *
            "give the value of the update another name" fixes(:state_nothing!)
        @test_throws "a name or a field that is fixed when the method is built stands where a quantity of the run is written; " *
            "give the value of the run another name" fixes(:fixed_field!)
        @test_throws "`frame` is read in the assignment that gives it its first value of the run; until then it is `nothing`, " *
            "which is no value of the run" fixes(:own_first_value!)
        @test_throws "`.shift` is read of a part that is `nothing` here; read it under `if !isnothing(...)`, which the build decides" fixes(
            :field_of_local_nothing!)
        @test_throws "`.count` is read of 3, a value fixed when the method is built, which has no fields" fixes(:field_of_fixed!)
        @test_throws "a field cannot take nothing, fixed when the method is built, here; write the record anew, " *
            "as in `r = (; r..., field=value)`" fixes(:field_takes_nothing!)
        @test_throws "a field cannot take 3, fixed when the method is built, here" fixes(:field_takes_fixed!)
        @test_throws "`frame` takes a record with other fields under a condition or in a loop that the run decides, and whether " *
            "`frame` is nothing is decided when the method is built; assign it before the condition or the loop, or give " *
            "the two cases two names" fixes(:record_under_condition!)
        @test_throws "`bucket` holds a record with fields fixed when the method is built, and takes one here that fixes others; " *
            "give that record another name" fixes(:table_field_anew!)
        @test_throws "a record with nothing, fixed when the method is built, cannot take a value of the run in the same field: " *
            "what a field is when the method is built does not change while it runs" fixes(:copy_to_nothing!)
        # The state handed whole to a free update: a name that an equation of the state fixed, and a field
        # of a table of `constants`.
        @test_throws "`centering` is nothing, fixed when the method is built, and takes a value of the run here; " *
            "give the value of the run another name" fixes(:whole_state!)
        @test_throws "a name or a field that is fixed when the method is built stands where a quantity of the run is written; " *
            "give the value of the run another name" fixes(:whole_table!)
        # A state that another state holds, handed to a free update: the held state's own scope is asked.
        # The field that an equation of the held state fixed, and the field that stands for a name of
        # `constants`. Both writes were taken up to 0.1.94.
        @test_throws "`centre.centring` is nothing, fixed when the method is built, and takes a value of the run here; " *
            "give the value of the run another name" compile_state_transition(S.holds_centred, :go!, (; a=1.0, prior=nothing);
            outputs=(:a,))
        @test_throws "`gate.enabled` takes a value of the run here, and `constants` gives `fast`, which it stands for here, " *
            "as true, fixed when the method is built: the build decides by that value, so no update assigns the name. " *
            "Give the value of the run another name" compile_state_transition(S.holds_switched, :go!, (; a=1.0); outputs=(:a,),
            constants=(; fast=true))
        # A copy of a whole state into a state that another state holds is asked field by field, in the
        # words of the write of the one field, and says what to write in its place. Up to 0.1.95 the three
        # texts were built, `enabled` was left out of the copy, and `add!` kept the arm for `fast`.
        copies(update) = compile_state_transition(S.holds_two, update, (; a=1.0, b=2.0, flag=false); outputs=(:a,),
            constants=(; fast=true))
        no_copy = "`gate.enabled` takes a value of the run here, and `constants` gives `fast`, which it stands for here, " *
            "as true, fixed when the method is built: the build decides by that value, so no update assigns the name. " *
            "Give the value of the run another name. The copy writes every field of `gate`: assign the fields that " *
            "the run gives one by one, as in `gate.field = value`"
        for update in (:go!, :named!, :handed!, :by_value!)
            @test_throws no_copy copies(update)
        end
        # The same where the two were given two names of `constants` with two values.
        @test_throws no_copy compile_state_transition(S.holds_two_names, :go!, (; a=1.0, b=2.0); outputs=(:a,),
            constants=(; fast=true, quick=false))
        # The other way round with a `Symbol` of `constants`, which no quantity of the run can hold. Up to
        # 0.1.95 the first two were built and left the field out without a word: `level` stayed 4.0, and they
        # gave 6.0.
        for update in (:go!, :named!, :by_value!)
            @test_throws "a copy gives `level` the value of `family`, and `constants` gives `family` as :normal, fixed when " *
                "the method is built, which is no value of the run. Copy the fields that the run gives one by one, as in " *
                "`gate.field = spare.field`" compile_state_transition(S.holds_stepped, update,
                (; a=1.0, b=2.0, level=4.0); outputs=(:a,), constants=(; family=:normal))
        end
        # The same through a copy under a new name, and for what an equation of the held state fixed as `nothing`.
        @test_throws "a copy gives `level` the value of `snap_step`, a copy of `family`, and `constants` gives `family` as " *
            ":normal, fixed when the method is built, which is no value of the run" compile_state_transition(
            S.holds_saved_step, :go!, (; a=1.0, b=2.0, level=4.0); outputs=(:a,), constants=(; family=:normal))
        @test_throws "a copy gives `shift` the value of `centre_centring`, which is nothing, fixed when the method is built, " *
            "and no value of the run" compile_state_transition(S.holds_unshifted, :go!,
            (; a=1.0, b=2.0, shift=4.0, prior=nothing); outputs=(:a,))
        # A state that was given `fast` is restored from a copy of itself. Where the copy can have another value for
        # the field by then, given before the restore or further down in a loop, there is nothing to restore it by.
        restores(update) = compile_state_transition(S.holds_saved, update, (; a=1.0, b=2.0, flag=false, n=2);
            outputs=(:a,), constants=(; fast=true))
        for update in (:changed!, :taken!, :changed_later!)
            @test_throws "a copy gives `gate.enabled` the value of `saved_enabled`, and the build decides by `gate.enabled`, " *
                "which is true, fixed when the method is built. `saved_enabled` was made as a copy of that value, and " *
                "a statement that can run before this copy gives it another one" restores(update)
        end
        @test_throws "a copy gives `gate.enabled` the value of `rows_enabled`, and the build decides by `gate.enabled`" restores(
            :bank_of_others!)
        # An entry with another value of a field that is fixed when the method is built. 0.1.95 stored it.
        @test_throws "every entry of the bank rows must have the fields it was declared with" compile_state_transition(
            S.holds_two_tables, :go!, (; a=1.0, b=2.0); outputs=(:a,), constants=(; left=(; on=true), right=(; on=false)))
        # A bank like a state that was given its holder whole. Up to here it ended in a recursion without an end.
        @test_throws "the bank rows is declared like a state that was given its holder whole, in `owner`, and an entry of a " *
            "bank holds numbers and arrays" compile_state_transition(S.holds_part, :banked!,
            (; n=5.0, out=0.0, inner_total=0.0, spare_total=1.0); outputs=(:out,))
        # A write two dots deep is asked as the write one dot deep is, and names the field as the state
        # that holds it does.
        @test_throws "`centre.centring` is nothing, fixed when the method is built, and takes a value of the run here; " *
            "give the value of the run another name" compile_state_transition(S.reaches_centre, :go!, (; a=1.0, prior=nothing);
            outputs=(:a,))
        # The holder handed whole to an update of the state it holds has fields and is no value by itself.
        @test_throws "a state that was handed whole to a state it holds stands where one value is read or " *
            "written; it has fields, as in `whole.field`, and is no value by itself. Name the field, or hand the value over" compile_state_transition(
            S.hands_itself, :value!, (; seen=5.0, inner_seen=1.0); outputs=(:inner_seen,))
        # Nor are its fields spread into a record: it has no list of them.
        @test_throws "a state that was handed whole to a state it holds stands where one value is read or " *
            "written" compile_state_transition(S.hands_itself, :spreads!, (; seen=5.0, inner_seen=1.0); outputs=(:inner_seen,))
        # A name of `constants` takes no value of the run, at any place where a write finds its quantity:
        # a plain assignment, the result of a call, one of two results, the index of a loop, `copy!`, a
        # field of the state handed whole, and a parameter of an update of the state that was handed the
        # name. The first built before, with the arm that `constants` chooses.
        writes(update) = compile_state_transition(S.writers, update, (; a=1.0, x=[1.0, 2.0], n=2); outputs=(:a,), constants=(; fast=true))
        no_write(name, held) = "`$name` takes a value of the run here, and `constants` gives $held as true, fixed when the method " *
            "is built: the build decides by that value, so no update assigns the name. Give the value of the run another name"
        for update in (:assigned!, :result!, :results!, :index!, :copied!, :whole!)
            @test_throws no_write("fast", "it") writes(update)
        end
        @test_throws no_write("flag", "`fast`, which it stands for here,") writes(:handed!)
        # An equation of a state for the name, with a value of the run on its right, meets the same words.
        @test_throws no_write("fast", "it") compile_state_transition(S.constant_named_by_run, :add!, (; a=1.0); outputs=(:a,),
            constants=(; fast=true))
        # The table of `constants`: a list where the input has a value, and fields of an input that is no named tuple.
        listed = (; without..., bucket=(; without.bucket..., parts=((; flag=true, v=1.0), (; flag=false, v=2.0))))
        @test_throws "`constants` gives bucket.parts as a list, and bucket.parts is an input too; a list of parts with fields " *
            "of both kinds is not taken yet" compile_state_transition(S.fixed_parts, :table!, listed; outputs=(:a,),
            constants=(; fixed..., bucket=(; fixed.bucket..., parts=((; flag=true), (; flag=false)))))
        @test_throws "`constants` fixes fields of bucket.loading, and the input bucket.loading is no named tuple" compile_state_transition(
            S.fixed_parts, :table!, without; outputs=(:a,), constants=(; fixed..., bucket=(; fixed.bucket..., loading=(; first=1))))
        # A size that no array of an entry gives follows from a number of an entry, which
        # no test at entry can hold on every target: a branch on it is refused, with what to write.
        counts(update; more...) = compile_state_transition(S.counted, update, (; a=1.0, x=[1.0, 2.0], n=3);
            outputs=(:a,), hints=(; buffer=zeros(3)), more...)
        @test_throws "a size of `buffer` decided a branch when the method was built, and no array that the method is given " *
            "has that size: it follows from the value of n, which the method knows only when it runs. Test that value in " *
            "place of the size, or give it in `constants`" counts(:from_number!)
        @test only(values(run!(counts(:from_literal!)))) == 2.0
        @test only(values(run!(counts(:number_itself!)))) == 2.0
        # A write at a vector of indices.
        @test_throws "a write at a vector of indices takes the entries of a vector, or the rows or columns of a matrix" owned(
            S.cube, :planes!, (; T=zeros(2, 2, 2), picked=[1], V=zeros(1, 2, 2)), (:T,))
        @test_throws "point is written with 1 index, which is not its number of axes" run!(owned(S.placed, :place!,
            (; point=[1.0 2.0; 3.0 4.0], entries=[4, 2], values=[10.0, 20.0], shift=[1.0, 0.5]), (:point,)))
    end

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
                # A case called with sizes that decide a branch of its build the other way.
                println(io, "REFUSED = (")
                for (name, inputs, text) in refused
                    println(io, "    (\"$name\", ", _python(inputs), ", \"$text\"),")
                end
                println(io, ")")
                # The module of the method's state refuses them too, where its `run` is traced.
                # Its `initialize` comes first: it takes every source by name and computes the
                # state's equations. Two cases do not pass it and are left out: a method with a
                # source of its own beside the entries, and an equation that reads a field of
                # a record where the entry is `nothing` now.
                println(io, "STATE_REFUSED = (")
                built = Dict(cases)
                for (name, inputs, text) in refused
                    name in ("build_sliced", "build_equation_value") && continue
                    write(joinpath(dir, "state_$name.py"), jax_source(first(built[name]).method))
                    println(io, "    (\"$name\", dict(", join(("$k=$(_python(v))" for (k, v) in pairs(inputs)), ", "), "), \"$text\"),")
                end
                println(io, ")")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "update_syntax.py")) $dir`; stdout, stderr))
            # A loop whose last statement may leave it does its work in the loop itself,
            # also if a value it makes current is read after it.
            for name in ("break", "stale_before_loop")
                @test !occursin("when_more", read(joinpath(dir, "case_$name.py"), String))
            end
        end
    end
end

@testset "Calls with keywords and anonymous functions" begin
    inputs = (; x=3.0, y=[1.0, 2.0], scale=2.0, by=0.5)
    build(name, out; kw...) = compile_state_transition(UpdateSyntax.keyword_calls, name, inputs; outputs=(out,), kw...)
    @testset "$name" for (name, out, expected) in ((:from_equation!, :x, 6.0), (:short!, :x, 6.0), (:long!, :x, 12.5),
            (:inside!, :x, 10.0), (:field!, :x, 6.5), (:mapped!, :y, [2.0, 8.0]), (:hidden!, :y, [2.0, 4.0]),
            (:new_values!, :x, 36.0 + 576.0 + 6.0))
        s = build(name, out)
        @test only(values(run!(s))) == expected
        @test only(values(transition!(prepare_julia(s)))) == expected
    end
    bindings = (; given=x -> x)
    @test_throws r"given is a function given in `bindings`.*by position" build(:bound!, :x; bindings)
    @test_throws r"bound call to given" build(:bound_inside!, :y; bindings)
end

@testset "a call on a held state that two states of different texts answer to is refused where the method is built" begin
    build(name) = compile_state_transition(UpdateSyntax.two_rules, name, (; t=3.0, u=5.0, shown=0.0); outputs=(:t, :u, :shown))
    # Up to 0.1.95 the first two were built, and both ran the update of the same state: one of them the other's.
    # The words name each state that has the update. A call in the default of an
    # argument is said to be of the update whose argument it is.
    either = "`step!(up)` or `step!(twice)`"
    @testset "$name" for (name, begins, instead) in (
            (:hands_up!, "`run_it!` calls `step!` on `p`, a state that it was handed", either),
            (:hands_twice!, "`run_it!` calls `step!` on `p`, a state that it was handed", either),
            (:hands_across!, "`run_given!` calls `step!` on `p`, a state that it was handed", either),
            (:names_with_a_dot!, "`names_with_a_dot!` calls `step!` on a state that it names with a dot", either),
            (:hands_to_halve!, "`run_halve!` calls `halve!` on `p`, a state that it was handed", "`halve!(twice)`"),
            (:hands_to_default!, "`run_first!` calls `step_and_tell!` on `p`, a state that it was handed", "`step_and_tell!(up)`"))
        text = try
            build(name)
            ""
        catch err
            sprint(showerror, err)
        end
        @test startswith(text, "ArgumentError: $begins, and the build cannot tell which of these it is: " *
            "`up`, a state `adds_one`; `twice`, a state `doubles`.")
        @test occursin("by the state's name there, as in $instead; or give one of the definitions another input name or a " *
            "field of its own.", text)
    end
    # Built: each state is called by its own name; the input has another name, or was given another value; and the
    # fields of the state that is handed on are read, written or copied.
    @testset "$name" for (name, expected) in ((:names_both!, (8.0, 5.0, 0.0)), (:hands_renamed!, (6.0, 5.0, 0.0)),
            (:hands_far!, (3.0, 10.0, 0.0)), (:shows!, (3.0, 5.0, 30.0)), (:raises!, (13.0, 5.0, 0.0)),
            (:takes!, (5.0, 5.0, 0.0)))
        s = build(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
    twins = compile_state_transition(UpdateSyntax.two_twins, :hands_both!, (; t=3.0); outputs=(:t,))
    @test only(values(run!(twins))) == 5.0
    @test only(values(transition!(prepare_julia(twins)))) == 5.0
end

@testset "a named tuple written in the argument of a call" begin
    build(name, outputs; kw...) = compile_state_transition(UpdateSyntax.record_calls, name, (; low=1.0, high=3.5, scale=2.0); outputs, kw...)
    bindings = (; given=UpdateSyntax.gap_of)
    @testset "$name" for (name, expected, kw) in ((:gap!, (; scale=5.0), (;)), (:gap_short!, (; scale=5.0), (;)),
            (:gap_plain!, (; scale=5.0), (;)), (:widen!, (; low=-1.0, high=5.5), (;)), (:widen_other_order!, (; low=-1.0, high=5.5), (;)),
            (:given_gap!, (; scale=5.0), (; bindings)), (:given_moved!, (; scale=14.0), (; bindings)))
        s = build(name, keys(expected); kw...)
        @test values(run!(s)) == values(expected)
        @test values(transition!(prepare_julia(s))) == values(expected)
    end
    @test_throws "returns its numbers under the names low, high; take them by name, as in `(; low, high) = f(x)`" build(
        :widen_by_place!, (:scale,))
    # The build knows the shape of numbers that a function returns under names, and not of one number that it
    # makes of a named tuple. The copy `scale = width` gives `width` the shape of `scale`. Elsewhere an example gives it.
    equation(name, state=UpdateSyntax.record_equation; kw...) =
        compile_state_transition(state, name, (; low=1.0, high=3.5, scale=2.0); outputs=(:scale,), kw...)
    @test_throws "the build knows no shape for the result of `width = gap_of(" equation(:take_more!)
    for (s, expected) in ((equation(:take!), 5.0), (equation(:take!, UpdateSyntax.record_equation_plain), 5.0),
            (equation(:take_more!; hints=(; width=0.0)), 6.0))
        @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == expected
    end
    # What is no equation of a state.
    refused(text, definition) = @test_throws text macroexpand(UpdateSyntax, definition)
    for ends in (:((; low, high)), :((low=low, high=high)))
        refused(": a state cannot declare a named tuple as an equation; declare its fields, and write the named tuple where it " *
            "is used, as in `f((; a, b))`", :(@kernel holder(low, high) = begin
                ends = $ends
                go!() = begin
                    low = ends.high
                end
            end))
    end
    refused("only a name takes `nothing` among the equations of a state, as in `part = nothing`", :(@kernel holder(r) = begin
            r.weight = nothing
            go!() = begin
                r.weight = 1.0
            end
        end))
    # `(r=2.0, b=3.0)` is a named tuple and assigns neither `r` nor `b`: the state has no field `b`.
    @testset "a named tuple without `;` assigns nothing" for parts in (:((r=2.0, b=3.0)), :((; r=2.0, b=3.0)))
        state = Core.eval(UpdateSyntax, :(@kernel named_parts(y, r) = begin
            scaled(x) = begin
                total = x + r
                return total * sum($parts)
            end
            shift!() = begin
                y = scaled(y) + sum($parts)
            end
        end))
        @test state.fields == (:total,)
    end
    # Wherever it stands, it gives the code that it gives with the `;`.
    code(line) = replace(string(Base.remove_linenums!(macroexpand(UpdateSyntax, :(@kernel named_elsewhere(y, r) = begin
        go!() = begin
            $line
        end
    end); recursive=false))), r"#\d+" => "")
    @testset "$place" for (place, line) in (
            "a keyword's value" => parts -> :(y = shifted(y; scale=sum($parts))),
            "a condition" => parts -> :(sum($parts) > y && (y = 1.0)),
            "an arm" => parts -> :(y = sum(y > 1 ? $parts : (; r, b=2.0))),
            "an anonymous function" => parts -> :(y = map(u -> u * sum($parts), y)),
            "a generator" => parts -> :(y = sum(k * sum($parts) for k in 1:3; init=0.0)),
            "a call that stands alone" => parts -> :(moved!(y, $parts)))
        @test code(line(:((r=y, b=3.0)))) == code(line(:((; r=y, b=3.0))))
    end
    # The arguments of an anonymous function with defaults have the same form, and stay arguments.
    plain = Base.remove_linenums!
    @test plain(ReactiveKernelMethods._kr_semicolons(:((a=1, b=2) -> (c=a, d=b)))) == plain(:((a=1, b=2) -> (; c=a, d=b)))
end

@testset "an argument that an update assigns and does not read again is refused where the method is built" begin
    build(name) = compile_state_transition(UpdateSyntax.told, name, (; a=1.0, xs=[1.0, 2.0]); outputs=(:a,))
    # An assignment to the name of an argument changes the update's copy of what it was told. The first line
    # says the update, the name and the statement, and the place stands below it.
    @testset "$name" for (name, update, argument, statement) in ((:loses!, "lose!", "x", "x = x + 1"),
            (:totals!, "total!", "total", "total += terms[i]"), (:in_other_arm!, "other_arm!", "x", "x = 2x"),
            (:frees!, "lose_free!", "x", "x = x + state.a"))
        text = try
            build(name)
            ""
        catch err
            sprint(showerror, err)
        end
        @test first(split(text, '\n')) == "ArgumentError: `$update` assigns `$argument`, the name of one of its arguments, in " *
            "`$statement`, and nothing else in it reads `$argument` after that"
        @test occursin("update_syntax.jl:", text)
        # The ways that work: the value returned, a field of the state's own, the state handed whole.
        @test occursin("Return the value and let the caller take it, as in `$argument = $update(...)`; assign a field of the " *
            "state's own, under another name than the argument's; or have the update handed the state that holds the value, " *
            "and write through a dot, as in `s.$argument = ...`.", text)
    end
    # Built: the name is read after the assignment, in the next round of a loop, or in an arm that the build
    # cuts; the update returns it; or it is handed the state whole, and the write arrives.
    @testset "$name" for (name, expected) in ((:uses!, 20.0), (:rounds!, 8.0), (:cuts!, 6.0), (:gives!, 2.0),
            (:gives_free!, 2.0), (:hands!, 2.0))
        s = build(name)
        @test only(values(run!(s))) == expected
        @test only(values(transition!(prepare_julia(s)))) == expected
    end
end

@testset "an update that is told one of two named tuples reads it, and writes only into one that is told by its name" begin
    p, q = (; first=1.0, second=2.0), (; first=3.0, second=4.0)
    build(name) = compile_state_transition(UpdateSyntax.told_either, name, (; p, q, none=nothing, rng=random_stream(7), x=1.0);
        outputs=(:p, :q, :x))
    @testset "$name" for (name, expected) in ((:takes_either!, (p, q, 3.0)), (:takes_from_either!, (p, q, 3.0)),
            (:raises!, ((; first=3.0, second=2.0), q, 1.0)), (:raises_its_own!, (p, q, 3.0)),
            (:bumps_a_number!, (p, q, 2.0)), (:raises_a_named_entry!, (p, q, 3.0)))
        s = build(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
    # The build has no shape for a choice that the run makes, so `r` has an example.
    @testset "$name" for (name, expected, hints) in ((:takes_a_branch!, 3.0, (;)), (:names_a_branch!, 3.0, (; r=p)),
            (:takes_both!, 6.0, (;)))
        s = compile_state_transition(UpdateSyntax.holds_by_fields, name, (; p, q, x=1.0); outputs=(:p, :q, :x), hints)
        @test Tuple(values(run!(s))) == (p, q, expected)
        @test Tuple(values(transition!(prepare_julia(s)))) == (p, q, expected)
    end
    shown(text) = ReactiveKernelMethods._statement_said(Meta.parse(text))
    @testset "$name" for (name, part, lost, instead) in (
            (:raises_either!, "ifelse(x > 0, p, q)", "`p` and `q` would stay as they are", ", in an `if` with a call for each of them"),
            (:raises_a_branch!, "x > 0 ? p : q", "`p` and `q` would stay as they are", ", in an `if` with a call for each of them"),
            (:raises_by_a_draw!, "ifelse(rand(rng) > 0.5, p, q)", "`p` and `q` would stay as they are",
                ", in an `if` with a call for each of them"),
            (:raises_the_same!, "identity(p)", "`p` would stay as it is", ""),
            (:raises_what_is_there!, "isnothing(none) ? p : q", "`p` would stay as it is", ""),
            (:raises_the_first!, "(p, q)[1]", "`p` would stay as it is", ""))
        said = try
            build(name)
            "a method was built"
        catch err
            err.msg
        end
        @test first(split(said, '\n')) == "`$name` calls `raise!` with `$(shown(part))`, and `raise!` writes a field of " *
            "what it is told there. That is a named tuple of its own, so $lost. Call `raise!` with the name of what it is " *
            "to write, as `p`$instead; or with `copy(p)` where `p` is to stay as it is."
        @test occursin("update_syntax.jl:", said)
    end
    @test_throws "That is a named tuple of its own, so `rows[1]` would stay as it is. Give the entry a name, as in " *
        "`row = rows[1]`, call `raise!` with that name, and then write `rows[1] = row`." build(:raises_an_entry!)
    # What a function returns can be what it is given, or a part of it, if the types say so.
    unnamed(name, update, part, meant) = "`$name` calls `$update` with `$part`, and `$update` writes what it is told there. " *
        "The value of `$part` has no name, so nothing reads the write after the call. Call `$update` with the name of what " *
        "it is to write, as `$meant`; or give the value a name first, as in `r = $part`, and call `$update` with `r`; or, " *
        "if `$update` alone needs the new value, give that a name of its own there."
    @test_throws unnamed("raises_what_is_lent!", "raise!", "lent(p)", "p") build(:raises_what_is_lent!)
    @test_throws "`raises_one_of_two!` calls `raise!` with `$(shown("reverse((p, q))[1]"))`, and `raise!` writes what it is " *
        "told there. The value of" build(:raises_one_of_two!)
    @test_throws unnamed("raises_one_of_many!", "raise!", shown("ntuple(i -> p, 2)[1]"), "p") build(:raises_one_of_many!)
    h = (; mean=[1.0, 2.0], count=2)
    given(name) = compile_state_transition(UpdateSyntax.told_a_value, name, (; h=deepcopy(h), x=1.5); outputs=(:h, :x),
        bindings=(; same=v -> v, scaled=v -> (; mean=5 .* v.mean, v.count), made=x -> (; mean=[x, x], count=2),
            renamed=v -> (; v.mean, n=v.count)), hints=(; same=h, scaled=h, made=h, renamed=(; h.mean, n=2)))
    @testset "refused: $name" for (name, update, part) in ((:rescales_what_is_given!, "rescale!", "same(h)"),
            (:rescales_a_new_one!, "rescale!", "scaled(h)"), (:settles_what_is_given!, "settle!", "same(h)"))
        @test_throws unnamed(name, update, part, "h") given(name)
    end
    @testset "$name" for (name, expected) in ((:rescales_what_a_number_gives!, 3.0), (:rescales_other_fields!, 2.0))
        s = given(name)
        @test isapprox_values(Tuple(values(run!(s))), (h, expected))
        @test isapprox_values(Tuple(values(transition!(prepare_julia(s)))), (h, expected))
    end
    s = given(:rescales_its_own!)
    @test isapprox_values(Tuple(values(run!(s))), (h, 2.0))
    @test isapprox_values(Tuple(values(transition!(prepare_julia(s)))), (h, 2.0))
    @test_throws "`raises_in_two_steps!` calls `adds_two!` with `$(shown("x > 0 ? last((p, q)) : p"))`, and `adds_two!` " *
        "writes" build(:raises_in_two_steps!)
    # A draw writes the stream's counter.
    @test_throws "`draws_from_the_same!` calls `draw!` with `identity(rng)`, and `draw!` writes a field of what it is told " *
        "there. That is a named tuple of its own, so `rng` would stay as it is." build(:draws_from_the_same!)
end

@testset "an argument that holds a named tuple or a random stream can be assigned: a method of the state writes the caller's" begin
    p, q, rng = (; first=1.0, second=2.0), (; first=3.0, second=4.0), random_stream(7)
    build(name) = compile_state_transition(UpdateSyntax.told_records, name, (; p, q, rng, x=0.0); outputs=(:p, :rng, :x))
    @testset "$name" for (name, expected) in ((:sets!, (q, rng, 0.0)), (:copies!, (q, rng, 0.0)),
            (:skips!, (p, random_stream(7, 2), ReactiveKernels.random_uniform(7, 1))))
        s = build(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
    # A free update has names of its own, and says so.
    @test_throws "`to = ...` in name_another! would name another record" build(:names_another!)
end

@testset "a method without `!` does not assign the name of an argument that holds a stream, and does not write into it" begin
    drawn(at) = ReactiveKernels.random_uniform(Int64(3), Int64(at))
    rng = random_stream(3, 2)
    one_value(name) = compile_state_transition(UpdateSyntax.given_stream, name, (; y=4.0, v=[1.0, 2.0], rng); outputs=(:y, :v))
    record(name) = compile_state_transition(UpdateSyntax.given_record, name, (; y=4.0, rng); outputs=(:y,))
    # Up to 0.1.95 `restart!` was built in both. In `given_record` it set the caller's counter to 0, and the draw after
    # the call was the stream's second, wherever the stream stood.
    @testset "$name, held as $held" for (held, build) in (("one value", one_value), ("a record", record)),
            (name, method) in ((:restart!, "restarted"), (:replace!, "replaced"), (:late!, "late"), (:default!, "defaulted"))
        @test_throws "`r = ...` in `$method` gives another value to the name of an argument that holds a named tuple or a " *
            "stream. Give the new value a name of its own, as in `mine = (; r..., field=value)`" build(name)
    end
    # A write into the stream: up to 0.1.95 `zero!` set the caller's counter in `given_record`. In `given_stream` the
    # caller's next draw came from the new counter and the stream came back as it was, and `take!` changed a copy.
    @testset "$name, held as $held" for (held, build) in (("one value", one_value), ("a record", record)),
            (name, method) in ((:zero!, "zeroed"), (:advance!, "advanced"), (:take!, "copied"),
                (:spread!, "spread"))
        @test_throws "the method `$method` writes into its argument `r`, which holds a named tuple or a stream. A method " *
            "without `!` changes nothing that it is given. Give the new value a name of its own, as in " *
            "`mine = (; r..., field=value)`, and use that from there on; or name the method `$(method)!`" build(name)
    end
    # Built: the new value has a name of its own, and the caller's next draw is the one that it would have been. A
    # number and an array are handed over in a copy.
    @testset "$name, held as $held" for (held, name, s, expected) in (
            ("one value", :onward!, one_value(:onward!), 4 + drawn(7)),
            ("one value", :onward_twice!, one_value(:onward_twice!), 4 + drawn(7) + drawn(7)),
            ("one value", :both!, one_value(:both!), 4 + (drawn(7) + 10 * drawn(2))),
            ("a record", :onward!, record(:onward!), 4 + drawn(7) + drawn(2)),
            ("a record", :ahead!, record(:ahead!), 4 + drawn(4) + drawn(2)),
            ("one value", :rename!, one_value(:rename!), 4 + drawn(2) + drawn(2)),
            ("a record", :rename!, record(:rename!), 4 + drawn(2) + drawn(2)),
            ("one value", :rewind!, one_value(:rewind!), 4 + drawn(0) + drawn(2)),
            ("a record", :rewind!, record(:rewind!), 4 + drawn(0) + drawn(2)),
            ("a record", :step!, record(:step!), 4 + drawn(7) + drawn(2)),
            ("a record", :begin_again!, record(:begin_again!), 4 + drawn(0)),
            ("a number", :halve!, one_value(:halve!), 6.0), ("an array", :double!, one_value(:double!), 9.0))
        @test first(values(run!(s))) == expected
        @test first(values(transition!(prepare_julia(s)))) == expected
    end
    @test last(values(run!(one_value(:double!)))) == [1.0, 2.0]
    # The caller's stream moves by the draws from it alone, and not by those from a stream that the text makes itself.
    y, v = 4.0, [1.0, 2.0]
    @testset "$name moves the caller's stream by $draws, held as $held" for (held, state, inputs, name, draws) in (
            ("one value", UpdateSyntax.given_stream, (; y, v, rng), :onward!, 0),
            ("one value", UpdateSyntax.given_stream, (; y, v, rng), :onward_twice!, 0),
            ("one value", UpdateSyntax.given_stream, (; y, v, rng), :rename!, 0),
            ("one value", UpdateSyntax.given_stream, (; y, v, rng), :both!, 1),
            ("a record", UpdateSyntax.given_record, (; y, rng), :onward!, 1),
            ("a record", UpdateSyntax.given_record, (; y, rng), :rename!, 1),
            ("a record", UpdateSyntax.given_record, (; y, rng), :ahead!, 1),
            ("a record", UpdateSyntax.given_record, (; y, rng), :step!, 1))
        s = compile_state_transition(state, name, inputs; outputs=(:rng,))
        @test only(values(run!(s))) == random_stream(3, 2 + draws)
        @test only(values(transition!(prepare_julia(s)))) == random_stream(3, 2 + draws)
    end
    # The same refusal for a named tuple that the method made itself: its type is known by what it was copied from.
    @test_throws "the method `reset` writes into its argument `p`, which holds a named tuple" compile_state_transition(
        UpdateSyntax.resets_mean, :go!, (; stats=(; mu=1.0, n=3), out=0.0); outputs=(:out,))
end

# ReactiveKernels refuses a kernel that writes into its input since 0.2.305, and takes a call of `f!` for a write. What
# a line makes itself is an input of the equation where the front end gave it a name, so `f!` gets a copy there.
@testset "a function `f!` is given what its own line makes" begin
    S = UpdateSyntax
    x, A = [3.0, 1.0, 2.0], [0.0 1.0 0.0; 2.0 0.0 0.0; 0.0 0.0 4.0]
    nine = [ReactiveKernels.random_normal(Int64(7), Int64(k)) for k in 0:8]
    normals, order = nine[1:3], [3, 1, 2]
    # A tuple has no `copy`.
    bindings = (; same=v -> v, ends=v -> (minimum(v), maximum(v)), turn! = reverse)
    hints = (; same=x, ends=(0.0, 0.0))
    @testset "$name" for (name, changed) in (
            (:copied!, (; x=sort(x))), (:summed!, (; t=6.0)), (:multiplied!, (; x=A * x)), (:qualified!, (; x=A * x)),
            (:drawn!, (; y=sort(normals))), (:multiplied_draw!, (; y=A * normals)), (:chosen!, (; y=sort(x))),
            (:returned!, (; y=2 .* sort(x))), (:new_value!, (; y=2 .* sort(x))), (:copied_back!, (; y=sort(x))),
            (:copied_loan!, (; y=sort(x))), (:copied_gift!, (; y=sort(x))), (:spread!, (; t=2.0)),
            (:matrix_of_draws!, (; A=2 .* reshape(nine, 3, 3))), (:viewed!, (; y=2 .* sort(x))),
            (:viewed_choice!, (; y=sort(x))), (:viewed_by_module!, (; y=sort(x))), (:picked!, (; y=A * normals)),
            (:columns!, (; t=sum(maximum, eachcol(A)))),
            (:drawn_columns!, (; t=sum(maximum, eachcol(reshape(nine, 3, 3))))),
            (:chosen_value!, (; y=2 .* sort(x))), (:doubled_by_block!, (; y=2 .* x)),
            (:largest_by_block!, (; t=sum(maximum, eachcol(A)))), (:bound_by_block!, (; t=12.0)))
        inputs = (; x=copy(x), y=zeros(3), t=0.0, A=copy(A), rng=random_stream(7), w=nothing, order)
        expected = values(merge((; x, y=zeros(3), t=0.0, A), changed))
        s = compile_state_transition(S.into_its_own, name, inputs; outputs=(:x, :y, :t, :A), bindings, hints)
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
        @test inputs.x == x && inputs.A == A
    end
    @testset "an equation of a state: $name" for (name, expected) in ((:smallest!, 1.0), (:last_one!, 2.0))
        inputs = (; x=copy(x), t=0.0)
        s = compile_state_transition(S.equations_of_its_own, name, inputs; outputs=(:x, :t), bindings,
            hints=(; hints..., ordered=x, turned=x))
        @test isapprox_values(values(run!(s)), (x, expected))
        @test isapprox_values(values(transition!(prepare_julia(s))), (x, expected))
        @test inputs.x == x
    end
    # Both emitters read the copy by its source, as they read `doubled!`.
    @testset "in each target" begin
        s = compile_state_transition(S.doubled_draw, :draw!, (; y=zeros(3), rng=random_stream(7)); outputs=(:y,))
        @test isapprox_values(values(run!(s)), (2 .* normals,))
        @test isapprox_values(values(transition!(prepare_julia(s))), (2 .* normals,))
        @test occursin("def ", jax_source(s))
        @test occursin("doubled_draw", cpp_source(s; name=:doubled_draw))
    end
    # What the text names gets no copy: in each of these lines Julia would write into `x`.
    @testset "refused: $line" for line in (:(y = sort!(vec(x))), :(y = append!(x, randn(rng, length(x)))),
            :(y = mul!(vec(x), A, randn(rng, length(x)))), :(y = mul!(x[1], A, randn(rng, length(x)))),
            :(y = sort!(isnothing(w) ? x : copy(w))), :(y = sort!(vec(isnothing(w) ? x : copy(w)))),
            :(t = sum(c -> maximum(sort!(c)), eachcol(A))), :(y = mul!(x::Vector{Float64}, A, randn(rng, length(x)))),
            :(for j in 2:3; y = mul!(x[j], A, randn(rng, length(x))); end),
            :(for j in 1:3; y = mul!(x[j], A, randn(rng, length(x))); t > 0 && break; end),
            :(y = sort!(identity(x))), :(y = sort!(t > 0 ? x : y)), :(y = sort!(if t > 0; x; else; y; end)),
            :(y = mul!(identity(x), A, randn(rng, length(x)))), :(y = mul!(t > 0 ? x : y, A, randn(rng, length(x)))))
        @test_throws "writes into" macroexpand(S, :(@kernel writes(x, y, t, A, rng, w) = begin
            go!() = begin
                $line
            end
        end))
    end
    # A call of Julia's own that can give back what the text names, with a draw in the line and without one. Before
    # these refusals the first kind wrote into a copy, and the second into the quantity itself.
    said_of(text) = try
        macroexpand(S, text)
        "taken"
    catch err
        first(split((err isa LoadError ? err.error : err).msg, '\n'))
    end
    in_update(line) = said_of(:(@kernel writes(x, y, t, A, rng, w, flag) = begin
        go!() = begin
            $line
        end
    end))
    shown(text) = string(Meta.parse(text))
    refusal(who, line, part, places) = string(who, " writes into ", join(("`$p`" for p in places), " or "), " in `", shown(line),
        "`, where `", shown(part), "` can be ", length(places) == 1 ? "`$(only(places))` itself" : "one of them itself",
        ". A value is computed once and shared, so what reads `", first(places), "` could find it as it was before the write or ",
        "after it. Write into a copy, `copy(", shown(part), ")`, and assign `", first(places),
        "` its new value where it has to change.")
    @testset "refused: $part" for (part, places) in (("ifelse(flag, x, w)", ["x", "w"]), ("oftype(w, x)", ["x"]),
            ("(x, w)[1]", ["x"]), ("[x, w][2]", ["w"]), ("Any[x, w][2]", ["w"]),
            ("first(Vector{Float64}[x, w])", ["x", "w"]), ("(; a=x, b=w).b", ["w"]), ("convert(Vector{Float64}, x)", ["x"]),
            ("float(x)", ["x"]), ("real(x)", ["x"]), ("conj(x)", ["x"]), ("values(x)", ["x"]), ("something(w, x)", ["w", "x"]),
            ("coalesce(w, x)", ["w", "x"]), ("max(x, w)", ["x", "w"]), ("first((x, w))", ["x", "w"]), ("last(w)", ["w"]),
            ("repeat(x)", ["x"]),
            # Several entries of a tuple are the same arrays.
            ("(x, w)[2:2][1]", ["w"]), ("(x, w)[[2, 1]][1]", ["w"]), ("(x, w)[:][1]", ["x"]), ("(x, w)[1:length(x)][1]", ["x", "w"]),
            ("getindex(w, 1)", ["w"]), ("get(w, 1, x)", ["w", "x"]), ("promote(w, x)[2]", ["x"]), ("reim(x)[1]", ["x"]),
            ("minmax(x, w)[1]", ["x", "w"]), ("x |> identity", ["x"]),
            ("dropdims(A; dims=1)", ["A"]), ("Base.float(x)", ["x"]), ("permutedims(x)", ["x"]))
        for line in ("y = sort!($part)", "y = mul!($part, A, randn(rng, length(x)))", "y .+= sort!($part)")
            @test in_update(Meta.parse(line)) == refusal("`go!`", line, part, places)
        end
        line = "y = sort!($part)"
        @test said_of(:(@kernel writes(x, A, w, flag) = begin
            $(Meta.parse(line))
            go!() = begin
                x = x .+ y
            end
        end)) == refusal("an equation", line, part, places)
    end
    # The reading of a text ends where a loop defines a function anew in each round, and where one hands on what is held.
    for line in ("t = let s = x; for i in 1:2; g(a) = 2 .* a; s = g(s); end; sum(sort!(2 .* s)); end",
            "t = let b = flag ? lent(x) : length(x) > 3 ? same(x) : x; for i in 1:2; b = (x, w)[1]; end; sum(sort!(2 .* b)); end")
        @test in_update(Meta.parse(line)) == "taken"
    end
    # The value of a function can be what it is given. The build knows its type, and what a method and a kernel return.
    built(state, name, inputs; more...) = try
        compile_state_transition(state, name, inputs; bindings, more...)
        "a method was built"
    catch err
        first(split(err.msg, '\n'))
    end
    @testset "refused where the method is built: $part" for (name, part) in ((:handed_back!, "same(x)"),
            (:lent_back!, "lent(x)"), (:given_back!, "given(x)"))
        @test built(S.into_its_own, name, (; x, y=zeros(3), t=0.0, A, rng=random_stream(7), w=nothing, order); outputs=(:y,),
            hints) == refusal("`$name`", "y = sort!($part)", part, ["x"])
    end
    @test built(S.equation_of_what_is_given, :last_one!, (; x, t=0.0); outputs=(:t,), hints=(; same=x, turned=x)) ==
        refusal("an equation", "turned = turn!(same(x))", "same(x)", ["x"])
    handed(name) = (S.hands_on, name, (; x=copy(x), y=zeros(3), t=0.0, values=(; low=copy(x), high=2 .* x)))
    fixed = (; constants=(; family=(; scale=:low)))
    doubled_if_three = PureKernel(S.three_doubled; have=(:x,), want=:value)
    @testset "refused where the value only looks new: $name" for (name, part, place, is) in (
            (:in_a_loop!, "found(x)", "`x`", "`x` itself"), (:one_of_two!, "lent(v)", "`x`", "`x` itself"),
            (:last_of_two!, "lent((2 .* x, x)[end])", "`x`", "`x` itself"),
            (:by_size!, "lent(length(v) == 3 ? 2 .* v : v)", "`x` or `y`", "one of them itself"),
            (:by_kernel!, "doubled_if_three(x)", "`x`", "`x` itself"), (:by_entry!, "lent(x)", "`x`", "`x` itself"),
            (:in_an_if!, "lent(x)", "`x`", "`x` itself"), (:behind_an_and!, "lent(x)", "`x`", "`x` itself"),
            (:by_its_count!, "counted(x)", "`x`", "`x` itself"), (:by_a_count!, "picked(x, length(x))", "`x`", "`x` itself"),
            (:by_a_sum!, "sum((x,))", "`x`", "`x` itself"), (:by_fill!, "fill(x, 2)[1]", "`x`", "`x` itself"),
            (:by_a_function!, "(v -> v)(x)", "`x`", "`x` itself"),
            (:by_a_held_function!, "lent(v)", "`x`", "`x` itself"), (:by_a_chosen_call!, "lent(v)", "`x`", "`x` itself"),
            (:by_two_calls!, "lent(v)", "`x`", "`x` itself"), (:by_what_is_called!, "lent(x)", "`x`", "`x` itself"),
            (:by_a_constant!, "Returns(x)(1)", "`x`", "`x` itself"),
            (:by_a_composed_one!, "v", "`x` or `y`", "one of them itself"),
            (:by_two_arguments!, "(lent ∘ ((p, q) -> q))(2 .* x, x)", "`x`", "`x` itself"),
            (:by_a_running_one!, "a", "`x` or `y`", "one of them itself"),
            (:by_a_first_one!, "a", "`x` or `y`", "one of them itself"),
            (:by_a_typed_list!, "lent(Any[2 .* x, x][2])", "`x`", "`x` itself"),
            (:by_a_typed_call!, "lent(v[1])", "`x`", "`x` itself"), (:by_the_columns!, "lent(v[1])", "`x`", "`x` itself"),
            (:by_a_later_round!, "lent(v[1])", "`x`", "`x` itself"), (:by_a_definition!, "lent(a)", "`x`", "`x` itself"),
            (:by_a_composed_call!, "lent(v)", "`x`", "`x` itself"),
            (:by_the_first_function!, "lent(mapreduce(Returns(x), (a, b) -> a, (2 .* x, 2 .* y)))", "`x`", "`x` itself"),
            (:by_a_dotted_call!, "lent(v)", "`x` or `y`", "one of them itself"),
            ((n, p, "`x` or `y`", "one of them itself") for (n, p) in ((:by_a_list!, "collect((x, y))[1]"),
                (:by_a_fold!, "lent(b)"), (:by_its_start!, "reduce((a, b) -> b, (x, y); init=nothing)"),
                (:by_two_functions!, "mapreduce(v -> v, (a, b) -> b, (x, y); init=nothing)"), (:by_dots!, "(v -> max(v...))((x, y))"),
                (:by_reverse!, "reverse((x, y))[1]"), (:by_a_map!, "map(v -> v, (x, y))[1]"),
                (:by_a_dot!, "lent.((x, y))[1]"), (:by_reduce!, "reduce((a, b) -> b, (x, y))")))...)
        state, update, inputs = handed(name)
        said = try
            compile_state_transition(state, update, inputs; outputs=(:y, :t), bindings=(; doubled_if_three), fixed...)
            "a method was built"
        catch err
            first(split(err.msg, '\n'))
        end
        @test startswith(said, "`$name` writes into $place in `")
        @test occursin("where `$(ReactiveKernelMethods._statement_said(Meta.parse(part)))` can be $is", said)
    end
    # The author has not written the argument, so the message shows the line alone.
    @testset "refused without a part to show" begin
        said = try
            compile_state_transition(handed(:by_a_composed_name!)...; outputs=(:y, :t), fixed...)
            "a method was built"
        catch err
            first(split(err.msg, '\n'))
        end
        @test startswith(said, "`by_a_composed_name!` writes into `x` in `")
        @test !occursin(", where `", said)
    end
    # ReactiveKernels refuses some of these lines itself where the text is defined, and its 0.2.363 more of them than 0.2.349.
    # A refusal there would keep this file from loading, so each line has a state of its own, defined here. The third entry is
    # the name that ReactiveKernels says.
    refused_alone(line; more...) = try
        state = Core.eval(S, :(@kernel hands_one_on(x, y, t, $(keys(more)...)) = begin
            go!() = begin
                $line
            end
        end))
        Base.invokelatest(compile_state_transition, state, :go!, (; x=copy(x), y=zeros(3), t=0.0, more...); outputs=(:y, :t))
        "a method was built"
    catch err
        (err isa LoadError ? err.error : err).msg
    end
    @testset "refused at the definition or at the build: $line" for (line, places, named) in (
            (:(t = sum(v -> sum(sort!(v)), (x, y))), "`x` or `y`", "x"),
            (:(t = sum(true ? (v -> sum(sort!(v))) : Returns(0.0), (x, y))), "`x` or `y`", "x"),
            (:(t = sum(function (v) sum(sort!(v)) end, (x, y))), "`x` or `y`", "v"),
            (:(y = sum(sort!, (x, y))), "`x` or `y`", "x"), (:(y = sort!.((x, y))[1]), "`x` or `y`", "x"),
            (:(y = copyto!.((x, y), (y, 2 .* x))[1]), "`x` or `y`", "x"), (:(t = sum(width!, (x, y))), "`x` or `y`", "x"),
            # Several entries of a tuple, or of an array of arrays, are the same arrays.
            (:(y = foldl((u, v) -> (u .+= v; u), (x, 2 .* x)[1:2])), "`x`", "x"),
            (:(y = foldl((u, v) -> (u .+= v; u), (x, 2 .* x)[:])), "`x`", "x"),
            (:(y = foldl((u, v) -> (u .+= v; u), (2 .* x, y)[[2, 1]])), "`y`", "y"),
            (:(y = map(sort!, (2 .* x, y)[1:length((x, y))][:])[1]), "`y`", "y"),
            (:(t = sum(map(v -> maximum(sort!(v[2:2][1])), ((2 .* x, y), (3 .* x, 4 .* x))))), "`y`", "y"),
            # So they are behind a name, and where the build does not know the type. The question is answered before the
            # build asks for a quantity of that name.
            (:(t = sum(map(v -> (f = v[2:2]; sum(sort!(f[1]))), ((2 .* x, y), (2 .* x, 2 .* x))))), "`y`", "y"),
            (:(t = sum(map(v -> (r = (2 .* v, y); sum(sort!(r[2]))), (x, x)))), "`y`", "y"),
            (:(t = sum(map(v -> (r = ((2 .* v, y), v)[1]; sum(sort!(r[2]))), (x, x)))), "`y`", "y"),
            (:(t = let s = (x, 2 .* x); for i in 1:2; s = (last(s), first(s)); end; sum(sort!, s[1:2]) end), "`x`", "x"),
            (:(y = foldl((u, v) -> (u .+= v; u), collect(Any, (x, 2 .* x))[1:2])), "`x`", "x"),
            (:(y = foldl((u, v) -> (u .+= v; u), map(vec, (x, 2 .* x))[1:2])), "`x`", "x"),
            (:(y = foldl((u, v) -> (u .+= v; u), collect((x, 2 .* x))[1:2])), "`x`", "x"),
            # These write into the argument after the function, and into the one argument that there is.
            (:(y = (true ? raise_by! : lower_by_it!)(v -> 2v, x)), "`x`", "x"), (:(y = (true ? sort! : copy)(x)), "`x`", "x"))
        said = refused_alone(line)
        @test startswith(said, "`go!` writes into $places in `") ||
            startswith(said, "@kernel: `") && occursin("` writes into `$named`, an input of the kernel.", said)
    end
    @testset "built alone: $line" for line in (:(y = foldl((u, v) -> (u .+= v; u), (2 .* x, 2 .* y)[1:2])),
            :(y = foldl((u, v) -> (u .+= v; u), (2 .* x, 3 .* x, x)[1:2])), :(y = sort!(x[1:3])), :(y = sort!(vec([x, y][1:2][1])[1:3])),
            :(t = sum(map(v -> maximum(sort!(v[1:2][1])), ((2 .* x, 2 .* y), (3 .* x, 4 .* x))))))
        @test refused_alone(line) == "a method was built"
    end
    # ReactiveKernels 0.2.363 sees such a write behind a name of the text's own. The refusal then has the name that is written.
    # The part to copy is the array that is written: no list that holds it, and no number in it.
    @testset "the part to copy in $line" for (line, part) in ((:(sort!([f][1][1])), :([f][1][1])),
            (:(sort!(first([f][1]))), :(first([f][1]))), (:(sort!(getindex([f][1], 1))), :(getindex([f][1], 1))),
            (:(sort!(last([[f][1]][1]))), :(last([[f][1]][1]))), (:(([f][1][1])[1] = 0.0), :([f][1][1])),
            (:(([f][1][1])[1] += 1.0), :([f][1][1])), (:([f][1][1] .= 0.0), :([f][1][1])))
        # A copy of what `sort!` returns changes nothing about what it writes into.
        written(e) = occursin("copy", string(e)) && !occursin("copy(sort!", string(e)) ? Symbol[] : [:y]
        @test ReactiveKernelMethods._part_to_copy(written, line, S) == (part, [:y])
    end
    # Of two writes in a line, the refusal has the name and the part of one.
    two(e) = Symbol[n for (n, list) in ((:y, "f"), (:x, "g")) if !occursin(Regex("copy\\(+\\[$list\\]"), string(e))]
    @test ReactiveKernelMethods._part_to_copy(two, :(sum(sort!([f][1][1])) + sum(sort!([g][1][1]))), S) == (:([f][1][1]), [:y])
    # A right side gives `r` a value and reads a field of it, and the state has an `r` with such a field. The build would read
    # that one.
    r = (; b=[9.0, 9.0, 9.0])
    @testset "refused with a field of a name of its own: $line" for line in (:(t = let r = (; b=y); sum(r.b) end),
            :(t = sum(map(v -> (r = (; a=2 .* v, b=v); sum(r.b)), (x, x)))),
            :(t = sum(map(v -> (r = (; b=y); sum(sort!(r.b))), (x, x)))),
            :(t = let u = 0.0; for r in ((; b=x), (; b=y)); u += sum(r.b); end; u end),
            :(t = sum(map(function (r) sum(r.b) end, ((; b=x), (; b=y))))), :(y .= let r = (; b=x); 2 .* r.b end))
        for said in (refused_alone(line; r), refused_alone(line))
            @test startswith(said, "`go!` reads `r.b` in `") && occursin("`, which gives `r` a value itself\n", said)
        end
    end
    # These read the argument of a function, and the state's `r` outside of the function that has one of its own.
    @testset "built with a name of its own: $line" for line in (:(t = sum(map(r -> sum(r.b), ((; b=x), (; b=2 .* x))))),
            :(t = sum(sum(r.b) for r in ((; b=x), (; b=2 .* x)))), :(t = sum(map(v -> (r = 2 .* v; sum(r)), (x, x))) + sum(r.b)),
            :(t = let r = r.b; sum(r) end))
        @test refused_alone(line; r) == "a method was built"
    end
    @testset "refused with `values`: $name" for name in (:by_name!, :by_fields!)
        @test_throws "`$name` writes into `values" compile_state_transition(handed(name)...; outputs=(:y,), fixed...)
    end
    @test_throws "where `diff(x)` can be `x` itself" compile_state_transition(handed(:by_a_bound_name!)...; outputs=(:y,),
        bindings=(; diff=v -> v), hints=(; diff=x), fixed...)
    @testset "built where the value is new: $name" for (name, want, value) in ((:after_a_loop!, :y, 4 .* sort(x) .+ 1),
            (:of_no_type!, :t, sum(x) + 3), (:folded!, :t, 3 * maximum(x)), (:joined!, :y, 3 .* sort(x)),
            (:written_argument!, :t, 3 * sum(x)), (:added_up!, :y, 3 .* x), (:read_argument!, :y, 2 .* x),
            (:named_as_julias!, :y, 2 .* x), (:lent_to_julias!, :y, 2 .* x), (:behind_a_function!, :y, 2 .* x),
            (:held_function!, :t, 2 * sum(x)), (:given_a_sum!, :t, 3 * sum(x)),
            (:by_a_known_place!, :t, 2 * sum(x)), (:called_twice!, :t, 3 * sum(x)), (:composed!, :t, 3 * sum(x)))
        s = compile_state_transition(handed(name)...; outputs=(want, :x), fixed...)
        @test isapprox_values(values(run!(s)), (value, x))
        @test isapprox_values(values(transition!(prepare_julia(s))), (value, x))
    end
    s = compile_state_transition(handed(:new_ones!)...; outputs=(:t, :x), fixed...)
    @test isapprox_values(values(run!(s)), (15.0, x))
    @test isapprox_values(values(transition!(prepare_julia(s))), (15.0, x))
    s = compile_state_transition(handed(:new_entries!)...; outputs=(:t, :x), fixed...)
    @test isapprox_values(values(run!(s)), (3 * sum(x) + 2 * minimum(x), x))
    @test isapprox_values(values(transition!(prepare_julia(s))), (3 * sum(x) + 2 * minimum(x), x))
    s = compile_state_transition(handed(:for_four!)...; outputs=(:y, :x), fixed...)
    @test isapprox_values(values(run!(s)), (2 .* x, x))
    @test isapprox_values(values(transition!(prepare_julia(s))), (2 .* x, x))
    @test in_update(:(y = lmul!(2.0, Bidiagonal(x, w, :U)))) ==
        refusal("`go!`", "y = lmul!(2.0, Bidiagonal(x, w, :U))", "Bidiagonal(x, w, :U)", ["x", "w"])
    @test in_update(:(if sum(sort!(float(x))) > 0; t = 1.0; end)) ==
        refusal("`go!`", "sum(sort!(float(x))) > 0", "float(x)", ["x"])
    # The write is made, also where the line reads the other entry.
    @test in_update(:(t = (sum(sort!(float(x))), 1.0)[2])) ==
        refusal("`go!`", "t = (sum(sort!(float(x))), 1.0)[2]", "float(x)", ["x"])
    # The part to copy is named, also beside another one that Julia can hand on.
    @test in_update(:(y = lmul!(maximum(x), float(x)))) == refusal("`go!`", "y = lmul!(maximum(x), float(x))", "float(x)", ["x"])
    @test in_update(:(y = sort!(ifelse(flag, sort!(ifelse(flag, x, w)), w)))) == refusal("`go!`",
        "y = sort!(ifelse(flag, sort!(ifelse(flag, x, w)), w))", "ifelse(flag, x, w)", ["x", "w"])
    # A field is one also where Base has a function of its name.
    @test said_of(:(@kernel writes(position, y) = begin
        go!() = begin
            y = sort!(float(position))
        end
    end)) == refusal("`go!`", "y = sort!(float(position))", "float(position)", ["position"])
    @test in_update(:(y = x |> sort!)) == "`go!` writes into `x` in `y = x |> sort!`. A value is computed once and shared, so " *
        "what reads `x` could find it as it was before the write or after it. Write into a copy, `copy(x)`, and assign `x` its " *
        "new value where it has to change."
    # Of these no array of the text is written: the function reads it, gets a copy, or gets a number.
    @testset "taken: $line" for line in (:(y = mul!(copy(y), A, ifelse(flag, x, w))), :(y = sort!(copy(ifelse(flag, x, w)))),
            :(y = mul!(copy(oftype(w, x)), A, randn(rng, length(x)))), :(y = sort!((copy(x), w)[1])),
            :(y = sort!(ifelse(flag, copy(x), copy(w)))), :(y = lmul!(maximum(x), copy(y))), :(y = sort!([x; w])),
            :(t = (v -> sum(sort!(v)))(copy(x))), :(y = foldl((u, v) -> (u .+= v; u), (x, w); init=zero(x))),
            :(t = sum(sort!, (copy(x), copy(w)))), :(y = sort!.((copy(x), copy(w)))[1]), :(y = append!((x .+ 1, w)[1], w)),
            :(for v in eachcol(A); y = mul!(x[v], A, randn(rng, length(x))); end))
        @test in_update(line) == "taken"
    end
    # Which of the three `parts[place.at]` is, the build knows. A shape for an array of arrays would have to bring a refusal
    # for its entry: now the build has none, and stops there.
    @testset "an entry that the build picks: $name" for (name, line, value) in (
            (:sorted_part!, "y = sort!(parts[place.at])", sort(x)),
            (:part_before_a_draw!, "y = mul!(parts[place.at], A, draw)", A * normals))
        given = (; y=zeros(3), A, rng=random_stream(7))
        s = compile_state_transition(S.picks_a_part, name, (; given..., parts=x, place=(; at=order)); outputs=(:y,))
        @test isapprox_values(values(run!(s)), (value,))
        @test isapprox_values(values(transition!(prepare_julia(s))), (value,))
        said = try
            compile_state_transition(S.picks_a_part, name, (; given..., parts=(; low=x, high=2 .* x)); outputs=(:y,),
                constants=(; place=(; at=:low)))
            "a method was built"
        catch err
            first(split(err.msg, '\n'))
        end
        @test said == "`$name` writes into `parts.low` in `$line`, where `parts[place.at]` is `parts.low` itself. A value is " *
            "computed once and shared, so what reads `parts.low` could find it as it was before the write or after it. Write " *
            "into a copy, `copy(parts[place.at])`, and assign `parts.low` its new value where it has to change."
    end
    # `total_of` and `both` are functions of `bindings`, so the values of the calls in such a line are quantities of the
    # state. `copy(x)` is computed once and `scaled` twice. The write goes into a copy, so the second value of `scaled` is not
    # computed from the first. Each is `x` times `a + b * sum(w)`.
    @testset "computed twice: $line" for (line, a, b) in ((:(lmul!(total_of(w), copy(x))), 0, 1),
            (:(lmul!(total_of(w), (copy(x), w)[1])), 0, 1), (:(lmul!.(total_of(w), (copy(x), copy(x)))[2]), 0, 1),
            # The start of a fold is the value of a keyword.
            (:(foldl((u, v) -> (u .+= v; u), (x, total_of(w) .* x); init=zero(x))), 1, 1),
            # The function that writes is not the first one, or is called where it is written.
            (:(mapreduce(v -> v, (u, v) -> (u .+= v; u), (copy(x), total_of(w) .* x))), 1, 1),
            (:((v -> lmul!(first(v), last(v)))((total_of(w), copy(x)))), 0, 1),
            # The array is in a tuple or a named tuple that has a name of its own.
            (:(lmul!.(total_of(w), both(copy(x)))[1]), 0, 2),
            (:(((s, r) -> lmul!(s, r.a))(total_of(w), named(copy(x)))), 0, 2),
            # A `do` block can hand on what it is given.
            (:(foldl((u, v) -> (u .+= v; u), map((copy(x), total_of(w) .* x)) do v; vec(v) end)), 1, 1))
        state = Core.eval(S, :(@kernel scales_twice(x, w, t) = begin
            scaled = $line
            go!() = begin
                t = sum(scaled)
                w = 2 .* w
                t += sum(scaled)
            end
        end))
        s = Base.invokelatest(compile_state_transition, state, :go!, (; x=copy(x), w=[1.0, 2.0, 0.5], t=0.0); outputs=(:t, :x),
            bindings=(; total_of=sum, both=v -> (2 .* v, 3 .* v), named=v -> (; a=2 .* v, b=3 .* v)),
            hints=(; scaled=x, total_of=0.0, both=(x, x), named=(; a=x, b=x)))
        expected = ((2a + 3 * 3.5 * b) * sum(x), x)
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    @testset "computed twice: a factor" begin
        spd, v = [4.0 1.0 0.0; 1.0 3.0 0.5; 0.0 0.5 2.0], [0.5, -1.0, 2.0]
        s = compile_state_transition(S.updates_a_factor, :go!, (; A=copy(spd), v=copy(v), w=[1.0, 2.0, 0.5], t=0.0);
            outputs=(:t, :v), bindings=(; total_of=sum), hints=(; F=cholesky(spd), total_of=0.0))
        expected = (logdet(spd + 3.5^2 * v * v') + logdet(spd + 7.0^2 * v * v'), v)
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    # An equation of a state gives a copy of any value that can hold an array.
    @testset "a quantity in a copy: $(nameof(typeof(value)))" for (value, array) in ((x, identity), ((1, x), last),
            ((; n=1, a=x), last), ([x, 2 .* x], first), (Ref(x), getindex), (cholesky([4.0 1.0; 1.0 3.0]), F -> F.factors))
        own = ReactiveKernelMethods._own_quantity(value)
        @test typeof(own) === typeof(value) && array(own) == array(value) && array(own) !== array(value)
    end
    # JAX reads the copy of a named tuple by its source.
    @test occursin("def ", ReactiveKernels.jax_source(S.reads_a_copy; types=(; x=Vector{Float64}, n=Float64),
        functions=(; value=:y)))
    # A call that writes nothing gets no copy, though what it is given can write into what it is given itself.
    @testset "no copy: $line" for line in (:(draw .* sum(c -> maximum(sort!(c)), eachcol(copy(A)))),
            :(dot(draw, map(sort!, (copy(x), 2 .* x))[1])), :(draw .* foldl((u, v) -> (u .+= v; u), (x, w); init=zero(x))))
        @test ReactiveKernelMethods._own_writes(line, [:draw], S) == line
    end
    @test_throws "cannot infer sampler layout for" compile_state_transition(S.picks_a_part, :part_before_a_draw!,
        (; y=zeros(3), parts=[x, 2 .* x], place=(; at=2), A, rng=random_stream(7)); outputs=(:y,))
    # A refusal shows the line without the call that makes the copy.
    said = try
        compile_state_transition(S.into_its_own, :unshaped!,
            (; x, y=zeros(3), t=0.0, A, rng=random_stream(7), w=nothing, order); outputs=(:y,), bindings, hints)
        "a method was built"
    catch err
        sprint(showerror, err)
    end
    @test occursin("sort!(", said) && !occursin("_own_value", said)
end

@testset "a draw from a stream that the call only leads to moves the caller's stream" begin
    drawn(at) = ReactiveKernels.random_uniform(Int64(3), Int64(at))
    p, moved = (; rng=random_stream(3, 2), scale=1.5), (; rng=random_stream(3, 4), scale=1.5)
    once = 4 + 4 * drawn(2)
    # The second draw is the one after the first, and the stream comes back at 4. Up to 0.1.95 all but the first were
    # refused, or built with a stream that came back at 2, so that the caller drew the same numbers again.
    @testset "$name" for (name, state, inputs, expected) in (
            ("by its name", UpdateSyntax.drawn_inside, (; y=4.0, p), (4 + drawn(2) + drawn(3), moved)),
            ("through an argument", UpdateSyntax.given_inside, (; y=4.0, p), (4 + drawn(2) + drawn(3), moved)),
            ("below the whole state", UpdateSyntax.given_below, (; y=4.0, p), (once + once * drawn(3), moved)),
            ("below a held state", UpdateSyntax.given_in_state, (; y=4.0, p, x=2.0), (once + once * drawn(3), moved, 2.0)),
            ("as a default", UpdateSyntax.given_default, (; y=4.0, rng=random_stream(3, 2)),
                (4 + drawn(2) + drawn(3), random_stream(3, 4))))
        s = compile_state_transition(state, :pull!, inputs; outputs=keys(inputs))
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
end

@testset "a write into an argument that was told as a value, and that nothing reads, is refused where the method is built" begin
    build(name) = compile_state_transition(UpdateSyntax.told_parts, name, (; a=1.0, xs=[1.0, 2.0], ys=[3.0, 4.0]);
        outputs=(:a, :xs))
    words(name) = try
        build(name)
        ""
    catch err
        sprint(showerror, err)
    end
    @testset "$name" for (name, update, argument, statement, instead) in (
            (:marks!, "mark!", "v", "v[1] = 10a", "s.v[...] = ..."),
            (:sums_up!, "sum_up!", "v", "v[i] += v[i - 1]", "s.v[...] = ..."),
            (:copies!, "onto!", "to", "copy!(to, from)", "copy!(s.to, ...)"),
            (:marks_free!, "mark_free!", "v", "v[1] = 10by", "s.v[...] = ..."),
            (:marks_either!, "mark!", "v", "v[1] = 10a", "s.v[...] = ..."))
        text = words(name)
        @test first(split(text, '\n')) == "ArgumentError: `$update` writes into `$argument`, an argument that is a plain value " *
            "in this call, in `$statement`, and nothing else in it reads `$argument` after that"
        @test occursin("update_syntax.jl:", text)
        @test occursin("Return the value and let the caller take it, as in `$argument = $update(...)`; or have the update " *
            "handed the state that holds the value, and write through a dot, as in `$instead`.", text)
    end
    # The first of the two statements that are lost is the one that is said.
    @test startswith(words(:starts_anew!), "ArgumentError: `start_anew!` assigns `v`, the name of one of its arguments, in " *
        "`v = zero(v)`, and nothing else in it reads `v` after that")
    # Built: the update reads what it wrote, or returns it; it is handed the state whole; or the argument is a
    # record, onto which the same text copies that is refused for a value.
    @testset "$name" for (name, expected) in ((:marks_and_sums!, (12.0, [1.0, 2.0])), (:takes_marked!, (1.0, [10.0, 2.0])),
            (:takes_copied!, (1.0, [3.0, 4.0])), (:marks_handed!, (1.0, [10.0, 2.0])),
            (:copies_a_record!, (7.0, [1.0, 2.0])), (:adds_either!, (4.0, [1.0, 2.0])), (:adds_the_last!, (8.0, [1.0, 2.0])),
            (:takes_marked_copy!, (1.0, [10.0, 2.0])))
        s = build(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
end
