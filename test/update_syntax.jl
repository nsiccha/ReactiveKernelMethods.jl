# Ordinary Julia in updates, and records in states. Every case states its
# expected value, and runs on the interpreter, as native Julia and under JAX.
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernels

module UpdateSyntax
using ReactiveKernelMethods: @kernel, shifted_sums, diagonal_scale, position_scale, random_stream, _joined_state, _own_value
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
            setindex!(lent(x), 0.0, 1)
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
    part_in_an_unknown_call!() = begin
        y = defined_nowhere(mul!(parts[place.at], A, randn(rng, length(y))))
    end
    draw_in_a_computed_call!() = begin
        y = (v -> v .* parts[1])(sort!(randn(rng, length(y))))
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
# An equation reads every name in it as a value of the run, so a type is named in a function that it calls.
nearest_whole(x) = round(Int, x)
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
    # The forms that the refusal of the sum above advises: a number as it is written, and the zero of a number.
    from_double!() = begin
        total = sum(v[k] for k in eachindex(v); init=0.0)
    end
    from_single!() = begin
        total = sum(v[k] for k in eachindex(v); init=0.0f0)
    end
    from_number!() = begin
        total = sum(v[k] for k in eachindex(v); init=zero(total))
    end
    # The name of a type is no value of the run.
    from_type!() = begin
        total = sum(v[k] * k for k in eachindex(v); init=zero(Float64))
    end
    # A function that the equation calls can name it.
    add_rounded!() = begin
        total = total + nearest_whole(v[2])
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
# A transposed vector times a vector is a number: beside a number, through a matrix, and for a branch on its
# type, which the build decides. `scale` is a number, and so is `total`.
@kernel weighed_by_transpose(x, y, A, scale) = begin
    weigh!() = begin
        total = zero(scale)
        inner = transpose(x) * y
        if inner isa Number
            total = total + scale * inner
        else
            total = total - 1000
        end
        through = adjoint(x) * (A * y) + scale
        total = total + through
    end
end
# The same product by `dot`.
@kernel weighed_by_dot(x, y, scale) = begin
    weigh!() = begin
        inner = dot(x, y)
        total = scale * inner
    end
end
# A kernel that names a transposed vector and goes on with it as Julia's own, in the text that calls it. Beside it
# `x'`, and a product of three factors.
ReactiveKernels.@kernel weight_by_row(x, y) = begin
    r = 2 * transpose(x)
    weight = r * y
end
@kernel weighed_by_row(x, y, A, scale) = begin
    weigh!() = begin
        inner = weight_by_row(x, y)
        through = x' * A * y
        total = scale * inner + through
    end
end
# An input that is a transposed vector.
@kernel turns_given(r, A) = begin
    turn!() = begin
        turned = 2 .* (r * A)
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
# An array that a function gives under one name, held by an equation of the state and taken in an update. A call with one
# result gives it as it is, so nothing may read the first entry of a tuple there.
@kernel twofold(x) = begin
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
# Two results that an equation takes by their place.
@kernel results_by_place(x, rate, y) = begin
    height, incline = curve(x, rate)
    read!() = begin
        y = height + 2 * incline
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
# The `part` of this update is a number, and that of the state that calls it an array.
@kernel bump_half!(t, x) = begin
    part = x / 2
    t.total += part
end
@kernel named_as_a_local(part, x) = begin
    whole = tally()
    raise!() = begin
        bump_half!(whole, x)
        x += sum(part)
    end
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

# ---- names that the lowering gives too -----------------------------------
# The lowering calls what `total` returns `result`, and the call inside the expression of `apart!` `value`. Neither
# text names the state's inputs of these names, which are arrays, while the two values are numbers.
@kernel lowering_names(result, value, v, x) = begin
    total(u) = sum(u)
    apart!() = begin
        x = 2 * total(v) + 1
    end
    both!() = begin
        apart!()
        x += sum(result) + sum(value)
    end
    # `opaque` gives an array, for which the build cannot find a layout. Nothing else gives one to `result` in
    # `picked` and to `value` in the methods that call it: an expression reads the array or a copy of it.
    picked(u) = opaque(u)
    unseen!() = begin
        x = sum(picked(v))
    end
    # The value decides here how `v` is read: by one index or by an array of them.
    at_picked!() = begin
        part = v[picked(v)]
        x = sum(part)
    end
    # The same with a name of its own for the value, under which a hint can give its example.
    drawing(u) = begin
        drawn = opaque(u)
        return drawn
    end
    at_drawn!() = begin
        part = v[drawing(v)]
        x = sum(part)
    end
end
# `at` is a value of this update, and the state has an input of that name. The last line says that it is an array.
@kernel pick_late!(t, v) = begin
    at = opaque(v)
    part = v[at]
    t.x = sum(part)
    t.rows = at
end
@kernel late_rows(at, rows, v, x) = begin
    go!() = begin
        pick_late!(__self__, v)
    end
end
# The same, handed to an update that only reads it: no line is read by the example of the input `at`.
@kernel add_told!(t, a) = begin
    t.x = sum(a)
end
@kernel hand_late!(t, v) = begin
    at = opaque(v)
    add_told!(t, at)
    t.rows = at
end
@kernel late_told(at, rows, v, x) = begin
    go!() = begin
        hand_late!(__self__, v)
    end
end
# Here the copy says what `at` is: it is like `rows`. `copy!` asks whether its two sides are named tuples with the same
# fields, and an input that has nothing to do with the value but the name does not answer that.
@kernel copy_late!(t, v) = begin
    at = opaque(v)
    copy!(t.rows, at)
end
@kernel late_copies(at, rows, v) = begin
    go!() = begin
        copy_late!(__self__, v)
    end
end

# `noise` is a value of these updates, and the state has an input of that name. Its second assignment reads it, at once
# or through a value between, so that line cannot say what the first one gives.
@kernel scaled_draw!(t, v) = begin
    noise = opaque(v)
    noise = 2 .* noise
    t.x = sum(noise)
end
@kernel shared_draw!(t, v) = begin
    noise = opaque(v)
    total = sum(noise)
    noise = noise ./ total
    t.x = sum(noise) + total
end
@kernel redrawn(noise, v, x) = begin
    scaled!() = begin
        scaled_draw!(__self__, v)
    end
    shared!() = begin
        shared_draw!(__self__, v)
    end
end

# The same without an input that has such a name.
@kernel unnamed_picks(v, x) = begin
    picked(u) = opaque(u)
    unseen!() = begin
        x = sum(picked(v))
    end
end

# ---- an update that a holder gives to a state it holds ---------------------
# A walk offers every point it reaches to `observe!`, an update among its
# inputs. A holder gives it one of its own updates where it holds the walk,
# and that update runs on the holder's fields. A walk that is given none
# calls nothing.
@kernel walk(x, n; step, observe! = nothing) = begin
    advance!() = begin
        x += step
        n += 1
        observe!(x, n)
    end
    go!(count) = begin
        for _ in 1:count
            advance!()
        end
    end
end
# A state between the two hands on the update it was given, and calls it too.
@kernel relay(x, n; step, observe! = nothing) = begin
    inner = walk(x, n; step, observe!)
    twice!() = begin
        go!(inner, 2)
        observe!(x, 0)
    end
end
# This walk asks its holder whether a point counts. The update is required.
@kernel choosy_walk(x, n; step, keep!) = begin
    kept = tally()
    advance!() = begin
        x += step
        wanted = keep!(kept; position=x)
        if wanted
            n += 1
        end
    end
end
# This walk puts what it offers under one name, and an observer reads the
# fields it needs.
@kernel marked_walk(x, n; step, observe! = nothing) = begin
    half = x / 2
    mark = (; position = x, index = n, half)
    advance!() = begin
        x += step
        n += 1
        observe!(mark)
    end
end
# A free update, bound as the update of a state that is compiled alone.
@kernel add_position!(t; position) = begin
    t.total += position
    return position > 1
end
@kernel watched(x, n, total, seen, last; step, limit) = begin
    path = walk(x, n; step, observe! = see!)
    relayed = relay(x, n; step, observe! = see!)
    quiet = walk(x, n; step)
    choosy = choosy_walk(x, n; step, keep! = above!)
    marked = marked_walk(x, n; step, observe! = note!)
    see!(position, index) = begin
        if position > limit
            total += position
            seen += 1
        end
        last = index
    end
    # The walk passes the tally it holds; the update adds to it and answers.
    above!(t; position) = begin
        t.total += position
        seen += 1
        return position > limit
    end
    run!(count) = begin
        go!(path, count)
    end
    run_relayed!() = begin
        twice!(relayed)
    end
    run_quiet!(count) = begin
        go!(quiet, count)
    end
    run_choosy!() = begin
        advance!(choosy)
        advance!(choosy)
    end
    note!(mark) = begin
        total += mark.half
        last = mark.index
    end
    run_marked!() = begin
        advance!(marked)
        advance!(marked)
    end
    # The holder reads the walk's record too.
    read_marked!() = begin
        advance!(marked)
        total = marked.mark.half + marked.half
    end
end
# A state whose updates make records of their own and change them, as the two
# ends of a path. Its holder reads them and returns them.
@kernel ends(x, v) = begin
    seed!() = begin
        left = (; x, v)
        right = copy(left)
    end
    grow!() = begin
        right = (; x=right.x + right.v, right.v)
        grown += 1
    end
end
@kernel spanned(x, v) = begin
    path = ends(x, v)
    run!() = begin
        seed!(path)
        grow!(path)
        grow!(path)
        width = path.right.x - path.left.x
    end
    # The path is handed on, and its record is read where it has been made.
    run_handed!() = begin
        seed_and_grow!(path)
    end
    seed_and_grow!(p) = begin
        seed!(p)
        grow!(p)
        width = p.right.x - p.left.x
    end
end
# Two states of one text, which both make a record under the same name before one of them is handed on.
@kernel end_of(x) = begin
    seed!() = begin
        left = (; x)
    end
    grow!() = begin
        left = (; x=left.x + 1)
        x = left.x
    end
end
@kernel held_twice(x) = begin
    one = end_of(x)
    two = end_of(x)
    grow_it!(p) = begin
        grow!(p)
    end
    run!() = begin
        seed!(one)
        x = x + 10
        seed!(two)
        grow_it!(one)
        grow_it!(two)
    end
    # The second one, handed on before it has made its record.
    run_second!() = begin
        seed!(one)
        x = x + 10
        seed_and_grow!(two)
    end
    seed_and_grow!(p) = begin
        seed!(p)
        grow!(p)
        reached = p.left.x
    end
end
# A named tuple of the holder's that only the held state writes.
@kernel shifted_mean(a) = begin
    push_mean!() = begin
        a.mu += 1.0
    end
end
@kernel holds_shifted_mean(stats) = begin
    held = shifted_mean(stats)
    go!() = begin
        push_mean!(held)
    end
end
# A state that is held keeps its bank in the storage of its holder's transition.
@kernel holds_bank(a, x, v, depth, heights) = begin
    held = banked(a, x, v, depth, heights)
    run!() = begin
        field!(held)
        root = held.root_value
    end
end
# A state that holds `moments` carries its named tuple under the holder's name.
@kernel summarized(x) = begin
    stats = moments(; x)
    spread = stats.sd
    take!() = begin
        push!(stats)
        center = stats.a.mu
    end
end
# Three states that are one text: the driver calls the counter's update by
# name, and the counter calls an update that it takes as an input.
@kernel counter(x; observe! = nothing) = begin
    bump!() = begin
        n += 1
        sum += x
        observe!(n)
    end
end
@kernel driver(x, rounds) = begin
    go!() = begin
        for _ in 1:rounds
            bump!()
        end
        done += 1
    end
end
@kernel last_seen() = begin
    observe!(index) = begin
        last = index
    end
end
const counting = _joined_state(counter, driver)
# Joined with a state that defines the update, the counter calls that one.
const counting_seen = _joined_state(counter, driver, last_seen)
# A state whose update is required, and a state that defines it. Compiled
# together they are one text, as the joined states are.
@kernel asks(x; told!) = begin
    step!() = begin
        x += 1
        told!(x)
    end
end
@kernel hears() = begin
    told!(value) = begin
        heard = value
    end
end
@kernel holds_counting(x, last; rounds) = begin
    count = counting(x; rounds, observe! = see!)
    see!(index) = begin
        last = 10 * index
    end
    run!() = begin
        go!(count)
        mean = count.sum / count.n
    end
end
# A holder gives the walk it holds a free update: one that no state defines, written before the holder. It is the
# second form that the refusal of a name without an update advises (`unknown_observer`, below).
@kernel free_observer(x, n; step) = begin
    choosy = choosy_walk(x, n; step, keep! = add_position!)
    run!() = begin
        advance!(choosy)
        advance!(choosy)
    end
end
@kernel unobserved(x, n; step) = begin
    path = choosy_walk(x, n; step)
    run!() = begin
        advance!(path)
    end
end
@kernel observed_by_value(x, n; step) = begin
    path = choosy_walk(x, n; step, keep! = x)
    run!() = begin
        advance!(path)
    end
end
# A holder that repeats the default of the walk's header, and one that gives `nothing` where an update is required.
@kernel observed_by_nothing(x, n; step) = begin
    path = walk(x, n; step, observe! = nothing)
    run!() = begin
        advance!(path)
    end
end
@kernel required_by_nothing(x, n; step) = begin
    path = choosy_walk(x, n; step, keep! = nothing)
    run!() = begin
        advance!(path)
    end
end
@kernel update_for_value(x, n; step) = begin
    path = walk(run!, n; step)
    run!() = begin
        advance!(path)
    end
end
@kernel unknown_observer(x, n; step) = begin
    path = walk(x, n; step, observe! = nowhere!)
    run!() = begin
        advance!(path)
    end
end
# The observer steps the walk that calls it.
@kernel observer_recurses(x, n; step) = begin
    path = walk(x, n; step, observe! = again!)
    again!(position, index) = begin
        advance!(path)
    end
    run!() = begin
        advance!(path)
    end
end
# This state takes a value from an update among its inputs, which can be left out.
@kernel takes_measure(x, y; measure! = nothing) = begin
    take!() = begin
        y = measure!(x)
    end
end
# A free update that answers.
@kernel half_of!(position) = begin
    return position / 2
end
# Held, and given the free update.
@kernel gives_free_update(x, y) = begin
    inner = takes_measure(x, y; measure! = half_of!)
    run!() = begin
        take!(inner)
    end
end
# Held, and given none.
@kernel gives_no_update(x, y) = begin
    inner = takes_measure(x, y)
    run!() = begin
        take!(inner)
    end
end
# Held, and given what the holder was given itself, under a name of the holder's.
@kernel hands_update_on(x, y; ask! = nothing) = begin
    inner = takes_measure(x, y; measure! = ask!)
    run!() = begin
        take!(inner)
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

# ---- the scale rule, held on the spreads of two sums ------------------------
@kernel scale_window(n, scales, position, gradient) = begin
    q = shifted_sums(; count=n)
    g = shifted_sums(; count=n)
    fit = diagonal_scale(q.sd, g.sd, scales)
    alone = position_scale(q.sd, scales)
    center = q.mean
    # One point of the window.
    see!() = begin
        if n == 0
            start!(q, position)
            start!(g, gradient)
        end
        add!(q, position)
        add!(g, gradient)
        n += 1
    end
    # The end of the window.
    refit!() = begin
        skipped = fit.skipped
        scales = fit.scale
        empty!(q)
        empty!(g)
        n = 0
        return skipped
    end
    refit_positions!() = begin
        skipped = alone.skipped
        scales = alone.scale
        return skipped
    end
end
# Sums that are not told how many values they hold.
@kernel uncounted_sums(x) = begin
    sums = shifted_sums()
    take!() = begin
        add!(sums, x)
    end
end

# A vector that a branch writes one entry at a time, with a number of another type than its entries: under a name,
# and as the statement writes it.
@kernel stored_weights(weights, slot, picked, unit) = begin
    named!() = begin
        if picked
            weights[slot] = unit
        end
    end
    literal!() = begin
        if picked
            weights[slot] = 1
        end
    end
end

# ---- arrays stored outside their branches --------------------------------
# A ring of rows and a matrix of columns, each written where the rule says so.
@kernel stored(rows, draws, slot, x, picked, n, count) = begin
    # One row. The slot moves on after the write.
    keep!() = begin
        if picked
            rows[slot] = x
            slot = 1 + mod(slot, count)
        end
    end
    # The row is read before it is written.
    add!() = begin
        if picked
            old = rows[slot]
            value = old .+ x
            rows[slot] = value
        end
    end
    # Two paths, with one write on each.
    either!() = begin
        if picked
            if slot > 1
                rows[slot] = x
            else
                value = 2 .* x
                rows[count] = value
            end
        end
    end
    # A column in every other pass of a loop.
    columns!() = begin
        for k in 1:n
            if isodd(k)
                column = k .* x
                draws[:, k] = column
            end
        end
    end
    # After an early exit, and after a pass that is skipped.
    leave!() = begin
        picked || return
        rows[slot] = x
    end
    skip!() = begin
        for k in 1:n
            k == slot && continue
            column = k .* x
            draws[:, k] = column
        end
    end
    # Refused when stored outside: two writes on one path, a read between the
    # write and the store, a loop inside the branch, and another assignment.
    twice!() = begin
        if picked
            rows[slot] = x
            rows[count] = x
        end
    end
    read_after!() = begin
        if picked
            rows[slot] = x
            x = rows[count]
        end
    end
    loop_inside!() = begin
        if picked
            for k in 1:n
                rows[k] = x
            end
        end
    end
    whole!() = begin
        if picked
            rows[slot] = x
        else
            rows = zero(rows)
        end
    end
    # Refused too: a row on one path and a column on the other, and a condition and a loop count that are
    # computed from the array after the write.
    two_axes!() = begin
        if picked
            row = draws[slot, :]
            draws[slot, :] = row
        else
            draws[:, slot] = x
        end
    end
    condition_after!() = begin
        if picked
            rows[slot] = x
            if rows[1, 1] > 0
                slot = 1
            end
        end
    end
    count_after!() = begin
        if picked
            rows[slot] = x
            for k in 1:nearest_whole(rows[1, 1])
                slot = k
            end
        end
    end
end
# A function under a name that ends in `!`, given to a phase point: a function of the module, by position
# and by keyword, and one of `bindings`. An update of the state is no function.
@kernel measured_point(measure, q) = begin
    value = measure(q)
end
double_it!(q) = 2q
@kernel measures(x) = begin
    first_point = measured_point(double_it!, x)
    second_point = measured_point(; q=x, measure=double_it!)
    third_point = measured_point(triple_it!, x)
    look!() = begin
        seen = first_point.value + second_point.value + third_point.value
    end
end
# A record of names with a dotted entry, the form that the refusal of an entry which is no name shows: the field of
# a phase point under a name of the record's own, beside a quantity under its name.
@kernel measured_leaf(x) = begin
    point = measured_point(double_it!, x)
    leaf = (; doubled = point.value, x)
    look!() = begin
        seen = leaf.doubled + leaf.x
    end
end
@kernel measures_by_update(x) = begin
    by_update = measured_point(look!, x)
    look!() = begin
        seen = by_update.value
    end
end

# ---- operators that end in an exclamation mark ----------------------------
@kernel negated(flags, done) = begin
    turn!() = begin
        flags = .!flags
        done = !done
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
    # Under one name: each number is read by its name, and the update writes no field of the state but `scale`.
    widen_under_a_name!() = begin
        r = widened((; low=low, high=high), scale)
        scale = r.high - r.low
    end
    # Each name on the left has a shape from a line above. The build asks nothing of the named result, and the names
    # take the numbers by their place, as in Julia.
    widen_started!() = begin
        left = zero(scale)
        right = zero(scale)
        left, right = widened((; low=low, high=high), scale)
        scale = right - left
    end
    # The names on the left have their shape from lines below, which the build reads after it has asked for the
    # shape of the named result: from `kept`, whose own shape the build has in its second pass alone. The last two
    # lines read the names in arithmetic. A plain copy, `low = left`, gives `left` the shape of `low` in the first
    # pass, and the by-place line is then never asked, as in `widen_started!`.
    widen_shaped_below!() = begin
        left, right = widened((; low=low, high=high), scale)
        scale = right - left
        kept = widened((; low=low, high=high), scale)
        left = kept.low
        right = kept.high
        low = left + 0
        high = right + 0
    end
    # `left` has a shape and `right` has none.
    widen_one_started!() = begin
        left = zero(scale)
        left, right = widened((; low=low, high=high), scale)
        scale = right - left
    end
    # A `_` on the left has no name in the text.
    widen_dropped!() = begin
        left, _ = widened((; low=low, high=high), scale)
        scale = 2 * left
    end
    # Two lines take a named result by place. The names of the first have no shape from any line. Those of the
    # second have theirs from lines below, as in `widen_shaped_below!`.
    widen_twice!() = begin
        left, right = widened((; low=low, high=high), scale)
        scale = right - left
        lower, upper = widened((; low=low, high=high), scale)
        kept = widened((; low=low, high=high), scale)
        lower = kept.low
        upper = kept.high
        scale = upper - lower
    end
    given_gap!() = begin
        scale = given((; low=low, high=high), scale)
    end
    given_moved!() = begin
        scale = given((; low=low - 1, high=2high), scale)
    end
end
# The by-place line in methods without `!`. The names on its left are the method's own, and the build gives them
# names of its own; no line gives them a shape.
@kernel record_calls_own(low, high, scale) = begin
    spread() = begin
        left, right = widened((; low=low, high=high), scale)
        return right - left
    end
    spread_dropped() = begin
        left, _ = widened((; low=low, high=high), scale)
        return 2 * left
    end
    # The form that the stop of the two methods above names in this state: the values under one name, each read
    # by its name. The state has a `low` and a `high`, which the method reads and does not assign.
    spread_under_a_name() = begin
        r = widened((; low=low, high=high), scale)
        return r.high - r.low
    end
    by_place!() = begin
        scale = spread()
    end
    dropped!() = begin
        scale = spread_dropped()
    end
    under_a_name!() = begin
        scale = spread_under_a_name()
    end
end
# A result with an integer and a real number, taken by name in another order than the function has: each name has
# the shape of its own number, where its place would give `mean` that of the integer.
@traceable tallied(ends, k) = (; count=k + 2, mean=(ends.low + ends.high) / 2)
@kernel record_mixed(low, high, scale, steps) = begin
    tally!() = begin
        (; mean, count) = tallied((; low, high), steps)
        scale = 2 * mean
        steps = count + 1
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
# The fields are named like no quantity of the state, so the value tells how the text is read: up to 0.1.95 `low` and
# `high` were names that it assigns.
@kernel record_other_names(a, b, s) = begin
    width = gap_of((low=a, high=b), s)
    gap!() = begin
        s = gap_of((low=a, high=b), s)
    end
    take!() = begin
        s = width
    end
end
# The forms that the refusal of `a, = ...` names and that no other text of the tests has: a `_` beside the results of
# a method and beside a tuple that a Julia function returns, an array that is a part of the results under a name of
# its own, and an array that a line computes under a name.
@kernel entry_forms(k, half, scale, v, lead) = begin
    both_of() = begin
        twice = 2 * scale
        moved = v .+ scale
        return twice, moved
    end
    of_a_call!() = begin
        scale, _ = both_of()
    end
    of_a_tuple!() = begin
        half, _ = divrem(k, 2)
    end
    of_a_part!() = begin
        scale, r = both_of()
        lead = r[1]
    end
    of_an_array!() = begin
        r = v .+ scale
        lead = r[1]
    end
end
# The same forms in methods without `!`, where an author meets the refusal too. The names on the left are the
# method's own, and an update of the state takes the method's value. With them: values under names that are kept
# under one name and read by a name, and taken by name, the two forms that the stop of values taken by their place
# names in such a method.
@kernel entry_forms_own(k, half, scale, v, lead) = begin
    both_of() = begin
        twice = 2 * scale
        moved = v .+ scale
        return twice, moved
    end
    first_of_a_call() = begin
        a, _ = both_of()
        return a
    end
    first_of_a_tuple() = begin
        a, _ = divrem(k, 2)
        return a
    end
    first_of_a_part() = begin
        a, r = both_of()
        b = r[1]
        return b
    end
    first_of_an_array() = begin
        r = v .+ scale
        a = r[1]
        return a
    end
    low_of_named() = begin
        r = widened((; low=scale, high=scale), 1.0)
        a = r.low
        return a
    end
    width_by_name() = begin
        (; low, high) = widened((; low=scale, high=scale), 1.0)
        return high - low
    end
    of_a_call!() = begin
        scale = first_of_a_call()
    end
    of_a_tuple!() = begin
        half = first_of_a_tuple()
    end
    of_a_part!() = begin
        lead = first_of_a_part()
    end
    of_an_array!() = begin
        lead = first_of_an_array()
    end
    of_named!() = begin
        lead = low_of_named()
    end
    by_name!() = begin
        lead = width_by_name()
    end
end
# A named tuple of names among a state's equations puts those quantities under one name, with the `;` and
# without it: `ends.high` is the quantity `high`. Up to 0.1.96 both forms were refused.
@kernel named_ends(low, high) = begin
    ends = (; low, high)
    go!() = begin
        low = ends.high
    end
end
@kernel named_ends_plain(low, high) = begin
    ends = (low=low, high=high)
    go!() = begin
        low = ends.high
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
# A quantity can have the name of a function or of a type: `position`, `count`, `last` and `Real` are Base's, and `offsets`
# is this module's. It is read where it stands, as one with any other name. So is what an anonymous function reads that an argument
# runs, as `sum` does. `move!` writes every one of them. The methods stand here once, as above.
offsets(x) = x .+ 1
@traceable total_with(v, c) = sum(v) + c
const NAMED_AS_FUNCTIONS = quote
    move!() = begin
        position = position .+ 1
        offsets = 2 .* offsets
        Real = 3 .* Real
        count += 1
        n += 1
        last = 10n
        return 1.0
    end
    summed!() = begin
        x = sum(position) + move!()
    end
    entry!() = begin
        x = position[1] + move!()
    end
    scaled!() = begin
        x = 2count + move!()
    end
    by_name!() = begin
        x = total_with(position, move!())
    end
    of_module!() = begin
        x = sum(offsets) + move!()
    end
    of_type!() = begin
        x = sum(Real) + move!()
    end
    type_by_name!() = begin
        x = total_with(Real, move!())
    end
    # No equation and no input gives `last`: a method assigns it.
    assigned!() = begin
        last = 5.0
        x = 2last + move!()
    end
    in_keyword!() = begin
        x = combined(1.0, sum(position); more=move!())
    end
    add!(v=sum(position) + move!()) = begin
        x = v
    end
    in_default!() = add!()
    over_range!() = begin
        x = sum(y -> y * n, 1:3) + move!()
    end
    greatest!() = begin
        x = maximum(y -> y * n, 1:3) + move!()
    end
    least!() = begin
        x = minimum(y -> y * n, 1:3) + move!()
    end
    product!() = begin
        x = prod(y -> y * n, 1:3) + move!()
    end
    over_indices!() = begin
        x = sum(j -> position[j] * n, eachindex(position)) + move!()
    end
    over_axis!() = begin
        x = sum(j -> position[j] * n, axes(position, 1)) + move!()
    end
    # The function under a name that a quantity has not is the module's, and is handed on as it is.
    function_beside!() = begin
        x = sum(abs2, position) + move!()
    end
end
@eval @kernel named_as_functions(position, offsets, Real, count, n, x) = begin
    $(NAMED_AS_FUNCTIONS.args...)
end
@eval function julia_named_as_functions(method, position, offsets, Real, count, n, x)
    last = 0.0
    $(NAMED_AS_FUNCTIONS.args...)
    getfield((; summed!, entry!, scaled!, by_name!, of_module!, of_type!, type_by_name!, assigned!, in_keyword!, in_default!,
        over_range!, greatest!, least!, product!, over_indices!, over_axis!, function_beside!), method)()
    (x, position, count)
end
const NAMED_FACTOR = 3.0
# The head of the call reads `n`, a value of the method, and the build computes no function from a value.
@kernel computed_head(n, x) = begin
    move!() = begin
        n += 1
        return 1.0
    end
    go!() = begin
        x = (y -> y * n)(2.0) + move!()
    end
end
# Calls whose function is no plain name. The module has a value under each name that such a function is read from, and so
# has the state, or the update.
module CallHeads
using ReactiveKernelMethods: @kernel
const shelf = (; scale=(v; by=2) -> by .* v)
const given, later = shelf, shelf
const scales = (v -> v, v -> 2 .* v)
const rates = scales
const k = 1
@kernel heads(shelf, rates, k, x) = begin
    by_field!() = begin
        x = shelf.scale(x)
    end
    in_a_sum!() = begin
        x = x .+ 2 .* shelf.scale(x)
    end
    by_keyword!() = begin
        x = shelf.scale(x; by=1)
    end
    by_entries!() = begin
        x = shelf.scale.(x)
    end
    in_an_arm!() = begin
        x = sum(x) > 0 ? shelf.scale(x) : x
    end
    in_a_test!() = begin
        if sum(shelf.scale(x)) > 0
            x = 2 .* x
        end
    end
    scaled_by!(given) = begin
        x = given.scale(x)
    end
    of_an_argument!() = begin
        scaled_by!(shelf)
    end
    of_a_later_name!() = begin
        x = later.scale(x)
        later = 2 .* x
    end
    by_index!() = begin
        x = scales[k](x)
    end
    of_a_list!() = begin
        x = rates[1](x)
    end
    computed!() = begin
        x = (y -> k .* y)(x)
    end
end
# The held state calls a function of the module `Tools`. The holder has a value under that name, and the text of the held
# state does not take it.
module Tools
twice(v) = 2 * v
end
@kernel part(x) = begin
    y = Tools.twice(x)
end
@kernel holder(Tools, x) = begin
    mine = part(x)
    go!() = begin
        x = Tools * mine.y
    end
end
end
# Places of a statement that the build makes an equation of by itself. The module has a function under each name that a
# caller gives in `bindings`, and the one of `bindings` is meant.
module BoundPlaces
using ReactiveKernelMethods: @kernel
pick(i) = i
scale(v) = 2 * v
maker(c) = v -> c * v
const turned = (v -> v, v -> -v)
@kernel places(x, rows, a, k, heights, out) = begin
    entry!() = begin
        x[pick(k) + 1] = 5.0
    end
    added_entry!() = begin
        x[pick(k) + 1] += 5.0
    end
    column!() = begin
        rows[:, pick(k) + 1] = x
    end
    bank_value!() = begin
        kept = Vector{typeof(a)}(undef, heights)
        for i in 1:heights
            kept[i] = i + scale(a)
        end
        out = kept[heights]
    end
    bank_write!() = begin
        kept = Vector{typeof(a)}(undef, heights)
        for i in 1:heights
            kept[i] = i * a
        end
        kept[pick(k) + 1] = -a
        low = kept[2]
        high = kept[3]
        out = low + high
    end
    bank_read!() = begin
        kept = Vector{typeof(a)}(undef, heights)
        for i in 1:heights
            kept[i] = i * a
        end
        out = kept[pick(k) + 1]
    end
    made!() = begin
        out = maker(2.0)(a)
    end
    picked!() = begin
        out = turned[pick(1)](a)
    end
    made_entry!() = begin
        x[1] = 1 + maker(2.0)(a)
    end
    # Parentheses with nothing in them have no first part to ask.
    made_of_nothing!() = begin
        out = maker(())(a) + maker([])(a) + maker(;)(a)
    end
end
end
# An equation gives the name here.
@kernel equation_named_as_function(position, x) = begin
    first = 2 .* position
    move!() = begin
        position = position .+ 1
        return 1.0
    end
    go!() = begin
        x = sum(first) + move!()
    end
end
# The same in the header of a state, where a default can take `nothing` from one before it.
const HEADER = :(header_order(n, twice=2n, part=nothing; six=3twice, mine=part))
@eval @kernel $HEADER = begin
    add!() = begin
        n += isnothing(mine) ? six : 1.0
    end
end
@eval $(Expr(:call, :julia_header, HEADER.args[2:end]...)) = (n + (isnothing(mine) ? six : 1.0),)
# A default sees the arguments declared before it and no later one, as in Julia: a later one is what its name means
# outside the call, also where the call gives it. The methods stand once, for the state and for Julia. They are a state
# of their own, so that a text which is refused costs its own tests and not those of `argument_order`.
const SCOPE = quote
    # The default of `a` reads the `n` of the state, whether the call gives the argument `n` or leaves it out.
    weigh_outside!(a=2n; n=5.0) = begin
        x = a + 10n
    end
    # The same between two arguments after the `;`.
    weigh_later!(; a=2n, n=5.0) = begin
        x = a + 10n
    end
    # The same for a default that is a name alone.
    weigh_named!(a=n; n=5.0) = begin
        x = a + 10n
    end
    given_outside!() = weigh_outside!(; n=7.0)
    default_later!() = weigh_later!()
    given_later!() = weigh_later!(; n=7.0)
    default_named!() = weigh_named!()
    given_named!() = weigh_named!(; n=7.0)
end
@eval @kernel default_scope(n, x) = begin
    $(SCOPE.args...)
end
@eval function julia_default_scope(method, n, x)
    $(SCOPE.args...)
    getfield((; given_outside!, default_later!, given_later!, default_named!, given_named!), method)()
    (x, n)
end
# The same header where the state has no `k`: the name is nothing outside the call. Julia stops there with
# `UndefVarError`, whether the call gives `k` or leaves it out.
@kernel default_nowhere(n, x) = begin
    weigh_nowhere!(a=2k; k=5.0) = begin
        x = a + 10k
    end
    left_out!() = weigh_nowhere!()
    given!() = weigh_nowhere!(; k=7.0)
end
# The name that a default calls is no argument declared after it either. `round` in the default of `a` is Julia's
# function, whether the call gives the later argument `round` or leaves it out: the build keeps the name of a call as
# written, and asks its scope only for an update or a function of `bindings`. In the body `round` is the argument.
# A state of its own, so that a text which is refused costs its own tests.
const CALLED = quote
    weigh_called!(; a=round(n / 2), round=5.0) = begin
        x = a + 10round
    end
    default_called!() = weigh_called!()
    given_called!() = weigh_called!(; round=7.0)
end
@eval @kernel default_called(n, x) = begin
    $(CALLED.args...)
end
@eval function julia_default_called(method, n, x)
    $(CALLED.args...)
    getfield((; default_called!, given_called!), method)()
    (x, n)
end
# An update that a default calls is the state's update of that name, also where the call gives another one under that
# name for an argument declared after the default. In the body the name is the argument: `a` is what `step_one!`
# returns, and `b` what `step_ten!` returns after it.
const CALLED_STEP = quote
    step_one!() = begin
        n += 1
        return n
    end
    step_ten!() = begin
        n += 10
        return n
    end
    weigh_step!(; a=step_one!(), step_one!) = begin
        b = step_one!()
        x = a + 100b
    end
    given_step!() = weigh_step!(; step_one! = step_ten!)
end
@eval @kernel default_step(n, x) = begin
    $(CALLED_STEP.args...)
end
@eval function julia_default_step(n, x)
    $(CALLED_STEP.args...)
    given_step!()
    (x, n)
end
# An update that a default calls, declared after it, where the name is nothing outside the call: the state has no
# `step_missing!`, and the module has none. Julia stops there with `UndefVarError`, also where the call gives an update
# under that name. Up to 0.1.96 the call was built, and the default called the update that the call gives.
const CALLED_NOWHERE = quote
    add_one!() = begin
        n += 1
        return n
    end
    weigh_missing!(; a=step_missing!(), step_missing!) = begin
        x = a
    end
    given_missing!() = weigh_missing!(; step_missing! = add_one!)
end
@eval @kernel default_calls_nowhere(n, x) = begin
    $(CALLED_NOWHERE.args...)
end
@eval function julia_calls_nowhere(n, x)
    $(CALLED_NOWHERE.args...)
    given_missing!()
    (x, n)
end
# A free update whose body assigns the argument that a default before it names. The update has a name of its own for
# `n`, which is in its scope before the defaults are built. The default of `a` reads the `n` outside the call all the
# same: the state's here, and in Julia the `n` of the function around the definition.
const ASSIGNED = :(bump_later!(t, a=2n; n=5.0) = begin
    n += 1
    t.x = a + 10n
end)
@eval @kernel $ASSIGNED
@eval function julia_default_assigned(given, n, x)
    $ASSIGNED
    t = Ref(x)
    given ? bump_later!(t; n=7.0) : bump_later!(t)
    (t.x, n)
end
@kernel default_assigned(n, x) = begin
    left_out!() = bump_later!(__self__)
    given!() = bump_later!(__self__; n=7.0)
end
# A name beside a later step is read where Julia reads it, also at the three places that keep a name as a name:
# the call of an update, a named tuple and a `return` of several values. The methods stand once, for the state and
# for Julia. They are a state of their own, so that a text which is refused costs its own tests.
const BESIDE = quote
    # Adds one to `n` and returns ten times the new value.
    tick!() = begin
        n += 1
        return 10n
    end
    take!(a, b) = begin
        x = a
        y = b
    end
    take_named!(; a, k) = begin
        x = a
        y = k
    end
    take_after!(a; k) = begin
        x = a
        y = k
    end
    name_and_step!() = begin
        return n, tick!()
    end
    twice_and_step!() = begin
        return 2n, tick!()
    end
    # The call of an update: a name before a later argument with a step.
    step_after_name!() = take!(n, tick!())
    # After the `;`: a name before a later keyword with a step.
    step_after_keyword!() = take_named!(; a=n, k=tick!())
    # Before the `;` of a call with a keyword, a name that stands alone is read when the call is made.
    step_by_call!() = take_after!(n; k=tick!())
    # A named tuple.
    step_in_tuple!() = begin
        r = (; a=n, b=tick!())
        x = r.a
        y = r.b
    end
    # A `return` of several values, with a name and with a computed value before the step.
    step_returned!() = begin
        x, y = name_and_step!()
    end
    step_returned_computed!() = begin
        x, y = twice_and_step!()
    end
end
@eval @kernel beside_a_step(n, x, y) = begin
    $(BESIDE.args...)
end
@eval function julia_beside(method, n, x, y)
    $(BESIDE.args...)
    getfield((; step_after_name!, step_after_keyword!, step_by_call!, step_in_tuple!, step_returned!,
        step_returned_computed!), method)()
    (x, y, n)
end
# The same call with a field one dot deep before the `;`. On the Julia side the record is an object with that field.
mutable struct BesideRecord
    n::Float64
end
const BESIDE_FIELD = quote
    tick!() = begin
        m.n += 1
        return 10 * m.n
    end
    take_after!(a; k) = begin
        x = a
        y = k
    end
    step_by_call!() = take_after!(m.n; k=tick!())
end
@eval @kernel beside_a_field(m, x, y) = begin
    $(BESIDE_FIELD.args...)
end
@eval function julia_beside_field(m, x, y)
    $(BESIDE_FIELD.args...)
    step_by_call!()
    (x, y, m.n)
end
# A keyword written with a comma, in the call of an update that has something after the `;`. Julia reads a name that
# such a keyword is given where it gathers the keywords: after the arguments before the `;`, and before those after
# it. The methods stand once, for the state and for Julia, in a state of their own.
const GATHERED = quote
    # Adds one to `n` and returns ten times the new value.
    tick!() = begin
        n += 1
        return 10n
    end
    take_three!(b; a, k) = begin
        x = a
        y = b + k
    end
    # A step before the `;`: the name is read after it.
    comma_after_step!() = take_three!(a=n, tick!(); k=1.0)
    # A step on each side of the `;`: the name is read between the two.
    comma_between_steps!() = take_three!(a=n, tick!(); k=tick!())
    # A step after the `;` only: the name is read before it.
    comma_before_step!() = take_three!(a=n, 1.0; k=tick!())
    # Nothing after the `;`: the name is read when the call is made, after the step.
    comma_by_call!() = take_three!(a=n, tick!(), k=1.0)
    # A value that is computed is computed where it stands, before the step.
    comma_computed!() = take_three!(a=3n, tick!(); k=1.0)
end
@eval @kernel gathered_keyword(n, x, y) = begin
    $(GATHERED.args...)
end
@eval function julia_gathered(method, n, x, y)
    $(GATHERED.args...)
    getfield((; comma_after_step!, comma_between_steps!, comma_before_step!, comma_by_call!, comma_computed!), method)()
    (x, y, n)
end
# The same with a field one dot deep. On the Julia side the record is an object with that field.
const GATHERED_FIELD = quote
    tick!() = begin
        m.n += 1
        return 10 * m.n
    end
    take_three!(b; a, k) = begin
        x = a
        y = b + k
    end
    comma_after_step!() = take_three!(a=m.n, tick!(); k=1.0)
end
@eval @kernel gathered_field(m, x, y) = begin
    $(GATHERED_FIELD.args...)
end
@eval function julia_gathered_field(m, x, y)
    $(GATHERED_FIELD.args...)
    comma_after_step!()
    (x, y, m.n)
end
# A name before a step that writes into what the name holds, or that gives the name another value. Julia hands the call
# what the name held where it stands: a write into that array or record is seen through it, and another value of the name
# is not. The methods stand once, for the state and for Julia. `poke!` writes, `renew!` gives another value, and both
# return 1. `total_with` stands above.
@traceable total_three(v, a, b) = sum(v) + a + b
@traceable total_scaled(v, c; by) = by * (sum(v) + c)
const BESIDE_ARRAY = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    renew!() = begin
        w = 0 .* w
        return 1.0
    end
    renew_then_poke!() = begin
        w = 0 .* w
        w[1] = 5.0
        return 1.0
    end
    renew_then_call!() = begin
        w = 0 .* w
        c = poke!()
        return c
    end
    renew_if!() = begin
        if flag
            w = 0 .* w
        end
        return 1.0
    end
    read_total!(v, c) = begin
        x = sum(v) + c
    end
    with_poke!() = begin
        return w, poke!()
    end
    with_renew!() = begin
        return w, renew!()
    end
    in_place!() = begin
        x = total_with(w, poke!())
    end
    anew!() = begin
        x = total_with(w, renew!())
    end
    anew_then_in_place!() = begin
        x = total_with(w, renew_then_poke!())
    end
    anew_then_called!() = begin
        x = total_with(w, renew_then_call!())
    end
    anew_if!() = begin
        x = total_with(w, renew_if!())
    end
    two_steps!() = begin
        x = total_with(w, renew!() + poke!())
    end
    two_arguments!() = begin
        x = total_three(w, renew!(), poke!())
    end
    # What is computed from the array is computed where it stands.
    summed!() = begin
        x = total_with(sum(w), poke!())
    end
    copied!() = begin
        x = total_with(copy(w), poke!())
    end
    entry!() = begin
        x = total_with(w[1], poke!())
    end
    dotted!() = begin
        x = total_with(w .+ 1, poke!())
    end
    # With a keyword in the call, a name before the `;` is read when the call is made.
    keyword_in_place!() = begin
        x = total_scaled(w, poke!(); by=1.0)
    end
    keyword_anew!() = begin
        x = total_scaled(w, renew!(); by=1.0)
    end
    # The places that keep a name as a name: an argument of an update, a named tuple and a `return` of several values.
    handed_in_place!() = read_total!(w, poke!())
    handed_anew!() = read_total!(w, renew!())
    literal_in_place!() = begin
        r = (; a=w, b=poke!())
        x = sum(r.a) + r.b
    end
    literal_anew!() = begin
        r = (; a=w, b=renew!())
        x = sum(r.a) + r.b
    end
    returned_in_place!() = begin
        v, c = with_poke!()
        x = sum(v) + c
    end
    returned_anew!() = begin
        v, c = with_renew!()
        x = sum(v) + c
    end
end
@eval @kernel beside_array(w, x, flag) = begin
    $(BESIDE_ARRAY.args...)
end
@eval function julia_beside_array(update, w, x, flag)
    $(BESIDE_ARRAY.args...)
    (; in_place!, anew!, anew_then_in_place!, anew_then_called!, anew_if!, two_steps!, two_arguments!, summed!, copied!,
        entry!, dotted!, keyword_in_place!, keyword_anew!, handed_in_place!, handed_anew!, literal_in_place!,
        literal_anew!, returned_in_place!, returned_anew!)[update]()
    (x, w)
end
# A tuple of names holds what each of its names held. A state of its own, so that a refusal costs these two alone.
@traceable total_first(t, c) = sum(t[1]) + t[2] + c
const BESIDE_GROUP = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    renew!() = begin
        w = 0 .* w
        return 1.0
    end
    in_place!() = begin
        x = total_first((w, n), poke!())
    end
    anew!() = begin
        x = total_first((w, n), renew!())
    end
end
@eval @kernel beside_group(w, n, x) = begin
    $(BESIDE_GROUP.args...)
end
@eval function julia_beside_group(update, w, n, x)
    $(BESIDE_GROUP.args...)
    (; in_place!, anew!)[update]()
    (x, w)
end
# A number: every update has its own, so what a method does to the argument that it was given reaches no caller.
const BESIDE_NUMBER = quote
    renew!() = begin
        n = 7.0
        return 1.0
    end
    renew_if!() = begin
        if flag
            n = 7.0
        end
        return 1.0
    end
    bump!(v) = begin
        v = v + 10
        return v
    end
    add!(v, c) = begin
        v = v + c
        x = v
    end
    anew_if!() = begin
        x = total_with(n, renew_if!())
    end
    handed_anew_if!() = add!(n, renew_if!())
    own!() = begin
        x = total_three(n, bump!(n), renew!())
    end
end
@eval @kernel beside_number(n, x, flag) = begin
    $(BESIDE_NUMBER.args...)
end
@eval function julia_beside_number(update, n, x, flag)
    $(BESIDE_NUMBER.args...)
    (; anew_if!, handed_anew_if!, own!)[update]()
    (x, n)
end
# A record and its fields. `made(n, w, v)` is the text of a new record: a named tuple in a kernel text, and an object with
# these fields on the Julia side, where a method writes the fields of `m`.
mutable struct BesideFields
    n::Float64
    w::Vector{Float64}
    v::Vector{Float64}
end
beside_fields(made) = quote
    poke_w_renew_v!() = begin
        m.w[1] = 5.0
        m.v = 0 .* m.v
        return 1.0
    end
    poke_v!() = begin
        m.v[1] = 5.0
        return 1.0
    end
    renew_w!() = begin
        m.w = 0 .* m.w
        return 1.0
    end
    write_n!() = begin
        m.n = 5.0
        return 1.0
    end
    renew_m!() = begin
        m = $(made(5.0, :(0 .* m.w), :(m.v)))
        return 1.0
    end
    renew_m_if!() = begin
        if flag
            m = $(made(5.0, :(0 .* m.w), :(m.v)))
        end
        return 1.0
    end
    read_fields!(p, c) = begin
        x = sum(p.w) + p.n + c
    end
    put_field!(p, c) = begin
        x = p.n + c
        p.n = 20.0
    end
    field_in_place!() = begin
        x = total_with(m.w, poke_w_renew_v!())
    end
    field_anew!() = begin
        x = total_with(m.w, renew_w!())
    end
    other_field!() = begin
        x = total_with(m.w, poke_v!())
    end
    above_anew!() = begin
        x = total_with(m.w, renew_m!())
    end
    field_assigned!() = read_fields!(m, renew_w!())
    in_place!() = read_fields!(m, write_n!())
    anew!() = read_fields!(m, renew_m!())
    anew_if!() = read_fields!(m, renew_m_if!())
    in_place_and_put!() = put_field!(m, write_n!())
    anew_and_put!() = put_field!(m, renew_m!())
end
@eval @kernel beside_field(m, x, flag) = begin
    $(beside_fields((n, w, v) -> :((; n=$n, w=$w, v=$v))).args...)
end
@eval function julia_beside_fields(update, m, x, flag)
    $(beside_fields((n, w, v) -> :(BesideFields($n, $w, $v))).args...)
    (; field_in_place!, field_anew!, other_field!, above_anew!, field_assigned!, in_place!, anew!, anew_if!,
        in_place_and_put!, anew_and_put!)[update]()
    (x, m.n, m.w)
end
# A step whose text the state does not have: an update that is defined outside it. The build knows what the update can
# write, and refuses the call where that can change what the name holds.
const GIVEN_STEPS = (:(count_given!(p) = begin
    p.n += 1
    return 1.0
end), :(poke_given!(p) = begin
    p.w[1] = 5.0
    return 1.0
end), :(renew_given!(p) = begin
    p.w = p.w .+ 1
    return 1.0
end), :(settle_given!(p, c) = begin
    p.n = sum(p.w) + c
end))
for step in GIVEN_STEPS
    @eval @kernel $step
end
# `slope` is the name of an equation, `2 .* m.w`: on the Julia side it is the equation itself.
beside_given_text(slope) = quote
    read_fields!(p, c) = begin
        x = sum(p.w) + p.n + c
    end
    array!() = begin
        x = total_with(m.w, count_given!(m))
    end
    number!() = begin
        x = total_with(m.n, count_given!(m))
    end
    record!() = read_fields!(m, count_given!(q))
    # The call and its step are given the same record. Neither can give the name `m` of the caller another value, so the
    # call sees what the step wrote.
    same_record!() = read_fields!(m, count_given!(m))
    both_given!() = settle_given!(m, poke_given!(m))
    # What an equation computes from the record is computed where it stands.
    computed!() = begin
        x = total_with($slope, renew_given!(m))
    end
end
@eval @kernel beside_given(m, q, x) = begin
    slope = 2 .* m.w
    $(beside_given_text(:slope).args...)
end
@eval function julia_beside_given(update, m, q, x)
    $(GIVEN_STEPS...)
    $(beside_given_text(:(2 .* m.w)).args...)
    (; array!, number!, record!, same_record!, both_given!, computed!)[update]()
    (x, m.n, q.n)
end
# The same with a stream: the call draws after its step did.
@kernel noisy_given!(rng) = begin
    c = rand(rng)
    return c
end
@kernel beside_stream(rng, x) = begin
    take!(rng, c) = begin
        x = c + 10 * rand(rng)
    end
    step_then_draw!() = take!(rng, noisy_given!(rng))
end
# Names that the syntax pass has to follow to say what a step does to them. `made` is as above. `double` and `near` are
# the names of two equations, `2 * n` and `m`, and `under` is `__self__.w`: on the Julia side each of the three is what
# it stands for.
beside_names(made, double, near, under) = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    halve!() = begin
        @. w = w / 2
        return 1.0
    end
    add_one!() = begin
        @. w += 1
        return 1.0
    end
    renew_n!() = begin
        n = 7.0
        return 1.0
    end
    poke_m!() = begin
        m.w[1] = 5.0
        return 1.0
    end
    poke_near!() = begin
        $near.w[1] = 5.0
        return 1.0
    end
    renew_m!() = begin
        m = $(made(5.0, :(0 .* m.w), :(m.v)))
        return 1.0
    end
    # Its own `v` is another number than the caller's.
    bump!(v) = begin
        v = v + 10
        return v
    end
    # A field `w` of a named tuple, and a name that a `let` binds, are not the state's `w`.
    named_w!() = begin
        r = (w=1.0, b=2.0)
        w[1] = 5.0
        return r.b
    end
    let_w!() = begin
        c = zero(x)       # the build knows no shape for a `let`
        c = let w = 3.0
            w + 1.0
        end
        w[1] = 5.0
        return c
    end
    # The build takes the first arm, and `m` has no field `big`.
    poke_by_size!() = begin
        if length(w) == 2
            w[1] = 5.0
        else
            m.big[1] = 5.0
        end
        return 1.0
    end
    put_m!(p, r) = begin
        p.n = r.m
    end
    put_n!(p, c) = begin
        p.n = 20.0 * c
    end
    # `m` is this method's argument, and `renew_m!` gives the state's `m` another value.
    put_other!(m) = put_n!(m, renew_m!())
    own_copy!() = begin
        x = total_three($double, bump!($double), renew_n!())
    end
    halved!() = begin
        x = total_with(w, halve!())
    end
    one_more!() = begin
        x = total_with(w, add_one!())
    end
    under_self!() = begin
        x = total_with($under, poke!())
    end
    second_name!() = begin
        x = total_with($near.w, poke_m!())
    end
    by_second_name!() = begin
        x = total_with(m.w, poke_near!())
    end
    named_in_step!() = begin
        x = total_with(w, named_w!())
    end
    let_in_step!() = begin
        x = total_with(w, let_w!())
    end
    arm_not_built!() = begin
        x = total_with(q.w, poke_by_size!())
    end
    named_in_call!() = put_m!(m, (m=2.0, c=1.0))
    argument_of_that_name!() = put_other!(q)
end
@eval @kernel beside_by_name(w, n, m, q, x) = begin
    double = 2 * n
    near = m
    $(beside_names((n, w, v) -> :((; n=$n, w=$w, v=$v)), :double, :near, :(__self__.w)).args...)
end
@eval function julia_beside_named(update, w, n, m, q, x)
    $(beside_names((n, w, v) -> :(BesideFields($n, $w, $v)), :(2 * n), :m, :w).args...)
    (; own_copy!, halved!, one_more!, under_self!, second_name!, by_second_name!, named_in_step!, let_in_step!,
        arm_not_built!, named_in_call!, argument_of_that_name!)[update]()
    (x, m.n, q.n)
end
# Expressions that hand on the array itself, and no copy of it: one of two in a choice or in `ifelse`, an entry of a tuple
# beside a value, `vec`, `'` and a view, and the array that `identity`, `something`, `dropdims` and `selectdim` are given.
# Each has its own state, so that a refusal costs one text.
const BESIDE_HANDED = (; chosen=:(x = total_with(flag ? w : v, STEP)), entry=:(x = total_first((w, 2.0), STEP)),
    as_vector=:(x = total_with(vec(w), STEP)), turned=:(x = total_with(adjoint(w), STEP)), viewed=:(x = total_with(view(w, 1:1), STEP)),
    either=:(x = total_with(ifelse(flag, w, v), STEP)), itself=:(x = total_with(identity(w), STEP)),
    first_given=:(x = total_with(something(w, v), STEP)), slice=:(x = total_with(selectdim(w, 1, 1:1), STEP)),
    without_axis=:(x = total_with(dropdims(reshape(w, (1, 2)); dims=1), STEP)),
    either_by_update=:(read_total!(ifelse(flag, w, v), STEP)), either_in_tuple=quote
        r = (; a=ifelse(flag, w, v), b=STEP)
        x = sum(r.a) + r.b
    end)
beside_handed(text, step) = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    renew!() = begin
        w = 0 .* w
        return 1.0
    end
    read_total!(v, c) = begin
        x = sum(v) + c
    end
    go!() = begin
        $(with_step(text, step))
    end
end
# `oftype(v, w)` hands on `w` itself where `w` has the type of `v`. Before a step that gives `w` another array that is the
# old one.
const BESIDE_CONVERTED = :(x = total_with(oftype(v, w), STEP))
with_step(x, step) = x === :STEP ? step : x isa Expr ? Expr(x.head, (with_step(a, step) for a in x.args)...) : x
for (name, text) in pairs(BESIDE_HANDED), (ending, step) in (:in_place => :(poke!()), :anew => :(renew!()))
    @eval @kernel $(Symbol(name, :_, ending))(w, v, x, flag) = begin
        $(beside_handed(text, step).args...)
    end
    @eval function $(Symbol(:julia_, name, :_, ending))(w, v, x, flag)
        $(beside_handed(text, step).args...)
        go!()
        x
    end
end
@eval @kernel converted_anew(w, v, x, flag) = begin
    $(beside_handed(BESIDE_CONVERTED, :(renew!())).args...)
end
@eval function julia_converted_anew(w, v, x, flag)
    $(beside_handed(BESIDE_CONVERTED, :(renew!())).args...)
    go!()
    x
end
# A step that is an update handed in as an argument. The text of `call_it!` is read with the update that the call gives
# it. In `with_step!` the step is the method's own argument, which only the build knows.
const BESIDE_CALLED = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    renew!() = begin
        w = 0 .* w
        return 1.0
    end
    count_up!() = begin
        n += 1
        return 1.0
    end
    read_total!(v, c) = begin
        x = sum(v) + c
    end
    call_it!(f!) = begin
        c = f!()
        return c
    end
    call_named!(; f!) = begin
        c = f!()
        return c
    end
    with_step!(; f!) = begin
        x = total_with(w, f!())
    end
    in_place!() = begin
        x = total_with(w, call_it!(poke!))
    end
    anew!() = begin
        x = total_with(w, call_it!(renew!))
    end
    by_keyword!() = begin
        x = total_with(w, call_named!(; f! = poke!))
    end
    in_update!() = read_total!(w, call_it!(poke!))
    given_other!() = with_step!(; f! = count_up!)
    given_in_place!() = with_step!(; f! = poke!)
    given_anew!() = with_step!(; f! = renew!)
end
@eval @kernel beside_called(w, n, x) = begin
    $(BESIDE_CALLED.args...)
end
@eval function julia_beside_called(update, w, n, x)
    $(BESIDE_CALLED.args...)
    (; in_place!, anew!, by_keyword!, in_update!, given_other!)[update]()
    (x, w)
end
# An array that an update is given is a copy of its own, so `read_after!` does not see what the step writes into the
# caller's. In Julia it is the caller's array.
const BESIDE_COPY = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    read_total!(v, c) = begin
        x = sum(v) + c
    end
    read_after!(v) = read_total!(v, poke!())
    given_array!() = read_after!(w)
end
@eval @kernel beside_copy(w, x) = begin
    $(BESIDE_COPY.args...)
end
@eval function julia_beside_copy(w, x)
    $(BESIDE_COPY.args...)
    given_array!()
    x
end
# A state that another one holds, on the holder's `w`. The first holder has an update `poke!` too: `poke!(inner)` is the
# held state's.
@kernel beside_part(w) = begin
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    look!() = begin
        c = sum(w)
        return c
    end
    absorb!(c) = begin
        w = w .+ c
    end
end
@kernel beside_holder(w, x) = begin
    inner = beside_part(w)
    poke!(p) = begin
        c = 1.0
        return c
    end
    array_and_step!() = begin
        x = total_with(w, poke!(inner))
    end
end
@kernel beside_holder_alone(w, x) = begin
    inner = beside_part(w)
    look_first!() = absorb!(inner, look!(inner))
    poke_first!() = absorb!(inner, poke!(inner))
end
# What is refused where the method is built.
@kernel beside_refused(m, q, x, flag) = begin
    renew_m!() = begin
        m = (; n=5.0, w=0 .* m.w, v=m.v)
        return 1.0
    end
    renew_m_if!() = begin
        if flag
            m = (; n=5.0, w=0 .* m.w, v=m.v)
        end
        return 1.0
    end
    reset!(p) = begin
        p = (; n=0.0, w=0 .* p.w, v=p.v)
        return 1.0
    end
    read_fields!(p, c) = begin
        x = sum(p.w) + p.n + c
    end
    put_field!(p, c) = begin
        x = p.n + c
        p.n = 20.0
    end
    take_two!(p, a, b) = begin
        x = p.n + a + b
    end
    anew_if_and_put!() = put_field!(m, renew_m_if!())
    own!() = take_two!(m, reset!(m), renew_m!())
    given_array!() = begin
        x = total_with(m.w, poke_given!(m))
    end
    # The argument has the name of a function of Julia.
    poke_it!(last) = poke_given!(last)
    named_as_function!() = begin
        x = total_with(m.w, poke_it!(m))
    end
end
# A record before a later step, handed to an update that reads it and then writes it. Julia hands on the object itself:
# the update sees what the step wrote, and its write is the caller's.
const BESIDE_RECORD = quote
    tick!() = begin
        m.n += 1
        return 10 * m.n
    end
    put_n!(p, v) = begin
        x = p.n
        p.n = v
    end
    step_after_record!() = put_n!(m, tick!())
end
@eval @kernel beside_a_record(m, x) = begin
    $(BESIDE_RECORD.args...)
end
@eval function julia_beside_record(m, x)
    $(BESIDE_RECORD.args...)
    step_after_record!()
    (x, m.n)
end
# An update that is given a record and an array of it, and hands the record on before a later step. What is written
# through the record there is written to the caller's, and the array that the update was given is the one of before.
const BESIDE_THROUGH = quote
    two!() = begin
        x += 1
        return 2.0
    end
    scale_w!(p, c) = begin
        p.w = c .* p.w
        return c
    end
    total_after!(p, u) = begin
        scale_w!(p, two!())
        x = sum(u)
    end
    total_after_default!(p, u, c=scale_w!(p, two!())) = begin
        x = sum(u) + c
    end
    in_the_body!() = total_after!(m, m.w)
    in_a_default!() = total_after_default!(m, m.w)
end
@eval @kernel beside_through(m, x) = begin
    $(BESIDE_THROUGH.args...)
end
@eval function julia_beside_through(update, m, x)
    $(BESIDE_THROUGH.args...)
    (; in_the_body!, in_a_default!)[update]()
    (x, m.w)
end
# More of what a name before a later step stands for: an argument that has the name of a function, what a kernel of the
# module makes of the name, a step in an arm that the build takes or leaves, and a step in front of another one.
@traceable count_with(p, c) = p.n + c
@kernel sum_in(v) = begin
    total = sum(v)
end
@kernel twice_each(v) = begin
    doubled = 2 .* v
end
const BESIDE_MORE = quote
    look!() = begin
        c = 1.0
        return c
    end
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    renew!() = begin
        w = 0 .* w
        return 1.0
    end
    nudge!(p) = begin
        p.n += 1
        return 1.0
    end
    put_field!(p, c) = begin
        x = p.n + c
        p.n = 20.0
    end
    of_identity!(last) = begin
        x = count_with(identity(last), nudge!(last))
    end
    of_either!(last, other) = begin
        x = count_with(ifelse(flag, last, other), nudge!(last))
    end
    of_given!(last, other) = begin
        x = count_with(something(last, other), nudge!(last))
    end
    identity_of_it!() = of_identity!(m)
    either_of_them!() = of_either!(m, q)
    first_given!() = of_given!(m, q)
    number_first!() = begin
        x = total_with(sum_in(w), poke!())
    end
    array_first!() = begin
        x = total_with(twice_each(w), poke!())
    end
    put_beside_an_arm!() = put_field!(m, isnothing(part) ? (m = q; 1.0) : 2.0)
    read_beside_an_arm!(p) = begin
        x = count_with(p, isnothing(part) ? (m.n = 5.0) : 1.0)
    end
    read_it!() = read_beside_an_arm!(m)
    read_other!() = read_beside_an_arm!(q)
    held_before_two!() = begin
        x = total_first((w, look!()), renew!())
    end
    two_statements!() = begin
        a = look!()
        x = total_first((w, a), poke!())
    end
end
@eval @kernel beside_more(w, m, q, x, flag, part) = begin
    $(BESIDE_MORE.args...)
end
@eval function julia_beside_more(update, w, m, q, x, flag, part)
    sum_in(v) = sum(v)
    twice_each(v) = 2 .* v
    $(BESIDE_MORE.args...)
    (; identity_of_it!, either_of_them!, first_given!, number_first!, array_first!, put_beside_an_arm!, read_it!, read_other!,
        held_before_two!, two_statements!)[update]()
    (x, m.n, q.n)
end
# What a call returns can be what the call was given, and a later step of the line can write into that. The line is built
# where a text shows that the value is a new one: that of a method of the state, that of an update, and the equations of
# a kernel. Each line has a state of its own, so that a refusal costs one of them.
mutable struct BesideNumbers
    n::Float64
    k::Float64
end
@traceable handed_back(v) = v
@traceable twice_as_much(v) = 2 .* v
@traceable half_the_sum(v) = sum(v) / 2
@traceable both_numbers(p) = (p.n, p.k)
@traceable one_more(p) = (; n=p.n + 1, k=p.k)
@traceable summed_up(p) = (; total=p.n + p.k)
@traceable summed_beside(p) = (; total=p.n, w=p.w)
@traceable count_all(p, c) = p.total + c
@traceable given_to(f, v) = f(v)
@kernel same_array(v) = begin
    out = v
end
@kernel twice_inside(v) = begin
    made = twice_each(v)
    out = vec(made)
end
@kernel same_inside(v) = begin
    taken = same_array(v)
    out = vec(taken)
end
@kernel twice_outside!(v) = begin
    out = 2 .* v
    return out
end
@kernel same_outside!(v) = begin
    c = sum(v)
    return v
end
@kernel by_a_later_kernel!(v) = begin
    out = defined_later(v)
    return out
end
@kernel defined_later(v) = begin
    out = 2 .* v
end
# Nothing here defines `doubled`: `bindings` gives it.
@kernel doubled_outside!(v) = begin
    out = doubled(v)
    return out
end
# The text of the first shows that its value is a new one, and the second hands that on.
@kernel double_up!(v) = begin
    out = 2 .* v
    return out
end
@kernel by_an_update!(v) = begin
    out = double_up!(v)
    return out
end
const LENT_METHODS = quote
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    renew!() = begin
        w = 0 .* w
        return 1.0
    end
    nudge!(p) = begin
        p.n += 1
        return 1.0
    end
    same(p) = p
    through(p) = same(p)
    fresh(p) = 2 .* p
    moved(p) = (; n=p.n + 1, w=p.w)
    own_array() = w
    by_a_method!(p) = begin
        out = fresh(p)
        return out
    end
end
# The line, and `x` after it.
const LENT_BUILT = (;
    method_array=(:(x = total_with(fresh(w), poke!())), 7.0), method_record=(:(x = count_with(moved(m), nudge!(m))), 3.0),
    method_before_another_write=(:(x = total_with(own_array(), nudge!(m))), 4.0),
    method_before_a_new_value=(:(x = total_with(own_array(), renew!())), 4.0),
    kernel=(:(x = total_with(twice_each(w), poke!())), 7.0), kernel_inside=(:(x = total_with(twice_inside(w), poke!())), 7.0),
    update=(:(x = total_with(twice_outside!(w), poke!())), 7.0),
    update_later_kernel=(:(x = total_with(by_a_later_kernel!(w), poke!())), 7.0),
    update_of_an_update=(:(x = total_with(by_an_update!(w), poke!())), 7.0),
    update_of_a_method=(:(x = total_with(by_a_method!(w), poke!())), 7.0),
    dotted_line=(:(x = total_with((@. 2 * w), poke!())), 7.0), qualified=(:(x = total_with(Base.copy(w), poke!())), 4.0),
    places_of_a_view=(:(x = total_with(vec(w)[order], poke!())), 4.0),
    numbers=(:(x = total_first(both_numbers(r), nudge!(r))), 4.0), other_fields=(:(x = count_all(summed_up(r), nudge!(r))), 4.0),
    of_a_new_array=(:(x = total_with(same_array(2 .* w), poke!())), 7.0),
    copied=(:(x = total_with(copy(same_array(w)), poke!())), 4.0), copied_record=(:(x = count_with(copy(same(m)), nudge!(m))), 2.0),
    step_before=(:(c = poke!(); x = total_with(handed_back(w), c)), 8.0),
    step_before_record=(:(c = nudge!(m); x = count_with(same(m), c)), 3.0),
    arm_not_built=(:(x = total_with(isnothing(part) ? 2 .* w : handed_back(part), poke!())), 7.0),
    name_in_an_arm=(:(x = total_with(isnothing(part) ? w : 2 .* part, poke!())), 8.0),
    number_in_an_arm=(:(x = total_with(isnothing(part) ? 0.0 : half_the_sum(part), poke!())), 1.0),
    numbers_copied=(:(x = count_with(copy(handed_back(r)), nudge!(r))), 2.0),
    entry=(:(x = total_with((w, v)[1], poke!())), 8.0), other_entry=(:(x = total_with((; a=w, b=v).b, poke!())), 8.0),
    entry_before_a_new_value=(:(x = total_with((w, v)[1], renew!())), 4.0))
# The line, the call in it, the name whose value the call can return, and the step. `one_more(r)` is a new record in Julia,
# and the build has no text of the function.
const LENT_REFUSED = (;
    method_argument=(:(x = count_with(same(m), nudge!(m))), "same(m)", "m", "nudge!"),
    method_of_a_method=(:(x = count_with(through(m), nudge!(m))), "through(m)", "m", "nudge!"),
    method_array_argument=(:(x = total_with(same(w), poke!())), "same(w)", "w", "poke!"),
    method_quantity=(:(x = total_with(own_array(), poke!())), "own_array()", "w", "poke!"),
    kernel=(:(x = total_with(same_array(w), poke!())), "same_array(w)", "w", "poke!"),
    kernel_inside=(:(x = total_with(same_inside(w), poke!())), "same_inside(w)", "w", "poke!"),
    update=(:(x = total_with(same_outside!(w), poke!())), "same_outside!(w)", "w", "poke!"),
    function_argument=(:(x = count_with(handed_back(r), nudge!(r))), "handed_back(r)", "r", "nudge!"),
    function_new_record=(:(x = count_with(one_more(r), nudge!(r))), "one_more(r)", "r", "nudge!"))
# The same for calls whose result has no shape for the build, so that a copy of it would have none either.
const LENT_WITHOUT_SHAPE = (;
    argument=(:(x = total_with(handed_back(w), poke!())), "handed_back(w)", "w", "poke!"),
    new_array=(:(x = total_with(twice_as_much(w), poke!())), "twice_as_much(w)", "w", "poke!"),
    number=(:(x = total_with(half_the_sum(w), poke!())), "half_the_sum(w)", "w", "poke!"),
    of_base=(:(x = total_with(first((w, v)), poke!())), "first((w, v))", "w", "poke!"),
    of_a_record=(:(x = count_with(handed_back(m), nudge!(m))), "handed_back(m)", "m", "nudge!"),
    array_in_other_fields=(:(x = count_all(summed_beside(m), nudge!(m))), "summed_beside(m)", "m", "nudge!"),
    do_block=(:(x = total_with(given_to(w) do a
        a
    end, poke!())), "given_to((a->a), w)", "w", "poke!"),
    arm=(:(x = total_with(isnothing(part) ? handed_back(w) : 2 .* part, poke!())), "handed_back(w)", "w", "poke!"),
    # A function that the text writes out or gives a name can hand on what it reads itself, and a tuple with a name what is in it.
    function_in_place=(:(x = count_with((i -> r)(1), nudge!(r))), "((i->r))(1)", "r", "nudge!"),
    function_with_a_name=(:(x = total_with(let pick(i) = w; pick(1) end, poke!())),
        "let pick(i) = begin w end pick(1) end", "w", "poke!"),
    function_for_each=(:(x = total_with(let pick(i) = w; first(map(pick, 1:2)) end, poke!())),
        "let pick(i) = begin w end first(map(pick, 1:2)) end", "w", "poke!"),
    tuple_with_a_name=(:(x = total_with(let t = (w, v); first(collect(t)) end, poke!())),
        "let t = (w, v) first(collect(t)) end", "w", "poke!"))
# What `bindings` gives is called in place of what the module or Julia has under the name. The line, `bindings`, and what
# Julia gives.
const LENT_BOUND = (;
    another_name=(:(x = total_with(doubled(w), poke!())), (; doubled=twice_each), 7.0),
    name_of_julia=(:(x = total_with(cumsum(w), poke!())), (; cumsum=twice_each), 7.0),
    in_place_of_the_module=(:(x = total_with(same_array(w), poke!())), (; same_array=twice_each), 7.0),
    inside_an_update=(:(x = total_with(doubled_outside!(w), poke!())), (; doubled=twice_each), 7.0))
# The line, `bindings`, `hints`, the call, and what Julia gives.
const LENT_BOUND_REFUSED = (;
    in_place_of_the_module=(:(x = total_with(twice_each(w), poke!())), (; twice_each=same_array), (;), "twice_each(w)", 8.0),
    name_of_julia=(:(x = total_with(cumsum(w), poke!())), (; cumsum=same_array), (;), "cumsum(w)", 8.0),
    inside_an_update=(:(x = total_with(doubled_outside!(w), poke!())), (; doubled=same_array), (;), "doubled_outside!(w)", 4.0),
    with_a_hint=(:(x = total_with(mine(w), poke!())), (; mine=handed_back), (; mine=zeros(2)), "mine(w)", 8.0),
    with_a_hint_and_a_new_value=(:(x = total_with(mine(w), poke!())), (; mine=twice_as_much), (; mine=zeros(2)), "mine(w)", 7.0))
for (rows, before) in ((LENT_BUILT, :lent_), (LENT_REFUSED, :lent_refused_), (LENT_WITHOUT_SHAPE, :lent_without_shape_),
            (LENT_BOUND, :lent_bound_), (LENT_BOUND_REFUSED, :lent_bound_refused_)),
        (name, row) in pairs(rows)
    @eval @kernel $(Symbol(before, name))(w, v, m, r, part, x, order) = begin
        $(LENT_METHODS.args...)
        go!() = begin
            $(first(row))
        end
    end
    # In Julia a function of `bindings` is one that is defined around the line, in place of the module's.
    given = before in (:lent_bound_, :lent_bound_refused_) ? row[2] : (;)
    around = Dict{Symbol,Any}(:twice_each => :(2 .* v), :same_array => :v,
        (f => given[f] in (twice_each, twice_as_much) ? :(2 .* v) : :v for f in keys(given))...)
    @eval function $(Symbol(:julia_, before, name))(w, v, m, r, part, x, order)
        $(LENT_METHODS.args...)
        copy(p::BesideNumbers) = BesideNumbers(p.n, p.k)
        copy(p::BesideFields) = BesideFields(p.n, Base.copy(p.w), Base.copy(p.v))
        copy(p) = Base.copy(p)
        twice_inside(v) = 2 .* v
        twice_outside!(v) = 2 .* v
        same_inside(v) = v
        same_outside!(v) = Base.copy(v)       # an update takes an array as its own copy
        by_a_later_kernel!(v) = 2 .* v
        doubled_outside!(v) = doubled(Base.copy(v))
        by_an_update!(v) = 2 .* v
        $((:($f(v) = $value) for (f, value) in around)...)
        go!() = begin
            $(first(row))
        end
        go!()
        x
    end
end
@kernel counting_gate(n) = begin
    move!() = begin
        n += 1
        return n
    end
end
@kernel lent_state(n, x) = begin
    gate = counting_gate(n)
    go!() = begin
        x = count_with(handed_back(gate), move!(gate))
    end
end
# The update that `by_an_update!` calls is found by its first argument. On a state with an update of that name, that one runs.
@kernel keeping_gate(v) = begin
    double_up!() = begin
        return v
    end
    poke_gate!() = begin
        v[1] = 5.0
        return 1.0
    end
end
@kernel lent_by_name(w, x) = begin
    gate = keeping_gate(w)
    go!() = begin
        x = total_with(by_an_update!(gate), poke_gate!(gate))
    end
end
# A tuple that an equation of the state makes holds the array itself.
@kernel lent_in_a_tuple(w, v, x) = begin
    pair = (w, v)
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    go!() = begin
        x = total_with(first(collect(pair)), poke!())
    end
end
# Two draws of one line are two steps, and what each returns is a value of its own.
const TWO_DRAWS = quote
    take_three!(a, b, c) = begin
        x = sum(a) + 10 * sum(b) + 100 * c
    end
    summed!() = begin
        drawn = randn(rng, length(w)) .+ 10 .* randn(rng, length(w))
        x = sum(drawn)
    end
    handed!() = begin
        drawn = randn(rng, length(w))
        take_three!(drawn, randn(rng, length(w)), rand(rng))
    end
    beside_a_call!() = begin
        x = total_with(same_array(randn(rng, length(w))), rand(rng))
    end
end
@eval @kernel two_draws(rng, w, x, drawn) = begin
    $(TWO_DRAWS.args...)
end
@eval function julia_two_draws(update, rng, w, x, drawn)
    at = rng.counter
    step(n) = (at += n; at - n)
    randn(_, n) = ReactiveKernels.random_normals(rng.key, step(n), n)
    rand(_) = ReactiveKernels.random_uniform(rng.key, step(1))
    same_array(v) = v
    $(TWO_DRAWS.args...)
    (; summed!, handed!, beside_a_call!)[update]()
    x
end
# An array before a later step, handed to an update that writes into it. An array is handed to an update in a copy, so
# the write is not the caller's, with a step beside the name or without one.
@kernel beside_put(w, n) = begin
    tick!() = begin
        n += 1
        return 10n
    end
    put_first!(v, c) = begin
        v[1] = c
    end
    put!() = put_first!(w, n)
    step_then_put!() = put_first!(w, tick!())
end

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
    # A comparison of a fixed value is decided too. Only the middle arm is built: the input has no `dense`.
    compared!() = begin
        if family.scale == :identity
            a += sum(bucket.dense)
        elseif bucket.rounds > 2 && family.scale != :identity
            a += sum(bucket.loading)
        else
            a += sum(bucket.dense)
        end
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

# `===` and `!==`. Between two values that the build knows they are decided where the method is built, with Julia's
# meaning: `flag === 1` is false where `flag` is `true`, and `flag == 1` is true. `x === nothing` is `isnothing(x)`,
# with `nothing` on either side. A size is an `Int`: `length(x) === 2` is `length(x) == 2`, and no `0x02` is `===` to
# it. `family`, `flag` and `rounds` are names of `constants`, and keywords of the same text in plain Julia.
const IDENTICAL = quote
    symbol!() = begin
        if family === :normal
            a += 1
        else
            a += 10
        end
    end
    other_symbol!() = begin
        a = family !== :normal ? a + 1 : a + 10
    end
    bool_identical!() = begin
        a = flag === 1 ? a + 1 : a + 10
    end
    bool_equal!() = begin
        a = flag == 1 ? a + 1 : a + 10
    end
    integer!() = begin
        if rounds === 3
            a += 1
        else
            a += 10
        end
    end
    other_integer!() = begin
        a = rounds !== 3 ? a + 1 : a + 10
    end
    absent!() = begin
        if part === nothing
            a += 2
        else
            a += part
        end
    end
    present!() = begin
        a = part !== nothing ? a + part : a + 2
    end
    nothing_first!() = begin
        nothing === part || return
        a += 3
    end
    # An argument that the call leaves out, with the default `nothing`, and one that is given a quantity of the run.
    plus_shift(v, shift=nothing) = begin
        r = shift === nothing ? v + 2 : v + shift
        return r
    end
    left_out!() = begin
        a = plus_shift(b)
    end
    given!() = begin
        a = plus_shift(b, a)
    end
    size!() = begin
        if length(x) === 2
            a += x[1]
        end
        size(x, 1) !== 2 && return
        a += 10
    end
    other_integer_type!() = begin
        a = length(x) === 0x02 ? a + 100 : a + 1
    end
    # The answer as the value of a name. That decides no branch of the build.
    is_left_out(v, shift=nothing) = begin
        gone = shift === nothing
        r = gone ? v + 1 : v + 10
        return r
    end
    absent_named!() = begin
        gone = part === nothing
        a = gone ? a + 1 : a + 10
    end
    left_out_named!() = begin
        a = is_left_out(b)
    end
    given_named!() = begin
        a = is_left_out(b, a)
    end
end
@eval @kernel identical(a, b, x, part) = begin
    $(IDENTICAL.args...)
end
@eval function julia_identical(update, a, b, x, part; family, flag, rounds)
    $(IDENTICAL.args...)
    updates = (; symbol!, other_symbol!, bool_identical!, bool_equal!, integer!, other_integer!, absent!, present!,
        nothing_first!, left_out!, given!, size!, other_integer_type!, absent_named!, left_out_named!, given_named!)
    updates[update]()
    (a,)
end
# Two numbers of the run. The build decides nothing here, and the run compares the two by their bits, as Julia does:
# `-0.0 === 0.0` is false where `-0.0 == 0.0` is true, and `NaN === NaN` is true where `NaN == NaN` is false.
const SAME_BITS = quote
    same!() = begin
        x = u === v ? 1.0 : 2.0
    end
    differ!() = begin
        if u !== v
            x = 1.0
        else
            x = 2.0
        end
    end
    equal!() = begin
        x = u == v ? 1.0 : 2.0
    end
end
@eval @kernel same_bits(u, v, x) = begin
    $(SAME_BITS.args...)
end
@eval function julia_same_bits(update, u, v, x)
    $(SAME_BITS.args...)
    (; same!, differ!, equal!)[update]()
    (x,)
end
# Two arrays, and two records. Julia asks whether the two are one object. Every value is a copy in a kernel text, so
# that has no answer there: `u = w` gives `u` an array of its own, where in Julia `u === w` holds after it, and after
# `u = copy(w)` it does not. 0.1.96 gave the same answer to both. The four comparisons with `===` or `!==` are refused
# where the method is built, and the words advise the comparison of what the two hold, which the last three updates are.
# The two records share `n` alone, so the advice names it.
const SAME_OBJECT = quote
    arrays!() = begin
        x = w === v ? 1.0 : 2.0
    end
    copied!() = begin
        u = w
        if u !== w
            x = 1.0
        else
            x = 2.0
        end
    end
    copied_anew!() = begin
        u = copy(w)
        x = u === w ? 1.0 : 2.0
    end
    records!() = begin
        x = m === q ? 1.0 : 2.0
    end
    equal!() = begin
        x = w == v ? 1.0 : 2.0
    end
    copied_differs!() = begin
        u = w
        if u != w
            x = 1.0
        else
            x = 2.0
        end
    end
    fields_equal!() = begin
        x = m.n == q.n ? 1.0 : 2.0
    end
end
@eval @kernel same_object(w, v, m, q, x) = begin
    $(SAME_OBJECT.args...)
end
# On the Julia side a record is an object with that field (`BesideRecord`).
@eval function julia_same_object(update, w, v, m, q, x)
    $(SAME_OBJECT.args...)
    (; arrays!, copied!, copied_anew!, records!, equal!, copied_differs!, fields_equal!)[update]()
    (x,)
end

# `===` where a side is no plain name, where a step stands after it, and inside a function or a generator. A text whose
# two sides are numbers is built and has Julia's value. Beside each stands the same form with an array, which is refused.
# The syntax pass puts names of its own in the place of `raised(n)`, and of `n` in front of `tick!()`. The words of a
# refusal have the text as it is written here. Of `unsure` Julia's inference says nothing.
unsure(a) = Base.inferencebarrier(a)
const COMPARED = quote
    raised(a) = begin
        r = a + 1
        return r
    end
    doubled(a) = begin
        r = 2 .* a
        return r
    end
    tick!() = begin
        n += 1
        return n
    end
    renew!() = begin
        w = 2 .* w
        return w
    end
    same_twice!(a, b) = begin
        x = a === b ? 1.0 : 2.0
    end
    # Two numbers.
    of_method!() = begin
        x = raised(n) === u ? 1.0 : 2.0
    end
    before_step!() = begin
        x = n === tick!() ? 1.0 : 2.0
    end
    of_function!() = begin
        x = abs(v) === u ? 1.0 : 2.0
    end
    of_array!() = begin
        x = sum(w) === 3u ? 1.0 : 2.0
    end
    chosen!() = begin
        x = (flag ? u : v) === u ? 1.0 : 2.0
    end
    named_first!() = begin
        t = unsure(u)
        x = t === u ? 1.0 : 2.0
    end
    in_sum!() = begin
        x = sum(a -> a === u ? 1.0 : 0.0, w)
    end
    in_any!() = begin
        x = any(a -> a === u, w) ? 1.0 : 2.0
    end
    in_generator!() = begin
        x = sum(a for a in w if a !== u)
    end
    # Two numbers of which no example tells the build, and Julia's inference does.
    counted!() = begin
        x = count(a -> a > u, w) === 1 ? 1.0 : 2.0
    end
    summed!() = begin
        x = sum(w; init=0.0) === 3u ? 1.0 : 2.0
    end
    largest!() = begin
        x = maximum(a for a in w) === 2u ? 1.0 : 2.0
    end
    of_module!() = begin
        x = LinearAlgebra.tr(w * y') === 80.0 ? 1.0 : 2.0
    end
    part!() = begin
        x = findmax(w)[2] === 2 ? 1.0 : 2.0
    end
    product!() = begin
        x = w' * y === 80.0 ? 1.0 : 2.0
    end
    in_findfirst!() = begin
        x = findfirst(a -> a === 2u, w) === nothing ? 1.0 : 2.0
    end
    in_pairs!() = begin
        x = sum(p[1] === p[2] ? 1.0 : 0.0 for p in zip(w, y))
    end
    # One name on both sides, and `nothing` as a side of a value of the run.
    itself!() = begin
        x = w === w ? 1.0 : 2.0
    end
    never_nothing!() = begin
        flag = u === nothing
        x = flag ? 1.0 : 2.0
    end
    # An array on a side, or a side of which the build knows nothing.
    of_method_array!() = begin
        x = doubled(w) === y ? 1.0 : 2.0
    end
    before_step_array!() = begin
        x = w === renew!() ? 1.0 : 2.0
    end
    of_function_array!() = begin
        x = identity(w) === w ? 1.0 : 2.0
    end
    chosen_array!() = begin
        x = (flag ? w : y) === w ? 1.0 : 2.0
    end
    with_number!() = begin
        x = w === u ? 1.0 : 2.0
    end
    unknown!() = begin
        x = unsure(u) === u ? 1.0 : 2.0
    end
    in_sum_array!() = begin
        x = sum(a -> w === y ? 1.0 : 0.0, w)
    end
    in_any_array!() = begin
        x = any(a -> w === y, w) ? 1.0 : 2.0
    end
    in_generator_array!() = begin
        x = sum(a for a in w if w !== y)
    end
    adjoint_array!() = begin
        x = w' === y ? 1.0 : 2.0
    end
    # What a function or a generator goes over holds a number first and an array after it.
    in_tuple_array!() = begin
        t = w
        x = any(map((a, b) -> a === b, (u, w), (v, t))) ? 1.0 : 2.0
    end
    in_tuple_pairs_array!() = begin
        t = w
        x = sum(p[1] === p[2] ? 1.0 : 0.0 for p in zip((u, w), (v, t)))
    end
    handed_twice!() = begin
        same_twice!(w, w)
    end
end
@eval @kernel compared(n, u, v, w, y, flag, x) = begin
    $(COMPARED.args...)
end
@eval function julia_compared(update, n, u, v, w, y, flag, x)
    $(COMPARED.args...)
    (; of_method!, before_step!, of_function!, of_array!, chosen!, named_first!, in_sum!, in_any!, in_generator!, counted!,
        summed!, largest!, of_module!, part!, product!, in_findfirst!, in_pairs!, itself!, never_nothing!, of_method_array!,
        before_step_array!, of_function_array!, chosen_array!, with_number!, unknown!, in_sum_array!, in_any_array!,
        in_generator_array!, adjoint_array!, in_tuple_array!, in_tuple_pairs_array!, handed_twice!)[update]()
    x
end
# A side that is the result of a function of `bindings`, which the build calls in an equation of its own.
@kernel compared_bound(u, v, w, x) = begin
    number!() = begin
        x = 2.0
        if given(u) === v
            x = 1.0
        end
    end
    array!() = begin
        x = 2.0
        if given(w) === w
            x = 1.0
        end
    end
end
# An equation of a state that stands before the one which gives `late`: the build has no example of `late` there yet.
@kernel compared_late(u, x) = begin
    same = u === late
    late = 2u
    read!() = begin
        x = same ? 1.0 : 2.0
    end
end
@kernel compared_late_arrays(w, x) = begin
    same = w === late
    late = 2 .* w
    read!() = begin
        x = same ? 1.0 : 2.0
    end
end
# A free update is built twice: once from types alone, where the build knows nothing of a computed name, to find the
# fields that it reads, and once with examples.
@kernel two_sides(a, b, w) = begin
    total = a + b + sum(w)
end
@kernel compares_numbers!(z; limit) = begin
    t = abs(limit)
    z.a = z.b === t ? 1.0 : 2.0
end
@kernel compares_arrays!(z; limit) = begin
    t = limit .* z.w
    z.a = z.w === t ? 1.0 : 2.0
end
@kernel compares_no_object!(z; limit) = begin
    t = abs(limit)
    z.a = z.b == t ? 1.0 : 2.0
end
# A kernel without methods. A method that reads one of its equations gives that value storage of its own, so there an
# equation is asked as a line of the method is. One that the method does not read is no part of it. A side can be a
# constant of the module, and a function beside the comparison can take its argument with a type.
const AT_MOST = 4.0
const NUMBER_EQUATIONS = quote
    t = abs(v)
    same = t === u
    found = any(a -> a === u, w)
    limited = t === AT_MOST && any((a::Float64) -> a >= u, w)
    total = x + u + sum(w)
end
const ARRAY_EQUATIONS = quote
    a = vec(w)
    same = a === w
    total = x + sum(a)
end
@eval @kernel same_numbers(u, v, w, x) = $NUMBER_EQUATIONS
@eval @kernel same_arrays(w, x) = $ARRAY_EQUATIONS
@eval julia_same_numbers(u, v, w, x) = ($(NUMBER_EQUATIONS.args...); same && found && limited ? 1.0 : 2.0)
@eval julia_same_arrays(w, x) = ($(ARRAY_EQUATIONS.args...); (same ? 1.0 : 2.0, total))
@kernel reads_numbers!(z) = begin
    z.x = z.same && z.found && z.limited ? 1.0 : 2.0
end
@kernel reads_same!(z) = begin
    z.x = z.same ? 1.0 : 2.0
end
@kernel reads_total!(z) = begin
    z.x = z.total
end
# A kernel that a method calls. Julia runs its equations with the arrays themselves, and a method hands over its copies:
# after `t = w` the two are one array in Julia, and here `t` has storage of its own. `same_through` makes the call in an
# arm, where ReactiveKernels puts the equation of `same_value` into the text of the other one. The result of a cell is
# read by its name.
@kernel same_value(a, b) = begin
    value = a === b ? 1.0 : 2.0
end
@kernel same_through(c, a, b) = begin
    value = c > 0 ? same_value(a, b) : 3.0
end
@kernel same_cell(a, b) = begin
    value = a === b ? 1.0 : 2.0
end
# A kernel that is `===` itself. In the arm of `object_through` ReactiveKernels has that function and not its name.
@kernel same_identity(a, b) = begin
    same = a === b
end
@kernel object_through(c, a, b) = begin
    value = c > 0 ? (same_identity(a, b) ? 1.0 : 2.0) : 3.0
end
# A kernel of a named tuple, and one that hands another on by its name: what `mapreduce` gives that one, nobody knows.
const same_kernels = (; same=same_value)
@kernel same_reduced(a, b) = begin
    value = mapreduce(same_value, +, (a,), (b,))
end
# `map(===, ...)` in a kernel without methods, over the entries of two arrays and over two tuples.
@kernel same_entries(a, b) = begin
    value = any(map(===, a, b)) ? 1.0 : 2.0
end
@kernel same_in_tuples(a, b) = begin
    value = any(map(===, (a,), (b,))) ? 1.0 : 2.0
end
# A kernel whose text is in a function, which gives it the comparison. ReactiveKernels has captured that.
function compares_with(op)
    @kernel compared_with(a, b) = begin
        value = op(a, b) ? 1.0 : 2.0
    end
    compared_with
end
const by_object = compares_with(===)
const by_value = compares_with(==)
# Kernels that the module keeps in an array, and a macro that writes `===` where the text shows none.
const listed_kernels = Any[same_value]
macro one_and_the_same(a, b)
    :($(esc(a)) === $(esc(b)))
end
@kernel same_by_macro(a, b) = begin
    value = @one_and_the_same(a, b) ? 1.0 : 2.0
end
const CALLED_KERNELS = quote
    # Two numbers.
    numbers!() = begin
        t = abs(v)
        x = same_value(t, u)
    end
    numbers_through!() = begin
        x = same_through(u, v, u)
    end
    number_cells!() = begin
        terms = [same_cell(w[j], u) for j in eachindex(w)]
        x = sum(stack(r.value for r in terms))
    end
    numbers_given!() = begin
        x = given(v, u)
    end
    numbers_object!() = begin
        x = object_through(u, v, u)
    end
    numbers_dotted!() = begin
        x = any(w .=== u) ? 1.0 : 2.0
    end
    number_entries!() = begin
        t = w
        x = same_entries(t, w)
    end
    numbers_in_tuples!() = begin
        x = same_in_tuples(u, v)
    end
    numbers_by_object!() = begin
        x = by_object(u, v)
    end
    numbers_by_macro!() = begin
        x = same_by_macro(u, v)
    end
    # The same kernel with `==`, which asks what two arrays hold.
    arrays_by_value!() = begin
        t = w
        x = by_value(t, w)
    end
    # Two arrays.
    arrays!() = begin
        t = w
        x = same_value(t, w)
    end
    arrays_through!() = begin
        t = w
        x = same_through(u, t, w)
    end
    arrays_in_arm!() = begin
        t = w
        x = u > 0 ? same_value(t, w) : 3.0
    end
    arrays_in_sum!() = begin
        t = w
        x = sum(a -> a * same_value(t, w), w)
    end
    array_cells!() = begin
        terms = [same_cell(X[:, j], w) for j in axes(X, 2)]
        x = sum(stack(r.value for r in terms))
    end
    arrays_given!() = begin
        t = w
        x = given(t, w)
    end
    object_in_arm!() = begin
        t = w
        x = u > 0 ? (same_identity(t, w) ? 1.0 : 2.0) : 3.0
    end
    arrays_object!() = begin
        t = w
        x = object_through(u, t, w)
    end
    arrays_in_group!() = begin
        t = w
        x = 2 * same_kernels.same(t, w)
    end
    arrays_by_macro!() = begin
        t = w
        x = same_by_macro(t, w)
    end
    arrays_by_object!() = begin
        t = w
        x = by_object(t, w)
    end
    arrays_in_tuples!() = begin
        t = w
        x = same_in_tuples(t, w)
    end
    arrays_listed!() = begin
        t = w
        x = 2 * listed_kernels[1](t, w)
    end
    arrays_reduced!() = begin
        t = w
        x = same_reduced(t, w)
    end
    arrays_dotted!() = begin
        t = w
        x = any((t,) .=== (w,)) ? 1.0 : 2.0
    end
    # `applied` is a function of Julia, and `given` a kernel that it is handed.
    arrays_applied!() = begin
        t = w
        x = applied(t, w, given)
    end
end
@eval @kernel calls_same(u, v, w, X, x) = begin
    $(CALLED_KERNELS.args...)
end
@eval function julia_calls_same(update, u, v, w, X, x)
    same_value(a, b) = a === b ? 1.0 : 2.0
    same_through(c, a, b) = c > 0 ? same_value(a, b) : 3.0
    same_cell(a, b) = (; value=same_value(a, b))
    same_identity(a, b) = a === b
    object_through(c, a, b) = c > 0 ? (same_identity(a, b) ? 1.0 : 2.0) : 3.0
    same_reduced(a, b) = mapreduce(same_value, +, (a,), (b,))
    same_kernels = (; same=same_value)
    same_entries(a, b) = any(map(===, a, b)) ? 1.0 : 2.0
    same_in_tuples(a, b) = any(map(===, (a,), (b,))) ? 1.0 : 2.0
    by_object(a, b) = a === b ? 1.0 : 2.0
    by_value(a, b) = a == b ? 1.0 : 2.0
    same_by_macro(a, b) = @one_and_the_same(a, b) ? 1.0 : 2.0
    listed_kernels = Any[same_value]
    given = same_value
    applied(a, b, f) = f(a, b)
    $(CALLED_KERNELS.args...)
    (; numbers!, numbers_through!, number_cells!, numbers_given!, numbers_object!, numbers_dotted!, arrays!, arrays_through!,
        arrays_in_arm!, arrays_in_sum!, array_cells!, arrays_given!, object_in_arm!, arrays_object!, arrays_in_group!,
        arrays_reduced!, arrays_dotted!, arrays_applied!, number_entries!, numbers_in_tuples!, numbers_by_object!,
        numbers_by_macro!, arrays_by_value!, arrays_by_macro!, arrays_by_object!, arrays_in_tuples!, arrays_listed!)[update]()
    x
end
# A kernel that the block around the text of a method binds. `same_through` is one of the module too, with three
# arguments, and the name of the block goes before it.
const enclosed_same = let same_there = same_value, same_through = same_value
    @kernel encloses_same(u, v, w, x) = begin
        numbers!() = begin
            x = 2 * same_there(u, v)
        end
        arrays!() = begin
            t = w
            x = 2 * same_there(t, w)
        end
        arrays_through!() = begin
            t = w
            x = 2 * same_through(t, w)
        end
    end
    encloses_same
end
# A quantity in the head of a call and beside it, and `_` as the name of an argument. The module has a number under the
# name of the quantity `head_slope` too, which none of these texts reads.
const head_slope = 100.0
head_times(a) = b -> a * b
const head_table = ((a, b) -> a + b, (a, b) -> a * b)
const HEAD_TEXTS = quote
    in_function!() = begin
        z = (y -> y * head_slope).(w) .+ head_slope
    end
    in_call!() = begin
        x = head_times(head_slope)(v) + head_slope
    end
    in_index!() = begin
        x = head_table[k](v, k)
    end
    unread_in_sum!() = begin
        x = sum(head_slope for _ in 1:3)
    end
    unread_in_map!() = begin
        x = sum(map(_ -> head_slope, w))
    end
end
@eval @kernel names_in_heads(head_slope, k, v, w, x, z) = begin
    $(HEAD_TEXTS.args...)
end
@eval function julia_names_in_heads(update, head_slope, k, v, w, x, z)
    $(HEAD_TEXTS.args...)
    (; in_function!, in_call!, in_index!, unread_in_sum!, unread_in_map!)[update]()
    (; x, z)
end
# A `let` in an equation of a kernel without methods. Its names get other values before they are compared: from a function
# that it holds, and from another `let` in it, which has a `local` line or a function in its head that reads them, and no
# name of its own for them. So what the head of the first `let` gives them says nothing of the two sides. The test set
# defines these kernels, so that a text that ReactiveKernels does not take stops that set alone.
const LATE_EQUATIONS = (
    same_late = quote
        a = vec(w)
        same = let s = u, t = u
            late = () -> (s = a; t = w; nothing)
            late()
            s === t
        end
        total = x + sum(a)
    end,
    same_after_local = quote
        a = vec(w)
        same = let s = u, t = u
            let
                local r = s + t
                s = a
                t = w
            end
            s === t
        end
        total = x + sum(a)
    end,
    same_after_function = quote
        a = vec(w)
        same = let s = u, t = u
            let late(s, t) = s + t
                s = a
                t = w
                late(1.0, 2.0)
            end
            s === t
        end
        total = x + sum(a)
    end)
@kernel reads_same_value!(z) = begin
    z.x = z.same
end
# The call in an equation of a kernel without methods, which a method takes in.
@kernel takes_in_same(u, w, x) = begin
    t = vec(w)
    same = u > 0 ? same_value(t, w) : 3.0
    total = x + sum(t)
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
    # The name stands in a tuple inside a tuple.
    nested!(x) = begin
        one, (x, two) = a, (xs, a)
        a = one + two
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
    in_nested!() = begin
        nested!(xs)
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
# A draw writes the stream that it is told. What `lent` returns can be `rng`, by its type, and `random_stream` makes a
# stream of two numbers.
@kernel draws_from_unnamed(rng, seed, t, x) = begin
    draw!(r) = begin
        x = rand(r)
    end
    from_what_is_lent!() = begin
        draw!(lent(rng))
    end
    from_a_new_one!() = begin
        draw!(random_stream(seed, t, 0))
    end
end
# An update that writes into a part of what it is told. A new named tuple holds `p` in that part, and has no name.
# `wrapped` and `held` are given with `bindings`, and return such a one.
@kernel told_a_part(p, w, rng, x) = begin
    raise_inner!(r) = begin
        r.inner.first = r.inner.first + 2.0
        x = r.inner.first
    end
    # The field is given a new value, so `p` is not written.
    set_inner!(r) = begin
        r.inner = (; first=x, second=x)
        x = r.inner.second + 1.0
    end
    # It writes the new value of the field: the build does not follow the order of the lines.
    renew_inner!(r) = begin
        r.inner = (; first=2.0, second=x)
        r.inner.first = r.inner.first + 1.0
        x = r.inner.first
    end
    renew_named!(r) = begin
        fresh = (; first=2.0, second=x)
        fresh.first = fresh.first + 1.0
        x = fresh.first
    end
    read_inner!(r) = begin
        x = r.inner.first + r.inner.second
    end
    copy_inner!(r, q) = begin
        copy!(r.inner, q)
    end
    draw_held!(r) = begin
        x = rand(r.stream)
    end
    enclosed(q) = begin
        return (; inner=q)
    end
    enclosed_anew(q) = begin
        return (; inner=(; first=q.first + 1.0, second=q.second))
    end
    raises_in_what_is_returned!() = begin
        raise_inner!(wrapped(p))
    end
    raises_in_what_is_written!() = begin
        raise_inner!((; inner=p))
    end
    raises_in_one_without_a_semicolon!() = begin
        raise_inner!((inner=p, by=x))
    end
    raises_in_what_a_method_returns!() = begin
        raise_inner!(enclosed(p))
    end
    raises_a_field!() = begin
        raise_inner!((; inner=w.inner))
    end
    copies_into_a_part!() = begin
        copy_inner!((; inner=p), w.inner)
    end
    draws_from_what_is_held!() = begin
        draw_held!(held(rng))
    end
    raises_in_its_own!() = begin
        raise_inner!(w)
    end
    raises_in_a_copy!() = begin
        raise_inner!((; inner=copy(p)))
    end
    raises_in_a_new_one!() = begin
        raise_inner!((; inner=(; p.first, second=x)))
    end
    raises_in_what_a_method_makes!() = begin
        raise_inner!(enclosed_anew(p))
    end
    raises_in_a_named_one!() = begin
        r = enclosed(p)
        raise_inner!(r)
        x = x + r.inner.first
    end
    sets_the_field!() = begin
        set_inner!(enclosed(p))
    end
    reads_the_part!() = begin
        read_inner!(enclosed(p))
    end
    # Of two values for one field the later one counts, and `w` has a field `inner`.
    raises_before_a_splat!() = begin
        raise_inner!((; inner=(; first=x, second=x), w...))
    end
    raises_a_field_before_a_splat!() = begin
        raise_inner!((; inner=p, w...))
    end
    raises_behind_a_splat!() = begin
        raise_inner!((; w..., inner=(; first=x, second=x)))
    end
    # The build decides the condition, so one of the two named tuples is written.
    raises_in_one_of_two_copies!() = begin
        raise_inner!(isnothing(x) ? (; inner=copy(p)) : (; inner=copy(w.inner)))
    end
    raises_beside_a_copy!() = begin
        raise_inner!(isnothing(x) ? (; inner=copy(p)) : (; inner=w.inner))
    end
    renews_the_field!() = begin
        renew_inner!((; inner=p))
    end
    renews_under_a_name!() = begin
        renew_named!((; inner=p))
    end
    renews_beside_a_call!() = begin
        renew_named!(identity(p))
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
# The same free update, told a copy of `p`. No method of this state hands `p` to an update by its name, writes a field
# of it or assigns it a named tuple, so the build holds `p` and its copy `best` as one value.
@kernel told_copy(p, q, out) = begin
    names_another!() = begin
        best = p
        name_another!(__self__, best, q)
        out = best.first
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

# ---- a method without `!` owns the names that it assigns -------------------
# `shifted` is called with a vector and with a matrix, so its `moved` has a shape for each call. `doubled` has
# a `moved` of its own. Its `total` is an array and is not the state's `total`, which is a number. Only a method with
# `!` gives the state's: were `total` an input, or given by an equation, `doubled` would be refused where it is defined.
@kernel own_names(v, w) = begin
    shifted(u) = begin
        moved = u .+ 1
        return moved
    end
    doubled(u) = begin
        moved = 2 .* u
        total = moved .+ moved
        return total
    end
    settle!() = begin
        total = sum(w)
    end
    two_shapes!() = begin
        v = shifted(v)
        w = shifted(w)
    end
    # A call of such a method stands inside an expression, and as the argument of another.
    inside!() = begin
        v = doubled(shifted(v)) .+ total
    end
end
# An array that such a method declares is its own too, one for each call, and so is one of an update outside the state.
@kernel keeps_two!(s, u) = begin
    rows = Vector{typeof(u)}(undef, 2)
    rows[1] = u
    rows[2] = 10 * u
    low = rows[1]
    high = rows[2]
    s.out = low + high
end
@kernel own_arrays(x, out) = begin
    of_numbers(u) = begin
        kept = Vector{typeof(u)}(undef, 2)
        kept[1] = u
        kept[2] = 10 * u
        low = kept[1]
        high = kept[2]
        return low + high
    end
    of_records(u) = begin
        part = (; mu=5.0, n=u)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        rows[2] = (; mu=7.0, n=2 * u)
        first_row = rows[1]
        last_row = rows[2]
        return last_row.mu + last_row.n + first_row.n
    end
    # The method that it calls has a `rows` of its own, with entries of another kind.
    around(u) = begin
        rows = Vector{typeof(u)}(undef, 2)
        rows[1] = u
        made = of_records(3 * u)
        low = rows[1]
        return low + made
    end
    # A transition by itself.
    first_kept() = begin
        kept = Vector{typeof(x)}(undef, 2)
        kept[1] = 3 * x
        low = kept[1]
        return low
    end
    numbers!() = begin
        out = of_numbers(x)
    end
    records!() = begin
        out = of_records(x)
    end
    # The entries of the two calls differ.
    twice!() = begin
        out = of_numbers(x) + 100 * of_numbers(x + 1)
    end
    rounds!() = begin
        for i in 1:3
            out += of_numbers(x + i)
        end
    end
    # The state has a `rows` as well, with another number of entries.
    beside!() = begin
        rows = Vector{typeof(x)}(undef, 3)
        rows[3] = x
        made = around(x)
        low = rows[3]
        out = made + low
    end
    outside!() = begin
        keeps_two!(__self__, x)
        low = out
        keeps_two!(__self__, 2 * x)
        out += 100 * low
    end
end
@kernel holds_own_arrays(x, out) = begin
    held = own_arrays(x, out)
    go!() = begin
        records!(held)
    end
end
# A call in such a method calls the function whose name the method assigns: a function of `bindings`, or a
# kernel of the module, whose two results the name then holds.
@kernel own_name_calls(a, rate, y) = begin
    once() = begin
        double = double(a)
        return double + 1
    end
    # The call of the second round meets the value that the first round left.
    twice(x) = begin
        for _ in 1:2
            double = double(x) + 1
            x = double
        end
        return x
    end
    both_results() = begin
        pair = pair(a, rate)
        return pair.value + pair.slope
    end
    once!() = begin
        y = once()
    end
    twice!() = begin
        y = twice(a)
    end
    pair!() = begin
        y = both_results()
    end
end
# A name that a `let` binds is the `let`'s own, as in Julia. So `n` and `pair` are neither the state's there nor names of
# the method around it: only `later` has an `m` of its own, which it assigns below a `let` that binds an `m`.
@kernel let_names(x, n, pair, other, a) = begin
    around(u) = begin
        b = n + (let n = 2u; n end)
        return b
    end
    alone(u) = begin
        b = let n = 2u; n end
        return b
    end
    repeated(u) = begin
        b = 0.0
        for i in 1:2
            b += (let n = 2u; n end)
        end
        return b + n
    end
    stepped(u) = begin
        b = let n = u
            n = n + 1
            n
        end
        return b
    end
    declared(u) = begin
        b = let
            local n = 2u
            n
        end
        return b
    end
    later(u) = begin
        b = zero(u)
        b = u + (let m = 2u; m end)
        m = u + 1
        return m + b
    end
    whole(u) = begin
        b = zero(u)
        b = u + (let pair = other; pair.mu end)
        return b
    end
    made(u) = begin
        b = zero(u)
        b = u + (let pair = (; n=u, mu=2u); pair.mu end)
        return b
    end
    told(r) = begin
        b = zero(x)
        b = r.mu + (let r = r.n; 2r end)
        return b
    end
    around!() = begin
        a = around(x)
    end
    alone!() = begin
        a = alone(x)
    end
    repeated!() = begin
        a = repeated(x)
    end
    stepped!() = begin
        a = stepped(x)
    end
    declared!() = begin
        a = declared(x)
    end
    later!() = begin
        a = later(x)
    end
    whole!() = begin
        a = whole(x)
    end
    made!() = begin
        a = made(x)
    end
    told!() = begin
        a = told(pair)
    end
    # An argument of an operator, in the body and in the head.
    used(u) = begin
        b = zero(u)
        b = u + (let n = 2u, m = n + 1; n * m end)
        return b
    end
    used!() = begin
        a = used(x)
    end
    # The function of `bindings` stands before the line, and what reads the `let`'s name stays.
    bound!() = begin
        a = x + (let n = 2x; scale(x) + n end)
    end
    bound_inside!() = begin
        a = x + (let n = 2x; scale(n) end)
    end
    # The same in a method with `!`, and a name that the state does not have.
    here!() = begin
        a = x + (let pair = other; pair.mu end)
    end
    unknown!() = begin
        a = x + (let k = 2x, (l, m) = (k, 3k); l + m end)
    end
    twice(u) = begin
        return 2u
    end
    # A call of a method goes in front of the line, where it can read what the `let` does not bind. One that reads a name of
    # the `let` is refused, and `made_before!` is what the message says to write.
    beside!() = begin
        a = x + (let n = 2x; twice(x) * n end)
    end
    made_before!() = begin
        m = 2x
        a = x + twice(m)
    end
    # So are the variable of a loop and the arguments of a function in an expression. The range and the default of a
    # keyword are read outside: they have the state's `n`, `pair` and `x`.
    counted!() = begin
        a = x + (let s = 0.0; for n in 1:4 s += n * x end; s end)
    end
    over!() = begin
        a = x + (let s = 0.0; for pair in (other, pair) s += pair.mu end; s end)
    end
    given_one!() = begin
        a = x + (let first_of(pair) = pair.mu; first_of(other) end)
    end
    given_two!() = begin
        a = x + (let; function times(u; n=x) u * n end; times(n) end)
    end
    looped(u) = begin
        b = zero(u)
        b = u + (let s = 0.0; for n in 1:n s += n * u end; s end)
        return b
    end
    looped!() = begin
        a = looped(x)
    end
    # The `m` of the function is no read of the method's own, which is assigned below.
    defined(u) = begin
        b = zero(u)
        b = u + (let abs(m) = 2m; abs(u) end)
        m = b + 1
        return m * b
    end
    defined!() = begin
        a = defined(x)
    end
    # The names of a left side that has a `;` or a `...`, and a `local` in an arm, which is the `let`'s too.
    taken!() = begin
        a = x + (let (; mu, n) = other; mu * n end)
    end
    rest!() = begin
        a = x + (let (n, m...) = (x, 2x, 3x); n + sum(m) * m[1] end)
    end
    armed!() = begin
        a = x + (let k = 2x; if k > 1; local n = k + 1; n * k else 0.0 end end)
    end
    # A `local` in an anonymous function and in the term of a generator.
    mapped!() = begin
        a = x + sum(map(u -> (local n = 2u; n + 1), (x, 2x)))
    end
    summed!() = begin
        a = x + sum((local n = 2u; n + 1) for u in (x, 2x))
    end
    # In a method without `!` the `n` at the end is the state's, and it is no name of the method.
    named(u) = begin
        b = zero(u)
        b = u + sum(map(n -> (n += 1; n), (u, 2u))) + sum(map(v -> (local n = 2v; n + 1), (u, 2u))) + n
        return b
    end
    named!() = begin
        a = named(x)
    end
    # So is the variable of a loop in an expression that no `let` is around, and the name of a `try`.
    passed(u) = begin
        b = zero(u)
        b = u + n + (begin; for n in 1:2; sin(n); end; u end)
        b += abs(begin; for n in 1:2; sin(n); end; u end) + (try; local n = 1.0; n catch; 2.0 end) + n
        return b
    end
    passed!() = begin
        a = passed(x)
    end
    # What the term of a generator declares, beside a field of the same name.
    beside_field!() = begin
        a = x + sum((local n = 2u; n + other.n) for u in (x, 2x))
    end
    # The block behind `catch` reads the name there. The `n` that gets the exception is the `let`'s.
    caught!() = begin
        a = x + (let n = n; try sqrt(-n) catch n; n.val end end)
    end
end
# The same in an equation of a state. The `a` that takes its value says its shape.
@kernel let_equation(x, n, pair, other, a) = begin
    given = x + (let pair = other, n = 2x; pair.mu * n end)
    given!() = begin
        a = given
    end
end
# Each of the four methods without `!` would change the state: by an entry of a value of the state, by an
# entry of its argument, through a routine that it calls, and by a field of the stream that it is given.
@kernel own_writes(v, w, rng) = begin
    zeroed() = begin
        v[1] = 0.0
        return v
    end
    cleared(u) = begin
        u[1] = 0.0
        return u
    end
    bump!() = begin
        v = v .+ 1
    end
    through() = begin
        bump!()
        return v
    end
    state!() = begin
        w = zeroed()
    end
    argument!() = begin
        w = cleared(v)
    end
    routine!() = begin
        w = through()
    end
    # A draw is allowed. Another write into the stream is not, also beside a draw.
    restarted(stream) = begin
        coin = rand(stream)
        stream.counter = 0
        return coin
    end
    restart!() = begin
        w = restarted(rng) .* v
    end
end
# A method without `!` may draw, as Julia's `rand(rng)` has no `!`: from the state's stream, from one that it
# is given, in a default, through a routine that it calls, and from a stream that it made itself.
@kernel own_draws(y, rng) = begin
    noise(r) = rand(r)
    given!() = begin
        y += noise(rng)
    end
    named() = begin
        coin = rand(rng)
        return coin
    end
    named!() = begin
        y += named()
    end
    offered(r; coin = rand(r)) = begin
        return coin
    end
    default!() = begin
        y += offered(rng)
    end
    # It assigns no name: with its `!`, a name that it assigned would be a field of the state, and `pulled` would
    # write that field through it.
    pull!(r) = begin
        return rand(r)
    end
    pulled(r) = begin
        coin = pull!(r)
        return coin
    end
    through!() = begin
        y += pulled(rng)
    end
    apart() = begin
        mine = (; rng.key, counter=rng.counter + 5)
        coin = rand(mine)
        return coin
    end
    apart!() = begin
        y += apart()
    end
    # The operand is read before the call that moves the stream on.
    counted(r) = begin
        coin = rand(r)
        return r.counter
    end
    ahead!() = begin
        y = 10.0 * rng.counter + counted(rng)
    end
    # A stream that starts from the caller's has a name of its own. The name of the caller's takes no other one.
    onward(r) = begin
        mine = (; r..., counter=r.counter + 5)
        coin = rand(mine)
        return coin
    end
    onward!() = begin
        y += onward(rng)
    end
    renamed(r) = begin
        r = (; r..., counter=r.counter + 5)
        coin = rand(r)
        return coin
    end
    rename!() = begin
        y += renamed(rng)
    end
    replaced(r, other) = begin
        r = other
        coin = rand(r)
        return coin
    end
    replace!() = begin
        y += replaced(rng, rng)
    end
end
# The same three where an update of the state draws from the stream by its name. The build then holds it as a record,
# and as one value above, and a text means the same in both.
@kernel own_draws_record(y, rng) = begin
    onward(r) = begin
        mine = (; r..., counter=r.counter + 5)
        coin = rand(mine)
        return coin
    end
    onward!() = begin
        y += onward(rng)
        y += rand(rng)
    end
    renamed(r) = begin
        r = (; r..., counter=r.counter + 5)
        coin = rand(r)
        return coin
    end
    rename!() = begin
        y += renamed(rng)
    end
    replaced(r, other) = begin
        r = other
        coin = rand(r)
        return coin
    end
    replace!() = begin
        y += replaced(rng, rng)
    end
end

# Calls that stand alone as a statement. A method without `!` owns every name that it assigns, so all that such a call
# can change is a stream that it draws from. Only a method with `!` gives the `seen` of these two states: were it an
# input, the methods without `!` that assign it would be refused where they are defined.
@kernel chances(rng) = begin
    sight!() = begin
        seen = rand(rng)
    end
    step() = begin
        coin = rand(rng)
        return coin
    end
    reset() = begin
        seen = 0.0
    end
    look() = begin
        seen = rand(rng)
        return seen
    end
end
twice_of(x) = 2x
@kernel hand_over!(t, act) = begin
    act(t.v)
    t.y += 1
end
@kernel lone_calls(y, v, rng) = begin
    inner = chances(; rng)
    see!() = begin
        seen = y
    end
    dotted(x) = 2 .* x
    dotted!() = begin
        dotted(v)
        y += 1
    end
    clear() = begin
        seen = y
    end
    clear!() = begin
        clear()
        y += seen
    end
    reset!() = begin
        reset(inner)
        y += seen
    end
    plain(x) = twice_of(x)
    plain!() = begin
        plain(y)
        y += 1
    end
    short!() = begin
        y += 1
        y > 1 && dotted(v)
    end
    # The rounds have no name, and `_` is none that the method writes.
    in_rounds(x) = begin
        for _ in 1:2
            x += 1
        end
        return x
    end
    in_rounds!() = begin
        in_rounds(y)
        y += 1
    end
    through() = begin
        clear()
        kept = y
        return kept
    end
    nested!() = begin
        y = through()
    end
    noted(x) = opaque(x)
    noted!() = begin
        noted(y)
        y += 1
    end
    noted_within(x) = 1 + 2 * opaque(x)
    noted_within!() = begin
        noted_within(y)
        y += 1
    end
    jitter() = rand(rng)
    jitter!() = begin
        jitter()
        y += rand(rng)
    end
    step!() = begin
        step(inner)
        y += rand(rng)
    end
    turns(u) = dot(u, u) < 0
    turns!() = begin
        turns(v)
        y += 1
    end
    turned(u) = turns(2 .* u)
    turned!() = begin
        turned(v)
        y += 1
    end
    handed!() = begin
        hand_over!(__self__, dotted)
    end
    # The constant `noise` decides whether the method draws.
    noisy() = begin
        value = y
        if noise
            value += rand(rng)
        end
        return value
    end
    noisy!() = begin
        noisy()
        y += 1
    end
    # The same with a test that the build knows for one value of `noise` only.
    noisy_above(x) = begin
        value = x
        if noise && x > 0
            value += rand(rng)
        end
        return value
    end
    noisy_above!() = begin
        noisy_above(y)
        y += 1
    end
    # A test that the build does not know: both arms are read, and the call in one of them changes nothing.
    above(x) = begin
        value = x
        if x > 1
            value = plain(x)
        end
        return value
    end
    above!() = begin
        above(y)
        y += 1
    end
    # The constant `noise` decides whether that call is made. Where it is not, the build cannot ask what it changes.
    plain_if(x) = begin
        value = x
        if noise
            value = plain(x)
        end
        return value
    end
    plain_if!() = begin
        plain_if(y)
        y += 1
    end
    # The method assigns the name of the function of `bindings` that it calls.
    shown() = begin
        opaque = opaque(y)
        return opaque
    end
    shown!() = begin
        shown()
        y += 1
    end
    # These do more than set the state's `seen`, which stays: one draws, one calls a function of `bindings`, and one
    # is a method of the state that this one holds.
    look() = begin
        seen = rand(rng)
        return seen
    end
    look!() = begin
        look()
        y += seen
    end
    show_twice(x) = begin
        seen = opaque(x)
        return seen
    end
    show_twice!() = begin
        show_twice(y)
        y += seen
    end
    look_inner!() = begin
        look(inner)
        y += seen
    end
    # An argument is no name of the state's, and a name that no value of the state has is the method's alone.
    wobble(seen) = begin
        seen += rand(rng)
        moved = 2 * seen
        return moved
    end
    wobble!() = begin
        wobble(y)
        y += 1
    end
    # What the call returns is used, so it does not stand alone.
    looked!() = begin
        y = look()
    end
end
# What the call of `told` changes is said by the update that the state is given: with none it changes nothing.
@kernel hears_of(y, rng; stir! = nothing) = begin
    told(r) = begin
        stir!(r)
        return y
    end
    go!() = begin
        told(rng)
        y += 1
    end
end
@kernel stirs!(r) = begin
    coin = rand(r)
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
# An update outside the state, whose author calls the number of the round `index`.
@kernel sums_entries!(s, v) = begin
    for index in eachindex(v)
        entry = v[index]
        s.a += entry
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
    # The round reads its entry by a number that has no name in the text.
    plain!() = begin
        for v in x
            a += v
        end
    end
    # A part of a round that nothing reads.
    parts!() = begin
        for (_, v) in enumerate(x)
            a += v
        end
        for (i, _) in enumerate(x)
            a += i
        end
    end
    handed!() = begin
        sums_entries!(__self__, x)
    end
    # A condition on the size of what the round reads.
    asked!() = begin
        for c in eachcol(X)
            if length(c) > 2
                a += c[3]
            else
                a += c[1]
            end
        end
    end
    # The author's name may be assigned in a round, and the next round has its own number.
    reassigned!() = begin
        for k in eachindex(x)
            k = 2k
            a += k
        end
    end
    left!() = begin
        for k in eachindex(x)
            x[k] > 2 && break
            a += k
        end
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
@kernel tangent_or_default(x, curve, rate=1.5) = begin
    r = curve(x, rate)
    line = r.value + r.slope * (1 - x)
end
@kernel called(x, rate, y) = begin
    # The kernel stands below this text. A call of one above it is refused where the text is defined.
    too_few!() = begin
        y = tangent_below(x, curve)
    end
    # ReactiveKernels takes this call, and the build makes it itself, since it hands over a function.
    default_beside_a_function!() = begin
        y = tangent_or_default(x, curve)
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
    splat_to_a_function!() = begin
        y = along((x, rate)...)
    end
    splat_to_a_kernel!() = begin
        y = tangent((x, rate)..., curve)
    end
end
ReactiveKernels.@kernel tangent_below(x, rate, curve) = begin
    r = curve(x, rate)
    line = r.value + r.slope * (1 - x)
end
# What the build fixed, where a value of the run is asked for, and the other way round.
@kernel recenter!(t, v) = begin
    t.centering = v
end
@kernel recount!(t) = begin
    t.bucket.rounds = t.n
end
@kernel retable!(t) = begin
    t.bucket = (; rounds=t.n)
end
@kernel retable_alike!(t) = begin
    t.bucket = (; t.bucket..., rounds=t.n)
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
    # The same with fewer fields than the table has: `rounds`, which `constants` fixes, and none of the others.
    table_other_fields!() = begin
        bucket = (; rounds=n)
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
    whole_table_anew!() = begin
        retable!(__self__)
    end
    whole_table_alike!() = begin
        retable_alike!(__self__)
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
# A free update that assigns the name of an argument, told a state that another state holds. `take_all!` above is the
# text that gives `gate` the values of `spare`.
@kernel name_state!(t, other) = begin
    t = other
end
@kernel names_state(a, b) = begin
    gate = switched(; a, enabled=fast)
    spare = switched(; a=b, enabled=fast)
    go!() = begin
        name_state!(gate, spare)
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
# A copy between two named tuples of values takes the same fields, by each of its three names and in each direction.
# No method of this state hands `stats` on by its name, writes a field of it or assigns it a named tuple, so the build
# holds `stats` as one value.
@kernel copies_part(stats, out) = begin
    fewer!() = begin
        part = (; mu=0.0)
        copy!(stats, part)
        out = stats.mu + stats.n
    end
    fewer_by_value!() = begin
        part = (; mu=0.0)
        copy!!(stats, part)
        out = stats.mu + stats.n
    end
    fewer_to!() = begin
        part = (; mu=0.0)
        copyto!(stats, part)
        out = stats.mu + stats.n
    end
    more!() = begin
        part = (; mu=0.0)
        copy!(part, stats)
        out = part.mu
    end
    written!() = begin
        copy!(stats, (; mu=out, extra=out))
        out = stats.mu
    end
end
# The same where the build holds `stats` as a record: `by_fields!` writes a field of it. `by_fields!` and
# `by_fields_back!` are what the refusals advise, and `whole!` copies between two named tuples with the same fields.
@kernel copies_part_record(stats, out) = begin
    fewer!() = begin
        part = (; mu=0.0)
        copy!(stats, part)
        out = stats.mu + stats.n
    end
    fewer_by_value!() = begin
        part = (; mu=0.0)
        copy!!(stats, part)
        out = stats.mu + stats.n
    end
    fewer_to!() = begin
        part = (; mu=0.0)
        copyto!(stats, part)
        out = stats.mu + stats.n
    end
    more!() = begin
        part = (; mu=0.0)
        copy!(part, stats)
        out = part.mu
    end
    written!() = begin
        copy!(stats, (; mu=out, extra=out))
        out = stats.mu
    end
    by_fields!() = begin
        part = (; mu=0.0)
        stats.mu = part.mu
        out = stats.mu + stats.n
    end
    by_fields_back!() = begin
        part = (; mu=0.0)
        part.mu = stats.mu
        out = part.mu
    end
    whole!() = begin
        other = (; mu=0.0, n=5.0)
        copy!(stats, other)
        out = stats.mu + stats.n
    end
end
# A free update has every name that it assigns to itself, and nobody else reads such a name. It takes another named
# tuple as in Julia: from the line on it stands for the new one, and a field that the new one lacks is no field of the
# name any more. Under a condition that the run decides it takes the same fields only.
@kernel fewer_own!(s) = begin
    kept = (; a=1.0, b=2.0)
    kept = (; a=s.x)
    s.out = kept.a
end
@kernel more_own!(s) = begin
    slim = (; a=1.0)
    slim = (; a=s.x, b=2.0)
    s.out = slim.a + slim.b
end
@kernel from_own!(s) = begin
    wide = (; a=1.0, b=2.0)
    other = (; a=s.x)
    wide = other
    s.out = wide.a
end
@kernel dropped_own!(s) = begin
    kept = (; a=1.0, b=2.0)
    kept = (; a=s.x)
    s.out = kept.b
end
@kernel under_own!(s) = begin
    kept = (; a=1.0, b=2.0)
    if s.x > 0
        kept = (; a=s.x)
    end
    s.out = kept.a
end
@kernel renames_own(x, out) = begin
    fewer!() = begin
        fewer_own!(__self__)
    end
    more!() = begin
        more_own!(__self__)
    end
    from!() = begin
        from_own!(__self__)
    end
    dropped!() = begin
        dropped_own!(__self__)
    end
    under!() = begin
        under_own!(__self__)
    end
end
# A method without `!` owns the names that it assigns, as a free update does, so one of them takes another named tuple.
@kernel owns_tuple(x, out) = begin
    fewer(u) = begin
        mine = (; a=1.0, b=2.0)
        mine = (; a=u)
        value = mine.a
        return value
    end
    more(u) = begin
        slim = (; a=1.0)
        slim = (; a=u, b=2.0)
        value = slim.a + slim.b
        return value
    end
    dropped(u) = begin
        mine = (; a=1.0, b=2.0)
        mine = (; a=u)
        value = mine.b
        return value
    end
    under(u) = begin
        mine = (; a=1.0, b=2.0)
        if u > 0
            mine = (; a=u)
        end
        value = mine.a
        return value
    end
    fewer!() = begin
        out = fewer(x)
    end
    more!() = begin
        out = more(x)
    end
    dropped!() = begin
        out = dropped(x)
    end
    under!() = begin
        out = under(x)
    end
end
# A name that a method with `!` assigns is the state's: it takes a named tuple with the same fields, and no other.
# `new_name!` is what the refusal advises.
@kernel renames_tuple(x, out) = begin
    fewer_again!() = begin
        kept = (; a=1.0, b=2.0)
        kept = (; a=x)
        out = kept.a
    end
    more_again!() = begin
        slim = (; a=1.0)
        slim = (; a=x, b=2.0)
        out = slim.a
    end
    from_name!() = begin
        wide = (; a=1.0, b=2.0)
        other = (; a=x)
        wide = other
        out = wide.a
    end
    new_name!() = begin
        old = (; a=1.0, b=2.0)
        fresh = (; a=x)
        out = fresh.a + old.b
    end
    same_again!() = begin
        both = (; a=1.0, b=2.0)
        both = (; a=x, b=both.b)
        out = both.a + both.b
    end
end
# A name of the update's own that holds one value takes a named tuple under a condition that the run decides.
# `moments_of` returns a named tuple with the fields `mu` and `n`, and `t` holds it as one value.
@kernel renames_under(x, out) = begin
    again_if!() = begin
        t = moments_of(x)
        if x > 0
            t = (; mu=0.0, n=t.n)
        end
        out = t.mu
    end
    # The first assignment on its way of the run, and the second in the text.
    in_other_arm!() = begin
        if x > 0
            t = moments_of(x)
        else
            t = (; mu=0.0, n=1.0)
        end
        out = t.mu
    end
    # What the refusal advises first: `t` takes named tuples alone, and the one value has another name.
    made_first!() = begin
        t_made = moments_of(x)
        t = (; mu=t_made.mu, n=t_made.n)
        if x > 0
            t = (; mu=0.0, n=t.n)
        end
        out += t.mu + t.n
    end
    # The same in an update that a method calls twice, inside a loop, in the arm that gives the one value, and before a
    # loop.
    made_twice!() = begin
        made_first!()
        made_first!()
    end
    made_in_loop!() = begin
        for _ in 1:3
            t_made = moments_of(x)
            t = (; mu=t_made.mu, n=t_made.n)
            if x > 0
                t = (; mu=0.0, n=t.n)
            end
            out += t.mu + t.n
        end
    end
    made_in_arm!() = begin
        if x > 0
            t_made = moments_of(x)
            t = (; mu=t_made.mu, n=t_made.n)
        else
            t = (; mu=0.0, n=1.0)
        end
        out += t.mu + t.n
    end
    made_before_loop!() = begin
        t_made = moments_of(x)
        t = (; mu=t_made.mu, n=t_made.n)
        for _ in 1:3
            t = (; mu=0.0, n=t.n + 1.0)
            out += t.n
        end
    end
    # The name itself takes the named tuple before the condition. That is built in an update that runs once.
    tuple_first!() = begin
        t = moments_of(x)
        t = (; mu=t.mu, n=t.n)
        if x > 0
            t = (; mu=0.0, n=t.n)
        end
        out = t.mu
    end
    # And second: a name of its own for the new value. That is a first value under a condition.
    own_name!() = begin
        t = moments_of(x)
        if x > 0
            under = (; mu=0.0, n=t.n)
            out = under.mu + under.n
        else
            out = t.mu
        end
    end
    # The name is read under the condition alone, so no read asks for a value that a way of the run did not give.
    inside_alone!() = begin
        t = moments_of(x)
        if x > 0
            t = (; mu=0.0, n=t.n)
            out = t.mu + t.n
        end
    end
    # The same line in a loop: each round adds one to the `n` that the round before gave.
    in_loop!() = begin
        t = moments_of(x)
        for _ in 1:3
            t = (; mu=0.0, n=t.n + 1.0)
            out = t.n
        end
    end
    tuple_before_loop!() = begin
        t = moments_of(x)
        t = (; mu=t.mu, n=t.n)
        for _ in 1:3
            t = (; mu=0.0, n=t.n + 1.0)
            out = t.n
        end
    end
end
# The name holds one value whose fields the build knows, by `hints` for `stats`, and they are others than the new ones.
@kernel renames_known_under(x, out) = begin
    stats = moments_of(x)
    other_if!() = begin
        t = stats
        if x > 0
            t = (; a=0.0)
            out = t.a
        end
    end
end
# An assignment between a state and a value with other fields. `switched` has `a` and `enabled`, and `ruled_by` has
# `cfg` beside them. `enabled` is `true` in both states, as in `holds_both_ways`.
@kernel assigns_states(a, b) = begin
    gate = switched(; a, enabled=fast)
    ruled = ruled_by(; a=b, cfg=rule)
    fewer!() = begin
        gate = ruled
        add!(gate)
    end
    more!() = begin
        ruled = gate
        add!(ruled)
    end
    onto_values!() = begin
        lone = (; a=0.0)
        lone = gate
        b = lone.a
    end
    from_values!() = begin
        lone = (; a=5.0)
        gate = lone
        add!(gate)
    end
end
# A state with an equation: `twice` follows `x`, and `scale` is another input. A text without a method is no state.
@kernel doubles_scaled(x, scale) = begin
    twice = 2 * scale * x
    grow!() = begin
        x += 1
    end
end
# A copy between a state and a named tuple with fewer fields takes the fields that both have.
@kernel holds_scaled(a, k, out) = begin
    d = doubles_scaled(; x=a, scale=k)
    # What an equation of the state gives follows the copy.
    follows!() = begin
        before = d.twice
        part = (; x=5.0)
        copy!(d, part)
        out = d.twice - before
    end
    # Another input of the state keeps its value.
    keeps!() = begin
        part = (; x=5.0)
        copy!(d, part)
        out = d.scale
    end
    # A field that the target lacks is not copied.
    takes_less!() = begin
        small = (; x=0.0)
        copy!(small, d)
        out = small.x
    end
    lacks!() = begin
        small = (; x=0.0)
        copy!(small, d)
        out = small.scale
    end
    # Neither has all fields of the other.
    apart!() = begin
        wide = (; x=5.0, extra=7.0)
        copy!(d, wide)
        out = d.twice
    end
    # A named tuple that an update makes with `(; ...)` is a record of values, also where it holds everything that an
    # equation of the state reads.
    made!() = begin
        full = (; d.x, d.scale, d.twice)
        part = (; x=5.0)
        copy!(full, part)
        out = full.twice
    end
    # The same for one that stands inside another.
    made_inside!() = begin
        pair = (; low=(; d.x, d.scale, d.twice))
        small = (; x=0.0, scale=0.0)
        copy!(small, pair.low)
        out = small.x
    end
end
# What an update makes of a state. A named tuple written with `(; ...)` is of values: a field that an equation of the
# state gave keeps its value where another field of the tuple is written. A copy of the state, with `copy` or under a
# name, is a state of the update's own: its equation follows a write to its inputs, and the state that was copied
# stays as it is.
@kernel makes_scaled(a, k, out) = begin
    d = doubles_scaled(; x=a, scale=k)
    made_stays!() = begin
        full = (; d.x, d.scale, d.twice)
        full.x = 5.0
        out = full.twice
    end
    copy_follows!() = begin
        y = copy(d)
        y.x = 5.0
        out = y.twice
    end
    named_follows!() = begin
        y = d
        y.x = 5.0
        out = y.twice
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
# A state that gave itself whole to a state it holds, and whose update makes a record under a name of its
# own. Its holder reads that record in the place of the name from then on, and a copy of the state is still
# a copy of this one: the holder of `snap.inner` is `snap`.
@kernel marks_part(n, out) = begin
    inner = part(__self__)
    mark!() = begin
        at = (; n, out)
    end
end
@kernel holds_marked(n, seen) = begin
    m = marks_part()
    copied!() = begin
        mark!(m)
        snap = m
        m.n = seen
        seen = snap.inner.owner.n
    end
    # The copy has the record that the update made, with the values it had at the copy.
    copied_record!() = begin
        mark!(m)
        snap = m
        m.n = seen
        seen = snap.at.n
    end
end
# A state that hands itself whole to the update which its holder gave it. `__self__` is the state in whose
# text it is written, so `whole.n` in the holder's update is that state's `n`, here `steps_n`, and `n`
# alone there is the holder's.
@kernel shows_itself(by; observe! = nothing) = begin
    step!() = begin
        n += by
        observe!(__self__)
    end
end
@kernel sees_whole(n, by) = begin
    steps = shows_itself(by; observe! = see!)
    see!(whole) = begin
        n += 10 * whole.n
    end
    go!() = begin
        step!(steps)
        step!(steps)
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
# Before a step that changes `x`, Julia hands on the `stats` of before it, and `stats` is computed anew.
@kernel hands_computed(x, out) = begin
    stats = moments_of(x)
    read_mean!(p, c) = begin
        out = p.mu + c
    end
    move!() = begin
        x += 1
        return 1.0
    end
    look!() = begin
        c = x
        return c
    end
    step_changes_it!() = read_mean!(stats, move!())
    step_leaves_it!() = read_mean!(stats, look!())
    scale_mean!(p, k) = begin
        p.mu = k * p.mu
    end
    scaled!() = scale_mean!(stats, look!())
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
# The value goes through a third state, whose `seen` no line reads. Both copies leave the field out.
@kernel passes_noted(sum_a, sum_b, sum_c, x, n, out) = begin
    a = noted(sum_a)
    b = noted(sum_b)
    c = noted(sum_c)
    # A try that is taken back, and `a.seen` read in the round. Julia gives `x + 1`: from the second round on, `a` is as it was.
    taken_back_in_round!() = begin
        for i in 1:n
            saved = a
            note!(a, x + i)
            if i > 1
                copy!(a, saved)
            end
            out = a.seen
        end
    end
    # The same, read behind the loop.
    taken_back!() = begin
        for i in 1:n
            saved = a
            note!(a, x + i)
            if i > 1
                copy!(a, saved)
            end
        end
        out = a.seen
    end
    through_b!() = begin
        note!(c, x)
        note!(a, 10 * x)
        copy!(b, a)
        copy!(c, b)
        out = c.seen
    end
    # Built. Both have a value above the first copy, as the refusal advises.
    taken_back_first!() = begin
        note!(a, x)
        for i in 1:n
            saved = a
            note!(a, x + i)
            if i > 1
                copy!(a, saved)
            end
        end
        out = a.seen
    end
    through_b_first!() = begin
        note!(b, x)
        note!(c, x)
        note!(a, 10 * x)
        copy!(b, a)
        copy!(c, b)
        out = c.seen
    end
    # Built. `c` has another value before the field is read, or the field is not read.
    through_b_again!() = begin
        note!(c, x)
        note!(a, 10 * x)
        copy!(b, a)
        copy!(c, b)
        note!(c, 5 * x)
        out = c.seen
    end
    through_b_unread!() = begin
        note!(c, x)
        note!(a, 10 * x)
        copy!(b, a)
        copy!(c, b)
        out = c.total
    end
    # Built. Nothing has given `a.seen` a value.
    through_b_unnoted!() = begin
        note!(c, x)
        copy!(b, a)
        copy!(c, b)
        out = c.seen
    end
end
# The same with a field that is a named tuple, `pair`: until `seed!` has run it is a name without a value.
@kernel seeds(total) = begin
    seed!(x) = begin
        total += x
        pair = (; low=x, high=2 * x)
    end
    # The same value, as one result of a function.
    take!(x) = begin
        total += x
        pair = low_high_of(x)
    end
    use_high!() = begin
        total = pair.high
    end
end
@traceable low_high_of(x) = (; low=x, high=2 * x)
@kernel holds_seeds(sum_a, sum_b, x, n, out) = begin
    a = seeds(sum_a)
    b = seeds(sum_b)
    # Both have the named tuple where the copy stands, and an update of the state itself reads it. Julia gives `2 * x`.
    taken_back_for_update!() = begin
        seed!(a, x)
        saved = a
        seed!(a, 10 * x)
        copy!(a, saved)
        use_high!(a)
        out = a.total
    end
    copied_for_update!() = begin
        seed!(a, x)
        seed!(b, 10 * x)
        copy!(b, a)
        use_high!(b)
        out = b.total
    end
    # Only `a` has the named tuple where the copy stands.
    from_seeded!() = begin
        seed!(a, x)
        copy!(b, a)
        out = b.pair.high
    end
    from_seeded_named!() = begin
        seed!(a, x)
        b = a
        out = b.pair.high
    end
    # From the second round on, `a` has the one of the round before.
    seeded_in_rounds!() = begin
        seed!(b, x)
        for i in 1:n
            if i > 1
                copy!(b, a)
            end
            seed!(a, x + i)
        end
        out = b.pair.high
    end
    # Neither has it above the loop.
    first_in_rounds!() = begin
        for i in 1:n
            if i > 1
                copy!(b, a)
            end
            seed!(a, x + i)
        end
        out = b.pair.high
    end
    # Built. The text does not read the field after the copy.
    seeded_unread!() = begin
        seed!(a, x)
        copy!(b, a)
        out = b.total
    end
    seeded_unread_named!() = begin
        seed!(a, x)
        b = a
        out = b.total
    end
    seeded_rounds_unread!() = begin
        seed!(b, x)
        for i in 1:n
            if i > 1
                copy!(b, a)
            end
            seed!(a, x + i)
        end
        out = b.total
    end
    # Built. `b` has another one before the field is read.
    seeded_again!() = begin
        seed!(a, x)
        copy!(b, a)
        seed!(b, 10 * x)
        out = b.pair.high
    end
    # Built. The copy runs once, and nothing can have given `a` the named tuple by then.
    from_unseeded!() = begin
        seed!(b, x)
        copy!(b, a)
        out = b.pair.high + b.total
    end
    # Built. Both have it above the loop, as the refusal advises.
    seeded_both!() = begin
        seed!(a, x)
        seed!(b, x)
        for i in 1:n
            copy!(b, a)
            seed!(a, x + i)
        end
        out = b.pair.high
    end
end
# Through a third state, as in `passes_noted`.
@kernel passes_seeds(sum_a, sum_b, sum_c, x, n, out) = begin
    a = seeds(sum_a)
    b = seeds(sum_b)
    c = seeds(sum_c)
    pair_taken_back_in_round!() = begin
        for i in 1:n
            saved = a
            seed!(a, x + i)
            if i > 1
                copy!(a, saved)
            end
            out = a.pair.high
        end
    end
    pair_taken_back!() = begin
        for i in 1:n
            saved = a
            seed!(a, x + i)
            if i > 1
                copy!(a, saved)
            end
        end
        out = a.pair.high
    end
    pair_through_b!() = begin
        seed!(c, x)
        seed!(a, 10 * x)
        copy!(b, a)
        copy!(c, b)
        out = c.pair.high
    end
    # Built, as the refusal advises.
    pair_taken_back_first!() = begin
        seed!(a, x)
        for i in 1:n
            saved = a
            seed!(a, x + i)
            if i > 1
                copy!(a, saved)
            end
        end
        out = a.pair.high
    end
    pair_through_b_first!() = begin
        seed!(b, x)
        seed!(c, x)
        seed!(a, 10 * x)
        copy!(b, a)
        copy!(c, b)
        out = c.pair.high
    end
    # In each round `c` gets what `b` was left with. The lines behind the two copies give `c.pair` no value.
    pair_carried_on!() = begin
        seed!(b, x)
        seed!(c, x)
        for i in 1:n
            copy!(b, a)
            copy!(c, b)
            seed!(a, x + i)
        end
        out = c.pair.high
    end
    pair_carried_into_one!() = begin
        seed!(b, x)
        take!(c, x)
        for i in 1:n
            copy!(b, a)
            copy!(c, b)
            seed!(a, x + i)
        end
        out = low_and_high(c.pair)
    end
    low_between_high!() = begin
        seed!(b, x)
        seed!(c, x)
        for i in 1:n
            copy!(b, a)
            b.pair.low = 1.0
            copy!(c, b)
            seed!(a, x + i)
        end
        out = c.pair.high
    end
    # Built. `b.pair.low` has a value between the two copies, and nothing reads the other field.
    low_between!() = begin
        seed!(b, x)
        seed!(c, x)
        for i in 1:n
            copy!(b, a)
            b.pair.low = 1.0
            copy!(c, b)
            seed!(a, x + i)
        end
        out = c.pair.low
    end
    low_between_into_one!() = begin
        seed!(b, x)
        take!(c, x)
        for i in 1:n
            copy!(b, a)
            b.pair.low = 1.0
            copy!(c, b)
            seed!(a, x + i)
        end
        out = c.pair.low
    end
    # The named tuple is read whole. Refused: `low` is as it was, and no line names it.
    one_field_again!() = begin
        seed!(a, x)
        copy!(b, a)
        b.pair.high = 7.0
        out = low_and_high(b.pair)
    end
    # Built. Each field has a value again.
    both_fields_again!() = begin
        seed!(a, x)
        copy!(b, a)
        b.pair.high = 7.0
        b.pair.low = 1.0
        out = low_and_high(b.pair)
    end
    pair_again!() = begin
        seed!(a, x)
        copy!(b, a)
        seed!(b, 10 * x)
        out = low_and_high(b.pair)
    end
end
@traceable low_and_high(p) = p.low + p.high
# A named tuple with another one inside, read whole after an update has made it again.
@kernel nests_pair(total) = begin
    nest!(x) = begin
        total += x
        pair = (; low=x, inner=(; high=3 * x))
    end
end
@kernel holds_nested_pairs(sum_a, sum_b, x, out) = begin
    a = nests_pair(sum_a)
    b = nests_pair(sum_b)
    nested_again!() = begin
        nest!(a, x)
        copy!(b, a)
        nest!(b, 10 * x)
        out = low_and_inner(b.pair)
    end
    # Refused: `low` is as it was.
    nested_in_part!() = begin
        nest!(a, x)
        copy!(b, a)
        b.pair.inner.high = 7.0
        out = low_and_inner(b.pair)
    end
end
@traceable low_and_inner(p) = p.low + p.inner.high
# The same one state further in.
@kernel holds_inner_seeds(total) = begin
    inner = seeds(total)
    seed_inner!(x) = begin
        seed!(inner, x)
    end
end
@kernel holds_seeds_deep(sum_a, sum_b, x, out) = begin
    a = holds_inner_seeds(sum_a)
    b = holds_inner_seeds(sum_b)
    read_deep!() = begin
        seed_inner!(a, x)
        out = a.inner.pair.high
    end
    written_deep!() = begin
        seed_inner!(a, x)
        a.inner.pair.high = 7.0
        out = a.inner.pair.high + a.inner.total
    end
    copied_deep!() = begin
        seed_inner!(a, x)
        seed_inner!(b, 10 * x)
        copy!(b, a)
        out = b.inner.pair.high
    end
    renamed_deep!() = begin
        seed_inner!(a, x)
        snap = a
        seed_inner!(a, 10 * x)
        out = snap.inner.pair.high
    end
    use!(m) = begin
        seed_inner!(m, 3 * x)
        out = m.inner.pair.high + m.inner.total
    end
    told_deep!() = begin
        seed_inner!(a, x)
        use!(a)
    end
    # Refused: only `a` has the named tuple.
    from_seeded_deep!() = begin
        seed_inner!(a, x)
        copy!(b, a)
        out = b.inner.pair.high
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
# A free update has the name of an argument that it assigns to itself. It writes a field and then gives the name another
# factor.
@kernel rescales_free!(t, r) = begin
    r.factors = 2 * r.factors
    low = sum(diag(r.factors))
    r = cholesky(Symmetric(2 * t.A))
    t.out = low + logdet(r)
end
@kernel rescales_free_left_out!(t; r=t.F) = begin
    r.factors = 2 * r.factors
    low = sum(diag(r.factors))
    r = cholesky(Symmetric(2 * t.A))
    t.out = low + logdet(r)
end
# Built: the new factor has a name of its own.
@kernel rescales_free_advised!(t, r) = begin
    r.factors = 2 * r.factors
    mine = cholesky(Symmetric(2 * t.A))
    t.out = logdet(mine)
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
    # Built. `r` is what the update was told: the field is written by another name than `r`.
    keeps_told!(r) = begin
        rescale!(m)
        out = sum(diag(r.factors))
    end
    told_beside!() = begin
        keeps_told!(F)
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
    # Built. The update writes a field of the caller's factor, as it does without the step beside it.
    rescale_by!(r, k) = begin
        r.factors = k * r.factors
    end
    note!() = begin
        out = 1.0
        return 3.0
    end
    beside_a_step!() = begin
        rescale_by!(F, note!())
        out = sum(diag(F.factors))
    end
    # The step gives the factor another value, and the update writes into the one of before it.
    grow!() = begin
        A = 4 * A
        return 3.0
    end
    beside_its_step!() = begin
        rescale_by!(F, grow!())
        out = sum(diag(F.factors))
    end
    # The method writes a field of its own copy and then gives the name of the argument another factor.
    rescaled_own(r) = begin
        r.factors = 2 * r.factors
        low = sum(diag(r.factors))
        r = cholesky(Symmetric(2 * A))
        return low + logdet(r)
    end
    rescaled_left_out(; r=F) = begin
        r.factors = 2 * r.factors
        low = sum(diag(r.factors))
        r = cholesky(Symmetric(2 * A))
        return low + logdet(r)
    end
    own_told!() = begin
        out = rescaled_own(F)
    end
    own_left_out!() = begin
        out = rescaled_left_out()
    end
    # Built. The name of the method says that it changes what it is given, and the new factor has a name of its own.
    rescale_and_read!(r) = begin
        r.factors = 2 * r.factors
        mine = cholesky(Symmetric(2 * A))
        out = logdet(mine)
    end
    own_advised!() = begin
        rescale_and_read!(F)
        out += sum(diag(F.factors))
    end
    free_told!() = begin
        rescales_free!(__self__, F)
        out += sum(diag(F.factors))
    end
    free_left_out!() = begin
        rescales_free_left_out!(__self__)
        out += sum(diag(F.factors))
    end
    free_advised!() = begin
        rescales_free_advised!(__self__, F)
        out += sum(diag(F.factors))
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
# The same factor in updates whose first line writes its field, so that no line of the method has read the field before.
# Julia takes `r.factors .= v`, which writes the matrix that the caller's factor holds, and no `r.factors = v`.
@kernel rescales_default!(t; r=t.F) = begin
    r.factors .= 2 .* r.factors
end
@kernel replaces_default!(t; r=t.F) = begin
    r.factors .= 2 .* t.A
end
@kernel writes_factor(A, out) = begin
    F = cholesky(Symmetric(A))
    m = rescales(F)
    rescale_left_out!(; r=F) = begin
        r.factors .= 2 .* r.factors
    end
    rescale_told!(r) = begin
        r.factors .= 2 .* r.factors
    end
    # The same without a read of the field.
    replace_left_out!(; r=F) = begin
        r.factors .= 2 .* A
    end
    replace_told!(r) = begin
        r.factors .= 2 .* A
    end
    hand_on!(; r=F) = begin
        rescale_told!(r)
    end
    left_out!() = begin
        rescale_left_out!()
        out = sum(diag(F.factors))
    end
    told!() = begin
        rescale_told!(F)
        out = sum(diag(F.factors))
    end
    replaced_left_out!() = begin
        replace_left_out!()
        out = sum(diag(F.factors))
    end
    replaced_told!() = begin
        replace_told!(F)
        out = sum(diag(F.factors))
    end
    replaced_free!() = begin
        replaces_default!(__self__)
        out = sum(diag(F.factors))
    end
    handed_on!() = begin
        hand_on!()
        out = sum(diag(F.factors))
    end
    free!() = begin
        rescales_default!(__self__)
        out = sum(diag(F.factors))
    end
    # `r` is what the update was told, and the field is written by another name than `r`.
    keep_told!(r) = begin
        rescale!(m)
        out = sum(diag(r.factors))
    end
    kept!() = begin
        keep_told!(F)
    end
    keep_left_out!(; r=F) = begin
        rescale!(m)
        out = sum(diag(r.factors))
    end
    kept_left_out!() = begin
        keep_left_out!()
    end
    # The update has a copy under the name, and gives the name another factor.
    renew!(; r=F) = begin
        r = cholesky(Symmetric(2 * A))
        out = logdet(r)
    end
    renewed!() = begin
        renew!()
        out += sum(diag(F.factors))
    end
    # A line writes a field under the name, and another line gives the name another factor. In Julia the first is the
    # caller's and the second is not, and one name of the build cannot stand for both.
    renew_written!(r) = begin
        r.factors .= 2 .* A
        r = cholesky(Symmetric(2 * A))
        out = logdet(r)
    end
    renew_before!(r) = begin
        r = cholesky(Symmetric(2 * A))
        r.factors .= 2 .* A
        out = sum(diag(r.factors))
    end
    renew_written_left_out!(; r=F) = begin
        r.factors .= 2 .* A
        r = cholesky(Symmetric(2 * A))
        out = logdet(r)
    end
    renew_handed!(r) = begin
        replace_told!(r)
        r = cholesky(Symmetric(2 * A))
        out = logdet(r)
    end
    # Built: the new factor has a name of its own.
    renew_apart!(r) = begin
        r.factors .= 2 .* A
        mine = cholesky(Symmetric(2 * A))
        out = logdet(mine)
    end
    renew_apart_left_out!(; r=F) = begin
        r.factors .= 2 .* A
        mine = cholesky(Symmetric(2 * A))
        out = logdet(mine)
    end
    # The other factor goes to the state's own name, for which the argument stands. In Julia `r` is still the factor that
    # the caller gave.
    moves_on!(r) = begin
        r.factors .= 2 .* A
        F = cholesky(Symmetric(2 * A))
        out = sum(diag(r.factors))
    end
    moves_on_left_out!(; r=F) = begin
        r.factors .= 2 .* A
        F = cholesky(Symmetric(2 * A))
        out = sum(diag(r.factors))
    end
    moves_on_first!(r) = begin
        F = cholesky(Symmetric(2 * A))
        r.factors .= 2 .* A
        out = sum(diag(F.factors))
    end
    moves_on_below!(r) = begin
        r.factors .= 2 .* A
        starts_anew!()
        out = sum(diag(r.factors))
    end
    moves_on_with_two!(r) = begin
        r.factors .= 2 .* A
        F, out = cholesky(Symmetric(2 * A)), 1.0
        out *= sum(diag(r.factors))
    end
    moves_on_by_state!(s, r) = begin
        r.factors .= 2 .* A
        s.F = cholesky(Symmetric(2 * A))
        out = sum(diag(r.factors))
    end
    moves_on_in_arm!(r) = begin
        r.factors .= 2 .* A
        if out < 1.0
            F = cholesky(Symmetric(2 * A))
        end
        out = sum(diag(r.factors))
    end
    starts_anew!() = begin
        F = cholesky(Symmetric(2 * A))
    end
    # The default of an argument does it, after the call has given `r`.
    anew!() = begin
        F = cholesky(Symmetric(2 * A))
        size = logdet(F)
        return size
    end
    writes_by_default!(r; t=anew!()) = begin
        r.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    writes_before_default!(; r=F, t=anew!()) = begin
        r.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    # Built where the call leaves `r` out: its default then names the new factor, as in Julia.
    writes_after_default!(; t=anew!(), r=F) = begin
        r.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    # The default of `q` names `r`, which is the factor of the call, and the step stands between the two.
    writes_second_name!(r; t=anew!(), q=r) = begin
        q.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    writes_second_default!(; r=F, t=anew!(), q=r) = begin
        q.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    # Built where the call leaves `r` out: `r` and `q` name the new factor.
    writes_both_after!(; t=anew!(), r=F, q=r) = begin
        q.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    # Built: a field of a state is read where the default runs, so `q` is the new factor.
    writes_field_of_state!(s; t=anew!(), q=s.F) = begin
        q.factors .= 2 .* A
        out = t + sum(diag(F.factors))
    end
    # Refused: the body gives the state another factor after that.
    renews_field_of_state!(s; t=anew!(), q=s.F) = begin
        q.factors .= 2 .* A
        s.F = cholesky(Symmetric(3 * A))
        out = t + sum(diag(q.factors))
    end
    # `F` follows from `A`, and `r` is the factor of the call.
    follows!(r) = begin
        r.factors .= 2 .* A
        A = 3 * A
        out = sum(diag(r.factors))
    end
    follows_first!(r) = begin
        A = 3 * A
        r.factors .= 2 .* A
        out = sum(diag(F.factors))
    end
    # Built: the state's name has the new factor once the update is over.
    writes_and_reads!(r) = begin
        r.factors .= 2 .* A
        out = sum(diag(r.factors))
    end
    # Built: only the first line reads the argument, and nothing writes a field of it.
    reads_and_moves_on!(r) = begin
        out = logdet(r)
        F = cholesky(Symmetric(2 * A))
    end
    # Built: the update writes no field of `r`, so it has the value of the call under that name.
    moves_on_and_reads!(r) = begin
        F = cholesky(Symmetric(2 * A))
        out = sum(diag(r.factors))
    end
    moved_on!() = begin
        moves_on!(F)
    end
    moved_on_left_out!() = begin
        moves_on_left_out!()
    end
    moved_on_first!() = begin
        moves_on_first!(F)
    end
    moved_on_below!() = begin
        moves_on_below!(F)
    end
    moved_on_with_two!() = begin
        moves_on_with_two!(F)
    end
    moved_on_by_state!() = begin
        moves_on_by_state!(__self__, F)
    end
    moved_on_in_arm!() = begin
        moves_on_in_arm!(F)
    end
    defaulted!() = begin
        writes_by_default!(F)
    end
    defaulted_before!() = begin
        writes_before_default!()
    end
    defaulted_given!() = begin
        writes_after_default!(; r=F)
    end
    defaulted_after!() = begin
        writes_after_default!()
    end
    second_named!() = begin
        writes_second_name!(F)
    end
    second_defaulted!() = begin
        writes_second_default!()
    end
    both_given!() = begin
        writes_both_after!(; r=F)
    end
    both_after!() = begin
        writes_both_after!()
    end
    of_state!() = begin
        writes_field_of_state!(__self__)
    end
    of_state_renewed!() = begin
        renews_field_of_state!(__self__)
    end
    followed!() = begin
        follows!(F)
    end
    followed_first!() = begin
        follows_first!(F)
    end
    followed_after!() = begin
        writes_and_reads!(F)
        A = 3 * A
        out += logdet(F)
    end
    moved_on_after!() = begin
        writes_and_reads!(F)
        F = cholesky(Symmetric(2 * A))
        out += logdet(F)
    end
    read_and_moved_on!() = begin
        reads_and_moves_on!(F)
        out += logdet(F)
    end
    moved_on_and_read!() = begin
        moves_on_and_reads!(F)
        out += logdet(F)
    end
    written_renewed!() = begin
        renew_written!(F)
        out += sum(diag(F.factors))
    end
    before_renewed!() = begin
        renew_before!(F)
        out += sum(diag(F.factors))
    end
    left_out_renewed!() = begin
        renew_written_left_out!()
        out += sum(diag(F.factors))
    end
    handed_renewed!() = begin
        renew_handed!(F)
        out += sum(diag(F.factors))
    end
    apart_renewed!() = begin
        renew_apart!(F)
        out += sum(diag(F.factors))
    end
    apart_left_out_renewed!() = begin
        renew_apart_left_out!()
        out += sum(diag(F.factors))
    end
    # Methods without `!`.
    rescaled(r) = begin
        r.factors = 2 * r.factors
        return sum(diag(r.factors))
    end
    rescaled_left_out(; r=F) = begin
        r.factors = 2 * r.factors
        return sum(diag(r.factors))
    end
    rescaled_own() = begin
        F.factors = 2 * F.factors
        return sum(diag(F.factors))
    end
    # Built: the new matrix has a name of its own.
    rescaled_apart(r) = begin
        scaled = 2 * r.factors
        return sum(diag(scaled))
    end
    # Refused as `rescaled` is, also where a line has read the field before.
    rescaled_after(r) = begin
        low = sum(diag(r.factors))
        r.factors = 2 * r.factors
        return low + sum(diag(r.factors))
    end
    plain_apart!() = begin
        out = rescaled_apart(F) + sum(diag(F.factors))
    end
    plain_after!() = begin
        out = rescaled_after(F)
    end
    plain_told!() = begin
        out = rescaled(F)
    end
    plain_left_out!() = begin
        out = rescaled_left_out()
    end
    plain_own!() = begin
        out = rescaled_own()
    end
end
# A function of the module makes the factor. Without `hints` the build learns only at its end what `F` holds, by the line
# `r = ...` of `renew_written!`.
@traceable factor_of(A) = cholesky(Symmetric(A))
@kernel writes_made_factor(A, out) = begin
    F = factor_of(A)
    renew_written!(r) = begin
        r.factors .= 2 .* A
        r = cholesky(Symmetric(2 * A))
        out = logdet(r)
    end
    renew_apart!(r) = begin
        r.factors .= 2 .* A
        mine = cholesky(Symmetric(2 * A))
        out = logdet(mine)
    end
    moves_on!(r) = begin
        r.factors .= 2 .* A
        F = cholesky(Symmetric(2 * A))
        out = sum(diag(r.factors))
    end
    moved_on!() = begin
        moves_on!(F)
    end
    written_renewed!() = begin
        renew_written!(F)
        out += sum(diag(F.factors))
    end
    apart_renewed!() = begin
        renew_apart!(F)
        out += sum(diag(F.factors))
    end
end
# `U`, `L` and `UL` are no fields of a factor. Julia computes them from `factors`, and `F.U` is a view of that matrix here.
@kernel writes_view_free!(s; r=s.F) = begin
    r.U .= 2 .* r.U
end
# An input has the name of the value that the function of `bindings` gives. Its example is that of another value.
@kernel writes_opaque_view!(s) = begin
    lent = opaque_factor(s.A)
    lent.U .= 2 .* lent.U
    s.out = sum(diag(lent.factors))
end
@kernel writes_opaque_factor!(s) = begin
    lent = opaque_factor(s.A)
    lent.factors .= 2 .* s.A
    s.out = sum(diag(lent.factors))
end
@kernel reads_opaque_view!(s) = begin
    lent = opaque_factor(s.A)
    lent.factors .= 2 .* s.A
    s.out = sum(diag(lent.U))
end
@kernel writes_opaque_v!(s) = begin
    lent = opaque_factor(s.A)
    lent.V .= 2 .* s.A
    s.out = sum(diag(lent.Vt))
end
@kernel writes_opaque_vt!(s) = begin
    lent = opaque_factor(s.A)
    lent.Vt .= 2 .* s.A
    s.out = sum(diag(lent.Vt))
end
@kernel writes_opaque_svd!(s) = begin
    lent = opaque_factor(s.A)
    lent.U .= 2 .* lent.U
    s.out = sum(diag(lent.Vt))
end
# The build sees `n` in an arm that no run takes.
@kernel writes_opaque_arm!(s) = begin
    lent = opaque_factor(s.A)
    if s.out > 0
        s.out = lent.n
    else
        lent.U .= 2 .* lent.U
        s.out = sum(diag(lent.factors))
    end
end
@kernel writes_opaque_part!(s) = begin
    lent = opaque_factor(s.A)
    lent.U.data .= 2 .* s.A
    s.out = sum(diag(lent.factors))
end
# `p` of a pivoted Cholesky factor is its field `piv`.
@kernel writes_opaque_p!(s) = begin
    lent = opaque_factor(s.A)
    lent.p .= 3 .- lent.p
    s.out = 1.0 * lent.piv[1]
end
@kernel writes_opaque_piv!(s) = begin
    lent = opaque_factor(s.A)
    lent.piv .= 3 .- lent.piv
    s.out = 1.0 * lent.p[1]
end
# `H` of a Hessenberg factor is a field, and its memory is that of `factors`.
@kernel writes_opaque_h!(s) = begin
    lent = opaque_factor(s.A)
    lent.H .= 2 .* lent.H
    s.out = sum(diag(lent.factors))
end
@kernel writes_opaque_h_alone!(s) = begin
    lent = opaque_factor(s.A)
    lent.H .= 2 .* lent.H
    s.out = sum(diag(lent.H))
end
# No factor has a field `n`.
@kernel writes_opaque_u!(s) = begin
    lent = opaque_factor(s.A)
    lent.n = s.out + 5
    lent.U .= 2 .* s.A
    s.out = sum(diag(lent.U)) + lent.n
end
# The same with names that no input has.
@kernel writes_drawn_view!(s) = begin
    drawn = opaque_factor(s.A)
    drawn.U .= 2 .* drawn.U
    s.out = sum(diag(drawn.factors))
end
@kernel reads_drawn_view!(s) = begin
    drawn = opaque_factor(s.A)
    drawn.factors .= 2 .* s.A
    s.out = sum(diag(drawn.U))
end
@kernel holds_a_factor(A) = begin
    F = cholesky(Symmetric(A))
    grow!() = begin
        A = 2 * A
    end
end
@kernel writes_view(A, out, lent) = begin
    F = cholesky(Symmetric(A))
    kept = holds_a_factor(A)
    view_told!(r) = begin
        r.U .= 2 .* r.U
    end
    view_left_out!(; r=F) = begin
        r.U .= 2 .* r.U
    end
    scaled!() = begin
        F.U .= 2 .* F.U
        out = sum(diag(F.factors))
    end
    given!() = begin
        F.U .= UpperTriangular(A)
        out = sum(diag(F.factors))
    end
    row!() = begin
        F.U[1, :] .= A[1, :]
        out = sum(diag(F.factors))
    end
    told!() = begin
        view_told!(F)
        out = sum(diag(F.factors))
    end
    left_out!() = begin
        view_left_out!()
        out = sum(diag(F.factors))
    end
    free!() = begin
        writes_view_free!(__self__)
        out = sum(diag(F.factors))
    end
    in_arm!() = begin
        if out > 0
            F.U .= 2 .* F.U
        end
        out = sum(diag(F.factors))
    end
    after_field!() = begin
        F.factors .= 2 .* A
        F.U .= UpperTriangular(A)
        out = sum(diag(F.factors))
    end
    # Nothing reads the matrix after the write.
    read_alone!() = begin
        F.U .= 2 .* F.U
        out = sum(diag(F.U))
    end
    unread!() = begin
        F.U .= 2 .* F.U
        out = 1.0
    end
    # In Julia 1.12 and before `F.L` is a copy of what `factors` has here, and in 1.13 a view of it.
    lower!() = begin
        F.L .= 2 .* F.L
        out = sum(diag(F.factors))
    end
    either!() = begin
        F.UL .= 2 .* F.UL
        out = sum(diag(F.factors))
    end
    own!() = begin
        mine = cholesky(Symmetric(A))
        mine.U .= 2 .* mine.U
        out = sum(diag(mine.factors))
    end
    held!() = begin
        kept.F.U .= UpperTriangular(A)
        out = sum(diag(kept.F.factors))
    end
    packed!() = begin
        pack = (; F=cholesky(Symmetric(A)), n=1.0)
        pack.F.U .= UpperTriangular(A)
        out = sum(diag(pack.F.factors))
    end
    into_part!() = begin
        F.U.data .= 2 .* A
        out = sum(diag(F.factors))
    end
    opaque!() = begin
        writes_opaque_view!(__self__)
    end
    opaque_arm!() = begin
        writes_opaque_arm!(__self__)
    end
    opaque_part!() = begin
        writes_opaque_part!(__self__)
    end
    opaque_p!() = begin
        writes_opaque_p!(__self__)
    end
    opaque_piv!() = begin
        writes_opaque_piv!(__self__)
    end
    opaque_h!() = begin
        writes_opaque_h!(__self__)
    end
    opaque_h_alone!() = begin
        writes_opaque_h_alone!(__self__)
    end
    opaque_vt!() = begin
        writes_opaque_vt!(__self__)
    end
    opaque_svd!() = begin
        writes_opaque_svd!(__self__)
    end
    # Built: what the refusals of the updates above say to write.
    by_field!() = begin
        F.factors .= 2 .* F.factors
        out = sum(diag(F.factors))
    end
    by_field_upper!() = begin
        F.factors .= 2 .* F.factors
        out = sum(diag(UpperTriangular(F.factors)))
    end
    own_by_field!() = begin
        mine = cholesky(Symmetric(A))
        mine.factors .= 2 .* mine.factors
        out = sum(diag(mine.factors))
    end
    held_by_field!() = begin
        kept.F.factors .= 2 .* A
        out = sum(diag(kept.F.factors))
    end
    packed_by_field!() = begin
        pack = (; F=cholesky(Symmetric(A)), n=1.0)
        pack.F.factors .= 2 .* A
        out = sum(diag(pack.F.factors))
    end
    opaque_by_field!() = begin
        writes_opaque_factor!(__self__)
    end
    opaque_reversed!() = begin
        reads_opaque_view!(__self__)
    end
    opaque_v!() = begin
        writes_opaque_v!(__self__)
    end
    opaque_u!() = begin
        writes_opaque_u!(__self__)
    end
    drawn!() = begin
        writes_drawn_view!(__self__)
    end
    drawn_reversed!() = begin
        reads_drawn_view!(__self__)
    end
end
# An ordinary named tuple from a function of this module, and from one of `bindings`, under the name of an input.
stats_of(A; n=1.0) = (; mu=copy(A), n)
stats_after(r) = (; mu=2 .* r.mu, r.n)
stats_of_matrix(x, y) = y isa Matrix ? stats_of(x) : nothing
@kernel stats_by_module!(s) = begin
    lent = stats_of(s.A)
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
@kernel stats_by_keyword!(s) = begin
    lent = stats_of(s.A; n=2.0)
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
@kernel stats_by_choice!(s) = begin
    lent = s.out > 0 ? stats_of(s.A) : stats_of(2 .* s.A)
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
@kernel stats_after_rounds!(s) = begin
    lent = stats_of(s.A)
    for k in 1:3
        lent = stats_after(lent)
    end
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
# `held` is the name of an input as well, and the call takes it twice.
@kernel stats_by_binding!(s) = begin
    held = opaque_copy(s.A)
    lent = opaque_stats(held, held)
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
# Julia knows what these two calls return, and the build does not ask it: neither calls a function by its name.
const makers_of_stats = (stats_of,)
@kernel stats_by_text!(s) = begin
    lent = (x -> stats_of(x))(s.A)
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
@kernel stats_by_entry!(s) = begin
    lent = makers_of_stats[1](s.A)
    lent.mu .= 2 .* lent.mu
    s.out = sum(diag(lent.mu)) + lent.n
end
@kernel drawn_by_text!(s) = begin
    drawn = (x -> stats_of(x))(s.A)
    drawn.mu .= 2 .* drawn.mu
    s.out = sum(diag(drawn.mu)) + drawn.n
end
@kernel drawn_by_entry!(s) = begin
    drawn = makers_of_stats[1](s.A)
    drawn.mu .= 2 .* drawn.mu
    s.out = sum(diag(drawn.mu)) + drawn.n
end
@kernel stats_or_factor!(s) = begin
    lent = s.out > 0 ? stats_of(s.A) : cholesky(Symmetric(s.A))
    lent.mu .= 2 .* s.A
    s.out = sum(diag(lent.mu))
end
@kernel gives_stats(A, out, lent, held) = begin
    by_module!() = begin
        stats_by_module!(__self__)
    end
    by_keyword!() = begin
        stats_by_keyword!(__self__)
    end
    by_choice!() = begin
        stats_by_choice!(__self__)
    end
    after_rounds!() = begin
        stats_after_rounds!(__self__)
    end
    by_binding!() = begin
        stats_by_binding!(__self__)
    end
    or_factor!() = begin
        stats_or_factor!(__self__)
    end
    by_text!() = begin
        stats_by_text!(__self__)
    end
    by_entry!() = begin
        stats_by_entry!(__self__)
    end
    by_text_named!() = begin
        drawn_by_text!(__self__)
    end
    by_entry_named!() = begin
        drawn_by_entry!(__self__)
    end
end
# What a method returns has the name `result` in the build.
@kernel returns_a_factor(A, out, result) = begin
    factor_of(A) = opaque_factor(A)
    go!() = begin
        q = factor_of(A)
        q.U .= 2 .* q.U
        out = sum(diag(q.factors))
    end
end
# The factor is an input, and so are a complex number and a range.
@kernel takes_factor(F, z, r, out) = begin
    rescale_told!(a) = begin
        a.factors .= 2 .* a.factors
    end
    traced!() = begin
        out = sum(diag(F.factors))
    end
    rescaled!() = begin
        rescale_told!(F)
        out = sum(diag(F.factors))
    end
    misspelled!() = begin
        out = sum(diag(F.factorz))
    end
    part_of_number!() = begin
        z.re = 3.0
        out = z.re
    end
    part_of_range!() = begin
        r.start = 3.0
        out = r.start
    end
end
# A free update that gives the name of its argument a named tuple with other fields and reads it after.
@kernel widen_told!(s, r) = begin
    r = (; mu=r.mu + 1.0, n=r.n, extra=1.0)
    s.out = r.mu + r.extra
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
    # The same assignment under a condition that the run decides.
    widen_if!(r) = begin
        if out > 0.0
            r = (; mu=r.mu + 1.0, n=r.n, extra=1.0)
        end
        out = r.mu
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
    # Told a named tuple that the call itself made: one that is written in the call, and a copy. Nobody else holds it.
    more_of_literal!() = begin
        widen!((; mu=5.0, n=3.0))
    end
    more_of_copy!() = begin
        widen!(copy(stats))
    end
    # The same literal under a name of the text is the caller's.
    more_of_named!() = begin
        named = (; mu=5.0, n=3.0)
        widen!(named)
    end
    fewer_of_copy!() = begin
        clear!(copy(stats))
    end
    more_if_of_copy!() = begin
        widen_if!(copy(stats))
    end
end
# A named tuple that the call itself made takes one with the same fields under a condition that the run decides: the
# fields are written where the run takes the line. `same_told_if!` is the free update, and `same_if!` the update of a
# state. No method of `settles_copy` hands `stats` on by its name, writes a field of it or assigns it a named tuple, so
# the build holds `stats`, and a copy of it, as one value.
@kernel same_told_if!(s, r) = begin
    if s.out > 0.0
        r = (; mu=0.0, n=r.n)
    end
    s.out = r.mu + r.n
end
@kernel settles_copy(stats, out) = begin
    same_if!(r) = begin
        if out > 0.0
            r = (; mu=0.0, n=r.n)
        end
        out = r.mu + r.n
    end
    of_copy!() = begin
        same_if!(copy(stats))
    end
    of_literal!() = begin
        same_if!((; mu=5.0, n=3.0))
    end
    free_of_copy!() = begin
        same_told_if!(__self__, copy(stats))
    end
    free_of_literal!() = begin
        same_told_if!(__self__, (; mu=5.0, n=3.0))
    end
end
# The call makes a named tuple whose field `on` is fixed when the method is built, by a table of `constants`. The line of
# the update gives `on` a value of the run, as every literal of an update is, and nothing reads the name after it.
@kernel switches_off(table, out) = begin
    switch_off!(r) = begin
        r = (; mu=0.0, on=false)
    end
    unread_of_fixed!() = begin
        switch_off!((; mu=5.0, on=table.on))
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
    # The input is read whole after it.
    fewer_then_whole!() = begin
        clear!(stats)
        out = mean_of(stats)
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
    # Told a named tuple that the call itself made and of which the build knows the fields: one that is written in the
    # call, and a copy. `more_of_named!` has the same literal under a name of the text, which makes it the caller's.
    more_of_literal!() = begin
        widen!((; mu=5.0, n=3.0))
    end
    more_of_copy!() = begin
        widen!(copy(stats))
    end
    more_of_named!() = begin
        named = (; mu=5.0, n=3.0)
        widen!(named)
    end
    fewer_of_literal!() = begin
        clear!((; mu=5.0, n=3.0))
    end
    widen_if!(r) = begin
        if out > 0.0
            r = (; mu=r.mu + 1.0, n=r.n, extra=1.0)
        end
        out = r.mu
    end
    more_if_of_literal!() = begin
        widen_if!((; mu=5.0, n=3.0))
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
# An update that gives the name of its argument the fields that it was told, with another value in `n`. The tests fix
# `n` of `stats` with `constants`, so the build holds `stats` as a record and `n` is no quantity of the run. `seen` is one.
@kernel recounts(stats, seen, out) = begin
    fix_again!(r) = begin
        r = (; mu=0.0, n=4)
    end
    count_again!(r) = begin
        r = (; mu=0.0, n=seen)
    end
    fixed!() = begin
        fix_again!(stats)
        out = stats.mu
    end
    counted!() = begin
        count_again!(stats)
        out = stats.mu
    end
end
# An update that is told a named tuple of which the build knows no fields, and assigns the name of its argument. An
# equation of the state makes `stats`, as in `holds_computed`. `reset!` and the free update `reset_told!` read the name
# after the assignment, and `forget!` does not. `made!` tells `reset!` what a function returned in the call itself,
# and `free_made!` tells it to the free update `widen_told!`. `free_literal!` tells that one a named tuple that is
# written in the call, of which the build knows the fields.
@kernel reset_told!(s, r) = begin
    r = (; mu=0.0, n=r.n)
    s.out = r.mu
end
# The same assignment under a condition that the run decides, with a read after it.
@kernel reset_told_if!(s, r) = begin
    if s.x > 0
        r = (; mu=0.0, n=r.n)
    end
    s.out = r.mu
end
@kernel resets_computed(x, out) = begin
    stats = moments_of(x)
    reset!(r) = begin
        r = (; mu=0.0, n=r.n)
        out = r.mu
    end
    forget!(r) = begin
        r = (; mu=0.0, n=r.n)
    end
    go!() = begin
        reset!(stats)
    end
    free!() = begin
        reset_told!(__self__, stats)
    end
    unread!() = begin
        forget!(stats)
        out = stats.mu
    end
    made!() = begin
        reset!(moved_mean(stats))
    end
    free_made!() = begin
        widen_told!(__self__, moved_mean(stats))
    end
    free_literal!() = begin
        widen_told!(__self__, (; mu=5.0, n=3.0))
    end
    # The assignment under a condition that the run decides, told what a function returned in the call itself.
    reset_if!(r) = begin
        if x > 0
            r = (; mu=0.0, n=r.n)
        end
        out = r.mu
    end
    made_if!() = begin
        reset_if!(moved_mean(stats))
    end
    free_made_if!() = begin
        reset_told_if!(__self__, moved_mean(stats))
    end
end
# The same where an input of the state has nothing to do with the value but its name: `stats` of `hand_on!` is what a
# function returned, and so is `result`, which is what the build calls the value that `summed` returns.
@traceable spread_of(x) = (; mu=2 * x, n=x, var=x * x)
@kernel hands_on_wider(result, x, out) = begin
    summed(u) = begin
        return spread_of(u)
    end
    reset!(r) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    reset_all!(r) = begin
        r = (; mu=0.0, n=1.0, var=out)
        out = r.mu
    end
    go!() = begin
        made = summed(x)
        reset!(made)
    end
    all!() = begin
        made = summed(x)
        reset_all!(made)
        out += made.n
    end
end
@kernel reset_whole!(t, r) = begin
    r = (; mu=0.0, n=1.0)
    t.out = r.mu
end
@kernel hand_on!(t, v) = begin
    stats = moments_of(v)
    reset_whole!(t, stats)
end
# An update that leaves out an argument whose default names such a value, with an input that shares its name and
# without one.
@kernel resets_by_default(result, x, out) = begin
    summed(u) = begin
        return moments_of(u)
    end
    reset!(; r=made) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    go!() = begin
        made = summed(x)
        reset!()
        out += made.mu
    end
end
# Methods without `!` that write into an argument and assign its name as well. The name is the method's own, and starts with a
# copy of what the call gave.
@kernel writes_own_argument(x, v, out) = begin
    halved(r) = begin
        r.mu = 0.0
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    halved_left_out(; r=made) = begin
        r.mu = 0.0
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    halved_onto(r, from) = begin
        copy!(r, from)
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    halved_spread(r, from) = begin
        r .= from
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    zero_it!(a) = begin
        a.mu = 0.0
    end
    halved_by_update(r) = begin
        zero_it!(r)
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    onto_it!(a, from) = begin
        copy!(a, from)
    end
    halved_by_copy(r, from) = begin
        onto_it!(r, from)
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    halved_in_arm(r) = begin
        if r.n > 0.5
            r.mu = 0.0
        end
        low = r.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    # `copy!` finds the fields of `r`, so an update that is handed the name afterwards is handed the method's copy itself.
    empty_it!(a) = begin
        a = (; mu=0.0, n=a.n)
    end
    refill_it!(a) = begin
        a = moments_of(5.0)
    end
    halved_by_value(r) = begin
        kept = (; mu=0.0, n=0.0)
        copy!(kept, r)
        empty_it!(r)
        low = r.mu + kept.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    halved_by_result(r) = begin
        kept = (; mu=0.0, n=0.0)
        copy!(kept, r)
        refill_it!(r)
        low = r.mu + kept.mu
        r = (; mu=1.0, n=1.0)
        return low + r.mu
    end
    # The name has another value after the first arm alone.
    halved_after_arm(r) = begin
        if r.n > 5.0
            r = moments_of(r.n)
        end
        r.mu = 0.0
        return r.mu + r.n
    end
    halved_beside_arm(r) = begin
        low = r.n
        if r.n > 5.0
            r = moments_of(r.n)
            low = r.mu
        else
            r.mu = 0.0
            low = r.mu
        end
        return low
    end
    # Here the write comes after the line that gives the name a value of its own.
    own_first(r) = begin
        r = moments_of(r.n)
        r.mu = 0.0
        return r.mu + r.n
    end
    own_by_value(r) = begin
        r = (; mu=1.0, n=r.n)
        empty_it!(r)
        return r.mu + r.n
    end
    own_in_arm(r) = begin
        low = r.mu
        if r.n > 0.5
            r = moments_of(2 * r.n)
            r.mu = 0.0
            low = r.mu + r.n
        end
        return low
    end
    own_in_both(r) = begin
        if r.n > 0.5
            r = moments_of(2 * r.n)
        else
            r = moments_of(r.n)
        end
        r.mu = 0.0
        return r.mu + r.n
    end
    own_under_name(r) = begin
        mine = (; r..., mu=0.0)
        return mine.mu + mine.n
    end
    # An array. The method has a copy of it, as every update has.
    entry_of(r) = begin
        r[1] = 0.0
        low = sum(r)
        r = 2 .* r
        return low + sum(r)
    end
    copy_of(r, from) = begin
        copy!(r, from)
        low = sum(r)
        r = 2 .* r
        return low + sum(r)
    end
    spread_over(r, from) = begin
        r .= from
        low = sum(r)
        r = 2 .* r
        return low + sum(r)
    end
    field!() = begin
        made = moments_of(x)
        out = halved(made)
        out += made.mu
    end
    left_out!() = begin
        made = moments_of(x)
        out = halved_left_out()
        out += made.mu
    end
    onto!() = begin
        made = moments_of(x)
        other = moments_of(3 * x)
        out = halved_onto(made, other)
        out += made.mu
    end
    spread!() = begin
        made = moments_of(x)
        other = moments_of(3 * x)
        out = halved_spread(made, other)
        out += made.mu
    end
    by_update!() = begin
        made = moments_of(x)
        out = halved_by_update(made)
        out += made.mu
    end
    by_copy!() = begin
        made = moments_of(x)
        other = moments_of(3 * x)
        out = halved_by_copy(made, other)
        out += made.mu
    end
    by_value!() = begin
        made = moments_of(x)
        out = halved_by_value(made)
        out += made.mu
    end
    by_result!() = begin
        made = moments_of(x)
        out = halved_by_result(made)
        out += made.mu
    end
    own_value!() = begin
        made = moments_of(x)
        out = own_by_value(made)
        out += made.mu
    end
    in_arm!() = begin
        made = moments_of(x)
        out = halved_in_arm(made)
        out += made.mu
    end
    after_arm!() = begin
        made = moments_of(x)
        out = halved_after_arm(made)
        out += made.mu
    end
    beside_arm!() = begin
        made = moments_of(x)
        out = halved_beside_arm(made)
        out += made.mu
    end
    first!() = begin
        made = moments_of(x)
        out = own_first(made)
        out += made.mu
    end
    first_in_arm!() = begin
        made = moments_of(x)
        out = own_in_arm(made)
        out += made.mu
    end
    first_in_both!() = begin
        made = moments_of(x)
        out = own_in_both(made)
        out += made.mu
    end
    under_name!() = begin
        made = moments_of(x)
        out = own_under_name(made)
        out += made.mu
    end
    entry!() = begin
        list = 2 .* v
        out = entry_of(list)
        out += list[1]
    end
    copy_array!() = begin
        list = 2 .* v
        out = copy_of(list, v)
        out += list[1]
    end
    spread_array!() = begin
        list = 2 .* v
        out = spread_over(list, v)
        out += list[1]
    end
end
@kernel resets_left_out(x, out) = begin
    reset!(; r=made) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    doubled!(; r=size_made) = begin
        r = 2 * r
        out = r
    end
    # The default of `r` names an argument that the call leaves out as well.
    reset_second!(; q=made, r=q) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu + q.mu
    end
    go!() = begin
        made = moments_of(x)
        reset!()
        out += made.mu
    end
    second!() = begin
        made = moments_of(x)
        reset_second!()
    end
    twice!() = begin
        size_made = total_moment(x)
        doubled!()
        out += size_made
    end
end
@traceable total_moment(x) = moments_of(x).mu + moments_of(x).n
# An update that writes one field of what the default names, itself or in an update that it hands the argument to.
@kernel writes_left_out(stats, x, out) = begin
    kept = moments_of(x)
    reset!(r=made) = begin
        r.mu = 0.0
        out = r.mu
    end
    clear!(q) = begin
        q.mu = 0.0
    end
    hand_on!(; r=made) = begin
        clear!(r)
        out = r.mu
    end
    refill!(; r=made) = begin
        r.mu = 0.0
        r = (; mu=r.mu, n=1.0)
        out = r.mu
    end
    reset_input!(; r=stats) = begin
        r.mu = 0.0
        out = r.mu
    end
    wipe!(; r=made) = begin
        r.mu = 0.0
    end
    left_out!() = begin
        made = moments_of(x)
        reset!()
        out += made.mu
    end
    written_out!() = begin
        made = moments_of(x)
        reset!(made)
        out += made.mu
    end
    handed_on!() = begin
        made = moments_of(x)
        hand_on!()
        out += made.mu
    end
    refilled!() = begin
        made = moments_of(x)
        refill!()
        out += made.mu
    end
    of_input!() = begin
        reset_input!()
        out += stats.mu
    end
    set_n!(a) = begin
        wipe!()
        a.n = 5.0
        out = a.n
    end
    told_too!() = begin
        made = moments_of(x)
        set_n!(made)
        out += made.n
    end
    move!(q) = begin
        x += 1.0
        q.mu = 0.0
    end
    moved!() = begin
        move!(kept)
        out = kept.mu
    end
    peeks_told() = begin
        clear!(made)
        return made.mu
    end
    peeked_told!() = begin
        made = moments_of(x)
        out = peeks_told()
    end
    peeks() = begin
        wipe!()
        return made.mu
    end
    peeked!() = begin
        made = moments_of(x)
        out = peeks()
    end
end
# `made` is written by another name than the one under which the update was told it. What it was told stays, whether the
# build knows the fields of `made` or not. No line here asks for them.
@kernel writes_beside(x, out) = begin
    clear!(r) = begin
        r.mu = 0.0
    end
    by_name!(a) = begin
        made.mu = 0.0
        out = a.mu
    end
    by_argument!(a, r) = begin
        r.mu = 0.0
        out = a.mu
    end
    by_default!(a; r=made) = begin
        r.mu = 0.0
        out = a.mu
    end
    by_update!(a) = begin
        clear!(made)
        out = a.mu
    end
    named!() = begin
        made = moments_of(x)
        by_name!(made)
        out += made.mu
    end
    twice_told!() = begin
        made = moments_of(x)
        by_argument!(made, made)
        out += made.mu
    end
    left_out!() = begin
        made = moments_of(x)
        by_default!(made)
        out += made.mu
    end
    handed!() = begin
        made = moments_of(x)
        by_update!(made)
        out += made.mu
    end
end
# An equation of the state makes `a`, and others read it. So `a` has one place, and a line `a = (; ...)` writes the fields of
# the value that is there. Whoever reads `a`, an equation too, reads the new value.
@kernel follows_made(x, n, out) = begin
    a = moments_of(x)
    b = mean_of(a)
    c = 2 * a.mu
    d = 2 * a.n
    tripled = 3 * x
    e = 1 + tripled
    clear_a!() = begin
        a = (; mu=0.0, n=a.n)
    end
    written!() = begin
        a = (; mu=0.0, n=a.n)
        out = b
    end
    named!() = begin
        new = (; mu=0.0, n=a.n)
        a = new
        out = b
    end
    of_field!() = begin
        a = (; mu=0.0, n=a.n)
        out = c
    end
    called!() = begin
        clear_a!()
        out = b
    end
    given_before!() = begin
        b = 5.0
        a = (; mu=0.0, n=a.n)
        out = b
    end
    in_loop!() = begin
        out = 0.0
        for i in 1:n
            out += a.mu
            clear_a!()
        end
    end
    read_before!() = begin
        out = b
        a = (; mu=0.0, n=a.n)
    end
    itself!() = begin
        a = (; mu=0.0, n=a.n)
        out = a.mu + a.n
    end
    given_after!() = begin
        a = (; mu=0.0, n=a.n)
        b = 5.0
        out = b
    end
    by_field!() = begin
        a.mu = 0.0
        out = b + c
    end
    own_name!() = begin
        new = (; mu=0.0, n=a.n)
        out = b + new.mu
    end
    # `d` reads the field that the line keeps.
    kept_field!() = begin
        a = (; mu=0.0, n=a.n)
        out = d
    end
    kept_by_field!() = begin
        a.mu = 0.0
        out = d
    end
    arms!() = begin
        if x < 0.0
            clear_a!()
        else
            a.mu = 5.0
            out = b
        end
    end
    arms_whole!() = begin
        if x < 0.0
            clear_a!()
        else
            a = (; mu=5.0, n=2.0)
            out = b
        end
    end
    arms_turned!() = begin
        if x > 0.0
            a.mu = 5.0
            out = b
        else
            clear_a!()
        end
    end
    # A line changes what the equation of `a` reads, so `a` is what the equation makes again.
    moves!() = begin
        a = (; mu=0.0, n=a.n)
        x += 1.0
        out = a.mu
    end
    moves_by_field!() = begin
        a.mu = 0.0
        x += 1.0
        out = a.mu
    end
    moves_equation!() = begin
        a = (; mu=0.0, n=a.n)
        x += 1.0
        out = b
    end
    moves_loop!() = begin
        for i in 1:n
            clear_a!()
            x += 1.0
        end
        out = a.n
    end
    moved_and_written!() = begin
        a = (; mu=0.0, n=a.n)
        x += 1.0
        a.mu = 5.0
        out = b
    end
    moved_and_given!() = begin
        a = (; mu=0.0, n=a.n)
        x += 1.0
        a = (; mu=1.0, n=2.0)
        out = a.mu + a.n
    end
    given_first!() = begin
        a = (; mu=0.0, n=a.n)
        x += 1.0
        out = a.n
    end
    swapped!() = begin
        a = (; mu=a.n, n=a.mu)
        out = b + 10 * a.n
    end
    under_if!() = begin
        if x > 0.0
            a = (; mu=0.0, n=a.n)
        end
        out = b
    end
    not_under_if!() = begin
        if x < 0.0
            a = (; mu=0.0, n=a.n)
        end
        out = b
    end
    # An entry of a bank. Its fields stand in another order than those of `a`.
    by_entry!() = begin
        part = (; n=a.n, mu=0.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        a = rows[1]
        out = b
    end
    see_b!() = begin
        out = b
    end
    see_and_clear!() = begin
        out = b
        a = (; mu=0.0, n=a.n)
    end
    # Other fields than those of `a`.
    fewer!() = begin
        a = (; mu=0.0)
        out = a.mu
    end
    fewer_named!() = begin
        new = (; mu=0.0)
        a = new
        out = a.mu
    end
    fewer_entry!() = begin
        part = (; mu=0.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        a = rows[1]
        out = a.mu
    end
    # Built: what `fewer!` and `number!` are told to write.
    fewer_own!() = begin
        new = (; mu=0.0)
        out = new.mu + b
    end
    number_own!() = begin
        new = (; mu=0.5)
        out = new.mu + e
    end
    given_between!() = begin
        a = (; mu=0.0, n=a.n)
        b = 5.0
        a.mu = 1.0
        out = b
    end
    number!() = begin
        tripled = (; mu=0.0)
        out = e
    end
    # A number that a function gives.
    function_number!() = begin
        b = (; mu=0.0)
        out = b.mu
    end
end
# Two such values, where the equation of `b` reads `a` whole.
@traceable doubled_of(a) = (; mu=2 * a.mu, n=a.n)
@kernel follows_twice(x, out) = begin
    a = moments_of(x)
    b = doubled_of(a)
    by_field!() = begin
        b = (; mu=1.0, n=1.0)
        a.mu = 0.0
        out = b.mu
    end
    chain!() = begin
        b = (; mu=1.0, n=1.0)
        a = (; mu=0.0, n=a.n)
        out = b.mu
    end
    chain_turned!() = begin
        a = (; mu=0.0, n=a.n)
        b = (; mu=1.0, n=1.0)
        out = b.mu
    end
    chain_and_field!() = begin
        a = (; mu=0.0, n=a.n)
        b = (; mu=1.0, n=1.0)
        a.mu = 5.0
        out = b.mu
    end
end
# A named tuple inside a named tuple, and a write to a field of the one inside.
@traceable nest_of(x) = (; part=moments_of(x), n=x)
@traceable mean_of_part(nest) = nest.part.mu
@kernel follows_nest(x, out) = begin
    nest = nest_of(x)
    c = mean_of_part(nest)
    deep!() = begin
        nest = (; part=moments_of(x), n=1.0)
        c = 5.0
        nest.part.mu = 1.0
        out = c
    end
    deep_moved!() = begin
        nest = (; part=moments_of(x), n=1.0)
        x += 1.0
        nest.part.mu = 1.0
        out = c + 10 * nest.part.n + 100 * nest.n
    end
    literal!() = begin
        nest = (; part=(; mu=0.0, n=1.0), n=1.0)
        out = c
    end
    fewer!() = begin
        nest = (; part=(; mu=0.0), n=1.0)
        out = c
    end
    # One value in the place of a named tuple.
    number_inside!() = begin
        nest = (; part=1.0, n=1.0)
        out = c
    end
end
# A function of `bindings` gives the named tuple inside, which the build does not ask.
@kernel follows_opaque_part(x, out) = begin
    nest = nest_of(x)
    c = mean_of_part(nest)
    inside!() = begin
        nest = (; part=opaque(x), n=1.0)
        out = c
    end
    inside_named!() = begin
        drawn = opaque(x)
        nest = (; part=drawn, n=1.0)
        out = c
    end
end
# A named tuple in the place of a number, a number of another type, and an array of another length.
@kernel follows_mean_alone(x, out) = begin
    a = moments_of(x)
    b = mean_of(a)
    named_inside!() = begin
        a = (; mu=(; lo=1.0), n=a.n)
        out = b
    end
    integer!() = begin
        a = (; mu=0, n=a.n)
        out = b
    end
end
# A tuple with named tuples inside, which an update is told and gives to a name that an equation makes.
@traceable two_of(x) = (moments_of(x), moments_of(2 * x))
@traceable first_mean(pair) = pair[1].mu
@kernel follows_pair(x, left, right, out) = begin
    pair = two_of(x)
    b = first_mean(pair)
    take!(p) = begin
        pair = p
    end
    from_call!() = begin
        left.mu = 5.0
        right.mu = 6.0
        take!((left, right))
        out = b
    end
    # What the words advise.
    take_own!(p) = begin
        made = p
        first_made = made[1]
        out = first_made.mu + b
    end
    own_name!() = begin
        left.mu = 5.0
        take_own!((left, right))
    end
    take_if!(p) = begin
        made = two_of(x)
        if x > 0.0
            made = p
        end
    end
    under_if!() = begin
        take_if!((left, right))
    end
end
# The same fields, one of them of another length.
@traceable thrice_of(x) = [x, x, x]
@traceable two_means_of(x) = (; mu=[x, 2 * x], n=x)
@kernel follows_two_means(x, out) = begin
    a = two_means_of(x)
    b = sum(a.mu)
    longer!() = begin
        long = thrice_of(x)
        a = (; mu=long, n=a.n)
        out = b
    end
    longer_own!() = begin
        long = thrice_of(x)
        made = (; mu=long, n=a.n)
        out = sum(made.mu) + b
    end
end
# No equation of the state gives `kept` or reads it. Where one build has several of these methods, they read and write the
# same value.
@kernel keeps_moments(x, out) = begin
    first!() = begin
        kept = moments_of(x)
    end
    drawn!() = begin
        kept = opaque(x)
    end
    number!() = begin
        kept = x + 1.0
    end
    clear!() = begin
        kept = (; mu=0.0, n=x)
    end
    clear_named!() = begin
        new = (; mu=0.0, n=x)
        kept = new
    end
    clear_if!() = begin
        if x > 0
            kept = (; mu=0.0, n=x)
        end
    end
    see!() = begin
        out = kept.mu
    end
    see_and_clear!() = begin
        out = kept.mu
        kept = (; mu=0.0, n=x)
    end
    # Other fields than those of `kept`.
    fewer!() = begin
        kept = (; mu=0.0)
    end
end
# No equation reads `kept`. The line `m = ...` gives it to the state that this one holds, and a method of that one reads it.
@kernel sees_mean(a) = begin
    see!() = begin
        seen = a.mu
    end
end
@kernel gives_mean(x, out) = begin
    m = sees_mean(kept)
    clear_kept!() = begin
        kept = moments_of(x)
        kept = (; mu=0.0, n=kept.n)
        see!(m)
        out = m.seen
    end
    # The first value of the name.
    first_kept!() = begin
        kept = (; mu=3.0, n=x)
        see!(m)
        out = m.seen
    end
end
# No line gives `fresh` a value before that one.
@kernel follows_first(x, out) = begin
    b = mean_of(fresh)
    first!() = begin
        fresh = (; mu=2 * x, n=x)
        out = b
    end
end
# The same with a function of `bindings`. The build does not ask it, so nothing but `hints` says the fields.
@kernel follows_opaque(x, out) = begin
    a = opaque(x)
    b = mean_of(a)
    written!() = begin
        a = (; mu=0.0, n=x)
        out = b
    end
    by_field!() = begin
        a.mu = 0.0
        out = b
    end
end
# The holder gives such a value to a state that it holds. The state assigns the name of its input, and the holder writes the
# value with a dot.
@kernel holds_opaque(x, out) = begin
    stats = opaque(x)
    m = moves_mean(stats)
    whole!() = begin
        replace!(m)
        out = mean_of(stats)
    end
    dotted!() = begin
        m.a = (; mu=stats.mu + 2.0, n=stats.n)
        out = mean_of(stats)
    end
end
# A line reads an entry of a bank into a name that had a value before it, or that is an argument. The name takes the entry as
# it takes any other named tuple. An equation makes `made`, so the build knows its fields with `hints` alone. The state
# hands `stats` to an update by its name, so the build holds that input as a record.
@kernel takes_entries(stats, x, n, out) = begin
    made = moments_of(x)
    take!(r) = begin
        part = (; mu=0.0, n=r.n)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        r = rows[1]
        out = r.mu + 10.0
    end
    of_input!() = begin
        take!(stats)
        out += stats.mu
    end
    of_equation!() = begin
        take!(made)
        out += made.mu
    end
    # What a function returned in the call, which can be `stats` by its type.
    of_result!() = begin
        take!(moved_mean(stats))
        out += stats.mu
    end
    # Nothing reads the name after the line.
    clear_by_entry!(r) = begin
        part = (; mu=0.0, n=r.n)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        r = rows[1]
    end
    cleared!() = begin
        clear_by_entry!(made)
        out = made.mu
    end
    # The index is an expression, and the fields stand in another order than those of the value.
    take_computed!(r) = begin
        part = (; n=r.n, mu=0.5)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        r = rows[n - 2]
        out = r.mu + 10.0
    end
    computed_of_input!() = begin
        take_computed!(stats)
        out += stats.mu
    end
    computed_of_equation!() = begin
        take_computed!(made)
        out += made.mu
    end
    take_if!(r) = begin
        part = (; mu=0.5, n=r.n)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        if x > 0.0
            r = rows[1]
        end
        out = r.mu + 10.0
    end
    under_if!() = begin
        take_if!(made)
        out += made.mu
    end
    fill_rows!() = begin
        part = (; mu=5.0, n=x)
        rows = Vector{typeof(part)}(undef, 3)
        rows[1] = part
        part.mu = 7.0
        rows[2] = part
        part.mu = 9.0
        rows[3] = part
    end
    # Each round reads what the round before it gave the name.
    take_rounds!(r) = begin
        out = 0.0
        for i in 1:n
            out += r.mu
            r = rows[i]
        end
    end
    rounds_of_input!() = begin
        fill_rows!()
        take_rounds!(stats)
        out += stats.mu
    end
    rounds_of_equation!() = begin
        fill_rows!()
        take_rounds!(made)
        out += made.mu
    end
    take_fewer!(r) = begin
        part = (; mu=0.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        r = rows[1]
        out = r.mu
    end
    fewer_of_input!() = begin
        take_fewer!(stats)
    end
    fewer_of_equation!() = begin
        take_fewer!(made)
    end
    # A name that methods alone give. `moments_of` gives it one value.
    own_after!() = begin
        fill_rows!()
        kept = moments_of(x)
        out = kept.mu
        kept = rows[2]
        out += kept.mu
    end
    own_rounds!() = begin
        fill_rows!()
        kept = moments_of(x)
        out = 0.0
        for i in 1:n
            out += kept.mu
            kept = rows[i]
        end
    end
    # What the refusal of `own_rounds!` says to write.
    own_rounds_named!() = begin
        fill_rows!()
        kept_made = moments_of(x)
        kept = (; mu=kept_made.mu, n=kept_made.n)
        out = 0.0
        for i in 1:n
            out += kept.mu
            kept = rows[i]
        end
    end
    # The same in a method without `!`, which has each name that it assigns to itself.
    rounds_by_value(u) = begin
        part = (; mu=5.0, n=u)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        kept = moments_of(u)
        low = 0.0
        for i in 1:2
            low += kept.mu
            kept = rows[1]
        end
        return low
    end
    rounds_of_value!() = begin
        out = rounds_by_value(x)
    end
    # Its first value is an entry too, a number.
    number_first(u) = begin
        ones = Vector{typeof(u)}(undef, 2)
        ones[1] = u
        kept = ones[1]
        low = kept
        if u > 0.0
            kept = (; mu=2 * u)
            low = kept.mu
        end
        return low
    end
    number_of_value!() = begin
        out = number_first(x)
    end
    # It has a copy of what it was told, and a named tuple of its own with other fields.
    own_copy(r) = begin
        part = (; mu=5.0, n=1.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        low = r.mu
        r = rows[1]
        return low + r.mu
    end
    copy_of_value!() = begin
        out = own_copy(made)
        out += made.mu
    end
    other_fields(u) = begin
        part = (; mu=5.0, n=u)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        kept = (; low=u)
        low = kept.low
        kept = rows[1]
        return low + kept.mu
    end
    other_of_value!() = begin
        out = other_fields(x)
    end
end
# An input that the build holds as one value: no method hands it to an update, writes a field of it or gives it a named
# tuple in another way.
@kernel puts_entry_in_input(stats, out) = begin
    whole!() = begin
        part = (; n=stats.n, mu=0.5)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        stats = rows[1]
        out = stats.mu
    end
    fewer!() = begin
        part = (; mu=0.5)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        stats = rows[1]
        out = stats.mu
    end
end
# Every field of an entry comes from the place that the index has before the line, also where the line changes the index:
# an equation computes it from a field that the entry gives, by itself or from the whole named tuple. `node.mu = 1.0` lets
# the state hold `node` as a record, so that the entry goes there field by field.
@traceable place_in(node) = node.next + 1
@kernel walks_by_place(node, out) = begin
    place = node.next + 1
    before = node.next
    whole = place_in(node)
    by_place!() = begin
        part = (; next=1, mu=5.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        part = (; next=0, mu=7.0)
        rows[2] = part
        node.mu = 1.0
        node = rows[place]
        out = node.mu
    end
    by_sum!() = begin
        part = (; next=1, mu=5.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        part = (; next=0, mu=7.0)
        rows[2] = part
        node = rows[before + 1]
        out = node.mu
    end
    by_whole!() = begin
        part = (; next=1, mu=5.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        part = (; next=0, mu=7.0)
        rows[2] = part
        node = rows[whole]
        out = node.mu
    end
    by_rounds!() = begin
        part = (; next=1, mu=5.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        part = (; next=0, mu=7.0)
        rows[2] = part
        for _ in 1:3
            node = rows[place]
            out = 10 * out + node.mu
        end
    end
end
# The index is a field of the name itself.
@kernel walks_by_field(next, mu, out) = begin
    node = (; next, mu)
    by_field!() = begin
        part = (; next=2, mu=5.0)
        rows = Vector{typeof(part)}(undef, 2)
        rows[1] = part
        part = (; next=1, mu=7.0)
        rows[2] = part
        node = rows[next]
        out = node.mu
    end
end
# The default names a part of a value of which the build knows no fields: a named tuple in the result of a kernel, whose
# text the build asks at the end alone.
@kernel nested_of(x) = begin
    value = (; part=(; mu=2 * x, n=x), n=x)
end
@kernel holds_nest(x, out) = begin
    wipe_part!(; r=nest.part) = begin
        r.mu = 0.0
    end
    read_told!(a) = begin
        wipe_part!()
        out = a.part.mu
    end
    of_part!() = begin
        nest = nested_of(x)
        wipe_part!()
        out = nest.part.mu
    end
    told_nest!() = begin
        nest = nested_of(x)
        read_told!(nest)
    end
    # The same where the call names the part.
    clear_part!(r) = begin
        r.mu = 0.0
    end
    read_beside!(a) = begin
        clear_part!(nest.part)
        out = a.part.mu
    end
    told_beside!() = begin
        nest = nested_of(x)
        read_beside!(nest)
    end
    clears_part() = begin
        clear_part!(nest.part)
        return nest.part.mu
    end
    cleared_part!() = begin
        nest = nested_of(x)
        out = clears_part()
    end
    peeks_part() = begin
        wipe_part!()
        return nest.part.mu
    end
    peeked_part!() = begin
        nest = nested_of(x)
        out = peeks_part()
    end
end
# Updates that copy onto the whole of an argument, and methods without `!` that write one. The build does not know what
# `made` holds where they are called. It can ask `moments_of`. The functions of `bindings` it cannot ask: `opaque`
# returns a named tuple, `shifted` an array and `counted` a number.
@kernel copies_onto(stats, v, x, y, out) = begin
    onto!(r, other) = begin
        copy!(r, other)
        out = r.mu
    end
    onto_default!(other; r=made) = begin
        copy!(r, other)
        out = r.mu
    end
    pass_on!(a, b) = begin
        onto!(a, b)
        out += a.mu
    end
    # Two names of one value, also where the call made it.
    onto_both!(q, other; r=q) = begin
        copy!(r, other)
        out = q.mu
    end
    onto_array!(r, other) = begin
        copy!(r, other)
        out = sum(r)
    end
    refresh!(other; r=made) = begin
        copy!(r, other)
    end
    keeps_told!(a, b) = begin
        refresh!(b)
        out = a.mu
    end
    peeks_refresh(b) = begin
        refresh!(b)
        return made.mu
    end
    doubled!(r) = begin
        r = 2 * r
        out = r
    end
    peeks_default(; r=made) = begin
        r.mu = 0.0
        return r.mu
    end
    peeks_given(r) = begin
        r.mu = 0.0
        return r.mu
    end
    copies_default(other; r=made) = begin
        copy!(r, other)
        return r.mu
    end
    given!() = begin
        made = moments_of(x)
        spare = moments_of(y)
        onto!(made, spare)
        out += made.mu
    end
    left_out!() = begin
        made = moments_of(x)
        spare = moments_of(y)
        onto_default!(spare)
        out += made.mu
    end
    passed!() = begin
        made = moments_of(x)
        spare = moments_of(y)
        pass_on!(made, spare)
        out += made.mu
    end
    kept!() = begin
        made = moments_of(x)
        spare = moments_of(y)
        keeps_told!(made, spare)
    end
    peek_refresh!() = begin
        made = moments_of(x)
        spare = moments_of(y)
        out = peeks_refresh(spare)
    end
    literal!() = begin
        made = moments_of(x)
        onto!(made, (; mu=5.0, n=6.0))
        out += made.mu
    end
    from_made!() = begin
        made = moments_of(x)
        copy!(stats, made)
        out = stats.mu + stats.n
    end
    opaque_given!() = begin
        made = opaque(x)
        spare = moments_of(y)
        onto!(made, spare)
        out += made.mu
    end
    opaque_left_out!() = begin
        made = opaque(x)
        spare = moments_of(y)
        onto_default!(spare)
        out += made.mu
    end
    opaque_both_names!() = begin
        made = opaque(x)
        spare = moments_of(y)
        onto_both!(copy(made), spare)
        out += made.mu
    end
    opaque_literal!() = begin
        made = opaque(x)
        onto!(made, (; mu=4.0, n=2.0))
        out += made.mu
    end
    opaque_both!() = begin
        made = opaque(x)
        spare = opaque(y)
        onto!(made, spare)
        out += made.mu
    end
    call_made!() = begin
        spare = moments_of(y)
        onto!(opaque(x), spare)
    end
    arrays!() = begin
        made = v .+ x
        spare = v .* x
        onto_array!(made, spare)
        out += sum(made)
    end
    arrays_later!() = begin
        made = shifted(v, x)
        onto_array!(made, v)
        out += sum(made)
    end
    arrays_unshaped!() = begin
        made = shifted(v, x)
        spare = shifted(v, y)
        onto_array!(made, spare)
        out += sum(made)
    end
    number!() = begin
        size_made = counted(x)
        doubled!(size_made)
        out += size_made
    end
    peek_default!() = begin
        made = moments_of(x)
        out = peeks_default()
    end
    peek_given!() = begin
        made = moments_of(x)
        out = peeks_given(made)
    end
    copy_default!() = begin
        made = moments_of(x)
        spare = moments_of(y)
        out = copies_default(spare)
    end
end
# The build knows no fields of `made` where an update is called, and finds them by a line of that update:
# `copy!(stats, a)` asks `moments_of`. The line after it calls `reset!`, which writes `made`, or assigns the argument.
@kernel learns_fields(stats, x, out) = begin
    reset!(; r=made) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    zeroes!(r) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    keeps!(a) = begin
        copy!(stats, a)
        reset!()
        out = a.mu
    end
    clears!(a) = begin
        copy!(stats, a)
        a = (; mu=0.0, n=1.0)
        out = a.mu
    end
    clears_by!(a) = begin
        copy!(stats, a)
        zeroes!(a)
    end
    clears_default!(; r=made) = begin
        copy!(stats, r)
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    blank!(t; r=made) = begin
        r = (; mu=0.0, n=1.0)
        t.mu = r.mu
    end
    peeks(a) = begin
        mine = (; mu=0.0, n=0.0)
        copy!(mine, a)
        blank!(mine)
        return made.mu
    end
    doubles!(t; r=size_made) = begin
        r = 2 * r
        t.mu = r
    end
    peeks_number() = begin
        mine = (; mu=0.0, n=0.0)
        doubles!(mine)
        return mine.mu
    end
    kept!() = begin
        made = moments_of(x)
        keeps!(made)
    end
    cleared!() = begin
        made = moments_of(x)
        clears!(made)
        out += made.mu
    end
    cleared_by!() = begin
        made = moments_of(x)
        clears_by!(made)
        out += made.mu
    end
    cleared_default!() = begin
        made = moments_of(x)
        clears_default!()
        out += made.mu
    end
    peeked!() = begin
        made = moments_of(x)
        out = peeks(made)
    end
    peeked_number!() = begin
        size_made = counted(x)
        out = peeks_number()
        out += size_made
    end
end
# A free update has the name `a` to itself, since it assigns it, also where a line has found the fields before.
@kernel clears_free!(t, a) = begin
    copy!(t.stats, a)
    a = (; mu=0.0, n=1.0)
    t.out = a.mu
end
@kernel clears_free_left_out!(t; a=t.made) = begin
    copy!(t.stats, a)
    a = (; mu=0.0, n=1.0)
    t.out = a.mu
end
@kernel renames_free_left_out!(t; a=t.made) = begin
    a = (; mu=0.0, n=1.0)
    t.out = a.mu
end
# The default of `a` names an argument that the call leaves out as well.
@kernel renames_free_second!(t; q=t.made, a=q) = begin
    a = (; mu=0.0, n=1.0)
    t.out = a.mu + q.mu
end
@kernel refills_free!(t, a) = begin
    copy!(t.stats, a)
    copy!(a, (; mu=0.0, n=1.0))
    t.out = a.mu
end
@kernel moves_free!(t, a) = begin
    a = moments_of(a.mu)
    t.out = a.mu
end
@kernel moves_free_left_out!(t; a=t.made) = begin
    a = moments_of(a.mu)
    t.out = a.mu
end
# A number, of which a free update has a copy.
@kernel doubles_free_left_out!(t; a=t.size_made) = begin
    a = 2 * a
    t.out = a
end
# A free update writes a field of its argument and gives the name another value after that. The write would be one to its
# copy: with `hints` for the value the line that gives the name another value is refused.
@kernel writes_and_moves_free!(t, a) = begin
    a.mu = 0.0
    low = a.mu
    a = moments_of(5.0)
    t.out = low + a.mu
end
@kernel writes_and_moves_left_out!(t; a=t.made) = begin
    a.mu = 0.0
    low = a.mu
    a = moments_of(5.0)
    t.out = low + a.mu
end
@kernel writes_and_takes_free!(t, a) = begin
    a.mu = 0.0
    low = a.mu
    a = t.stats
    t.out = low + a.mu
end
@kernel zeroes_told_free!(r) = begin
    r.mu = 0.0
end
@kernel writes_by_call_free!(t, a) = begin
    zeroes_told_free!(a)
    low = a.mu
    a = moments_of(5.0)
    t.out = low + a.mu
end
@kernel learns_free(stats, x, out) = begin
    told!() = begin
        made = moments_of(x)
        clears_free!(__self__, made)
        out += made.mu
    end
    left_out!() = begin
        made = moments_of(x)
        clears_free_left_out!(__self__)
        out += made.mu
    end
    left_out_alone!() = begin
        made = moments_of(x)
        renames_free_left_out!(__self__)
        out += made.mu
    end
    second_alone!() = begin
        made = moments_of(x)
        renames_free_second!(__self__)
    end
    moved!() = begin
        made = moments_of(x)
        moves_free!(__self__, made)
        out += made.mu
    end
    moved_left_out!() = begin
        made = moments_of(x)
        moves_free_left_out!(__self__)
        out += made.mu
    end
    written!() = begin
        made = moments_of(x)
        writes_and_moves_free!(__self__, made)
        out += made.mu
    end
    written_left_out!() = begin
        made = moments_of(x)
        writes_and_moves_left_out!(__self__)
        out += made.mu
    end
    written_and_taken!() = begin
        made = moments_of(x)
        writes_and_takes_free!(__self__, made)
        out += made.mu
    end
    written_by_call!() = begin
        made = moments_of(x)
        writes_by_call_free!(__self__, made)
        out += made.mu
    end
    refilled!() = begin
        made = moments_of(x)
        refills_free!(__self__, made)
        out += made.mu
    end
    number!() = begin
        size_made = counted(x)
        doubles_free_left_out!(__self__)
        out += size_made
    end
end
# The same where `stats` is one value, since no update writes a field of it: `stats = a` says that `a` is like it, also
# for `opaque`, which the build cannot ask.
@kernel learns_alike(stats, x, y, out) = begin
    refill!(other; r=made) = begin
        copy!(r, other)
    end
    keeps_like!(a, b) = begin
        stats = a
        refill!(b)
        out = a.mu
    end
    kept!() = begin
        made = opaque(x)
        spare = moments_of(y)
        keeps_like!(made, spare)
    end
end
# An update that gives its argument another value as a whole. `moments_of` returns a named tuple, and `made` is one: the
# line is for a number and an array, of which an update has a copy.
@kernel gives_anew(stats, v, x, table, out) = begin
    moved!(r) = begin
        r = moments_of(r.mu)
        out = r.mu
    end
    moved_if!(r) = begin
        if x > 0.0
            r = moments_of(r.mu)
        end
        out = r.mu
    end
    # The first line finds the fields of what the update was told.
    adopts!(a, b) = begin
        copy!(stats, a)
        a = b
        out = a.mu
    end
    replaces!(r, other) = begin
        r = other
        out = r.mu
    end
    # The build leaves the arm out: `on` is fixed by a table of `constants`.
    skips!(r) = begin
        if table.on
            r = moments_of(r.mu)
        end
        out = r.mu
    end
    # What the text itself writes is a value of the run, so the arm stays.
    skips_by_text!(r) = begin
        rule = (; on=false)
        if rule.on
            r = moments_of(r.mu)
        end
        out = r.mu
    end
    moved_default!(; r=made) = begin
        r = moments_of(r.mu)
        out = r.mu
    end
    pass_on!(a) = begin
        moved!(a)
        out += a.mu
    end
    named!(r) = begin
        mine = moments_of(r.mu)
        out = mine.mu
    end
    halved!(r) = begin
        r = 0.5 * r
        out = sum(r)
    end
    told!() = begin
        made = moments_of(x)
        moved!(made)
        out += made.mu
    end
    left_out!() = begin
        made = moments_of(x)
        moved_default!()
        out += made.mu
    end
    passed!() = begin
        made = moments_of(x)
        pass_on!(made)
        out += made.mu
    end
    # The build cannot ask `opaque`. That `made` is a named tuple it knows at its end, by `spare`.
    opaque_told!() = begin
        made = opaque(x)
        spare = moments_of(3 * x)
        replaces!(made, spare)
        out += made.mu
    end
    told_if!() = begin
        made = moments_of(x)
        moved_if!(made)
        out += made.mu
    end
    adopted!() = begin
        made = moments_of(x)
        spare = moments_of(3 * x)
        adopts!(made, spare)
        out += made.mu
    end
    skipped!() = begin
        made = moments_of(x)
        skips!(made)
        out += made.mu
    end
    skipped_by_text!() = begin
        made = moments_of(x)
        skips_by_text!(made)
        out += made.mu
    end
    by_name!() = begin
        made = moments_of(x)
        named!(made)
        out += made.mu
    end
    halves_array!() = begin
        made = v .+ x
        halved!(made)
        out += sum(made)
    end
    halves_number!() = begin
        size_made = counted(x)
        halved!(size_made)
        out += size_made
    end
end
# `opened` returns its value as `result`, and the input of that name lends `made` its example.
@kernel copies_onto_shared(result, x, y, out) = begin
    opened(u) = begin
        return opaque(u)
    end
    onto_default!(other; r=made) = begin
        copy!(r, other)
        out = r.mu
    end
    go!() = begin
        made = opened(x)
        spare = moments_of(y)
        onto_default!(spare)
        out += made.mu
    end
end
# A value that has the name of an input, which is a named tuple with fewer fields: the build calls what `summed` and
# `opened` return `result`. The build can ask `spread_of` for its fields. `opaque` is a function of `bindings`, which it
# cannot ask. The two free updates give the name of the input to a value of their own.
@traceable sum_of_spread(s) = s.mu + s.n + s.var
@kernel take_var!(t, v) = begin
    result = spread_of(v)
    t.out = result.var
end
@kernel take_spread!(t, v) = begin
    result = spread_of(v)
    result.mu = 0.0
    t.out = sum_of_spread(result)
end
# `made` is a name of the state below, and these have a value of their own under it.
@kernel fill_made!(t, v) = begin
    made = opaque(v)
    made.mu = 0.0
    t.out = sum_of_spread(made)
end
@kernel spread_made!(t, v) = begin
    made = opaque(v)
    full = (; made..., extra=1.0)
    t.out = sum_of_spread(full) + full.extra
end
@kernel spread_result!(t, v) = begin
    result = opaque(v)
    full = (; result..., extra=1.0)
    t.out = sum_of_spread(full) + full.extra
end
# A stream with one field more than the input of its name, and the same under a name that no input has. The build cannot
# ask `fork`, a function of `bindings`.
@traceable depth_of(s) = s.depth
@kernel draws_from_fork!(t, v) = begin
    rng = fork(v)
    t.out = rand(rng)
    t.depth = depth_of(rng)
end
@kernel draws_from_forked!(t, v) = begin
    forked = fork(v)
    t.out = rand(forked)
    t.depth = depth_of(forked)
end
@kernel forks_a_stream(rng, x, out, depth) = begin
    by_input!() = begin
        draws_from_fork!(__self__, x)
    end
    by_hint!() = begin
        draws_from_forked!(__self__, x)
    end
end
@kernel shares_a_name(result, x, out) = begin
    summed(u) = begin
        return spread_of(u)
    end
    opened(u) = begin
        return opaque(u)
    end
    zero_mu!(r) = begin
        r.mu = 0.0
    end
    writes_one!() = begin
        made = summed(x)
        made.mu = 0.0
        out = sum_of_spread(made)
    end
    writes_told!() = begin
        made = summed(x)
        zero_mu!(made)
        out = sum_of_spread(made)
    end
    reads_one!() = begin
        made = summed(x)
        out = made.var
    end
    reads_in_sum!() = begin
        made = summed(x)
        out = 2 * made.var
    end
    reads_own!() = begin
        take_var!(__self__, x)
    end
    writes_own!() = begin
        take_spread!(__self__, x)
    end
    writes_opaque!() = begin
        made = opened(x)
        made.mu = 0.0
        out = sum_of_spread(made)
    end
    told_opaque!() = begin
        made = opened(x)
        zero_mu!(made)
        out = sum_of_spread(made)
    end
    spreads_opaque!() = begin
        made = opened(x)
        full = (; made..., extra=1.0)
        out = sum_of_spread(full) + full.extra
    end
    parts_of_opaque!() = begin
        made = opened(x)
        made.mu = 0.0
        out = made.mu + made.n
    end
    filled(u) = begin
        made = opaque(u)
        made.mu = 0.0
        return sum_of_spread(made)
    end
    fills_in_method!() = begin
        out = filled(x)
    end
    fills_in_free!() = begin
        fill_made!(__self__, x)
    end
    spreads_in_free!() = begin
        spread_made!(__self__, x)
    end
    spreads_named!() = begin
        spread_result!(__self__, x)
    end
end
# A condition that the build decides asks what a value is. `opened` returns its value as `result`, which is the name of an
# input too, and `decide_own!` has a value of its own under that name.
@kernel decide_own!(t, v) = begin
    result = opaque(v)
    if isnothing(result.extra)
        t.out = -1.0
    else
        t.out = result.extra
    end
end
@kernel decides_by_name(result, x, out) = begin
    summed(u) = begin
        return spread_of(u)
    end
    opened(u) = begin
        return opaque(u)
    end
    of_field!() = begin
        made = opened(x)
        if isnothing(made.extra)
            out = -1.0
        else
            out = made.extra
        end
    end
    of_choice!() = begin
        made = opened(x)
        out = isnothing(made.extra) ? -1.0 : made.extra
    end
    of_size!() = begin
        made = opened(x)
        if size(made.extra, 1) > 1
            out = sum(made.extra)
        else
            out = -1.0
        end
    end
    of_whole_size!() = begin
        made = opened(x)
        if size(made, 1) > 1
            out = sum(made)
        else
            out = -1.0
        end
    end
    of_whole!() = begin
        made = opened(x)
        if isnothing(made)
            out = -1.0
        else
            out = 2 * sum(made)
        end
    end
    of_type!() = begin
        made = opened(x)
        if made isa AbstractArray
            out = sum(made)
        else
            out = -1.0
        end
    end
    ask!(r) = begin
        if isnothing(r.extra)
            out = -1.0
        else
            out = r.extra
        end
    end
    of_told!() = begin
        made = opened(x)
        ask!(made)
    end
    of_switched_off!() = begin
        made = opened(x)
        if fast && isnothing(made.extra)
            out = -1.0
        else
            out = made.mu
        end
    end
    # The run decides the first part, and `fast` or `slow` the second.
    of_decided_part!() = begin
        made = opened(x)
        if x > 0.0 && (slow || isnothing(made.extra))
            out = made.mu
        else
            out = -1.0
        end
    end
    of_asked_part!() = begin
        made = opened(x)
        if x > 0.0 && (fast || isnothing(made.extra))
            out = made.mu
        else
            out = -1.0
        end
    end
    of_answered!() = begin
        made = summed(x)
        if isnothing(made.var)
            out = -1.0
        else
            out = made.var
        end
    end
    of_number!() = begin
        made = opened(x)
        if made.mu > 1.0
            out = made.mu
        else
            out = -1.0
        end
    end
    of_own!() = begin
        decide_own!(__self__, x)
    end
end
# `result` is a name that the state assigns, and an example of it is one of the value that `opened` returns too. The last
# line of `go!` says what that value is.
@kernel decides_by_hint(x, grid, out) = begin
    opened(u) = begin
        return opaque(u)
    end
    go!() = begin
        made = opened(x)
        out = made isa AbstractArray ? 1.0 : 0.0
        grid = made
    end
    own!() = begin
        result = 2 * x
    end
end
@kernel hands_on_stats(stats, x, out) = begin
    free!() = begin
        hand_on!(__self__, x)
    end
end
@kernel hands_on_result(result, x, out) = begin
    summed(u) = begin
        return moments_of(u)
    end
    reset!(r) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    go!() = begin
        made = summed(x)
        reset!(made)
    end
end
@kernel hands_on_other(other, x, out) = begin
    summed(u) = begin
        return moments_of(u)
    end
    reset!(r) = begin
        r = (; mu=0.0, n=1.0)
        out = r.mu
    end
    free!() = begin
        hand_on!(__self__, x)
    end
    go!() = begin
        made = summed(x)
        reset!(made)
    end
end
# A state that assigns the name of its input a named tuple with other fields. Three states hold it and give it their
# `stats`: an input that the build holds as one value, the same as a record, since `nudged!` writes a field of it, and a
# named tuple that an equation makes, of which the build knows no fields unless `hints` says them.
@kernel shrinks_mean(a) = begin
    shrink!() = begin
        a = (; mu=0.0)
    end
    grow!() = begin
        a = (; a..., extra=1.0)
    end
end
@kernel holds_shrunk(stats, out) = begin
    m = shrinks_mean(stats)
    fewer!() = begin
        shrink!(m)
        out = mean_of(stats)
    end
    more!() = begin
        grow!(m)
        out = mean_of(stats)
    end
end
@kernel holds_shrunk_record(stats, out) = begin
    m = shrinks_mean(stats)
    nudged!() = begin
        stats.mu += 1.0
    end
    fewer!() = begin
        shrink!(m)
        out = stats.mu
    end
    more!() = begin
        grow!(m)
        out = stats.mu
    end
end
@kernel holds_shrunk_computed(x, out) = begin
    stats = moments_of(x)
    m = shrinks_mean(stats)
    fewer!() = begin
        shrink!(m)
        out = mean_of(stats)
    end
end
# The holder gives the value that a held state was given a named tuple with a dot, `m.a = ...`. `sets_held` has `stats`
# as one value and `sets_held_record` as a record, since `nudged!` writes a field of it. In `sets_held_computed` an
# equation makes `stats`, and the build knows no fields of it unless `hints` says them. `handed!` does the same in a
# free update that is handed the state.
@kernel clear_mean_of!(p) = begin
    p.a = (; mu=0.0)
end
@kernel sets_held(stats, out) = begin
    m = shrinks_mean(stats)
    fewer!() = begin
        m.a = (; mu=0.0)
        out = mean_of(stats)
    end
    more!() = begin
        m.a = (; mu=0.0, n=stats.n, extra=1.0)
        out = mean_of(stats)
    end
    other!() = begin
        m.a = (; mu=0.0, extra=1.0)
        out = mean_of(stats)
    end
    same!() = begin
        m.a = (; mu=stats.mu + 2.0, n=stats.n)
        out = mean_of(stats)
    end
    handed!() = begin
        clear_mean_of!(m)
        out = mean_of(stats)
    end
end
@kernel sets_held_record(stats, out) = begin
    m = shrinks_mean(stats)
    nudged!() = begin
        stats.mu += 1.0
    end
    fewer!() = begin
        m.a = (; mu=0.0)
        out = stats.mu
    end
    more!() = begin
        m.a = (; mu=0.0, n=stats.n, extra=1.0)
        out = stats.mu
    end
    other!() = begin
        m.a = (; mu=0.0, extra=1.0)
        out = stats.mu
    end
    same!() = begin
        m.a = (; mu=stats.mu + 2.0, n=stats.n)
        out = stats.mu
    end
    handed!() = begin
        clear_mean_of!(m)
        out = stats.mu
    end
end
@kernel sets_held_computed(x, out) = begin
    stats = moments_of(x)
    m = shrinks_mean(stats)
    same!() = begin
        m.a = (; mu=stats.mu + 2.0, n=stats.n)
        out = mean_of(stats)
    end
    fewer!() = begin
        m.a = (; mu=0.0)
        out = mean_of(stats)
    end
end
# A value that a held state has to itself, assigned by its name in the state's own update. The holder carries it as
# `kept_a` and reads it with the dot.
@kernel holds_own_shrunk(kept_a, out) = begin
    kept = shrinks_mean()
    fewer!() = begin
        shrink!(kept)
        out = mean_of(kept.a)
    end
    more!() = begin
        grow!(kept)
        out = mean_of(kept.a)
    end
end
# The same where the build knows no fields of the value: an equation of the held state makes `a`, and `refill!` gives `t`
# what a function returned. Each update gives such a value a named tuple, and the holder reads it with the dot after
# that. `blank_named!` gives it by a name. `blank_fixed!` gives `n` a field of a table of `constants`, which is fixed when
# the method is built. `twice` is a number. `first_value!` gives `fresh` its first value.
@kernel remakes_mean(x, table) = begin
    a = moments_of(x)
    twice = 2 * x
    blank!() = begin
        a = (; mu=0.0, n=a.n)
    end
    blank_fewer!() = begin
        a = (; mu=0.0)
    end
    blank_named!() = begin
        part = (; mu=0.0, n=a.n)
        a = part
    end
    blank_fewer_named!() = begin
        part = (; mu=0.0)
        a = part
    end
    blank_fixed!() = begin
        a = (; mu=0.0, n=table.rounds)
    end
    refill!() = begin
        t = moments_of(x)
        t = (; mu=0.0, n=t.n)
    end
    blank_number!() = begin
        twice = (; mu=0.0)
    end
    first_value!() = begin
        fresh = (; mu=x + 2.0)
        seen = fresh.mu
    end
end
@kernel holds_remade(x, table, out) = begin
    m = remakes_mean(x, table)
    same!() = begin
        blank!(m)
        out = mean_of(m.a)
    end
    fewer!() = begin
        blank_fewer!(m)
        out = mean_of(m.a)
    end
    by_name!() = begin
        blank_named!(m)
        out = mean_of(m.a)
    end
    fewer_by_name!() = begin
        blank_fewer_named!(m)
        out = mean_of(m.a)
    end
    fixed!() = begin
        blank_fixed!(m)
        out = mean_of(m.a)
    end
    refilled!() = begin
        refill!(m)
        out = mean_of(m.t)
    end
    number!() = begin
        blank_number!(m)
        out = mean_of(m.twice)
    end
    begun!() = begin
        first_value!(m)
        out = m.seen
    end
end
# A name that holds a named tuple and then takes one value: what a function returned, a name, a number, an entry of an
# array. `less_of` returns a named tuple with the one field `mu`, and `moments_of` one with `mu` and `n`.
@traceable less_of(x) = (; mu=-2 * x)
@kernel puts_one_free!(x) = begin
    t = (; mu=2 * x)
    t = less_of(x)
    return t.mu
end
@kernel puts_one(x, v, k0, out) = begin
    one_field!() = begin
        t = (; mu=2 * x)
        t = less_of(x)
        out = t.mu
    end
    two_fields!() = begin
        t = (; mu=0.0, n=0.0)
        t = moments_of(x)
        out = t.mu
    end
    # `t` is the state's and keeps the named tuple, so the second call begins with it.
    result_first!() = begin
        t = less_of(x)
        t = (; mu=t.mu + 1.0)
        out += t.mu
    end
    again!() = begin
        result_first!()
        result_first!()
    end
    by_name!() = begin
        t = (; mu=2 * x)
        made = less_of(x)
        t = made
        out = t.mu
    end
    number!() = begin
        t = (; mu=2 * x)
        t = -x
        out = t.mu
    end
    literal!() = begin
        t = (; mu=2 * x)
        t = 1.0
        out = t.mu
    end
    entry!() = begin
        t = (; mu=2 * x)
        t = v[1]
        out = t.mu
    end
    one_of_two!() = begin
        t = (; mu=2 * x)
        t, k = less_of(x), 1.0
        out = t.mu + k
    end
    with_dot!() = begin
        pair = (; low=(; mu=2 * x), n=x)
        pair.low = less_of(x)
        out = pair.low.mu
    end
    in_free!() = begin
        out = puts_one_free!(x)
    end
    in_arm!() = begin
        t = (; mu=2 * x)
        t = k0 ? less_of(x) : moments_of(x)
        out = t.mu
    end
    # Two returns, of which one gives a named tuple and the other one value. Neither has a name in the text.
    picked(u) = begin
        if u > 0
            return (; mu=2 * u)
        end
        return less_of(u)
    end
    two_returns!() = begin
        p = picked(x)
        out = p.mu
    end
    # What the refusal advises.
    picked_made(u) = begin
        if u > 0
            return (; mu=2 * u)
        end
        other = less_of(u)
        return (; mu=other.mu)
    end
    two_returns_made!() = begin
        p = picked_made(x)
        out = p.mu
    end
    by_its_name!() = begin
        t = (; mu=2 * x)
        made = less_of(x)
        t = (; mu=made.mu)
        out = t.mu
    end
    made_first!() = begin
        t = (; mu=2 * x)
        t_made = less_of(x)
        t = (; mu=t_made.mu)
        out += t.mu
    end
    made_twice!() = begin
        made_first!()
        made_first!()
    end
    made_with_dot!() = begin
        pair = (; low=(; mu=2 * x), n=x)
        low_made = less_of(x)
        pair.low = (; mu=low_made.mu)
        out = pair.low.mu + pair.n
    end
end
# Lines that the build makes of a part of a statement: with a field that `constants` names, of an arm that is only a
# name, of the names of a named tuple, and of a `return`. `family` is fixed by `constants`.
@traceable less_and_same(x) = (; t=less_of(x), k=x)
@kernel says_the_statement(x, k0, values, family, part, out) = begin
    # Fixed when the method is built. `part` is an input, and a quantity of the run also where it is given as `nothing`.
    gone = nothing
    fixed_field!() = begin
        t = (; mu=2 * x)
        t = less_of(values[family.scale])
        out = t.mu
    end
    name_in_arm!() = begin
        t = (; mu=2 * x)
        made = less_of(x)
        t = k0 ? less_of(x) : made
        out = t.mu
    end
    name_if_absent!() = begin
        t = (; mu=2 * x)
        made = less_of(x)
        t = isnothing(part) ? made : less_of(x)
        out = t.mu
    end
    fields!() = begin
        t = (; mu=2 * x)
        (; t, k) = less_and_same(x)
        out = t.mu + k
    end
    # Two returns, of which the second gives a named tuple where the first one gives one value, or other fields.
    late(u) = begin
        if u > 0
            return less_of(u)
        end
        return (; mu=2 * u)
    end
    late!() = begin
        p = late(x)
        out = p.mu
    end
    apart(u) = begin
        if u > 0
            return (; mu=2 * u)
        end
        return (; mu=2 * u, n=u)
    end
    apart!() = begin
        p = apart(x)
        out = p.mu
    end
    # What the refusal of `late` advises.
    late_made(u) = begin
        if u > 0
            made = less_of(u)
            return (; mu=made.mu)
        end
        return (; mu=2 * u)
    end
    late_made!() = begin
        p = late_made(x)
        out = p.mu
    end
    # One of two returns gives a value that is fixed when the method is built, by itself or in a field.
    absent(u) = begin
        if u > 0
            return gone
        end
        return less_of(u)
    end
    absent!() = begin
        out = absent(x)
    end
    shifted(u) = begin
        if u > 0
            return (; mu=2 * u, shift=gone)
        end
        return (; mu=2 * u, shift=u)
    end
    shifted!() = begin
        p = shifted(x)
        out = p.mu
    end
    shifted_last(u) = begin
        if u > 0
            return (; mu=2 * u, shift=u)
        end
        return (; mu=2 * u, shift=gone)
    end
    shifted_last!() = begin
        p = shifted_last(x)
        out = p.mu
    end
    # Two returns with the same fields, of which one holds a named tuple and the other one value.
    ends_apart(u) = begin
        if u > 0
            return (; ends=(; low=2 * u), n=u)
        end
        return (; ends=2 * u, n=u)
    end
    ends_apart!() = begin
        p = ends_apart(x)
        out = p.n
    end
    # What these two refusals advise.
    shifted_made(u) = begin
        if u > 0
            return (; mu=2 * u, shift=0.0)
        end
        return (; mu=2 * u, shift=u)
    end
    shifted_made!() = begin
        p = shifted_made(x)
        out = p.mu + p.shift
    end
    ends_made(u) = begin
        if u > 0
            return (; ends=(; low=2 * u), n=u)
        end
        return (; ends=(; low=-u), n=u)
    end
    ends_made!() = begin
        p = ends_made(x)
        out = p.ends.low
    end
    # A field is read of a number, which stands in a named tuple inside the second value of a name.
    below(u) = begin
        mine = (; low=u)
        mine = (; part=values, n=1.0)
        return mine.part.low.high
    end
    below!() = begin
        out = below(x)
    end
end
# A method without `!` that writes entries of a value of its own at a vector of indices.
@kernel replaces_entries(x, rows, w, out) = begin
    replaced(u) = begin
        mine = copy(u)
        mine[rows] = w
        return mine
    end
    go!() = begin
        out = replaced(x)
    end
end
# An input is held field by field too, where an update of the state writes one of its fields, as `nudge!` does.
@kernel puts_one_in_input(x, stats, out) = begin
    nudge!() = begin
        stats.mu += 1.0
    end
    replaced!() = begin
        stats = moments_of(x)
        out = stats.mu
    end
    made_first!() = begin
        stats_made = moments_of(x)
        stats = (; mu=stats_made.mu, n=stats_made.n)
        out = stats.mu
    end
end
# A state that another state holds takes no one value either.
@kernel puts_one_in_state(x, sum_a, out) = begin
    a = noted(sum_a)
    whole!() = begin
        a = less_of(x)
        out = a.total
    end
    by_field!() = begin
        made = less_of(x)
        a.total = made.mu
        out = a.total
    end
end
# A function of `bindings` that names its results gives them to the fields with these names. One that gives a number
# does not.
@kernel puts_results(x, rate, out) = begin
    results_again!() = begin
        r = curve(x, rate)
        r = curve(2 * x, rate)
        out = r.value
    end
    number!() = begin
        r = (; value=x)
        r = curve(x, rate)
        out = r.value
    end
end
# An equation of the held state reads `fresh`, so its first value is met too: `double` has `fresh` from the start, and the
# build knows no fields of it.
@kernel reads_fresh(x) = begin
    double = 2 * fresh.mu
    first_value!() = begin
        fresh = (; mu=x + 2.0)
    end
end
@kernel holds_reading(x, out) = begin
    m = reads_fresh(x)
    begun!() = begin
        first_value!(m)
        out = m.double
    end
end
# A named tuple inside a named tuple: `box.inner` has `x` and `y`, and the new value gives it `x` alone.
@kernel tuple_in_a_tuple(box, out) = begin
    fewer!() = begin
        box = (; inner=(; x=0.0), n=box.n)
        out = box.n
    end
end
# The same state held twice. `kept` has `a` as a value of its own, which the method carries as `kept_a`, and `lent` is
# given that value. The two have the same names in their records: `a` is the first's own and the second's given.
@kernel holds_shrunk_twice(kept_a, out) = begin
    kept = shrinks_mean()
    lent = shrinks_mean(kept_a)
    fewer!() = begin
        shrink!(lent)
        out = mean_of(kept_a)
    end
end
# The same with a dot: `lent` is given the first state's value as `kept.a`, which is the quantity `kept_a`.
@kernel holds_shrunk_dotted(kept_a, out) = begin
    kept = shrinks_mean()
    lent = shrinks_mean(kept.a)
    fewer!() = begin
        shrink!(lent)
        out = mean_of(kept_a)
    end
end
# The two lines the other way round: `kept` is no state yet where `kept.a` is read.
@kernel holds_shrunk_dotted_above(kept_a, out) = begin
    lent = shrinks_mean(kept.a)
    kept = shrinks_mean()
    fewer!() = begin
        shrink!(lent)
        out = mean_of(kept_a)
    end
end
# The dot in the very line that makes `kept` a state.
@kernel holds_shrunk_dotted_inline(kept_a, out) = begin
    kept = shrinks_mean(kept.a)
    fewer!() = begin
        shrink!(kept)
        out = mean_of(kept_a)
    end
end
# The dot above the line of a state that the line gives its `a`: the state's `a` is `stats`, and `kept_a` names nothing.
@kernel holds_shrunk_dotted_given(stats, out) = begin
    lent = shrinks_mean(kept.a)
    kept = shrinks_mean(stats)
    fewer!() = begin
        shrink!(lent)
        out = mean_of(stats)
    end
end
# The dot above the line reads `seen`, which is no input of `noted`: an update of the state gives it.
@kernel holds_noted_dotted_above(sum_a, x, out) = begin
    lent = noted(kept.seen)
    kept = noted(sum_a)
    go!() = begin
        note!(lent, x)
        out = lent.total
    end
end
# The same order for a phase point: `init` is no phase point yet where `init.logdensity` is read.
@kernel point_read_above(q, p, stepsize, target) = begin
    level = init.logdensity
    init = point(q, p, target)
    step!() = begin
        leapfrog!(init; stepsize)
    end
end
# A state that gives the name of its input the fields that it has, with another value in `n`. The test fixes `n` of the
# holder's `stats` with `constants`.
@kernel recounts_given(a) = begin
    fix_again!() = begin
        a = (; mu=0.0, n=4)
    end
end
@kernel holds_recounts(stats, out) = begin
    m = recounts_given(stats)
    fixed!() = begin
        fix_again!(m)
        out = stats.mu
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
# The step, which the call is handed, gives a field of the phase point another value. The call has the phase point itself.
@kernel spot_beside_a_step(x, out) = begin
    here = spot(x)
    raise!() = begin
        here.at = here.at + 1.0
        return 1.0
    end
    read_spot!(z, c) = begin
        out = z.at + 10 * z.height + 100 * c
    end
    with_step!(z; f!) = read_spot!(z, f!())
    go!() = with_step!(here; f! = raise!)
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
# A free update that the build enters copies a written named tuple onto a value of unknown fields, in an update that it
# calls. `opaque` is a function of `bindings`.
@kernel onto_point!(s, r, other) = begin
    copy!(r, other)
    s.stats.mu = r.mu
end
@kernel onto_point_by_field!(s, r, other) = begin
    r.mu = other.mu
    r.n = other.n
    s.stats.mu = r.mu
end
@kernel refill_point!(s, v) = begin
    made = moments_of(v)
    onto_point!(s, made, (; mu=5.0, n=6.0))
    s.stats.n = made.n
end
@kernel refill_opaque!(s, v) = begin
    made = opaque(v)
    onto_point!(s, made, (; mu=5.0, n=6.0))
    s.stats.n = made.n
end
@kernel refill_by_field!(s, v) = begin
    made = opaque(v)
    onto_point_by_field!(s, made, (; mu=5.0, n=6.0))
    s.stats.n = made.n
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

# Methods without `!` that some path comes to the end of without an assignment of the name they read. The text has a
# file name of its own, so that a refusal's line can be compared (`own_paths_line`).
const own_paths_text = """
@kernel own_paths(y, scale, xs, rounds) = begin
    branched(x) = begin
        if x > 1
            factor = 2.0
        end
        return factor * x
    end
    looped(v, n) = begin
        for i in 1:n
            newest = v[i]
        end
        return newest
    end
    generated(v) = begin
        total = sum(factor * v[i] for i in eachindex(v); init=0.0)
        factor = 2.0
        return total * factor
    end
    recorded(x) = begin
        if x > 1
            pair = (; low=x, high=2 * x)
        end
        return pair.low
    end
    # The build knows the length and keeps the one arm, which assigns `part`.
    sized(v) = begin
        if length(v) == 2
            part = sum(v)
        end
        return part + 1
    end
    # An argument that holds a number starts with the caller's value on every path.
    capped(x) = begin
        if x > 1
            x = 1.0
        end
        return x + 1
    end
    # The state has a `factor` too, which `branched` and `generated` do not read. It is no input, since a method without
    # `!` that assigns an input is refused where it is defined.
    hold!() = begin
        factor = scale
    end
    branch!() = begin
        y = branched(y)
    end
    loop!() = begin
        y = looped(xs, rounds)
    end
    generate!() = begin
        y = generated(xs)
    end
    record!() = begin
        y = recorded(y)
    end
    size!() = begin
        y = sized(xs)
    end
    cap!() = begin
        y = capped(y)
    end
end
"""
own_paths_line(part) = findfirst(line -> occursin(part, line), split(own_paths_text, '\n'))
include_string(@__MODULE__, own_paths_text, "own_paths.jl")

# States that keep nothing of their own. Two that are given the same values have one record. A call hands a state on
# as itself where its text names the state, so each of the two runs its own update. `doubles_named` is `doubles` with
# another name for its input, and its record is another one.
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
# A free update that is handed a state whole names a state which that one holds, with a dot.
@kernel step_twice_of!(m) = begin
    step!(m.twice)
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
    # The state goes through two updates.
    pass_on!(p) = begin
        run_it!(p)
    end
    # It is handed on under a keyword.
    run_named!(; p) = begin
        step!(p)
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
    hands_on_twice!() = begin
        pass_on!(up)
    end
    hands_by_keyword!() = begin
        run_named!(; p=twice)
    end
    hands_itself!() = begin
        step_twice_of!(__self__)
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
# A state that is given another state where it is held, and hands it on. In its text `other` is an input and no name
# of a state: what it hands on are the values that the input was given, and by those `up` is the same as `mine`.
@kernel hands_its_input(t, other) = begin
    mine = doubles(t)
    run_it!(p) = begin
        step!(p)
    end
    hand_on!() = begin
        run_it!(other)
    end
end
@kernel gives_a_state(t) = begin
    up = adds_one(t)
    taker = hands_its_input(t, up)
    hands_given!() = begin
        hand_on!(taker)
    end
end
# A state with an update of the name that the state which its other update is handed has too.
@kernel steps_its_own(t) = begin
    step!(p) = begin
        t += 100p.t
    end
    run_given!(p) = begin
        step!(p)
    end
end
@kernel hands_to_namesake(t) = begin
    up = adds_one(t)
    other = steps_its_own(t)
    hands_over!() = begin
        run_given!(other, up)
    end
end
# A state whose update takes a value apart by names, held by a state that has names of its own among them. A name that a
# text assigns is a field of its state, in each way to write it: `(; a, b) = pair`, a tuple inside a tuple, and the
# variable of a loop. `adds_each` has a line for each field.
@kernel adds_product(total) = begin
    add!(pair) = begin
        (; a, b) = pair
        total = total + a * b
    end
    add_first!() = begin
        total = total + a
    end
end
@kernel adds_each(total) = begin
    add!(pair) = begin
        a = pair.a
        b = pair.b
        total = total + a * b
    end
    add_first!() = begin
        total = total + a
    end
end
@kernel holds_product(a, total) = begin
    product = adds_product(total)
    go!() = begin
        pair = (; a=2 * a, b=1.0)
        add!(product, pair)
    end
end
@kernel holds_each(a, total) = begin
    product = adds_each(total)
    go!() = begin
        pair = (; a=2 * a, b=1.0)
        add!(product, pair)
    end
end
# Two of one text. Each of them and the state that holds them has an `a` of its own.
@kernel holds_two_products(a, b, one, two) = begin
    left = adds_product(one)
    right = adds_product(two)
    go!() = begin
        pair = (; a=2 * a, b=b + 1)
        add!(left, pair)
        other = (; a=a + 10, b=b)
        add!(right, other)
        add_first!(left)
        add_first!(right)
    end
end
@kernel holds_two_each(a, b, one, two) = begin
    left = adds_each(one)
    right = adds_each(two)
    go!() = begin
        pair = (; a=2 * a, b=b + 1)
        add!(left, pair)
        other = (; a=a + 10, b=b)
        add!(right, other)
        add_first!(left)
        add_first!(right)
    end
end
# A tuple inside a tuple, in a held state, in a method without `!` and in a free update.
@kernel adds_nested(total) = begin
    add!(p, q, r) = begin
        a, (b, c) = p, (q, r)
        total = total + a * b * c
    end
    product(p, q, r) = begin
        a, (b, c) = p, (q, r)
        return a * b * c
    end
    add_product!(p, q, r) = begin
        total = total + product(p, q, r)
    end
end
@kernel holds_nested(b, u, v, total) = begin
    sums = adds_nested(total)
    go!() = begin
        add!(sums, u, v, u)
    end
    go_by_product!() = begin
        add_product!(sums, u, v, u)
    end
end
@kernel holds_a_b(b, total) = begin
    doubled = 2 * total
end
@kernel adds_nested_free!(s; p, q, r) = begin
    a, (b, c) = p, (q, r)
    s.total = s.total + a * b * c
end
# The variable of a loop over records. No method is built from it: the build knows no shape for an entry of a vector of
# named tuples. The names that the loop gives its entries' fields are the state's all the same.
@kernel adds_all(total) = begin
    add!(given) = begin
        for (; a, b) in given
            total = total + a * b
        end
    end
end
# Equations that take a value apart by the names of its fields: an input, what a kernel gives, what a function gives and
# another state. `takes_each_field` has an equation for each name.
@kernel takes_fields(pair, x, seen) = begin
    (; low, high) = pair
    (; hi, width) = span(low, x)
    (; mu, n) = moments_of(high)
    (; wide) = keeps_span(low, x)
    look!() = begin
        seen = seen + low + 10 * hi + 100 * width + 1000 * mu + 10000 * n + 100000 * wide
        x = x + 1
    end
end
@kernel takes_each_field(pair, x, seen) = begin
    low = pair.low
    high = pair.high
    reach = span(low, x)
    hi = reach.hi
    width = reach.width
    stats = moments_of(high)
    mu = stats.mu
    n = stats.n
    kept = keeps_span(low, x)
    wide = kept.wide
    look!() = begin
        seen = seen + low + 10 * hi + 100 * width + 1000 * mu + 10000 * n + 100000 * wide
        x = x + 1
    end
end
# A state that holds it, with values of its own under two of the names.
@kernel holds_takes_fields(pair, x, seen, low, mu) = begin
    held = takes_fields(pair, x, seen)
    go!() = begin
        look!(held)
        low = low + 1
        mu = mu + low
    end
end
# Two states of that text in one method, and a holder that has three of its lines for values of its own.
@kernel holds_two_takers(pair, other, x, seen) = begin
    one = takes_fields(pair, x, seen)
    two = takes_fields(other, x, seen)
    go!() = begin
        look!(one)
        look!(two)
    end
end
@kernel holds_and_takes(pair, other, x, seen, total) = begin
    (; low, high) = other
    (; mu, n) = moments_of(low)
    held = takes_fields(pair, x, seen)
    (; wide) = keeps_span(x, high)
    go!() = begin
        look!(held)
        total = total + low + 10 * high + 100 * mu + 1000 * n + 10000 * wide
    end
end
# The same with an equation that takes a tuple apart.
@kernel splits_count(k, seen) = begin
    half, rest = divrem(k, 2)
    look!() = begin
        seen = seen + 10 * half + rest
    end
end
@kernel holds_two_splits(k, n, seen) = begin
    one = splits_count(k, seen)
    two = splits_count(n, seen)
    go!() = begin
        look!(one)
        look!(two)
        k = k + 1
        n = n + 3
    end
end
@kernel holds_and_splits(k, n, seen, total) = begin
    half, rest = divrem(n, 2)
    held = splits_count(k, seen)
    go!() = begin
        look!(held)
        total = total + 100 * half + rest
        k = k + 1
        n = n + 3
    end
end
# An equation that reads entries of a record of arrays inside a larger expression: the build names each entry, and the
# index that is computed.
@kernel weighs_rows(draws, k, seen) = begin
    joined = 2 .* draws[k].position .+ draws[k + 1].weight
    look!() = begin
        seen = 10 * seen + sum(joined)
    end
end
@kernel holds_two_weighs(draws, k, n, seen) = begin
    one = weighs_rows(draws, k, seen)
    two = weighs_rows(draws, n, seen)
    go!() = begin
        look!(one)
        look!(two)
        k, n = n, k
    end
end
@traceable three_of(u) = (u, 2 * u, 3 * u)
@traceable turned_of(u, v) = (; y=10 * u, x=10 * v)
# The same two values as the named results of a kernel.
ReactiveKernels.@kernel ends_of(u, v) = begin
    y = 10 * u
    x = 10 * v
    return y, x
end
# Lines that take a tuple or a named tuple apart with a named tuple among the values. The fields of `s` stand in another
# order than those of `r`, which the state holds as a record.
@kernel takes_apart(r, u, v, low, high, rest) = begin
    line_by_line!() = begin
        s = (; y=10 * u, x=10 * v)
        r = s
        rest = v
        low = r.x + u
        high = r.y
        u = u + 1
    end
    inside!() = begin
        s = (; y=10 * u, x=10 * v)
        lead, (r, rest) = u, (s, v)
        low = r.x + lead
        high = r.y
        u = u + 1
    end
    of_one!() = begin
        s = (; y=10 * u, x=10 * v)
        pair = (; s, last=v)
        r, rest = pair
        low = r.x + u
        high = r.y
        u = u + 1
    end
    of_one_inside!() = begin
        s = (; y=10 * u, x=10 * v)
        pair = (; s, last=v)
        lead, (r, rest) = u, pair
        low = r.x + lead
        high = r.y
        u = u + 1
    end
    # Every value is read before a name takes one.
    swaps!() = begin
        q = (; y=10 * u, x=10 * v)
        r.x = u
        r.y = v
        (r, q), rest = (q, r), u
        low = r.x - q.x
        high = r.y - q.y
        u = u + 1
    end
    # Each `_` takes a value of its own, here a named tuple, a number and another number.
    drops!() = begin
        s = (; y=10 * u, x=10 * v)
        low, (_, rest) = u, (s, v)
        _, (high, _) = u, (v, u)
        u = u + 1
    end
    more_values!() = begin
        three = (; a=u, b=v, c=u)
        r, rest = three
        low = r.x
    end
    one_value!() = begin
        r, rest = u
        low = r.x
    end
    two_values!() = begin
        two = (; a=u, b=v)
        r, rest = two
        low = r.x
    end
    tuple_beside!() = begin
        r, rest = (u, v), u
        low = r.x
    end
    # In place of `lead, (; x, y) = u, s`, as the refusal of that line says.
    by_part!() = begin
        s = (; y=10 * u, x=10 * v)
        lead, part = u, s
        (; x, y) = part
        rest = v
        low = x + lead
        high = y
        u = u + 1
    end
    # What a function gives that names no results is one value, as an expression is, and `r` takes no part of it.
    of_call!() = begin
        r, rest = three_of(u)
        low = r.x
    end
    whole_call!() = begin
        r = turned_of(u, v)
        low = r.x
    end
    beside_expression!() = begin
        s = (; y=10 * u, x=10 * v)
        low, r = u + 1, s
    end
    # The value is `r + u`, so the words do not advise the fields of `u`.
    added_to!() = begin
        r += u
        low = r.x
    end
    # A kernel with several results names them, so each goes to the field of its name.
    by_results!() = begin
        r = ends_of(u, v)
        rest = v
        low = r.x + u
        high = r.y
        u = u + 1
    end
    written_out!() = begin
        r_made = turned_of(u, v)
        r = (; x=r_made.x, y=r_made.y)
        rest = v
        low = r.x + u
        high = r.y
        u = u + 1
    end
end
# The same two lines in updates that only read the fields of `r`: the state holds it as one value.
@kernel takes_apart_read(r, u, v, low, high, rest) = begin
    of_one!() = begin
        s = (; y=10 * u, x=10 * v)
        pair = (; s, last=v)
        r, rest = pair
        low = r.x + u
        high = r.y
        u = u + 1
    end
    of_one_inside!() = begin
        s = (; y=10 * u, x=10 * v)
        pair = (; s, last=v)
        lead, (r, rest) = u, pair
        low = r.x + lead
        high = r.y
        u = u + 1
    end
end
# A plain name beside a named tuple has the shape of the value that it takes. In `number!` and `by_rows!` the update gives
# that value another one later, so the name cannot stand for it. `at` holds several indices, and a read has to know that.
@kernel beside_named(r, u, n, low, x, y, rows) = begin
    number!() = begin
        s = (; y=10 * u, x=3.0)
        lead, r = u, s
        u += 1
        low = r.x + r.y + lead
    end
    by_rows!() = begin
        s = (; y=10 * u, x=3.0)
        at, r = rows, s
        rows = rows .+ 1
        y = x[at]
    end
    by_kept_rows!() = begin
        s = (; y=10 * u, x=3.0)
        at, r = rows, s
        u += 1
        y = x[at]
    end
    # `low` is a `Float64`, and `n` is an `Int`.
    other_number!() = begin
        s = (; y=10 * u, x=3.0)
        low, r = n, s
        n += 1
    end
end
# One call of a function of Julia gives two names their values, in a method that copies a named tuple and in one whose
# loop can end early. The build follows the paths through both.
@kernel splits_on_paths(k, r, seen) = begin
    beside_copy!() = begin
        half, rest = divrem(k, 2)
        r = (; half, rest)
        seen = seen + 10 * r.half + r.rest
        k = k + 3
    end
    in_loop!() = begin
        for _ in 1:8
            k, rest = divrem(k, 2)
            seen = 10 * seen + rest
            k == 0 && break
        end
        k = k + 7
    end
end
end

# A module with a function of its own named `next`. Each round reads `total` for its own next value alone, so the sum is
# lost, as in `told.total!`. `next` is no update here, and nothing keeps what it is told.
module UpdateSyntaxNext
using ReactiveKernelMethods: @kernel
next(total, x) = total + x
@kernel gather!(total, terms) = begin
    for i in eachindex(terms)
        total = next(total, terms[i])
    end
end
@kernel gather_while!(total, terms) = begin
    k = 1
    while k <= 2
        total = next(total, terms[k])
        k += 1
    end
end
@kernel told(a, xs) = begin
    gather_here!(total, terms) = begin
        for i in eachindex(terms)
            total = next(total, terms[i])
        end
    end
    gathers!() = begin
        gather!(a, xs)
    end
    gathers_while!() = begin
        gather_while!(a, xs)
    end
    gathers_here!() = begin
        gather_here!(a, xs)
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

# ---- An argument of a kernel's call that is no name --------------------------
#
# A kernel of the module with one result is called in an update, and its argument is an expression, as in
# `total = times_sum(2 .* x)`. Such a statement stays one equation of ReactiveKernels (`_kernel_calls_named`), and
# ReactiveKernels gives every argument that is no name a recipe of its own before it puts the kernel's equations
# in the place of the call (`_kernel_constructed_endpoint` in its `src/authoring.jl`).
#
# The kernels are in a module of their own, with a function that counts its calls. The texts that call them are
# defined one by one, and what a definition throws is kept for the test below: a text that is refused where it is
# defined costs its own assertions and not this file.
module KernelArguments
using ReactiveKernelMethods: @kernel
using LinearAlgebra
const TALLY = Ref(0)
tallied(x) = (TALLY[] += 1; 3 * x)
# `times_sum` reads its argument in each of its two equations, and `more_than_square` three times in one. Twice a
# vector gives four times the result of `times_sum`, so its value tells the argument `2 .* x` from the name `x`.
# (The parts of a vector in its sum would not: those of `2 .* x` are those of `x`.)
@kernel times_sum(v) = begin
    whole = sum(v)
    scaled = v .* whole
end
@kernel more_than_square(v) = begin
    both = v * v + v
end
# An equation that has a number for a transposed vector and a vector, and one that the build has no shape for.
@kernel weighs(r, y) = begin
    weight = r * y
end
@kernel orders(r) = begin
    ordered = sort(r)
end
# Kernels that a text calls through their module, as `Within.grown(x)`.
module Within
using ReactiveKernelMethods: @kernel
@kernel grown(x; factor=2.0) = begin
    grew = factor .* x
end
@kernel slanted(v; slopes=[0.5, 2.0, 1.0]) = begin
    slant = v .* slopes
end
@kernel apart(v; rate=0.5) = begin
    low = rate .* v
    high = v .- low
    return low, high
end
# A function of Julia with two results, and a module of its own.
halves(v) = (v / 2, v / 2)
module Inner
using ReactiveKernelMethods: @kernel
@kernel tripled(v) = begin
    triple = 3 .* v
end
end
end
# A function of Julia with a keyword.
raised(v; by=1.0) = v + by
end
# What a refusal says is the message of the error itself. Around that of a macro Julia puts the place of the text.
argument_text(text::Expr) = try
    Core.eval(KernelArguments, text)
    "defined"
catch err
    sprint(showerror, err isa LoadError ? err.error : err)
end
# Kernels with arguments that a call can leave out, by position and by keyword. The second default of `ranged` reads
# the first. `parted` and `parted_by` have two results, and the default of `bent` and `bent_parts` is an array.
const ARGUMENT_KERNELS = (;
    stretches=argument_text(:(@kernel stretches(x; factor=2.0) = begin
        stretched = factor .* x
    end)),
    shifted=argument_text(:(@kernel shifted(v, by=1.5) = begin
        moved = v .+ by
    end)),
    ranged=argument_text(:(@kernel ranged(v; low=length(v), high=low + 1) = begin
        inside = v .* low .+ high
    end)),
    parted=argument_text(:(@kernel parted(v, rate=0.5) = begin
        low = rate .* v
        high = v .- low
        return low, high
    end)),
    parted_by=argument_text(:(@kernel parted_by(v; rate=0.5) = begin
        low = rate .* v
        high = v .- low
        return low, high
    end)),
    bent=argument_text(:(@kernel bent(v; slopes=[0.5, 2.0, 1.0]) = begin
        bend = v .* slopes
    end)),
    bent_parts=argument_text(:(@kernel bent_parts(v; slopes=[0.5, 2.0, 1.0]) = begin
        low = v .* slopes
        high = v .- low
        return low, high
    end)))
const ARGUMENT_TEXTS = (;
    # The argument is an expression. Beside it the two lines that name the argument first.
    alone=argument_text(:(@kernel alone(x) = begin
        go!() = begin
            total = times_sum(2 .* x)
        end
    end)),
    named=argument_text(:(@kernel named(x) = begin
        go!() = begin
            doubled = 2 .* x
            total = times_sum(doubled)
        end
    end)),
    # The call stands inside an expression, and its argument is one too.
    inside=argument_text(:(@kernel inside(x, y) = begin
        go!() = begin
            total = y .+ times_sum(2 .* x) ./ 2
        end
    end)),
    named_inside=argument_text(:(@kernel named_inside(x, y) = begin
        go!() = begin
            doubled = 2 .* x
            part = times_sum(doubled)
            total = y .+ part ./ 2
        end
    end)),
    # The argument is a call of a kernel itself.
    nested=argument_text(:(@kernel nested(x) = begin
        go!() = begin
            total = times_sum(times_sum(x))
        end
    end)),
    # A function that counts its calls computes the argument. The build has no shape for what such a function
    # returns, so the line before starts the name.
    tallies=argument_text(:(@kernel tallies(x) = begin
        go!() = begin
            total = zero(x)
            total = more_than_square(tallied(x))
        end
    end)),
    # A transposed vector in the place of an argument.
    turned=argument_text(:(@kernel turned(x, y) = begin
        go!() = begin
            total = weighs(transpose(x), y)
        end
    end)),
    unordered=argument_text(:(@kernel unordered(x) = begin
        go!() = begin
            total = orders(transpose(x))
        end
    end)),
    # The value of the keyword is what a step returns.
    keyword_of_a_step=argument_text(:(@kernel keyword_of_a_step(x) = begin
        given!() = begin
            return 3.0
        end
        go!() = begin
            total = stretches(x; factor=given!())
        end
    end)),
    # Kernels that are defined below the texts. A call is asked there where the method is built.
    keyword_of_a_kernel_below=argument_text(:(@kernel keyword_of_a_kernel_below(x) = begin
        go!() = begin
            total = times_below(v=x)
        end
    end)),
    default_of_a_kernel_below=argument_text(:(@kernel default_of_a_kernel_below(x) = begin
        go!() = begin
            total = stretches_below(x)
        end
    end)),
    several_of_a_kernel_below=argument_text(:(@kernel several_of_a_kernel_below(x) = begin
        go!() = begin
            r = parted_below(x; rate=0.25)
            total = r.low .+ 2 .* r.high
        end
    end)),
    several_left_out_below=argument_text(:(@kernel several_left_out_below(x) = begin
        go!() = begin
            r = parted_below(x)
            total = r.low .+ 2 .* r.high
        end
    end)),
    # The results by their place, each with a shape from the lines above.
    several_by_place_below=argument_text(:(@kernel several_by_place_below(x) = begin
        go!() = begin
            low = zero(x)
            high = zero(x)
            low, high = parted_below(x; rate=0.25)
            total = low .+ 2 .* high
        end
    end)),
    # A line before gives the name its shape, so nothing but the call itself is left to ask.
    started_keyword_of_a_kernel_below=argument_text(:(@kernel started_keyword_of_a_kernel_below(x) = begin
        go!() = begin
            total = zero(x)
            total = times_below(v=x)
        end
    end)),
    keyword_below_in_an_arm=argument_text(:(@kernel keyword_below_in_an_arm(x) = begin
        go!() = begin
            total = zero(x)
            total = sum(x) > 0 ? x : times_below(v=x)
        end
    end)),
    # The module is defined below the text, with its kernels.
    several_of_a_module_below=argument_text(:(@kernel several_of_a_module_below(x) = begin
        go!() = begin
            total = Below.apart(x).high
        end
    end)),
    keyword_of_a_module_below=argument_text(:(@kernel keyword_of_a_module_below(x) = begin
        go!() = begin
            total = zero(x)
            total = Below.lowered(v=x)
        end
    end)),
    # By position too, for one result, and for two that names with a shape take by their place.
    module_below=argument_text(:(@kernel module_below(x) = begin
        go!() = begin
            total = Below.lowered(x)
        end
    end)),
    module_below_by_place=argument_text(:(@kernel module_below_by_place(x) = begin
        go!() = begin
            low, high = zero(x), zero(x)
            low, high = Below.apart(x)
            total = low .+ 2 .* high
        end
    end)),
    state_module_below=argument_text(:(@kernel state_module_below(x) = begin
        low, high = Below.apart(x)
        twice = Below.lowered(x)
        go!() = begin
            total = low .+ 2 .* high .+ twice
        end
    end)),
    # `TOOLS` is a value, defined below the text. It holds a step's own kernel and a function of Julia.
    value_with_functions=argument_text(:(@kernel value_with_functions(x) = begin
        go!() = begin
            twice, total = zero(x), zero(x)
            twice = TOOLS.lowered(x)
            total = TOOLS.more(twice)
        end
    end)),
    # Among the equations of a state: two results by their place, by a keyword, by position, with a default left out and
    # through a module, also from a function of Julia; and one result inside an expression. (`r = parted(x)` alone makes a
    # phase point there.)
    state_by_keyword=argument_text(:(@kernel state_by_keyword(x) = begin
        low, high = parted_by(x; rate=0.25)
        go!() = begin
            total = low .+ 2 .* high
        end
    end)),
    state_by_position=argument_text(:(@kernel state_by_position(x) = begin
        low, high = parted(x, 0.25)
        go!() = begin
            total = low .+ 2 .* high
        end
    end)),
    state_default=argument_text(:(@kernel state_default(x) = begin
        low, high = parted(x)
        go!() = begin
            total = low .+ 2 .* high
        end
    end)),
    state_through_a_module=argument_text(:(@kernel state_through_a_module(x) = begin
        low, high = Within.apart(x; rate=0.25)
        go!() = begin
            total = low .+ 2 .* high
        end
    end)),
    state_inside_a_sum=argument_text(:(@kernel state_inside_a_sum(x) = begin
        moved = x .+ stretches(x; factor=3.0)
        go!() = begin
            total = 2 .* moved
        end
    end)),
    # Three names for two results, and a default without a shape.
    state_function_of_a_module=argument_text(:(@kernel state_function_of_a_module(x, rate) = begin
        low, high = Within.halves(rate)
        go!() = begin
            total = (low + 2 * high) .* x
        end
    end)),
    state_with_three_names=argument_text(:(@kernel state_with_three_names(x) = begin
        low, high, rest = parted(x)
        go!() = begin
            total = low .+ 2 .* high
        end
    end)),
    state_array_left_out=argument_text(:(@kernel state_array_left_out(x) = begin
        low, high = bent_parts(x)
        go!() = begin
            total = low .+ high
        end
    end)),
    # The build computes no default, and an array's type does not say its size. The third hands the array over.
    array_left_out=argument_text(:(@kernel array_left_out(x) = begin
        go!() = begin
            total = bent(2 .* x)
        end
    end)),
    array_of_several_left_out=argument_text(:(@kernel array_of_several_left_out(x) = begin
        go!() = begin
            r = bent_parts(x)
            total = r.low .+ r.high
        end
    end)),
    array_given=argument_text(:(@kernel array_given(x, y) = begin
        go!() = begin
            total = bent(2 .* x; slopes=y)
        end
    end)),
    array_left_out_through_a_module=argument_text(:(@kernel array_left_out_through_a_module(x) = begin
        go!() = begin
            total = Within.slanted(2 .* x)
        end
    end)),
    # Three values for the two arguments of `weighs`. ReactiveKernels sees no length where the text is read.
    splat_too_long=argument_text(:(@kernel splat_too_long(both) = begin
        go!() = begin
            total = weighs(both...)
        end
    end)))
# The kernels that the texts with `below` in their names call.
argument_text(:(@kernel times_below(v) = begin
    lower = v .* 2
end))
argument_text(:(@kernel stretches_below(x; factor=2.0) = begin
    stretched = factor .* x
end))
argument_text(:(@kernel parted_below(v; rate=0.5) = begin
    low = rate .* v
    high = v .- low
    return low, high
end))
argument_text(:(module Below
using ReactiveKernelMethods: @kernel
@kernel lowered(v) = begin
    lower = v .* 2
end
@kernel apart(v; rate=0.5) = begin
    low = rate .* v
    high = v .- low
    return low, high
end
end))
argument_text(:(const TOOLS = (; more=v -> v .+ 1,
    lowered=$PureKernel(Below.lowered; have=(:v,), want=:lower))))
# The kernels of `KernelArguments` as functions of Julia, with the same names, arguments and defaults.
module JuliaArguments
weighs(r, y) = r * y
stretches(x; factor=2.0) = factor .* x
shifted(v, by=1.5) = v .+ by
ranged(v; low=length(v), high=low + 1) = v .* low .+ high
parted(v, rate=0.5) = (; low=rate .* v, high=v .- rate .* v)
parted_by(v; rate=0.5) = parted(v, rate)
raised(v; by=1.0) = v + by
module Within
grown(x; factor=2.0) = factor .* x
apart(v; rate=0.5) = (; low=rate .* v, high=v .- rate .* v)
module Inner
tripled(v) = 3 .* v
end
end
end
# The calls that a kernel takes as a function of Julia does: `name => (statements, inputs, total)`. The statements are
# those of an update, and those of a function of `JuliaArguments`, which gives the value that the update has to give.
const TAKEN_CALLS = let x = [1.0, 2.0, 5.0], y = [0.5, 0.5, 1.0]
    (;
    # A keyword that the kernel has: behind a `;`, without one, by the name of a value, inside an expression.
    own_keyword=(:(total = stretches(x; factor=3.0)), (; x), [3.0, 6.0, 15.0]),
    keyword_without_semicolon=(:(total = stretches(x, factor=3.0)), (; x), [3.0, 6.0, 15.0]),
    keyword_by_its_name=(:(factor = 3.0; total = stretches(x; factor)), (; x), [3.0, 6.0, 15.0]),
    keyword_inside_a_sum=(:(total = y .+ stretches(2 .* x; factor=3.0) ./ 2), (; x, y), [3.5, 6.5, 16.0]),
    # A default that is left out, by keyword and by position, and one that reads another.
    default_left_out=(:(total = stretches(x)), (; x), [2.0, 4.0, 10.0]),
    default_inside_a_sum=(:(total = y .+ stretches(x) ./ 2), (; x, y), [1.5, 2.5, 6.0]),
    default_by_place=(:(total = shifted(x)), (; x), [2.5, 3.5, 6.5]),
    default_by_place_given=(:(total = shifted(x, 2.0)), (; x), [3.0, 4.0, 7.0]),
    defaults_in_turn=(:(total = ranged(x)), (; x), [7.0, 10.0, 19.0]),
    first_default_given=(:(total = ranged(x; low=2)), (; x), [5.0, 7.0, 13.0]),
    second_default_given=(:(total = ranged(x; high=0)), (; x), [3.0, 6.0, 15.0]),
    # A splat: of an input, of a tuple that the line before made, of one written there, behind another argument, inside
    # an expression, with a default left out, and of keywords.
    splat=(:(total = weighs(both...)), (; both=(2.0, y)), [1.0, 1.0, 2.0]),
    splat_of_a_line=(:(both = (2.0, y); total = weighs(both...)), (; y), [1.0, 1.0, 2.0]),
    splat_written_there=(:(total = weighs((transpose(x), y)...)), (; x, y), 6.5),
    splat_behind=(:(total = weighs(2.0, rest...)), (; rest=(y,)), [1.0, 1.0, 2.0]),
    splat_inside_a_sum=(:(total = y .+ weighs(both...)), (; y, both=(2.0, y)), [1.5, 1.5, 3.0]),
    splat_and_default=(:(total = shifted(alone...)), (; alone=(x,)), [2.5, 3.5, 6.5]),
    splat_of_keywords=(:(total = stretches(x; more...)), (; x, more=(; factor=3.0)), [3.0, 6.0, 15.0]),
    # A keyword that a splat gives too: the later one of the two counts. And a keyword as a pair behind the `;`.
    keyword_before_a_splat=(:(total = stretches(x; factor=2.5, more...)), (; x, more=(; factor=3.0)), [3.0, 6.0, 15.0]),
    keyword_after_a_splat=(:(total = stretches(x; more..., factor=3.0)), (; x, more=(; factor=2.5)), [3.0, 6.0, 15.0]),
    keyword_among_the_arguments=(:(total = stretches(x, factor=2.5; more...)), (; x, more=(; factor=3.0)), [3.0, 6.0, 15.0]),
    keyword_as_a_pair=(:(total = stretches(x; :factor => 3.0)), (; x), [3.0, 6.0, 15.0]),
    keywords_as_pairs=(:(total = ranged(x; :high => 0, :low => 2)), (; x), [2.0, 4.0, 10.0]),
    keyword_before_a_pair=(:(total = stretches(x; factor=2.5, :factor => 3.0)), (; x), [3.0, 6.0, 15.0]),
    # Where a call is made when the run comes to it: an arm, a loop, a function. The build has no shape for a choice, so
    # the line before starts the name.
    keyword_in_an_arm=(:(total = zero(x); total = sum(x) > 0 ? stretches(x; factor=3.0) : x), (; x), [3.0, 6.0, 15.0]),
    default_in_an_arm=(:(total = zero(x); total = sum(x) > 0 ? stretches(x) : x), (; x), [2.0, 4.0, 10.0]),
    splat_in_an_arm=(:(total = zero(other); total = sum(x) > 0 ? weighs((transpose(x), y)...) : other),
        (; x, y, other=0.25), 6.5),
    splat_in_another_arm=(:(total = zero(other); total = sum(x) > 0 ? weighs((transpose(x), y)...) : other),
        (; x=-x, y, other=0.25), 0.25),
    keyword_in_a_loop=(:(total = sum(k * sum(stretches(x; factor=3.0)) for k in 1:3; init=0.0)), (; x), 144.0),
    default_in_a_function=(:(total = map(u -> u * sum(stretches(x)), x)), (; x), [16.0, 32.0, 80.0]),
    # A kernel with several results: under one name, by their names, by their place, and one of them alone.
    several_by_keyword=(:(r = parted_by(x; rate=0.25); total = r.low .+ 2 .* r.high), (; x), [1.75, 3.5, 8.75]),
    several_default=(:(r = parted_by(x); total = r.low .+ 2 .* r.high), (; x), [1.5, 3.0, 7.5]),
    several_default_by_place=(:(r = parted(x); total = r.low .+ 2 .* r.high), (; x), [1.5, 3.0, 7.5]),
    several_of_an_expression=(:(r = parted_by(2 .* x; rate=0.25); total = r.low .+ 2 .* r.high), (; x), [3.5, 7.0, 17.5]),
    several_by_their_names=(:((; high, low) = parted_by(x; rate=0.25); total = low .+ 2 .* high), (; x), [1.75, 3.5, 8.75]),
    several_by_their_place=(:((low, high) = parted_by(x; rate=0.25); total = low .+ 2 .* high), (; x), [1.75, 3.5, 8.75]),
    several_default_taken_apart=(:((low, high) = parted(x); total = low .+ 2 .* high), (; x), [1.5, 3.0, 7.5]),
    several_splat=(:(r = parted(both...); total = r.low .+ 2 .* r.high), (; both=(x, 0.25)), [1.75, 3.5, 8.75]),
    several_splat_of_keywords=(:(r = parted_by(x; more...); total = r.low .+ 2 .* r.high), (; x, more=(; rate=0.25)),
        [1.75, 3.5, 8.75]),
    one_of_several=(:(total = parted_by(x; rate=0.25).high), (; x), [0.75, 1.5, 3.75]),
    one_of_several_by_place=(:(total = parted(x, 0.25).high), (; x), [0.75, 1.5, 3.75]),
    # A kernel of another module, by the name of the module.
    keyword_through_a_module=(:(total = Within.grown(x; factor=3.0)), (; x), [3.0, 6.0, 15.0]),
    default_through_a_module=(:(total = y .+ Within.grown(x) ./ 2), (; x, y), [1.5, 2.5, 6.0]),
    several_through_a_module=(:(r = Within.apart(x; rate=0.25); total = r.low .+ 2 .* r.high), (; x), [1.75, 3.5, 8.75]),
    several_by_place_through_a_module=(:((low, high) = Within.apart(x; rate=0.25); total = low .+ 2 .* high), (; x),
        [1.75, 3.5, 8.75]),
    through_two_modules=(:(total = Within.Inner.tripled(x)), (; x), [3.0, 6.0, 15.0]),
    several_default_by_place_through_a_module=(:((low, high) = Within.apart(x); total = low .+ 2 .* high), (; x),
        [1.5, 3.0, 7.5]),
    # A function of Julia with a splat. The build has no length for an array's entries, so a line starts the last.
    julia_splat=(:(total = muladd(given...)), (; given=(2.0, 3.0, 0.5)), 6.5),
    julia_splat_inside_a_sum=(:(total = y .+ muladd(given...)), (; y, given=(2.0, 3.0, 0.5)), [7.0, 7.0, 7.5]),
    julia_splat_behind=(:(total = muladd(2.0, given...)), (; given=(3.0, 0.5)), 6.5),
    julia_splat_of_an_array=(:(total = 0.0; total = max(x...)), (; x), 5.0),
    julia_keyword_before_a_splat=(:(total = raised(first; by=0.5, more...)), (; first=2.0, more=(; by=0.25)), 2.25),
    julia_keyword_as_a_pair=(:(total = raised(first; :by => 0.25)), (; first=2.0), 2.25))
end
statements_of(x) = Meta.isexpr(x, (:block, :toplevel)) ? x.args : Any[x]
taken_name(name) = Symbol(:taken_, name)
const TAKEN_TEXTS = NamedTuple{keys(TAKEN_CALLS)}(map(keys(TAKEN_CALLS), values(TAKEN_CALLS)) do name, (body, inputs, _)
    argument_text(:(@kernel $(taken_name(name))($(keys(inputs)...)) = begin
        go!() = begin
            $(statements_of(body)...)
        end
    end))
end)
taken_by_julia(name) = begin
    body, inputs, _ = TAKEN_CALLS[name]
    Core.eval(JuliaArguments, :(let $((:($k = $(QuoteNode(v))) for (k, v) in pairs(inputs))...)
        $(statements_of(body)...)
        total
    end))
end
# A call that the kernel cannot take. ReactiveKernels refuses it where the text is defined, in every place of a
# statement, and this package asks it for the call as the author wrote it.
const REFUSED_ARGUMENT_TEXTS = (;
    keyword=argument_text(:(@kernel keyword(x) = begin
        go!() = begin
            total = times_sum(v=x)
        end
    end)),
    keyword_of_expression=argument_text(:(@kernel keyword_of_expression(x) = begin
        go!() = begin
            total = times_sum(v=2 .* x)
        end
    end)),
    # The call stands inside an expression; the keyword names no input of the kernel; one argument of two is a keyword.
    keyword_inside=argument_text(:(@kernel keyword_inside(x, y) = begin
        go!() = begin
            total = y .+ times_sum(v=x) ./ 2
        end
    end)),
    keyword_of_no_input=argument_text(:(@kernel keyword_of_no_input(x) = begin
        go!() = begin
            total = times_sum(w=x)
        end
    end)),
    keyword_beside=argument_text(:(@kernel keyword_beside(x, y) = begin
        go!() = begin
            total = weighs(transpose(x), y=y)
        end
    end)),
    # The value of the keyword is a field of an input that holds a named tuple.
    keyword_of_a_field=argument_text(:(@kernel keyword_of_a_field(at) = begin
        go!() = begin
            total = times_sum(v=at.x)
        end
    end)),
    # The places where a call is made when the run comes to it: an arm on a computed condition, the right of an `&&`, a
    # loop and a function of the statement.
    keyword_in_arm=argument_text(:(@kernel keyword_in_arm(x) = begin
        go!() = begin
            total = zero(x)
            total = sum(x) > 0 ? times_sum(v=x) : x
        end
    end)),
    keyword_after_and=argument_text(:(@kernel keyword_after_and(x) = begin
        go!() = begin
            total = sum(x) > 0 && sum(times_sum(v=x)) > 0
        end
    end)),
    keyword_in_loop=argument_text(:(@kernel keyword_in_loop(x) = begin
        go!() = begin
            total = sum(k * sum(times_sum(v=x)) for k in 1:3; init=0.0)
        end
    end)),
    keyword_in_function=argument_text(:(@kernel keyword_in_function(x) = begin
        go!() = begin
            total = map(u -> u * sum(times_sum(v=x)), x)
        end
    end)),
    # An arm under a condition that the build may know, here a name. Each arm is built as an assignment of its own when
    # the text is read.
    keyword_in_known_arm=argument_text(:(@kernel keyword_in_known_arm(x, flag) = begin
        go!() = begin
            total = zero(x)
            total = flag ? times_sum(v=x) : x
        end
    end)),
    # The same arm under a condition that the build always decides: `isnothing`, `isa`, a size. The syntax pass takes
    # such a choice apart before the build reads the text, into an `if` with an assignment in each arm. In the last the
    # choice stands inside a larger right side, and the syntax pass names it first.
    keyword_in_absent_arm=argument_text(:(@kernel keyword_in_absent_arm(x, other) = begin
        go!() = begin
            total = zero(x)
            total = isnothing(other) ? x : times_sum(v=x)
        end
    end)),
    keyword_in_typed_arm=argument_text(:(@kernel keyword_in_typed_arm(x) = begin
        go!() = begin
            total = zero(x)
            total = x isa AbstractVector ? times_sum(v=x) : x
        end
    end)),
    keyword_in_sized_arm=argument_text(:(@kernel keyword_in_sized_arm(x) = begin
        go!() = begin
            total = zero(x)
            total = length(x) > 2 ? times_sum(v=x) : x
        end
    end)),
    keyword_in_named_arm=argument_text(:(@kernel keyword_in_named_arm(x, y, other) = begin
        go!() = begin
            total = zero(x)
            total = y .+ (isnothing(other) ? times_sum(v=x) : x)
        end
    end)),
    # A choice, or an `&&`, that holds a step. The syntax pass writes it out as an `if` of statements, whatever its
    # condition.
    keyword_beside_step=argument_text(:(@kernel keyword_beside_step(x) = begin
        given!() = begin
            return x
        end
        go!() = begin
            total = zero(x)
            total = sum(x) > 0 ? times_sum(v=x) : given!()
        end
    end)),
    keyword_after_step=argument_text(:(@kernel keyword_after_step(x, other) = begin
        given!() = begin
            return other
        end
        go!() = begin
            total = given!() > 0 && sum(times_sum(v=x)) > 0
        end
    end)),
    # The value of the keyword is a step, which the syntax pass takes out of the call under a name of its own: a call of
    # an update, and a draw, which that pass writes as another call before. The words have what the author wrote.
    keyword_of_step=argument_text(:(@kernel keyword_of_step(x) = begin
        given!() = begin
            return x
        end
        go!() = begin
            total = times_sum(v=given!())
        end
    end)),
    keyword_of_draw=argument_text(:(@kernel keyword_of_draw(x, rng) = begin
        go!() = begin
            total = sum(x) > 0 ? times_sum(v=randn(rng, Float64, length(x))) : x
        end
    end)),
    # The value of a keyword holds a call of a kernel with a keyword. The outer call is refused first.
    keyword_in_keyword=argument_text(:(@kernel keyword_in_keyword(x, y) = begin
        go!() = begin
            total = weighs(r=transpose(times_sum(v=x)), y=y)
        end
    end)),
    # `want` names a quantity of the kernel and no input of it.
    keyword_of_a_view=argument_text(:(@kernel keyword_of_a_view(x) = begin
        go!() = begin
            total = times_sum(; want=:whole)(x)
        end
    end)),
    # An argument too many, a keyword by position, and none of the arguments that the kernel needs. The last two are of
    # a kernel with two results.
    one_too_many=argument_text(:(@kernel one_too_many(x, y) = begin
        go!() = begin
            total = times_sum(x, y)
        end
    end)),
    keyword_by_position=argument_text(:(@kernel keyword_by_position(x) = begin
        go!() = begin
            total = stretches(x, 3.0)
        end
    end)),
    several_by_position=argument_text(:(@kernel several_by_position(x) = begin
        go!() = begin
            r = parted_by(x, 0.25)
            total = r.low
        end
    end)),
    several_without_the_first=argument_text(:(@kernel several_without_the_first(x) = begin
        go!() = begin
            low, high = parted_by(rate=x)
            total = low
        end
    end)),
    # A kernel of another module. The value of the keyword has a name of the build's making in the equation.
    keyword_through_a_module=argument_text(:(@kernel keyword_through_a_module(x) = begin
        given!() = begin
            return x
        end
        go!() = begin
            total = Within.grown(x=given!())
        end
    end)))

# Two calls, the second from the results of the first, on the interpreter and as compiled Julia.
function two_calls(state, update, inputs, outputs; kw...)
    s = compile_state_transition(state, update, inputs; outputs, kw...)
    named(x) = NamedTuple{outputs}(Tuple(values(x)))
    one = named(run!(s))
    two = named(run!(s; one...))
    p = prepare_julia(s)
    first_call = named(transition!(p))
    @test (first_call, named(transition!(p; first_call...))) == (one, two)
    (Tuple(one), Tuple(two))
end
two_plain_calls(go, start...) = (one = go(start...); (one, go(one...)))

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
    walked = (; x=0.0, n=0, total=0.0, seen=0, last=7, step=1.5, limit=2.0, choosy_kept_n=0.0, choosy_kept_total=0.0)
    measured = (; x=3.0, y=0.0)
    span = (; x=[1.0, 2.0], v=[0.5, -1.0], path_grown=0)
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
    rows, no_draws, x = [1.0 2.0; 3.0 4.0; 5.0 6.0], zeros(2, 4), [10.0, 20.0]
    ring = (; rows, draws=no_draws, slot=2, x, picked=true, n=4, count=3)
    with_row(i, v) = (r = copy(rows); r[i, :] = v; r)
    with_columns(ks) = (d = copy(no_draws); foreach(k -> d[:, k] = k .* x, ks); d)
    stored(update, inputs, outputs) = compile_state_transition(S.stored, update, inputs; outputs,
        stored_outside=(:rows, :draws))
    # A window of five points whose third coordinate never moves. The gradients
    # are those of a Gaussian with the scales 0.5 and 2 in the first two.
    points = [0.5 -1.0 2.0; 1.5 0.5 2.0; -0.5 2.0 2.0; 2.5 -2.5 2.0; 0.0 1.0 2.0]
    slopes = -points .* [4.0 0.25 1.0]
    sums(x) = (x[1, :], vec(sum(x .- x[1:1, :]; dims=1)), vec(sum(abs2, x .- x[1:1, :]; dims=1)))
    sd(x) = sqrt(sum(abs2, x .- sum(x) / length(x)) / (length(x) - 1))
    # The sums of the first `n` points, and the next point.
    window(n) = (; n, scales=[1.0, 1.0, 9.0], position=points[min(n + 1, 5), :], gradient=slopes[min(n + 1, 5), :],
        NamedTuple{(:q_shift, :q_total, :q_squares)}(sums(points[1:n, :]))...,
        NamedTuple{(:g_shift, :g_total, :g_squares)}(sums(slopes[1:n, :]))...)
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
    # `===` and `!==` between two values that the build knows (0.1.97). Each line is an update of `identical`, what
    # `constants` gives it other than `identical_constants`, what `part` is, and the value of the same text in plain
    # Julia, which is the same from 1.10.12 to 1.14.0-beta2. `flag === 1` is false where `flag` is `true`, and
    # `flag == 1` is true.
    identical_inputs = (; a=1.0, b=5.0, x=[1.0, 2.0])
    identical_constants = (; family=:normal, flag=true, rounds=3)
    identical(update, given=(;), absent=nothing) = compile_state_transition(S.identical, update,
        (; identical_inputs..., part=absent); outputs=(:a,), constants=(; identical_constants..., given...))
    identical_texts = [
        ("symbol", :symbol!, (;), nothing, 2.0),
        ("symbol_other", :symbol!, (; family=:other), nothing, 11.0),
        ("not_symbol", :other_symbol!, (;), nothing, 11.0),
        ("not_symbol_other", :other_symbol!, (; family=:other), nothing, 2.0),
        ("bool_and_integer", :bool_identical!, (;), nothing, 11.0),
        ("bool_equal_integer", :bool_equal!, (;), nothing, 2.0),
        ("integer", :integer!, (;), nothing, 2.0),
        ("integer_other", :integer!, (; rounds=4), nothing, 11.0),
        ("not_integer", :other_integer!, (;), nothing, 11.0),
        ("not_integer_other", :other_integer!, (; rounds=4), nothing, 2.0),
        ("nothing", :absent!, (;), nothing, 3.0),
        ("nothing_given", :absent!, (;), 4.0, 5.0),
        ("not_nothing", :present!, (;), nothing, 3.0),
        ("not_nothing_given", :present!, (;), 4.0, 5.0),
        ("nothing_first", :nothing_first!, (;), nothing, 4.0),
        ("default_left_out", :left_out!, (;), nothing, 7.0),
        ("default_given", :given!, (;), nothing, 6.0),
        ("size", :size!, (;), nothing, 12.0),
        ("size_other_type", :other_integer_type!, (;), nothing, 2.0),
    ]
    @testset "julia_identical_$name" for (name, update, given, absent, value) in identical_texts
        @test S.julia_identical(update, identical_inputs.a, identical_inputs.b, identical_inputs.x, absent;
            identical_constants..., given...) == (value,)
    end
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
        "build_compared" => (part(:compared!), (4.0,), 0),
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
        ("build_identical_$name" => (identical(update, given, absent), (value,), 0)
            for (name, update, given, absent, value) in identical_texts)...,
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
    # A size compared with `===` is kept as the comparison with `==`, which every way of running the method tests.
    # `length(x) === 0x02` is false whatever the length is, so nothing of it is tested at entry. `part === nothing` is
    # kept as `isnothing(part)`.
    same_size = identical(:size!)
    @test holds(same_size) == ["length(x) == 2", "size(x, 1) == 2"]
    @test isempty(holds(identical(:other_integer_type!)))
    @test_throws DimensionMismatch run!(same_size; x=[1.0, 2.0, 3.0])
    @test holds(identical(:absent!)) == ["isnothing(part)"]
    @test "!isnothing(part)" in holds(identical(:present!, (;), 4.0))
    # Two numbers of the run (0.1.97). The build decides nothing, and the run compares the two by their bits, as Julia
    # does: `-0.0 === 0.0` is false and `NaN === NaN` is true, where `==` says the opposite of each. The values are
    # those of the same text in plain Julia, 1.10.12 to 1.14.0-beta2.
    @testset "same_bits_$(chop(string(update)))" for (update, zeros_value, nans_value, equal_value) in
            ((:same!, 2.0, 1.0, 1.0), (:differ!, 1.0, 2.0, 2.0), (:equal!, 1.0, 2.0, 1.0))
        @test S.julia_same_bits(update, -0.0, 0.0, 0.0) == (zeros_value,)
        @test S.julia_same_bits(update, NaN, NaN, 0.0) == (nans_value,)
        @test S.julia_same_bits(update, 1.5, 1.5, 0.0) == (equal_value,)
        s = owned(S.same_bits, update, (; u=-0.0, v=0.0, x=0.0), (:x,))
        for run in ((s; given...) -> run!(s; given...), (s; given...) -> transition!(prepare_julia(s); given...))
            @test only(values(run(s))) == zeros_value
            @test only(values(run(s; u=NaN, v=NaN))) == nans_value
            @test only(values(run(s; u=1.5, v=1.5))) == equal_value
        end
    end
    # Two arrays, and two records (0.1.97): `===` and `!==` are refused where the method is built. Julia's answers
    # for the four texts: two equal arrays are two objects, a name assigned from an array is that array, a copy of it is
    # not, and two records are two objects. What the words advise is built, and gives Julia's value.
    objects = (; w=[1.0, 2.0], v=[1.0, 2.0], m=(; k=2.0, n=1.0), q=(; n=1.0), x=0.0)
    object(update) = owned(S.same_object, update, objects, (:x,))
    julia_object(update) = S.julia_same_object(update, [1.0, 2.0], [1.0, 2.0], S.BesideRecord(1.0), S.BesideRecord(1.0), 0.0)
    @test julia_object(:arrays!) == (2.0,)
    @test julia_object(:copied!) == (2.0,)
    @test julia_object(:copied_anew!) == (2.0,)
    @test julia_object(:records!) == (2.0,)
    @test_throws "`w === v` asks whether two arrays are one object, and a kernel text has no answer to that: every value is a copy here" object(:arrays!)
    @test_throws "Compare what they hold, as in `w == v`" object(:arrays!)
    @test_throws "`u !== w` asks whether two arrays are one object" object(:copied!)
    @test_throws "Compare what they hold, as in `u != w`" object(:copied!)
    @test_throws "`u === w` asks whether two arrays are one object" object(:copied_anew!)
    @test_throws "`m === q` asks whether two records are one object" object(:records!)
    @test_throws "Compare what they hold, field by field, as in `m.n == q.n`" object(:records!)
    @testset "same_object_$(chop(string(update)))" for (update, value) in ((:equal!, 1.0), (:copied_differs!, 2.0), (:fields_equal!, 1.0))
        @test julia_object(update) == (value,)
        s = object(update)
        @test only(values(run!(s))) == value
        @test only(values(transition!(prepare_julia(s)))) == value
    end
    # The same where a side is no plain name, before a later step, and inside a function or a generator. Every text runs
    # in plain Julia, and the ones with two numbers are built and give the same value.
    compared_inputs = (; n=3.0, u=4.0, v=-4.0, w=[4.0, 8.0], y=[4.0, 8.0], flag=true, x=0.0)
    compared(update; more...) = compile_state_transition(S.compared, update, compared_inputs; outputs=(:x,), more...)
    julia_compared(update) = S.julia_compared(update, values(deepcopy(compared_inputs))...)
    both_values(s; given...) = (only(values(run!(s; given...))), only(values(transition!(prepare_julia(s); given...))))
    @testset "compared_$(chop(string(update)))" for (update, value, more) in (
            (:of_method!, 1.0, (;)), (:before_step!, 2.0, (;)), (:of_function!, 1.0, (;)), (:of_array!, 1.0, (;)), (:chosen!, 1.0, (;)),
            (:named_first!, 1.0, (; hints=(; t=1.0))), (:in_sum!, 1.0, (;)), (:in_any!, 1.0, (;)), (:in_generator!, 8.0, (;)),
            (:counted!, 1.0, (;)), (:summed!, 1.0, (;)), (:largest!, 1.0, (;)), (:of_module!, 1.0, (;)), (:part!, 1.0, (;)),
            (:product!, 1.0, (;)), (:in_findfirst!, 2.0, (;)), (:in_pairs!, 2.0, (;)), (:itself!, 1.0, (;)),
            (:never_nothing!, 2.0, (;)))
        @test julia_compared(update) == value
        @test both_values(compared(update; more...)) == (value, value)
    end
    # `x === nothing` as the value of a name. An input that is given as `nothing` is one of the run's values, and the
    # answer there is true. What the build alone knows to be `nothing`, as an argument that the call leaves out, has no
    # value in the run: the text is refused, and never gives false.
    asks_nothing(update, absent=nothing) = compile_state_transition(S.identical, update, (; identical_inputs..., part=absent);
        outputs=(:a,), constants=identical_constants, hints=(; gone=false))
    julia_asks_nothing(update, absent=nothing) = S.julia_identical(update, identical_inputs.a, identical_inputs.b,
        identical_inputs.x, absent; identical_constants...)
    for (update, absent, value) in ((:absent_named!, nothing, 2.0), (:absent_named!, 4.0, 11.0), (:given_named!, nothing, 15.0))
        @test julia_asks_nothing(update, absent) == (value,)
        @test both_values(asks_nothing(update, absent)) == (value, value)
    end
    @test julia_asks_nothing(:left_out_named!) == (6.0,)
    @test_throws "a part that is `nothing` here is read as a value; read it under `if !isnothing(...)`" asks_nothing(:left_out_named!)
    one_object(text, what) = "`$text` asks whether $what are one object, and a kernel text has no answer to that"
    @testset "compared_$(chop(string(update)))" for (update, value, words, advised) in (
            (:of_method_array!, 2.0, one_object("doubled(w) === y", "two arrays"), "as in `doubled(w) == y`"),
            (:before_step_array!, 2.0, one_object("w === renew!()", "two arrays"), "as in `w == renew!()`"),
            (:of_function_array!, 1.0, one_object("identity(w) === w", "two arrays"), "as in `identity(w) == w`"),
            (:chosen_array!, 1.0, one_object("(flag ? w : y) === w", "two arrays"), "as in `(flag ? w : y) == w`"),
            (:with_number!, 2.0, one_object("w === u", "an array and a number"), nothing),
            (:unknown!, 1.0, "`unsure(u) === u`: `===` is built between two numbers alone, and the build does not know here whether " *
                "`unsure(u)` is a number", "Give it a name in a line before, as in `t = unsure(u)`"),
            (:in_sum_array!, 0.0, one_object("w === y", "two arrays"), "as in `w == y`"),
            (:in_any_array!, 2.0, one_object("w === y", "two arrays"), "as in `w == y`"),
            (:in_generator_array!, 12.0, one_object("w !== y", "two arrays"), "as in `w != y`"),
            (:adjoint_array!, 2.0, one_object("w' === y", "two arrays"), "as in `w' == y`"),
            (:in_tuple_array!, 1.0, one_object("a === b", "two arrays"), "as in `a == b`"),
            (:in_tuple_pairs_array!, 1.0, one_object("p[1] === p[2]", "two arrays"), "as in `p[1] == p[2]`"),
            # Two names of one array: the text does not say that they are one, so it is refused whatever the call hands it.
            (:handed_twice!, 1.0, one_object("a === b", "two arrays"), "as in `a == b`"))
        @test julia_compared(update) == value
        @test_throws words compared(update)
        isnothing(advised) ? (@test_throws r"are not the same$" compared(update)) : @test_throws advised compared(update)
    end
    compared_bound(update, given; more...) = compile_state_transition(S.compared_bound, update, (; u=2.0, v=4.0, w=[1.0, 2.0], x=0.0);
        bindings=(; given), outputs=(:x,), more...)
    @test both_values(compared_bound(:number!, a -> 2a)) == (1.0, 1.0)
    @test_throws one_object("given(w) === w", "two arrays") compared_bound(:array!, a -> 2 .* a; hints=(; given=[0.0, 0.0]))
    known_late = owned(S.compared_late, :read!, (; u=0.0, x=0.0), (:x,))
    @test both_values(known_late) == (1.0, 1.0)
    @test both_values(known_late; u=1.0) == (2.0, 2.0)
    @test_throws one_object("w === late", "two arrays") owned(S.compared_late_arrays, :read!, (; w=[0.0], x=0.0), (:x,))
    # A free update. Its first build is silent, and the words of the second one reach the author.
    compared_freely(update) = compile_state_transition(S.two_sides, update, (; a=0.0, b=1.5, w=[1.0, 2.0], limit=-1.5); outputs=(:a,))
    @test both_values(compared_freely(S.compares_numbers!)) == (1.0, 1.0)
    @test both_values(compared_freely(S.compares_no_object!)) == (1.0, 1.0)
    @test_throws one_object("z.w === t", "two arrays") compared_freely(S.compares_arrays!)
    # The equations of a kernel without methods. Julia's `vec` hands on a vector itself, so there `a === w` is true. The
    # build has a shape for `a`, and none for what `any` with a function gives, so the numbers have examples of those.
    same_numbers = compile_state_transition(S.same_numbers, S.reads_numbers!, (; u=4.0, v=-4.0, w=[4.0, 8.0], x=0.0); outputs=(:x,),
        hints=(; found=false, limited=false))
    for (u, value) in ((4.0, 1.0), (8.0, 2.0))
        @test S.julia_same_numbers(u, -4.0, [4.0, 8.0], 0.0) == value
        @test both_values(same_numbers; u) == (value, value)
    end
    same_arrays(update; more...) = compile_state_transition(S.same_arrays, update, (; w=[1.0, 2.0], x=0.0); outputs=(:x,), more...)
    @test S.julia_same_arrays([1.0, 2.0], 0.0) == (1.0, 3.0)
    @test_throws one_object("a === w", "two arrays") same_arrays(S.reads_same!)
    @test_throws "as in `a == w`" same_arrays(S.reads_same!)
    # With an example of `same` nothing else stops the text.
    @test_throws one_object("a === w", "two arrays") same_arrays(S.reads_same!; hints=(; same=true))
    @test both_values(same_arrays(S.reads_total!)) == (3.0, 3.0)
    # The equations of a kernel that a method calls, with what the call hands over.
    called_inputs = (; u=4.0, v=-4.0, w=[4.0, 8.0], X=[4.0 4.0; 8.0 1.0], x=0.0)
    called(update) = compile_state_transition(S.calls_same, update, called_inputs; outputs=(:x,),
        bindings=endswith(String(update), "given!") ? (; given=PureKernel(S.same_value; have=(:a, :b), want=:value)) :
            update === :arrays_applied! ? (; given=PureKernel(S.same_value; have=(:a, :b), want=:value), applied=(a, b, f) -> f(a, b)) : (;))
    @testset "called_$(chop(string(update)))" for (update, value, kernel) in (
            (:numbers!, 1.0, nothing), (:numbers_through!, 2.0, nothing), (:number_cells!, 3.0, nothing), (:numbers_given!, 2.0, nothing),
            (:numbers_object!, 2.0, nothing), (:numbers_dotted!, 1.0, nothing), (:number_entries!, 1.0, nothing),
            (:numbers_in_tuples!, 2.0, nothing), (:numbers_by_object!, 2.0, nothing), (:numbers_by_macro!, 2.0, nothing),
            (:arrays_by_value!, 1.0, nothing), (:arrays_by_macro!, 1.0, "same_by_macro"),
            (:arrays!, 1.0, "same_value"), (:arrays_through!, 1.0, "same_through"), (:arrays_in_arm!, 1.0, "same_value"),
            (:arrays_in_sum!, 12.0, "same_value"), (:array_cells!, 4.0, "same_cell"), (:arrays_given!, 1.0, "given"),
            (:object_in_arm!, 1.0, "same_identity"), (:arrays_object!, 1.0, "object_through"),
            (:arrays_in_group!, 2.0, "same_kernels.same"))
        @test S.julia_calls_same(update, values(deepcopy(called_inputs))...) == value
        if isnothing(kernel)
            @test both_values(called(update)) == (value, value)
        else
            @test_throws one_object("a === b", "two arrays") called(update)
            @test_throws "The comparison is made by the kernel `$kernel`, which is called here" called(update)
        end
    end
    # A place where nobody knows what `===` or a kernel is given, and a comparison of the entries of two values.
    unknown_there(text, name) = "`$text`: the build does not know what `$name` is given there"
    @testset "called_$(chop(string(update)))" for (update, value, words) in (
            (:arrays_reduced!, 1.0, unknown_there("mapreduce(same_value, +, (a,), (b,))", "same_value")),
            (:arrays_listed!, 2.0, unknown_there("listed_kernels[1]", "listed_kernels")),
            (:arrays_by_object!, 1.0, one_object("op(a, b)", "two arrays")),
            (:arrays_in_tuples!, 1.0, one_object("map(===, (a,), (b,))", "two arrays")),
            (:arrays_applied!, 1.0, "the build does not know what `given` is given there"),
            (:arrays_dotted!, 1.0, one_object("(t,) .=== (w,)", "two arrays")))
        @test S.julia_calls_same(update, values(deepcopy(called_inputs))...) == value
        @test_throws words called(update)
    end
    # A kernel of the block around the text. In Julia each of the texts with an array compares one array with itself.
    enclosed_same(update) = compile_state_transition(S.enclosed_same, update, (; u=4.0, v=-4.0, w=[4.0, 8.0], x=0.0); outputs=(:x,))
    @test both_values(enclosed_same(:numbers!)) == (4.0, 4.0)
    for (update, name) in ((:arrays!, "same_there"), (:arrays_through!, "same_through"))
        @test_throws one_object("a === b", "two arrays") enclosed_same(update)
        @test_throws "The comparison is made by the kernel `$name`, which is called here" enclosed_same(update)
    end
    # What the build asks of the names in the head of a call leaves the value of the text as it is.
    @testset "names_$(chop(string(update)))" for (update, out, value) in ((:in_function!, :z, [20.0, 36.0]),
            (:in_call!, :x, 16.0), (:in_index!, :x, 6.0), (:unread_in_sum!, :x, 12.0), (:unread_in_map!, :x, 8.0))
        inputs = (; head_slope=4.0, k=2, v=3.0, w=[4.0, 8.0], x=0.0, z=zeros(2))
        @test S.julia_names_in_heads(update, values(deepcopy(inputs))...)[out] == value
        @test both_values(compile_state_transition(S.names_in_heads, update, inputs; outputs=(out,))) == (value, value)
    end
    @testset "$name" for (name, equations) in pairs(S.LATE_EQUATIONS)
        in_julia = Core.eval(S, :((u, w, x) -> ($(equations.args...); same ? 1.0 : 2.0)))
        @test Base.invokelatest(in_julia, 4.0, [1.0, 2.0], 0.0) == 1.0
        kernel = Core.eval(S, :(@kernel $name(u, w, x) = $equations))
        late(update; more...) = Base.invokelatest(compile_state_transition, kernel, update, (; u=4.0, w=[1.0, 2.0], x=0.0);
            outputs=(:x,), more...)
        @test_throws "`s === t`: `===` is built between two numbers alone, and the build does not know here whether" late(S.reads_same!;
            hints=(; same=true))
        @test Base.invokelatest(both_values, late(S.reads_total!)) == (3.0, 3.0)
    end
    takes_in(update; more...) = compile_state_transition(S.takes_in_same, update, (; u=4.0, w=[1.0, 2.0], x=0.0); outputs=(:x,), more...)
    @test_throws one_object("a === b", "two arrays") takes_in(S.reads_same_value!; hints=(; same=1.0))
    @test_throws "The comparison is made by a kernel that is called here" takes_in(S.reads_same_value!; hints=(; same=1.0))
    @test both_values(takes_in(S.reads_total!)) == (3.0, 3.0)
    # The question waits for the examples of both sides. One that never got them is refused, not passed over: here
    # `gone` is no quantity of the source.
    unanswered = ReactiveKernelMethods.MethodSource(; inputs=(; u=1.0))
    ReactiveKernelMethods._kernel_identity!((; source=unanswered), :(===), :(u === gone), (:u, :gone), (:u, :gone), (:u, :gone), (),
        ReactiveKernelMethods._TextPlace(S))
    @test_throws "whether `gone` is a number" ReactiveKernelMethods._resolve_layouts!(unanswered)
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
    rounds = (; count=[7, 8], index=[9, 9, 9], x=[1.0, 2.0, 3.0], X=[1.0 2.0; 3.0 4.0], a=0.0)
    cases = [
        decided...,
        left...,
        # A loop over three ranges, one whose second range counts up to the index
        # of the first, and one inside a loop that `break` leaves.
        "nest_three_ranges" => (owned(S.nests, :three_ranges!, nested, (:a,)), (26.0,), 0),
        "nest_dependent_range" => (owned(S.nests, :dependent_range!, nested, (:a,)), (15.0,), 0),
        "nest_inside_a_loop" => (owned(S.nests, :inside_a_loop!, nested, (:a,)), (6.0,), 0),
        # Loops of a state with inputs named `count` and `index`.
        ("round_$name" => (owned(S.round_names, Symbol(name, :!), rounds, (:a,)), (expected,), 0) for (name, expected) in
            (("entries", 14.0), ("columns", 5.0), ("numbered", 14.0), ("plain", 6.0), ("parts", 12.0),
                ("handed", 6.0), ("asked", 3.0), ("reassigned", 12.0), ("left", 3.0)))...,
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
        # x'y = 11 and x'Ay = 3 + 2 * 2 * 4 = 19, with A = diag(1, 2): 2 * 11 + 19 + 2.
        "product_of_two_vectors" => (owned(S.weighed_by_transpose, :weigh!, (; x=[1.0, 2.0], y=[3.0, 4.0],
            A=[1.0 0.0; 0.0 2.0], scale=2.0), (:total,)), (43.0,), 0),
        "product_by_dot" => (owned(S.weighed_by_dot, :weigh!, (; x=[1.0, 2.0], y=[3.0, 4.0], scale=2.0), (:total,)),
            (22.0,), 0),
        # Twice x'y is 22, and x'Ay = 19 as above: 2 * 22 + 19.
        "product_by_named_row" => (owned(S.weighed_by_row, :weigh!, (; x=[1.0, 2.0], y=[3.0, 4.0], A=[1.0 0.0; 0.0 2.0],
            scale=2.0), (:total,)), (63.0,), 0),
        # x'A is [1 4].
        "input_transposed" => (owned(S.turns_given, :turn!, (; r=transpose([1.0, 2.0]), A=[1.0 0.0; 0.0 2.0]), (:turned,)),
            ([2.0 8.0],), 0),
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
        "member_update_names_a_local" => (owned(S.named_as_a_local, :raise!, (; part=[1.0, 2.0], x=4.0, whole_n=1.0, whole_total=2.0),
            (:whole_total, :x)), (4.0, 7.0), 0),
        "member_as_argument" => (owned(S.two_tallies, :raise!, (; tallies..., x=3.0), (:whole_n, :whole_total, :spread)),
            (1.0, 5.0, 1.0), 0),
        "member_of_member" => (owned(S.holder_of_holder, :deep!, (; x=3.0, held_inside_n=0.0, held_inside_total=1.0),
            (:held_inside_n, :held_inside_total)), (2.0, 13.0), 0),
        "member_observed" => (owned(S.watched, :run!, (; walked..., count=3), (:x, :n, :total, :seen, :last)),
            (4.5, 3, 7.5, 2, 3), 0),
        "member_observed_not_reached" => (owned(S.watched, :run!, (; walked..., count=1), (:x, :n, :total, :seen, :last)),
            (1.5, 1, 0.0, 0, 1), 0),
        "member_observed_handed_on" => (owned(S.watched, :run_relayed!, walked, (:x, :n, :total, :seen, :last)),
            (3.0, 2, 6.0, 2, 0), 0),
        "member_observed_by_none" => (owned(S.watched, :run_quiet!, (; walked..., count=3), (:x, :n, :total, :seen, :last)),
            (4.5, 3, 0.0, 0, 7), 0),
        "member_observer_answers" => (owned(S.watched, :run_choosy!, walked,
            (:x, :n, :seen, :choosy_kept_total)), (3.0, 1, 2, 4.5), 0),
        "member_observed_alone" => (owned(S.walk, :go!, (; x=0.0, n=0, step=1.5, count=3), (:x, :n)), (4.5, 3), 0),
        "member_observer_reads_record" => (owned(S.watched, :run_marked!, walked, (:x, :n, :total, :last)),
            (3.0, 2, 2.25, 2), 0),
        "member_record_read" => (owned(S.watched, :read_marked!, walked, (:x, :total)), (1.5, 1.5), 0),
        "member_record_alone" => (owned(S.marked_walk, :advance!, (; x=0.0, n=0, step=1.5), (:x, :n, :half)),
            (1.5, 1, 0.75), 0),
        "member_observer_bound" => (compile_state_transition(S.choosy_walk, :advance!,
            (; x=0.0, n=0, step=1.5, kept_n=0.0, kept_total=0.5); outputs=(:x, :n, :kept_total),
            bindings=(; keep! = S.add_position!)), (1.5, 1, 2.0), 0),
        # The update is a free one. It adds each position to the tally that the walk hands it, which starts at
        # 0.5, and answers whether the position is above 1: 1.5 and 3.0 both are.
        "member_observer_free" => (owned(S.free_observer, :run!,
            (; x=0.0, n=0, step=1.5, choosy_kept_n=0.0, choosy_kept_total=0.5), (:x, :n, :choosy_kept_total)),
            (3.0, 2, 5.0), 0),
        # A free update whose answer the held state keeps, and the same one bound where the state is compiled.
        "member_given_free_update" => (owned(S.gives_free_update, :run!, measured, (:y,)), (1.5,), 0),
        "update_input_bound" => (compile_state_transition(S.takes_measure, :take!, measured; outputs=(:y,),
            bindings=(; measure! = S.half_of!)), (1.5,), 0),
        "update_input_bound_and_handed_on" => (compile_state_transition(S.hands_update_on, :run!, measured; outputs=(:y,),
            bindings=(; ask! = S.half_of!)), (1.5,), 0),
        "member_record_made" => (owned(S.spanned, :run!, span, (:path_left, :path_right, :width, :path_grown)),
            ((; x=[1.0, 2.0], v=[0.5, -1.0]), (; x=[2.0, 0.0], v=[0.5, -1.0]), [1.0, -2.0], 2), 0),
        "member_record_handed_on" => (owned(S.spanned, :run_handed!, span, (:path_right, :width)),
            ((; x=[1.5, 1.0], v=[0.5, -1.0]), [0.5, -1.0]), 0),
        # `one` starts at 0 and `two` at 10, and each grows by one. Both are handed on, so that taking the one
        # for the other shows whichever of them is found first.
        "member_two_of_one_text" => (owned(S.held_twice, :run!, (; x=0.0), (:x, :one_left, :two_left)),
            (11.0, (; x=1.0), (; x=11.0)), 0),
        "member_second_of_one_text" => (owned(S.held_twice, :run_second!, (; x=0.0), (:x, :one_left, :reached)),
            (11.0, (; x=0.0), 11.0), 0),
        "member_writes_given_tuple" => (owned(S.holds_shifted_mean, :go!, (; stats=(; n=2.0, mu=1.0)), (:stats,)),
            ((; n=2.0, mu=2.0),), 0),
        "member_bank" => (owned(S.holds_bank, :run!, bank, (:root, :held_root_moment)), Tuple(P.tree(xs, q)), 0),
        "member_record_carried" => (owned(S.summarized, :take!, (; x=3.0, stats_a=(; n=1.0, mu=1.0, var=0.5)),
            (:stats_a, :spread, :center)), ((; n=2.0, mu=2.0, var=2.25), 1.5, 2.0), 0),
        "member_joined" => (owned(S.holds_counting, :run!, (; x=1.5, last=0, rounds=3, count_n=0, count_sum=0.0, count_done=0),
            (:count_n, :count_sum, :count_done, :last, :mean)), (3, 4.5, 1, 30, 1.5), 0),
        "joined_alone" => (owned(S.counting, :go!, (; x=1.5, rounds=3, n=0, sum=0.0, done=0), (:n, :sum, :done)),
            (3, 4.5, 1), 0),
        "joined_observed_inside" => (owned(S.counting_seen, :go!, (; x=1.5, rounds=3, n=0, sum=0.0, done=0, last=0),
            (:n, :last)), (3, 3), 0),
        # Several states compiled together, where one takes an update among its inputs: the update is the
        # one that another of them defines, and without such a state the default `nothing` calls nothing.
        "together_observed_inside" => (owned((S.counter, S.driver, S.last_seen), :go!,
            (; x=1.5, rounds=3, n=0, sum=0.0, done=0, last=0), (:n, :last)), (3, 3), 0),
        "together_observed_by_none" => (owned((S.counter, S.driver), :go!, (; x=1.5, rounds=3, n=0, sum=0.0, done=0),
            (:n, :sum, :done)), (3, 4.5, 1), 0),
        "together_required_update" => (owned((S.asks, S.hears), :step!, (; x=1.0, heard=0.0), (:x, :heard)),
            (2.0, 2.0), 0),
        "stored_row" => (stored(:keep!, ring, (:rows, :slot)), (with_row(2, x), 3), 0),
        "stored_row_skipped" => (stored(:keep!, (; ring..., picked=false), (:rows, :slot)), (rows, 2), 0),
        "stored_row_read_first" => (stored(:add!, ring, (:rows,)), (with_row(2, [13.0, 24.0]),), 0),
        "stored_either_high" => (stored(:either!, ring, (:rows,)), (with_row(2, x),), 0),
        "stored_either_low" => (stored(:either!, (; ring..., slot=1), (:rows,)), (with_row(3, 2 .* x),), 0),
        "stored_columns" => (stored(:columns!, ring, (:draws,)), (with_columns((1, 3)),), 0),
        "stored_after_return" => (stored(:leave!, ring, (:rows,)), (with_row(2, x),), 0),
        "stored_returned_early" => (stored(:leave!, (; ring..., picked=false), (:rows,)), (rows,), 0),
        "stored_after_continue" => (stored(:skip!, ring, (:draws,)), (with_columns((1, 3, 4)),), 0),
        "negation" => (owned(S.negated, :turn!, (; flags=[true, false, true], done=false), (:flags, :done)),
            ([false, true, false], true), 0),
        "scale_fit" => (owned(S.scale_window, :refit!, window(5), (:scales, :skipped, :n, :q_total)),
            ([0.5, 2.0, 9.0], [false, false, true], 0, zeros(3)), 0),
        "scale_fit_one_point" => (owned(S.scale_window, :refit!, window(1), (:scales, :skipped)),
            ([1.0, 1.0, 9.0], [true, true, true]), 0),
        "scale_fit_positions" => (owned(S.scale_window, :refit_positions!, window(5), (:scales, :skipped, :center)),
            ([sd(points[:, 1]), sd(points[:, 2]), 9.0], [false, false, true], [0.8, 0.0, 2.0]), 0),
        "scale_window_point" => (owned(S.scale_window, :see!, window(4), (:n, :q_total, :g_squares)),
            (5, sums(points)[2], sums(slopes)[3]), 0),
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
        # A method without `!` owns the names it assigns, one set for each call: one method with a vector and
        # with a matrix, and a method's `total` beside the state's, which stays 0.5 and is read after the call.
        "own_names_two_shapes" => (owned(S.own_names, :two_shapes!, (; v=[1.0, 2.0], w=[1.0 2.0; 3.0 4.0], total=0.5), (:v, :w)),
            ([2.0, 3.0], [2.0 3.0; 4.0 5.0]), 0),
        "own_names_beside_the_state's" => (owned(S.own_names, :inside!, (; v=[1.0, 2.0], w=[1.0 2.0; 3.0 4.0], total=0.5), (:v,)),
            ([8.5, 12.5],), 0),
        # A method without `!` may draw. The stream begins at draw 2.
        (name => (owned(S.own_draws, update, (; y=1.0, rng=random_stream(3, 2)), (:y,)),
                (1 + ReactiveKernels.random_uniform(Int64(3), Int64(at)),), 0)
            for (name, update, at) in (("own_draws_given", :given!, 2), ("own_draws_named", :named!, 2),
                ("own_draws_default", :default!, 2), ("own_draws_through", :through!, 2), ("own_draws_apart", :apart!, 7),
                ("own_draws_onward", :onward!, 7)))...,
        # The caller's stream stays where it was: its next draw is the one at 2.
        "own_draws_onward_record" => (owned(S.own_draws_record, :onward!, (; y=1.0, rng=random_stream(3, 2)), (:y,)),
            (1 + ReactiveKernels.random_uniform(Int64(3), Int64(7)) + ReactiveKernels.random_uniform(Int64(3), Int64(2)),), 0),
        "own_draws_operand_first" => (owned(S.own_draws, :ahead!, (; y=1.0, rng=random_stream(3, 2)), (:y,)), (23.0,), 0),
        # A transition that is a method without `!` gives what the method returns, under the name of its `return`.
        "pure_recurrence" => (owned(S.cascade, :settled, (; x=[1.0, 2.0], L=[0.0 0.0; 0.5 0.0]), (:energy,)), (3.625,), 0),
        "pure_with_arguments" => (owned(S.springs, :energy, (; stiffness=2.0, a=[1.0, 2.0], b=[3.0, 5.0]), (:value,)), (13.0,), 0),
        "mapped_kernel" => (owned(S.descent, :step!, (; columns..., rate=0.5), (:X, :values)), (descended, [4.5, 4.5, 0.5]), 0),
        "mapped_given_kernel" => (compile_state_transition(S.descent, :given!, (; columns..., rate=0.5);
            bindings=(; cell=S.projection), outputs=(:X,)), (descended,), 0),
        "mapped_numbers" => (owned(S.ledger, :total, (; v=[1.0, 2.0, 3.0], w=[1.0, -1.0]), (:result,)), (24.0,), 0),
    ]
    # Each of these is built by itself, so that one which is refused costs its own test and not the list. They stand in
    # the list for the tests below, that under JAX too.
    twofold = PureKernel(S.twofold; have=(:x,), want=(; doubled=:value))
    one_result(update) = compile_state_transition(S.one_named_result, update, (; x=[1.0, 10.0]);
        bindings=(; twice=twofold), outputs=(:x,))
    own_array(update; state=S.own_arrays, outputs=(:out,)) = owned(state, update, (; x=2.0, out=0.0), outputs)
    @testset "$name builds" for (name, build, expected) in (
            ("one_result_in_equation", () -> one_result(:held!), ([3.0, 30.0],)),
            ("one_result_in_update", () -> one_result(:taken!), ([3.0, 30.0],)),
            ("results_in_equation_by_place", () -> traced(:read!; state=S.results_by_place), (4 * exp(0.75),)),
            # Without an entry value for such an array the method is refused: "is read before it is assigned". 0.1.96
            # refused the update outside the state so.
            ("own_array_of_numbers", () -> own_array(:numbers!), (22.0,)),
            ("own_array_of_named_tuples", () -> own_array(:records!), (13.0,)),
            ("own_array_of_each_call", () -> own_array(:twice!), (3322.0,)),
            ("own_array_in_rounds", () -> own_array(:rounds!), (132.0,)),
            ("own_array_beside_two_of_its_name", () -> own_array(:beside!), (29.0,)),
            ("own_array_of_an_update_outside", () -> own_array(:outside!), (2244.0,)),
            ("own_array_in_a_held_state", () -> own_array(:go!; state=S.holds_own_arrays), (13.0,)),
            ("own_array_of_a_transition", () -> own_array(:first_kept; outputs=(:low,)), (6.0,)))
        push!(cases, name => (build(), expected, 0))
        @test first(last(cases)) == name
    end
    @test calls[] == 0
    @testset "$name" for (name, (s, expected, n)) in cases
        native = prepare_julia(s)
        calls[] = 0
        @test isapprox_values(values(run!(s)), expected)
        @test calls[] == n
        @test isapprox_values(values(transition!(native)), expected)
        @test calls[] == 2n
    end
    # A default sees the arguments declared before it and no later one, also where the call gives the later one
    # (0.1.97). Each is built by itself and held to the same text in plain Julia, which gives these values from 1.10.12
    # to 1.14.0-beta2. Up to 0.1.96 the default of `a` read the 7 that the call gives for `n`: `x` was 84 in
    # `given_outside!` and in `given_later!`, and 77 in `given_named!`. The two that leave `n` out are the control:
    # they gave Julia's value before.
    @testset "scope_$(chop(string(method)))" for (method, value) in ((:given_outside!, 76.0), (:default_later!, 56.0),
            (:given_later!, 76.0), (:default_named!, 53.0), (:given_named!, 73.0))
        expected = S.julia_default_scope(method, 3.0, 0.0)
        @test expected == (value, 3.0)
        s = owned(S.default_scope, method, (; n=3.0, x=0.0), (:x, :n))
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    # The name that a default calls. `round` is Julia's function in the default, also where an argument declared after
    # it is called `round`: 0.1.96 built both and gave these values, by reading. The update `step_one!` that a default
    # calls is the state's, also where the call gives `step_ten!` under that name: up to 0.1.96 the default called the
    # given one, which by reading gives `x` 2313 and `n` 23. Each text is held to plain Julia, 1.10.12 to 1.14.0-beta2.
    @testset "scope_$(chop(string(method)))" for (method, value) in ((:default_called!, 52.0), (:given_called!, 72.0))
        expected = S.julia_default_called(method, 3.0, 0.0)
        @test expected == (value, 3.0)
        s = owned(S.default_called, method, (; n=3.0, x=0.0), (:x, :n))
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    @testset "scope_given_step" begin
        expected = S.julia_default_step(3.0, 0.0)
        @test expected == (1404.0, 14.0)
        s = owned(S.default_step, :given_step!, (; n=3.0, x=0.0), (:x, :n))
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    # A free update whose body assigns the later argument: the default reads the state's `n`, 3, and not the update's
    # own. Up to 0.1.96 it read the update's own: by reading, `x` was 94 where the call gives 7, and where the call
    # leaves `n` out the default read a name that has no value yet.
    @testset "scope_assigned_$(chop(string(method)))" for (method, given, value) in ((:left_out!, false, 66.0), (:given!, true, 86.0))
        expected = S.julia_default_assigned(given, 3.0, 0.0)
        @test expected == (value, 3.0)
        s = owned(S.default_assigned, method, (; n=3.0, x=0.0), (:x, :n))
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    # A name beside a later step, at the three places that keep a name as a name. `tick!` adds one to `n` and returns
    # ten times the new value. The values are those of the same text in plain Julia, 1.10.12 to 1.14.0-beta2. Up to
    # 0.1.96 the name was read after the step: the first value was 2 in `step_after_name!`, `step_after_keyword!`,
    # `step_in_tuple!` and `step_returned!`, and 4 in `step_returned_computed!`. `step_by_call!` is the control: Julia
    # reads that name when it makes the call, after the step, and so did 0.1.96.
    @testset "beside_$(chop(string(method)))" for (method, first_value) in ((:step_after_name!, 1.0),
            (:step_after_keyword!, 1.0), (:step_by_call!, 2.0), (:step_in_tuple!, 1.0), (:step_returned!, 1.0),
            (:step_returned_computed!, 2.0))
        expected = S.julia_beside(method, 1.0, 0.0, 0.0)
        @test expected == (first_value, 20.0, 2.0)
        s = owned(S.beside_a_step, method, (; n=1.0, x=0.0, y=0.0), (:x, :y, :n))
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    @testset "a field one dot deep before the `;` is read when the call is made" begin
        # Julia 1.10 to 1.13 read `m.n` when they make the call, after the keyword's step: 2. Julia 1.14.0-beta2
        # reads it before the step and gives 1, so the next line fails there. Julia means that change: its new
        # lowering computes the arguments of a call with a keyword from left to right, a field among them, and only
        # a name that stands alone is still read late. The build follows the released versions (`_read_when`), and
        # this line is where a run on 1.14 shows it.
        @test S.julia_beside_field(S.BesideRecord(1.0), 0.0, 0.0) == (2.0, 20.0, 2.0)
        s = owned(S.beside_a_field, :step_by_call!, (; m=(; n=1.0), x=0.0, y=0.0), (:x, :y))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.y) == (2.0, 20.0)
        end
    end
    # A keyword written with a comma, in the call of an update that has something after the `;`. `tick!` adds one to
    # `n`, which is 1, and returns ten times the new value; `x`, the first value, is what the keyword `a` got. The
    # values are those of the same text in plain Julia, 1.10.12 to 1.14.0-beta2.
    # - 0.1.96 read the name when it made the call, after every step: 2 for `comma_after_step!` as here, 3 for
    #   `comma_between_steps!` and 2 for `comma_before_step!`.
    # - A hold of the name before every later step gives 1 for all three, which is wrong for the first two: Julia
    #   reads the name after the steps before the `;`.
    # - The last two are the controls, which no version read otherwise.
    @testset "gathered_$(chop(string(method)))" for (method, expected) in ((:comma_after_step!, (2.0, 21.0, 2.0)),
            (:comma_between_steps!, (2.0, 50.0, 3.0)), (:comma_before_step!, (1.0, 21.0, 2.0)),
            (:comma_by_call!, (2.0, 21.0, 2.0)), (:comma_computed!, (3.0, 21.0, 2.0)))
        @test S.julia_gathered(method, 1.0, 0.0, 0.0) == expected
        s = owned(S.gathered_keyword, method, (; n=1.0, x=0.0, y=0.0), (:x, :y, :n))
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    @testset "a field one dot deep in a keyword written with a comma is read where the keywords are gathered" begin
        # Julia 1.10 to 1.13 read `m.n` after the step before the `;`: 2. Julia 1.14.0-beta2 reads it where it
        # stands, before the step, and gives 1, so the next line fails there. Julia means that change, as at
        # `julia_beside_field` above. The build follows the released versions (`_read_when`), and this line is
        # where a run on 1.14 shows it.
        @test S.julia_gathered_field(S.BesideRecord(1.0), 0.0, 0.0) == (2.0, 21.0, 2.0)
        s = owned(S.gathered_field, :comma_after_step!, (; m=(; n=1.0), x=0.0, y=0.0), (:x, :y))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.y) == (2.0, 21.0)
        end
    end
    # A name before a step that writes into what it holds, or that gives the name another value. The values are those of
    # the same text in plain Julia, 1.10.12 to 1.14.0-beta2: `x`, and what the state holds after the call.
    built(expected, s) = for out in (run!(s), transition!(prepare_julia(s)))
        @test isapprox_values(values(out), expected)
    end
    old, poked, zeroed = [1.0, 2.0], [5.0, 2.0], [0.0, 0.0]
    @testset "beside_array_$(chop(string(update)))_$flag" for (update, x, w) in ((:in_place!, 8.0, poked), (:anew!, 4.0, zeroed),
            (:anew_then_in_place!, 4.0, [5.0, 0.0]), (:anew_then_called!, 4.0, [5.0, 0.0]), (:anew_if!, 4.0, nothing),
            (:two_steps!, 5.0, [5.0, 0.0]), (:two_arguments!, 5.0, [5.0, 0.0]), (:summed!, 4.0, poked), (:copied!, 4.0, poked),
            (:entry!, 2.0, poked), (:dotted!, 6.0, poked), (:keyword_in_place!, 8.0, poked), (:keyword_anew!, 1.0, zeroed),
            (:handed_in_place!, 8.0, poked), (:handed_anew!, 4.0, zeroed), (:literal_in_place!, 8.0, poked),
            (:literal_anew!, 4.0, zeroed), (:returned_in_place!, 8.0, poked), (:returned_anew!, 4.0, zeroed)),
            flag in (isnothing(w) ? (true, false) : (true,))
        expected = (x, something(w, flag ? zeroed : old))
        @test S.julia_beside_array(update, copy(old), 0.0, flag) == expected
        built(expected, owned(S.beside_array, update, (; w=old, x=0.0, flag), (:x, :w)))
    end
    @testset "beside_group_$(chop(string(update)))" for (update, expected) in ((:in_place!, (11.0, poked)), (:anew!, (7.0, zeroed)))
        @test S.julia_beside_group(update, copy(old), 3.0, 0.0) == expected
        built(expected, owned(S.beside_group, update, (; w=old, n=3.0, x=0.0), (:x, :w)))
    end
    @testset "beside_number_$(chop(string(update)))_$flag" for (update, x) in ((:anew_if!, 4.0), (:handed_anew_if!, 4.0), (:own!, 17.0)),
            flag in (true, false)
        expected = (x, flag || update === :own! ? 7.0 : 3.0)
        @test S.julia_beside_number(update, 3.0, 0.0, flag) == expected
        built(expected, owned(S.beside_number, update, (; n=3.0, x=0.0, flag), (:x, :n)))
    end
    fields = (; n=1.0, w=old, v=[7.0])
    object() = S.BesideFields(1.0, copy(old), [7.0])
    @testset "beside_field_$(chop(string(update)))_$flag" for (update, x, n, w) in ((:field_in_place!, 8.0, 1.0, poked),
            (:field_anew!, 4.0, 1.0, zeroed), (:other_field!, 4.0, 1.0, old), (:above_anew!, 4.0, 5.0, zeroed),
            (:field_assigned!, 2.0, 1.0, zeroed), (:in_place!, 9.0, 5.0, old), (:anew!, 5.0, 5.0, zeroed),
            (:anew_if!, 5.0, nothing, nothing), (:in_place_and_put!, 6.0, 20.0, old), (:anew_and_put!, 2.0, 5.0, zeroed)),
            flag in (isnothing(n) ? (true, false) : (true,))
        expected = (x, something(n, flag ? 5.0 : 1.0), something(w, flag ? zeroed : old))
        @test S.julia_beside_fields(update, object(), 0.0, flag) == expected
        s = owned(S.beside_field, update, (; m=fields, x=0.0, flag), (:x, :m))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.m.n, out.m.w) == expected
        end
    end
    @testset "beside_given_$(chop(string(update)))" for (update, expected) in ((:array!, (4.0, 2.0, 1.0)),
            (:number!, (2.0, 2.0, 1.0)), (:record!, (5.0, 1.0, 2.0)), (:same_record!, (6.0, 2.0, 1.0)),
            (:both_given!, (0.0, 8.0, 1.0)), (:computed!, (7.0, 1.0, 1.0)))
        @test S.julia_beside_given(update, object(), object(), 0.0) == expected
        s = owned(S.beside_given, update, (; m=fields, q=fields, x=0.0), (:x, :m, :q))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.m.n, out.q.n) == expected
        end
    end
    @testset "a stream is handed to an update as itself after a step that draws from it" begin
        drawn(at) = ReactiveKernels.random_uniform(Int64(3), Int64(at))
        s = owned(S.beside_stream, :step_then_draw!, (; rng=random_stream(3, 2), x=0.0), (:x, :rng))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.rng) == (drawn(2) + 10 * drawn(3), random_stream(3, 4))
        end
    end
    # `own_copy!` is `6 + 16 + 1`: the 6 is read before `renew_n!` changes what `double` is computed from.
    @testset "beside_named_$(chop(string(update)))" for (update, expected) in ((:own_copy!, (23.0, 1.0, 1.0)),
            (:halved!, (2.5, 1.0, 1.0)), (:one_more!, (6.0, 1.0, 1.0)), (:under_self!, (8.0, 1.0, 1.0)),
            (:second_name!, (8.0, 1.0, 1.0)), (:by_second_name!, (8.0, 1.0, 1.0)), (:named_in_step!, (9.0, 1.0, 1.0)),
            (:let_in_step!, (11.0, 1.0, 1.0)), (:arm_not_built!, (4.0, 1.0, 1.0)), (:named_in_call!, (0.0, 2.0, 1.0)),
            (:argument_of_that_name!, (0.0, 5.0, 20.0)))
        @test S.julia_beside_named(update, copy(old), 3.0, object(), object(), 0.0) == expected
        s = owned(S.beside_by_name, update, (; w=old, n=3.0, m=fields, q=fields, x=0.0), (:x, :m, :q))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.m.n, out.q.n) == expected
        end
    end
    @testset "beside_handed_$(name)_$ending" for (name, in_place, anew) in ((:chosen, 8.0, 4.0), (:entry, 10.0, 6.0),
            (:as_vector, 8.0, 4.0), (:turned, 8.0, 4.0), (:viewed, 6.0, 2.0), (:either_by_update, 8.0, 4.0),
            (:either_in_tuple, 8.0, 4.0), (:either, 8.0, 4.0), (:itself, 8.0, 4.0), (:first_given, 8.0, 4.0),
            (:slice, 6.0, 2.0), (:without_axis, 8.0, 4.0)), (ending, x) in ((:in_place, in_place), (:anew, anew))
        kernel, julia = Symbol(name, :_, ending), Symbol(:julia_, name, :_, ending)
        @test getfield(S, julia)(copy(old), [3.0, 4.0], 0.0, true) == x
        # The build holds the value of before the step and knows no shape for these six expressions with an array.
        if ending === :anew && name in (:chosen, :viewed, :itself, :first_given, :slice, :without_axis)
            @test_throws "the build knows no shape for" owned(getfield(S, kernel), :go!,
                (; w=old, v=[3.0, 4.0], x=0.0, flag=true), (:x,))
            continue
        end
        built((x,), owned(getfield(S, kernel), :go!, (; w=old, v=[3.0, 4.0], x=0.0, flag=true), (:x,)))
    end
    # Julia hands on `w` itself where its type is that of `v`, and otherwise a new array.
    @testset "what `oftype` was given, before a later step" begin
        @test S.julia_converted_anew(copy(old), [3.0, 4.0], 0.0, true) == 4.0
        built((4.0,), owned(S.converted_anew, :go!, (; w=old, v=[3.0, 4.0], x=0.0, flag=true), (:x,)))
        text = :(@kernel converted_in_place(w, v, x, flag) = begin
            $(S.beside_handed(S.BESIDE_CONVERTED, :(poke!())).args...)
        end)
        @test_throws "a kernel update cannot use `oftype(v, w)` before a later step of `total_with(oftype(v, w), poke!())` " *
            "that writes into `w`; write `oftype(v, w)` and the step in two statements, in the order that you mean" macroexpand(S, text)
    end
    called(update) = owned(S.beside_called, update, (; w=old, n=3.0, x=0.0), (:x, :w))
    @testset "beside_called_$(chop(string(update)))" for (update, expected) in ((:in_place!, (8.0, poked)), (:anew!, (4.0, zeroed)),
            (:by_keyword!, (8.0, poked)), (:in_update!, (8.0, poked)), (:given_other!, (4.0, old)))
        @test S.julia_beside_called(update, copy(old), 3.0, 0.0) == expected
        built(expected, called(update))
    end
    @testset "what an expression hands on, and what each part of it reads" begin
        handed(x) = ReactiveKernelMethods._handed_on(S, x)
        for x in (:(vec(w)), :(view(w, 1:n)), :(selectdim(w, 1, n)), :(dropdims(w; dims=n)), :(dropdims(w, dims=(n,))), :(identity(w)),
                :(Symmetric(w)), :(Symmetric(w, :L)), :(LowerTriangular(w)), :(@view w[n:end]), :(vec(w')))
            @test handed(x) == [:w]
        end
        @test handed(:(ifelse(flag, w, v))) == handed(:(something(w, v))) == handed(:(flag ? w : v)) == [:w, :v]
        # Whether `oftype` hands on what it was given is not known here, so it is found by itself.
        @test isempty(handed(:(oftype(v, w))))
        others = []
        ReactiveKernelMethods._each_handed(identity, y -> (push!(others, y); y), S, :(flag ? (oftype(v, w), 1.0) : v))
        @test :(oftype(v, w)) in others
        # An entry of a written tuple is one of its parts.
        @test handed(:((w, v)[1])) == handed(:((; a=w, b=v).b)) == [:w, :v]
        # What copies, and a function of the module.
        @test all(x -> isempty(handed(x)), (:(Diagonal(w)), :(copy(w)), :(w .+ 1), :(total_with(w, 1.0)), :(vec(w...))))
        # What stands beside the array is held where a step can change it. `end` belongs to the array.
        parts = []
        ReactiveKernelMethods._each_handed(identity, y -> (push!(parts, y); y), S, :(@view w[at[1]:2, n, end]))
        @test parts == [:(at[1]), :n]
    end
    @testset "a step writes into the caller's array, and an update that was given it has a copy" begin
        @test S.julia_beside_copy(copy(old), 0.0) == 8.0
        built((4.0, poked), owned(S.beside_copy, :given_array!, (; w=old, x=0.0), (:x, :w)))
    end
    @testset "a held state before its own step is itself: $update" for (update, w) in ((:look_first!, [4.0, 5.0]),
            (:poke_first!, [6.0, 3.0]))
        built((w,), owned(S.beside_holder_alone, update, (; w=old, x=0.0), (:w,)))
    end
    more(update, part) = owned(S.beside_more, update, (; w=old, m=fields, q=fields, x=0.0, flag=true, part), (:x, :m, :q))
    @testset "beside_more_$(chop(string(update)))_$part" for (update, part, expected) in (
            (:identity_of_it!, nothing, (3.0, 2.0, 1.0)), (:either_of_them!, nothing, (3.0, 2.0, 1.0)),
            (:first_given!, nothing, (3.0, 2.0, 1.0)), (:number_first!, nothing, (4.0, 1.0, 1.0)),
            (:array_first!, nothing, (7.0, 1.0, 1.0)),
            (:put_beside_an_arm!, 1.0, (3.0, 20.0, 1.0)), (:read_it!, 1.0, (2.0, 1.0, 1.0)), (:read_other!, nothing, (6.0, 5.0, 1.0)),
            (:held_before_two!, nothing, (5.0, 1.0, 1.0)), (:two_statements!, nothing, (9.0, 1.0, 1.0)))
        @test S.julia_beside_more(update, copy(old), object(), object(), 0.0, true, part) == expected
        s = more(update, part)
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.m.n, out.q.n) == expected
        end
    end
    # Where the build knows that the call would not get what Julia hands it, the method is refused. A record that a step
    # gives another value on some path, before an update that writes into it. A record that one step writes through its
    # own argument, and another gives a new value. And a step from outside the state that writes what the name holds.
    advice(name) = "say which of the two the call takes: give the value a name in a statement before the call, as in " *
        "`before = $name`, or write the step in a statement before the call"
    beside(name, step, what) = "`$name` is read before the later step `$step(...)` of the same statement, which $what; " * advice(name)
    @testset "beside_refused_$(chop(string(update)))" for (update, words) in (
            (:anew_if_and_put!, beside("m", "renew_m_if!", "gives the name another value, and `m` holds a named tuple, a stream or a state here")),
            (:own!, beside("m", "reset!", "gives the name another value, and `m` holds a named tuple, a stream or a state here")),
            (:given_array!, beside("m.w", "poke_given!", "can write into it or give the name another value")),
            (:named_as_function!, beside("m.w", "poke_it!", "can write into it or give the name another value")))
        @test_throws words owned(S.beside_refused, update, (; m=fields, q=fields, x=0.0, flag=true), (:x, :m))
    end
    # With a `part` that is not there, the arm with the assignment is built.
    @testset "beside_more_$(chop(string(update)))_refused" for (update, words) in (
            (:put_beside_an_arm!, "`m` is read before the later step `m = q` of the same statement, which gives the name another " *
                "value, and `m` holds a named tuple, a stream or a state here; " * advice("m")),
            (:read_it!, "`p` is read before the later step `m.n = 5.0` of the same statement, which can write into it or give the " *
                "name another value; " * advice("p")))
        @test_throws words more(update, nothing)
    end
    # What a call returns, before a step that can write into it.
    lent(kernel; more...) = compile_state_transition(getfield(S, kernel), :go!,
        (; w=old, v=[3.0, 4.0], m=fields, r=(; n=1.0, k=2.0), part=nothing, x=0.0, order=[2, 1]); outputs=(:x,), more...)
    lent_julia(name) = getfield(S, Symbol(:julia_lent_, name))(copy(old), [3.0, 4.0], object(), S.BesideNumbers(1.0, 2.0), nothing, 0.0, [2, 1])
    can_be_without_copy(call, name, step) = "`$call` is computed before the later step `$step(...)` of the same statement, " *
        "which can write into `$name`, and what `$call` gives can be the value of `$name` itself, where Julia's call sees the " *
        "write; write the step in a statement before this one"
    can_be(call, name, step) = can_be_without_copy(call, name, step) * ", or `copy($call)` for the value from before the step"
    message(kernel; more...) = try lent(kernel; more...); "a method was built" catch err; err isa ArgumentError ? err.msg : rethrow() end
    @testset "lent_$name" for (name, (_, x)) in pairs(S.LENT_BUILT)
        @test lent_julia(name) == x
        built((x,), lent(Symbol(:lent_, name)))
    end
    @testset "lent_refused_$name" for (name, (_, call, held, step)) in pairs(S.LENT_REFUSED)
        @test message(Symbol(:lent_refused_, name)) == can_be(call, held, step)
    end
    @testset "a result that by its type cannot be what the call was given" begin
        said(examples...) = try ReactiveKernelMethods._BesideRule("can be it", ", or copy it")(Any[examples...])
            catch err; err isa ArgumentError ? err.msg : rethrow() end
        of = (; n=1.0, k=2.0)
        for (x, value) in ((3.0, of), ((1.0, 2.0), of), ((; total=3.0), of), ((; total=3.0, rest=(; k=2.0)), of), ((; total=3.0), [1.0, 2.0]))
            @test said(x, value) === ()
        end
        # It has the fields of the quantity or of a part of it, holds such a value, or holds an array.
        for (x, value) in ((of, of), ((; k=2.0), (; n=1.0, of=(; k=2.0))), ((; total=3.0, of), of), ((; total=3.0, w=[1.0]), of),
                ((; total=3.0), [(; total=1.0)]))
            @test said(x, value) == "can be it, or copy it"
        end
        # The state itself can hold any value, and of an unknown shape nothing is said.
        @test said((; total=3.0)) == "can be it, or copy it"
        @test said((; total=3.0), ReactiveKernelMethods._unknown_layout) == said(ReactiveKernelMethods._unknown_layout, of) == "can be it"
    end
    @testset "lent_without_shape_$name" for (name, (_, call, held, step)) in pairs(S.LENT_WITHOUT_SHAPE)
        @test message(Symbol(:lent_without_shape_, name)) == can_be_without_copy(call, held, step)
    end
    @testset "lent_bound_$name" for (name, (_, bindings, x)) in pairs(S.LENT_BOUND)
        @test lent_julia(Symbol(:bound_, name)) == x
        built((x,), lent(Symbol(:lent_bound_, name); bindings))
    end
    @testset "lent_bound_refused_$name" for (name, (_, bindings, hints, call, x)) in pairs(S.LENT_BOUND_REFUSED)
        @test lent_julia(Symbol(:bound_refused_, name)) == x
        @test message(Symbol(:lent_bound_refused_, name); bindings, hints) == can_be(call, "w", "poke!")
    end
    # What Julia gives there is not the value from before the step, except where an update or a function returns a new value.
    @testset "lent_$(name)_julia" for (name, x) in ((:refused_method_argument, 3.0), (:refused_method_quantity, 8.0),
            (:refused_kernel, 8.0), (:refused_function_argument, 3.0), (:without_shape_argument, 8.0), (:without_shape_of_base, 8.0),
            (:without_shape_of_a_record, 3.0), (:without_shape_array_in_other_fields, 2.0), (:refused_update, 4.0), (:refused_function_new_record, 3.0),
            (:without_shape_new_array, 7.0), (:without_shape_number, 2.5), (:without_shape_do_block, 8.0),
            (:without_shape_function_in_place, 3.0), (:without_shape_function_with_a_name, 8.0),
            (:without_shape_function_for_each, 8.0), (:without_shape_tuple_with_a_name, 8.0))
        @test lent_julia(name) == x
    end
    @test_throws can_be("handed_back(gate)", "gate", "move!") owned(S.lent_state, :go!, (; n=1.0, x=0.0), (:x,))
    @test_throws can_be_without_copy("by_an_update!(gate)", "gate", "poke_gate!") owned(S.lent_by_name, :go!, (; w=old, x=0.0), (:x,))
    @test_throws "`first(collect(pair))` is computed before the later step `poke!(...)` of the same statement" owned(S.lent_in_a_tuple,
        :go!, (; w=old, v=[3.0, 4.0], x=0.0), (:x,))
    @testset "two_draws_$(chop(string(update)))" for update in (:summed!, :handed!, :beside_a_call!)
        normals(at) = ReactiveKernels.random_normals(3, at, 2)
        uniform(at) = ReactiveKernels.random_uniform(3, at)
        expected = update === :summed! ? sum(normals(2) .+ 10 .* normals(4)) : update === :handed! ?
            sum(normals(2)) + 10 * sum(normals(4)) + 100 * uniform(6) : sum(normals(2)) + uniform(4)
        rng = random_stream(3, 2)
        @test S.julia_two_draws(update, rng, old, 0.0, zeroed) == expected
        built((expected,), owned(S.two_draws, update, (; rng, w=old, x=0.0, drawn=zeroed), (:x,)))
    end
    @testset "the names whose value an expression can be itself" begin
        scope = ReactiveKernelMethods._SyntaxScope(S, Symbol[])
        # A name of Julia can be that of a function in `bindings`, which the build asks for (`:bound`).
        all_ways(x) = ReactiveKernelMethods._ways(scope, x)
        ways(x) = unique(Any[w.name for w in all_ways(x) if !any(c -> c isa Tuple && c[2] in (:bound, nothing), w.calls)])
        for x in (:(handed_back(w)), :(w'), :(+w), :(==(w)), :(float(w)), :(collect((w, 1.0))), :(map(a -> w, 1:2)), :(let t = w; t end),
                :((v, w)[2]), :((; a=w, b=v).a), :(handed_back((; a=w).a)), :(sum((w,))), :(let (a, b) = (v, w); b end), :(@view w[1:2]),
                :(Base.vec(w)), :(handed_back(w)::Vector{Float64}), :(given_to(w) do a; a end), :(given_to(2 .* w) do a; w end),
                # What a function holds comes back from a call of it, and with it what holds the function.
                :((i -> w)(1)), :(((i=w) -> i)()), :((i -> (j -> w))(1)(2)), :((i -> w).(1:2)), :(let pick = () -> w; pick() end),
                :(let pick(i) = w; pick(1) end), :(let pick(i=w) = i; pick() end), :(let; pick() = other(); other() = w; pick() end),
                :(begin pick(i) = w; pick(1) end), :(let pick(i) = w; map(pick, 1:2) end), :(let pick(i) = w; pick.(1:2) end),
                :(let pick(i) = w; given_to(pick, 1) end), :(let t = (; pick=() -> w); t.pick() end),
                :(let t = (w, 1.0); collect(t) end), :(let t = (w, 1.0); [a for a in t] end), :(let t = (w, 1.0); identity.(t) end))
            @test ways(x) == [:w]
        end
        @test ways(:(m.w)) == [:(m.w)]
        @test ways(:(first((w, v)))) == ways(:(flag ? w : v)) == ways(:([w, v])) == [:w, :v]
        for x in (:(2 .* w), :(-w), :(w[1:2]), :(copy(w)), :(handed_back(w .+ 1)), :([handed_back(a) for a in w]), :(sqrt.(w)),
                :(randn(rng, length(w))), :(w == v), :(let w = 2 .* v; w end), :((; a=w, b=2 .* v).b), :(Base.copy(w)),
                :(@. handed_back(w)), :(vec(w)[order]), :(w'[1, :]), :((i -> 2 .* w)(1)), :(let pick(i) = 2 .* w; pick(1) end),
                :(let pick(a) = 2a; pick.(w) end), :(let t = (w, v); length(t) end), :(let t = 2 .* w; sum(t) end))
            @test isempty(ways(x))
        end
        @test only(all_ways(:(copy(w)))).calls == [(:copy, :bound, nothing, 1)]
        # Where `w` is a tuple, `map` can hand on its entries. The build knows what `w` is.
        for x in (:(map(a -> 2a, w)), :(map(w) do a; 2a end))
            @test [w.calls for w in all_ways(x)] == [[(:map, nothing, nothing, 2)], [(:map, :bound, nothing, 2)]]
        end
        @test only(all_ways(:([handed_back(a) for a in w]))).calls == [(:collect, nothing, nothing, 1), (:handed_back, false, nothing, 1)]
    end
    @testset "a function that the line itself defines is looked for nowhere else" begin
        unbound(x) = ReactiveKernelMethods._kr_unbound!(Any[], x, S)
        for x in (:(let pick(i) = w; pick(1) end), :(let pick = () -> w; pick() end), :(begin pick(i) = w; pick(1) end),
                :(let pick(i) = w; map(pick, 1:2) end), :(let pick(i) = w; pick.(1:2) end), :(let pick(i=2) = i; pick() end),
                :(let; pick() = other(); other() = w; pick() end), :(begin pick() = other(); other() = w; pick() end),
                :(sum(let pick(i) = w; pick(a) end for a in 1:2)))
            @test isempty(unbound(x))
        end
        @test unbound(:(let pick(i) = nowhere(i); pick(1) end)) == [:nowhere]
        @test unbound(:(let pick(i=nowhere()) = i; pick() end)) == [:nowhere]
        # Outside the `let` the name is not the line's.
        @test unbound(:(let pick(i) = w; pick(1) end + pick(2))) == [:pick]
    end
    @testset "the arguments that an update can return" begin
        # `hand_on`: whether each call that the build looks up hands on what it is given.
        function gives(name, arguments, body; keywords=Symbol[], defaults=Pair{Symbol,Any}[], free=true, hand_on=true)
            given = ReactiveKernelMethods._returned_arguments(S, name, arguments, keywords, body, defaults; methods=Set{Symbol}(),
                pure=Set{Symbol}(), state=ReactiveKernelMethods._StateTexts(), free)
            Tuple(n for (i, n) in enumerate(given.names) if ReactiveKernelMethods._comes_back(given.table, i, _ -> hand_on))
        end
        @test gives(:f!, [:a, :b], :(begin c = a; return c, 2 .* b end)) == (:a,)
        @test gives(:f!, [:a], :(begin return b end); keywords=[:b], defaults=Pair{Symbol,Any}[:b => :a]) == (:b, :a)
        @test gives(:f!, [:a], :(begin return w end); free=false) == (:__self__,)
        @test isempty(gives(:f!, [:a], :(begin return w end)))
        # An update that it calls is looked up by the build, also where that can be the update of a state, `a`. A function that
        # it is given can be anything, and can hand on what it holds.
        @test gives(:f!, [:a], :(begin c = g!(a); return c end)) == (:a,)
        @test isempty(gives(:f!, [:a], :(begin c = g!(a); return c end); hand_on=false))
        @test gives(:f!, [:g, :a], :(begin return g(a) end); hand_on=false) == (:a, :g)
        # A path that comes to no `return` gives the last line.
        @test gives(:f!, [:a, :b], :(begin if b.n > 0 return a end; b end)) == (:b, :a)
        # A record that holds itself again in every round of a loop: the reading ends.
        @test gives(:f!, [:a, :b], :(begin for i in 1:3 a = (; a, b) end; return a end)) == (:a, :b)
        @test gives(:f!, [:a], :(begin while a.n > 0 a = a.next end; return a end)) == (:a,)
        # Integrators written with functions: each line hands several names on, through several calls, to the lines after
        # it. The number of paths grows with each line and each round, and the reading ends all the same.
        runge_kutta = :(begin
            for i in 1:n
                k1 = rhs(y, c)
                k2 = rhs(mid(y, k1, h), c)
                k3 = rhs(mid(y, k2, h), c)
                k4 = rhs(full(y, k3, h), c)
                y = advance(y, k1, k2, k3, k4, h)
            end
            return y
        end)
        leapfrog = :(begin
            while going(q)
                half = kick(p, g, h)
                q = drift(q, half, h)
                g = slope(q, data)
                p = kick(half, g, h)
                e = energy(q, p, data)
                q = pick(e, q, old)
                old = q
            end
            return q
        end)
        in_a_row = Expr(:block, (:($(Symbol(:x, i)) = f($(Symbol(:x, i - 1)), g($(Symbol(:x, i - 1))))) for i in 1:40)..., :(return x40))
        @test gives(:f!, [:y, :c, :h, :n], runge_kutta) == (:y, :c, :h)
        @test gives(:f!, [:y, :c, :h, :n], runge_kutta; hand_on=false) == (:y,)
        @test gives(:f!, [:q, :p, :g, :h, :data, :old], leapfrog) == (:q, :p, :g, :h, :data, :old)
        @test gives(:f!, [:q, :p, :g, :h, :data, :old], leapfrog; hand_on=false) == (:q,)
        @test gives(:f!, [:x0], in_a_row) == (:x0,)
        @test isempty(gives(:f!, [:x0], in_a_row; hand_on=false))
        @test gives(:f!, [:a, :b, :n], :(begin for i in 1:n a = f(a, b); b = g(b, a) end; return a end)) == (:a, :b)
    end
    # The step is an argument of the method, so what it does to `w` is known where the method is built, and there not
    # whether it writes into `w` or gives the name another array.
    @testset "beside_called_$(chop(string(update)))" for update in (:given_in_place!, :given_anew!)
        @test_throws beside("w", "f!", "can write into it or give the name another value") called(update)
    end
    # `stats` is computed from `x`, which the step changes: the call would get the new one.
    @test_throws beside("stats", "move!", "can write into it or give the name another value") computed_mean(:step_changes_it!;
        state=S.hands_computed)
    @test_throws beside("F", "grow!", "can write into it or give the name another value") factor(:beside_its_step!)
    # A choice with a step in one arm has a name of its own here, which holds a copy.
    @testset "a choice with a step in one arm before a step that writes into the other is refused" begin
        text = :(@kernel chosen_beside_a_step(w, x, flag) = begin
            poke!() = begin
                w[1] = 5.0
                return 1.0
            end
            two!() = begin
                return 2.0
            end
            go!() = begin
                x = total_with(flag ? w : [two!(), 1.0], poke!())
            end
        end)
        @test_throws "that writes into `w`; write the choice as an `if` around the statement, or write the step in a " *
            "statement before it" macroexpand(S, text)
    end
    # The pass holds `w` before `look!()`, and `oftype(v, w)` in the arm that it takes, in a copy. `poke!` writes into the
    # array that Julia hands on in both.
    @testset "what is held before one step, before another one that writes into it: $shown" for (call, shown, words) in (
            (:(total_first((w, look!()), poke!())), "a tuple", "`w` before a later step of `total_first((w, look!()), poke!())` " *
                "that writes into `w`; write the steps before that one in statements before the line"),
            (:(total_with(flag ? oftype(v, w) : renewed!(), poke!())), "an arm", "`oftype(v, w)` before a later step of " *
                "`total_with((flag ? oftype(v, w) : renewed!()), poke!())` that writes into `w`; write `oftype(v, w)` and " *
                "the step in two statements, in the order that you mean"))
        text = :(@kernel held_before_a_step(w, v, x, flag) = begin
            look!() = begin
                c = 1.0
                return c
            end
            poke!() = begin
                w[1] = 5.0
                return 1.0
            end
            renewed!() = begin
                v = 0 .* v
                return v
            end
            go!() = begin
                x = $call
            end
        end)
        @test_throws "a kernel update cannot use " * words macroexpand(S, text)
    end
    # The step is the held state's, whatever the holder has under that name, and it writes into `w`.
    @test_throws beside("w", "poke!", "can write into it or give the name another value") owned(S.beside_holder,
        :array_and_step!, (; w=old, x=0.0), (:x, :w))
    # Where the steps of one statement can write into the array and also give the name another one, no value of the name
    # is Julia's: the call would need the old array with the write in it. The text is refused where it is defined.
    @testset "a write beside a new value of the name is refused: $shown" for (call, shown) in (
            (:(x = total_with(w, poke_then_renew!())), "total_with(w, poke_then_renew!())"),
            (:(x = total_with(w, either!())), "total_with(w, either!())"),
            (:(x = total_with(w, call_then_renew!())), "total_with(w, call_then_renew!())"),
            (:(x = total_three(w, poke!(), renew!())), "total_three(w, poke!(), renew!())"),
            (:(x = total_three(w, either!(), randn(rng))), "total_three(w, either!(), randn(rng))"),
            (:(read_total!(w, either!())), "read_total!(w, either!())"),
            (:(r = (; a=w, b=either!())), "(; a = w, b = either!())"),
            (:(return w, either!()), "return (w, either!())"))
        text = :(@kernel written_beside_anew(w, x, flag, rng) = begin
            poke!() = begin
                w[1] = 5.0
                return 1.0
            end
            renew!() = begin
                w = 0 .* w
                return 1.0
            end
            poke_then_renew!() = begin
                w[1] = 5.0
                w = 0 .* w
                return 1.0
            end
            call_then_renew!() = begin
                c = poke!()
                w = 0 .* w
                return c
            end
            either!() = begin
                if flag
                    w = 0 .* w
                else
                    w[1] = 5.0
                end
                return 1.0
            end
            read_total!(v, c) = begin
                x = sum(v) + c
            end
            go!() = begin
                $call
            end
        end)
        @test_throws "a kernel update cannot use `w` before a later step of `$shown` that writes into it and also assigns it " *
            "anew; " * advice("w") macroexpand(S, text)
    end
    @testset "a record before a later step is handed to an update as itself" begin
        # `tick!` leaves `m.n` 2, which `put_n!` reads through its argument, and the 20 that `put_n!` writes is the
        # state's. Julia gives this from 1.10.12 to 1.14.0-beta2. A copy of the record from before the step would give `x`
        # 1 and leave `m.n` 2.
        expected = S.julia_beside_record(S.BesideRecord(1.0), 0.0)
        @test expected == (2.0, 20.0)
        s = owned(S.beside_a_record, :step_after_record!, (; m=(; n=1.0), x=0.0), (:x, :m))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.m.n) == expected
        end
    end
    @testset "a write through a record that is held before a later step counts for an array of the record: $update" for (update, x) in (
            (:in_the_body!, 3.0), (:in_a_default!, 5.0))
        @test S.julia_beside_through(update, S.BesideFields(3.0, copy(old), [3.0, 4.0]), 0.0) == (x, [2.0, 4.0])
        s = owned(S.beside_through, update, (; m=(; n=3.0, w=old, v=[3.0, 4.0]), x=0.0), (:x, :m))
        for out in (run!(s), transition!(prepare_julia(s)))
            @test (out.x, out.m.w) == (x, [2.0, 4.0])
        end
    end
    @testset "an array before a later step, handed to an update that writes into it, is refused as without the step" begin
        # In Julia `put_first!(w, tick!())` writes the caller's array: `w` is `[20.0, 2.0]` after it. An update of this
        # package is handed an array in a copy, and a write into it that nothing reads is refused where the method is
        # built. The step beside the name changes nothing of that: the name is held in a copy, which is a plain value
        # too. `put!` is the same call without the step, refused in the same words since 0.1.96.
        @testset "$update" for update in (:put!, :step_then_put!)
            @test_throws "`put_first!` writes into `v`, an argument that is a plain value in this call, in `v[1] = c`, " *
                "and nothing else in it reads `v` after that" owned(S.beside_put, update, (; w=[1.0, 2.0], n=1.0), (:w, :n))
        end
    end
    @testset "a step in a chained comparison is refused" begin
        # Julia gives the operands of a chained comparison no order, and runs a later one only where the comparison
        # before it holds. Up to 0.1.96 the step ran always, in front of the statement.
        chained(test) = :(@kernel chained(n, x, w) = begin
            tick!() = begin
                n += 1
                return 10n
            end
            go!() = begin
                if $test
                    x = 1.0
                end
            end
        end)
        # An arm of a choice that the build decides runs as statements in front of the line, so its assignment would too.
        @test_throws r"an assignment, or a draw in the chained comparison `[^`]*n \+= 1\.0[^`]*`; write the comparisons with" macroexpand(S,
            chained(:(n < (length(w) == 2 ? (n += 1.0; 5.0) : 3.0) < 100.0)))
        @test_throws r"in the chained comparison `n < tick!\(\) < 100\.0`; write the comparisons with `&&`" macroexpand(S,
            chained(:(n < tick!() < 100.0)))
        # The control: the same text with `&&`, and a chain without a step, are taken.
        @test macroexpand(S, chained(:(n < tick!() && n < 100.0))) isa Expr
        @test macroexpand(S, chained(:(0.0 < n < 100.0))) isa Expr
    end
    @testset "no text of the package holds a name at a place that keeps names" begin
        # `_HELD_BESIDE` has every update in whose text the syntax pass holds a value before a later step: the module
        # of the text, the update, the names held, and those among them that the call of an update, a named tuple or
        # a `return` of several values asked for. The texts of the package ask for none of the latter, so they are
        # lowered to the statements of 0.1.96, and `test/sampler_programs.jl` holds the stored programs to that.
        held = ReactiveKernelMethods._HELD_BESIDE
        own = [h for h in held if h.mod === ReactiveKernelMethods]
        @test [(h.update, h.kept) for h in own if h.kept > 0] == Tuple{Symbol,Int}[]
        println("update_syntax: names held before a later step in the texts of the package: ",
            sum(h -> h.held, own; init=0), " in ", length(own), " updates")
        # The control: the texts above are in the list, each with the one name that its place asked for. A computed
        # value before a step is held without a question to the build, and a name that the call reads is not held.
        for (update, kept) in ((:step_after_name!, 1), (:step_after_keyword!, 1), (:step_in_tuple!, 1),
                (:name_and_step!, 1), (:twice_and_step!, 0))
            @test (update, [(h.held, h.kept) for h in held if h.mod === S && h.update === update]) == (update, [(1, kept)])
        end
        @test [h.kept for h in held if h.mod === S && h.update === :step_by_call!] == Int[]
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
    computed_mean(update; state=S.holds_computed) = compile_state_transition(state, update, (; x=1.0, out=0.0); outputs=(:out, :stats),
        hints=(; stats=(; mu=0.0, n=0.0)))
    computed_set(update; hints=(;)) = compile_state_transition(S.sets_held_computed, update, (; x=1.0, out=0.0);
        outputs=(:out, :stats), hints)
    remade(update; hints=(;), outputs=(:out,)) = compile_state_transition(S.holds_remade, update, (; x=1.0, out=5.0);
        outputs, hints, constants=(; table=(; rounds=3)))
    known_a = (; m_a=(; mu=0.0, n=0.0))
    left_out(update; outputs=(:out,)) = owned(S.holds_noted, update,
        (; sum_a=0.0, sum_b=0.0, x=2.0, n=3, out=0.0), outputs)
    spd = [4.0 1.0; 1.0 3.0]
    # The build knows the fields of the factor. A text that has `hints` for them from before is built as it was.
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
            # A copy that left the field out without a word would leave `flag` at `false` and give (12.0, false).
            # The last two give the value by `copy!!`, and beside a call that is told `fast` in a branch which the
            # run does not take.
            ("held_copy_sets_constant", () -> copies_back(:go!), (3.0, true)),
            ("held_assignment_sets_constant", () -> copies_back(:named!), (3.0, true)),
            ("held_copy_in_free_update_sets_constant", () -> copies_back(:handed!), (3.0, true)),
            ("held_copy_by_value_sets_constant", () -> copies_back(:by_value!), (3.0, true)),
            ("held_copy_sets_constant_told_elsewhere", () -> copies_back(:told_elsewhere!), (3.0, true)),
            # A name of `constants` that a call is told where the run does not come has its value on every path of
            # the run, and not only after that call: for a function that takes the state whole, for a copy under a
            # new name and where the text reads the name. In the second the copy takes the number by itself, and
            # the function after it reads the name.
            ("held_function_has_constant_told_elsewhere", () -> through_copy(:function_told_elsewhere!), (20.0, false)),
            ("held_copy_of_copy_sets_constant_told_elsewhere", () -> through_copy(:copy_told_elsewhere!), (23.0, true)),
            ("constant_read_told_elsewhere", () -> through_copy(:read_told_elsewhere!), (2.0, false)),
            # The same through a copy under a new name: `snap` keeps `true` for `enabled`, and the copy from it
            # sets `flag`. A copy that left the field out would leave `flag` as it was. In
            # `held_copy_of_changed_copy` the text assigns the field of the copy, and in
            # `held_function_has_constant` a function that takes the state whole reads the field.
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
            # What an equation of the held state fixed is copied in the same way. Left out of the copy, the first
            # would give (12.0, false).
            ("held_copy_sets_fixed", () -> rules(:go!, (:a, :flag)), (3.0, true)),
            ("held_fixed_saved_and_restored", () -> rules(:restored!, (:b,)), (3.0,)),
            # A function that takes the state whole reads the field that the equation fixed.
            ("held_function_has_fixed", () -> rules(:function_of!, (:a,)), (20.0,)),
            # One value that the build knows in two ways is one value: the copy is built.
            ("held_copy_constant_onto_fixed", () -> both_ways(:go!), (2.0,)),
            ("held_copy_of_copy_constant_onto_fixed", () -> both_ways(:of_copy!), (2.0,)),
            ("held_copy_fixed_onto_constant", () -> both_ways(:back!; outputs=(:a,)), (3.0,)),
            ("bank_of_two_tables_with_one_value", () -> two_tables(true), (2.0,)),
            # `warm.steps` is 6 and `warm_steps` of `constants` is 100. With the one taken for the other, the first
            # two would give 200 and 103.
            ("held_value_spelt_as_constant_read", () -> spelt_counts(:read!), (106.0,)),
            ("held_value_spelt_as_constant_in_update", () -> spelt_counts(:grown!), (9.0,)),
            # The caller has the state's own value as `warm_steps_`.
            ("held_value_spelt_as_constant_returned", () -> spelt_counts(:read!; outputs=(:warm_steps_,)), (6.0,)),
            ("held_value_spelt_as_constant_copied", () -> spelt_counts(:copied!), (6.0,)),
            ("held_input_from_constant_of_its_spelling", () -> compile_state_transition(S.holds_ungiven_gate, :go!, (; a=1.0);
                outputs=(:a,), constants=(; gate_enabled=true)), (2.0,)),
            # The holder handed whole to an update of the state it holds: `whole.seen` there is the holder's
            # `seen`. With the held state's own `inner_seen` in its place, the first would give (5.0, 2.0)
            # and the second would leave `seen` at 5.0.
            ("holder_handed_to_held_read", () -> owned(S.hands_itself, :go!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (5.0, 6.0)),
            ("holder_handed_to_held_write", () -> owned(S.hands_itself, :back!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (1.0, 1.0)),
            # The holder given whole where the state is held is the holder too. The held state has a `seen` of its
            # own: with that in the holder's place, the first would give (5.0, 2.0) and the second would leave
            # `seen` at 5.0. `part` in the third has no `n` of its own.
            ("holder_kept_read", () -> owned(S.gives_itself, :go!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (5.0, 6.0)),
            ("holder_kept_write", () -> owned(S.gives_itself, :back!, (; seen=5.0, inner_seen=1.0), (:seen, :inner_seen)),
                (1.0, 1.0)),
            ("holder_kept_other_name", () -> owned(S.holds_part, :go!, (; kept..., n=5.0), (:n, :inner_total)), (5.0, 5.0)),
            ("holder_kept_copied", () -> owned(S.holds_part, :copied!, (; kept..., n=5.0), (:inner_total, :spare_total)),
                (6.0, 6.0)),
            ("holder_kept_function", () -> owned(S.holds_part, :function_of!, (; kept..., n=5.0), (:inner_total, :out)),
                (5.0, 10.0)),
            # The holder is itself held: its `n` is `m_n`. With the outer `n` the first would give 7.0.
            ("held_holder_kept", () -> owned(S.holds_holder, :outer!, held_kept, (:m_inner_total,)), (5.0,)),
            ("held_holder_two_dots", () -> owned(S.holds_holder, :two_dots!, held_kept, (:seen,)), (5.0,)),
            # In a copy of the holder the holder is the copy.
            ("copied_holder_read", () -> owned(S.holds_holder, :copied!, held_kept, (:seen, :m_n)), (5.0, 0.0)),
            ("copied_holder_written", () -> owned(S.holds_holder, :copy_written!, held_kept, (:seen, :m_n)), (1.0, 5.0)),
            ("copied_holder_copied", () -> owned(S.holds_holder, :copy_of_copy!, held_kept, (:seen, :m_n)), (5.0, 2.0)),
            # The same for a holder whose update made a record under a name of its own before the copy: its
            # holder reads the record in the place of the name, and the copy is still known as a copy of it.
            # Taken for no copy of a held state, `snap.inner.owner` stays `m`, and this gives (0.0, 0.0).
            ("copied_holder_with_made_record", () -> owned(S.holds_marked, :copied!,
                (; n=7.0, seen=0.0, m_n=5.0, m_out=0.0, m_inner_total=0.0), (:seen, :m_n)), (5.0, 0.0)),
            # The copy holds the record too: `mark!` took `m_n` as 5.0 into `at`, and the copy keeps that while
            # `m.n` becomes 0.0. A copy without the record has no `snap.at`, and the build refuses the read.
            ("copied_holder_copies_made_record", () -> owned(S.holds_marked, :copied_record!,
                (; n=7.0, seen=0.0, m_n=5.0, m_out=0.0, m_inner_total=0.0), (:seen, :m_n)), (5.0, 0.0)),
            # The state handed whole to the update that its holder gave it is the state that makes the call:
            # `steps_n` is 1.0 and then 2.0 there. Read as the holder, `whole.n` is the holder's `n`, and
            # this gives (60.5, 2.0).
            ("given_update_handed_the_state", () -> owned(S.sees_whole, :go!, (; n=0.5, by=1.0, steps_n=0.0), (:n, :steps_n)),
                (30.5, 2.0)),
            # One dot deep in a free update, where the held state and the module both have the update: the held
            # state's runs. The free one would give 12.0.
            ("one_dot_call_own_update", () -> owned(S.holds_hoisted, :go!, (; x=0.0, inner_n=2.0), (:inner_n,)), (3.0,)),
            # A copy between two held states that were given the same name of `constants`, or two names with one value:
            # built, as before.
            ("held_copy_same_constant", () -> compile_state_transition(S.holds_twins, :go!, (; a=1.0, b=2.0); outputs=(:a,),
                constants=(; fast=true)), (3.0,)),
            ("held_copy_two_names_one_value", () -> compile_state_transition(S.holds_two_names, :go!, (; a=1.0, b=2.0);
                outputs=(:a,), constants=(; fast=true, quick=true)), (3.0,)),
            # A field two dots deep is the inner state's: read, written, and its update called. The tests are
            # there for a build that takes `m.inner` for a quantity `m_inner`, which nothing has, or that finds
            # no update for `add!(m.inner, x)`.
            ("two_dots_read", () -> reaches(:read!), (4.0, 1.0, 4.0)),
            ("two_dots_write", () -> reaches(:write!), (4.0, 0.0, 3.0)),
            ("two_dots_call", () -> reaches(:call!), (1.0, 1.0, 4.0)),
            # A copy of the whole of a state that holds a state copies the inner state's values with it.
            ("two_dots_copy", () -> reaches(:copied!), (13.0, 1.0, 13.0)),
            # A record that the equations of a held state make: `m.reach` is that record in the first four. A
            # copy of the whole of `m` copies the record's values. Left out of the copy without a word,
            # `m.reach.hi` would stay 3.0, and each of the two copies would give 4.0.
            ("held_record_read", () -> spans(:read!), (4.0,)),
            ("held_record_write", () -> spans(:write!), (1.0,)),
            ("held_record_handed", () -> spans(:handed!), (4.0,)),
            ("held_record_in_function", () -> spans(:function_of!), (4.0,)),
            ("held_record_copied", () -> spans(:copied!), (6.0,)),
            ("held_record_assigned", () -> spans(:named!), (6.0,)),
            # A named tuple that the caller carries and that only a held state writes comes back as written,
            # and a function that reads it whole after the write gets the written value. With a write that is
            # lost, `stats` would come back as it went in, with `mu = 1.0`, and `out` would be 1.0. `whole!` and
            # `filled!` give the name a whole value.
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
            ("computed_beside_a_step", () -> computed_mean(:step_leaves_it!; state=S.hands_computed), (3.0, (; mu=2.0, n=1.0))),
            # The same without an example of `stats`. The build has one from what `moments_of` returns, so the write of the
            # update is the state's: 3 times 6.
            ("computed_and_written_beside_a_step", () -> owned(S.hands_computed, :scaled!, (; x=3.0, out=0.0), (:stats,)),
                ((; mu=18.0, n=3.0),)),
            # A field that is written with a dot takes a named tuple with the fields that it has, in both forms in which
            # the build holds the holder's value.
            ("dotted_same_fields", () -> owned(S.sets_held, :same!, (; stats=(; mu=1.0, n=3), out=5.0), (:out, :stats)),
                (3.0, (; mu=3.0, n=3))),
            ("dotted_same_fields_record", () -> owned(S.sets_held_record, :same!, (; stats=(; mu=1.0, n=3), out=5.0),
                (:out, :stats)), (3.0, (; mu=3.0, n=3))),
            ("dotted_same_fields_computed", () -> computed_set(:same!; hints=(; stats=(; mu=0.0, n=0.0))),
                (4.0, (; mu=4.0, n=1.0))),
            # So does a value that a held state has to itself, by its name in the state's own update. A first value has any
            # fields.
            ("held_own_same_fields", () -> remade(:same!; hints=known_a, outputs=(:out, :m_a)), (0.0, (; mu=0.0, n=1.0))),
            ("held_own_same_fields_by_name", () -> remade(:by_name!; hints=known_a, outputs=(:out, :m_a)),
                (0.0, (; mu=0.0, n=1.0))),
            ("held_own_first_value", () -> remade(:begun!), (3.0,)),
            # A field that a copy leaves out, and that the method does not read as it was left. `b.total` is copied.
            ("left_out_not_read", () -> left_out(:returned!), (7.0,)),
            ("left_out_given_again", () -> left_out(:given_again!), (20.0,)),
            ("left_out_before", () -> left_out(:before!), (2.0,)),
            ("left_out_nowhere", () -> left_out(:first_values!), (4.0,)),
            # A field of a value that is no named tuple is written, and the whole is not read after that: built.
            ("factor_told", () -> factor(:told!), (3 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_beside_a_step", () -> factor(:beside_a_step!), (3 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_told_beside", () -> factor(:told_beside!), (sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_read_before", () -> factor(:read_before!), (logdet(Symmetric(spd)),)),
            ("factor_by_field", () -> factor(:by_field!), (2 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_by_other_field", () -> factor(:by_other_field!), (1.0,)),
            ("factor_own_advised", () -> factor(:own_advised!),
                (logdet(Symmetric(2 * spd)) + 2 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_free_advised", () -> factor(:free_advised!),
                (logdet(Symmetric(2 * spd)) + 2 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("told_same_fields", () -> clears(:same!), (0.0, (; mu=1.0, n=3))),
            # The caller's named tuple takes the whole value: `stats` comes back with the new `mu`.
            ("told_and_assigned", () -> clears(:settled!), (2.0, (; mu=2.0, n=3))),
            # The default of the argument names a phase point, and the phase point moves with the write. With a
            # copy of it in `z`, `here` would stay where it was, and `out` would be 35.0.
            ("default_names_phase_point", () -> owned(S.holds_spot, :go!, (; x=1.5, out=0.0), (:out,)), (55.0,)),
            # `at` is 2.5 after the step, `height` follows from it, and the step returns 1.
            ("phase_point_beside_a_step", () -> owned(S.spot_beside_a_step, :go!, (; x=1.5, out=0.0), (:out,)), (152.5,)),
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
    # Built without a word, `in_loop!` would give `out = 2.0`, what `b.seen` was before the loop, and `returned!` would
    # give it as `b_seen`, where the value of the last copy is 4.0. The words name the field, also for a copy under a
    # new name.
    @testset "a field that a copy leaves out is not read: $update" for (update, outputs, field) in (
            (:in_loop!, (:out,), "b_seen"), (:returned!, (:out, :b_seen), "b_seen"), (:under_new_name!, (:out,), "snap_seen"))
        @test_throws "a copy leaves out the field `$field`, which is read or returned after it" left_out(update; outputs)
    end
    # The same for a field that is a named tuple. By reading its source, 0.1.96 refused these texts without `hints` for the two
    # fields. With them it built `seeded_in_rounds!` and left the field out without a word: `b.pair` has a value above the
    # copy. Where it has none the resolver refused the read. The values are those of plain Julia, but for `from_unseeded!`: a
    # copy there takes a field without a value, and the build leaves out such a field.
    seeded(update; outputs=(:out,), hints=(;)) = compile_state_transition(S.holds_seeds, update,
        (; sum_a=0.0, sum_b=0.0, x=2.0, n=3, out=0.0); outputs, hints)
    pair_hints = (; a_pair=(; low=0.0, high=0.0), b_pair=(; low=0.0, high=0.0))
    @testset "a named tuple that a copy leaves out is not read: $update, $(keys(hints))" for (update, outputs) in (
            (:from_seeded!, (:out,)), (:from_seeded_named!, (:out,)), (:seeded_in_rounds!, (:out,)),
            (:first_in_rounds!, (:out,)), (:seeded_rounds_unread!, (:out, :b_pair))), hints in ((;), pair_hints)
        @test_throws "a copy leaves out the field `b_pair`, which is read or returned after it" seeded(update; outputs, hints)
    end
    @testset "a named tuple that a copy leaves out and that nothing reads as it was: $update, $(keys(hints))" for
            (update, expected) in ((:seeded_unread!, 2.0), (:seeded_unread_named!, 2.0), (:seeded_rounds_unread!, 7.0),
                (:seeded_again!, 40.0), (:from_unseeded!, 4.0), (:seeded_both!, 8.0)),
            hints in ((;), pair_hints)
        given = Any[0.0, 0.0, 2.0, 3, 0.0]
        step = seeded(update; hints)
        @test only(run!(step, given...)) == expected
        @test only(run!(prepare_julia(step), given...)) == expected
    end
    # A copy takes the named tuple where both have it. By reading its source, 0.1.96 left one that an update makes with
    # `(; ...)` out of these copies when no `hints` gave its fields, and `out` was 40.0, from the value to be replaced.
    @testset "an update reads the named tuple that a copy gave: $update, $(keys(hints))" for
            update in (:taken_back_for_update!, :copied_for_update!), hints in ((;), pair_hints)
        given = Any[0.0, 0.0, 2.0, 3, 0.0]
        step = seeded(update; hints)
        @test only(run!(step, given...)) == 4.0
        @test only(run!(prepare_julia(step), given...)) == 4.0
    end
    # The value goes on through a third state, or back from it. No line reads the field there, so it has no quantity, and
    # the next copy leaves it out as well. By reading its source, 0.1.96 built these with a value of another round or from above
    # the copies: the two that read the field in the round, the two through `b`, and the three in which `c` is carried on in a
    # loop. Those with a named tuple needed `hints`, but for `pair_carried_into_one!`, where a function gives `c.pair`. It
    # refused the others, in which nothing gives the field a value on one way to the read, in the words "is read before it is
    # assigned".
    of_one_value = (:taken_back_in_round!, :taken_back!, :through_b!, :taken_back_first!, :through_b_first!, :through_b_again!, :through_b_unread!,
        :through_b_unnoted!)
    passed(update; hints=(;)) = compile_state_transition(update in of_one_value ? S.passes_noted : S.passes_seeds, update,
        (; sum_a=0.0, sum_b=0.0, sum_c=0.0, x=2.0, n=3, out=0.0); outputs=(:out,), hints)
    seen_hints = (; a_seen=0.0, b_seen=0.0, c_seen=0.0)
    c_hints = (; c_pair=(; low=0.0, high=0.0))
    three_hints = (; pair_hints..., c_hints...)
    @testset "a field left out twice is not read: $update, $(keys(hints))" for (update, field, hints) in (
            (:taken_back_in_round!, "a_seen", (;)), (:taken_back_in_round!, "a_seen", seen_hints),
            (:taken_back!, "a_seen", (;)), (:taken_back!, "a_seen", seen_hints),
            (:through_b!, "c_seen", (;)), (:through_b!, "c_seen", seen_hints),
            (:pair_taken_back_in_round!, "a_pair", (;)), (:pair_taken_back_in_round!, "a_pair", three_hints),
            (:pair_taken_back!, "a_pair", (;)), (:pair_taken_back!, "a_pair", three_hints),
            (:pair_through_b!, "c_pair", (;)), (:pair_through_b!, "c_pair", three_hints),
            (:pair_carried_on!, "c_pair", (;)), (:pair_carried_on!, "c_pair", three_hints),
            (:pair_carried_into_one!, "c_pair", c_hints), (:low_between_high!, "c_pair", (;)),
            (:low_between_high!, "c_pair", three_hints),
            (:one_field_again!, "b_pair", three_hints))
        @test_throws "a copy leaves out the field `$field`, which is read or returned after it" passed(update; hints)
    end
    # The words name the state that the last copy reads.
    @test_throws "there `saved_seen` or `a_seen` has none" passed(:taken_back!)
    @test_throws "there `b_seen` or `c_seen` has none" passed(:through_b!)
    # With `hints` for a named tuple the build has it as one value. `pair_taken_back_first!`, which the words advise, is
    # refused with them by the resolver, since only the copy in the arm gives `a_pair` a value whole. So they are to go.
    @test_throws "Leave out the `hints` for a named tuple that an update makes with `(; ...)`: the update says which fields " *
        "it has" passed(:pair_taken_back!; hints=three_hints)
    @test_throws r"above the first copy between the two states$" passed(:pair_taken_back!)
    @test_throws r"above the first copy between the two states$" passed(:taken_back!; hints=seen_hints)
    @testset "a field left out twice and not read as it was: $update, $(keys(hints))" for (update, expected, hints) in (
            (:taken_back_first!, 3.0, (;)), (:taken_back_first!, 3.0, seen_hints),
            (:through_b_first!, 20.0, (;)), (:through_b_first!, 20.0, seen_hints),
            (:through_b_again!, 10.0, (;)), (:through_b_again!, 10.0, seen_hints),
            (:through_b_unread!, 20.0, (;)), (:through_b_unnoted!, 2.0, (;)),
            (:pair_taken_back_first!, 6.0, (;)), (:low_between!, 1.0, (;)), (:low_between!, 1.0, three_hints),
            (:low_between_into_one!, 1.0, c_hints), (:low_between_into_one!, 1.0, three_hints),
            (:pair_through_b_first!, 40.0, (;)), (:pair_through_b_first!, 40.0, three_hints),
            (:both_fields_again!, 8.0, three_hints), (:pair_again!, 60.0, (;)), (:pair_again!, 60.0, three_hints))
        given = Any[0.0, 0.0, 0.0, 2.0, 3, 0.0]
        step = passed(update; hints)
        @test only(run!(step, given...)) == expected
        @test only(run!(prepare_julia(step), given...)) == expected
    end
    nested(update; hints=(;)) = compile_state_transition(S.holds_nested_pairs, update,
        (; sum_a=0.0, sum_b=0.0, x=2.0, out=0.0); outputs=(:out,), hints)
    nested_hints = (; a_pair=(; low=0.0, inner=(; high=0.0)), b_pair=(; low=0.0, inner=(; high=0.0)))
    @testset "a named tuple inside the one that a copy leaves out: $(keys(hints))" for hints in ((;), nested_hints)
        step = nested(:nested_again!; hints)
        @test only(run!(step, 0.0, 0.0, 2.0, 0.0)) == 80.0
        @test only(run!(prepare_julia(step), 0.0, 0.0, 2.0, 0.0)) == 80.0
    end
    @test_throws "a copy leaves out the field `b_pair`, which is read or returned after it" nested(:nested_in_part!;
        hints=nested_hints)
    # The state that has the named tuple stands inside another held state. By reading its source, 0.1.96 built these texts
    # only with `hints` for `a_inner_pair` and `b_inner_pair`.
    seeded_deep(update; hints=(;)) = compile_state_transition(S.holds_seeds_deep, update,
        (; sum_a=0.0, sum_b=0.0, x=2.0, out=0.0); outputs=(:out,), hints)
    deep_hints = (; a_inner_pair=(; low=0.0, high=0.0), b_inner_pair=(; low=0.0, high=0.0))
    @testset "a named tuple that a state inside a held state has made: $update, $(keys(hints))" for (update, expected) in (
            (:read_deep!, 4.0), (:written_deep!, 9.0), (:copied_deep!, 4.0), (:renamed_deep!, 4.0), (:told_deep!, 20.0)),
            hints in ((;), deep_hints)
        given = Any[0.0, 0.0, 2.0, 0.0]
        step = seeded_deep(update; hints)
        @test only(run!(step, given...)) == expected
        @test only(run!(prepare_julia(step), given...)) == expected
    end
    @testset "a copy leaves out the named tuple of a state inside: $(keys(hints))" for hints in ((;), deep_hints)
        @test_throws "a copy leaves out the field `b_inner_pair`, which is read or returned after it" seeded_deep(
            :from_seeded_deep!; hints)
    end
    # Between two named tuples of which neither is a state, a copy takes the same fields: with fewer, a field of the
    # target would keep its value without a word, and with more, a field of the source would be left out. None of
    # these tests was run where it was written. By reading its source, 0.1.96 builds each of the texts that are refused
    # here, and copies the fields that both have. A run of it did so for the text of `fewer!`.
    part_inputs = (; stats=(; mu=1.0, n=3.0), out=0.0)
    @testset "a copy between two named tuples takes the same fields: $update, held as $held" for
            (held, state) in (("one value", S.copies_part), ("a record", S.copies_part_record)),
            (update, call) in ((:fewer!, "copy!"), (:fewer_by_value!, "copy!!"), (:fewer_to!, "copyto!"))
        @test_throws "`$call(stats, part)` in `$update` copies between two named tuples that do not have the same " *
            "fields: `stats` has the fields (:mu, :n) and `part` has (:mu,). The copy would leave (:n,) of `stats` as " *
            "it is. Assign the fields that are meant one by one, as in `stats.mu = part.mu`" owned(state, update,
            part_inputs, (:out, :stats))
    end
    @testset "a copy between two named tuples takes the same fields: more!, held as $held" for
            (held, state) in (("one value", S.copies_part), ("a record", S.copies_part_record))
        @test_throws "`copy!(part, stats)` in `more!` copies between two named tuples that do not have the same " *
            "fields: `part` has the fields (:mu,) and `stats` has (:mu, :n). The copy would not take (:n,) of `stats`. " *
            "Assign the fields that are meant one by one, as in `part.mu = stats.mu`" owned(state, :more!, part_inputs,
            (:out, :stats))
    end
    # A named tuple that is written in the call has no name in the text. The words show it as it is written, and give no
    # line with a name that is not the author's.
    @testset "a copy of a named tuple that is written in the call, held as $held" for
            (held, state) in (("one value", S.copies_part), ("a record", S.copies_part_record))
        said = try
            owned(state, :written!, part_inputs, (:out, :stats))
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("`copy!` in `written!` copies between two named tuples that do not have the same fields: `stats` has " *
            "the fields (:mu, :n) and the value of `(; mu = out, extra = out)` in `written!` has (:mu, :extra). The copy " *
            "would leave (:n,) of `stats` as it is and not take (:extra,) of the value of `(; mu = out, extra = out)` in " *
            "`written!`.", said)
        @test endswith(said, "Assign the fields that are meant one by one")
    end
    # What the two refusals advise, and a copy between two named tuples with the same fields.
    @testset "the fields one by one, and a copy of the same fields: $update" for (update, expected) in (
            (:by_fields!, (3.0, (; mu=0.0, n=3.0))), (:by_fields_back!, (1.0, (; mu=1.0, n=3.0))),
            (:whole!, (5.0, (; mu=0.0, n=5.0))))
        s = owned(S.copies_part_record, update, part_inputs, (:out, :stats))
        @test values(run!(s)) == expected
        @test values(transition!(prepare_julia(s))) == expected
    end
    # A name that a free update assigns takes another named tuple as in Julia. By reading its source, 0.1.96 writes the
    # fields that both have and leaves the others. In a run of it such a line left `b`, which read 2.0 after it.
    renamed_own(update) = owned(S.renames_own, update, (; x=3.0, out=0.0), (:out,))
    @testset "a name of a free update takes another named tuple: $update" for (update, expected) in (
            (:fewer!, 3.0), (:more!, 5.0), (:from!, 3.0))
        s = renamed_own(update)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    @testset "a name of a free update: a field that it no longer has, and a condition of the run" begin
        @test_throws "`kept.b` is read after `kept = ...` in `dropped_own!`, which gave `kept` a named tuple with " *
            "the fields (:a,). `kept` has no field `b` from that line on. Give the new named tuple a name of its " *
            "own to keep both" renamed_own(:dropped!)
        @test_throws "`kept = ...` in `under_own!` gives `kept` a named tuple with the fields (:a,) under a " *
            "condition or in a loop that the run decides, and `kept` holds a named tuple with the fields (:a, :b). " *
            "Which fields `kept` has is decided when the method is built, so it takes the same fields there. Give " *
            "the new named tuple a name of its own" renamed_own(:under!)
    end
    # The same for a name of a method without `!`, which owns the names that it assigns.
    owned_tuple(update) = owned(S.owns_tuple, update, (; x=3.0, out=0.0), (:out,))
    @testset "a name of a method without `!` takes another named tuple: $update" for (update, expected) in (
            (:fewer!, 3.0), (:more!, 5.0))
        s = owned_tuple(update)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    @testset "a name of a method without `!`: a field that it no longer has, and a condition of the run" begin
        @test_throws "`mine.b` is read after `mine = ...` in `dropped`, which gave `mine` a named tuple with the " *
            "fields (:a,). `mine` has no field `b` from that line on" owned_tuple(:dropped!)
        @test_throws "`mine = ...` in `under` gives `mine` a named tuple with the fields (:a,) under a condition or in " *
            "a loop that the run decides, and `mine` holds a named tuple with the fields (:a, :b)" owned_tuple(:under!)
    end
    # A name that a method with `!` assigns is the state's, and takes another named tuple with the same fields only.
    # By reading its source, 0.1.96 builds each of the three texts and writes the fields that both have.
    renamed(update) = owned(S.renames_tuple, update, (; x=3.0, out=0.0), (:out,))
    # Where the line itself has the named tuple, the words say which field it lacks or has too much.
    @testset "a name that holds a named tuple takes the same fields: $update" for (update, name, given, held, apart) in (
            (:fewer_again!, "kept", "(:a,)", "(:a, :b)", "`b` would stay as it is"),
            (:more_again!, "slim", "(:a, :b)", "(:a,)", "`b` would be left out"))
        @test_throws "`$name = ...` in `$update` gives a named tuple with the fields $given to `$name`, which holds a named " *
            "tuple with the fields $held. The value would be written in part: $apart. Give `$name` the fields that it has " *
            "and no others, or assign the fields that change, as in `$name.field = value`" renamed(update)
    end
    @test_throws "`wide = other` in `from_name!` gives `wide` a named tuple with the fields (:a,), and `wide` holds a named " *
        "tuple with the fields (:a, :b). Other methods of the state may read `wide` with those fields, so it takes a named " *
        "tuple with the same fields only. Give the new named tuple a name of its own" renamed(:from_name!)
    @testset "a name of its own for the new named tuple, and the same fields again: $update" for update in
            (:new_name!, :same_again!)
        s = renamed(update)
        @test values(run!(s)) == (5.0,)
        @test values(transition!(prepare_julia(s))) == (5.0,)
    end
    # A name that holds one value takes a named tuple under a condition that the run decides. The name comes to stand
    # for a named tuple of the update's own when the method is built, whichever way the run goes. After the `if`,
    # `t.mu` is a field of that one, which has no value where the run did not take the line; plain Julia gives the `mu`
    # of what `moments_of` returned there. In the loop the body is built once, so the `t.n` on the right would be the
    # first `t`'s in every round, and `out` 2.0 where plain Julia gives 4.0. Runs of 0.1.96 refuse a text of the
    # first form in words that name no line of it, and give 2.0 for the third.
    # `inside_alone!` is another matter: by the same reading 0.1.96 builds it as plain Julia means it. The build does not
    # know at the line what comes after it, so it is refused with the others until the build can carry them all.
    renamed_under(update, x) = owned(S.renames_under, update, (; x, out=5.0), (:out,))
    @testset "a name that holds one value takes no named tuple under a condition of the run: $update" for update in
            (:again_if!, :in_other_arm!, :in_loop!, :inside_alone!)
        @test_throws "`t = ...` in `$update` gives `t` a named tuple under a condition or in a loop that the run " *
            "decides, where `t` holds one value. `t` would stand for the named tuple from that line on, whichever way " *
            "the run goes: which of the two a name stands for is decided when the method is built. Let `t` hold named " *
            "tuples alone: give the one value another name, as `t_made`, and write `t = (; mu=t_made.mu, n=t_made.n)`. " *
            "Or give the new value a name of its own" renamed_under(update, 1.0)
    end
    # Where the build knows that the value has other fields, that line would read a field that is not there, and the
    # words do not advise it.
    @test_throws "which of the two a name stands for is decided when the method is built. Give the new value a name of " *
        "its own" compile_state_transition(S.renames_known_under, :other_if!, (; x=1.0, out=5.0); outputs=(:out,),
            hints=(; stats=(; mu=0.0, n=0.0)))
    # What the words advise first, with both ways of the run. `out` starts at 5, and `moments_of(x)` is `(; mu=2x, n=x)`.
    # Each round and each call adds `0 + x` where the run takes the line and `3x` where it does not. In `made_in_arm!`
    # the arm that is taken for `x > 0` adds `3x` and the other one 1. Before the loop, `n` starts at `x` and the three
    # rounds add `x + 1`, `x + 2` and `x + 3`.
    @testset "the one value has another name, and the name takes named tuples alone: $update" for (update, up, down) in
            ((:made_first!, 6.0, 2.0), (:made_twice!, 7.0, -1.0), (:made_in_loop!, 8.0, -4.0), (:made_in_arm!, 8.0, 6.0),
                (:made_before_loop!, 14.0, 8.0))
        for (x, expected) in ((1.0, up), (-1.0, down))
            s = renamed_under(update, x)
            @test values(run!(s)) == (expected,)
            @test values(transition!(prepare_julia(s))) == (expected,)
        end
    end
    # Two more texts that are built, each with both ways of the run. With a named tuple for the name itself before the
    # condition, `out` is 0 where the run takes the line and `2x` where it does not. A name of its own for the new value,
    # which the words advise second, is a first value under a condition: `out` is 0 + x where the run takes the line.
    @testset "a named tuple before the condition, and a first value under it: $update" for (update, taken) in
            ((:tuple_first!, 0.0), (:own_name!, 1.0))
        for (x, expected) in ((1.0, taken), (-1.0, -2.0))
            s = renamed_under(update, x)
            @test values(run!(s)) == (expected,)
            @test values(transition!(prepare_julia(s))) == (expected,)
        end
    end
    @testset "a named tuple before the loop" begin
        s = renamed_under(:tuple_before_loop!, 1.0)
        @test values(run!(s)) == (4.0,)
        @test values(transition!(prepare_julia(s))) == (4.0,)
    end
    # An assignment gives a name the whole of the other value, so one between a state and a value with other fields
    # is refused, in words that advise the copy. By reading its source, 0.1.96 builds each as the copy of the fields
    # that both have. The copies that the words advise are built by `held_copy_fixed_onto_constant`,
    # `held_copy_constant_onto_fixed` and the tests of `holds_scaled` below.
    @testset "an assignment between a state and a value with other fields: $update" for (update, to, from) in (
            (:fewer!, "gate", "ruled"), (:more!, "ruled", "gate"), (:onto_values!, "lone", "gate"),
            (:from_values!, "gate", "lone"))
        assign_between() = compile_state_transition(S.assigns_states, update, (; a=1.0, b=2.0); outputs=(:a, :b),
            constants=(; fast=true, rule=(; on=true)))
        @test_throws "`$to = $from` in `$update` is between a state and a value with other fields: `$to` has" assign_between()
        @test_throws "An assignment gives a name the whole of the other value. To copy the fields that both have, " *
            "write `copy!($to, $from)`" assign_between()
    end
    # Where one side of a copy is a state, the copy takes the fields that both have. What an equation of the target
    # gives follows the copy: `twice` is 6.0 before it and 30.0 after. Another input of the target keeps its value.
    # A field that the target lacks is not copied, so the target has no such field after it.
    scaled(update, outputs) = owned(S.holds_scaled, update, (; a=1.0, k=3.0, out=0.0), outputs)
    @testset "a copy between a state and a named tuple with fewer fields: $update" for (update, outputs, expected) in (
            (:follows!, (:out, :a), (24.0, 5.0)), (:keeps!, (:out, :a, :k), (3.0, 5.0, 3.0)),
            (:takes_less!, (:out, :a), (1.0, 1.0)))
        s = scaled(update, outputs)
        @test values(run!(s)) == expected
        @test values(transition!(prepare_julia(s))) == expected
    end
    @testset "a copy between a state and a named tuple: what stays refused" begin
        @test_throws "no reactive field scale" scaled(:lacks!, (:out,))
        @test_throws "incompatible reactive fields" scaled(:apart!, (:out,))
        # `pair.low` holds everything that the equation of `twice` reads, and an update made it inside another one.
        @test_throws "`copy!(small, pair.low)` in `made_inside!` copies between two named tuples that do not have the " *
            "same fields" scaled(:made_inside!, (:out,))
        # The same for `full`, which is made under a name of its own: a record of values.
        @test_throws "`copy!(full, part)` in `made!` copies between two named tuples that do not have the same " *
            "fields: `full` has the fields (:x, :scale, :twice) and `part` has (:x,)" scaled(:made!, (:out,))
    end
    # `twice` is 6.0 where the update begins. Written with `(; ...)`, it is a value and stays 6.0 after `full.x = 5.0`.
    # In a copy of the state it is 30.0 after `y.x = 5.0`, what the equation gives for the copy's inputs. `a`, which
    # the state that was copied has for `x`, is 1.0 after each.
    @testset "what an update makes of a state with an equation: $update" for (update, expected) in (
            (:made_stays!, (6.0, 1.0)), (:copy_follows!, (30.0, 1.0)), (:named_follows!, (30.0, 1.0)))
        s = owned(S.makes_scaled, update, (; a=1.0, k=3.0, out=0.0), (:out, :a))
        @test values(run!(s)) == expected
        @test values(transition!(prepare_julia(s))) == expected
    end
    # `out`, `size_of` or `F` would be that of the factor before the write. The same for `by_property!`: `L` is no field,
    # and it is computed from the whole. `copied!` reads nothing from its copy of the whole state: the copy counts as a
    # read of the whole.
    @testset "a value that is no named tuple is not read whole after a write: $update, $outputs" for (update, outputs) in (
            (:rescaled!, (:out,)), (:in_rounds!, (:out,)), (:by_field!, (:out, :size_of)), (:read_before!, (:F,)),
            (:by_property!, (:out,)), (:copied!, (:out,)))
        @test_throws "only a named tuple is made of its fields again" factor(update; outputs)
    end
    # Built without a word, `replaced!` would give `out` the kernel's own result, and `one_of_whole!` that of 1.0 and
    # the kernel's slope.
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
    # The same where the build holds the caller's as a record, in the same words: a text means one thing however the
    # build holds the value. `fewer!` and `more!` hand over a copy of the input, the next two the input itself, and
    # `grown!` gives a field more that nothing reads. With fewer fields the build would write the fields that the new
    # value has into the caller's and leave the others, and it would leave out a field more.
    @testset "the same where the caller's is held as a record: $update" for (update, name, fields) in (
            (:fewer!, "clear!", "(:mu,)"), (:fewer_of_input!, "clear!", "(:mu,)"), (:fewer_then_whole!, "clear!", "(:mu,)"),
            (:more!, "widen!", "(:mu, :n, :extra)"), (:more_of_input!, "widen!", "(:mu, :n, :extra)"),
            (:grown!, "grow!", "(:mu, :n, :extra)"))
        @test_throws "`r = ...` in `$name` gives a named tuple with the fields $fields to `r`, an argument that was told a " *
            "named tuple with the fields (:mu, :n). The caller's value would stay as it is" clears(update)
    end
    # The same where `constants` fixes a field of the caller's, which makes it a record: here `n` of `stats`.
    @testset "the same where `constants` fixes a field of the caller's: $update" for (update, name, fields) in (
            (:fewer!, "clear!", "(:mu,)"), (:more!, "widen!", "(:mu, :n, :extra)"))
        @test_throws "`r = ...` in `$name` gives a named tuple with the fields $fields to `r`, an argument that was told a " *
            "named tuple with the fields (:mu, :n)" compile_state_transition(S.clears_copy, update,
                (; stats=(; mu=1.0, n=3), out=0.0); outputs=(:out, :stats), constants=(; stats=(; n=3)))
    end
    # With the fields that it was told, the name takes no other value where one is fixed when the method is built:
    # another fixed value in `fixed!`, a value of the run in `counted!`. The name would stand for a record of the
    # update's own from there on, and the caller's would stay as it is. The words name the field.
    @testset "the name of an argument takes no other value in a field that is fixed: $update" for (update, name) in (
            (:fixed!, "fix_again!"), (:counted!, "count_again!"))
        @test_throws "`r = ...` in `$name` gives `r` a named tuple that differs in `n` in what is fixed when the method is " *
            "built. `r` is an argument that was told a named tuple with the fields (:mu, :n), and the caller's value would " *
            "stay as it is. A field that is fixed when the method is built takes no other value: keep the field, as in " *
            "`r = (; r..., field=value)`, or give the new value a name of its own" compile_state_transition(
                S.recounts, update, (; stats=(; mu=1.0, n=3), seen=5, out=0.0); outputs=(:out,), constants=(; stats=(; n=3)))
    end
    # The same for a state that another state holds and that was given the named tuple, in the same words.
    @test_throws "`a = ...` in `fix_again!` gives `a` a named tuple that differs in `n` in what is fixed when the method is " *
        "built. `a` is an input that the state was given as a named tuple with the fields (:mu, :n), and the value that it " *
        "was given would stay as it is" compile_state_transition(S.holds_recounts, :fixed!, (; stats=(; mu=1.0, n=3), out=0.0);
            outputs=(:out,), constants=(; stats=(; n=3)))
    # What a function returned in the call itself. `clear!` is refused by the rule for an argument that was told as a value
    # and that nothing reads, in that rule's words. `widen!` reads its `r`. Its line is refused since the value has the type
    # of `stats`. An update that writes nothing of what it is told is built.
    @test_throws "`clear!` assigns `r`, the name of one of its arguments, in `r = (; mu = 0.0)`, and nothing else in it " *
        "reads `r` after that" clears(:fewer_of_result!)
    written_unnamed(method, update) = "`$method` calls `$update` with `moved_mean(stats)`, and `$update` writes what it is " *
        "told there. The value of `moved_mean(stats)` has no name, so nothing reads the write after the call. Call " *
        "`$update` with the name of what it is to write"
    @test_throws written_unnamed("more_of_result!", "widen!") clears(:more_of_result!)
    @testset "an update reads what a function returned in the call" begin
        s = clears(:wider_than_result!)
        @test isapprox_values(values(run!(s)), (7.0, (; mu=1.0, n=3)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (7.0, (; mu=1.0, n=3)))
    end
    # The same for a named tuple that the call itself made and of which the build knows the fields: one that is written
    # in the call, `widen!((; mu=5.0, n=3.0))`, and a copy, `widen!(copy(stats))`. The name of the argument comes to
    # stand for a named tuple of the update's own, as plain Julia has it, and `stats` stays as it is: `out` is
    # 5 + 1 + 1 for the literal and 1 + 1 + 1 for the copy. A literal is a record in both states. The copy is one in
    # `clears_mean`, and one value in `clears_copy`. The literal is written without an integer: these tests are not
    # about a field that is fixed when the method is built. By reading its source, and with no run of it on record for
    # these texts, 0.1.96 builds neither: told a record, it stops where `widen!` reads the new field ("no reactive
    # field extra declared by the state kernel"), and told one value, it refuses in the words of an argument that was
    # told a named tuple.
    made_copy(update) = owned(S.clears_copy, update, (; stats=(; mu=1.0, n=3), out=0.0), (:out, :stats))
    @testset "an update takes other fields for a named tuple that the call made: $update, $held" for (held, build) in
            (("as a record", clears), ("where a copy is one value", made_copy)),
            (update, out) in ((:more_of_literal!, 7.0), (:more_of_copy!, 3.0))
        s = build(update)
        @test isapprox_values(values(run!(s)), (out, (; mu=1.0, n=3)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (out, (; mu=1.0, n=3)))
    end
    # The same literal under a name of the text is the caller's, and stays refused in both forms.
    @testset "a named tuple under a name of the text is the caller's: $held" for (held, build) in
            (("as a record", clears), ("as one value", made_copy))
        @test_throws "`r = ...` in `widen!` gives a named tuple with the fields (:mu, :n, :extra) to `r`, an argument that " *
            "was told a named tuple with the fields (:mu, :n)" build(:more_of_named!)
    end
    # Where nothing reads the name after the assignment, the rule for such an argument speaks, as it does for what a
    # function returned in the call.
    @testset "an assignment that nothing reads, to a named tuple that the call made: $update" for (build, update) in
            ((clears, :fewer_of_literal!), (made_copy, :fewer_of_copy!))
        @test_throws "`clear!` assigns `r`, the name of one of its arguments, in `r = (; mu = 0.0)`, and nothing else in " *
            "it reads `r` after that" build(update)
    end
    # Which named tuple the name stands for is decided when the method is built, so the line is refused under a
    # condition that the run decides.
    @testset "other fields under a condition of the run, for a named tuple that the call made: $update" for (build, update) in
            ((clears, :more_if_of_literal!), (made_copy, :more_if_of_copy!))
        @test_throws "`r = ...` in `widen_if!` gives `r` a named tuple with other fields under a condition or in a loop " *
            "that the run decides, and which fields `r` has is decided when the method is built; assign it before the " *
            "condition or the loop, or give the new value a name of its own" build(update)
    end
    # With the same fields the line is no other named tuple for the name: the fields are written where the run takes
    # the line, as they are outside a condition, however the build holds what the call made. `out` is `mu + n` of what
    # the name holds after the `if`: 0 + 3 where the run takes the line, and 1 + 3 for the copy or 5 + 3 for the
    # literal where it does not. By reading, the commit before this test refuses the copy in the free update, in the
    # words of a named tuple with other fields, and builds the other three. None of this was run.
    of_settled(update, out) = owned(S.settles_copy, update, (; stats=(; mu=1.0, n=3.0), out), (:out, :stats))
    @testset "the same fields under a condition of the run, for a named tuple that the call made: $update" for (update, kept) in
            ((:of_copy!, 4.0), (:free_of_copy!, 4.0), (:of_literal!, 8.0), (:free_of_literal!, 8.0))
        for (out, expected) in ((1.0, 3.0), (0.0, kept))
            s = of_settled(update, out)
            @test values(run!(s)) == (expected, (; mu=1.0, n=3.0))
            @test values(transition!(prepare_julia(s))) == (expected, (; mu=1.0, n=3.0))
        end
    end
    # A named tuple that the call made and that differs from the new one in what is fixed when the method is built:
    # the name comes to stand for another named tuple, and where nothing reads it after, the older refusal speaks as it
    # does for other fields. By reading, the commit before this test builds the text, with a line that does nothing.
    @test_throws "`switch_off!` assigns `r`, the name of one of its arguments, in `r = (; mu = 0.0, on = false)`, and " *
        "nothing else in it reads `r` after that" compile_state_transition(S.switches_off, :unread_of_fixed!, (; out=0.0);
        outputs=(:out,), constants=(; table=(; on=true)))
    # An update that is told a named tuple of which the build knows no fields: an equation of the state makes `stats`.
    # The name of the argument would come to stand for a named tuple of the update's own and the caller's would stay as
    # it is, where the same line writes the caller's once `hints` says the fields. So the line is refused, in an update
    # of a state and in a free update, and the words name the caller's quantity. By reading its source, 0.1.96 builds
    # both: `out` is 0.0, and `stats` stays `(; mu=2.0, n=1.0)`. A run of it did so for the update of the state.
    told_computed(update; hints=(;)) = compile_state_transition(S.resets_computed, update, (; x=1.0, out=0.0);
        outputs=(:out, :stats), hints)
    unknown = "gives a named tuple with the fields (:mu, :n) to `r`, an argument that was told `stats`. The build does not " *
        "know that the value there is a named tuple with these fields"
    @test_throws "`r = ...` in `reset!` $unknown, so `r` would stand for a named tuple of the update's own, and the " *
        "caller's value would stay as it is. Say which fields `stats` has with `hints`, as in " *
        "`hints=(; stats=(; field=0.0))`, or give the new value a name of its own" told_computed(:go!)
    @test_throws "`r = ...` in `reset_told!` $unknown. A free update has every name that it assigns to itself, so the " *
        "caller's value would stay as it is. Say which fields `stats` has with `hints`, as in " *
        "`hints=(; stats=(; field=0.0))`, and write `copy!(r, ...)` or assign the fields that change, as in " *
        "`r.field = value`; or give the new value a name of its own" told_computed(:free!)
    # The example of an input does not say what the caller's value is where the two have only the name in common.
    @testset "an input `$(first(keys(input)))` says nothing of the caller's value: $update, $(repr(only(input)))" for
            (state, update, input, whose) in (
            (S.hands_on_other, :free!, (; other=2.0), "`r = ...` in `reset_whole!` gives a named tuple with the fields " *
                "(:mu, :n) to `r`, an argument that the call gave"),
            (S.hands_on_result, :go!, (; result=2.0), "`r = ...` in `reset!` gives a named tuple with the fields " *
                "(:mu, :n) to `r`, an argument that was told `made`"),
            (S.hands_on_other, :go!, (; other=2.0), "`r = ...` in `reset!` gives a named tuple with the fields " *
                "(:mu, :n) to `r`, an argument that was told `made`"),
            # The example is a named tuple itself: the caller's value has `var` too, which would be gone without a word.
            (S.hands_on_wider, :go!, (; result=(; mu=2.0, n=3.0)), "`r = ...` in `reset!` gives a named tuple with the " *
                "fields (:mu, :n) to `r`, an argument that was told `made`"),
            (S.hands_on_wider, :all!, (; result=(; mu=2.0, n=3.0)), "`r = ...` in `reset_all!` gives a named tuple with " *
                "the fields (:mu, :n, :var) to `r`, an argument that was told `made`"))
        @test_throws "$whose. The build does not know that the value there is a named tuple with these fields" compile_state_transition(
            state, update, (; input..., x=1.0, out=0.0); outputs=(:out,))
    end
    # Where the value has the name of the input itself, the build asks `moments_of` for its fields before it takes the
    # example, and knows then that the call gave a named tuple.
    @testset "an input `stats` says nothing of another value of that name: $(repr(stats))" for stats in (2.0, [2.0, 3.0])
        @test_throws "`r = ...` in `reset_whole!` gives another value to `r`, an argument that was told a named tuple or a " *
            "stream. A free update has every name that it assigns to itself, so the caller's value would stay as it is" compile_state_transition(
                S.hands_on_stats, :free!, (; stats, x=1.0, out=0.0); outputs=(:out,))
    end
    # The call leaves the argument out, and its default names the value. With `hints` the line writes `made`, so `out` is
    # 0.0. Without them the name would stand for a named tuple of the update's own, and `out` would be 2.0: the `made` of
    # before. By reading its source, 0.1.96 builds that where no input shares the name.
    @testset "an update that leaves out an argument is told what its default names: $(length(input)) inputs of its name" for
            (state, input) in ((S.resets_by_default, (; result=(; mu=2.0, n=3.0))), (S.resets_left_out, (;)))
        left_to_default(; kw...) = compile_state_transition(state, :go!, (; input..., x=1.0, out=0.0);
            outputs=(:out,), kw...)
        @test_throws "`r = ...` in `reset!` gives a named tuple with the fields (:mu, :n) to `r`, an argument that was told " *
            "`made`. The build does not know that the value there is a named tuple with these fields" left_to_default()
        s = left_to_default(; hints=(; made=(; mu=0.0, n=0.0)))
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # The same where the default names another argument that the call leaves out. By reading its source, 0.1.96 gives the
    # 2.0 of `q.mu` there without `hints`.
    @testset "an update leaves out two arguments, and the default of one names the other" begin
        second(; kw...) = compile_state_transition(S.resets_left_out, :second!, (; x=1.0, out=0.0); outputs=(:out,), kw...)
        @test_throws "`r = ...` in `reset_second!` gives a named tuple with the fields (:mu, :n) to `r`, an argument that " *
            "was told `made`. The build does not know that the value there is a named tuple with these fields" second()
        s = second(; hints=(; made=(; mu=0.0, n=0.0)))
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # A method without `!` that writes into an argument whose name it assigns. With `hints` for `made` the build knows at the
    # call that `r` holds a named tuple, and refuses `r = ...`. Without them the write would be one to the method's copy: by
    # reading its source, 0.1.96 leaves `made.mu` at 2.0 there, without a word.
    own_argument(update; kw...) = compile_state_transition(S.writes_own_argument, update, (; x=1.0, v=[1.0, 2.0], out=0.0);
        outputs=(:out,), kw...)
    moments = (; made=(; mu=0.0, n=0.0))
    @testset "a method without `!` writes into an argument whose name it assigns: $update" for (update, name) in (
            (:field!, "halved"), (:left_out!, "halved_left_out"), (:onto!, "halved_onto"), (:spread!, "halved_spread"),
            (:by_update!, "halved_by_update"), (:by_copy!, "halved_by_copy"), (:by_value!, "halved_by_value"),
            (:by_result!, "halved_by_result"), (:in_arm!, "halved_in_arm"),
            (:after_arm!, "halved_after_arm"), (:beside_arm!, "halved_beside_arm")), kw in ((;), (; hints=moments))
        @test_throws "`r = ...` in `$name` gives another value to the name of an argument that holds a named tuple or a " *
            "stream. Give the new value a name of its own, as in `mine = (; r..., field=value)`" own_argument(update; kw...)
    end
    # The same for a value with fields that is no named tuple, which `(; r..., field=value)` does not make anew. By reading
    # its source, 0.1.96 leaves the factor of the caller as it is, without a word.
    own_factor(update; kw...) = compile_state_transition(S.holds_factor, update, (; A=spd, out=0.0); outputs=(:out,),
        hints=(; F_factors=zeros(2, 2), F_info=0, kw...))
    @testset "a method without `!` writes a field of a factor whose name it assigns: $update" for (update, name) in (
            (:own_told!, "rescaled_own"), (:own_left_out!, "rescaled_left_out"))
        @test_throws "`r = ...` in `$name` gives another value to the name of an argument of which the method writes a " *
            "field. The method has a copy under that name, so the caller's value would stay as it is. Give the new value a " *
            "name of its own, and name the method `$(name)!` if it is to change what it is given" own_factor(update;
                F=cholesky(Symmetric(spd)))
        @test_throws "`r = ...` in `$name` gives another value to the name of an argument" own_factor(update)
    end
    @testset "a free update writes a field of a factor whose name it assigns: $update" for (update, name, stays) in (
            (:free_told!, "rescales_free!", "the caller's value"),
            (:free_left_out!, "rescales_free_left_out!", "the value that the default names"))
        @test_throws "`r = ...` in `$name` gives another value to `r`, an argument of which the update writes a field. A " *
            "free update has every name that it assigns to itself, so $stays would stay as it is. Give the new value a name " *
            "of its own" own_factor(update; F=cholesky(Symmetric(spd)))
        @test_throws "`r = ...` in `$name` gives another value to `r`, an argument " own_factor(update)
    end
    # A write to a field of a factor is one to the factor that the update was told or that a default names, also where no
    # line has read the field before, and whatever `hints` name. The values are those of plain Julia where the line has
    # `.=`. In `kept!` and `kept_left_out!` a held state gives the field a new value by another name, with a line that Julia
    # does not take, and `r` is the value at the call, as for a named tuple.
    once = sum(diag(cholesky(Symmetric(spd)).factors))
    writes_field(update; kw...) = compile_state_transition(S.writes_factor, update, (; A=spd, out=0.0); outputs=(:out,),
        hints=(; kw...))
    @testset "a field of a factor that no line has read is written: $update, with `hints` for $(keys(kw))" for
            (update, expected) in ((:left_out!, 2 * once), (:told!, 2 * once), (:handed_on!, 2 * once), (:free!, 2 * once),
                (:replaced_left_out!, 2 * sum(diag(spd))), (:replaced_told!, 2 * sum(diag(spd))),
                (:replaced_free!, 2 * sum(diag(spd))),
                (:kept!, once), (:kept_left_out!, once), (:renewed!, logdet(Symmetric(2 * spd)) + once),
                (:apart_renewed!, logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))),
                (:apart_left_out_renewed!, logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))),
                (:moved_on_after!, 2 * sum(diag(spd)) + logdet(Symmetric(2 * spd))),
                (:followed_after!, 2 * sum(diag(spd)) + logdet(Symmetric(3 * spd))),
                (:defaulted_after!, logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))),
                (:both_after!, logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))),
                (:of_state!, logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))),
                (:read_and_moved_on!, logdet(Symmetric(spd)) + logdet(Symmetric(2 * spd))),
                (:moved_on_and_read!, once + logdet(Symmetric(2 * spd))),
                (:plain_apart!, 3 * once)),
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        s = writes_field(update; kw...)
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    # With the new factor under the name `r` itself, `F` would be the new one after the call: 5.17 for the trace of its
    # matrix, where Julia has 14.0. By reading its source, 0.1.96 has 3.66, as if no line had written the field.
    renewed(update) = "`r = ...` in `$update` gives another value to `r`, an argument of which the update " *
        "writes a field. `r` stands for the caller's value in the whole update, so the caller would have the new one too. " *
        "Give the new value a name of its own"
    @testset "an update writes a field of a factor and gives its name another one: $update, with `hints` for $(keys(kw))" for
            (update, at) in ((:written_renewed!, "renew_written!"), (:before_renewed!, "renew_before!"),
                (:left_out_renewed!, "renew_written_left_out!"), (:handed_renewed!, "renew_handed!")),
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws renewed(at) writes_field(update; kw...)
    end
    # The other factor goes to `F`, for which `r` stands. In Julia `r.factors` is still the matrix that was written, with
    # 14.0 for its trace, where the new factor has 5.17. By reading its source, 0.1.96 has 14.0: `r` was a copy there.
    # `moved_on_after!` above is the form that the words advise.
    moved_on(update, r="r") = "`$update` writes a field of its argument `$r` and gives `F` another value. `$r` stands for " *
        "`F` in the whole update, so it would be the new one too, and what was written would be lost. Give `F` its new " *
        "value after the call of `$update`"
    @testset "an update writes a field of a factor and gives the state another one: $update, with `hints` for $(keys(kw))" for
            (update, at) in ((:moved_on!, "moves_on!"), (:moved_on_left_out!, "moves_on_left_out!"),
                (:moved_on_first!, "moves_on_first!"), (:moved_on_below!, "moves_on_below!"),
                (:moved_on_with_two!, "moves_on_with_two!"), (:moved_on_by_state!, "moves_on_by_state!"),
                (:moved_on_in_arm!, "moves_on_in_arm!"), (:defaulted!, "writes_by_default!"),
                (:defaulted_before!, "writes_before_default!"), (:defaulted_given!, "writes_after_default!")),
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws moved_on(at) writes_field(update; kw...)
    end
    # Where the update leaves `r` out too, both arguments stand for `F`, and the words name the first one.
    @testset "the default of the argument names another one: $update, with `hints` for $(keys(kw))" for
            (update, at, argument) in ((:second_named!, "writes_second_name!", "q"),
                (:second_defaulted!, "writes_second_default!", "r"), (:both_given!, "writes_both_after!", "q"),
                (:of_state_renewed!, "renews_field_of_state!", "q")),
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws moved_on(at, argument) writes_field(update; kw...)
    end
    # `A` changes, from which `F` follows, so `F` is another factor and `r` is not. With the write before that, the trace of
    # `r.factors` is 14.0 in Julia, and that of the new `F.factors` is 6.34. With the write after it, the write would land in
    # the new `F`. `followed_after!` above is the form that the words advise.
    @testset "an update writes a field of a factor and changes what it follows from: $update, with `hints` for $(keys(kw))" for
            (update, at) in ((:followed!, "follows!"), (:followed_first!, "follows_first!")),
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws "`$at` writes a field of its argument `r` and changes `A`, from which `F` follows. `r` stands for `F` " *
            "in the whole update, so it would follow `A` too, and what was written would be lost. Change `A` after the " *
            "call of `$at`" writes_field(update; kw...)
    end
    @testset "the same for a factor that a function makes" begin
        writes_made(update; kw...) = compile_state_transition(S.writes_made_factor, update, (; A=spd, out=0.0);
            outputs=(:out,), kw...)
        known_factor = (; hints=(; F=cholesky(Symmetric(spd))))
        @test_throws renewed("renew_written!") writes_made(:written_renewed!)
        @test_throws renewed("renew_written!") writes_made(:written_renewed!; known_factor...)
        @test_throws moved_on("moves_on!") writes_made(:moved_on!)
        @test_throws moved_on("moves_on!") writes_made(:moved_on!; known_factor...)
        s = writes_made(:apart_renewed!; known_factor...)
        @test only(values(run!(s))) ≈ logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))
        @test only(values(transition!(prepare_julia(s)))) ≈ logdet(Symmetric(2 * spd)) + 2 * sum(diag(spd))
    end
    # The build has a value of its own for `F.U`, so `F.factors` would be the matrix from before the write, without a word.
    # Julia has 7.32 for `out` of `scaled!`, twice the value from before.
    writes_view(update; lent=cholesky(Symmetric(spd)), opaque_factor=A -> cholesky(Symmetric(A)), kw...) =
        compile_state_transition(S.writes_view, update, (; A=spd, out=0.0, lent); outputs=(:out,),
            bindings=(; opaque_factor), kw...)
    no_field(property, name, factor=cholesky(Symmetric(spd))) = "the method writes `.$property` of `$name`, which is no " *
        "field. `$name` is a $(typeof(factor)) with the fields $(fieldnames(typeof(factor))). What it computes from them is " *
        "made anew for each read, so what is written to it would not reach them. Write the fields themselves, and read them " *
        "after it"
    @testset "a property of a factor that is no field is not written: $update, with `hints` for $(keys(kw))" for
            update in (:scaled!, :given!, :row!, :told!, :left_out!, :free!, :in_arm!, :after_field!, :read_alone!, :unread!),
            kw in ((;), (; F_U=UpperTriangular(zeros(2, 2))), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws no_field(:U, :F) writes_view(update; hints=kw)
    end
    @testset "nor is a part of such a property, with `hints` for $(keys(kw))" for
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws no_field(:U, :F) writes_view(:into_part!; hints=kw)
    end
    @testset "a property of a factor that is no field is not written: $update" for (update, property, name) in (
            (:lower!, :L, :F), (:either!, :UL, :F), (:own!, :U, :mine), (:held!, :U, :kept_F), (:packed!, :U, :pack_F))
        @test_throws no_field(property, name) writes_view(update)
    end
    @testset "the field of a factor is written in place of the property: $update" for (update, expected) in (
            (:by_field!, 2 * once), (:by_field_upper!, 2 * once), (:own_by_field!, 2 * once),
            (:held_by_field!, 2 * sum(diag(spd))), (:packed_by_field!, 2 * sum(diag(spd))))
        s = writes_view(update)
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    # Of a value that a function of `bindings` gives, the example of an input with its name says nothing. Julia's inference
    # says what it is. For a factor Julia has 7.32 for `out` of `opaque!` and of `opaque_arm!`, twice the value from before
    # the write, 14.0 for that of `opaque_part!`, and 2.0 for that of `opaque_p!`, where 1.0 is the value from before.
    pair_of(A) = (; U=2 .* A, factors=3 .* A)
    pivoted(A) = cholesky(Symmetric(A), RowMaximum())
    lenders = (cholesky(Symmetric(spd)), pair_of(spd), (; V=copy(spd), Vt=copy(spd)), (; U=copy(spd), n=1.0), 0.0)
    by_property = "or a property that is no field of it is read"
    @testset "the example of an input does not say that a value is no factor: $update, $(typeof(lent))" for lent in lenders,
            (update, opaque_factor, said) in ((:opaque!, A -> cholesky(Symmetric(A)), no_field(:U, :lent)),
                (:opaque_reversed!, A -> cholesky(Symmetric(A)), by_property), (:opaque_v!, svd, no_field(:V, :lent, svd(spd))))
        @test_throws said writes_view(update; lent, opaque_factor)
    end
    @testset "nor do the names that the text uses: $update" for (update, lent, opaque_factor, said) in (
            (:opaque_arm!, (; pair_of(spd)..., n=1.0), A -> cholesky(Symmetric(A)), no_field(:U, :lent)),
            (:opaque_part!, (; U=(; data=copy(spd)), factors=copy(spd)), A -> cholesky(Symmetric(A)), no_field(:U, :lent)),
            (:opaque_p!, (; p=[1, 2], piv=[1, 2]), pivoted, no_field(:p, :lent, pivoted(spd))),
            (:opaque_piv!, (; p=[1, 2], piv=[1, 2]), pivoted, by_property))
        @test_throws said writes_view(update; lent, opaque_factor)
    end
    # In Julia `out` of `opaque_h!` is 14.0, and 7.0 is the value from before.
    @testset "two fields that share memory" begin
        lent = (; H=copy(spd), factors=copy(spd))
        @test_throws "the method writes `.H` of `lent` and uses `.factors` of it. `lent` is a $(typeof(hessenberg(spd))), " *
            "whose two fields can share memory, and what is written to one of them would not reach the other. Write and " *
            "read one of them alone" writes_view(:opaque_h!; lent, opaque_factor=hessenberg)
        s = writes_view(:opaque_h_alone!; lent, opaque_factor=hessenberg)
        @test only(values(run!(s))) ≈ 2 * sum(diag(spd))
    end
    # The shape of a field that is read before the write is that of the example. Compiled Julia holds the whole value
    # against that example, so it takes only one of the value's own type, and it takes no SVD.
    @testset "the fields of a value whose type Julia infers are written: $update, $(typeof(lent))" for
            (update, lent, opaque_factor, expected) in (
                (:opaque_by_field!, cholesky(Symmetric(spd)), A -> cholesky(Symmetric(A)), 2 * sum(diag(spd))),
                (:opaque_by_field!, pair_of(spd), A -> cholesky(Symmetric(A)), 2 * sum(diag(spd))),
                (:opaque_by_field!, 0.0, A -> cholesky(Symmetric(A)), 2 * sum(diag(spd))),
                (:opaque_vt!, svd(spd), svd, 2 * sum(diag(spd))), (:opaque_vt!, pair_of(spd), svd, 2 * sum(diag(spd))),
                (:opaque!, pair_of(spd), pair_of, 3 * sum(diag(spd))),
                (:opaque_reversed!, pair_of(spd), pair_of, 2 * sum(diag(spd))),
                (:opaque_svd!, (; U=copy(spd), Vt=copy(spd)), svd, sum(diag(svd(spd).Vt))),
                (:opaque_u!, 0.0, A -> (; U=copy(A), n=1.0), 2 * sum(diag(spd)) + 5),
                (:opaque_u!, (; U=copy(spd), n=1.0), A -> (; U=copy(A), n=1.0), 2 * sum(diag(spd)) + 5),
                (:opaque_u!, pair_of(spd), A -> (; U=copy(A), n=1.0), 2 * sum(diag(spd)) + 5))
        s = writes_view(update; lent, opaque_factor)
        @test only(values(run!(s))) ≈ expected
        typeof(lent) === typeof(opaque_factor(spd)) && !(lent isa SVD) || continue
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    gives_stats(update; kw...) = compile_state_transition(S.gives_stats, update,
        (; A=spd, out=0.0, lent=S.stats_of(spd), held=copy(spd)); outputs=(:out,),
        bindings=(; opaque_copy=A -> copy(A), opaque_stats=S.stats_of_matrix), kw...)
    # Built before as now.
    @testset "the fields of a named tuple that a function gives under the name of an input: $update" for (update, expected) in (
            (:by_module!, 15.0), (:by_keyword!, 16.0), (:by_choice!, 29.0), (:after_rounds!, 113.0), (:by_binding!, 15.0))
        s = gives_stats(update)
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    @testset "a value that can be of two types" begin
        @test_throws "the method writes `.mu` of `lent`, and the build does not know what `lent` is" gives_stats(:or_factor!)
    end
    @testset "a function that is not called by its name: $update" for (update, named) in (
            (:by_text!, :by_text_named!), (:by_entry!, :by_entry_named!))
        @test_throws "the method writes `.mu` of `lent`, and the build does not know what `lent` is" gives_stats(update)
        s = gives_stats(named; hints=(; drawn=S.stats_of(spd)))
        @test only(values(run!(s))) ≈ 15
        @test only(values(transition!(prepare_julia(s)))) ≈ 15
    end
    # Julia infers nothing for a function that is called so.
    hidden(f) = A -> Base.invokelatest(f, A)
    named_anew = "Give the value a name that no input has, as in `drawn = f(x)`, also where a method returns it, and give " *
        "its example by that name, `hints=(; drawn=...)`"
    unknown_written(property, name, input, hint) = "the method writes `.$property` of `$name`, and the build does not know what " *
        "`$name` is: it finds no type for it, and the example of the input `$input` is that of another value with the " *
        "same name. If `$property` is no field of `$name`, as `U` is none of a factor of a matrix, what is written would be " *
        "lost. Give `$name` by a call of a function by its name, as in `r = f(x)`, for which Julia infers what it returns, or, " *
        "for a named tuple, tell the build what it is. " * hint
    @testset "a write to a value that nothing tells: $update, $(typeof(lent))" for lent in lenders,
            (update, property, f) in ((:opaque!, :U, pair_of), (:opaque_reversed!, :factors, pair_of), (:opaque_v!, :V, svd),
                (:opaque_by_field!, :factors, pair_of))
        @test_throws unknown_written(property, :lent, :lent, named_anew) writes_view(update; lent, opaque_factor=hidden(f))
    end
    @testset "it is built where the function says its type" begin
        s = writes_view(:opaque_vt!; opaque_factor=A -> Base.invokelatest(svd, A)::typeof(svd(spd)))
        @test only(values(run!(s))) ≈ 2 * sum(diag(spd))
    end
    returned(f; kw...) = compile_state_transition(S.returns_a_factor, :go!, (; A=spd, out=0.0, result=pair_of(spd));
        outputs=(:out,), bindings=(; opaque_factor=f), kw...)
    @testset "the example of an input `result` does not say what a method returns" begin
        @test_throws no_field(:U, :q) returned(A -> cholesky(Symmetric(A)))
        @test_throws unknown_written(:U, :q, :result, "Say which fields `q` has with `hints`, as in " *
            "`hints=(; q=(; field=0.0))`") returned(hidden(pair_of))
        for s in (returned(pair_of), returned(pair_of; hints=(; q=pair_of(spd))), returned(hidden(pair_of); hints=(; q=pair_of(spd))))
            @test only(values(run!(s))) ≈ 3 * sum(diag(spd))
            @test only(values(transition!(prepare_julia(s)))) ≈ 3 * sum(diag(spd))
        end
    end
    # With an example the build knows what the value is, by its own name or by that of the function.
    @testset "`hints` say that a value is a named tuple: $update" for (update, name, expected) in (
            (:drawn!, :drawn, 3 * sum(diag(spd))), (:drawn_reversed!, :drawn, 2 * sum(diag(spd))),
            (:opaque!, :opaque_factor, 3 * sum(diag(spd))), (:opaque_reversed!, :opaque_factor, 2 * sum(diag(spd)))),
            opaque_factor in (pair_of, hidden(pair_of))
        s = writes_view(update; opaque_factor, hints=NamedTuple{(name,)}((pair_of(spd),)))
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    @testset "`hints` say that a value is a factor: $update" for (update, name, said) in (
            (:drawn!, :drawn, no_field(:U, :drawn)), (:opaque!, :opaque_factor, no_field(:U, :lent)),
            (:drawn_reversed!, :drawn, by_property), (:opaque_reversed!, :opaque_factor, by_property))
        @test_throws said writes_view(update; hints=NamedTuple{(name,)}((cholesky(Symmetric(spd)),)))
    end
    # An input that is a factor is read and written by its fields, and is not given back after that. A number and a range
    # have no field that a text writes, as in Julia.
    factor_given(update; outputs=(:out,)) = compile_state_transition(S.takes_factor, update,
        (; F=cholesky(Symmetric(spd)), z=1.0 + 2.0im, r=1.0:4.0, out=0.0); outputs)
    @testset "a field of an input that is a factor: $update" for (update, expected) in ((:traced!, once), (:rescaled!, 2 * once))
        s = factor_given(update)
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
    @test_throws "only a named tuple is made of its fields again" factor_given(:rescaled!; outputs=(:out, :F))
    @test_throws "no reactive fields declared for F (accessed .factorz)" factor_given(:misspelled!)
    @test_throws "no reactive fields declared for z (accessed .re)" factor_given(:part_of_number!)
    @test_throws "no reactive fields declared for r (accessed .start)" factor_given(:part_of_range!)
    @testset "a method without `!` writes a field of a factor: $update, with `hints` for $(keys(kw))" for
            (update, said) in ((:plain_told!, "the method `rescaled` writes `F_factors`, which this call gives it as `r`. "),
                (:plain_after!, "the method `rescaled_after` writes `F_factors`, which this call gives it as `r`. "),
                (:plain_left_out!, "the method `rescaled_left_out` writes `F`, which its argument `r` names by default. "),
                (:plain_own!, "the method `rescaled_own` writes `F_factors`. ")),
            kw in ((;), (; F_factors=zeros(2, 2)), (; F=cholesky(Symmetric(spd))))
        @test_throws said * "A method without `!` assigns names of its own" writes_field(update; kw...)
    end
    # Built: the write comes after the name has a value of the method's own, or the method gives its value another name, or
    # what the call gives is an array. `out` is what the method returns and 2.0, which `made.mu` and `list[1]` still are.
    @testset "a method without `!` writes what is its own: $update" for (update, kw, expected) in (
            (:first!, (;), 3.0), (:first_in_arm!, (;), 4.0), (:first_in_both!, (;), 4.0),
            (:own_value!, (;), 3.0), (:under_name!, (; hints=moments), 3.0), (:entry!, (;), 14.0),
            (:copy_array!, (;), 11.0), (:spread_array!, (;), 11.0))
        s = own_argument(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # A line that writes one field of the argument shows that the value has fields. So leaving the argument out is giving
    # it what the default names, with `hints` and without: `made.mu` is 0.0 after the call. By reading its source, 0.1.96
    # wrote a copy without `hints`, and `out` was the 2.0 of `made.mu` as it was before.
    writes_one(update; outputs=(:out,), kw...) =
        compile_state_transition(S.writes_left_out, update, (; stats=(; mu=2.0, n=3.0), x=1.0, out=0.0); outputs, kw...)
    known = (; hints=(; made=(; mu=0.0, n=0.0)))
    @testset "an update that leaves out an argument writes a field of what its default names: $update" for
            update in (:left_out!, :written_out!, :handed_on!), kw in ((;), known)
        s = writes_one(update; kw...)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # A default that names an input, whose fields the build knows: the input is written.
    @testset "the field of an input that the default names" begin
        s = writes_one(:of_input!; outputs=(:out, :stats))
        @test isapprox_values(values(run!(s)), (0.0, (; mu=0.0, n=3.0)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (0.0, (; mu=0.0, n=3.0)))
    end
    # A named tuple for the whole of it needs the fields, also after a line that writes one of them.
    @testset "a field and then the whole of what the default names" begin
        @test_throws "`r = ...` in `refill!` gives a named tuple with the fields (:mu, :n) to `r`, an argument that was " *
            "told `made`. The build does not know that the value there is a named tuple with these fields" writes_one(:refilled!)
        s = writes_one(:refilled!; known...)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # The call gives `made`, and the update calls one that leaves out its argument and writes `made` too. Both writes are
    # to `made`: `out` is 5 + 5.
    @testset "an update writes a field of what it is told beside one that leaves out its argument" for kw in ((;), known)
        s = writes_one(:told_too!; kw...)
        @test values(run!(s)) == (10.0,)
        @test values(transition!(prepare_julia(s))) == (10.0,)
    end
    # The update writes a field of its argument, and changes `x`, of which the argument is made. By reading its source,
    # 0.1.96 wrote a copy without `hints`.
    @testset "a field of an argument that the update changes by another way too" for kw in (
            (;), (; hints=(; kept=(; mu=0.0, n=0.0))))
        s = writes_one(:moved!; kw...)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # The write is one of the state's value, so a method without `!` does not call the update, whether it leaves the
    # argument out or gives it.
    @testset "a method without `!` changes nothing by an update that it calls: $method" for (update, method) in (
            (:peeked!, :peeks), (:peeked_told!, :peeks_told)), kw in ((;), known)
        @test_throws "the method `$method` writes `made" writes_one(update; kw...)
    end
    # The default names a part of such a value. The write is one to `nest`: an update that is told `nest` reads the 2.0 that
    # it was told, and a method without `!` does not call the one that writes.
    nesting(update; kw...) = compile_state_transition(S.holds_nest, update, (; x=1.0, out=0.0); outputs=(:out,), kw...)
    nest = (; hints=(; nest=(; part=(; mu=0.0, n=0.0), n=0.0)))
    @testset "a write to the part of a value that a default names: $update" for (update, expected) in (
            (:of_part!, 0.0), (:told_nest!, 2.0), (:told_beside!, 2.0)), kw in ((;), nest)
        s = nesting(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    @testset "a method without `!` writes no part by an update that it calls: $method" for (update, method) in (
            (:peeked_part!, :peeks_part), (:cleared_part!, :clears_part)), kw in ((;), nest)
        @test_throws "the method `$method` writes `nest" nesting(update; kw...)
    end
    # What the update was told is 2.0, and `made.mu` is 0.0 after the call.
    @testset "an update keeps what it was told where it writes the value by another name: $update" for update in
            (:named!, :twice_told!, :left_out!, :handed!), kw in ((;), known)
        s = compile_state_transition(S.writes_beside, update, (; x=1.0, out=0.0); outputs=(:out,), kw...)
        @test values(run!(s)) == (2.0,)
        @test values(transition!(prepare_julia(s))) == (2.0,)
    end
    # `copy!(r, other)` gives a named tuple the fields of another one, and the caller's is written, whether the build
    # knows its fields by `hints` or by asking `moments_of`. `made` is `(; mu=2.0, n=1.0)` before the call, and takes the
    # `mu` of `spare`, which is 4.0, or the 5.0 of the call. Plain Julia has no `copy!` for a named tuple. By reading its
    # source, 0.1.96 wrote a copy in the first three without `hints`, and `made.mu` was 2.0 after the call.
    copying(update; kw...) = compile_state_transition(S.copies_onto, update,
        (; stats=(; mu=4.0, n=2.0), v=[1.0, 2.0], x=1.0, y=2.0, out=0.0); outputs=(:out,), bindings=(;
            opaque=u -> (; mu=2 * u, n=u), shifted=(a, u) -> a .+ u, counted=u -> 3 * u), kw...)
    both = (; hints=(; made=(; mu=0.0, n=0.0), spare=(; mu=0.0, n=0.0)))
    @testset "`copy!` onto an argument writes the caller's named tuple: $update" for (update, expected, hinted) in (
            (:given!, 8.0, both), (:left_out!, 8.0, both), (:passed!, 12.0, both), (:literal!, 10.0, known),
            (:from_made!, 3.0, known),
            # `refresh!` writes `made`, and `a` is what the update was told of it before.
            (:kept!, 2.0, both)), kw in ((;), hinted)
        s = copying(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # What a function of `bindings` returns the build cannot ask. The end of the build knows by `spare` that `made` is a
    # named tuple, and refuses the copy that the update would have written. `hints` builds the text.
    @testset "`copy!` onto a named tuple that the build cannot ask is refused, and built with `hints`: $update" for update in
            (:opaque_given!, :opaque_left_out!)
        name = update === :opaque_given! ? "onto!" : "onto_default!"
        @test_throws "`$name` copies another value onto its argument `r`, which was told `made`. The build finds only at its " *
            "end that this is a named tuple, with the fields (:mu, :n), so `r` would be a copy, and the caller's value " *
            "would stay as it is. Say which fields `made` has with `hints`, as in `hints=(; made=(; field=0.0))`" copying(update)
        s = copying(update; known...)
        @test values(run!(s)) == (8.0,)
        @test values(transition!(prepare_julia(s))) == (8.0,)
    end
    # `r` is `q`, and `q.mu` is 4.0 after the line. `made` keeps its 2.0, since the call made the copy.
    @testset "`copy!` onto an argument whose default names another argument" begin
        # No line reads the name `r` after the copy, and the build does not know that `q.mu` reads a field of it.
        @test_throws "`onto_both!` writes into `r`, an argument of which the build does not know what it holds in this call, " *
            "in `copy!(r, other)`, and nothing else in it reads `r` after that" copying(:opaque_both_names!)
        @test_throws "If it is a named tuple, the write is one to its fields. Give the value a name that no input has, as " *
            "in `drawn = f(x)`, also where a method returns it, and give its example by that name" copying(:opaque_both_names!)
        s = copying(:opaque_both_names!; known...)
        @test values(run!(s)) == (6.0,)
        @test values(transition!(prepare_julia(s))) == (6.0,)
    end
    @testset "`copy!` of a written named tuple onto such a value is refused, and built with `hints`" begin
        @test_throws "`copy!(r, other)` in `onto!` copies between a named tuple with the fields (:mu, :n) and one value, of " *
            "which the build knows no fields. Say which fields `made` has with `hints`, as in `hints=(; made=(; " *
            "field=0.0))`" copying(:opaque_literal!)
        s = copying(:opaque_literal!; known...)
        @test values(run!(s)) == (8.0,)
        @test values(transition!(prepare_julia(s))) == (8.0,)
    end
    # The same where the build enters by a free update. A line for each field needs `hints` as well: nothing else says what
    # `opaque` returns.
    refilling(update; kw...) = compile_state_transition(S.mean_point, update, (; stats=(; mu=1.0, n=3.0), v=1.0);
        outputs=(:stats,), bindings=(; opaque=u -> (; mu=2 * u, n=u)), kw...)
    @testset "`copy!` onto a value of unknown fields in a free update: $update" for (update, kw) in (
            (S.refill_point!, (;)), (S.refill_opaque!, known), (S.refill_by_field!, known))
        s = refilling(update; kw...)
        @test isapprox_values(values(run!(s)), ((; mu=5.0, n=6.0),))
        @test isapprox_values(values(transition!(prepare_julia(s))), ((; mu=5.0, n=6.0),))
    end
    @test_throws "copies between a named tuple with the fields (:mu, :n) and one value, of which the build knows no " *
        "fields" refilling(S.refill_opaque!)
    # Without a shape for either value the end of the build refuses the text in its older words.
    @testset "`copy!` between two values without a shape: $update" for update in (:opaque_both!, :arrays_unshaped!)
        @test_throws "cannot infer sampler layout" copying(update)
        examples = update === :opaque_both! ? both.hints : (; made=[0.0, 0.0], spare=[0.0, 0.0])
        s = copying(update; hints=examples)
        expected = update === :opaque_both! ? 8.0 : 12.0
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # Nobody else holds what the call itself made.
    @testset "`copy!` onto what the call made" begin
        s = copying(:call_made!)
        @test values(run!(s)) == (4.0,)
        @test values(transition!(prepare_julia(s))) == (4.0,)
    end
    # An update has a copy of an array or a number that it is told, with `hints` and without: `made` stays `[2.0, 3.0]`,
    # and `size_made` stays 3.0. Plain Julia's `copy!` writes the caller's array, and `r = 2 * r` no caller's number.
    @testset "an update writes its copy of an array and of a number: $update" for (update, hints, expected) in (
            (:arrays!, (; made=[0.0, 0.0]), 8.0), (:arrays_later!, (; made=[0.0, 0.0]), 8.0), (:number!, (; size_made=0.0), 9.0)),
            kw in ((;), (; hints))
        s = copying(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # `r = moments_of(r.mu)` writes the caller's named tuple where the build knows its fields. Where it did not know them
    # at the call, the update would have written a copy, and the text is refused. `made.mu` is 2.0 before the call,
    # `moments_of(2.0).mu` is 4.0, and `spare.mu` is 6.0.
    giving(update; kw...) = compile_state_transition(S.gives_anew, update,
        (; stats=(; mu=4.0, n=2.0), v=[1.0, 2.0], x=1.0, out=0.0); outputs=(:out,),
        bindings=(; opaque=u -> (; mu=2 * u, n=u), counted=u -> 3 * u), constants=(; table=(; on=false)), kw...)
    not_known = ", which was told `made`. That is a named tuple with the fields (:mu, :n), and the build did not know them " *
        "where the update was called"
    @testset "another value for an argument that was told a named tuple of unknown fields: $update" for
            (update, name, argument, expected) in ((:told!, "moved!", :r, 8.0), (:left_out!, "moved_default!", :r, 8.0),
                (:passed!, "moved!", :r, 12.0), (:told_if!, "moved_if!", :r, 8.0),
                (:skipped_by_text!, "skips_by_text!", :r, 4.0),
                (:opaque_told!, "replaces!", :r, 12.0), (:adopted!, "adopts!", :a, 12.0))
        @test_throws "`$name` gives another value to its argument `$argument`$not_known, so `$argument` would be a copy, " *
            "and the caller's value would stay as it is. Say which fields `made` has with `hints`, as in " *
            "`hints=(; made=(; field=0.0))`, or give the new value a name of its own" giving(update)
        s = giving(update; (update in (:opaque_told!, :adopted!) ? both : known)...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # The other way that the words advise, an arm that the build leaves out, and what an update has a copy of:
    # 4.0 + 2.0, 2.0 + 2.0, 0.5 * (2 + 3) + 5, 1.5 + 3.
    @testset "built with `hints` and without: $update" for (update, hints, expected) in ((:by_name!, known.hints, 6.0),
            (:skipped!, known.hints, 4.0), (:halves_array!, (; made=[0.0, 0.0]), 7.5),
            (:halves_number!, (; size_made=0.0), 4.5)), kw in ((;), (; hints))
        s = giving(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # A method without `!` changes nothing that it is given, and nothing that the default of an argument names.
    @testset "a method without `!` writes no named tuple by its argument: $name" for (update, name, hinted) in (
            (:peek_default!, "peeks_default", known), (:peek_given!, "peeks_given", known),
            (:copy_default!, "copies_default", both), (:peek_refresh!, "peeks_refresh", both)), kw in ((;), hinted)
        @test_throws "the method `$name` writes " copying(update; kw...)
    end
    # The build finds the fields of `made` after the call of an update began. What the update was told is 2.0, and a line
    # that writes `made` by another way does not change that.
    learning(update; kw...) = compile_state_transition(S.learns_fields, update,
        (; stats=(; mu=4.0, n=2.0), x=1.0, out=0.0); outputs=(:out,), bindings=(; counted=u -> 3 * u), kw...)
    @testset "an update keeps what it was told where a line of it finds the fields: $name" for (name, build, hinted) in (
            ("by `copy!`", kw -> learning(:kept!; kw...), known),
            ("by an assignment", kw -> compile_state_transition(S.learns_alike, :kept!, (; stats=(; mu=4.0, n=2.0), x=1.0,
                y=2.0, out=0.0); outputs=(:out,), bindings=(; opaque=u -> (; mu=2 * u, n=u)), kw...), both)), kw in
            ((;), hinted)
        s = build(kw)
        @test values(run!(s)) == (2.0,)
        @test values(transition!(prepare_julia(s))) == (2.0,)
    end
    # The update has a copy of `made`, since the build did not know its fields at the call. With `hints` the line writes
    # `made`, which is 0.0 then.
    @testset "a named tuple for the copy is refused where a line has found the fields, and built with `hints`: $update" for
            (update, name, line) in ((:cleared!, "a", "clears!"), (:cleared_by!, "r", "zeroes!"),
                (:cleared_default!, "r", "clears_default!"))
        @test_throws "`$name = ...` in `$line` gives a named tuple with the fields (:mu, :n) to `$name`, an argument that " *
            "holds a copy of `made`. The build did not know the fields of `made` where the update was called, so the " *
            "caller's value would stay as it is. Say which fields `made` has with `hints`, as in " *
            "`hints=(; made=(; field=0.0))`, or give the new value a name of its own" learning(update)
        s = learning(update; known...)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # A free update has the name to itself, so the line is refused with `hints` too, in the words for a value of known
    # fields. `copy!` is what the words advise.
    freed(update; kw...) = compile_state_transition(S.learns_free, update, (; stats=(; mu=4.0, n=2.0), x=1.0, out=0.0);
        outputs=(:out,), bindings=(; counted=u -> 3 * u), kw...)
    advised = "A free update has every name that it assigns to itself, so the caller's value would stay as it is. Say which " *
        "fields `made` has with `hints`, as in `hints=(; made=(; field=0.0))`, and write `copy!(a, ...)` or assign the " *
        "fields that change, as in `a.field = value`; or give the new value a name of its own"
    @testset "a free update that gives its argument a named tuple after a line has found the fields: $line" for (update, line) in
            ((:told!, "clears_free!"), (:left_out!, "clears_free_left_out!"))
        @test_throws "`a = ...` in `$line` gives a named tuple with the fields (:mu, :n) to `a`, an argument that holds a " *
            "copy of `made`. The build did not know the fields of `made` where the update was called. $advised" freed(update)
        @test_throws "`a = ...` in `$line` gives another value to `a`, an argument " freed(update; known...)
    end
    @testset "a free update that leaves out the argument, where no line finds the fields: $line" for (update, line) in
            ((:left_out_alone!, "renames_free_left_out!"), (:second_alone!, "renames_free_second!"))
        @test_throws "`a = ...` in `$line` gives a named tuple with the fields (:mu, :n) to `a`, an " *
            "argument that was told `made`. The build does not know that the value there is a named tuple with these " *
            "fields. $advised" freed(update)
        @test_throws "`a = ...` in `$line` gives another value to `a`, an argument whose default names " *
            "a named tuple or a stream" freed(update; known...)
    end
    @testset "a free update that gives its argument another value: $line" for (update, line, whose) in
            ((:moved!, "moves_free!", "that was told"), (:moved_left_out!, "moves_free_left_out!", "whose default names"))
        @test_throws "`$line` gives another value to its argument `a`$not_known. $advised" freed(update)
        @test_throws "`a = ...` in `$line` gives another value to `a`, an argument $whose a named tuple or a stream. A " *
            "free update has every name that it assigns to itself" freed(update; known...)
    end
    # The write comes first. By reading its source, 0.1.96 leaves `made.mu` at 2.0 there, without a word.
    @testset "a free update that writes a field of its argument and then gives the name another value: $line" for
            (update, line, whose, stays) in (
                (:written!, "writes_and_moves_free!", "that was told", "the caller's value"),
                (:written_left_out!, "writes_and_moves_left_out!", "whose default names", "the value that the default names"),
                (:written_and_taken!, "writes_and_takes_free!", "that was told", "the caller's value"),
                (:written_by_call!, "writes_by_call_free!", "that was told", "the caller's value")), kw in ((;), known)
        @test_throws "`a = ...` in `$line` gives another value to `a`, an argument $whose a named tuple or a stream. A " *
            "free update has every name that it assigns to itself, so $stays would stay as it is. Write `copy!(a, ...)` to " *
            "give it the fields of another value, assign the fields that change, as in `a.field = value`, or give the new " *
            "value a name of its own" freed(update; kw...)
    end
    # 0.0 + 0.0, and 2 * 3 + 3.
    @testset "built in a free update: $update" for (update, expected, hints) in ((:refilled!, 0.0, known.hints),
            (:number!, 9.0, (; size_made=0.0))), kw in ((;), (; hints))
        s = freed(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    @testset "a method without `!` is asked again where a line has found the fields" for kw in ((;), known)
        @test_throws "the method `peeks` writes " learning(:peeked!; kw...)
    end
    # It calls an update that changes its copy of a number: 2 * 3 + 3.
    @testset "a method without `!` whose update changes a copy is built" for kw in ((;), (; hints=(; size_made=0.0)))
        s = learning(:peeked_number!; kw...)
        @test values(run!(s)) == (9.0,)
        @test values(transition!(prepare_julia(s))) == (9.0,)
    end
    # The default is handed over by the example of the input `result`, and the end of the build has nothing to refuse.
    @testset "`copy!` onto a default whose value shares the name of an input" for kw in ((;), both)
        s = compile_state_transition(S.copies_onto_shared, :go!, (; result=(; mu=1.0, n=1.0), x=1.0, y=2.0, out=0.0);
            outputs=(:out,), bindings=(; opaque=u -> (; mu=2 * u, n=u)), kw...)
        @test values(run!(s)) == (8.0,)
        @test values(transition!(prepare_julia(s))) == (8.0,)
    end
    @test_throws "the method `peeks_default` writes `made`, which its argument `r` names by default. A method without `!` " *
        "assigns names of its own" copying(:peek_default!)
    # A number that a default names stays as it was: the update has a copy. `out` is 2 * 3 + 3.
    @testset "a number given to such an argument changes the update's copy" begin
        s = compile_state_transition(S.resets_left_out, :twice!, (; x=1.0, out=0.0); outputs=(:out,))
        @test values(run!(s)) == (9.0,)
        @test values(transition!(prepare_julia(s))) == (9.0,)
    end
    # What the words advise is built, whatever the input holds.
    @testset "with `hints` for the caller's value the example of the input is not asked" begin
        s = compile_state_transition(S.hands_on_wider, :all!, (; result=(; mu=2.0, n=3.0), x=1.0, out=0.0); outputs=(:out,),
            hints=(; made=(; mu=0.0, n=0.0, var=0.0)))
        @test values(run!(s)) == (1.0,)
        @test values(transition!(prepare_julia(s))) == (1.0,)
    end
    # The same for a write of one field. Of `spread_of(3.0)`, which is `(; mu=6.0, n=3.0, var=9.0)`, the example of the
    # input `result` has `mu` and `n` alone. None of these tests was run where it was written. By reading its source,
    # 0.1.96 makes the value whole again without `var` after the write, and refuses `reads_own!`, where the value itself
    # has the name of the input: "has no field var". It builds `reads_one!` as here.
    shared(update; kw...) = compile_state_transition(S.shares_a_name, update, (; result=(; mu=2.0, n=3.0), x=3.0, out=0.0);
        outputs=(:out,), kw...)
    @testset "a value has its own fields, and not those of an input `result`: $update" for (update, expected) in (
            (:writes_one!, 12.0), (:writes_told!, 12.0), (:writes_own!, 12.0), (:reads_own!, 9.0), (:reads_one!, 9.0),
            (:reads_in_sum!, 18.0))
        s = shared(update)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # Where no line says the fields, the value cannot be made whole again from them. `hints` says them.
    of_opaque = (; bindings=(; opaque=u -> (; mu=2 * u, n=u, var=u * u)))
    told_fields = (; made=(; mu=0.0, n=0.0, var=0.0))
    @testset "a value of unknown fields is not made whole by the example of an input: $update" for update in
            (:writes_opaque!, :told_opaque!)
        @test_throws "the method writes a field of `made`, and `made` is read whole after that or returned. The build " *
            "does not know which fields `made` has: no line of the text says them, and the example of the input " *
            "`result` is that of another value with the same name. Say which fields `made` has with `hints`, as in " *
            "`hints=(; made=(; field=0.0))`" shared(update; of_opaque...)
        s = shared(update; of_opaque..., hints=told_fields)
        @test values(run!(s)) == (12.0,)
        @test values(transition!(prepare_julia(s))) == (12.0,)
    end
    @testset "nor is it spread by that example" begin
        @test_throws "`made` is not a named tuple whose fields are known here. Say which fields `made` has with `hints`, " *
            "as in `hints=(; made=(; field=0.0))`" shared(:spreads_opaque!; of_opaque...)
        s = shared(:spreads_opaque!; of_opaque..., hints=told_fields)
        @test values(run!(s)) == (19.0,)
        @test values(transition!(prepare_julia(s))) == (19.0,)
    end
    # An example that the author gives with `hints` says the fields of each value of that name, also of one that a method
    # without `!` or a free update has to itself while the state assigns the name too.
    @testset "`hints` say the fields of a routine's own value: $update" for (update, expected) in (
            (:fills_in_method!, 12.0), (:fills_in_free!, 12.0), (:spreads_in_free!, 19.0))
        s = shared(update; of_opaque..., hints=told_fields)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # No hint can go under the name of an input, so the words advise another name first.
    @test_throws "`result` is not a named tuple whose fields are known here. Give the value a name that no input has, as in " *
        "`drawn = f(x)`, also where a method returns it, and give its example by that name, `hints=(; drawn=...)`" shared(
            :spreads_named!; of_opaque...)
    # A condition that the build decides is not decided by that example either. By reading its source, 0.1.96 takes the arm
    # that is right for the input: `out` was -1.0 in the first of these. With `hints` it is the value's own 5.0.
    decided(update, result; x=3.0, kw...) = compile_state_transition(S.decides_by_name, update, (; result, x, out=0.0);
        outputs=(:out,), kw...)
    has_extra, no_extra = (; opaque=u -> (; mu=2 * u, extra=5.0)), (; mu=1.0, extra=nothing)
    fields_of_made = "Say which fields `made` has with `hints`, as in `hints=(; made=(; field=0.0))`"
    @testset "a condition is not decided by the example of an input `result`: $update" for
            (update, result, x, opaque, made, expected, asked, advice) in (
            (:of_field!, no_extra, 3.0, has_extra.opaque, (; mu=0.0, extra=0.0), 5.0,
                "whether `made.extra` is `nothing`", fields_of_made),
            (:of_choice!, no_extra, 3.0, has_extra.opaque, (; mu=0.0, extra=0.0), 5.0,
                "whether `made.extra` is `nothing`", fields_of_made),
            (:of_told!, no_extra, 3.0, has_extra.opaque, (; mu=0.0, extra=0.0), 5.0,
                "whether `made.extra` is `nothing`", fields_of_made),
            # The input has no field `extra` at all.
            (:of_field!, (; mu=1.0), 3.0, has_extra.opaque, (; mu=0.0, extra=0.0), 5.0,
                "whether `made.extra` is `nothing`", fields_of_made),
            (:of_size!, (; mu=1.0, extra=[1.0]), [1.0, 2.0, 3.0], u -> (; mu=1.0, extra=2 .* u), (; mu=0.0, extra=zeros(3)),
                12.0, "for a size of `made.extra`", fields_of_made),
            (:of_whole_size!, [1.0], [1.0, 2.0, 3.0], u -> 2 .* u, zeros(3), 12.0, "for a size of `made`",
                "Give an example of `made` with `hints`, as in `hints=(; made=zeros(3))`"),
            (:of_whole!, nothing, 3.0, u -> [u, 2 * u], zeros(2), 18.0, "whether `made` is `nothing`",
                "Give an example of `made` with `hints`, as in `hints=(; made=0.0)`"),
            (:of_type!, 2.0, 3.0, u -> [u, 2 * u], zeros(2), 9.0, "whether `made` is of the type `AbstractArray`",
                "Give an example of `made` with `hints`, as in `hints=(; made=0.0)`"))
        @test_throws "A condition asks $asked, and the build decides that. It does not know what `made` is: no line of the " *
            "text says it, and the example of the input `result` is that of another value with the same name. " *
            "$advice" decided(update, result; x, bindings=(; opaque))
        s = decided(update, result; x, bindings=(; opaque), hints=(; made))
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    @test_throws "A condition asks whether `result.extra` is `nothing`, and the build decides that. It does not know what " *
        "`result` is: no line of the text says it, and the example of the input `result` is that of another value with the " *
        "same name. Give the value a name that no input has" decided(:of_own!, no_extra; bindings=has_extra)
    # Beside a part that the run decides, too.
    @test_throws "A condition asks whether `made.extra` is `nothing`, and the build decides that" decided(:of_asked_part!,
        no_extra; bindings=has_extra, constants=(; fast=false, slow=true))
    # The example of `hints` answers, and the end of the build holds it against what the last line says.
    hinted(hints) = compile_state_transition(S.decides_by_hint, :go!, (; x=3.0, grid=[1.0, 1.0], out=0.0); outputs=(:out,),
        bindings=(; opaque=u -> [u, u]), hints)
    @test_throws "a line of the text was read by the example of `result` of the state, `Float64`, since a value that it " *
        "reads has that name and no layout of its own there, and another line says that the value is `2-element " *
        "Vector{Float64}`" hinted((; result=0.0))
    s = hinted((; result=0.0, made=zeros(2)))
    @test values(run!(s)) == (1.0,)
    @test values(transition!(prepare_julia(s))) == (1.0,)
    # Built as before: a condition that the build decides by another part of it, also as one part of a condition of the
    # run; one for which an equation says what the value is; and one that the run decides. In all but the third the value
    # has the fields of the input.
    @testset "a condition that does not ask it is built: $update" for (update, result, expected) in (
            (:of_switched_off!, (; mu=1.0, extra=1.0), 6.0), (:of_decided_part!, (; mu=1.0, extra=1.0), 6.0),
            (:of_answered!, (; mu=1.0, n=1.0, var=nothing), 9.0), (:of_number!, (; mu=1.0, extra=1.0), 6.0))
        s = decided(update, result; bindings=has_extra, constants=(; fast=false, slow=true))
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # A draw asks whether its argument is a stream, and does not give it the fields of the input. By reading its source,
    # 0.1.96 did, and `depth` was gone from `rng` after the draw.
    forking(update; kw...) = compile_state_transition(S.forks_a_stream, update,
        (; rng=random_stream(3), x=2.0, out=0.0, depth=0.0); outputs=(:depth,),
        bindings=(; fork=v -> (; random_stream(7)..., depth=v)), kw...)
    @testset "a stream has its own fields after a draw" begin
        @test_throws "the method writes a field of `rng`, and `rng` is read whole after that or returned. The build does " *
            "not know which fields `rng` has: no line of the text says them, and the example of the input `rng` is that of " *
            "another value with the same name. Give the value a name that no input has" forking(:by_input!)
        s = forking(:by_hint!; hints=(; forked=(; random_stream(7)..., depth=0.0)))
        @test values(run!(s)) == (2.0,)
        @test values(transition!(prepare_julia(s))) == (2.0,)
    end
    # A read of the fields alone needs no other field.
    @testset "the fields of such a value are read after a write of one" begin
        s = shared(:parts_of_opaque!; of_opaque..., hints=told_fields)
        @test values(run!(s)) == (3.0,)
        @test values(run!(shared(:parts_of_opaque!; of_opaque...))) == (3.0,)
    end
    # With `hints` the update of the state writes the caller's value. The free update is then refused in the words that
    # it has for a named tuple, which advise the same.
    @testset "with `hints` an update of a state writes the caller's named tuple" begin
        s = told_computed(:go!; hints=(; stats=(; mu=0.0, n=0.0)))
        @test isapprox_values(values(run!(s)), (0.0, (; mu=0.0, n=1.0)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (0.0, (; mu=0.0, n=1.0)))
    end
    @test_throws "`r = ...` in `reset_told!` gives another value to `r`, an argument that was told a named tuple or a " *
        "stream. A free update has every name that it assigns to itself, so the caller's value would stay as it is" told_computed(
            :free!; hints=(; stats=(; mu=0.0, n=0.0)))
    # What a function returned in the call can be `stats`, by its type, and `reset!` writes it.
    @test_throws written_unnamed("made!", "reset!") told_computed(:made!)
    # The free update `widen_told!` has the name `r` to itself, so its assignment writes nothing that it was told, and it is
    # built: `out` is 2 + 4 + 1 + 1. The same for a
    # named tuple that is written in the call, of which the build knows the fields: `out` is 5 + 1 + 1. By reading its
    # source, 0.1.96 refuses that one in the words "would name another record and leave the caller's as it is"; no
    # caller has this one.
    @testset "a free update takes a named tuple that the call made: $update" for (update, out) in
            ((:free_made!, 8.0), (:free_literal!, 7.0))
        s = told_computed(update)
        @test isapprox_values(values(run!(s)), (out, (; mu=2.0, n=1.0)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (out, (; mu=2.0, n=1.0)))
    end
    # Where nothing reads the name after the assignment, the older refusal speaks, and its words are true here.
    @test_throws "`forget!` assigns `r`, the name of one of its arguments, in `r = (; mu = 0.0, n = r.n)`, and nothing " *
        "else in it reads `r` after that" told_computed(:unread!)
    # The same assignment under a condition that the run decides. The name of the argument comes to stand for a named
    # tuple of the update's own when the method is built, whichever way the run goes, so the read after the `if` is of
    # a field of that one, which has no value where the run did not make the assignment. Plain Julia gives the `mu` of
    # what `moved_mean` returned there. So the line is refused, as it is for a value whose fields the build knows. By
    # reading its source, 0.1.96 refuses both texts too, in words that name no line; no run of it is on record.
    @testset "a named tuple under a condition of the run, for what a function returned in the call: $update" for (update, name) in
            ((:made_if!, "reset_if!"), (:free_made_if!, "reset_told_if!"))
        @test_throws "`r = ...` in `$name` gives `r` a named tuple under a condition or in a loop that the run decides. " *
            "The build knows no fields of the value that `r` has there, so `r` stands for a named tuple of the update's " *
            "own from that line on, and which fields `r` has is decided when the method is built; assign it before the " *
            "condition or the loop, or give the new value a name of its own" told_computed(update)
    end
    # A state that another state holds assigns the name of an input that it was given. With other fields than the named
    # tuple there has, the name would come to stand for a named tuple of the state's own, and the holder's would stay
    # as it is. It is refused in the same words where the holder's is one value and where it is a record.
    shrunk(state, update) = owned(state, update, (; stats=(; mu=1.0, n=3), out=0.0), (:out, :stats))
    @testset "a held state gives no other fields to an input that it was given: $update, the holder's as $held" for (held, state) in
            (("one value", S.holds_shrunk), ("a record", S.holds_shrunk_record)),
            (update, name, fields) in ((:fewer!, "shrink!", "(:mu,)"), (:more!, "grow!", "(:mu, :n, :extra)"))
        @test_throws "`a = ...` in `$name` gives a named tuple with the fields $fields to `a`, an input that the state was " *
            "given as a named tuple with the fields (:mu, :n). The value that it was given would stay as it is" shrunk(state, update)
    end
    # A named tuple that the line itself makes, given to a value that others read, has the fields of that value and
    # no others, in one set of words however the build holds the value. Written by the fields that both have, a field
    # that is not given would stay as it is and one more would be left out, without a word. First a field that is
    # written with a dot, `m.a = ...`, in the holder and in a free update that is handed the state.
    part(said, update, gives, rest; place=said, has="(:mu, :n)") = "`$said = ...` in `$update` gives a named tuple with " *
        "the fields $gives to `$place`, which holds a named tuple with the fields $has. The value would be written in " *
        "part: $rest. Give `$place` the fields that it has and no others, or assign the fields that change, as in " *
        "`$place.field = value`"
    stays, left = "`n` would stay as it is", "`extra` would be left out"
    @testset "a field written with a dot takes no other fields: $update, the holder's as $held" for
            (state, held) in ((S.sets_held, "one value"), (S.sets_held_record, "a record")),
            (update, said, gives, rest) in ((:fewer!, "m.a", "(:mu,)", stays), (:more!, "m.a", "(:mu, :n, :extra)", left),
                (:other!, "m.a", "(:mu, :extra)", "$stays, and $left"), (:handed!, "p.a", "(:mu,)", stays))
        at = update === :handed! ? "clear_mean_of!" : update
        @test_throws part(said, at, gives, rest) owned(state, update, (; stats=(; mu=1.0, n=3), out=5.0), (:out, :stats))
    end
    # Where an equation makes the value, the build asks it for the fields: the same are written, and others are refused in
    # the words above, with `hints` and without. It does not ask a function of `bindings`. There it cannot write the fields
    # one by one without `hints`, also where they are the same.
    opaquely(update; kw...) = compile_state_transition(S.holds_opaque, update, (; x=1.0, out=0.0); outputs=(:out, :stats),
        bindings=(; opaque=u -> (; mu=2 * u, n=u)), kw...)
    known_stats = (; hints=(; stats=(; mu=0.0, n=0.0)))
    @testset "a field written with a dot, which an equation makes: $said" for (said, s) in (
            ("the build asks the equation", computed_set(:same!)), ("`hints`", opaquely(:dotted!; known_stats...)))
        @test isapprox_values(values(run!(s)), (4.0, (; mu=4.0, n=1.0)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (4.0, (; mu=4.0, n=1.0)))
    end
    @test_throws "`m.a = ...` in `dotted!` gives a named tuple with the fields (:mu, :n) to `m.a`. The build does not know " *
        "that the value there is a named tuple with these fields, so it cannot write them there. Say which fields " *
        "`stats` has with `hints`, as in `hints=(; stats=(; field=0.0))`" opaquely(:dotted!)
    for hints in ((;), known_stats.hints)
        @test_throws part("m.a", "fewer!", "(:mu,)", stays) computed_set(:fewer!; hints)
    end
    # The same for a value of the state itself, assigned by its name in an update of the state: an input of the state
    # that is built, and a value that a held state has to itself and that its holder reads as `kept.a`.
    @testset "a value of the state takes no other fields by its name: $update" for (update, gives, rest) in
            ((:shrink!, "(:mu,)", stays), (:grow!, "(:mu, :n, :extra)", left))
        @test_throws part("a", update, gives, rest) owned(S.shrinks_mean, update, (; a=(; mu=1.0, n=3)), (:a,))
    end
    @testset "a value that a held state has to itself takes no other fields: $update" for (update, at, gives, rest) in
            ((:fewer!, "shrink!", "(:mu,)", stays), (:more!, "grow!", "(:mu, :n, :extra)", left))
        @test_throws part("a", at, gives, rest) owned(S.holds_own_shrunk, update, (; kept_a=(; mu=1.0, n=3), out=0.0),
            (:out, :kept_a))
    end
    # An equation of the held state or an update of it gives such a value, and the build asks either for the fields. So the
    # same fields are written, and the holder reads them by `m.a`. By reading its source, 0.1.96 gives 2.0 for all three:
    # the name came to stand for a named tuple of the state's own.
    @testset "a value that a held state has to itself takes the same fields: $update" for update in
            (:same!, :by_name!, :refilled!)
        s = remade(update)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # Other fields are refused, in the line that makes the named tuple and by a name.
    @testset "a value that a held state has to itself takes no other fields, with `hints` as $hints" for hints in ((;), known_a)
        @test_throws part("a", "blank_fewer!", "(:mu,)", stays) remade(:fewer!; hints)
        @test_throws "`a = part` in `blank_fewer_named!` gives `a` a named tuple with the fields (:mu,), and `a` holds a " *
            "named tuple with the fields (:mu, :n)" remade(:fewer_by_name!; hints)
        # A field that is fixed when the method is built is no value that the run can write there.
        @test_throws "`a = ...` in `blank_fixed!` gives `a` a named tuple in which `n` is fixed when the method is built. " *
            "The state that holds this one reads `a` as a value of the run, and would read the old one. Give the new value " *
            "a name of its own" remade(:fixed!; hints)
    end
    # And a value that is no named tuple takes none: the holder would read the number.
    @test_throws "`twice = ...` in `blank_number!` gives a named tuple with the fields (:mu,) to `twice`, which holds no " *
        "named tuple. The state that holds this one would read the old value. Give the named tuple a name of its own" remade(
            :number!)
    # The same in a state that no other holds, for a name that an equation of the state makes or reads. By reading its
    # source, 0.1.96 let such a name stand for a named tuple of its own from the line on, and gave the equations and the
    # other methods the old value. The values are those of plain Julia, where an equation follows what it reads.
    following(update; state=S.follows_made, outputs=(:out,), kw...) = compile_state_transition(state, update,
        state === S.follows_made ? (; x=1.0, n=2, out=0.0) : (; x=1.0, out=0.0); outputs, kw...)
    known_pair = (; hints=(; a=(; mu=0.0, n=0.0)))
    # The build knows no shape for one number that a function makes of a named tuple, as `b = mean_of(a)`, nor for an array
    # or a named tuple inside another one that a function returns. `hints` give an example of each.
    known_mean = (; hints=(; b=0.0))
    known_both = (; hints=(; known_pair.hints..., known_mean.hints...))
    known_nest = (; hints=(; nest=(; part=(; mu=0.0, n=0.0), n=0.0)))
    known_nest_and_mean = (; hints=(; known_nest.hints..., c=0.0))
    known_lengths = (; hints=(; a=(; mu=zeros(2), n=0.0), long=zeros(3)))
    @testset "a name that an equation makes takes a named tuple: $update" for (update, expected) in (
            (:written!, 0.0), (:named!, 0.0), (:of_field!, 0.0), (:called!, 0.0), (:given_before!, 0.0), (:in_loop!, 2.0),
            (:read_before!, 2.0), (:itself!, 1.0), (:given_after!, 5.0), (:by_field!, 0.0), (:own_name!, 2.0),
            (:kept_field!, 2.0), (:kept_by_field!, 2.0), (:arms!, 5.0), (:arms_whole!, 5.0), (:arms_turned!, 5.0),
            (:moves!, 4.0), (:moves_by_field!, 4.0), (:moves_equation!, 4.0), (:moves_loop!, 3.0),
            (:moved_and_written!, 5.0), (:moved_and_given!, 3.0), (:given_between!, 1.0), (:given_first!, 2.0),
            (:swapped!, 21.0), (:under_if!, 0.0), (:not_under_if!, 2.0), (:by_entry!, 0.0), (:fewer_own!, 2.0),
            (:number_own!, 4.5)), kw in (known_mean, known_both)
        s = following(update; kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    @testset "two such names, and a named tuple inside another: $update" for (state, update, expected, kw) in (
            (S.follows_twice, :by_field!, 0.0, (;)), (S.follows_twice, :chain!, 0.0, (;)),
            (S.follows_twice, :chain_turned!, 1.0, (;)), (S.follows_twice, :chain_and_field!, 10.0, (;)),
            (S.follows_nest, :deep!, 1.0, known_nest), (S.follows_nest, :deep_moved!, 221.0, known_nest_and_mean),
            (S.follows_nest, :literal!, 0.0, known_nest), (S.follows_two_means, :longer_own!, 6.0, known_lengths),
            (S.follows_mean_alone, :integer!, 0.0, (;)))
        s = following(update; state, kw...)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # The caller gets both, the name and what an equation makes of it.
    @testset "the caller asks for `a` and `b`" for kw in (known_mean, known_both)
        s = following(:clear_a!; outputs=(:a, :b), kw...)
        @test values(run!(s)) == ((; mu=0.0, n=1.0), 0.0)
        @test values(transition!(prepare_julia(s))) == ((; mu=0.0, n=1.0), 0.0)
    end
    # What another method of the build reads, and the same method in its next call.
    @testset "several methods of one build share the value" for kw in (known_mean, known_both)
        built = ReactiveKernelMethods.kernel_method(ReactiveKernelMethods.MethodSource(; inputs=(; x=1.0, n=2, out=0.0), kw...),
            S.follows_made, (:clear_a!, :see_b!, :see_and_clear!))
        # `out` after these methods have run, one after the other, on one state.
        function out_after(called...)
            quantities = built.clear_a!.graph.quantities
            kept_state = MethodState(built.clear_a!.graph, Any[nothing for _ in quantities], falses(length(quantities)))
            assign!(kept_state, (:x, :n, :out), (1.0, 2, 0.0))
            foreach(name -> run!(kept_state, built[name]), called)
            read!(kept_state, :out)
        end
        @test out_after(:see_b!) == 2.0
        @test out_after(:clear_a!, :see_b!) == 0.0
        @test out_after(:see_and_clear!) == 2.0
        @test out_after(:see_and_clear!, :see_and_clear!) == 0.0
    end
    # The same where only the methods of the build give the name and read it. `in_turn` gives `out` after the methods `called`
    # have run on one state, one after the other. The values are those of plain Julia. By reading its source, 0.1.96 let the
    # name stand for a named tuple of its own from `clear!` on, and a method built before it read the value of `first!`.
    known_kept = (; hints=(; kept=(; mu=0.0, n=0.0)))
    keeps(entries; bindings=(;), kw...) = ReactiveKernelMethods.kernel_method(ReactiveKernelMethods.MethodSource(;
        inputs=(; x=1.0, out=5.0), kw...), S.keeps_moments, entries; bindings)
    function in_turn(built, called...)
        graph = first(built).graph
        kept_state = MethodState(graph, Any[nothing for _ in graph.quantities], falses(length(graph.quantities)))
        assign!(kept_state, (:x, :out), (1.0, 5.0))
        foreach(name -> run!(kept_state, built[name]), called)
        read!(kept_state, :out)
    end
    of_opaque_kept = (; known_kept..., bindings=(; opaque=u -> (; mu=u + 1.0, n=u)))
    @testset "methods of one build share a name that no equation has: $gives, $clears, $kw" for (gives, kw) in
            ((:first!, (;)), (:first!, known_kept), (:drawn!, of_opaque_kept)), clears in (:clear!, :clear_named!, :clear_if!)
        # The order in which the methods are built says nothing of the order in which they run.
        for entries in ((gives, clears, :see!), (gives, :see!, clears), (:see!, gives, clears))
            built = keeps(entries; kw...)
            @test in_turn(built, gives, :see!) == 2.0
            @test in_turn(built, gives, clears, :see!) == 0.0
            @test in_turn(built, gives, clears, gives, :see!) == 2.0
        end
        built = keeps((gives, :see_and_clear!); kw...)
        @test in_turn(built, gives, :see_and_clear!) == 2.0
        @test in_turn(built, gives, :see_and_clear!, :see_and_clear!) == 0.0
    end
    # A name that has a named tuple from its first line on is built as before.
    @testset "a name that only takes named tuples: $entries" for entries in
            ((:clear!, :see!), (:clear_named!, :see!), (:clear!, :clear_named!, :see!))
        @test in_turn(keeps(entries), first(entries), :see!) == 0.0
    end
    @testset "a name that an earlier method of the build has as another value" begin
        @test_throws part("kept", "fewer!", "(:mu,)", stays) keeps((:first!, :see!, :fewer!))
        @test_throws part("kept", "fewer!", "(:mu,)", stays) keeps((:first!, :fewer!); known_kept...)
        @test_throws "`kept = ...` in `clear!` gives a named tuple with the fields (:mu, :n) to `kept`, which holds no named " *
            "tuple. Another method of this build gives or reads `kept` as one value, so `kept` cannot come to stand for one. " *
            "Give the named tuple a name of its own" keeps((:number!, :clear!))
        # A name that has a named tuple from its first line on takes no result of a function. In the other order it is built.
        @test_throws "`kept = moments_of(x)` in `first!` gives one value to `kept`, which holds a named tuple with the " *
            "fields (:mu, :n)" keeps((:clear!, :first!, :see!))
        # The build cannot ask a function of `bindings`. With the `hints` that the words ask for the methods are built above.
        @test_throws "Say which fields `kept` has with `hints`, as in `hints=(; kept=(; field=0.0))`" keeps((:drawn!, :clear!);
            of_opaque_kept.bindings)
    end
    # The line gives `kept` to a held state, which reads it by a name of its own.
    @testset "a name that is given to a held state" begin
        s = following(:clear_kept!; state=S.gives_mean)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # Other fields are refused in the words that a held state gets. By reading its source, 0.1.96 built
    # `blank_fewer!` of a state that no other holds, and gave `a` as what the name stood for, `(; mu=0.0)`.
    remade_alone(update; kw...) = compile_state_transition(S.remakes_mean, update, (; x=1.0); outputs=(:a,),
        constants=(; table=(; rounds=3)), kw...)
    @testset "a name that an equation makes takes no other fields, with `hints` as $(kw)" for kw in ((;), known_pair)
        @test_throws part("a", "blank_fewer!", "(:mu,)", stays) remade_alone(:blank_fewer!; kw...)
        @test_throws part("a", "fewer!", "(:mu,)", stays) following(:fewer!; kw...)
        @test_throws "`a = new` in `fewer_named!` gives `a` a named tuple with the fields (:mu,), and `a` holds a named " *
            "tuple with the fields (:mu, :n)" following(:fewer_named!; kw...)
        @test_throws "`a = rows[...]` in `fewer_entry!` gives `a` a named tuple with the fields (:mu,), and `a` holds a " *
            "named tuple with the fields (:mu, :n)" following(:fewer_entry!; kw...)
        @test_throws "`a = ...` in `blank_fixed!` gives `a` a named tuple in which `n` is fixed when the method is built. An " *
            "equation of the state makes or reads `a`, or a state that it holds reads it, so `a` takes values of the run " *
            "alone. Give the new value a name of its own" remade_alone(:blank_fixed!; kw...)
    end
    @test_throws part("nest", "fewer!", "(:mu,)", stays; place="nest.part") following(:fewer!; state=S.follows_nest,
        known_nest...)
    @testset "a name that an equation gives a number takes no named tuple: $name" for (update, name) in
            ((:number!, "tripled"), (:function_number!, "b"))
        @test_throws "`$name = ...` in `$update` gives a named tuple with the fields (:mu,) to `$name`, which holds no named " *
            "tuple. An equation of the state makes or reads `$name`, or a state that it holds reads it, so `$name` cannot " *
            "come to stand for one. Give the named tuple a name of its own" following(update; known_mean...)
    end
    # The same inside the named tuple: the words name the field.
    decided = "Which of the two it holds is decided when the method is built. Give the new named tuple a name of its own"
    @test_throws "`nest = ...` in `number_inside!` gives one value to `nest.part`, which holds a named tuple with the " *
        "fields (:mu, :n). $decided" following(:number_inside!; state=S.follows_nest, known_nest...)
    @test_throws "`a = ...` in `named_inside!` gives a named tuple with the fields (:lo,) to `a.mu`, which holds one " *
        "value. $decided" following(:named_inside!; state=S.follows_mean_alone)
    drawn_inside(update; hints=(;)) = following(update; state=S.follows_opaque_part,
        bindings=(; opaque=u -> (; mu=3 * u, n=u)), hints=(; known_nest.hints..., hints...))
    unknown_inside(update) = "`nest = ...` in `$update` gives one value to `nest.part`, which holds a named tuple with the " *
        "fields (:mu, :n). The build does not know the fields of that value, so it cannot write them there. "
    @test_throws unknown_inside("inside!") * "Give the value a name that no input has, as in `drawn = f(x)`, also where a " *
        "method returns it, and give its example by that name, `hints=(; drawn=...)`" drawn_inside(:inside!)
    @test_throws unknown_inside("inside_named!") * "Say which fields `drawn` has with `hints`, as in " *
        "`hints=(; drawn=(; field=0.0))`" drawn_inside(:inside_named!)
    @testset "the named tuple inside has a name, and `hints` say its fields" begin
        s = drawn_inside(:inside_named!; hints=(; drawn=(; mu=0.0, n=0.0)))
        @test values(run!(s)) == (3.0,)
        @test values(transition!(prepare_julia(s))) == (3.0,)
    end
    # An array of another length is Julia's value at `run!`. Compiled Julia has an array of the length of before for it.
    @testset "a field takes an array of another length" begin
        s = following(:longer!; state=S.follows_two_means, known_lengths...)
        @test values(run!(s)) == (3.0,)
        @test_throws DimensionMismatch transition!(prepare_julia(s))
    end
    # A tuple with a named tuple inside is no value that the build writes into the one place. By reading its source, 0.1.96
    # gave the mean of before the call, 2.0, where Julia gives 5.0.
    with_pair(update; kw...) = compile_state_transition(S.follows_pair, update,
        (; x=1.0, left=(; mu=0.0, n=1.0), right=(; mu=0.0, n=1.0), out=0.0); outputs=(:out,), kw...)
    @test_throws "`pair = p` in `take!` gives `pair` a tuple with a named tuple inside. An equation of the state makes or " *
        "reads `pair`, or a state that it holds reads it, so `pair` cannot come to stand for one. Give the tuple a name of " *
        "its own" with_pair(:from_call!)
    # Nor does a name that holds one value take it under a condition or in a loop of the run.
    @test_throws "`made = p` in `take_if!` gives `made` a tuple with a named tuple inside under a condition or in a loop " *
        "that the run decides, where `made` holds one value. `made` would stand for the tuple from that line on, whichever " *
        "way the run goes: which of the two a name stands for is decided when the method is built. Give the new value a " *
        "name of its own" with_pair(:under_if!)
    @testset "the tuple has a name of its own" begin
        # Two functions of the state give `pair` and `b` with a tuple between them, and `hints` say their shapes.
        s = with_pair(:own_name!; hints=(; pair=((; mu=0.0, n=0.0), (; mu=0.0, n=0.0)), b=0.0))
        @test values(run!(s)) == (7.0,)
        @test values(transition!(prepare_julia(s))) == (7.0,)
    end
    # The build does not ask a function of `bindings`, and a name that an equation or a held state only reads has nothing
    # to ask.
    @testset "a name of which the build finds no fields: $line" for (line, name, fields, build, hints, expected) in (
            ("`a = ...` in `written!`", "a", "(:mu, :n)", (; kw...) -> following(:written!; state=S.follows_opaque,
                bindings=(; opaque=u -> (; mu=2 * u, n=u)), kw...), known_pair.hints, 0.0),
            ("`fresh = ...` in `first!`", "fresh", "(:mu, :n)", (; kw...) -> following(:first!; state=S.follows_first, kw...),
                (; fresh=(; mu=0.0, n=0.0)), 2.0),
            ("`kept = ...` in `first_kept!`", "kept", "(:mu, :n)", (; kw...) -> following(:first_kept!; state=S.gives_mean,
                kw...), (; kept=(; mu=0.0, n=0.0)), 3.0))
        @test_throws "$line gives a named tuple with the fields $fields to `$name`. The build does not know that the value " *
            "there is a named tuple with these fields, so it cannot write them there. Say which fields `$name` has with " *
            "`hints`, as in `hints=(; $name=(; field=0.0))`" build()
        s = build(; hints)
        @test values(run!(s)) == (expected,)
        @test values(transition!(prepare_julia(s))) == (expected,)
    end
    # With these `hints` the fields can be written one by one too.
    @testset "a field of a value that a function of `bindings` gives" begin
        s = following(:by_field!; state=S.follows_opaque, bindings=(; opaque=u -> (; mu=2 * u, n=u)), known_pair...)
        @test values(run!(s)) == (0.0,)
        @test values(transition!(prepare_julia(s))) == (0.0,)
    end
    # An entry of a bank goes into a name that had a value before the line, or that is an argument, as any other named tuple
    # does. By reading its source, 0.1.96 let the name stand for the entry alone from the line on: what the caller held
    # stayed as it was, and in a loop each round read the first value, without a word. The values are those of plain Julia,
    # with `x = 1.0`, `stats.mu = 1.0` and `made.mu = 2.0` at the start.
    entry_inputs = (; stats=(; mu=1.0, n=1.0), x=1.0, n=3, out=0.0)
    entry_into(update; x=1.0, kw...) = compile_state_transition(S.takes_entries, update, (; entry_inputs..., x);
        outputs=(:out, :stats), kw...)
    known_made = (; hints=(; made=(; mu=0.0, n=0.0)))
    @testset "an entry of a bank goes to what the argument was told: $update" for (update, out, mu) in (
            (:of_input!, 10.0, 0.0), (:computed_of_input!, 11.0, 0.5), (:rounds_of_input!, 22.0, 9.0),
            (:of_equation!, 10.0, 1.0), (:cleared!, 0.0, 1.0), (:computed_of_equation!, 11.0, 1.0),
            (:under_if!, 11.0, 1.0), (:rounds_of_equation!, 23.0, 1.0))
        s = entry_into(update; known_made...)
        @test values(run!(s)) == (out, (; mu, n=1.0))
        @test values(transition!(prepare_julia(s))) == (out, (; mu, n=1.0))
    end
    @testset "an entry of a bank under a condition that the run does not take" begin
        s = entry_into(:under_if!; x=-1.0, known_made...)
        @test first(values(run!(s))) == 6.0
        @test first(values(transition!(prepare_julia(s)))) == 6.0
    end
    # Without `hints` the build does not know at the call that `made` is a named tuple, and refuses the line in the words
    # that it has for `r = (; ...)`.
    @testset "an entry of a bank for an argument of unknown fields: $update" for (update, name, fields) in (
            (:of_equation!, "take!", "(:mu, :n)"), (:computed_of_equation!, "take_computed!", "(:n, :mu)"),
            (:under_if!, "take_if!", "(:mu, :n)"), (:rounds_of_equation!, "take_rounds!", "(:mu, :n)"),
            (:fewer_of_equation!, "take_fewer!", "(:mu,)"))
        @test_throws "`r = ...` in `$name` gives a named tuple with the fields $fields to `r`, an argument that was told " *
            "`made`. The build does not know that the value there is a named tuple with these fields, so `r` would stand " *
            "for a named tuple of the update's own, and the caller's value would stay as it is. Say which fields `made` " *
            "has with `hints`" entry_into(update)
    end
    @test_throws "`clear_by_entry!` assigns `r`, the name of one of its arguments, in `r = rows[1]`, and nothing else in " *
        "it reads `r` after that" entry_into(:cleared!)
    @testset "an entry of a bank with other fields than the argument was told: $update" for update in
            (:fewer_of_input!, :fewer_of_equation!)
        @test_throws "`r = ...` in `take_fewer!` gives a named tuple with the fields (:mu,) to `r`, an argument that was " *
            "told a named tuple with the fields (:mu, :n). The caller's value would stay as it is" entry_into(update;
                known_made...)
    end
    # Built before as now: nobody else holds the value, or the line stands in no loop.
    @testset "an entry of a bank for a name of the method's own: $update" for (update, out) in (
            (:own_after!, 9.0), (:own_rounds_named!, 14.0), (:copy_of_value!, 9.0), (:other_of_value!, 6.0))
        s = entry_into(update)
        @test values(run!(s)) == (out, (; mu=1.0, n=1.0))
        @test values(transition!(prepare_julia(s))) == (out, (; mu=1.0, n=1.0))
    end
    @test_throws written_unnamed("of_result!", "take!") entry_into(:of_result!)
    @testset "a name that holds one value takes no entry in a loop of the run: $update" for (update, name) in
            ((:own_rounds!, "own_rounds!"), (:rounds_of_value!, "rounds_by_value"))
        @test_throws "`kept = rows[...]` in `$name` gives `kept` a named tuple under a condition or in a loop that the run " *
            "decides, where `kept` holds one value. `kept` would stand for the named tuple from that line on, whichever " *
            "way the run goes: which of the two a name stands for is decided when the method is built. Let `kept` hold " *
            "named tuples alone: give the one value another name, as `kept_made`, and write `kept = (; mu=kept_made.mu, " *
            "n=kept_made.n)`. Or give the new value a name of its own" entry_into(update)
    end
    # The same where the one value is an entry itself.
    @test_throws "`kept = ...` in `number_first` gives `kept` a named tuple under a condition or in a loop that the run " *
        "decides, where `kept` holds one value" entry_into(:number_of_value!)
    # With `hints` the build knows that the method is given a named tuple, and refuses the line for every new value.
    @test_throws "`r = ...` in `own_copy` gives another value to the name of an argument that holds a named tuple or a " *
        "stream. Give the new value a name of its own" entry_into(:copy_of_value!; known_made...)
    @testset "an entry of a bank for an input that the build holds as one value" begin
        entry_in_input(update) = owned(S.puts_entry_in_input, update, (; stats=(; mu=1.0, n=3.0), out=0.0), (:out, :stats))
        s = entry_in_input(:whole!)
        @test values(run!(s)) == (0.5, (; mu=0.5, n=3.0))
        @test values(transition!(prepare_julia(s))) == (0.5, (; mu=0.5, n=3.0))
        @test_throws "cannot assign a record to the input stats here" entry_in_input(:fewer!)
    end
    # By reading its source, 0.1.96 read the index again for each field: the first call of `by_place!` gave 5.0 for `out`.
    @testset "every field of an entry comes from one place" begin
        rows = [(; next=1, mu=5.0), (; next=0, mu=7.0)]
        walk(node, out) = (node = rows[node.next+1]; (node, node.mu))
        walked = two_plain_calls(walk, (; next=1, mu=0.0), 0.0)
        @test walked == (((; next=0, mu=7.0), 7.0), ((; next=1, mu=5.0), 5.0))
        function three_rounds(node, out)
            for _ in 1:3
                node = rows[node.next+1]
                out = 10 * out + node.mu
            end
            node, out
        end
        @testset "$update" for (update, go) in ((:by_place!, walk), (:by_sum!, walk), (:by_whole!, walk),
                (:by_rounds!, three_rounds))
            # The build knows no shape for a number that a function makes of a named tuple.
            @test two_calls(S.walks_by_place, update, (; node=(; next=1, mu=0.0), out=0.0), (:node, :out);
                hints=(; whole=1)) == two_plain_calls(go, (; next=1, mu=0.0), 0.0)
        end
        @test two_calls(S.walks_by_field, :by_field!, (; next=2, mu=0.0, out=0.0), (:next, :mu, :out)) ==
            ((1, 7.0, 7.0), (2, 5.0, 5.0))
    end
    # A name that holds a named tuple takes no one value: with one field, that field would take the value whole, and with
    # more the run would stop in words that name no line of the text.
    puts_one(update; x=1.0) = owned(S.puts_one, update, (; x, v=[4.0, 5.0], k0=true, out=0.0), (:out,))
    puts_in_input(update) = owned(S.puts_one_in_input, update, (; x=1.0, stats=(; mu=6.0, n=3.0), out=0.0), (:out, :stats))
    puts_results(update, want) = compile_state_transition(S.puts_results, update, (; x=0.5, rate=1.5, out=0.0);
        bindings=(; curve=PureKernel(S.exponential; have=(:x, :rate), want)), outputs=(:out,))
    unknown_there = "The build does not know the fields of that value, so it cannot write them there."
    one_value(line, name, fields, made, advised) = "$line gives one value to `$name`, which holds a named tuple with the " *
        "fields $fields. $unknown_there Give the value a name of its own, as `$made`, and where it is a named tuple with " *
        "these fields, write `$name = $advised`"
    @testset "a name that holds a named tuple takes no one value: $update" for (update, line) in (
            (:one_field!, "`t = less_of(x)` in `one_field!`"), (:again!, "`t = less_of(x)` in `result_first!`"),
            (:number!, "`t = -x` in `number!`"), (:in_arm!, "`t = k0 ? less_of(x) : moments_of(x)` in `in_arm!`"),
            (:literal!, "`t = 1.0` in `literal!`"), (:entry!, "`t = v[1]` in `entry!`"),
            (:one_of_two!, "`(t, k) = (less_of(x), 1.0)` in `one_of_two!`"),
            (:in_free!, "`t = less_of(x)` in `puts_one_free!`"))
        @test_throws one_value(line, "t", "(:mu,)", "t_made", "(; mu=t_made.mu)") puts_one(update)
    end
    # Where the build decides the choice, the words name its arm.
    @test_throws one_value("the arm `less_of(x)` of `t = k0 ? less_of(x) : moments_of(x)` in `in_arm!`", "t", "(:mu,)",
        "t_made", "(; mu=t_made.mu)") compile_state_transition(S.puts_one, :in_arm!, (; x=1.0, v=[4.0, 5.0], out=0.0);
        outputs=(:out,), constants=(; k0=true))
    @test_throws "`t = made` in `by_name!` gives one value to `t`, which holds a named tuple with the fields (:mu,). " *
        "$unknown_there Where `made` is a named tuple with these fields, write `t = (; mu=made.mu)`" puts_one(:by_name!)
    @test_throws "`less_of(u)` in `picked` is one value, in a place that holds a named tuple with the fields (:mu,). " *
        "$unknown_there Give the value a name of its own, as `made = less_of(u)`, and where it is a named tuple with " *
        "these fields, write `(; mu=made.mu)` in its place" puts_one(:two_returns!)
    puts_in_state(update) = owned(S.puts_one_in_state, update, (; x=1.0, sum_a=0.0, out=0.0), (:out,))
    @test_throws "`a = less_of(x)` in `whole!` gives one value to `a`, a state with the fields (:total" puts_in_state(:whole!)
    @test_throws one_value("`t = moments_of(x)` in `two_fields!`", "t", "(:mu, :n)", "t_made",
        "(; mu=t_made.mu, n=t_made.n)") puts_one(:two_fields!)
    @test_throws one_value("`pair.low = less_of(x)` in `with_dot!`", "pair.low", "(:mu,)", "low_made",
        "(; mu=low_made.mu)") puts_one(:with_dot!)
    @test_throws one_value("`stats = moments_of(x)` in `replaced!`", "stats", "(:mu, :n)", "stats_made",
        "(; mu=stats_made.mu, n=stats_made.n)") puts_in_input(:replaced!)
    @test_throws one_value("`r = curve(x, rate)` in `number!`", "r", "(:value,)", "r_made",
        "(; value=r_made.value)") puts_results(:number!, :value)
    # Where the build makes the line of a part of the author's statement, the words say the statement.
    says(update; x=1.0, constants=(; k0=false, family=(; scale=:low))) = compile_state_transition(S.says_the_statement, update,
        (; x, values=(; low=3.0, high=4.0), part=nothing, out=0.0); outputs=(:out,), constants)
    one_fixed = "takes a record with other fields under a condition or in a loop that the run decides, and one of the two " *
        "values there is fixed when the method is built, as `nothing`, or has a part that is. Which of the two stands there " *
        "is decided when the method is built. Give that place values of the run alone"
    @testset "the words say the author's statement: $update" for (update, words) in (
            (:fixed_field!, one_value("`t = less_of(values[family.scale])` in `fixed_field!`", "t", "(:mu,)", "t_made",
                "(; mu=t_made.mu)")),
            (:name_in_arm!, "the arm `made` of `t = k0 ? less_of(x) : made` in `name_in_arm!` gives one value to `t`, which " *
                "holds a named tuple with the fields (:mu,). $unknown_there Where `made` is a named tuple with these fields, " *
                "write `t = (; mu=made.mu)`"),
            (:name_if_absent!, "the arm `made` of `t = isnothing(part) ? made : less_of(x)` in `name_if_absent!` gives one " *
                "value to `t`, which holds a named tuple with the fields (:mu,). $unknown_there Where `made` is a named tuple " *
                "with these fields, write `t = (; mu=made.mu)`"),
            (:fields!, one_value("`(; t, k) = less_and_same(x)` in `fields!`", "t", "(:mu,)", "t_made", "(; mu=t_made.mu)")),
            (:late!, "`return (; mu = 2u)` in `late` gives a named tuple with the fields (:mu,) under a condition or in a " *
                "loop that the run decides, in a place that holds one value. Which of the two stands there is decided when " *
                "the method is built. Give the one value a name of its own, as `made`, and where it is a named tuple with " *
                "these fields, write `(; mu=made.mu)` in its place"),
            (:apart!, "`return (; mu = 2u, n = u)` in `apart` gives a value with the fields (:mu, :n) under a condition or in " *
                "a loop that the run decides, in a place that holds one with the fields (:mu,). Which fields the value there " *
                "has is decided when the method is built. Give that place values with the same fields alone"),
            (:absent!, "a value of `return gone` in `absent` takes nothing in an update, as a name, as an argument of a call " *
                "or as a field of a named tuple, and nothing is fixed when the method is built: that is not taken yet. A name " *
                "holds such a value where an equation of the state gives it, or as a parameter with the default `nothing` " *
                "that the call leaves out. Leave the argument or the field out, or ask where the value is read what decided it"),
            (:shifted!, "a value of `return (; mu = 2u, shift = u)` in `shifted` $one_fixed"),
            (:shifted_last!, "a value of `return (; mu = 2u, shift = gone)` in `shifted_last` $one_fixed"),
            (:ends_apart!, "`return (; ends = 2u, n = u)` in `ends_apart` gives one value in `ends` under a condition or in a " *
                "loop that the run decides, in a place that holds a named tuple with the fields (:low,) there. Which of the " *
                "two stands there is decided when the method is built. Give that place values with the same fields alone"),
            (:below!, "no reactive fields declared for mine_part_low (accessed .high)"))
        said = try
            says(update)
            "a method was built"
        catch err
            err isa ArgumentError ? err.msg : rethrow()
        end
        @test said == words
    end
    # What the words advise is built, also in an update that a method calls twice. So is the update that begins with the
    # one value, where it runs once, and the call that names its results.
    @testset "the one value has another name than the named tuple: $(first(case))" for case in (
            ("local", puts_one(:made_first!), (-2.0,)), ("twice", puts_one(:made_twice!), (-4.0,)),
            ("by the name that it has", puts_one(:by_its_name!), (-2.0,)),
            ("returned", puts_one(:two_returns_made!), (2.0,)), ("returned, the other", puts_one(:two_returns_made!; x=-1.0), (2.0,)),
            ("returned first", says(:late_made!), (-2.0,)), ("returned second", says(:late_made!; x=-1.0), (-2.0,)),
            ("a field of the run in each", says(:shifted_made!), (2.0,)), ("the other", says(:shifted_made!; x=-1.0), (-3.0,)),
            ("fields inside in each", says(:ends_made!), (2.0,)), ("fields inside, the other", says(:ends_made!; x=-1.0), (1.0,)),
            ("a field of a state", puts_in_state(:by_field!), (-2.0,)),
            ("with a dot", puts_one(:made_with_dot!), (-1.0,)), ("first value", puts_one(:result_first!), (-1.0,)),
            ("input", puts_in_input(:made_first!), (2.0, (; mu=2.0, n=1.0))),
            ("named results", puts_results(:results_again!, (; value=:value, slope=:slope)), (exp(1.5),)))
        _, s, expected = case
        @test values(run!(s)) == expected
        @test values(transition!(prepare_julia(s))) == expected
    end
    # A first value is no other value of the name, unless an equation of the state reads it. With `hints` the value is
    # written, and what the equation gives follows it.
    read_fresh(; hints=(;)) = compile_state_transition(S.holds_reading, :begun!, (; x=1.0, out=5.0); outputs=(:out,), hints)
    @test_throws "`fresh = ...` in `first_value!` gives a named tuple with the fields (:mu,) to `fresh`. The build does not " *
        "know that the value there is a named tuple with these fields, so it cannot write them there. Say which fields " *
        "`m_fresh` has with `hints`, as in `hints=(; m_fresh=(; field=0.0))`" read_fresh()
    @testset "a first value that an equation reads is written where `hints` says its fields" begin
        s = read_fresh(; hints=(; m_fresh=(; mu=0.0)))
        @test values(run!(s)) == (6.0,)
        @test values(transition!(prepare_julia(s))) == (6.0,)
    end
    # And for a named tuple inside the one that is given: the words name the place.
    @test_throws part("box", "fewer!", "(:x,)", "`y` would stay as it is"; place="box.inner", has="(:x, :y)") owned(
        S.tuple_in_a_tuple, :fewer!, (; box=(; inner=(; x=1.0, y=2.0), n=3.0), out=0.0), (:out, :box))
    # The same state held twice, the second given the value that the first has as its own. The two have the same
    # names in their records, and each is asked by its own: `a` is given in `lent`.
    @test_throws "`a = ...` in `shrink!` gives a named tuple with the fields (:mu,) to `a`, an input that the state was " *
        "given as a named tuple with the fields (:mu, :n). The value that it was given would stay as it is" owned(
            S.holds_shrunk_twice, :fewer!, (; kept_a=(; mu=1.0, n=3), out=0.0), (:out, :kept_a))
    # The same where the second is given the first's value with a dot, `shrinks_mean(kept.a)`. The dot reads the
    # quantity that the name `kept_a` names, so the text is asked in the same words.
    @test_throws "`a = ...` in `shrink!` gives a named tuple with the fields (:mu,) to `a`, an input that the state was " *
        "given as a named tuple with the fields (:mu, :n). The value that it was given would stay as it is" owned(
            S.holds_shrunk_dotted, :fewer!, (; kept_a=(; mu=1.0, n=3), out=0.0), (:out, :kept_a))
    # With the dot above the line that makes `kept` a state, `kept` is no state where `kept.a` is read. By the name the
    # order of the two lines does not matter. With the dot the text is refused, in words that say both ways out. A
    # wrong build would read a field of another value under the name `kept`, and `lent` would be given that.
    @test_throws "`kept.a` is read above the line `kept = ...` that makes `kept` a state held here. There `kept` is no " *
        "state yet, so the dot would read a field of another value under the name `kept`, and not the state's. Write " *
        "`kept = ...` above the first line that reads a field of it, or name the state's value itself, as in `kept_a`" owned(
            S.holds_shrunk_dotted_above, :fewer!, (; kept_a=(; mu=1.0, n=3), out=0.0), (:out, :kept_a))
    # The words give the name `kept_a` only where that names the state's value. Where the line gives the state its
    # `a`, as `kept = shrinks_mean(stats)` does, `kept_a` would be a value that nothing has, so the words end with the
    # order of the lines.
    @test_throws r"Write `kept = \.\.\.` above the first line that reads a field of it$" owned(
        S.holds_shrunk_dotted_given, :fewer!, (; stats=(; mu=1.0, n=3), out=0.0), (:out, :stats))
    # Nor do they give it for a value that is no input of the state, as `seen`, which an update of `noted` gives. Not
    # every such name is one that the text can read as `kept_seen`: the name of a state or a phase point that the state
    # holds is none, and a name that `constants` has is the constant.
    @test_throws r"Write `kept = \.\.\.` above the first line that reads a field of it$" owned(
        S.holds_noted_dotted_above, :go!, (; sum_a=1.0, x=2.0, out=0.0), (:out,))
    # Where the method is given a value under the name `kept`, Julia reads the field of that value above the line and
    # the state's below it. The words name the two things of one name. The first call gives such a value to a text
    # that has no input of the name, and in the second the name is an input of the text itself.
    two_things = "`kept` names two things here: a value that the method is given, of which `kept.a` is read above the " *
        "line `kept = ...`, and the state that this line makes. Give one of the two another name"
    @test_throws two_things owned(S.holds_shrunk_dotted_above, :fewer!,
        (; kept=(; a=(; mu=2.0, n=5)), kept_a=(; mu=1.0, n=3), out=0.0), (:out, :kept_a))
    # The text stands here and not among the states above: it is the one text of this file in which an equation
    # assigns a name of the header, and a refusal where it is defined would be one of this test alone.
    @test_throws two_things owned(Core.eval(S, :(@kernel holds_shrunk_named_as_input(kept, out) = begin
        lent = shrinks_mean(kept.a)
        kept = shrinks_mean()
        fewer!() = begin
            shrink!(lent)
            out = mean_of(kept_a)
        end
    end)), :fewer!, (; kept=(; a=(; mu=1.0, n=3)), out=0.0), (:out,))
    # The dot in the very line that makes the state: nothing stands above the line, and the words do not say so.
    @test_throws "`kept.a` is read in the line `kept = ...` that makes `kept` a state held here. In that line `kept` is " *
        "no state yet, so the dot would read a field of another value under the name `kept`, and not the state's. Give " *
        "that value or the state another name" owned(
            S.holds_shrunk_dotted_inline, :fewer!, (; kept_a=(; mu=1.0, n=3), out=0.0), (:out, :kept_a))
    # The same for a phase point. The second call gives `hints` for `init`, as the build of `two_ends` above does: a
    # wrong build would read `logdensity` of that example, as a field of another value under the name `init`.
    point_above = "`init.logdensity` is read above the line `init = ...` that makes `init` a phase point here. There " *
        "`init` is no phase point yet, so the dot would read a field of another value under the name `init`, and not " *
        "the phase point's. Write `init = ...` above the first line that reads a field of it"
    @test_throws point_above compile_state_transition(S.point_read_above, :step!, (; phase..., stepsize=h);
        bindings, outputs=(:level,))
    @test_throws point_above compile_state_transition(S.point_read_above, :step!, (; phase..., stepsize=h);
        bindings, hints=(; init=hints), outputs=(:level,))
    # The same for a named tuple that an equation of the holder makes, which the build asks for the fields. So the same
    # fields are written without `hints` too (`carried_computed_whole` above has them).
    computed_shrunk(; hints=(;)) = compile_state_transition(S.holds_shrunk_computed, :fewer!, (; x=1.0, out=0.0);
        outputs=(:out, :stats), hints)
    for hints in ((;), known_stats.hints)
        @test_throws "`a = ...` in `shrink!` gives a named tuple with the fields (:mu,) to `a`, an input that the state was " *
            "given as a named tuple with the fields (:mu, :n)" computed_shrunk(; hints)
    end
    @testset "a held state gives an input that the holder computes the same fields: $said" for (said, s) in (
            ("the build asks the equation", compile_state_transition(S.holds_computed, :whole!, (; x=1.0, out=0.0);
                outputs=(:out, :stats))), ("`hints`", opaquely(:whole!; known_stats...)))
        @test isapprox_values(values(run!(s)), (4.0, (; mu=4.0, n=1.0)))
        @test isapprox_values(values(transition!(prepare_julia(s))), (4.0, (; mu=4.0, n=1.0)))
    end
    # It does not ask a function of `bindings`. Without `hints` it does not know that the value there is a named tuple,
    # and the name would stand for one of the state's own whatever its fields are.
    @test_throws "`a = ...` in `replace!` gives a named tuple with the fields (:mu, :n) to `a`, an input that the state was " *
        "given. The build does not know that the value there is a named tuple with these fields, so `a` would stand for " *
        "a named tuple of the state's own, and the value that it was given would stay as it is. Say which fields " *
        "`stats` has with `hints`, as in `hints=(; stats=(; field=0.0))`" opaquely(:whole!)
    # A quantity with the name of a function, and one that only an anonymous function reads, before a later step.
    named = (; position=[1.0, 2.0], offsets=[3.0, 4.0], Real=[5.0, 6.0], count=1.0, n=1.0, x=0.0)
    @testset "a quantity is read before a later step in `$update`, whatever its name" for update in (:summed!, :entry!,
            :scaled!, :by_name!, :of_module!, :of_type!, :type_by_name!, :assigned!, :in_keyword!, :in_default!, :over_range!,
            :greatest!, :least!, :product!, :over_indices!, :over_axis!, :function_beside!)
        built = owned(S.named_as_functions, update, named, (:x, :position, :count))
        expected = S.julia_named_as_functions(update, named...)
        @test isapprox_values(values(run!(built)), expected)
        @test isapprox_values(values(transition!(prepare_julia(built))), expected)
    end
    @testset "an equation gives the quantity the name of a function" begin
        built = owned(S.equation_named_as_function, :go!, (; position=[1.0, 2.0], x=0.0), (:x, :position))
        # 2 + 4 of before the step, and the 1 that the step returns.
        @test isapprox_values(values(run!(built)), (7.0, [2.0, 3.0]))
        @test isapprox_values(values(transition!(prepare_julia(built))), (7.0, [2.0, 3.0]))
    end
    @test_throws r"^ArgumentError: the function that `.*` calls is computed from `n`, a value of the method here\. " owned(
        S.computed_head, :go!, (; n=3.0, x=0.0), (:x,))
    # Each of these names is one of the module too, and the call would take the module's without a word.
    @testset "`$update` calls no function out of a value of the method" for (update, said) in (
            :by_field! => "`shelf.scale(x)` calls a function that `shelf` holds",
            :in_a_sum! => "`shelf.scale(x)` calls a function that `shelf` holds",
            :by_keyword! => "`shelf.scale(x; by = 1)` calls a function that `shelf` holds",
            :by_entries! => "`shelf.scale.(x)` calls a function that `shelf` holds",
            :in_an_arm! => "`shelf.scale(x)` calls a function that `shelf` holds",
            :in_a_test! => "`shelf.scale(x)` calls a function that `shelf` holds",
            :of_an_argument! => "`given.scale(x)` calls a function that `given` holds",
            :of_a_later_name! => "`later.scale(x)` calls a function that `later` holds",
            :by_index! => "` calls is computed from `k`, a value of the method here",
            :of_a_list! => "` calls is computed from `rates`, a value of the method here",
            :computed! => "` calls is computed from `k`, a value of the method here")
        @test_throws said owned(S.CallHeads.heads, update, (; shelf=(; scale=3.0), rates=[1.0, 2.0], k=2, x=[1.0, 2.0]), (:x,))
    end
    @testset "a held state calls what its module has, whatever its holder has under that name" begin
        built = owned(S.CallHeads.holder, :go!, (; Tools=3.0, x=1.5), (:x,))
        # twice 1.5, and three times that
        @test only(values(run!(built))) == 9.0
        @test only(values(transition!(prepare_julia(built)))) == 9.0
    end
    bound_places(update, output) = compile_state_transition(S.BoundPlaces.places, update,
        (; x=[1.0, 2.0, 3.0], rows=zeros(3, 3), a=1.5, k=1, heights=4, out=0.0); outputs=(output,),
        bindings=(; pick=i -> i + 1, scale=v -> 10 * v, maker=c -> (v -> 10 * c * v)))
    # `pick(k) + 1` is 3, and 2 with the module's `pick`.
    @testset "a function of `bindings` is called before the module's: $update" for (update, output, expected) in (
            (:entry!, :x, [1.0, 2.0, 5.0]),
            (:added_entry!, :x, [1.0, 2.0, 8.0]),
            (:column!, :rows, [0.0 0.0 1.0; 0.0 0.0 2.0; 0.0 0.0 3.0]),
            (:bank_value!, :out, 19.0),   # 4 + 10 a
            (:bank_write!, :out, 1.5),    # 2 a - a
            (:bank_read!, :out, 4.5))     # 3 a
        built = bound_places(update, output)
        @test only(values(run!(built))) == expected
        @test only(values(transition!(prepare_julia(built)))) == expected
    end
    @testset "no function is computed with one of `bindings`: $update" for (update, output, name) in (
            (:made!, :out, "maker"), (:picked!, :out, "pick"), (:made_entry!, :x, "maker"),
            (:made_of_nothing!, :out, "maker"))
        @test_throws "` calls is computed with `$name`, a function of the method here" bound_places(update, output)
    end
    @testset "what the syntax pass takes for a quantity before a later step" begin
        lowered(statements...; fields=()) = filter(a -> a isa Expr, Base.remove_linenums!(first(ReactiveKernelMethods._lower_method(
            UpdateSyntax, :text!, [:z], Expr(:block, statements...); methods=Set((:step!,)), fields))).args)
        held(x; fields=()) = Base.remove_linenums!(:(value = $x)) in lowered(:(z.x = combined($x, step!())); fields)
        # Without a word of the state `position` is Base's function. The state's names, and what the text assigns, are not.
        @test !held(:position)
        @test held(:position; fields=(:position,))
        @test :(value = position) in lowered(:(position = 2.0), :(z.x = combined(position, step!())))
        for left in (:position, :((position, b)), :((; position, b)), :(position[1]), :(position.a))
            names = ReactiveKernelMethods._given_names!(Set{Symbol}(), Expr(:(=), left, :c))
            @test :position in names && :c ∉ names
        end
        # In an expression the name can be a quantity of another state of the build.
        @test held(:(sum(position))) && held(:(position[1]))
        # A function, a type and a number are no quantity. A function that is an argument itself is called after the step.
        @test !held(:sin) && !held(:Float64) && !held(:(Vector{Float64})) && !held(:(y -> y * n))
        # What a call runs is read where the call stands: a function among its arguments, and its head.
        read = (:(sum(y -> y * n, 1:3)), :((y -> y * n)(2.0)), :((y -> y * n).((1.0, 2.0))), :((sin, cos)[n](2.0)), :(offsets(n)(2.0)))
        # `y` is the function's own, and `NAMED_FACTOR` is the module's.
        unread = (:(sum(y -> 2y, 1:3)), :((y -> y * NAMED_FACTOR)(2.0)), :(offsets(NAMED_FACTOR)(2.0)), :(sum(abs2, (1.0, 2.0))),
            :(maximum(step for step in 1:3)), :(maximum(step for step in 1:3 if step > 1)), :(sum(y -> sum(y * step for step in 1:3), 1:3)))
        @test all(x -> held(x; fields=(:n,)), read)
        @test !any(x -> held(x; fields=(:n,)), unread)
        # What is left where it stands and has a name of the module is asked about where the method is built.
        # `names` are read by the equation, and `heads` by the head of a call.
        asked(x; fields=()) = [(; names=a.args[2], heads=a.args[3])
            for a in lowered(:(z.x = combined($x, step!())); fields) if a.head === :kr_unheld]
        @test only(asked(:position)).names == (:position,) && isempty(asked(:position; fields=(:position,)))
        @test only(asked(:((y -> y * NAMED_FACTOR)(2.0)))).heads == (:NAMED_FACTOR,)
        # In a function that an argument runs, and in the range of a generator, every name is a quantity of the method.
        within = (:(sum(y -> y * NAMED_FACTOR, 1:3)), :(sum(k for k in 1:count)), :(sum(position)))
        @test all(x -> held(x) && isempty(asked(x)), within)
        # A name that a method without `!` assigns is that method's own, so in `go!` it is the module's function, about
        # which the build is asked. One that a method with `!` assigns is a quantity of the state.
        asks(x) = x isa GlobalRef ? x.name === :_kernel_unheld : x isa Expr && any(asks, x.args)
        assigned_in(method) = macroexpand(UpdateSyntax, :(@kernel assigns_offsets(x) = begin
            $method(v) = begin
                offsets = 2v
                return offsets
            end
            step!() = begin
                x += 1
                return 1.0
            end
            go!() = begin
                x = combined(offsets, step!())
            end
        end))
        @test asks(assigned_in(:doubled)) && !asks(assigned_in(:doubled!))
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
        # A kernel with one output returns it as it is, a named tuple too.
        @test isapprox_values(length(expected) == 1 ? (result,) : values(result), expected)
    end
    @test_throws r"start!.*(recursi|calls itself)" compile_state_transition(S.endless, :step!, (; a=1.0); outputs=(:a,))
    # Over an empty range a sum is its `init`, so an `init` of another type than the sum's is named at the build.
    # Every form that the words name is built. A type without a number that is written so gets the second form alone.
    @testset "a sum of $T that starts from an integer" for (T, forms, updates) in (
            (Float64, "`init=0.0` does, and `init=zero(x)`", (:from_double!, :from_number!)),
            (Float32, "`init=0.0f0` does, and `init=zero(x)`", (:from_single!, :from_number!)),
            (Float16, "`init=zero(x)` does", ()))
        terms = (; total=T(7), A=X, v=T[1, 2])
        @test_throws "the sum over a generator starts from an `init` of type Int64 and has the type $T where its range is not " *
            "empty; give `init` that type, as $forms for a number `x` of that type" owned(S.summed, :from_integer!, terms, (:total,))
        for update in updates
            s = owned(S.summed, update, terms, (:total,))
            @test only(values(run!(s))) === T(3)
            @test only(values(transition!(prepare_julia(s)))) === T(3)
        end
    end
    # An equation reads the name of a type as a value of the run, which nothing gives. The words call it a type.
    @test_throws r"^ArgumentError: `Float64` is the name of a type, and `total = sum\(.*zero\(Float64\)\)` reads it as a value" owned(
        S.summed, :from_type!, (; total=0.0, A=X, v=[1.0, 2.0]), (:total,))
    let s = owned(S.summed, :add_rounded!, (; total=7.0, A=X, v=[1.0, 2.25]), (:total,))
        @test only(values(run!(s))) === 9.0
        @test only(values(transition!(prepare_julia(s)))) === 9.0
    end
    @test_throws "write the bound call to curve as a direct field equation or inside an if statement" compile_state_transition(
        S.summed, :through_function!, (; total=0.0, A=X, v=[1.0, 2.0]); outputs=(:total,), bindings=(; curve=x -> 2x))
    # One value per index: three values do not go to two entries.
    @test_throws DimensionMismatch run!(owned(S.placed, :place!, (; point=[1.0, 2.0, 3.0, 4.0], entries=[4, 2],
        values=[10.0, 20.0, 30.0], shift=[1.0, 0.5]), (:point,)))
    # Each way to read several results, of a function of `bindings` and of a
    # kernel of the module, with and without a function among its arguments,
    # gives a program in which every value is there where it is read.
    @testset "$name is a sound program" for (name, (s, _, _)) in cases
        occursin("results_", name) || startswith(name, "kernel_") || startswith(name, "function_") ||
            startswith(name, "own_names_") || startswith(name, "own_draws_") || continue
        @test check_program(s) === s
    end
    # A condition on the size of what a round reads is the run's to decide, so the method takes a matrix of another size.
    @test values(run!(first(Dict(cases)["round_asked"]); X=[1.0 2.0 3.0; 3.0 4.0 5.0; 5.0 6.0 7.0])) == (18.0,)
    # A round counts with the author's name where that is the number of the round, and nothing copies it.
    @testset "round_$update counts with `$name`" for (update, name) in (("entries", "k"), ("columns", "j"), ("numbered", "i"))
        s = first(Dict(cases)["round_$update"])
        @test check_program(s) === s
        text = program_text(s.program)
        @test occursin(Regex("times, \\S*\\b$name = 1, 2, \\.\\.\\."), text)
        @test !occursin(Regex("copy \\S*\\b$name = "), text)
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
    # A method without `!` owns the names that it assigns, and a call in it calls the function of such a name all
    # the same.
    @testset "a method without `!` that calls the function whose name it assigns, $name" for (name, bindings, expected) in (
            (:once!, (; double=doubling), 3.0), (:twice!, (; double=doubling), 7.0), (:pair!, (;), 2.5 * exp(0.75)))
        start = name === :pair! ? 0.5 : 1.0
        s = compile_state_transition(S.own_name_calls, name, (; a=start, rate=1.5, y=0.0); bindings, outputs=(:y,))
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
    end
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
    @test_throws "two of the joined states have an update `bump!`; give one of the two another name" ReactiveKernelMethods._joined_state(
        S.counter, S.counter)
    @test_throws r"a_b and a would both hold a value as `a_b_c`" compile_state_transition(S.shares_slot, :go!,
        (; x=1.0, a_b_c=0.0); outputs=(:a_b_c,))
    @test_throws "give the entry a name first" ReactiveKernelMethods._kr_expr(:(2 .* draws[k].position), :env, S)
    # An entry that an equation of a state reads inside a larger expression, and an index that is computed,
    # are quantities with a name that the lowering gives them (`given_draws` has both). The build keeps those names.
    @testset "the build keeps the scratch names of a state's equations" begin
        ctx = ReactiveKernelMethods.MethodSource(; inputs=(; draws, k=2))
        ReactiveKernelMethods.kernel_method(ctx, S.given_draws, :entry!)
        scratch = keys(ctx.build.scratch)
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
    # An update among a held state's inputs.
    walking = (; x=0.0, n=0, step=1.5)
    @test_throws "path has no update for its input keep!; give it one, as in `keep! = see!`" owned(
        S.unobserved, :run!, walking, (:x,))
    @test_throws "the input keep! of path is an update; give it one by its name, as in `keep! = see!`" owned(
        S.observed_by_value, :run!, walking, (:x,))
    # `nothing` is how a state's header says that it needs no update. A holder gives none by leaving the input out.
    @test_throws "the input observe! of path is an update, and `nothing` is none: path is given no update by leaving " *
        "`observe!` out" owned(S.observed_by_nothing, :run!, walking, (:x,))
    @test_throws "path has no update for its input keep!, and `nothing` is none; give it one, as in " *
        "`keep! = see!`" owned(S.required_by_nothing, :run!, walking, (:x,))
    @test_throws "the input x of path is a value, and an update was given for it" owned(
        S.update_for_value, :run!, walking, (:x,))
    # The words advise an update of the holder, as `watched` gives its walks, or a free one that is defined before
    # the holder, as `free_observer` gives (the case "member_observer_free").
    @test_throws "no update `nowhere!` is defined here to give to a state; define it as an update of this state, " *
        "or with `@kernel nowhere!(...) = begin ... end` before it" owned(S.unknown_observer, :run!, walking, (:x,))
    @test_throws r"advance!.*calls itself" owned(S.observer_recurses, :run!, walking, (:x,))
    @test_throws "the state has no update for its input `keep!`; bind one, as in `bindings=(; keep! = ...)`" owned(
        S.choosy_walk, :advance!, (; walking..., kept_n=0.0, kept_total=0.0), (:x,))
    # Nor is it given one by states compiled with it of which none defines the update.
    @test_throws "the state has no update for its input `told!`; bind one, as in `bindings=(; told! = ...)`" owned(
        (S.asks, S.counter), :step!, (; x=1.0), (:x,))
    # A call that takes a value from an update which was left out. The words say where to give one: where the state is
    # compiled, also for a state that hands on what it was given itself, or where another state holds it.
    @test_throws "the state was given no update `measure!` here, so the call returns no value; bind one where the state " *
        "is compiled, as in `bindings=(; measure! = ...)`" owned(S.takes_measure, :take!, measured, (:y,))
    @test_throws "the state was given no update `ask!` here, so the call returns no value; bind one where the state " *
        "is compiled, as in `bindings=(; ask! = ...)`" owned(S.hands_update_on, :run!, measured, (:y,))
    @test_throws "the state was given no update `measure!` here, so the call returns no value; give it one where the " *
        "state is held" owned(S.gives_no_update, :run!, measured, (:y,))
    expanded(text) = macroexpand(S, Meta.parse(text))
    @test_throws "the input `observe!` is an update, which can only default to `nothing`" expanded(
        "@kernel defaulted(x; observe! = see!) = begin\n go!() = begin\n observe!(x)\n end\nend")
    @test_throws "`observe!` is an input of `named_twice` and one of its updates" expanded(
        "@kernel named_twice(x; observe!) = begin\n observe!() = begin\n x += 1\n end\nend")
    # Also under a name without `!`, which 0.1.96 took: the value where it is read, the update where it is called.
    @test_throws "`rate` is an input of `named_twice` and one of its updates; give one of the two another name" expanded(
        "@kernel named_twice(x, rate) = begin\n rate(v) = begin\n x += v * rate\n end\nend")
    @testset "a phase point is given a function whose name ends in `!`" begin
        s = compile_state_transition(S.measures, :look!, (; x=1.5); outputs=(:seen,),
            bindings=(; triple_it! = q -> 3q))
        @test only(values(run!(s))) == 10.5
        @test only(values(transition!(prepare_julia(s)))) == 10.5
        @test_throws "the input measure of by_update is a value, and an update was given for it" owned(
            S.measures_by_update, :look!, (; x=1.5), (:seen,))
    end
    @test_throws "the record `mark` in a state's equations names quantities" expanded(
        "@kernel unnamed(x) = begin\n mark = (; twice = 2x)\n go!() = begin\n x += 1\n end\nend")
    @test_throws "`observe!=see!` reads as `observe != see!`; to give the update `observe!`, write `observe! = see!` with spaces" expanded(
        "@kernel unspaced(x, n; step) = begin\n path = walk(x, n; step, observe!=see!)\n run!() = begin\n advance!(path)\n end\nend")
    # Julia's parser gives the same expression for `observe!=see!` and for a comparison. What stands on the right
    # tells them apart: an update is a name that ends in `!`, and `nothing` says that none is given. Any other
    # comparison is an expression, which no input of a held state takes, and is refused as one.
    unspaced(given) = expanded("@kernel unspaced(x, n; step) = begin\n path = walk($given)\n run!() = begin\n " *
        "advance!(path)\n end\nend")
    @test_throws "`observe!=nothing` reads as `observe != nothing`; a state is given no update `observe!` by leaving " *
        "the input out" unspaced("x, n; step, observe!=nothing")
    for given in ("x, n != 0; step", "x, n; step, n != 0", "x, n; step, n!=step")
        @test_throws "expected a reactive field or method argument, got n != " unspaced(given)
    end
    # A carried count would stay what it was at entry, so the words say where a count is kept.
    @test_throws "sums has no value for its input count; pass it, give it a default, or carry it as `sums_count`. " *
        "A carried value that no update writes stays what it was at entry. A value that the state only reads and that " *
        "changes while the state is used is a field of the holder's own. The `count` of `shifted_sums` is one: the " *
        "holder's text sets it to 0 where it starts the sums and adds one to it beside each `add!`" owned(
        S.uncounted_sums, :take!, (; x=[1.0], sums_shift=[0.5], sums_total=[0.0], sums_squares=[0.0]), (:sums_total,))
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
    # its value from the name itself. The words name the name and the statement, which a refusal of a cycle
    # among the dependencies of a method would not. The text is refused where it is read, also in a branch,
    # with the same form to write.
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
        "the field of an entry in a generator of an equation" => ("`(rows[k]).weight` reads the field of an entry inside a function, a generator, a loop or a `let`; " *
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
        # A method without `!` owns the names that it assigns, for its whole body. So where its own `a` has no
        # value yet there is nothing to read, also though the state has an `a`.
        "a method's own name read before it is assigned" => ("the method `raised` reads `a` before it assigns it. A method without `!` " *
            "owns every name that it assigns, for its whole body and one set for each call, also where the state has a value of " *
            "that name. Give what it assigns another name, or name the method `raised!` if it is to change the state's `a`",
            :(@kernel raises(a) = begin
                raised() = begin
                    a = a + 1
                    return a
                end
                raise!() = begin
                    a = raised()
                end
            end)),
        "a count kept by a method without `!`" => ("the method `counted` reads `n` before it assigns it. A method without `!` owns every name",
            :(@kernel counts(n) = begin
                counted() = begin
                    n += 1
                    return n
                end
            end)),
        # The `m` of the `let` is gone with it, so nothing has given the method's own `m` a value where it is read.
        "a method's own name read below a `let` that binds one" => ("the method `behind` reads `m` before it assigns it.",
            :(@kernel let_behind(x) = begin
                behind() = begin
                    b = let m = 2x; m end
                    c = m + b
                    m = 1.0
                    return c
                end
            end)),
        "an entry at a `let`'s name, in an equation" => (" reads the field of an entry at a name that a `let` around it binds; " *
                "write what the `let` binds as lines before this one, under names that the state does not have",
            :(@kernel let_entry(x, rows) = begin
                y = x + (let k = 2; rows[k].mu end)
                step!() = begin
                    x = y
                end
            end)),
        # An update takes a method, a draw and the field of an entry in front of the line, where the state's `n` would be read.
        "a method given a `let`'s name" => ("a kernel update cannot use `twice(n)`, with a method, a draw or the field of an entry, " *
                "inside `let n = 2x ... end`; write `n = 2x` before the line, under a name that the state does not have, and the " *
                "line without the `let`",
            :(@kernel let_call(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + (let n = 2x; twice(n) end)
                end
            end)),
        "a method given a `let`'s name in its head" => ("inside `let n = 2x, m = twice(n) ... end`; write `n = 2x` and `m = twice(n)` " *
                "before the line, under names that the state does not have, and the line without the `let`",
            :(@kernel let_head(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + (let n = 2x, m = twice(n); m end)
                end
            end)),
        # Its value is right without the refusal, since both names have one value. `twice(n)` is what to write.
        "a method given a name that a `let` binds to itself" => ("inside `let n = n ... end`; write `n = n` before the line",
            :(@kernel let_same(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + (let n = n; twice(n) end)
                end
            end)),
        "a method given a `local` of a `let`" => ("cannot use `twice(n)`, with a method, a draw or the field of an entry, inside `let ... end`; " *
                "write what the `let` binds before the line, under names that the state does not have, and the line without the `let`",
            :(@kernel let_local(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + (let
                        local n = 2x
                        twice(n)
                    end)
                end
            end)),
        "a choice at a `let`'s name with a method in an arm" => ("cannot use `n > 1 ? twice(x) : 0.0`, with a method,",
            :(@kernel let_choice(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + (let n = 2x; n > 1 ? twice(x) : 0.0 end)
                end
            end)),
        "a method given the variable of a loop in an expression" => ("cannot use `twice(n)`, with a method, a draw or the field of an " *
                "entry, inside a loop of an expression; write the loop as a statement before the line",
            :(@kernel let_loop(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + begin
                        for n in 1:2 twice(n) end
                        x
                    end
                end
            end)),
        "a method given the argument of a function in a `let`" => (" ... end`; write what the `let` binds before the line, under " *
                "names that the state does not have, a function as a method of the state, and the line without the `let`",
            :(@kernel let_function(x, n, a) = begin
                twice(u) = begin return 2u end
                step!() = begin
                    a = x + (let abs(n) = twice(n); abs(x) end)
                end
            end)),
        "a draw at a `let`'s name" => ("cannot use `randn(rng, length(v))`, with a method,",
            :(@kernel let_draw(v, rng, a) = begin
                step!() = begin
                    a = let v = [v; v]; sum(randn(rng, length(v))) end
                end
            end)),
        "an entry at a `let`'s name, in an update" => (".mu`, with a method, a draw or the field of an entry, inside `let k = 2 ... end`",
            :(@kernel let_index(x, k, rows, a) = begin
                step!() = begin
                    a = x + (let k = 2; rows[k].mu end)
                end
            end)),
        "an entry at the variable of a loop, in an equation" => (" reads the field of an entry at a name that a loop or a function " *
                "around it binds; read the entries in a loop of a method, as in `entry = rows[i]` there",
            :(@kernel let_entries(x, k, rows) = begin
                y = x + (let s = 0.0; for k in 1:2 s += rows[k].mu end; s end)
                step!() = begin
                    x = y
                end
            end)),
        "a loop of an expression over an entry" => ("an expression of a kernel cannot give a value to `x[1]` where a name begins; write a " *
                "plain name there, or plain names in a tuple",
            :(@kernel let_target(x, a) = begin
                step!() = begin
                    a = let s = 0.0; for x[1] in 1:2 s += x[1] end; s end
                end
            end)),
        "a `let`'s name returned" => ("returns m, which is not one of its local values or arguments",
            :(@kernel let_gone!(s, x) = begin
                s.out = let m = 2x; m end
                return m
            end)),
        # A method without `!` that assigns a name which the state carries: the state's value would stay as it is, and
        # the method would go on with its own. Up to 0.1.96 the assignment set the state's.
        "an input assigned by a method without `!`" => (r"the method `reset` assigns `best` \(at [^)]*update_syntax\.jl:[0-9]+\), " *
            r"which is an input of the state\. A method without `!` owns every name that it assigns, so the state's `best` " *
            r"would stay as it is\. Name the method `reset!` if it is to set that one\. Or give the method's own value another name",
            :(@kernel keeps_best(x, best) = begin
                reset() = begin
                    best = x
                end
                step!() = begin
                    x = x + best
                end
            end)),
        "a name that an equation gives" => (r"the method `again` assigns `twice` \(at [^)]*update_syntax\.jl:[0-9]+\), " *
            r"which is given by an equation of the state\. A method without `!` owns every name that it assigns, so the " *
            r"state's `twice` would stay as it is\. Name the method `again!` if it is to set that one",
            :(@kernel keeps_twice(x) = begin
                twice = 2 * x
                again() = begin
                    twice = 4 * x
                    return twice
                end
                go!() = begin
                    x = again() + twice
                end
            end)),
        "a part of a tuple on the left" => (r"the method `ends` assigns `high` \(at [^)]*update_syntax\.jl:[0-9]+\), " *
            r"which is an input of the state",
            :(@kernel keeps_ends(x, high) = begin
                ends() = begin
                    low, high = x - 1, x + 1
                    return low + high
                end
                go!() = begin
                    x = ends() + high
                end
            end)),
        # `local best = x` asks for a `best` of the method's own. It is refused too, in words of its own: that the
        # state's `best` would stay is what the author wrote. Up to 0.1.96 the line set the state's `best`.
        "an input declared `local` with a value" => (r"the method `reset` declares `local best` \(at [^)]*update_syntax\.jl:[0-9]+\), " *
            r"and the state has a `best` too: it is an input of the state\. In Julia the declaration makes a `best` of the " *
            r"method's own, which hides the state's in this method\. The build makes no name of a method's own " *
            r"that the state carries too\. Give the method's own value another name",
            :(@kernel hides_best(x, best) = begin
                reset() = begin
                    local best = x
                    return 2 * best
                end
                step!() = begin
                    x = reset() + best
                end
            end)),
        "a name of an equation declared `local`, and assigned in a later line" => (r"the method `again` declares `local twice` " *
            r"\(at [^)]*update_syntax\.jl:[0-9]+\), and the state has a `twice` too: it is given by an equation of the state\. ",
            :(@kernel hides_twice(x) = begin
                twice = 2 * x
                again() = begin
                    local twice
                    twice = 4 * x
                    return twice
                end
                go!() = begin
                    x = again() + twice
                end
            end)),
        # A function that the text of a method defines has names of its own, and a `local` in it declares none of the
        # method's. So the assignment below it is refused as an assignment, with its own line, and not as a
        # declaration with the line of the function. No function inside a method is built: without the assignment
        # this text is refused in older words.
        "a `local` inside a function that the method defines, and an assignment below it" => (
            r"the method `reset` assigns `best` \(at [^)]*update_syntax\.jl:[0-9]+\), which is an input of the state\. " *
            r"A method without `!` owns every name that it assigns, so the state's `best` would stay as it is\. ",
            :(@kernel hides_inside(x, best) = begin
                reset() = begin
                    twice(u) = begin
                        local best = 2 * u
                        best
                    end
                    best = twice(x)
                    return best
                end
                step!() = begin
                    x = reset() + best
                end
            end)),
        # In Julia `a, = f(x)` gives `a` the first entry. By the source of 0.1.96 an update gave `a` all of what `f`
        # returns, and so did an equation whose right side is no call.
        # The words name a form for each kind of right side, and a test builds each.
        # - A call with several results, a name for each: `by_position!`, and the equations
        #   `half, rest = divrem(k, 2)` of test/extensions.jl. With a `_`: `dropped`, `of_a_call!`, `of_a_tuple!`.
        # - A tuple under a name, its entry: `form_reads_either!` of test/resolved_procedure.jl. An array under a
        #   name: `banked`, `of_a_part!`. An array that a line computes, under a name: `of_an_array!`.
        # - Values under names: `widen_under_a_name!`.
        # Several names do not take a tuple under a name apart (`a, b = r`), so the words do not name that.
        "one name and a comma on the left, in a method" => ("`value, = ...` is not built. In Julia it gives `value` the " *
            "first entry of what stands on the right. What to write depends on the right side. A call with several " *
            "results: a name for each other one, as in `value, b = ...`, and in an update a `_` drops one, " *
            "`value, _ = ...`. A tuple or an array under a name: read the entry, as in `value = r[1]`. An array that " *
            "the right side computes: keep it under a name first, as in `r = ...` and `value = r[1]`. Values under " *
            "names: keep them under a name and read the first by its name, as in `r = ...` and `value = r.low`. One " *
            "number: `value = ...` without the comma",
            :(@kernel first_in_a_method(x, rate, y) = begin
                go!() = begin
                    value, = curve(x, rate)
                    y = value
                end
            end)),
        "one name in parentheses with a comma" => ("`value, = ...` is not built. In Julia it gives `value` the first entry",
            :(@kernel first_in_parentheses(x, rate, y) = begin
                go!() = begin
                    (value,) = curve(x, rate)
                    y = value
                end
            end)),
        "one name and a comma on the left, in a free update" => ("`q, = ...` is not built. In Julia it gives `q` the first entry",
            :(@kernel first_in_an_update!(t) = begin
                q, = divrem(t.k, 2)
                t.k = q
            end)),
        "one name and a comma on the left of an equation" => ("`low, = ...` is not built. In Julia it gives `low` the first entry",
            :(@kernel first_of_a_name(x, both) = begin
                low, = both
                raise!() = begin
                    x = x + low
                end
            end)),
        "one name and a comma on the left of an equation with a call" => ("`value, = ...` is not built. In Julia it gives " *
            "`value` the first entry",
            :(@kernel first_of_a_call(x, rate, y) = begin
                value, = curve(x, rate)
                take!() = begin
                    y = value
                end
            end)),
        # One name with a comma as a part of a larger left side: in Julia `slope` is the first entry of the second
        # value. Beside a call of a method the lowering handed such a part its result whole, without the question.
        # The words name a form for a part that is an array (`of_a_part!` builds it) and for one number. A part that
        # holds several values is not taken apart by the build, and the words name the form with a name for each
        # value, which `by_position!` builds for two and the sampler of src/mclmc.jl for three.
        "one name with a comma inside a larger left side, beside a call of a method" => ("`(slope,)` on the left of " *
            "`value, (slope,) = ...` is not built. In Julia it gives `slope` the first entry of its part of the right " *
            "side. Where that part is an array, give it a name of its own, `r` in the place of `(slope,)`, and read " *
            "the entry in a line of its own, `slope = r[1]`. Where it is one number, write `slope` in the place of " *
            "`(slope,)`. Where it holds several values, the build does not take it apart: let the right side return " *
            "its values side by side, and give each a name on the left",
            :(@kernel first_of_a_part(x, rate, y) = begin
                both() = begin
                    twice = 2x
                    moved = rate .+ x
                    return twice, moved
                end
                go!() = begin
                    value, (slope,) = both()
                    y = value + slope
                end
            end)),
        "one name with a comma inside a larger left side, beside a call of a function" => ("`(slope,)` on the left of " *
            "`value, (slope,) = ...` is not built",
            :(@kernel first_of_a_part_of_a_function(x, rate, y) = begin
                go!() = begin
                    value, (slope,) = curve(x, rate)
                    y = value + slope
                end
            end)),
        "one name with a comma inside a larger left side, in a free update" => ("`(q,)` on the left of `_, (q,) = ...` is " *
            "not built",
            :(@kernel first_of_a_part_in_an_update!(t) = begin
                _, (q,) = halves!(t)
                t.k = q
            end)),
        "one name with a comma inside a larger left side of an equation" => ("`(high,)` on the left of " *
            "`low, (high,) = ...` is not built",
            :(@kernel first_of_a_part_of_a_name(x, both) = begin
                low, (high,) = both
                raise!() = begin
                    x = x + low + high
                end
            end)),
        # A name in the place of `(c,)` would leave `(b, r)`, a part with several values: the words name the form
        # with a name for each value alone.
        "one name with a comma two levels down" => ("`(c,)` on the left of `a, (b, (c,)) = ...` is not built. In Julia " *
            "it gives `c` the first entry of its part of the right side. It stands inside another part of the left " *
            "side, and the build does not take a part with several values apart: let the right side return its " *
            "values side by side, and give each a name on the left",
            :(@kernel first_two_levels_down(x, rate, y) = begin
                go!() = begin
                    a, (b, (c,)) = curve(x, rate)
                    y = a
                end
            end)),
        # Fields by their names in a part of the left side. `by_part!` and `takes_fields` are built as the words say.
        "the names of fields inside a larger left side" => ("`(; b, c)` on the left of `a, (; b, c) = ...` is not built: " *
            "the names of fields are the whole left side of a line. Give that part a name of its own, as in " *
            "`a, part = ...`, and take it apart in a line of its own, `(; b, c) = part`",
            :(@kernel fields_in_a_part(p, q, y) = begin
                go!() = begin
                    a, (; b, c) = p, q
                    y = a + b + c
                end
            end)),
        "the names of fields two levels down" => ("`(; b, c)` on the left of `a, (d, (; b, c)) = ...` is not built: the " *
            "names of fields are the whole left side of a line. Give that part a name of its own, as in " *
            "`a, (d, part) = ...`",
            :(@kernel fields_two_levels_down!(t) = begin
                a, (d, (; b, c)) = t.k
                t.k = a + b
            end)),
        # A left side that has `part` already gets another name for the next part.
        "the names of fields in two parts" => ("`(; a, b)` on the left of `(; a, b), (; c, d) = ...` is not built: the " *
            "names of fields are the whole left side of a line. Give that part a name of its own, as in " *
            "`part, (; c, d) = ...`, and take it apart in a line of its own, `(; a, b) = part`",
            :(@kernel fields_in_two_parts(p, q, y) = begin
                go!() = begin
                    (; a, b), (; c, d) = p, q
                    y = a + b + c + d
                end
            end)),
        "the names of fields beside a part with a name" => ("Give that part a name of its own, as in " *
            "`part, part_2 = ...`, and take it apart in a line of its own, `(; c, d) = part_2`",
            :(@kernel fields_beside_a_part(p, q, y) = begin
                go!() = begin
                    part, (; c, d) = p, q
                    (; a, b) = part
                    y = a + b + c + d
                end
            end)),
        "the names of fields inside a larger left side of an equation" => ("`(; b, c)` on the left of " *
            "`a, (; b, c) = ...` is not built: the names of fields are the whole left side of a line. Write an equation " *
            "for each part, as `a = p` and `(; b, c) = q`",
            :(@kernel fields_in_a_part_of_an_equation(p, q, y) = begin
                a, (; b, c) = p, q
                go!() = begin
                    y = a + b + c
                end
            end)),
        # Among equations a named tuple as it is written goes to one name, so each name of a field gets an equation.
        "the names of fields inside a larger left side of an equation with a named tuple" => ("Write an equation for each " *
            "part, as `a = u`, `b = v` and `c = u`",
            :(@kernel fields_of_a_written_part(u, v, y) = begin
                a, (; b, c) = u, (; b=v, c=u)
                go!() = begin
                    y = a + b + c
                end
            end)),
        # `t` can have a `b` of its own, which Julia takes then, so no equation for `b` is named.
        "the names of fields inside a larger left side of an equation with a splat" => ("Write an equation for each part, " *
            "as `a = u` and `(; b, c) = (; b = v, c = u, t...)`",
            :(@kernel fields_of_a_splat_part(u, v, t, y) = begin
                a, (; b, c) = u, (; b=v, c=u, t...)
                go!() = begin
                    y = a + b + c
                end
            end)),
        "the names of fields inside a larger left side of an equation with a call" => ("Give that part a name of its own, " *
            "as in `a, part = ...`, and take it apart in a line of its own, `(; b, c) = part`",
            :(@kernel fields_in_a_part_of_a_call(x, rate, y) = begin
                a, (; b, c) = curve(x, rate)
                go!() = begin
                    y = a + b + c
                end
            end)),
    )
        @test_throws text macroexpand(S, definition)
    end
    # The way out that the words name: another name for the method's own value, with `local` or without it.
    @test macroexpand(S, :(@kernel hides_nothing(x, best) = begin
        reset() = begin
            local kept = x
            return 2 * kept
        end
        step!() = begin
            x = reset() + best
        end
    end)) isa Expr
    # An argument is the method's own already, also where it has the name of an input.
    @test macroexpand(S, :(@kernel argument_named_as_input(x, seen) = begin
        wobbled(seen) = begin
            seen += 1
            return seen
        end
        go!() = begin
            x = wobbled(x)
        end
    end)) isa Expr
    # What the refusal takes for an assignment in the author's text, and the line that it names.
    @testset "the names that the text of a method assigns" begin
        assigned(text) = ReactiveKernelMethods._kr_carried_assignment(Ref(LineNumberNode(1, :here)), text, in((:a, :b)))
        @testset "`$text` assigns `$name`" for (text, name) in (:(a = 1) => :a, :(c = a = 1) => :a, :(b += 1) => :b,
                :(b .*= 2) => :b, :((c, b) = pair) => :b, :((; c, a) = record) => :a, :(if c; b = 1; end) => :b,
                :(for c in 1:3; a = c; end) => :a, :(@inbounds a = c) => :a)
            @test first(assigned(text)) === name
        end
        # The variable of a `for` is the loop's, and a closure or a generator has names of its own. An entry, a field,
        # `.=` and `@.` write: the build refuses that write where the method is called.
        @testset "`$text` assigns none" for text in (:(for a in 1:3; c = a; end), :(c = map(x -> (a = x; a), v)),
                :(c = sum(a for a in v)), :(c = [b for b in v]), :(a[1] = 2), :(a.field = 2), :(a .= c), :(@. a = c),
                :(c = f(v; a=1)), :(c = (; a=1, b=2)), :(a(x) = 2x), :(let a = 1; c = a; end))
            @test isnothing(assigned(text))
        end
        line = last(assigned(quote
            c = 1
            a = c
        end))
        @test line isa LineNumberNode && occursin("update_syntax.jl", String(line.file))
        # A `local` that declares the name, and the line of the declaration. A declaration of another name, one in a
        # closure and a plain assignment are none.
        declared(text) = ReactiveKernelMethods._kr_local_declaration(Ref(LineNumberNode(1, :here)), text, :a)
        @testset "`$text` declares `a` with `local`" for text in (:(local a = 1), :(local a), :(local a::Int = 1),
                :(local c, a = pair), :(if c; local a = 1; end))
            @test declared(text) isa LineNumberNode
        end
        @testset "`$text` declares no `a` with `local`" for text in (:(a = 1), :(local c = a), :(local c),
                :(c = map(x -> (local a = x; a), v)), :(f(u) = (local a = u; a)), :(f(u) = begin local a; a = u end),
                :(function f(u) local a = u; a end))
            @test isnothing(declared(text))
        end
        # The declaration in a function that the text defines is that function's, and the one below it is the text's.
        inside = quote
            f(u) = begin
                local a = u
                a
            end
            local a = f(1)
        end
        @test declared(inside).line == inside.args[end-1].line
        # The two walks agree: neither takes what a function of the text assigns or declares.
        @test isnothing(ReactiveKernelMethods._kr_carried_assignment(Ref(LineNumberNode(1, :here)),
            :(f(u) = (local a = u; a)), ==(:a)))
        declared_below = declared(quote
            c = 1
            local a = c
        end)
        @test declared_below.line > 1 && occursin("update_syntax.jl", String(declared_below.file))
    end
    # A call that stands alone and changes nothing. Up to the version before, the names that such a method assigns were the
    # state's, and the call set them.
    @testset "a call that stands alone and changes nothing is refused" begin
        calls = Float64[]
        opaque = x -> (push!(calls, x); 2x)
        doubling = PureKernel(S.two_times; have=(:x,), want=:value)
        alone(update; opaque=opaque, noise=true, outputs=(:y,)) = compile_state_transition(S.lone_calls, update,
            (; y=1.0, v=[1.0, 2.0], rng=random_stream(3, 2), seen=5.0); outputs, bindings=(; opaque), constants=(; noise))
        said(update; kw...) = try
            alone(update; kw...)
            ""
        catch err
            sprint(showerror, err)
        end
        # An operator with a dot, a name of the state's, the method of a held state, a function of the module, the short
        # form of an `if`, rounds without a name, and a method that calls such a one. Then a call that changes nothing under
        # a test: one that the build does not know, where it reads both arms, and one that it knows and takes.
        @testset "$update" for (update, method) in (:dotted! => :dotted, :clear! => :clear, :reset! => :reset, :plain! => :plain,
                :short! => :dotted, :in_rounds! => :in_rounds, :nested! => :clear, :above! => :above, :plain_if! => :plain_if)
            text = said(update)
            @test occursin(Regex("`$method\\(\\.\\.\\.\\)` stands alone as a statement \\(at [^)]*update_syntax\\.jl:[0-9]+\\) and " *
                "changes nothing: a method without `!` owns every name"), text)
            @test occursin("Name the method `$(method)!` if it is to change the state. Or let it return what it computes, and " *
                "give that a name, as in `value = $method(...)`", text)
        end
        # A kernel is pure, also where it is given in `bindings`. A function given there may do more than return a value:
        # the call is built, and it is made each time the line runs.
        @test occursin("`noted(...)` stands alone as a statement", said(:noted!; opaque=doubling))
        # `shown` assigns the name of the function that it calls. Its own value no call can call.
        @testset "$update calls a function of `bindings`" for update in (:noted!, :noted_within!, :shown!)
            empty!(calls)
            s = alone(update)
            @test isempty(calls)
            @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == 2.0
            @test calls == [1.0, 1.0]
        end
        # A draw moves the stream: that of the state, in a method of its own and in one of a state that it holds. The
        # second has the name of a function of Julia.
        @testset "$update draws" for update in (:jitter!, :step!)
            s = alone(update; outputs=(:y, :rng))
            for out in (run!(s), transition!(prepare_julia(s)))
                @test out.y == 1 + ReactiveKernels.random_uniform(Int64(3), Int64(3))
                @test out.rng == random_stream(3, 4)
            end
        end
        # A layer may replace `turns`, and an update may be handed a method that changes something. A point that nothing
        # listens to is in `test/extensions.jl`.
        @testset "$update" for update in (:turns!, :turned!, :handed!)
            s = alone(update)
            @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == 2.0
        end
        # A constant that turns the only draw off does not turn the text into one that is refused.
        @testset "$update with noise=$noise" for (update, noise, drawn) in ((:noisy!, true, 1), (:noisy!, false, 0),
                (:noisy_above!, true, 1), (:noisy_above!, false, 0))
            s = alone(update; noise, outputs=(:y, :rng))
            for out in (run!(s), transition!(prepare_julia(s)))
                @test out.y == 2.0
                @test out.rng == random_stream(3, 2 + drawn)
            end
        end
        # Nor does an update among the state's inputs that is given as `nothing`: with one that draws the call moves the
        # stream.
        @testset "an input that is an update, $given" for (given, bindings, drawn) in (("given none", (;), 0),
                ("given one that draws", (; stir! = S.stirs!), 1))
            s = compile_state_transition(S.hears_of, :go!, (; y=1.0, rng=random_stream(3, 2)); outputs=(:y, :rng), bindings)
            for out in (run!(s), transition!(prepare_julia(s)))
                @test out.y == 2.0
                @test out.rng == random_stream(3, 2 + drawn)
            end
        end
        # The arm that a constant turns off is not read: the build cannot ask what the call in it would change, so the
        # text is built. With `noise=true` the same text is refused, above.
        left_out = alone(:plain_if!; noise=false)
        @test only(values(run!(left_out))) == only(values(transition!(prepare_julia(left_out)))) == 2.0
        # The method also assigns a name that the state has. The state's value stays, and nothing else would say so.
        @testset "$update" for (update, method) in (:look! => :look, :show_twice! => :show_twice, :look_inner! => :look)
            text = said(update)
            @test occursin(Regex("`$method\\(\\.\\.\\.\\)` stands alone as a statement \\(at [^)]*update_syntax\\.jl:[0-9]+\\), " *
                "and `$method` assigns `seen`, which is also the name of a value of the state"), text)
            @test occursin("Name the method `$(method)!` if it is to set that one. Or give the method's own value another name",
                text)
        end
        wobbled, looked = alone(:wobble!), alone(:looked!; outputs=(:y, :seen))
        @test only(values(run!(wobbled))) == only(values(transition!(prepare_julia(wobbled)))) == 2.0
        for out in (run!(looked), transition!(prepare_julia(looked)))
            @test out.y == ReactiveKernels.random_uniform(Int64(3), Int64(2))
            @test out.seen == 5.0
        end
    end
    # The package opens no routine under another name.
    @test ReactiveKernelMethods._NUTS_OPEN === ReactiveKernelMethods._OPEN_ROUTINES
    # `(r=2.0, b=3.0)` is a named tuple and assigns neither `r` nor `b`: the method reads the state's `r`.
    @testset "a named tuple without `;` assigns nothing" for parts in (:((r=2.0, b=3.0)), :((; r=2.0, b=3.0)))
        state = Core.eval(S, :(@kernel named_parts(y, r) = begin
            scaled(x) = begin
                total = x + r
                return total * sum($parts)
            end
            shift!() = begin
                y = scaled(y) + sum($parts)
            end
        end))
        @test getfield(state, :methods).scaled.own == (:total,)
        @test state.fields == ()
    end
    # The arguments of an anonymous function with defaults have the same form, and stay arguments.
    plain = Base.remove_linenums!
    @test plain(ReactiveKernelMethods._kr_semicolons(:((a=1, b=2) -> (c=a, d=b)))) == plain(:((a=1, b=2) -> (; c=a, d=b)))
    let_inputs = (; x=1.5, n=2.0, pair=(; mu=1.0, n=3.0), other=(; mu=7.0, n=11.0), a=0.0)
    @testset "a name that a `let` binds is its own: $update" for (update, expected) in ((:around!, 5.0), (:alone!, 3.0),
            (:repeated!, 8.0), (:stepped!, 2.5), (:declared!, 3.0), (:later!, 7.0), (:whole!, 8.5), (:made!, 4.5), (:told!, 7.0),
            (:here!, 8.5), (:unknown!, 13.5), (:used!, 13.5), (:given!, 22.5), (:bound!, 9.0), (:beside!, 10.5), (:made_before!, 7.5),
            (:counted!, 16.5), (:over!, 9.5), (:given_one!, 8.5), (:given_two!, 4.5), (:looped!, 6.0), (:defined!, 24.75), (:taken!, 78.5),
            (:rest!, 25.5), (:armed!, 13.5), (:mapped!, 12.5), (:summed!, 12.5),
            (:named!, 21.0), (:passed!, 9.5), (:beside_field!, 32.5), (:caught!, -0.5))
        state = update === :given! ? S.let_equation : S.let_names
        s = compile_state_transition(state, update, let_inputs; outputs=(:a,), bindings=(; scale=u -> 3u))
        @test only(values(run!(s))) == expected
        @test only(values(transition!(prepare_julia(s)))) == expected
    end
    @test_throws "write the bound call to scale as a direct field equation or inside an if statement" compile_state_transition(
        S.let_names, :bound_inside!, let_inputs; outputs=(:a,), bindings=(; scale=u -> 3u))
    # A name of the method's own that a path has not assigned where it is read. Up to the version before, the read gave
    # what the state held under that name, which an earlier call may have left there.
    @testset "a method's own name is assigned on every path to its read" begin
        entry(y) = (; y, scale=3.0, xs=[1.0, 2.0], rounds=2)
        built(update; y=0.5) = owned(S.own_paths, update, entry(y), (:y, :scale))
        @testset "$method" for (update, method, name, read) in ((:branch!, "branched", "factor", "return factor * x"),
                (:loop!, "looped", "newest", "return newest"), (:generate!, "generated", "factor", "sum(factor * v[i]"),
                (:record!, "recorded", "pair", "return pair.low"))
            @test_throws "the method `$method` reads `$name` (at own_paths.jl:$(S.own_paths_line(read))), and a path to that " *
                "read does not assign it. A method without `!` owns every name that it assigns" built(update)
        end
        # The state's `factor`, which none of these reads, takes the value that its own update gives.
        @test only(values(run!(owned(S.own_paths, :hold!, entry(0.5), (:factor,))))) == 3.0
        # Built: the build decides the branch, or the name is an argument's. The state's `scale` stays.
        @testset "$update at $y" for (update, y, expected) in ((:size!, 0.5, 4.0), (:cap!, 0.5, 1.5), (:cap!, 5.0, 2.0))
            s = built(update; y)
            @test Tuple(values(run!(s))) == (expected, 3.0)
            @test Tuple(values(transition!(prepare_julia(s)))) == (expected, 3.0)
        end
    end
    # A method without `!` changes nothing, which is asked where its call is built, of what the call can write.
    @testset "a method without `!` that would change something is refused where it is called" begin
        nothing_changes = "A method without `!` assigns names of its own, one set for each call, may draw from a stream, and " *
            "returns values. It changes nothing else: it writes no field of the state, no part of one and no argument, also " *
            "not through a routine that it calls."
        writes_own(update) = owned(S.own_writes, update, (; v=[1.0, 2.0], w=[0.0, 0.0], rng=random_stream(3)), (:w,))
        @test_throws "the method `zeroed` writes `v`. $nothing_changes Name it `zeroed!` if it is to change `v`, or return the " *
            "new value and let its caller assign it" writes_own(:state!)
        # `v` is a plain value. With a `!` alone `cleared` would change its copy of it.
        @test_throws "the method `cleared` writes `v`, which this call gives it as `u`. $nothing_changes Return the new value " *
            "and let its caller assign it; or name the method `cleared!`, hand it the state that holds the value, and write " *
            "through a dot, as in `s.u[i] = ...`" writes_own(:argument!)
        @test_throws "the method `through` writes `v`. $nothing_changes" writes_own(:routine!)
        # A draw moves the stream on, and nothing else may write it. An update is handed a stream whole and
        # changes it, so there the `!` is enough. The text itself writes into the argument, which holds a stream, so the
        # words are those of that rule (`_check_given_argument`).
        @test_throws "the method `restarted` writes into its argument `stream`, which holds a named tuple or a stream. A " *
            "method without `!` changes nothing that it is given. Give the new value a name of its own, as in " *
            "`mine = (; stream..., field=value)`, and use that from there on; or name the method `restarted!`" writes_own(:restart!)
        # The name of an argument that holds a stream or a named tuple is not assigned: a draw before that would move
        # the caller's stream and one after it the new one. The same words where the build holds it as one value
        # (`own_draws`) and as a record.
        @testset "$name, held as $held" for (held, state) in (("one value", S.own_draws), ("a record", S.own_draws_record)),
                (name, update) in (("renamed", :rename!), ("replaced", :replace!))
            @test_throws "`r = ...` in `$name` gives another value to the name of an argument that holds a named tuple or a " *
                "stream. Give the new value a name of its own" owned(state, update, (; y=1.0, rng=random_stream(3)), (:y,))
        end
        # A transition that is such a method gives what the method returns. A name that it assigns and does not
        # return is its own and no output.
        own = (; v=[1.0, 2.0], w=[1.0 2.0; 3.0 4.0], total=0.5, u=[1.0, 2.0])
        @test_throws "output `moved` is a name that the method `doubled` assigns and does not return. A method without `!` owns " *
            "the names that it assigns, and a transition that is such a method gives what it returns: add `moved` to its " *
            "`return`, or name the method `doubled!` if it is to change the state's `moved`" owned(S.own_names, :doubled, own, (:moved,))
    end
    # What the refusal takes for the form. One entry of a tuple that the text writes is that entry, and `(; a) = r`
    # is the field `a`.
    @testset "one name and a comma on the left" begin
        first_entry(text) = ReactiveKernelMethods._takes_first_entry(Meta.parse(text).args...)
        @testset "`$text`" for text in ("a, = f(x)", "(a,) = f(x)", "a, = b", "a, = (b, c)", "a, = (; b)", "a, = (b=1,)",
                "a[1], = f(x)", "s.a, = f(x)")
            @test first_entry(text)
        end
        @testset "`$text` is none" for text in ("a = f(x)", "a, b = f(x)", "a, _ = f(x)", "(; a) = r", "(a,) = (b,)",
                "a, = (b + 1,)")
            @test !first_entry(text)
        end
        # The same form as a part of a larger left side, and the part that the refusal names.
        entry_part(text) = ReactiveKernelMethods._first_entry_part(first(Meta.parse(text).args))
        @testset "`$text` has the part `$found`" for (text, found) in (("a, (b,) = f(x)", "(b,)"),
                ("(a, (b,)) = f(x)", "(b,)"), ("(a,), b = f(x)", "(a,)"), ("a, (b, (c,)) = f(x)", "(c,)"),
                ("a, (s.b,) = f(x)", "(s.b,)"))
            @test string(entry_part(text)) == found
        end
        @testset "`$text` has none" for text in ("a, b = f(x)", "a, (b, c) = f(x)", "a, (; b) = f(x)", "(; a) = r",
                "a, = f(x)", "a = f(x)")
            @test isnothing(entry_part(text))
        end
    end
    @testset "refused where the method is built" begin
        # A default sees only the arguments declared before it. `k` is declared after `a`, and the state has no `k`.
        # Up to 0.1.96 `given!` was built, and the default of `a` read the 7 that the call gives for `k`.
        @testset "a default names a later argument that is nothing outside the call: $update" for update in (:left_out!, :given!)
            @test_throws "the default of `a` in `weigh_nowhere!` names `k`, an argument declared after `a`. A default sees " *
                "only the arguments declared before it" owned(S.default_nowhere, update, (; n=3.0, x=0.0), (:x,))
        end
        # The same for an update that the default calls. The call hands one over under the name, and the default does not
        # see it: the words say so, and not that the update is to be passed as an argument, which the text does.
        @test_throws UndefVarError S.julia_calls_nowhere(3.0, 0.0)
        @test_throws "the default of `a` in `weigh_missing!` calls `step_missing!`, an argument declared after `a`. A default " *
            "sees only the arguments declared before it, as in Julia, and no update `step_missing!` is defined outside the " *
            "call" owned(S.default_calls_nowhere, :given_missing!, (; n=3.0, x=0.0), (:x,))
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
        @test_throws "nested KernelSpec call has 2 argument(s), but its default HAVE boundary has 3 port(s)" called(:too_few!)
        @test_throws "tangent_or_default takes the arguments (:x, :curve, :rate); the call gives 2" called(:default_beside_a_function!)
        @test_throws "tangent returns line, but the call assigns 2 names" called(:two_names!)
        @test_throws "curve returns the record (; value, slope), which a record with the fields (:value, :other) cannot take" called(
            :other_record!)
        @test_throws "along is given a function of `bindings`, and such a call takes its arguments by position; write them " *
            "without keywords" called(:keywords!)
        @test_throws "along is a function given in `bindings`, which takes its arguments by position; write them without " *
            "keywords" called(:keywords!; bindings=(; curve, along=S.along))
        @test_throws "tangent is given a function of `bindings`, and such a call takes its arguments by position; write each " *
            "of them out, without `...`" called(:splat_to_a_kernel!)
        @test_throws "along is a function given in `bindings`, which takes its arguments by position; write each of them " *
            "out, without `...`" called(:splat_to_a_function!; bindings=(; curve, along=S.along))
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
        @test_throws "The argument `frame` of `own_first!` is read in the assignment that gives it its first value of the run; " *
            "until then it is `nothing`, which is no value of the run" fixes(:own_first_value!)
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
        # A named tuple with other fields than the table's, which gives a value of the run to a field that `constants`
        # fixes, is refused for the fixed field, by the table's name and with a dot. The words of a value that would be
        # written in part advise to assign the field alone, as in `bucket.rounds = n`, and that line is refused as well.
        @test_throws "`bucket` holds a record with fields fixed when the method is built, and takes one here that fixes others; " *
            "give that record another name" fixes(:table_other_fields!)
        @test_throws "a record with 3, fixed when the method is built, cannot take a value of the run in the same field: " *
            "what a field is when the method is built does not change while it runs" fixes(:whole_table_alike!)
        # With other fields the line is refused for those, and the words advise no field that is fixed.
        @test_throws "`t.bucket = ...` in `retable!` gives `t.bucket` a named tuple with the fields (:rounds,), and " *
            "`t.bucket` holds a named tuple with the fields (:loading, :weight, :structured, :baseline, :rounds). Other " *
            "methods of the state may read `t.bucket` with those fields, so it takes a named tuple with the same fields " *
            "only. Give the new named tuple a name of its own" fixes(:whole_table_anew!)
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
        # words of the write of the one field, and says what to write in its place. Built with `enabled` left
        # out of the copy, `add!` would keep the arm for `fast` without a word.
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
        # The other way round with a `Symbol` of `constants`, which no quantity of the run can hold. Built
        # with the field left out without a word, `level` would stay 4.0, and the method would give 6.0.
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
        # An entry with another value of a field that is fixed when the method is built is not stored.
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
        # The same of a value that a method without `!` has to itself, by the name that its text has.
        entries_of(x, w) = owned(S.replaces_entries, :go!, (; x, rows=[1, 3], w, out=[0.0, 0.0, 0.0]), (:out,))
        @test_throws "mine at 2 indices takes an array of size (2,); w has size (1,)" entries_of([1.0, 2.0, 3.0], [5.0])
        @test only(values(run!(entries_of([1.0, 2.0, 3.0], [5.0, 6.0])))) == [5.0, 2.0, 6.0]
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
                    # The black boxes that the program of the case calls, which are the names that `bind` of
                    # its module takes. They are read off the program and not off the module's text, so a
                    # module that loses a read of its target does not pass.
                    takes = sort!(unique!([String(site.kernel) for site in resolved_kernel_sites(s.program)]))
                    println(io, "    (\"$name\", ", _python(s.inputs), ", (", map(x -> _python_output(x) * ", ", expected)...,
                        "), (", map(t -> "\"$t\", ", takes)..., ")),")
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

@testset "An input may have a name that the lowering gives a value of its own" begin
    inputs = (; result=[1.0 2.0; 3.0 4.0], value=[10.0, 20.0, 30.0], v=[1.0, 2.0], x=0.0)
    build(name; given=inputs, kw...) = compile_state_transition(UpdateSyntax.lowering_names, name, given; outputs=(:x,), kw...)
    for (name, expected) in ((:apart!, 7.0), (:both!, 77.0))
        s = build(name)
        @test only(values(run!(s))) == expected
        @test only(values(transition!(prepare_julia(s)))) == expected
    end
    # The kernel of the method, which C++ is written from, spells the input `result` as its port `v_result`.
    kernel = resolved_kernel(build(:both!))
    @test :v_result in kernel.have_names && :value in kernel.have_names && :result ∉ kernel.have_names
    # An input's example still gives a layout to a value of the lowering's that no equation gives one, as before.
    alike = (; inputs..., result=[0.0, 0.0], value=[0.0, 0.0])
    @test only(values(run!(build(:unseen!; given=alike, bindings=(; opaque=u -> 2 .* u))))) == 6.0
    for (name, expected) in ((:scaled!, 12.0), (:shared!, 7.0))
        s = compile_state_transition(UpdateSyntax.redrawn, name, (; noise=[0.0, 0.0], v=[1.0, 2.0], x=0.0);
            outputs=(:x,), bindings=(; opaque=u -> 2 .* u))
        @test only(values(run!(s))) == expected
    end
    # Without such an example the layout is not known.
    @test_throws "cannot infer sampler layout" compile_state_transition(UpdateSyntax.unnamed_picks, :unseen!, (; v=[1.0, 2.0], x=0.0);
        outputs=(:x,), bindings=(; opaque=u -> 2 .* u))
    # The value has both names, one after the other. Where the examples differ, neither says what it is: by one of them
    # `v` is read by an array of indices, and by the other by one index.
    bindings = (; opaque=u -> [2, 2])
    alike = (; inputs..., result=[1, 1], value=[1, 1])
    @test only(values(run!(build(:at_picked!; given=alike, bindings)))) == 4.0
    for (result, value) in (([1, 1], 1), (1, [1, 1]))
        differ = (; inputs..., result, value)
        said = try
            build(:at_picked!; given=differ, bindings)
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin(r"those of the inputs `(result|value)` and `(result|value)`, whose examples differ: ", said)
        @test occursin("`result`", said) && occursin("`value`", said) && occursin("hints=(; drawn=...)", said)
        # What the refusal says to do.
        @test only(values(run!(build(:at_drawn!; given=differ, bindings, hints=(; drawn=[1, 1]))))) == 4.0
    end
    # An example that the build has read a line by is the layout at the end too, or the text is refused.
    late(at) = compile_state_transition(UpdateSyntax.late_rows, :go!, (; at, rows=[1, 1], v=[1.0, 2.0], x=0.0);
        outputs=(:x, :rows), bindings)
    @test values(run!(late([1, 1]))) == (4.0, [2, 2])
    @test_throws "a line of the text was read by the example of the input `at`, `Int64`" late(1)
    # An update that only reads such a value is not asked what it is.
    @testset "a value of unknown fields is handed to an update that reads it, with an input `at`" begin
        s = compile_state_transition(UpdateSyntax.late_told, :go!, (; at=1, rows=[1, 1], v=[1.0, 2.0], x=0);
            outputs=(:x, :rows), bindings)
        @test values(run!(s)) == (4.0, [2, 2])
        @test values(transition!(prepare_julia(s))) == (4.0, [2, 2])
    end
    # A copy does not read its source by such an example: `at` is an array here, or a named tuple with other fields
    # than those of the input `at`.
    @testset "a copy says what a value is, whatever the input `at` is: $(repr(at))" for (at, rows, made) in (
            (1, [1, 1], [2, 2]), ([1, 1], [1, 1], [2, 2]), ((; a=1.0), (; mu=1.0, n=1.0), (; mu=2.0, n=3.0)))
        s = compile_state_transition(UpdateSyntax.late_copies, :go!, (; at, rows, v=[1.0, 2.0]); outputs=(:rows,),
            bindings=(; opaque=u -> made))
        @test values(run!(s)) == (made,)
        @test values(transition!(prepare_julia(s))) == (made,)
    end
end

@testset "an argument of a kernel's call that is no name is computed once, in the equation of the call" begin
    K = KernelArguments
    # What `f` gives, and what it throws in words. One of the two is empty.
    attempt(f) = try
        (f(), "")
    catch err
        (nothing, sprint(showerror, err))
    end
    # For a probe: what `f` gives, or the first words of what it throws.
    probed(f) = try
        string(f())
    catch err
        first(sprint(showerror, err), 300)
    end
    @testset "the text `$name` is defined" for texts in (ARGUMENT_KERNELS, ARGUMENT_TEXTS, TAKEN_TEXTS), name in keys(texts)
        @test texts[name] == "defined"
    end
    # A call that the kernel cannot take is refused where the text is defined, in the words of ReactiveKernels and with
    # the call as the author wrote it: a step, a draw and a field `at.x` have names of the build's making in the equation.
    placed(call, instead, name="v", kernel="times_sum") = "ArgumentError: `$call` gives the keyword `$name`, but the kernel " *
        "`$kernel` takes `$name` by position: write `$instead`"
    foreign(call, name) = "ArgumentError: `$call` gives the keyword `$name`, which the kernel `times_sum` does not take; its " *
        "call is `times_sum(v)`"
    counted_out(call, n, kernel, instead) = "ArgumentError: `$call` gives $n argument(s) by position, but the kernel " *
        "`$kernel` takes 1; its call is `$instead`"
    named = placed("times_sum(v = x)", "times_sum(x)")
    drawn = "randn(rng, Float64, length(x))"
    refusals = (;
        keyword=named,
        keyword_of_expression=placed("times_sum(v = 2 .* x)", "times_sum(2 .* x)"),
        keyword_inside=named,
        keyword_of_no_input=foreign("times_sum(w = x)", "w"),
        keyword_beside=placed("weighs(transpose(x); y = y)", "weighs(transpose(x), y)", "y", "weighs"),
        keyword_of_a_field=placed("times_sum(v = at.x)", "times_sum(at.x)"),
        keyword_in_arm=named, keyword_after_and=named, keyword_in_loop=named, keyword_in_function=named,
        keyword_in_known_arm=named, keyword_in_absent_arm=named, keyword_in_typed_arm=named, keyword_in_sized_arm=named,
        keyword_in_named_arm=named, keyword_beside_step=named, keyword_after_step=named,
        keyword_of_step=placed("times_sum(v = given!())", "times_sum(given!())"),
        keyword_of_draw=placed("times_sum(v = $drawn)", "times_sum($drawn)"),
        keyword_in_keyword=placed("weighs(r = transpose(times_sum(v = x)), y = y)", "weighs(transpose(times_sum(v = x)), y)",
            "r", "weighs"),
        keyword_of_a_view=foreign("times_sum(want = :whole)", "want"),
        one_too_many="ArgumentError: nested KernelSpec call has 2 argument(s), but its default HAVE boundary has 1 port(s)",
        keyword_by_position=counted_out("stretches(x, 3.0)", 2, "stretches", "stretches(x; factor)"),
        several_by_position=counted_out("parted_by(x, 0.25)", 2, "parted_by", "parted_by(v; rate)"),
        several_without_the_first=counted_out("parted_by(rate = x)", 0, "parted_by", "parted_by(v; rate)"),
        keyword_through_a_module=placed("Within.grown(x = given!())", "Within.grown(given!())", "x", "Within.grown"))
    @test keys(refusals) == keys(REFUSED_ARGUMENT_TEXTS)
    @testset "the text `$name` is refused where it is defined" for name in keys(refusals)
        @test REFUSED_ARGUMENT_TEXTS[name] == refusals[name]
    end
    # A statement is said on one line, and a choice in it as it is written: Julia prints `c ? a : b` as an `if` over
    # several lines. Parentheses stand where the choice is no whole right side, argument or arm.
    said_as = ReactiveKernelMethods._statement_said
    @test said_as(:(total = flag ? times_sum(v=x) : x)) == "total = flag ? times_sum(v = x) : x"
    @test said_as(:(a += (small ? 1.0 : 0.0) + (large ? 2.0 : 0.0))) == "a += (small ? 1.0 : 0.0) + (large ? 2.0 : 0.0)"
    @test said_as(:(a = f(c ? x : y, k=(d ? 1 : 2)))) == "a = f(c ? x : y, k = d ? 1 : 2)"
    @test said_as(:(a = (c ? d : e) ? 1 : 2)) == "a = (c ? d : e) ? 1 : 2"
    @test said_as(:(a = -(c ? 1 : 2))) == "a = -(c ? 1 : 2)"
    @test said_as(:(y = 2 * nowhere(x))) == "y = 2 * nowhere(x)"
    # Where Julia prints a call in parentheses of its own, the choice has that one pair.
    @test said_as(:(y = (c ? a : b)')) == "y = (c ? a : b)'"
    @test said_as(:(y = (c ? a : b)[1] + (c ? a : b).field)) == "y = (c ? a : b)[1] + (c ? a : b).field"
    @test said_as(:(y = (c ? f : g)(x))) == "y = (c ? f : g)(x)"
    # The words have a statement as Julia prints it, which is not always as it is written: a number before a name is
    # printed without the `*`.
    @test said_as(:(y = (fast ? x : 2 * x) + nowhere(x))) == "y = (fast ? x : 2x) + nowhere(x)"
    built(name, inputs) = attempt(() -> compile_state_transition(getfield(K, name), :go!, inputs; outputs=(:total,)))
    x, y = [1.0, 2.0, 5.0], [0.5, 0.5, 1.0]
    # The shape of such a statement is the kernel's own for the shape of the argument. A kernel is asked in the
    # second pass (`_layout_expr`), so the first pass has none, as for a name in that place.
    example(text, again) = ReactiveKernelMethods._kept_example(
        ReactiveKernelMethods._MathLayout([:x, :y], Any[text], K)(Any[x, y]; again))
    for text in (:(times_sum(2 .* x)), :(y .+ times_sum(2 .* x) ./ 2), :(times_sum(times_sum(x))))
        @test example(text, false) === ReactiveKernelMethods._unknown_layout
        @test example(text, true) isa Vector{Float64} && size(example(text, true)) == (3,)
    end
    @test example(:(weighs(transpose(x), y)), true) isa Float64
    # Several results are a named tuple, and each has the shape that the kernel's equations give it.
    parts = example(:(parted_by(x; rate=0.25)), true)
    @test keys(parts) == (:low, :high) && all(part -> part isa Vector{Float64} && size(part) == (3,), parts)
    @test example(:(parted_by(x; rate=0.25)), false) === example(:(bent(x)), true) === ReactiveKernelMethods._unknown_layout
    @test example(:(orders(transpose(x))), true) === ReactiveKernelMethods._unknown_layout

    # Twice x is [2, 4, 10] and its sum is 16, so `times_sum` gives [32, 64, 160]. Handed `x` in the place of the
    # argument it would give [8, 16, 40]: plain Julia holds first that the two differ, alone and inside the
    # expression, where half of the result is added to y. `times_sum` of [8, 16, 40], whose sum is 64, is
    # [512, 1024, 2560]. The last case is x'y, a number: the kernel's own equation has a transposed vector there, as
    # `transpose(x) * y` in one equation has.
    plain_times_sum(v) = v .* sum(v)
    scaled = [32.0, 64.0, 160.0]
    @test plain_times_sum(2 .* x) == scaled
    @test plain_times_sum(x) == [8.0, 16.0, 40.0]
    @test y .+ scaled ./ 2 == [16.5, 32.5, 81.0]
    @test y .+ plain_times_sum(x) ./ 2 == [4.5, 8.5, 21.0]
    @test plain_times_sum(plain_times_sum(x)) == [512.0, 1024.0, 2560.0]
    cases = [("alone", (; x), scaled), ("named", (; x), scaled), ("inside", (; x, y), y .+ scaled ./ 2),
        ("named_inside", (; x, y), y .+ scaled ./ 2), ("nested", (; x), [512.0, 1024.0, 2560.0]),
        ("turned", (; x, y), 6.5)]
    transitions = Tuple{String,Any,Any}[]
    @testset "`$name` on the interpreter and as compiled Julia" for (name, inputs, expected) in cases
        s, why = built(Symbol(name), inputs)
        @test why == ""
        isnothing(s) && continue
        push!(transitions, (name, s, expected))
        @test only(values(run!(s))) ≈ expected
        @test only(values(transition!(prepare_julia(s)))) ≈ expected
        # A probe, nothing asserted: the one kernel of ReactiveKernels that C++ is written from, and the text of the
        # C++. This file runs neither for a text in which an update assigns a name of its own.
        one_kernel() = ReactiveKernels.prepare(resolved_kernel(s); want=:result)(
            (s.inputs[n] for n in s.program.inputs)...)
        as_one_kernel = probed(() -> (r = one_kernel(); only(r isa NamedTuple ? values(r) : (r,)) ≈ expected))
        as_cpp = probed(() -> cpp_source(s; name=Symbol(:argument_, name)) isa String)
        @info "probe: an update whose kernel takes an expression" name as_one_kernel as_cpp
    end

    # The argument is computed once where the kernel reads it twice: `tallied` counts its calls. Three times 2 is
    # 6, and 6 * 6 + 6 is 42. The count starts behind the builds.
    counted, why_counted = built(:tallies, (; x=2.0))
    @test why_counted == ""
    if !isnothing(counted)
        native, why_native = attempt(() -> prepare_julia(counted))
        @test why_native == ""
        K.TALLY[] = 0
        @test only(values(run!(counted))) == 42.0
        @test K.TALLY[] == 1
        isnothing(native) || @test only(values(transition!(native))) == 42.0
        isnothing(native) || @test K.TALLY[] == 2
    end

    # A kernel whose own equation has no shape for the transposed vector is refused at the line that calls it,
    # in the words for a name in that place.
    unordered, said = built(:unordered, (; x))
    @test isnothing(unordered) && occursin("cannot infer sampler layout for total: the build knows no shape for the " *
        "result of `total = orders(transpose(x))`", said)

    # A call with a keyword, without an argument that has a default, or with a splat gives what the same statements give
    # in plain Julia. That value is written out beside each, so that a function of `JuliaArguments` cannot be wrong with
    # its kernel. Where a call is made as the run comes to it, in an arm, a loop or a function, the same holds.
    both_ways(s) = (only(values(run!(s))), only(values(transition!(prepare_julia(s)))))
    @testset "`$name` gives what plain Julia gives" for (name, (_, inputs, expected)) in pairs(TAKEN_CALLS)
        @test taken_by_julia(name) == expected
        s, why = built(taken_name(name), inputs)
        @test why == ""
        isnothing(s) && continue
        # The module of JAX is asked below for a keyword on a straight line.
        name in (:own_keyword, :keyword_inside_a_sum, :several_by_keyword) && push!(transitions, (string(name), s, expected))
        @test all(value -> value ≈ expected, both_ways(s))
    end
    # The value of a keyword is what a step returns.
    @test all(==([3.0, 6.0, 15.0]), both_ways(first(built(:keyword_of_a_step, (; x)))))
    # A splat has a length where the method is built.
    @test last(built(:splat_too_long, (; both=(2.0, y, 3.0)))) == "ArgumentError: nested KernelSpec call has 3 argument(s), " *
        "but its default HAVE boundary has 2 port(s)"

    # The build computes no default. A number has a shape by its type, and an array has none: the refusal says so, and
    # each way out that it names builds the method. The defaults of `bent` and `bent_parts` are [0.5, 2.0, 1.0].
    no_shape(listed, line) = "ArgumentError: cannot infer sampler layout for $listed: the build knows no shape for the result " *
        "of `$line`. "
    left_out(call, instead) = "The call `$call` leaves out `slopes`. The build computes no default and knows no shape for " *
        "this one. Hand the argument over, as in `$instead`. "
    @test last(built(:array_left_out, (; x))) == no_shape("total", "total = bent(2 .* x)") *
        left_out("bent(2 .* x)", "bent(2 .* x; slopes = value)") * "In an update, an earlier line can start the name from a " *
        "value whose shape is known, as `total = zero(x)` does. Where the function that builds the method takes `hints`, an " *
        "example of the value does it too: `hints=(; total=value)`"
    @test startswith(last(built(:array_left_out_through_a_module, (; x))), no_shape("total", "total = Within.slanted(2 .* x)") *
        left_out("Within.slanted(2 .* x)", "Within.slanted(2 .* x; slopes = value)"))
    @test last(built(:array_of_several_left_out, (; x))) == no_shape("r.low, r.high, total", "r = bent_parts(x)") *
        left_out("bent_parts(x)", "bent_parts(x; slopes = value)") * "In an update, an earlier line can start the name from " *
        "values whose shapes are known, as `r = (; low=zero(x), high=zero(x))` does. Where the function that builds the " *
        "method takes `hints`, an example of each result does it too: `hints=(; bent_parts=(; low=value, high=value))`"
    @test all(==([1.0, 2.0, 10.0]), both_ways(first(built(:array_given, (; x, y)))))
    hinted(name, hints) = compile_state_transition(getfield(K, name), :go!, (; x); outputs=(:total,), hints)
    @test all(==([1.0, 8.0, 10.0]), both_ways(hinted(:array_left_out, (; total=x))))
    @test all(==(x), both_ways(hinted(:array_of_several_left_out, (; bent_parts=(; low=x, high=x)))))

    # A kernel that is defined below the text is called when the method runs. The build asks ReactiveKernels for the call
    # too, in the same words. Its several results have names only in a call that gives every argument by position.
    # It asks every such call: also after a line that gave the name its shape, and in an arm that a run may not come to.
    below = placed("times_below(v = x)", "times_below(x)", "v", "times_below")
    @test last(built(:keyword_of_a_kernel_below, (; x))) == below
    @test last(built(:started_keyword_of_a_kernel_below, (; x))) == below
    @test last(built(:keyword_below_in_an_arm, (; x))) == below
    @test last(built(:keyword_of_a_module_below, (; x))) == placed("Below.lowered(v = x)", "Below.lowered(x)", "v", "Below.lowered")
    @test last(built(:several_of_a_module_below, (; x))) == no_shape("total", "total = (Below.apart(x)).high") * "The kernel " *
        "`Below.apart` has several results and is defined below the text, so ReactiveKernels did not find their names where " *
        "it read this call. Define `Below.apart` above the text"
    @test all(==([2.0, 4.0, 10.0]), both_ways(first(built(:default_of_a_kernel_below, (; x)))))
    @test all(==([2.0, 4.0, 10.0]), both_ways(first(built(:module_below, (; x)))))
    @test all(==([1.5, 3.0, 7.5]), both_ways(first(built(:module_below_by_place, (; x)))))
    @test all(==([3.0, 5.0, 11.0]), both_ways(first(built(:value_with_functions, (; x)))))
    @test last(built(:several_of_a_kernel_below, (; x))) == no_shape("r, r.low, r.high, total",
        "r = parted_below(x; rate = 0.25)") * "The kernel `parted_below` has several results and is defined below the text, so " *
        "ReactiveKernels did not find their names where it read this call. Define `parted_below` above the text"
    @test last(built(:several_left_out_below, (; x))) == "ArgumentError: parted_below takes the arguments (:v, :rate); the " *
        "call gives 1. An argument with a default can be left out where `parted_below` is defined above the text that calls it"
    @test all(==([1.75, 3.5, 8.75]), both_ways(first(built(:several_by_place_below, (; x)))))

    # The equations of a state take the results of a kernel by their place, as an update does: a quarter of x and the rest
    # of it, and two halves for the default of `parted`.
    quarters = [1.75, 3.5, 8.75]
    @testset "`$name` among the equations of a state" for (name, expected) in pairs((; state_by_keyword=quarters,
            state_by_position=quarters, state_default=[1.5, 3.0, 7.5], state_through_a_module=quarters,
            state_inside_a_sum=[8.0, 16.0, 40.0]))
        s, why = built(name, (; x))
        @test why == ""
        isnothing(s) || @test all(==(expected), both_ways(s))
    end
    # Two halves of 2, so three times x.
    @test all(==([3.0, 6.0, 15.0]), both_ways(first(built(:state_function_of_a_module, (; x, rate=2.0)))))
    @test last(built(:state_with_three_names, (; x))) == "ArgumentError: parted returns the 2 results low, high, and the " *
        "line has 3 names; give each result a name, as in `low, high = parted(...)`"
    # Two halves of x from a kernel that is defined below the text, with an example of each, and twice x.
    @test all(==([3.5, 7.0, 17.5]), both_ways(hinted(:state_module_below, (; low=x, high=x))))
    @test occursin(left_out("bent_parts(x)", "bent_parts(x; slopes = value)") * "Where the function that builds the method " *
        "takes `hints`, an example of each result does it: `hints=(; bent_parts=(; low=value, high=value))`",
        last(built(:state_array_left_out, (; x))))
    # The second result is what the first leaves of x, so the two add up to x.
    @test all(==(x), both_ways(hinted(:state_array_left_out, (; bent_parts=(; low=x, high=x)))))

    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run these updates under JAX"
    else
        mktempdir() do dir
            open(joinpath(dir, "cases.py"), "w") do io
                println(io, "import numpy as np\nCASES = (")
                for (name, s, expected) in transitions
                    source, why_source = attempt(() -> jax_source(s))
                    @test why_source == ""
                    isnothing(source) && continue
                    write(joinpath(dir, "case_$name.py"), source)
                    # The names that `bind` of the module takes, read off the program as for the cases above.
                    takes = sort!(unique!([String(site.kernel) for site in resolved_kernel_sites(s.program)]))
                    println(io, "    (\"$name\", ", _python(s.inputs), ", (", _python_output(expected), ", ), (",
                        map(t -> "\"$t\", ", takes)..., ")),")
                end
                # The driver compares the shape of each result too: an array of one entry in the place of the
                # number of `turned` would pass its comparison of the values.
                println(io, ")\nSHAPES = True")
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "update_syntax.py")) $dir`; stdout, stderr))
        end
    end
end

# Where a method writes `name` by index: `true` for a write inside a branch.
function indexed_writes(x, name, inside=false, found=Bool[])
    RKM = ReactiveKernelMethods
    if x isa RKM.Sequence
        foreach(i -> indexed_writes(i, name, inside, found), x.instructions)
    elseif x isa RKM.Choose
        indexed_writes(x.yes, name, true, found)
        indexed_writes(x.no, name, true, found)
    elseif x isa RKM.Repeat
        indexed_writes(x.body, name, inside, found)
    elseif x isa RKM.While
        isnothing(x.test) || indexed_writes(x.test, name, inside, found)
        indexed_writes(x.body, name, inside, found)
    elseif x isa RKM.Transition && x.kernel isa RKM._ReplaceSlice && x.outputs == (name,)
        push!(found, inside)
    end
    found
end

@testset "Indexed writes stored outside their branches" begin
    S = UpdateSyntax
    ring = (; rows=[1.0 2.0; 3.0 4.0; 5.0 6.0], draws=zeros(2, 4), slot=2, x=[10.0, 20.0], picked=true, n=4, count=3)
    build(update, array; kw...) = compile_state_transition(S.stored, update, ring; outputs=(array,), kw...)
    # As written, the write stands in its branch. Stored outside, each array
    # has one store, after the outermost branch, and the same result.
    @testset "$update" for (update, array, written) in ((:keep!, :rows, 1), (:add!, :rows, 1), (:either!, :rows, 2),
            (:columns!, :draws, 1), (:leave!, :rows, 1), (:skip!, :draws, 1))
        plain, outside = build(update, array), build(update, array; stored_outside=(:rows, :draws))
        @test indexed_writes(plain.method.body, array) == fill(true, written)
        @test indexed_writes(outside.method.body, array) == [false]
        @test only(values(run!(plain))) == only(values(run!(outside)))
    end
    # An array that is not named keeps its write where it stands.
    @test indexed_writes(build(:keep!, :rows; stored_outside=(:draws,)).method.body, :rows) == [true]
    # What cannot be stored after the branch is refused, and builds as written.
    @testset "$update is refused" for (update, message) in (
            (:twice!, "two writes to it can run before the store: the write of `x` to `rows` at index `slot` and " *
                "the write of `x` to `rows` at index `count`"),
            (:read_after!, "the statement that assigns `x` reads `rows` before that"),
            (:loop_inside!, "the write of `x` to `rows` at index `k` is in a loop inside the branch"),
            (:whole!, "the branch also assigns `rows` as a whole"),
            (:condition_after!, "reads `rows` before that"),
            (:count_after!, "reads `rows` before that"))
        @test build(update, :rows) isa SamplerTransition
        @test_throws message build(update, :rows; stored_outside=(:rows, :draws))
    end
    @testset "two_axes! is refused" begin
        @test build(:two_axes!, :draws) isa SamplerTransition
        @test_throws "the branch writes it along two different axes or from two different first indices" build(
            :two_axes!, :draws; stored_outside=(:draws,))
    end
    # The branch notes the index and the entry as they are, and the store after it takes them so. As written, a store
    # in its branch converts what it is given, so a text with an entry or an index of another type than the array's
    # builds. Stored outside it is refused, and by the write that the author made, not by a name of the build's.
    said(write, rest) = "is stored outside its branch (`stored_outside`), but the write of $write " * rest
    @testset "another type: $update with $(only(keys(other)))" for (update, other, message) in (
            (:leave!, (; x=Float32[10.0, 20.0]), said("`x` to `rows` at index `slot`", "gives a value of type " *
                "`Vector{Float32}` and size (2,), and what it replaces in `rows` is a value of type " *
                "`Vector{Float64}` and size (2,). Stored after the branch, the value is not converted")),
            (:leave!, (; slot=Int32(2)), said("`x` to `rows` at index `slot`", "has an index of type `Int32`, and " *
                "the index that is stored after the branch is an `$Int`")))
        other_build(; kw...) = compile_state_transition(S.stored, update, (; ring..., other...); outputs=(:rows,),
            kw...)
        @test other_build() isa SamplerTransition
        @test_throws message other_build(; stored_outside=(:rows,))
    end
    # An entry of a vector is a number. One that the statement computes has no name of the author's.
    weighted(update; kw...) = compile_state_transition(S.stored_weights, update,
        (; weights=[0.5, 0.25, 0.25], slot=2, picked=true, unit=1); outputs=(:weights,), kw...)
    @testset "another type: $update" for (update, write) in ((:named!, "`unit`"), (:literal!, "a computed value"))
        @test weighted(update) isa SamplerTransition
        @test_throws said("$write to `weights` at index `slot`", "gives a value of type `$Int`, and what it replaces " *
            "in `weights` is a value of type `Float64`") weighted(update; stored_outside=(:weights,))
    end
    # A name that no branch writes by index is taken without a word: there is nothing to move.
    @test only(values(run!(build(:keep!, :rows; stored_outside=(:x,))))) == only(values(run!(build(:keep!, :rows))))
    @test_throws "`stored_outside` names `absent`, which is no quantity of this method" build(:keep!, :rows;
        stored_outside=(:absent,))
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

# A call of a Julia function with a keyword on each side of the `;` and a step before the `;`. Julia reads the keyword
# before the `;` after the step: `by` is the 4 that `tick!` leaves, and `x` is 8 + 4. Julia 1.10.12 to 1.14.0-beta2
# give 12, with a dot and without one. 0.1.96 read the name of the dotted call before the step and gave 11.
# ReactiveKernels takes the call without a dot since 0.2.330; before, Julia refused what it wrote for the call where
# the text is defined. The text is defined inside the test, so that a refusal is this test's and not the file's.
# Written and not run.
@testset "a call with a keyword on each side of the `;` reads the one before it after a step: `$call`" for call in (
        :(shifted.(by=n, tick!(); scale=1.0)), :(shifted(by=n, tick!(); scale=1.0)))
    text = quote
        tick!() = begin
            n += 1
            return 2n
        end
        read_both!() = begin
            x = $call
        end
    end
    julia = Core.eval(UpdateSyntax, :(function (n, x)
        $(text.args...)
        read_both!()
        (x, n)
    end))
    @test Base.invokelatest(julia, 3.0, 0.0) == (12.0, 4.0)
    state = Core.eval(UpdateSyntax, :(@kernel both_sides(n, x) = begin
        $(text.args...)
    end))
    s = Base.invokelatest(compile_state_transition, state, :read_both!, (; n=3.0, x=0.0); outputs=(:x, :n))
    @test isapprox_values(values(Base.invokelatest(run!, s)), (12.0, 4.0))
    @test isapprox_values(values(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s))), (12.0, 4.0))
end

# An assignment inside an expression. Julia gives the name its value, and an equation gives one to its result alone: up
# to 0.1.96 the name kept what it had, without a word. Each text stands beside its value in plain Julia, `x`, `n` and `w`
# after the update, and is refused where it is defined. The words have the assignment as it is written.
const ASSIGNED_WITHIN = (
    ("in an arm of a choice of the run", "n += 1.0", (2.0, 4.0, [1.0, 2.0]), (:(go!() = (x = flag ? (n += 1.0; 2.0) : 3.0)),)),
    ("as an operand", "n = 5.0", (6.0, 5.0, [1.0, 2.0]), (:(go!() = (x = 1.0 + (n = 5.0))),)),
    ("in a block", "n = 5.0", (6.0, 5.0, [1.0, 2.0]), (:(go!() = (x = (n = 5.0; n + 1.0))),)),
    ("in the condition of an `if`", "n = 5.0", (1.0, 5.0, [1.0, 2.0]), (:(go!() = begin
        if (n = 5.0) > u
            x = 1.0
        end
    end),)),
    ("in the condition of a `while`", "n -= 1.0", (2.0, 0.0, [1.0, 2.0]), (:(go!() = begin
        while (n -= 1.0) > 0
            x += 1.0
        end
    end),)),
    ("in the argument of a function", "n = 7.0", (3.0, 7.0, [1.0, 2.0]), (:(go!() = (x = max(n, (n = 7.0; 1.0)))),)),
    ("in the argument of an update", "n = 7.0", (8.0, 7.0, [1.0, 2.0]),
        (:(add!(a) = (x = a + n)), :(go!() = add!(flag ? (n = 7.0; 1.0) : 1.0)))),
    ("in a value of a `return`", "n = 7.0", (4.0, 7.0, [1.0, 2.0]), (:(ends!() = begin
        return n, (n = 7.0; 1.0)
    end), :(go!() = begin
        a, b = ends!()
        x = a + b
    end))),
    ("in the default of an argument", "n = 5.0", (6.0, 5.0, [1.0, 2.0]), (:(go!(a = (n = 5.0) + 1.0) = (x = a)),)),
    ("in an anonymous function", "n += a", (6.0, 6.0, [1.0, 2.0]), (:(go!() = (x = sum(a -> (n += a; 2a), w))),)),
    ("in the short form of a function", "n += a", (6.0, 6.0, [1.0, 2.0]), (:(go!() = (x = begin
        g(a) = (n += a; 2a)
        sum(map(g, w))
    end)),)),
    ("in the default of a function's argument", "n = 5.0", (6.0, 5.0, [1.0, 2.0]), (:(go!() = (x = begin
        g(a, b=(n = 5.0; b = 1.0)) = a + b
        g(n + 2.0)
    end)),)),
    ("of the value of a step", "n = tick!()", (9.0, 8.0, [1.0, 2.0]), (:(go!() = (x = (n = tick!(); n + 1.0))),)),
    ("into an entry", "w[1] = 4.0", (6.0, 3.0, [4.0, 2.0]), (:(go!() = (x = (w[1] = 4.0; sum(w)))),)),
    ("into a whole array", "w .= 2.0", (4.0, 3.0, [2.0, 2.0]), (:(go!() = (x = sum(w .= 2.0))),)),
    # Nothing is lost where only the expression names `t`. The build stopped at such a text for want of a shape of `t`.
    ("of a name that only the expression has", "t = 2u", (3.0, 3.0, [1.0, 2.0]), (:(go!() = (x = (t = 2u; t + 1.0))),)),
    ("in an equation of the state", "n = 5.0", (6.0, 5.0, [1.0, 2.0]), (:(total = (n = 5.0) + u), :(go!() = (x = total)))),
)
# The same places without a write that is lost: Julia runs the assignment as a statement, or the build decides the choice.
const ASSIGNED_BESIDE = (
    ("in an arm of a choice that the build decides", (2.0, 4.0), (:(go!() = (x = isnothing(part) ? (n += 1.0; 2.0) : 3.0)),)),
    ("after `&&`", (8.0, 4.0), (:(go!() = begin
        u > 0 && (n += 1.0)
        x = 2n
    end),)),
    ("in a block after `&&`, as the last line", (8.0, 4.0), (:(go!() = begin
        x = 1.0
        flag && begin
            n += 1.0
            x = 2n
        end
    end),)),
    ("in an `if` after `||`, as the last line", (8.0, 4.0), (:(go!() = begin
        x = 1.0
        u < 0 || if flag
            n += 1.0
            x = 2n
        end
    end),)),
    ("into a whole array after `&&`, as the last line", (4.0, 3.0), (:(fills!() = begin
        flag && (w .= 2.0)
    end), :(go!() = begin
        fills!()
        x = sum(w)
    end))),
    ("of one value to two names", (2.0, 2.0), (:(go!() = (x = n = 2u)),)),
    # Julia has read what stands before the choice when the arm runs.
    ("in such an arm after a name", (5.0, 4.0), (:(go!() = (x = n + (isnothing(part) ? (n += 1.0; 2.0) : 3.0))),)),
    ("in such an arm after a value", (8.0, 4.0), (:(go!() = (x = 2n + (isnothing(part) ? (n += 1.0; 2.0) : 3.0))),)),
    ("in such an arm before a name", (6.0, 4.0), (:(go!() = (x = (isnothing(part) ? (n += 1.0; 2.0) : 3.0) + n)),)),
    ("in two such arms", (19.0, 8.0), (:(go!() = (x = n + (isnothing(part) ? (n += 1.0; 2.0) : 3.0) * (isnothing(part) ? (n *= 2.0; n) : 3.0))),)),
    ("in such an arm inside another", (5.0, 4.0),
        (:(go!() = (x = n + (isnothing(part) ? (isnothing(part) ? (n += 1.0; 2.0) : 0.0) : 3.0))),)),
    ("in such an arm of an argument", (3.0, 7.0), (:(go!() = (x = max(n, isnothing(part) ? (n = 7.0; 1.0) : 1.0))),)),
    ("in such an arm of an update's argument", (4.0, 7.0),
        (:(add!(a, c) = (x = a + c)), :(go!() = add!(n, isnothing(part) ? (n = 7.0; 1.0) : 1.0)))),
    ("in such an arm of a `return`", (4.0, 7.0), (:(ends!() = begin
        return n, (isnothing(part) ? (n = 7.0; 1.0) : 1.0)
    end), :(go!() = begin
        a, b = ends!()
        x = a + b
    end))),
    ("in such an arm of a named tuple", (4.0, 7.0), (:(go!() = begin
        r = (; a=n, b=(isnothing(part) ? (n = 7.0; 1.0) : 1.0))
        x = r.a + r.b
    end),)),
    ("into a whole array in such an arm", (4.0, 3.0), (:(go!() = (x = sum(w) + (isnothing(part) ? (w .= 2.0; 1.0) : 1.0))),)),
    ("in such an arm of `+=`", (2.0, 3.0), (:(go!() = (x += isnothing(part) ? (x = 5.0; 2.0) : 3.0)),)),
    ("in such an arm of a condition", (2.0, 5.0), (:(go!() = begin
        if n > (isnothing(part) ? (n = 5.0; 4.0) : 1.0)
            x = 1.0
        else
            x = 2.0
        end
    end),)),
    ("in an arm that calls a method", (8.0, 4.0),
        (:(twice_u() = 2u), :(go!() = (x = 2n + (flag ? (n += 1.0; twice_u()) : 3.0))))),
    # A `let` around the choice. Its name is one of the state's too, and the arm and the condition read the `let`'s.
    ("in no arm, which reads a name of a `let`", (3.0, 3.0), (:(go!() = (x = let n = 2u; isnothing(part) ? n + 1.0 : 0.0 end)),)),
    ("in no arm, under a condition on a name of a `let`", (2.0, 3.0), (:(go!() = (x = let w = 2u; length(w) == 2 ? 1.0 : w end)),)),
    ("after what stood in a `let`", (4.0, 4.0), (:(go!() = begin
        m = 2u
        x = m + (isnothing(part) ? (n += 1.0; 2.0) : 3.0)
    end),)),
)
# In an arm inside a `let`, to a name outside it: the line, Julia's `x` and `n`, and the whole message. In the second one
# the `let` reads `n` before the assignment does. The last of the list above is the first text as the message advises it.
const ASSIGNED_IN_LET = (
    (:(x = let w = 2u; w + (isnothing(part) ? (n += 1.0; 2.0) : 3.0) end), (4.0, 4.0),
        "a kernel update cannot use the assignment `n += 1.0` inside the `let` of `x = let w = 2u ... end`; " *
        "write `w = 2u` before the line, under a name that the state does not have, and the line without the `let`"),
    (:(x = let w = n; w + (isnothing(part) ? (n += 1.0; 2.0) : 3.0) end), (5.0, 4.0),
        "a kernel update cannot use the assignment `n += 1.0` inside the `let` of `x = let w = n ... end`; " *
        "write `w = n` before the line, under a name that the state does not have, and the line without the `let`"),
    (:(x = 2u + let w = 2u, part = w; isnothing(flag) ? 1.0 : (n = w; part) end), (4.0, 2.0),
        "a kernel update cannot use the assignment `n = w` inside the `let` of `let w = 2u, part = w ... end`; " *
        "write `w = 2u` and `part = w` before the line, under names that the state does not have, and the line without the `let`"),
    (:(x = let; isnothing(part) ? (n = 5.0; 2.0) : 3.0 end), (2.0, 5.0),
        "a kernel update cannot use the assignment `n = 5.0` inside the `let` of `x = let ... end`; write the line without the `let`"),
)
# Here `n` is a name of the `let`, of the function, of the generator or of the named tuple, and the method's `n` stays.
const ASSIGNED_ELSEWHERE = (:(x = let n = 2u; n + 1.0 end), :(x = let n = 2u; isnothing(part) ? (n += 1.0; n) : 0.0 end),
    :(x = begin g(n) = (isnothing(part) ? (n += 1.0; n) : 0.0); g(u) end),
    :(x = let n = 2u, w = (isnothing(part) ? n : 0.0); n + w end), :(x = sum(n -> (n = 2n; n + 1.0), w)),
    :(x = sum((n = 2n; n) for n in w)), :(x = sum((n=u, m=2u))))
# The texts `parts` of a state as Julia runs them, with `x`, `n` and `w` after `go!()`, and as a kernel.
julia_within(parts) = Base.invokelatest(Core.eval(UpdateSyntax, :(function (n, u, w, flag, part, x)
    tick!() = begin
        n += 1
        return 2n
    end
    $(parts...)
    go!()
    (x, n, w)
end)), 3.0, 1.0, [1.0, 2.0], true, nothing, 0.0)
kernel_within(parts) = :(@kernel assigned_within(n, u, w, flag, part, x) = begin
    $(filter(p -> !(Meta.isexpr(first(p.args), :call)), collect(parts))...)
    tick!() = begin
        n += 1
        return 2n
    end
    $(filter(p -> Meta.isexpr(first(p.args), :call), collect(parts))...)
end)
function run_within(parts)
    state = Core.eval(UpdateSyntax, kernel_within(parts))
    s = Base.invokelatest(compile_state_transition, state, :go!, (; n=3.0, u=1.0, w=[1.0, 2.0], flag=true, part=nothing, x=0.0);
        outputs=(:x, :n))
    values(Base.invokelatest(run!, s)), values(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s)))
end
refused_within(parts) = try
    macroexpand(UpdateSyntax, kernel_within(parts))
catch e
    e isa ArgumentError ? e.msg : e
end
@testset "an assignment inside an expression is refused where the text is defined" begin
    @testset "$name" for (name, said, expected, parts) in ASSIGNED_WITHIN
        @test julia_within(parts) == expected
        @test_throws "cannot use the assignment `$said` inside an expression; write it before the line that uses the value" macroexpand(
            UpdateSyntax, kernel_within(parts))
    end
    @testset "$name" for (name, expected, parts) in ASSIGNED_BESIDE
        @test julia_within(parts)[1:2] == expected
        @test run_within(parts) == (expected, expected)
    end
    @testset "$statement" for (statement, expected, said) in ASSIGNED_IN_LET
        @test julia_within((:(go!() = $statement),))[1:2] == expected
        @test refused_within((:(go!() = $statement),)) == said
    end
    @testset "$statement" for statement in ASSIGNED_ELSEWHERE
        @test julia_within((:(go!() = $statement),))[2] == 3.0
        @test macroexpand(UpdateSyntax, kernel_within((:(go!() = $statement),))) isa Expr
    end
    @testset "in a free update" begin
        @test_throws "a kernel update cannot use the assignment `z.n += 1.0` inside an expression" macroexpand(UpdateSyntax,
            :(@kernel assigned_within!(z) = begin
                z.x = z.flag ? (z.n += 1.0; 2.0) : 3.0
            end))
    end
end

# What a line holds of the methods of the state is moved in front of it. Out of a `let`, a loop or a function in the line
# it can only be moved where it reads no name that is bound there, and an update only where Julia runs it once and before
# everything else: as the first value of a `let`. Every text has Julia's `x` and `n`, `plus(a) = a + 1.0` and
# `raised(a; n) = a + n`.
const _MOVED_OUT = "with a method, a draw or the field of an entry, inside"
const STEP_REFUSED = (
    # The method would read the state's `n`.
    (:(x = let n = 2u; plus(n) end), (3.0, 3.0), "a kernel update cannot use `plus(n)`, $_MOVED_OUT `let n = 2u ... end`; " *
        "write `n = 2u` before the line, under a name that the state does not have, and the line without the `let`"),
    (:(x = let n = 2u, w = plus(n); n + w end), (5.0, 3.0), "a kernel update cannot use `plus(n)`, $_MOVED_OUT " *
        "`let n = 2u, w = plus(n) ... end`; write `n = 2u` and `w = plus(n)` before the line, under names that the state " *
        "does not have, and the line without the `let`"),
    (:(x = begin g(n) = plus(n); g(u) end), (2.0, 3.0), "a kernel update cannot use `plus(n)`, $_MOVED_OUT a function of an " *
        "expression; make the function a method of the state"),
    # The same name on both sides: the state's value is the right one, and the text is refused with the others.
    (:(x = let n = n; plus(n) end), (4.0, 3.0), "a kernel update cannot use `plus(n)`, $_MOVED_OUT `let n = n ... end`; " *
        "write `n = n` before the line, under a name that the state does not have, and the line without the `let`"),
    # The update would run before the first value of the `let`.
    (:(x = let u = n; tick!() + u end), (11.0, 4.0), "a kernel update cannot use `tick!()`, $_MOVED_OUT `let u = n ... end`; " *
        "write `u = n` before the line, under a name that the state does not have, and the line without the `let`"),
    # The update would run once.
    (:(x = u + begin for i in 1:2 tick!() end; n end), (6.0, 5.0), "a kernel update cannot use `tick!()`, $_MOVED_OUT a loop " *
        "of an expression; write the loop as a statement before the line"),
    (:(x = u + begin while n < 5.0 tick!() end; n end), (6.0, 5.0), "a kernel update cannot use `tick!()`, $_MOVED_OUT a loop " *
        "of an expression; write the loop as a statement before the line"),
    (:(x = begin g(a) = a + tick!(); g(u) + g(u) end), (20.0, 5.0), "a kernel update cannot use `tick!()`, $_MOVED_OUT a " *
        "function of an expression; make the function a method of the state"),
    # Julia calls `g` before the update, and the function would have to stand in front of the line with that call.
    (:(x = begin g(a) = a + n; g(u) + tick!() end), (12.0, 4.0), "a kernel update cannot use `tick!()`, with a method, a " *
        "draw or the field of an entry, after a function of an expression; make the function a method of the state"),
    (:(x = begin g(a) = 2a; plus(g(u)) end), (3.0, 3.0), "a kernel update cannot use `plus(g(u))`, with a method, a draw or " *
        "the field of an entry, after a function of an expression; make the function a method of the state"),
)
const STEP_BUILT = (
    # As the first message says to write it.
    ("a line before", (3.0, 3.0), quote m = 2u; x = plus(m) end),
    ("a method of another name, inside a `let`", (4.0, 3.0), :(x = let n = 2u; n + plus(u) end)),
    # The keyword has the name that the `let` binds, and the call does not read it.
    ("a method with a keyword of that name, inside a `let`", (4.0, 3.0), :(x = let n = 2u; n + raised(u; n=u) end)),
    ("an update as the first value of a `let`", (9.0, 4.0), :(x = let n = tick!(); n + u end)),
    ("the same, after a value of the line", (15.0, 4.0), :(x = 2n + let n = tick!(); n + u end)),
)
# These are lowered. An assignment to a name of the `let` is no write into the state, and the fields of a named tuple are
# no assignments.
const STEP_TAKEN = (:(x = let x = 0.0; for i in 1:2 x += plus(n) end; x end), :(x = let x = 1.0; x = x + plus(n); x end),
    :(x = let u = tick!() + n, w = n; u + w + plus(n) end), :(x = begin tick!(); g(a) = a + n; g(u) end),
    :(x = sum((n=u, u=tick!()))), :(x = u + (a=n, b=tick!()).b), :(x = let n = 2u; n + plus(sum((n=u, m=u))) end))
@testset "a method inside a `let`, a loop or a function of an expression" begin
    parts(statement) = (:(plus(a) = a + 1.0), :(raised(a; n=0.0) = a + n), :(go!() = $statement))
    @testset "$statement" for (statement, expected, said) in STEP_REFUSED
        @test julia_within(parts(statement))[1:2] == expected
        @test refused_within(parts(statement)) == said
    end
    @testset "$name" for (name, expected, statement) in STEP_BUILT
        @test julia_within(parts(statement))[1:2] == expected
        @test run_within(parts(statement)) == (expected, expected)
    end
    @testset "$statement" for statement in STEP_TAKEN
        @test refused_within(parts(statement)) isa Expr
    end
end

# What the build knows of the state's `w`, `part` or `family` says nothing of a name that a `let`, a loop or a function
# in the expression binds. The two searches for a choice that the build decides, the one of an update's text and the one
# of a line that is built, find a choice only where its condition reads none of these names. The second one also finds a
# condition of which it asks the build, as `flag`, one in a later part of `&&`, and a field with a name fixed at build.
const CHOICES_WITHIN = (
    (:(let w = 2u; length(w) == 2 ? 1.0 : w end), false, false),
    (:(let n = 2u; length(w) == 2 ? 1.0 : n end), true, true),
    (:(let w = 2u; length(q.w) == 2 ? 1.0 : w end), true, true),
    (:(let w = 2u, k = (length(w) == 2 ? 1.0 : 2.0); k end), false, false),
    (:(let k = (length(w) == 2 ? 1.0 : 2.0), w = 2u; k + w end), true, true),
    (:(let; local w = 2u; length(w) == 2 ? 1.0 : 2.0 end), false, false),
    (:(let n = 0.0; for w in 1:2; n += length(w) == 2 ? 1.0 : 2.0 end; n end), false, false),
    (:(let n = 0.0; for i in 1:(length(w) == 2 ? 2 : 3); n += 1.0 end; n end), true, true),
    (:(begin g(w) = length(w) == 2 ? 1.0 : 2.0; g(u) end), false, false),
    (:(begin g(a) = length(w) == 2 ? a : 2.0; g(u) end), true, true),
    (:(begin g(a) = 2a; length(w) == 2 ? g(u) : 2.0 end), true, true),
    (:(begin w(a) = 2a; length(w) == 2 ? 1.0 : 2.0 end), false, false),
    (:(begin function g(w) length(w) == 2 ? 1.0 : 2.0 end; g(u) end), false, false),
    (:(sum(length(w) == 2 ? 1.0 : 2.0 for w in v)), false, false),
    (:(sum(w -> length(w) == 2 ? 1.0 : 2.0, v)), false, false),
    (:(let family = q; values[family.scale] end), false, false),
    (:(let values = w; values[family.scale] end), false, false),
    (:(let k = 1.0; k * values[family.scale] end), false, true),
    (:(1.0 + (flag ? 1.0 : 2.0)), false, true),
    (:(u > 0 && (length(w) == 2 ? true : false)), false, true),
)
@testset "a choice in `$x`" for (x, in_text, in_line) in CHOICES_WITHIN
    @test !isnothing(ReactiveKernelMethods._build_choice(x)) == in_text
    @test !isnothing(ReactiveKernelMethods._kr_find_choice(x, :env, ())) == in_line
end
# The same with values. The state has a `q`, an `r`, a `flag` and a `p`, and `constants` fixes `r` and `flag`. Each text has
# such a name of its own, for which Julia gives 3.0. What the state has under that name would give 30.0.
const HIDDEN_SETTINGS = (
    :(let r = (; b=:m); sum(q[r.b]) end),
    :(let u = 0.0; for r in ((; b=:m),); u += sum(q[r.b]); end; u end),
    :(sum(map(function (r) sum(q[r.b]) end, ((; b=:m),)))),
    :(let f(r) = sum(q[r.b]); f((; b=:m)) end),
    :(let r = (; on=true); r.on ? sum(q.m) : sum(q.low) end),
    :(let u = 0.0; for r in ((; on=true),); u += r.on ? sum(q.m) : sum(q.low); end; u end),
    :(sum(map(function (r) r.on ? sum(q.m) : sum(q.low) end, ((; on=true),)))),
    :(let flag = true; flag ? sum(q.m) : sum(q.low) end),
    :(let u = 0.0; for flag in (true,); u += flag ? sum(q.m) : sum(q.low); end; u end),
    :(let f(flag) = flag ? sum(q.m) : sum(q.low); f(true) end),
    :(let p = (; b=nothing); isnothing(p.b) ? sum(q.m) : sum(q.low) end),
    :(let u = 0.0; for p in ((; b=nothing),); u += isnothing(p.b) ? sum(q.m) : sum(q.low); end; u end),
    :(let f(p) = isnothing(p.b) ? sum(q.m) : sum(q.low); f((; b=nothing)) end),
    :(let p = nothing; isnothing(p) ? sum(q.m) : sum(q.low) end),
    :(let p = (; b=[1.0]); length(p.b) == 1 ? sum(q.m) : sum(q.low) end),
    :(let u = 0.0; for p in ((; b=[1.0]),); u += length(p.b) == 1 ? sum(q.m) : sum(q.low); end; u end),
    :(let f(p) = length(p.b) == 1 ? sum(q.m) : sum(q.low); f((; b=[1.0])) end),
)
@testset "a setting of the state says nothing of a name in `$x`" for x in HIDDEN_SETTINGS
    given = (; q=(; m=[1.0, 2.0], low=[10.0, 20.0]), r=(; b=:low, on=false), flag=false, p=(; b=[1.0, 2.0]))
    @test Base.invokelatest(Core.eval(UpdateSyntax, :((q, r, flag, p) -> $x)), values(given)...) == 3.0
    @test isnothing(ReactiveKernelMethods._build_choice(x))
    @test isnothing(ReactiveKernelMethods._kr_find_choice(x, :env, ()))
    state = Core.eval(UpdateSyntax, :(@kernel hidden_setting(q, r, flag, p, x) = begin
        go!() = begin
            x = $x
        end
    end))
    s = Base.invokelatest(compile_state_transition, state, :go!, (; given..., x=0.0); outputs=(:x,),
        constants=(; given.r, given.flag))
    @test only(values(Base.invokelatest(run!, s))) == 3.0
    @test only(values(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s)))) == 3.0
end

# In Julia `catch n` gives the exception to an `n` that has a value around the `try`. The equation gives a value to its
# result alone, so the `n` would keep its own. The text is refused where it is defined. Each stands beside Julia's `x`.
const CAUGHT_REFUSED = (
    (-2.0, (:(go!() = (x = u + (try sqrt(-n) catch n; n.val end))),)),
    (-3.0, (:(go!() = (x = sum(a -> (try sqrt(-n) catch n; n.val end), (u,)))),)),
    (-3.0, (:(go!() = begin
        m = u
        x = try sqrt(-n) catch m; m.val end
    end),)),
    (-3.0, (:(with!(m) = (x = try sqrt(-n) catch m; m.val end)), :(go!() = with!(u)))),
    (-3.0, (:(total = try sqrt(-n) catch n; n.val end), :(go!() = (x = total)))),
)
# Here the name is a new one, or one that the expression binds itself.
const CAUGHT_BUILT = (
    (-2.0, (:(go!() = (x = u + (try sqrt(-n) catch err; err.val end))),)),
    (2.0, (:(go!() = (x = u + (try sqrt(u) catch err; err.val end))),)),
    (-2.0, (:(go!() = (x = let n = 2u; try sqrt(-n) catch n; n.val end end)),)),
    (-1.0, (:(go!() = (x = sum(n -> (try sqrt(-n) catch n; n.val end), (u,)))),)),
    (-1.0, (:(go!() = begin
        x = let m = 2u; m end
        x += try sqrt(-n) catch m; m.val end
    end),)),
    (-1.0, (:(add!() = (x += let m = 2u; m end)), :(go!() = begin
        x = try sqrt(-n) catch m; m.val end
        add!()
    end))),
)
@testset "a `catch` with a name that has a value outside the `try`" begin
    said(name, other) = "cannot use `catch $name`: `$name` has a value outside the `try`, and Julia gives it the exception; " *
        "write a name of its own there, as in `catch $other`"
    @testset "$parts" for (x, parts) in CAUGHT_REFUSED
        @test first(julia_within(parts)) == x
        name = occursin("catch m", replace(string(parts), r"\s+" => " ")) ? "m" : "n"
        @test endswith(refused_within(parts), said(name, "err"))
    end
    @test julia_within(first(CAUGHT_REFUSED)[2])[2] isa DomainError
    @testset "$parts" for (x, parts) in CAUGHT_BUILT
        @test julia_within(parts)[1:2] == (x, 3.0)
        @test run_within(parts) == ((x, 3.0), (x, 3.0))
    end
    # The advice names no name that has a value there.
    @test endswith(refused_within((:(go!() = begin
        err = u
        x = err + (try sqrt(-n) catch err; err.val end)
    end),)), said("err", "e"))
end

# What an update is given is a copy of what the value can share memory with. Of Julia's `view(n, w)` that is `n`. A function of
# the module with this name can return any of its arguments.
module OwnView
view(n, w) = w
end
@testset "a function of the module under the name of one of Julia's views" begin
    changed(x, m) = ReactiveKernelMethods._change_parts(a -> :(own($a)), x, m)
    @test changed(:(view(n, w)), UpdateSyntax) == :(view(own(n), w))
    @test changed(:(view(n, w)), OwnView) == :(view(own(n), own(w)))
    @test changed(:(Base.view(n, w)), OwnView) == :(Base.view(own(n), w))
    # The function behind `do` stays, also where a keyword stands before it.
    @test first(changed(:(map(w; init=n) do v; v end), UpdateSyntax).args) == :(map(own(w); init=own(n)))
end

# An equation of a state goes through the second search alone. Its `w` in the condition and in the arm is the `let`'s.
@kernel let_equation(u, w, x) = begin
    total = let w = 2u
        length(w) == 2 ? 1.0 : w
    end
    read_total!() = begin
        x = total + w[1]
    end
end
@testset "an equation with a `let` that has the name of an input" begin
    s = compile_state_transition(let_equation, :read_total!, (; u=1.5, w=[1.0, 2.0], x=0.0); outputs=(:x,), hints=(; total=1.0))
    @test only(values(run!(s))) == 4.0
    @test only(values(transition!(prepare_julia(s)))) == 4.0
end

# A dotted call with a keyword written with a comma and nothing after a `;`. For Julia `f.(x, by=n)` is `f.(x; by=n)`.
# ReactiveKernels takes the form since 0.2.341. With 0.2.267, which 0.1.96 pins, the text was built and its run stopped
# at a `MethodError`. Each text stands beside its value in plain Julia, and where it has a step, beside the same call
# with the `;`.
@testset "`$call` has Julia's value" for (call, with_semicolon, expected) in (
        (:(shifted.(by=n, tick!(), scale=1.0)), :(shifted.(tick!(); by=n, scale=1.0)), 12.0),
        (:(shifted.(1.0, by=n, scale=tick!())), :(shifted.(1.0; by=n, scale=tick!())), 11.0),
        (:(sum(shifted.(v, scale=2.0))), :(sum(shifted.(v; scale=2.0))), 6.0),
        (:(1 + sum(shifted.(v, scale=n))), nothing, 10.0),
        (:(sum(abs.(shifted.(v, scale=2.0)))), nothing, 6.0),
        (:(sum(map(a -> sum(shifted.(a, scale=2.0)), v))), nothing, 6.0),
        (:(shifted(n, scale=2.0)), nothing, 6.0),
        (:(sum(shifted.(shifted.(v, scale=2.0); scale=3.0))), nothing, 18.0),
        # The build can also read this one with `sum(...)` as an equation of its own, which it does where `sum` is a
        # function of `bindings`.
        (:(shifted.(sum(shifted.(v, scale=2.0)); scale=3.0)), nothing, 18.0))
    text(call) = quote
        tick!() = begin
            n += 1
            return 2n
        end
        read_it!() = begin
            x = $call
        end
    end
    julia(call) = Base.invokelatest(Core.eval(UpdateSyntax, :(function (n, v, x)
        $(text(call).args...)
        read_it!()
        x
    end)), 3.0, [1.0, 2.0], 0.0)
    for written in (isnothing(with_semicolon) ? (call,) : (call, with_semicolon))
        @test julia(written) == expected
        state = Core.eval(UpdateSyntax, :(@kernel dotted_keyword(n, v, x) = begin
            $(text(written).args...)
        end))
        s = Base.invokelatest(compile_state_transition, state, :read_it!, (; n=3.0, v=[1.0, 2.0], x=0.0); outputs=(:x,))
        @test only(values(Base.invokelatest(run!, s))) == expected
        @test only(values(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s)))) == expected
    end
end

# A function of `bindings` is called by an equation of its own, so its call is taken out of the dotted call with the
# `;`. The dotted call in its argument has Julia's value there too, with and without a `;`.
@testset "a dotted call with a keyword written with a comma, in the call of a function of `bindings`" begin
    state = Core.eval(UpdateSyntax, :(@kernel dotted_in_bound(v, x) = begin
        with_comma!() = begin
            x = shifted.(given(shifted.(v, scale=2.0)); scale=3.0)
        end
        with_semicolon!() = begin
            x = shifted.(given(shifted.(v; scale=2.0)); scale=3.0)
        end
    end))
    built(update) = Base.invokelatest(compile_state_transition, state, update, (; v=[1.0, 2.0], x=0.0);
        bindings=(; given=sum), outputs=(:x,))
    @testset "$update" for update in (:with_comma!, :with_semicolon!)
        @test only(values(Base.invokelatest(run!, built(update)))) == 18.0
    end
end

# What the syntax pass writes for a call of a Julia function that has a keyword written with a comma, without the
# build. The statements that the pass writes are plain Julia but for the call of a method, which is written out as a
# call here, and they run as the body of a Julia function. `tick!` adds one to `n`, which is 3, and returns twice the
# new value, and `shifted(x; scale, by)` is `scale * x + by`. Each value is that of the text as written in plain
# Julia, 1.10.12 to 1.14.0-beta2.
# - A plain call: Julia reads the name where it gathers the keywords, after the steps before the `;` and before
#   those after it. Where nothing stands after the `;`, that is when it makes the call.
# - A dotted call: Julia computes every keyword after the arguments that are none, those written with a comma first,
#   and reads a name or a field there as it computes any other value.
@testset "a call of a Julia function with a keyword written with a comma, as the syntax pass writes it" begin
    plain(x) = x isa Expr ? (x.head === :kr_call ? Expr(:(=), only(x.args[1]), plain(x.args[2])) :
        x.head === :kr_beside ? plain(first(x.args)) : Expr(x.head, map(plain, x.args)...)) : x
    function both(call, formal)
        written, = ReactiveKernelMethods._lower_method(UpdateSyntax, :read!, [formal, :x], Expr(:block, :(x = $call));
            methods=Set([:tick!, :read!]))
        tick = formal === :n ? :(n += 1; 2n) : :(m.n += 1; 2 * m.n)
        value(body) = Base.invokelatest(Core.eval(UpdateSyntax, :(function ($formal, x)
            tick!() = ($tick)
            $body
            x
        end)), formal === :n ? 3.0 : UpdateSyntax.BesideRecord(3.0), 0.0)
        (value(:(x = $call)), value(plain(written)))
    end
    @testset "$call" for (call, formal, expected) in (
            # The name is read after the step before the `;`: 8 + 4. A hold before every later step gives 11.
            (:(shifted(by=n, tick!(); scale=1.0)), :n, 12.0),
            # Between the two steps: 10 * 8 + 4. Read first it is 83, and read last 85.
            (:(shifted(by=n, tick!(); scale=tick!())), :n, 84.0),
            # The control: nothing after the `;`, so the name is read when the call is made: 8 + 4.
            (:(shifted(1.0, by=n, scale=tick!())), :n, 12.0),
            # The dotted call with a keyword on each side of the `;`: 8 + 4. With the name read before the step: 11.
            (:(shifted.(by=n, tick!(); scale=1.0)), :n, 12.0),
            # Dotted, the keywords from left to right: `by` is 3 before the step of `scale`. Read at the call: 12.
            (:(shifted.(1.0, by=n, scale=tick!())), :n, 11.0),
            # Dotted, a computed keyword comes after the argument that is none: 8 + 2 * 4. In written order: 14.
            (:(shifted.(by=2n, tick!(), scale=1.0)), :n, 16.0),
            # Dotted, the step of a keyword runs after the step of the argument: 2 * 8 + 10. In written order: 28.
            (:(shifted.(by=tick!(), tick!(), scale=2.0)), :n, 26.0),
            # Dotted, a field is read where its keyword is computed, after the step: 8 + 4. Held before it: 11.
            (:(shifted.(by=m.n, tick!(), scale=1.0)), :m, 12.0))
        julia, written = both(call, formal)
        @test julia == expected
        @test written == expected
    end
end

# ---- a `begin ... end` among the statements of a body ----------------------------------------------------------
# A block opens no scope in Julia, so a text means the same with a `begin ... end` around some of its statements and
# without it. A body that is filled with a quoted block arrives with the block inside the block of the body: that is
# what Julia's parser gives for `name(n, x) = $BLOCK`. Up to 0.1.96 the macro looked for a state's methods among the
# statements of the body alone. In `= $BLOCK` it found none, took the text for a kernel without methods and handed it
# to `ReactiveKernels.@kernel` as it was. The round of 0.1.96 stopped so on `argument_order`, with an error of Julia's
# about a header. The two states below are defined here and not in the module above, each by itself: a text that the
# macro does not take then costs this set its tests and not the file its load.
defined_alone(text) = try
    Core.eval(UpdateSyntax, text)
catch err
    err isa LoadError ? err.error : err
end
# The methods of `argument_order`, as one block that is the body.
ORDER_BLOCK_STATE = defined_alone(:(@kernel argument_order_in_a_block(n, x) = $(UpdateSyntax.ORDER)))
# A method whose body is one block has the value of the block's last expression, with `!` and without.
GAP_BLOCK = quote
    a - k * b
end
GROW_BLOCK = quote
    a += d
    2a
end
VALUE_BLOCKS_STATE = defined_alone(:(@kernel values_in_blocks(a, b) = begin
    gap(k) = $GAP_BLOCK
    grow!(d) = $GROW_BLOCK
    value!() = begin
        a = gap(2.0)
    end
    grown!() = begin
        b = grow!(1.0)
    end
end))
# A method without `!` whose body ends in the call of an update. The call is the method's value, with the block
# and without it. `bump!` writes the state's `a`, and a method without `!` changes nothing, also not through a
# routine that it calls: that is asked before the method's body is built, so it is what the build says first.
BUMP_BLOCK = quote
    bump!()
end
ENDS_IN_AN_UPDATE_STATE = defined_alone(:(@kernel ends_in_an_update(a) = begin
    bump!() = begin
        a += 1
    end
    moved() = $BUMP_BLOCK
    moved_plainly() = begin
        bump!()
    end
    go!() = begin
        moved()
    end
    go_plainly!() = begin
        moved_plainly()
    end
end))
# The same where the update that is called only draws, which a method without `!` may do through a routine that it
# calls. The call is the method's value, and an update without a result has none to give. So it is in a method with
# `!` that assigns the value of such a call.
SPIN_BLOCK = quote
    spin!(r)
end
ENDS_IN_A_DRAW_STATE = defined_alone(:(@kernel ends_in_a_draw(a, rng) = begin
    spin!(r) = begin
        rand(r)
    end
    spun(r) = $SPIN_BLOCK
    spun_plainly(r) = begin
        spin!(r)
    end
    go!() = begin
        a += spun(rng)
    end
    go_plainly!() = begin
        a += spun_plainly(rng)
    end
    taken!() = begin
        a = spin!(rng)
    end
end))

@testset "a `begin ... end` among the statements of a body is read as its statements" begin
    S = UpdateSyntax
    at = LineNumberNode(1, :text)
    # The macro's code for a state with this body, without the numbers of the names that the macro makes. The two
    # texts of a pair are put together from the same statements, so they have the same lines.
    code(body) = replace(string(Base.remove_linenums!(macroexpand(S, Expr(:macrocall, Symbol("@kernel"), at,
        Expr(:(=), :(in_blocks(n, x)), body)); recursive=false))), r"#\d+" => "")
    # What Julia's parser gives for `name(...) = $BLOCK`: the block inside the block of the body.
    filled(block) = Expr(:block, at, block)
    # The statements of the blocks one after the other, with no block around them.
    plainly(blocks...) = Expr(:block, (a for b in blocks for a in b.args)...)
    # A state with one method.
    method(signature, body) = Expr(:block, at, Expr(:(=), signature, body))
    two_methods = quote
        tick!() = begin
            n += 1
            return 2n
        end
        weigh!(a; k) = begin
            x = a + 10k
        end
    end
    equations = quote
        twice = 2n
        half = n / 2
    end
    replacing = quote
        other.turn!() = begin
            n += 2
        end
    end
    counted = quote
        n += 1
        2n
    end
    leave = quote
        if n > 3
            return 0.0
        end
    end
    after = quote
        n += 1
        return 1.0 * n
    end
    value = quote
        t = 2n
        t + 1
    end
    last_if(arm) = Expr(:block, at, Expr(:if, :(n > 1), arm, Expr(:block, at, 0.0)))
    ends_in_a_call = quote
        tick!()
    end
    # The first method of `two_methods`, and a method without `!` with this body.
    beside_tick(body) = Expr(:block, two_methods.args[1:2]..., Expr(:(=), :(ticked()), body))
    # The fourth pair gave the same code up to 0.1.96 too: equations were read through a block already, where the
    # body had a method. Every other pair differed, or its text with the block was refused.
    @testset "$place" for (place, with, without) in (
            ("the body is one block of methods, as `= \$BLOCK` gives it", filled(two_methods), plainly(two_methods)),
            ("equations in the body, the methods in a block",
                Expr(:block, equations.args..., two_methods), plainly(equations, two_methods)),
            ("a method in the body, another in a block",
                Expr(:block, two_methods.args[1:2]..., Expr(:block, two_methods.args[3:4]...)), plainly(two_methods)),
            ("the methods in the body, the equations in a block",
                Expr(:block, equations, two_methods.args...), plainly(equations, two_methods)),
            ("a block in a block",
                filled(Expr(:block, equations, Expr(:block, two_methods))), plainly(equations, two_methods)),
            ("a routine in place of another state's, in a block",
                Expr(:block, two_methods.args..., replacing), plainly(two_methods, replacing)),
            ("the body of a method is one block, whose last expression is the method's value",
                method(:(tick!()), filled(counted)), method(:(tick!()), counted)),
            ("a `return` under an `if` ends a block, and statements follow the block",
                method(:(go!()), Expr(:block, at, leave, after.args...)), method(:(go!()), plainly(leave, after))),
            ("a block ends an arm of the last `if`",
                method(:(pick()), last_if(filled(value))), method(:(pick()), last_if(value))),
            ("the block of a method without `!` ends in the call of an update",
                beside_tick(filled(ends_in_a_call)), beside_tick(ends_in_a_call)))
        @test code(with) == code(without)
    end
    # Built and run. `argument_order_in_a_block` has the methods of `argument_order`, and `update!` gives what Julia
    # gives (`julia_order`). `gap` and `grow!` return the last expression of their block: `a - k * b`, and `2a`
    # after `a += d`.
    @test ORDER_BLOCK_STATE isa ReactiveKernelMethods._KernelState
    @test VALUE_BLOCKS_STATE isa ReactiveKernelMethods._KernelState
    @test keys(ORDER_BLOCK_STATE.methods) == keys(S.argument_order.methods)
    @testset "$update" for (state, update, inputs, outputs, expected) in (
            (ORDER_BLOCK_STATE, :update!, (; n=0.0, x=0.0), (:x, :n), S.julia_order(:update!, 0.0, 0.0)),
            (VALUE_BLOCKS_STATE, :value!, (; a=1.0, b=0.25), (:a,), (0.5,)),
            (VALUE_BLOCKS_STATE, :grown!, (; a=1.0, b=0.25), (:a, :b), (2.0, 4.0)))
        s = compile_state_transition(state, update, inputs; outputs)
        @test isapprox_values(values(run!(s)), expected)
        @test isapprox_values(values(transition!(prepare_julia(s))), expected)
    end
    # Where the block of a method without `!` ends in the call of an update that writes a value of the state, the
    # build says that the method writes, with the block and without it. That is the cause, and it is asked before
    # the body is built; "end it with `return value`" would leave the method writing. Up to 0.1.96 the call in the
    # block was a statement and the text was built.
    @test ENDS_IN_AN_UPDATE_STATE isa ReactiveKernelMethods._KernelState
    @testset "$update: a method without `!` that ends in the call of an update which writes" for (update, method) in (
            (:go!, :moved), (:go_plainly!, :moved_plainly))
        @test_throws "the method `$method` writes `a`. A method without `!` assigns names of its own, one set for each " *
            "call, may draw from a stream, and returns values. It changes nothing else: it writes no field of the state, " *
            "no part of one and no argument, also not through a routine that it calls. Name it `$(method)!` if it is to " *
            "change `a`, or return the new value and let its caller assign it" compile_state_transition(
            ENDS_IN_AN_UPDATE_STATE, update, (; a=1.0); outputs=(:a,))
    end
    # Where the update that is called writes nothing which the method may not write, the method's value is one that
    # the update does not have, with the block and without it, and so is the value that a method with `!` assigns
    # from such a call. The words name the update that is called, and the way out is its end: `pull!` of
    # `own_draws` is `spin!` with a `return`, and is built.
    @test ENDS_IN_A_DRAW_STATE isa ReactiveKernelMethods._KernelState
    @testset "$update: the call of an update without a result is no value" for update in (:go!, :go_plainly!, :taken!)
        @test_throws "spin! returns no value; end it with `return value`" compile_state_transition(
            ENDS_IN_A_DRAW_STATE, update, (; a=1.0, rng=random_stream(3)); outputs=(:a,))
    end
end

# A method is looked for among the statements of a body alone. One under an `if`, in a `let`, in a loop or behind a
# macro was not found: beside another method the definition stopped in words that named no method, and without one
# the text was handed to `ReactiveKernels.@kernel` as it was. A body of one statement is a kernel of ReactiveKernels
# whose value is that statement, and the statement may define a function for its own use. The three kernels below
# do, and each is held to the same statement as plain Julia. They are defined here, each by itself (`defined_alone`).
HELPER_UNDER_IF = :(if flag
    twice(u) = 2u
    twice(x)
else
    x
end)
HELPER_IN_LET = :(let
    twice(u) = 2u
    flag ? twice(x) : x
end)
HELPER_WITH_BANG = :(if flag
    bump!(u) = u + 1
    bump!(x)
else
    x
end)
HELPER_KERNELS = (
    ("a helper that an arm of an `if` defines and calls", HELPER_UNDER_IF,
        defined_alone(:(@kernel helper_under_if(x, flag) = $HELPER_UNDER_IF))),
    ("a helper that a `let` defines and calls", HELPER_IN_LET,
        defined_alone(:(@kernel helper_in_let(x, flag) = $HELPER_IN_LET))),
    ("a helper whose name ends in `!`", HELPER_WITH_BANG,
        defined_alone(:(@kernel helper_with_bang(x, flag) = $HELPER_WITH_BANG))))
# A string in the line before a method makes the two one statement for Julia's parser. The text is parsed here as a
# file is, so that the statement is what an author's file gives.
DOCUMENTED_STATE = defined_alone(Meta.parse("""
    @kernel documented(n) = begin
        "Adds one."
        tick!() = begin
            n += 1
        end
    end"""))

@testset "a method that does not stand among the statements of the body" begin
    S = UpdateSyntax
    at = LineNumberNode(1, :text)
    R = ReactiveKernelMethods
    # The methods inside a statement, each with the outermost place that the words name.
    hidden(text) = [(string(R._kr_method_name(def)), place) for (def, place) in R._kr_hidden_methods!(Any[], Meta.parse(text))]
    @testset "`$text`" for (text, found) in (
            ("if c; f(u) = 2u; end", [("f", "under an `if`")]),
            ("if c; x; elseif d; f(u) = 2u; else; g() = 1; end", [("f", "under an `if`"), ("g", "under an `if`")]),
            ("c ? (f() = 1) : x", [("f", "under an `if`")]),
            ("let; f(u) = 2u; end", [("f", "in a `let`")]),
            ("let f(u) = 2u; f(x); end", [("f", "in a `let`")]),
            ("for i in 1:2; f(u) = 2u; end", [("f", "in a `for` loop")]),
            ("while c; function f(u); 2u; end; end", [("f", "in a `while` loop")]),
            ("@inline f(u) = 2u", [("f", "behind `@inline`")]),
            ("for i in 1:2; if c; f(u) = 2u; end; end", [("f", "in a `for` loop")]),
            # ReactiveKernels lifts what stands behind `@node` out under a name of its own, a function too.
            ("@node(f(u) = 2u)", [("f", "behind `@node`")]),
            # `@doc` with a method alone has no text, and is a macro as any other.
            ("@doc f(u) = 2u", [("f", "behind `@doc`")]),
            # A docstring is no place: what stands under it is asked as if the text were not there.
            ("@doc \"About f.\" @inline f(u) = 2u", [("f", "behind `@inline`")]),
            ("if c; @doc \"About f.\" f(u) = 2u; end", [("f", "under an `if`")]))
        @test hidden(text) == found
    end
    # A method among the statements is no hidden one, an equation's right side is its own, and the cells of
    # ReactiveKernels' macros that read what they hold are ReactiveKernels' to read. A `@node` inside an equation
    # or a call is no statement that holds a method.
    @testset "`$text` has none" for text in ("f(u) = 2u", "y = let; f(u) = 2u; f(x); end", "y = 2x",
            "@plate for i in 1:3; f(u) = 2u; f(x[i]); end", "@scan for i in 1:3; f(u) = 2u; f(x[i]); end",
            "@recipe f(u) = 2u", "@recipe (a, b) = both(x)", "y = g(@node(h(x)))", "g(@node(h(x)))", "@node h(x)",
            "if c; y = 1; else; y = 2; end")
        @test isempty(hidden(text))
    end
    go = :(go!() = begin
        n += 1
    end)
    stay = :(stay!() = begin
        n += 0
    end)
    tick = :(tick!() = begin
        n += 1
    end)
    under_if(x...) = Expr(:if, :flag, Expr(:block, at, x...))
    in_let(x...) = Expr(:let, Expr(:block), Expr(:block, at, x...))
    in_loop(head, x...) = Expr(head, head === :for ? :(i = 1:2) : :flag, Expr(:block, at, x...))
    defined(name, statements...) = Expr(:macrocall, Symbol("@kernel"), at,
        Expr(:(=), Expr(:call, name, :n, :flag), Expr(:block, at, statements...)))
    # In a state, and in a body of several statements: the method and the place, and where to write it.
    @testset "refused where the definition is written: $label" for (label, text, definition) in (
            ("a method under an `if`, beside a method", "the method `go!` in `@kernel hidden` stands under an `if`, where " *
                "a method is not looked for. Write it among the statements of the body of `hidden`",
                defined(:hidden, under_if(go), stay)),
            ("a method under an `if`, after a method", "the method `go!` in `@kernel hidden` stands under an `if`, where",
                defined(:hidden, stay, under_if(go))),
            ("a method in a `let`", "the method `go!` in `@kernel hidden` stands in a `let`, where",
                defined(:hidden, in_let(go), stay)),
            ("a method in a `for` loop", "the method `go!` in `@kernel hidden` stands in a `for` loop, where",
                defined(:hidden, in_loop(:for, go), stay)),
            ("a method in a `while` loop", "the method `go!` in `@kernel hidden` stands in a `while` loop, where",
                defined(:hidden, in_loop(:while, go), stay)),
            ("a method behind a macro", "the method `go!` in `@kernel hidden` stands behind `@inline`, where",
                defined(:hidden, Expr(:macrocall, Symbol("@inline"), at, go), stay)),
            ("a method behind `@node`", "the method `go!` in `@kernel hidden` stands behind `@node`, where a method is " *
                "not looked for. Write it among the statements of the body of `hidden`",
                defined(:hidden, Expr(:macrocall, Symbol("@node"), at, go), stay)),
            ("a method behind `@doc` without a text", "the method `go!` in `@kernel hidden` stands behind `@doc`, where",
                defined(:hidden, Expr(:macrocall, Symbol("@doc"), at, go), stay)),
            ("a method under an `if` in a loop is said with the outer place",
                "the method `go!` in `@kernel hidden` stands in a `for` loop, where",
                defined(:hidden, in_loop(:for, under_if(go)), stay)),
            ("a method under an `if`, in a body of several statements without another method",
                "the method `go!` in `@kernel hidden` stands under an `if`, where a method is not looked for. Write it " *
                "among the statements of the body of `hidden`",
                defined(:hidden, :(y = 2n), under_if(go))),
            # The last statement of a body of several statements, where it is `@node(...)`: ReactiveKernels takes
            # it, and would make the function the kernel's value. Nothing in the statement reads the function's
            # name, so it is a method that would be dropped.
            ("a function in a last `@node` that nothing there reads", "the method `tick!` in `@kernel counter` stands " *
                "behind `@node`, where a method is not looked for. Write it among the statements of the body of `counter`",
                defined(:counter, :(m = 2n), Expr(:macrocall, Symbol("@node"), at, tick))),
            ("a function in a `let` of a last `@node` that nothing there reads", "the method `twice` in `@kernel " *
                "counter` stands behind `@node`, where a method is not looked for",
                defined(:counter, :(m = 2n), Expr(:macrocall, Symbol("@node"), at, in_let(:(twice(u) = 2u), :m)))),
            # Every other statement of such a body has the rule of several statements: a helper that the statement
            # calls is refused there too, since ReactiveKernels takes no such statement.
            ("a helper in a `@node` that is not the last statement", "the method `twice` in `@kernel counter` stands " *
                "behind `@node`, where a method is not looked for",
                defined(:counter, Expr(:macrocall, Symbol("@node"), at, in_let(:(twice(u) = 2u), :(twice(n)))), :(m = 2n))),
            ("a helper in a `let` that is the last statement and no `@node`", "the method `twice` in `@kernel counter` " *
                "stands in a `let`, where a method is not looked for",
                defined(:counter, :(m = 2n), in_let(:(twice(u) = 2u), :(twice(m))))),
            # A state is left out of the rule of a last `@node`: a method stands among its statements, and
            # ReactiveKernels takes none of them. A helper that the node calls is refused there as well.
            ("a helper in a last `@node` of a state", "the method `twice` in `@kernel hidden` stands behind `@node`, " *
                "where a method is not looked for. Write it among the statements of the body of `hidden`",
                defined(:hidden, stay, Expr(:macrocall, Symbol("@node"), at, in_let(:(twice(u) = 2u), :(twice(n)))))),
            # `@doc f() = 1 g() = 2` is one statement for the parser, with the first definition where a docstring's
            # text stands.
            ("two definitions behind one `@doc`", "`@doc` stands before the definition of `stay!` and the definition " *
                "of `go!` in one statement. Julia reads the first as the text of a docstring for the second, so it " *
                "would be dropped without a word. Write each in a line of its own. A docstring is a string in the " *
                "line before its method",
                defined(:hidden, Expr(:macrocall, Symbol("@doc"), at, stay, go), tick)),
            ("an assignment and a method behind one `@doc`", "`@doc` stands before `y = 2n` and the definition of " *
                "`go!` in one statement",
                defined(:hidden, Expr(:macrocall, Symbol("@doc"), at, :(y = 2n), go))),
            ("two definitions behind one `@doc`, under an `if`", "`@doc` stands before the definition of `stay!` and " *
                "the definition of `go!` in one statement",
                defined(:hidden, under_if(Expr(:macrocall, Symbol("@doc"), at, stay, go)), tick)),
            # A body of one statement without a method among its statements: a function that nothing in the statement
            # reads is all that the text defines there.
            ("a function under an `if` that nothing reads", "the function `tick!` in `@kernel counter` stands under an " *
                "`if`, and nothing there reads its name. For a method of a state, write it among the statements of " *
                "the body of `counter`. For a helper of the statement, call it there, as in `tick!(...)`",
                defined(:counter, under_if(tick))),
            ("a function in a `let` that nothing reads", "the function `tick!` in `@kernel counter` stands in a `let`, " *
                "and nothing there reads its name",
                defined(:counter, in_let(tick))),
            ("a function behind a macro that nothing reads", "the function `tick!` in `@kernel counter` stands behind " *
                "`@inline`, and nothing there reads its name",
                defined(:counter, Expr(:macrocall, Symbol("@inline"), at, tick))),
            # ReactiveKernels would make a kernel whose value is the function, without a word.
            ("a function behind `@node` that nothing reads", "the function `tick!` in `@kernel counter` stands behind " *
                "`@node`, and nothing there reads its name",
                defined(:counter, Expr(:macrocall, Symbol("@node"), at, tick))),
            ("a helper that is called, and a function that nothing reads", "the function `tick!` in `@kernel counter` " *
                "stands under an `if`, and nothing there reads its name",
                defined(:counter, Expr(:if, :flag, Expr(:block, at, :(twice(u) = 2u), :(twice(n))), Expr(:block, at, tick)))),
            ("a function that calls itself alone", "the function `down` in `@kernel counter` stands under an `if`, and " *
                "nothing there reads its name",
                defined(:counter, under_if(:(down(u) = u > 0 ? down(u - 1) : u)))))
        @test_throws text macroexpand(S, definition)
    end
    # The macro's code for a definition, without the numbers of the names that the macro makes.
    code(definition) = replace(string(Base.remove_linenums!(macroexpand(S, definition; recursive=false))), r"#\d+" => "")
    documented(x) = Expr(:macrocall, GlobalRef(Core, Symbol("@doc")), at, "Adds one.", x)
    # A docstring before a method: the state is the one without it, beside another method and as the one statement.
    @testset "a docstring before a method: $label" for (label, with, without) in (
            ("beside another method", defined(:noted, documented(go), stay), defined(:noted, go, stay)),
            ("after another method", defined(:noted, stay, documented(go)), defined(:noted, stay, go)),
            ("the one statement of the body", defined(:noted, documented(go)), defined(:noted, go)))
        @test code(with) == code(without)
    end
    # The same for every way to write the text, each as Julia's parser gives it: `@doc` with a string, a string macro,
    # a string with `$` or a name. The text is not read.
    @testset "a docstring written as `$text`" for text in ("@doc \"Adds one.\"", "@doc raw\"Adds \\alpha.\"",
            "@doc md\"Adds *one*.\"", "@doc \"Adds \$n.\"", "@doc TEXT", "Core.@doc \"Adds one.\"")
        parsed = Meta.parse("$text f() = 1")
        @test R._kr_documents(parsed) && R._kr_undocumented(parsed) === parsed.args[4]
        # The macro and the text as the parser gives them, before the method that the other definitions have: the
        # macro's code holds the lines of a method's text.
        written = Expr(:macrocall, parsed.args[1], at, parsed.args[3], go)
        @test R._kr_undocumented(written) === go
        @test code(defined(:noted, written, stay)) == code(defined(:noted, go, stay))
        @test code(defined(:noted, written)) == code(defined(:noted, go))
    end
    # What ReactiveKernels reads itself is handed to it as before: a definition behind `@recipe`, which it refuses in
    # its own words, and a statement with a `@node` in it.
    handed(definition) = (x = macroexpand(S, definition; recursive=false);
        Meta.isexpr(x, :macrocall) && first(x.args) == GlobalRef(ReactiveKernels, Symbol("@kernel")))
    @test handed(defined(:counter, Expr(:macrocall, Symbol("@recipe"), at, tick)))
    # A helper that a `@node` defines and calls has one answer in both places where ReactiveKernels takes the node: as
    # the one statement of a body, and as the last of several.
    helped = Expr(:macrocall, Symbol("@node"), at, in_let(:(twice(u) = 2u), :(twice(n))))
    @test handed(defined(:counter, helped))
    @test handed(defined(:counter, :(m = 2n), helped))
    # As the parser gives two definitions behind one `@doc`: one macro call, the first where the text stands.
    doubled = Meta.parse("@doc f() = 1 g() = 2")
    @test Meta.isexpr(doubled, :macrocall, 4) && all(R._kr_method, doubled.args[3:4])
    @test_throws "`@doc` stands before the definition of `f` and the definition of `g` in one statement" R._kr_documents(doubled)
    @test handed(defined(:counter, :(twice(@node(half(n))))))
    @test handed(defined(:counter, :(y = twice(@node(half(n)))), :(return y)))
    @test DOCUMENTED_STATE isa R._KernelState
    @test keys(DOCUMENTED_STATE.methods) == (:tick!,)
    @testset "the method under a docstring is built" begin
        s = compile_state_transition(DOCUMENTED_STATE, :tick!, (; n=1.0); outputs=(:n,))
        @test values(run!(s)) == (2.0,)
        @test values(transition!(prepare_julia(s))) == (2.0,)
    end
    # A statement that reads the name of its function stays a kernel of ReactiveKernels, with Julia's value.
    @testset "$label stays a kernel" for (label, statement, kernel) in HELPER_KERNELS
        @test kernel isa ReactiveKernels.KernelSpec
        julia = Core.eval(S, :((x, flag) -> $statement))
        @testset "flag = $flag" for flag in (true, false)
            @test ReactiveKernels.prepare(kernel)(3.0, flag) == Base.invokelatest(julia, 3.0, flag)
        end
    end
end

@testset "a held state that is handed on runs its own update" begin
    build(name) = compile_state_transition(UpdateSyntax.two_rules, name, (; t=3.0, u=5.0, shown=0.0); outputs=(:t, :u, :shown))
    # `up` and `twice` have one record: both were given `t` and keep nothing of their own. Up to 0.1.95 a call on the
    # one that was handed on ran the update of whichever the build met first, and 0.1.96 refused the call. A call
    # hands a state on as itself where its text names the state, so each of these runs the update of the state that it
    # names: by the state's name, to an update of another held state, with a dot, where only one of the two has the
    # update, in the default of an argument, through two updates, under a keyword, and with a dot from the state that
    # was handed whole.
    @testset "$name" for (name, expected) in ((:hands_up!, (4.0, 5.0, 0.0)), (:hands_twice!, (6.0, 5.0, 0.0)),
            (:hands_across!, (4.0, 5.0, 0.0)), (:names_with_a_dot!, (6.0, 5.0, 0.0)), (:hands_to_halve!, (1.5, 5.0, 0.0)),
            (:hands_to_default!, (4.0, 5.0, 4.0)), (:hands_on_twice!, (4.0, 5.0, 0.0)), (:hands_by_keyword!, (6.0, 5.0, 0.0)),
            (:hands_itself!, (6.0, 5.0, 0.0)))
        s = build(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
    # Built in 0.1.96 too: each state is called by its own name; the input has another name, or was given another
    # value; and the fields of the state that is handed on are read, written or copied.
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
    # A state that is handed to an update of another held state is that state there too. `other` has an update `step!` of
    # its own, and holds no state. By reading its source, and with no run of it on record for this text: in 0.1.96 the
    # call `step!(p)` in the text of `other` looks for the state among those that `other` holds, finds none, and takes
    # `step!` for the update of `other`, with the values of `up` as its argument, which gives 3 + 100 * 3. The state's
    # own update comes first, as it does where a state is handed on within the text that holds it.
    namesake = compile_state_transition(UpdateSyntax.hands_to_namesake, :hands_over!, (; t=3.0); outputs=(:t,))
    @test only(values(run!(namesake))) == 4.0
    @test only(values(transition!(prepare_julia(namesake)))) == 4.0
    # Still refused, in the words that 0.1.96 has for two states of one record: values of a state that reach the call
    # with no name of a state. `taker` was given `up` as an input, and its text hands that input on. The update that
    # takes it knows a state by its record there, and `mine`, which `taker` holds itself, has the same one. By reading
    # its source 0.1.96 refuses this text too; no run of it is on record for it.
    text = try
        compile_state_transition(UpdateSyntax.gives_a_state, :hands_given!, (; t=3.0); outputs=(:t,))
        ""
    catch err
        sprint(showerror, err)
    end
    @test startswith(text, "ArgumentError: `run_it!` calls `step!` on `p`, a state that it was handed, and the build cannot " *
        "tell which of these it is: `up`, a state `adds_one`; `mine`, a state `doubles`.")
    @test occursin("by the state's name there, as in `step!(up)` or `step!(mine)`; or give one of the definitions another " *
        "input name or a field of its own.", text)
end

# Up to 0.1.96 a state had no field for a name that its text assigns by `(; a, b) = pair`, in a tuple inside a tuple or
# as the variable `(; a, b)` of a loop. In the text of a state that another one holds, such a line then wrote the value
# that the holder has under that name, without a word. A free update did not own the names of a tuple inside a tuple.
@testset "a held state that takes a value apart by names writes its own fields" begin
    S = UpdateSyntax
    fields(state) = getfield(state, :fields)
    @test fields(S.adds_product) == fields(S.adds_each) == (:a, :b)
    @test fields(S.adds_nested) == (:a, :b, :c)
    @test fields(S.adds_all) == (:a, :b)
    @test issubset((:a, :b, :c), getfield(S.adds_nested_free!, :locals))
    # The smallest text: one field of the record has the name of a value of the holder.
    add(total, (; a, b)) = total + a * b
    go(a, total) = (a, add(total, (; a=2 * a, b=1.0)))
    @test two_plain_calls(go, 3.0, 0.0) == ((3.0, 6.0), (3.0, 12.0))
    @testset "$(getfield(state, :name))" for state in (S.holds_product, S.holds_each)
        @test two_calls(state, :go!, (; a=3.0, total=0.0), (:a, :total)) == two_plain_calls(go, 3.0, 0.0)
    end
    # Two held states of one text: each adds the `a` of its own pair once more at the end.
    both(total, pair) = add(total, pair) + pair.a
    go_two(a, b, one, two) = (a, b, both(one, (; a=2 * a, b=b + 1)), both(two, (; a=a + 10, b=b)))
    @test first(two_plain_calls(go_two, 3.0, 5.0, 0.0, 0.0)) == (3.0, 5.0, 42.0, 78.0)
    @testset "$(getfield(state, :name))" for state in (S.holds_two_products, S.holds_two_each)
        @test two_calls(state, :go!, (; a=3.0, b=5.0, one=0.0, two=0.0), (:a, :b, :one, :two)) ==
            two_plain_calls(go_two, 3.0, 5.0, 0.0, 0.0)
    end
    # A tuple inside a tuple. The `b` of the holder, and of the state that a free update is given, stays as it is.
    add_nested(total, p, q, r) = ((a, (b, c)) = (p, (q, r)); total + a * b * c)
    go_nested(b, total) = (b, add_nested(total, 2.0, 5.0, 2.0))
    @test two_plain_calls(go_nested, 3.0, 0.0) == ((3.0, 20.0), (3.0, 40.0))
    @testset "$update" for update in (:go!, :go_by_product!)
        @test two_calls(S.holds_nested, update, (; b=3.0, u=2.0, v=5.0, total=0.0), (:b, :total)) == two_plain_calls(go_nested, 3.0, 0.0)
    end
    @test two_calls(S.holds_a_b, S.adds_nested_free!, (; b=3.0, total=0.0, p=2.0, q=5.0, r=2.0), (:b, :total)) ==
        two_plain_calls(go_nested, 3.0, 0.0)
    # A method without `!` that gives a value of its state another one in a tuple inside a tuple is refused where the
    # state is defined, as with one name on the left.
    @test_throws r"the method `taken` assigns `b`.*, which is an input of the state" macroexpand(S,
        :(@kernel sets_nested(b, total) = begin
            taken(p, q) = begin
                a, (b, c) = p, (q, p)
                return a * b * c
            end
        end))
end

@testset "an equation that takes a value apart by the names of its fields" begin
    S = UpdateSyntax
    pair = (; high=5.0, low=2.0)
    function look(x, seen)
        (; low, high) = pair
        (x + 1, seen + low + 10 * x + 100 * (x - low) + 1000 * 2 * high + 10000 * high + 100000 * (x - low))
    end
    @test first(two_plain_calls(look, 7.0, 0.0)) == (8.0, 560572.0)
    @testset "$(getfield(state, :name))" for state in (S.takes_each_field, S.takes_fields)
        @test two_calls(state, :look!, (; pair, x=7.0, seen=0.0), (:x, :seen)) == two_plain_calls(look, 7.0, 0.0)
    end
    go(x, seen, low, mu) = (look(x, seen)..., low + 1, mu + low + 1)
    @test two_calls(S.holds_takes_fields, :go!, (; pair, x=7.0, seen=0.0, low=30.0, mu=40.0), (:x, :seen, :low, :mu)) ==
        two_plain_calls(go, 7.0, 0.0, 30.0, 40.0)
    # A method can have one such line more than once: each has the whole value under a name of its own.
    other = (; high=8.0, low=3.0)
    look_at((; low, high), x, seen) =
        (x + 1, seen + low + 10 * x + 100 * (x - low) + 1000 * 2 * high + 10000 * high + 100000 * (x - low))
    @test look_at(pair, 7.0, 0.0) == look(7.0, 0.0)
    both(x, seen) = look_at(other, look_at(pair, x, seen)...)
    @test two_calls(S.holds_two_takers, :go!, (; pair, other, x=7.0, seen=0.0), (:x, :seen)) == two_plain_calls(both, 7.0, 0.0)
    function beside(x, seen, total)
        x, seen = look_at(pair, x, seen)
        (; low, high) = other
        (x, seen, total + low + 10 * high + 100 * 2 * low + 1000 * low + 10000 * (high - x))
    end
    @test two_calls(S.holds_and_takes, :go!, (; pair, other, x=7.0, seen=0.0, total=0.0), (:x, :seen, :total)) ==
        two_plain_calls(beside, 7.0, 0.0, 0.0)
    split_count(k, seen) = seen + 10 * div(k, 2) + rem(k, 2)
    two_splits(k, n, seen) = (k + 1, n + 3, split_count(n, split_count(k, seen)))
    @test two_calls(S.holds_two_splits, :go!, (; k=7, n=10, seen=0), (:k, :n, :seen)) == two_plain_calls(two_splits, 7, 10, 0) ==
        ((8, 13, 81), (9, 16, 182))
    beside_split(k, n, seen, total) = (k + 1, n + 3, split_count(k, seen), total + 100 * div(n, 2) + rem(n, 2))
    @test two_calls(S.holds_and_splits, :go!, (; k=7, n=10, seen=0, total=0), (:k, :n, :seen, :total)) ==
        two_plain_calls(beside_split, 7, 10, 0, 0)
    # An entry and an index that is computed have such names too.
    draws = (; position=[1.0 10.0; 2.0 20.0; 3.0 30.0], weight=[1.0, 2.0, 3.0])
    weigh(k, seen) = 10 * seen + sum(2 .* draws.position[k, :] .+ draws.weight[k+1])
    two_weighs(k, n, seen) = (n, k, weigh(n, weigh(k, seen)))
    @test two_calls(S.holds_two_weighs, :go!, (; draws, k=1, n=2, seen=0.0), (:k, :n, :seen)) == two_plain_calls(two_weighs, 1, 2, 0.0) ==
        ((2, 1, 310.0), (1, 2, 31526.0))
    # The names are fields of the state, and the name that the build makes for the whole value is none.
    @test getfield(S.takes_fields, :fields) == (:low, :high, :hi, :width, :mu, :n, :wide)
    @test_throws "`(; low, x[1]) = pair` stands among the equations of a state, where such a line gives names their values: " *
        "write plain names between the `;` and the `)`, as in `(; low, high) = ends`" macroexpand(S,
        :(@kernel takes_an_entry(pair, x) = begin
            (; low, x[1]) = pair
            go!() = begin
                x = low
            end
        end))
    @test_throws "the record `(; a = x, b = x + 1)` in a state's equations names quantities, as in " *
        "`(; position = z.position, error)`; give `x + 1` a name of its own first" macroexpand(S,
        :(@kernel takes_of_written(choice, x, other) = begin
            (; a, b) = choice ? (; a=x, b=x + 1) : other
            go!() = begin
                x = a + b
            end
        end))
    # A refusal of the value shows the line as it is written.
    missing_function = Core.eval(S, :(@kernel takes_of_nothing(x) = begin
        (; low, high) = no_such_function(x)
        go!() = begin
            x = low + high
        end
    end))
    @test_throws "(; low, high) = no_such_function(x)" compile_state_transition(missing_function, :go!, (; x=1.0); outputs=(:x,))
    # So does one of the state on the right. A value that the method carries for it needs a name of the text.
    lacks_an_input = Core.eval(S, :(@kernel takes_of_lacking(x) = begin
        (; wide) = keeps_span(x)
        go!() = begin
            x = wide
        end
    end))
    @test_throws "(; wide) has no value for its input b; pass it, give it a default, or name the state, as in " *
        "`part = keeps_span(...)`, and carry it as `part_b`. A carried value that no update writes stays what it was at entry." compile_state_transition(
        lacks_an_input, :go!, (; x=1.0); outputs=(:x,))
end

@testset "a line that takes a value apart gives a named tuple by the names of its fields" begin
    S = UpdateSyntax
    # Which inputs the state holds by their fields. The `_` of two lines in `drops!` is no name that ties them.
    @test getfield(S.takes_apart, :unpacked) == (:r,)
    @test getfield(S.takes_apart_read, :unpacked) == ()
    outputs = (:u, :low, :high, :rest)
    build(update) = compile_state_transition(S.takes_apart, update,
        (; r=(; x=0.0, y=0.0), u=2.0, v=3.0, low=0.0, high=0.0, rest=0.0); outputs)
    calls(update) = two_calls(S.takes_apart, update,
        (; r=(; x=0.0, y=0.0), u=2.0, v=3.0, low=0.0, high=0.0, rest=0.0), outputs)
    function inside(u, _...)
        s = (; y=10 * u, x=10 * 3.0)
        lead, (r, rest) = u, (s, 3.0)
        (u + 1, r.x + lead, r.y, rest)
    end
    function of_one(u, _...)
        pair = (; s=(; y=10 * u, x=10 * 3.0), last=3.0)
        r, rest = pair
        (u + 1, r.x + u, r.y, rest)
    end
    expected = two_plain_calls(inside, 2.0)
    @test expected == two_plain_calls(of_one, 2.0) == ((3.0, 32.0, 20.0, 3.0), (4.0, 33.0, 30.0, 3.0))
    @testset "$update" for update in (:line_by_line!, :inside!, :of_one!, :of_one_inside!, :written_out!, :by_results!, :by_part!)
        @test calls(update) == expected
    end
    # Up to 0.1.96 the build stopped at both lines where the state holds `r` as one value. The value that comes back has
    # the fields in the order in which the caller gave them.
    read_alone(u, _...) = (u + 1, 30.0 + u, 10 * u, 3.0, (; x=30.0, y=10 * u))
    @testset "$update, with `r` as one value" for update in (:of_one!, :of_one_inside!)
        @test two_calls(S.takes_apart_read, update,
            (; r=(; x=0.0, y=0.0), u=2.0, v=3.0, low=0.0, high=0.0, rest=0.0), (outputs..., :r)) == two_plain_calls(read_alone, 2.0) ==
            ((3.0, 32.0, 20.0, 3.0, (; x=30.0, y=20.0)), (4.0, 33.0, 30.0, 3.0, (; x=30.0, y=30.0)))
    end
    function swaps(u, _...)
        q, r = (; y=10 * u, x=10 * 3.0), (; x=u, y=3.0)
        (r, q), rest = (q, r), u
        (u + 1, r.x - q.x, r.y - q.y, rest)
    end
    @test two_plain_calls(swaps, 2.0) == ((3.0, 28.0, 17.0, 2.0), (4.0, 27.0, 27.0, 3.0))
    @test calls(:swaps!) == two_plain_calls(swaps, 2.0)
    drops(u, _...) = (u + 1, u, 3.0, 3.0)
    @test calls(:drops!) == two_plain_calls(drops, 2.0) == ((3.0, 2.0, 3.0, 3.0), (4.0, 3.0, 3.0, 3.0))
    # Up to 0.1.96 `number!` and `by_rows!` stopped the build, and `by_kept_rows!` was built with a read at one index.
    x = [10.0, 20.0, 30.0, 40.0]
    beside = (; r=(; x=0.0, y=0.0), u=2.0, n=1, low=0.0, x, y=[0.0, 0.0], rows=[1, 2])
    @testset "a plain name beside a named tuple: $update" for (update, outputs, go, start) in (
            (:number!, (:u, :low), (u, _...) -> (u + 1, 3.0 + 10 * u + u), 2.0),
            (:by_rows!, (:rows, :y), (rows, _...) -> (rows .+ 1, x[rows]), [1, 2]),
            (:by_kept_rows!, (:u, :y), (u, _...) -> (u + 1, x[[1, 2]]), 2.0))
        @test two_calls(S.beside_named, update, beside, outputs) == two_plain_calls(go, start)
    end
    # The name and the value beside a named tuple may be numbers of two types.
    @test values(run!(compile_state_transition(S.beside_named, :other_number!, beside; outputs=(:low, :n)))) == (1, 2)
    # Three numbers for a name that holds two and one that holds one: up to 0.1.96 the three went there in a row.
    @test_throws "`(r, rest) = three` takes a value apart, and a named tuple is among the names or the values" build(:more_values!)
    @test_throws "`(r, rest) = u` takes a value apart, and a named tuple is among the names or the values" build(:one_value!)
    # A call that gives three numbers, and one that gives a named tuple with its fields in another order. The words say
    # what `written_out!` does. Two numbers under one name give `r` one of them.
    @testset "$update" for (update, line) in ((:of_call!, "(r, rest) = three_of(u)"), (:whole_call!, "r = turned_of(u, v)"),
            (:beside_expression!, "(low, r) = (u + 1, s)"), (:two_values!, "(r, rest) = two"), (:added_to!, "r += u"))
        @test_throws "`$line` in `$update` gives one value to `r`, which holds a named tuple with the fields (:x, :y). The " *
            "build does not know the fields of that value, so it cannot write them there. Give the value a name of its own, " *
            "as `r_made`, and where it is a named tuple with these fields, write `r = (; x=r_made.x, y=r_made.y)`" build(update)
    end
    # A tuple of two numbers is no named tuple under any name.
    @test_throws "cannot assign one value to a record; assign its fields, or a record with the same fields" build(:tuple_beside!)
end

# Up to 0.1.96, by reading its source, the build stopped here with a `BoundsError` that names no line: it asked for the
# second result of a call that has one.
@testset "one call gives several names their values where the build follows the paths of a method" begin
    function beside_copy(k, seen)
        half, rest = divrem(k, 2)
        (k + 3, seen + 10 * half + rest)
    end
    function in_loop(k, seen)
        for _ in 1:8
            k, rest = divrem(k, 2)
            seen = 10 * seen + rest
            k == 0 && break
        end
        (k + 7, seen)
    end
    @testset "$update" for (update, go, expected) in ((:beside_copy!, beside_copy, ((14, 51), (17, 121))),
            (:in_loop!, in_loop, ((7, 1101), (7, 1101111))))
        inputs, outputs = (; k=11, r=(; half=0, rest=0), seen=0), (:k, :seen)
        @test two_plain_calls(go, 11, 0) == expected
        @test two_calls(UpdateSyntax.splits_on_paths, update, inputs, outputs) == expected
        program = compile_state_transition(UpdateSyntax.splits_on_paths, update, inputs; outputs)
        @test check_program(program) === program
    end
end

@testset "a refusal shows a value that the build named as the text has it" begin
    R = ReactiveKernelMethods
    # For each name that the lowering adds to a text, it keeps the expression whose value the name holds, as the
    # author wrote it. There is none for a result that two `return`s give, for a result that the text drops, for a
    # draw, which the lowering writes in a form of its own, and for an expression that prints on several lines.
    made(name, formals, text, methods...) =
        Dict(R._lower_method(@__MODULE__, name, formals, Meta.parse("begin\n$text\nend"); methods=Set{Symbol}(methods))[5])
    spread = made(:spread, [:a, :b, :k], "x = a .+ gap(a - k * b)\nreturn x", :gap)
    @test spread[:argument] == "a - k * b"
    @test spread[:value_2] == "gap(a - k * b)"
    @test made(:spread, [:a, :b, :k], "return a - k * b")[:result] == "a - k * b"
    @test made(:spread, [:a, :b, :k], "k > 0 && return a .+ 1\nreturn b .- 1")[:result] === nothing
    @test made(:go!, [:s], "left, _ = widened(ends, scale)\nscale = 2 * left")[:dropped] === nothing
    @test made(:go!, [:s, :rng], "x = x .+ step!(randn(rng))", :step!)[:draw] === nothing
    @test made(:go!, [:s], "x = x .+ ordered(flag ? x : -x)", :ordered)[:argument] === nothing
    # The number of rounds of a loop is an expression of the lowering's, which the author did not write: none for it.
    # The bounds that the author wrote keep their text.
    @test made(:go!, [:s], "for o in ordered\ntotal += o\nend")[:count] === nothing
    @test made(:go!, [:s], "for i in 2:n\ntotal += i\nend")[:count] === nothing
    stepped = made(:go!, [:s], "for i in (a + 1):2:n\ntotal += i\nend")
    @test stepped[:count] === nothing && stepped[:low] == "a + 1"
    # The name for `a && f!(z)` holds the value of the whole, and its text is the whole.
    @test made(:go!, [:s], "kept = flag && check!(z)", :check!)[:holds] == "flag && check!(z)"
    # The four kinds of words. A name that the author wrote is shown as it is, also the name `dropped`: the lowering
    # then has another name for a `_`.
    names = (:dropped => nothing, :value => "a - k * b", :result => nothing, :dropped_2 => nothing)
    @test R._said_local(:gap, names, :kept) === :kept
    @test R._said_local(:gap, names, :dropped) === R._said_local(:gap, names, :dropped_2) === :_
    @test R._said_local(:gap, names, :value) == "the value of `a - k * b` in `gap`"
    @test R._said_local(:gap, names, :result) == "a value that `gap` computes"
    @test R._said_argument(:gap, :k) == "the argument `k` of `gap`"
    own = R._lower_method(@__MODULE__, :own, Symbol[], Meta.parse("begin\ndropped = 1\nleft, _ = pair()\nend"); methods=Set([:pair]))[5]
    @test first.(own) == (:dropped_2,)
    @test R._said_local(:own, own, :dropped) === :dropped && R._said_local(:own, own, :dropped_2) === :_
    # What the build writes down where it expands a call, made by hand: the names of the third call are those of
    # `gap`, a method without `!`.
    facts = R._BuildFacts()
    ctx = (; build=facts, entries=Set{Symbol}(), projections=Dict{Pair{Symbol,Symbol},Symbol}())
    push!(facts.starts, "#gap_3_" => :gap, "#gap_31_" => :gap, "#go!_1_" => :go!, "#own_4_" => :own)
    slot(n) = Symbol("#gap_3_", n)
    foreach(n -> facts.said[slot(n)] = R._said_local(:gap, names, n), (:kept, :dropped, :value, :result))
    facts.said[slot(:arg_k)] = R._said_argument(:gap, :k)
    @test R._said_name(ctx, slot(:kept)) == "`kept`" && R._said_bare(ctx, slot(:kept)) == "kept"
    @test R._said_name(ctx, slot(:dropped)) == "`_`"
    @test R._said_name(ctx, slot(:value)) == R._said_bare(ctx, slot(:value)) == "the value of `a - k * b` in `gap`"
    @test R._said_name(ctx, slot(:result)) == "a value that `gap` computes"
    @test R._said_name(ctx, slot(:arg_k)) == "the argument `k` of `gap`"
    # A quantity that the build names from one of these, as a field of a record under the name, has what stands
    # behind the start of its call, in a method with `!` and in one without. The longest start is the call's.
    @test R._said_name(ctx, slot(:kept_low)) == "`kept_low`"
    @test R._said_name(ctx, Symbol("#gap_31_far")) == "`far`"
    @test R._said_name(ctx, Symbol("#go!_1_r_high")) == "`r_high`"
    # A quantity of the state has its name. A name of a call that this build did not expand is shown as before.
    @test R._said_name(ctx, :scale) == "`scale`"
    @test R._said_name(ctx, Symbol("#other!_7_x")) == "`x`"
    @test R._said_name(ctx, Symbol("#other_7_x")) == "`#other_7_x`"
    # Where a place takes a name, a value without a name in the text keeps the build's, which is no plain name.
    @test R._text_name(ctx, slot(:kept)) === :kept && R._text_name(ctx, slot(:dropped)) === :_
    @test R._text_name(ctx, slot(:value)) === slot(:value) && R._text_name(ctx, slot(:arg_k)) === slot(:arg_k)
    # The two stops of a name without a shape, asked with these names: the names are the text's and the line is
    # shown with its left side, and a value without a name is said in words, its line without a left side.
    words(f) = try
        f()
        "nothing was refused"
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    line = R._MathLayout(Symbol[], Any[:(widened(ends, scale))], @__MODULE__)
    rule(outputs...) = R._LayoutRule((), outputs, line)
    by_place = words(() -> R._refuse_by_place(ctx, rule(slot(:kept), slot(:dropped)), (:low, :high), [slot(:kept), slot(:dropped)]))
    @test startswith(by_place, "cannot infer sampler layout for kept, _: the right side of `kept, _ = widened(ends, scale)` has its " *
        "values under the names low, high")
    # The names of a called update are its own, and `(; low, high) = f(x)` writes no field of the state there. Where
    # a name on the left is the state's, the words say that it does, as before.
    @test endswith(by_place, "as in `r = f(x)` and `r.low`. `(; low, high) = f(x)` takes them by name too")
    # Where a state of the build has one of these names, a method without `!` that assigns it is refused where the
    # state is defined. The words then name the one form that is built there.
    carries(inputs, fields) = R._KernelState(inputs, nothing, (;), (;), (), fields, :carries, (), ())
    for state in (carries((:low, :scale), ()), carries((:scale,), (:high,)))
        facts.states = (state,)
        @test endswith(words(() -> R._refuse_by_place(ctx, rule(slot(:kept), slot(:dropped)), (:low, :high),
            [slot(:kept), slot(:dropped)])), "read each by its name, as in `r = f(x)` and `r.low`")
    end
    facts.states = (carries((:scale,), (:width,)),)
    @test words(() -> R._refuse_by_place(ctx, rule(slot(:kept), slot(:dropped)), (:low, :high), [slot(:kept), slot(:dropped)])) == by_place
    # The same where the state with such a name is one that a state of the build holds: its methods are built too.
    push!(facts.held_states, :inner => (; state=carries((:high,), ())))
    @test endswith(words(() -> R._refuse_by_place(ctx, rule(slot(:kept), slot(:dropped)), (:low, :high),
        [slot(:kept), slot(:dropped)])), "read each by its name, as in `r = f(x)` and `r.low`")
    empty!(facts.held_states)
    facts.states = ()
    @test endswith(words(() -> R._refuse_by_place(ctx, rule(:left, slot(:dropped)), (:low, :high), [:left])), "`(; low, high) = f(x)` " *
        "takes them by name too, and where the state has a field of one of these names, it writes that field")
    # A name `dropped` that the author wrote is shown as `dropped`, beside a `_` of the same line, which the lowering
    # then names `dropped_2`.
    theirs(n) = Symbol("#own_4_", n)
    foreach(n -> facts.said[theirs(n)] = R._said_local(:own, own, n), (:dropped, :dropped_2))
    @test startswith(words(() -> R._refuse_by_place(ctx, rule(theirs(:dropped), theirs(:dropped_2)), (:low, :high),
        [theirs(:dropped), theirs(:dropped_2)])), "cannot infer sampler layout for dropped, _: the right side of " *
        "`dropped, _ = widened(ends, scale)` has")
    # The ways out of the stop of a name without a shape are written with what the author can type. For a name of
    # a called update: an earlier line in that update's text, and an example in `hints` under the name.
    absent = [slot(:kept), slot(:arg_k), slot(:value), slot(:result)]
    @test words(() -> R._refuse_absent(ctx, [rule(slot(:kept))], [0], absent)) == "cannot infer sampler layout for " *
        "kept, the argument `k` of `gap`, the value of `a - k * b` in `gap`, a value that `gap` computes: the build knows " *
        "no shape for the result of `kept = widened(ends, scale)`. In the text of `gap`, an earlier line can start the " *
        "name from a value whose shape is known, as `kept = zero(x)` does. Where the function that builds the method " *
        "takes `hints`, an example of the value does it too: `hints=(; kept=value)`"
    # Two calls of one update keep an argument each, and the words for both are the same: the stop says them once.
    facts.said[Symbol("#gap_31_arg_k")] = R._said_argument(:gap, :k)
    @test startswith(words(() -> R._refuse_absent(ctx, Any[], Int[], [slot(:arg_k), Symbol("#gap_31_arg_k"), slot(:kept)])),
        "cannot infer sampler layout for the argument `k` of `gap`, kept: the build knows")
    # Where an input of the build has that name, an example under it is the input's, and the words give the first
    # way alone.
    with_input = (; ctx..., entries=Set([:kept]))
    @test endswith(words(() -> R._refuse_absent(with_input, [rule(slot(:kept))], [0], absent)), "the result of `kept = " *
        "widened(ends, scale)`. In the text of `gap`, an earlier line can start the name from a value whose shape is " *
        "known, as `kept = zero(x)` does")
    # A value without a name in the text has no key of `hints`: the first way alone, for a name that the author gives.
    @test words(() -> R._refuse_absent(ctx, [rule(slot(:value))], [0], [slot(:value)])) == "cannot infer sampler " *
        "layout for the value of `a - k * b` in `gap`: the build knows no shape for the result of `widened(ends, scale)`. " *
        "In the text of `gap`, the value can have a name, which an earlier line starts from a value whose shape is known, " *
        "as `name = zero(x)` does"
    @test endswith(words(() -> R._refuse_absent(ctx, Any[], Int[], [slot(:arg_k)])), "the build knows no shape for this " *
        "name. In the text of `gap`, the value can have a name, which an earlier line starts from a value whose shape is " *
        "known, as `name = zero(x)` does")
    # A quantity of the state is shown as before, and so are the two ways out with its name.
    @test words(() -> R._refuse_absent(ctx, [rule(:half)], [0], [:half])) == "cannot infer sampler layout for half: the " *
        "build knows no shape for the result of `half = widened(ends, scale)`. In an update, an earlier line can start the " *
        "name from a value whose shape is known, as `half = zero(x)` does. Where the function that builds the method takes " *
        "`hints`, an example of the value does it too: `hints=(; half=value)`"
    # A field that is read of a named tuple is said with the dot, and of a value that has words as a field of that. A name
    # of the build's own that has no words is left out, and so is a field of one.
    fields = (; ctx..., projections=Dict((slot(:kept) => :low) => slot(:kept_low), (:r => :low) => :r_low,
        (:r_low => :far) => :r_low_far, (slot(:arg_k) => :low) => slot(:arg_k_low), (Symbol("#joint7") => :low) => Symbol("#joint7_low")))
    @test R._listed(fields, slot(:kept_low)) == "kept.low" && R._listed(fields, :r_low_far) == "r.low.far"
    @test R._listed(fields, slot(:arg_k_low)) == "the field `low` of the argument `k` of `gap`"
    @test R._listed(fields, Symbol("#joint7")) === R._listed(fields, Symbol("#joint7_low")) === nothing
    # The results of a function that names them: `r = f(x)` is shown as the text has it, and both ways out are for all
    # results. In an equation there is one, and where the results have no name, their words stand once for all of them.
    facts.said[slot(:record)] = R._said_local(:gap, ((:record => "parted(x)"),), :record)
    both(of) = (Symbol(of, :_low), Symbol(of, :_high))
    foreach(of -> foreach((n, field) -> facts.results[n] = of => field, both(of), (:low, :high)), (:u, slot(:kept), slot(:record)))
    parted(outputs, of, equation) = R._LayoutRule((:x,), outputs,
        R._CallLayout(:parted, nothing, R._NamedResults(of, [:low, :high], :parted, equation)))
    named(outputs, of, equation, absent...) = words(() -> R._refuse_absent(ctx, [parted(outputs, of, equation)], [0],
        Symbol[outputs..., absent...]))
    example = "`hints=(; parted=(; low=value, high=value))`"
    hinted = "Where the function that builds the method takes `hints`, an example of each result does it"
    @test named(both(:u), :u, false) == "cannot infer sampler layout for u.low, u.high: the build knows no shape for the " *
        "result of `u = parted(x)`. In an update, an earlier line can start the name from values whose shapes are known, as " *
        "`u = (; low=zero(x), high=zero(x))` does. $hinted too: $example"
    @test occursin("for kept.low, kept.high: the build knows no shape for the result of `kept = parted(x)`. In the text of " *
        "`gap`, an earlier line can start the name from values", named(both(slot(:kept)), slot(:kept), false))
    @test named(both(slot(:record)), slot(:record), false, :low) == "cannot infer sampler layout for the value of " *
        "`parted(x)` in `gap`, low: the build knows no shape for the result of `parted(x)`. In the text of `gap`, the results " *
        "can have a name, which an earlier line starts from values whose shapes are known, as `name = (; low=zero(x), " *
        "high=zero(x))` does. $hinted too: $example"
    @test named((Symbol("#joint7"),), :half, true, :half) == "cannot infer sampler layout for half: the build knows no shape " *
        "for the result of `half = parted(x)`. $hinted: $example"
    # The second producer of a field, as `@recipe` declares one, takes its shape from the field. The field alone is listed.
    second = [:half, Symbol("#second_half")]
    @test words(() -> R._refuse_absent(fields, [rule(:half)], [0], second)) == words(() -> R._refuse_absent(ctx, [rule(:half)], [0], [:half]))
    # Where no equation can be shown, the words are about the names that are listed, or about the value.
    @test startswith(words(() -> R._refuse_absent(fields, Any[], Int[], [Symbol("#passed12_value"), :half])), "cannot infer sampler " *
        "layout for half: the build knows no shape for this name. In an update, an earlier line can start the name from a value " *
        "whose shape is known, as `half = zero(x)` does.")
    @test startswith(words(() -> R._refuse_absent(fields, Any[], Int[], [Symbol("#joint7")])), "cannot infer sampler layout for " *
        "a value that has no name in the text: the build knows no shape for it. In an update, an earlier line can start the " *
        "name from a value whose shape is known, as `name = zero(x)` does.")
    # The name of a type that an equation reads as a value: the words say so, and advise no line that assigns the name.
    # The type is one of the text's module, whatever the build's own module has under the name.
    zeroed = R._MathLayout([:Float64], Any[:(zero(Float64))], @__MODULE__)
    typed = R._LayoutRule((:Float64,), (:half,), zeroed)
    @test words(() -> R._refuse_absent(ctx, [typed], [1], [:half, :Float64])) == "`Float64` is the name of a type, and " *
        "`half = zero(Float64)` reads it as a value. An equation reads every name in it as a value of the run, beside those " *
        "of the functions that it calls, and nothing gives a value to the name of a type. Write the number itself, as `0.0` " *
        "for `zero(Float64)`, make it from a value that has the type, as `zero(x)` does for a number `x`, or call a function of " *
        "your own that names the type, as `whole(x) = round(Int, x)` does"
    nowhere = R._LayoutRule((:Float64,), (:half,), R._MathLayout([:Float64], Any[:(zero(Float64))], Module(:Bare, false, false)))
    @test startswith(words(() -> R._refuse_absent(ctx, [nowhere], [1], [:Float64])), "cannot infer sampler layout for Float64: ")
    # A name that another line gives is a value of the text, also where the module has a type under it.
    @test startswith(words(() -> R._refuse_absent(ctx, [typed, rule(:Float64)], [1, 0], [:half, :Float64])), "cannot infer " *
        "sampler layout for half, Float64: the build knows no shape for the result of `Float64 = widened(ends, scale)`")
    # And so is a name that a text of the state assigns, where the update that is built does not come to that line.
    push!(facts.assigned, :Float64)
    @test startswith(words(() -> R._refuse_absent(ctx, [typed], [1], [:Float64])), "cannot infer sampler layout for Float64: ")
    delete!(facts.assigned, :Float64)
    @test !any(occursin('#', words(f)) for f in (() -> R._refuse_by_place(ctx, rule(slot(:kept), slot(:dropped)), (:low, :high), [slot(:kept)]),
        () -> R._refuse_absent(ctx, [rule(slot(:kept))], [0], absent)))
    # The other refusals that name a quantity ask the same. One of them, of a value whose field the method writes:
    @test startswith(R._no_parts_said(ctx, slot(:kept), Float64), "the method writes a field of `kept`, and `kept` is read whole")
    @test startswith(R._no_parts_said(ctx, slot(:arg_k), Float64), "the method writes a field of the argument `k` of `gap`, and " *
        "the argument `k` of `gap` is read whole")
    # Each of the places that name a quantity, asked by itself: with a name of a called method, and with a value that has
    # none in the text.
    entry = R._ReadSlice{1}(1)
    s = (; source=(; ctx..., index=Dict(slot(:kept) => 1), quantities=[R.Quantity(slot(:kept), (), entry)], groups=(;),
            layouts=nothing, types=Dict{Symbol,Any}(slot(:kept) => @NamedTuple{low::Float64}, slot(:value) => Nothing,
            slot(:arg_k) => Float64)), records=Dict{Symbol,Any}(), constants=(; flag=true), groups=(;), active=Any[])
    said_of(f, args...) = words(() -> f(args...))
    @test said_of(R._kernel_item, s, slot(:kept), 1) == "kept[1] is one entry of an array, and only a whole quantity can be " *
        "named here; assign the entry to a name first"
    @test startswith(said_of(R._kernel_item, s, slot(:value), 2), "entry 2 of the value of `a - k * b` in `gap` is one entry")
    @test said_of(R._kernel_item, s, R._Built(nothing), 1) == "`[1]` is read of nothing, a value fixed when the method is " *
        "built, which has no entries"
    @test said_of(R._kernel_copy_fields!, ctx, Symbol[], Symbol[], slot(:kept), (; low=slot(:kept_low))) ==
        "incompatible reactive copy fields: kept and a named tuple with the fields (:low,)"
    @test said_of(R._kernel_copy_fields!, ctx, Symbol[], Symbol[], (:a, :b), slot(:value)) == "incompatible reactive copy " *
        "fields: a tuple with 2 entries and the value of `a - k * b` in `gap`"
    pairs_of = (; ctx..., index=Dict(slot(:kept) => 1, :a => 2, :b => 3))
    @test said_of(R._record_lanes, pairs_of, [slot(:kept), slot(:kept)], [:a, :b]) == "a record copy writes kept twice"
    @test said_of(R._project!, s.source, slot(:kept), :far) == "kept has no field far; available fields: (:low,)"
    @test said_of(R._project!, s.source, slot(:value), :far) == "`.far` is read of the value of `a - k * b` in `gap`, which " *
        "is `nothing` here; read it under `if !isnothing(...)`, which the build decides"
    @test said_of(R._project!, s.source, slot(:arg_k), :far) == "no reactive fields declared for the argument `k` of `gap` " *
        "(accessed .far)"
    @test said_of(R._kernel_unfixed, s, slot(:kept), R._Built(3)) == "`kept` is 3, fixed when the method is built, and takes " *
        "a value of the run here; give the value of the run another name"
    @test startswith(said_of(R._kernel_unfixed, s, slot(:kept), :flag), "`kept` takes a value of the run here, and " *
        "`constants` gives `flag`, which it stands for here, as true, fixed when the method is built: ")
    @test said_of(R._source_recipe, s.source, true, slot(:kept), entry, ()) == "duplicate recipe for kept"
    @test R._capacity_said(ctx, slot(:kept)) == "kept" && R._capacity_said(ctx, 4) == "4"
    @test R._capacity_said(ctx, R._BankPower(2, slot(:arg_k))) == "2^the argument `k` of `gap`"
    # A name that comes to stand for another named tuple has a quantity of its own from there on, `#mine_2`, and so has
    # each field of it. The words are those of the name, as for any other name of the text.
    anew = R._said_anew!((; s..., source=(; s.source..., build=(; facts.said, facts.starts, default=nothing))),
        R._anew_name(s, :mine), :mine)
    R._say_fields!(ctx, (; low=Symbol(anew, :_low), pair=(Symbol(anew, :_pair_1),)), facts.said[anew])
    @test anew === Symbol("#mine_2") && R._said_name(ctx, anew) == "`mine`"
    @test R._said_name(ctx, Symbol(anew, :_low)) == "`mine_low`" && R._said_bare(ctx, Symbol(anew, :_pair_1)) == "mine_pair_1"
    R._say_fields!(ctx, (; low=slot(:value_low), pair=(slot(:value_pair_1),)), facts.said[slot(:value)])
    @test R._said_name(ctx, slot(:value_low)) == "the field `low` of the value of `a - k * b` in `gap`"
    @test R._said_name(ctx, slot(:value_pair_1)) == "entry 1 of the field `pair` of the value of `a - k * b` in `gap`"
    # A field has its words from these, and one of a name that the text has in `gap` needs none: it stands behind the start
    # of the call. The way out of a stop about it is then a name that the author gives, since no line starts `kept_far`.
    @test R._field_words(ctx, anew) === :mine && R._field_words(ctx, slot(:value)) == facts.said[slot(:value)]
    R._say_fields!(ctx, (; far=slot(:kept_far)), R._field_words(ctx, slot(:kept)))
    @test R._said_name(ctx, slot(:kept_far)) == "`kept_far`"
    @test endswith(R._ways_out(ctx, slot(:kept_far)), "as `name = zero(x)` does")
    # One result of a call whose value has no name is a field of that value.
    @test R._said_name(ctx, slot(:record_low)) == "the field `low` of the value of `parted(x)` in `gap`"
    @test R._said_name(ctx, slot(:kept_low)) == "`kept_low`"
    # What takes a value: a name of the text, or a value of the author's line where the syntax pass gave the name.
    # An update has the words of its call; among the equations of a state every name is the text's.
    equations = (; source=(; build=(; default=nothing)), active=Any[])
    in_gap = (; source=(; build=(; default=(; name=:gap, made=names) => 0)), active=Any[])
    @test R._said_taker(equations, :result) == "`result`" && R._said_taker(in_gap, :scale) == "`scale`"
    @test R._said_taker(in_gap, :result, "`return a`") == "a value of `return a` in `gap`"
    @test R._said_taker(in_gap, :result) == "a value that `gap` computes"
    # What the author wrote stands in front of a statement and is none: an argument that the first statement alone reads
    # is found behind it, so the caller's value is not copied for the call.
    low = R._lower_method(@__MODULE__, :noisy, [:x, :r], :(begin; return x + rand(r); end); methods=Set{Symbol}())
    @test any(x -> x isa R._Authored, low[1].args) && R._kr_read_first(low[1], [:x, :r], low[2], ()) == (:x,)
    # The syntax pass itself shows a draw as the author wrote it.
    @test words(() -> made(:go!, [:s, :rng], "for v in ordered(randn(rng))\nx = v\nend")) == "a kernel update cannot use the " *
        "loop `v in ordered(randn(rng))`; loop over `a:b`, `a:step:b`, `eachindex(v)`, `axes(X, d)`, `eachcol(X)`, " *
        "`eachrow(X)`, `enumerate(...)` or a vector"
    @test words(() -> made(:go!, [:s, :rng], "x = [h.(y[:, j] .+ randn(rng)) for j in axes(y, 2)]")) == "a kernel update " *
        "cannot use the comprehension `[h.(y[:, j] .+ randn(rng)) for j = axes(y, 2)]`; call one kernel in its cell, with its " *
        "inputs by position, as in `[cell(A[:, j], b) for j in axes(A, 2)]`"
    # Emitted code does not ask these words. Its names are the build's with the start of a call of an update with `!`
    # taken off, and the build's whole for a method without `!`, as before.
    @test R._local_name(Symbol("#gap!_3_arg_k")) === :arg_k && R._julia_identifier(Symbol("#gap!_3_arg_k")) === :arg_k
    @test R._local_name(slot(:kept)) === slot(:kept) && R._julia_identifier(slot(:kept)) === :gap_3_kept
    @test R._local_name(slot(:value)) === slot(:value)
end

@testset "a named tuple written in the argument of a call" begin
    build(name, outputs; kw...) = compile_state_transition(UpdateSyntax.record_calls, name, (; low=1.0, high=3.5, scale=2.0); outputs, kw...)
    bindings = (; given=UpdateSyntax.gap_of)
    asked_again = Dict{Symbol,Int}()
    @testset "$name" for (name, expected, kw) in ((:gap!, (; scale=5.0), (;)), (:gap_short!, (; scale=5.0), (;)),
            (:gap_plain!, (; scale=5.0), (;)), (:widen!, (; low=-1.0, high=5.5), (;)), (:widen_other_order!, (; low=-1.0, high=5.5), (;)),
            # The numbers of `widened` are -1.0 and 5.5. Under one name, each is read by its name. By place, where the
            # names on the left have a shape from elsewhere, `left` is the first and `right` the second, as in Julia.
            (:widen_under_a_name!, (; scale=6.5), (;)), (:widen_started!, (; scale=6.5), (;)),
            (:widen_shaped_below!, (; scale=6.5, low=-5.5, high=10.0), (;)),
            (:given_gap!, (; scale=5.0), (; bindings)), (:given_moved!, (; scale=14.0), (; bindings)))
        before = ReactiveKernelMethods._LAYOUTS_ASKED_AGAIN[]
        s = build(name, keys(expected); kw...)
        asked_again[name] = ReactiveKernelMethods._LAYOUTS_ASKED_AGAIN[] - before
        @test values(run!(s)) == values(expected)
        @test values(transition!(prepare_julia(s))) == values(expected)
    end
    # Which way each of the two by-place builds takes, by the equations that it asks a second time for the shape of
    # their result. `widen_started!` asks none: both names have their shape in the first pass, so nothing is asked
    # of the named result. `widen_shaped_below!` asks two: the by-place line, whose answer under names is kept aside
    # and passed by, and the line of `kept`, which then gives the names their shape.
    @test asked_again[:widen_started!] == 0
    @test asked_again[:widen_shaped_below!] == 2
    # By place, a name on the left without a shape stops the build. The stop names those that have none, as the text
    # has them, and the way out that writes no field of the state.
    way_out = "has its values under the names low, high, and names on the left with a comma between them take values by " *
        "their place. Keep the values under one name and read each by its name, as in `r = f(x)` and `r.low`. " *
        "`(; low, high) = f(x)` takes them by name too, and where the state has a field of one of these names, it " *
        "writes that field"
    # Each by-place line of an update is asked: in `widen_twice!` the stop is of the first line, whose names have no
    # shape, though the names of the last one have theirs. By the source of `b749824` only the last such line was
    # held to it, and this text met the refusal of a name without a shape, which names no way out.
    @testset "$name" for (name, lacking) in ((:widen_by_place!, "left, right"), (:widen_one_started!, "right"),
            (:widen_dropped!, "left, _"), (:widen_twice!, "left, right"))
        @test_throws "cannot infer sampler layout for $lacking: the right side of `" build(name, (:scale,))
        @test_throws way_out build(name, (:scale,))
    end
    # The same line in a method without `!`, which the update calls. The names on the left are the method's own, and
    # the stop shows them as the text has them, with the left side of the line and no name that the build made, as
    # `#spread_3_left` is.
    @testset "$name" for (name, lacking) in ((:by_place!, "left, right"), (:dropped!, "left, _"))
        stopped = try
            compile_state_transition(UpdateSyntax.record_calls_own, name, (; low=1.0, high=3.5, scale=2.0); outputs=(:scale,))
            "a method was built"
        catch err
            err isa ArgumentError ? err.msg : rethrow()
        end
        @test startswith(stopped, "cannot infer sampler layout for $lacking: the right side of `$lacking = ")
        # The state has `low` and `high`, and a method without `!` that assigns one of them is refused where the
        # state is defined. So the words name the one form that is built here; `entry_forms_own` builds
        # `(; low, high) = f(x)` in a state without these names.
        @test endswith(stopped, "Keep the values under one name and read each by its name, as in `r = f(x)` and `r.low`")
        @test !occursin('#', stopped)
    end
    # The form that the stop names there is built in the same state: the numbers of `widened` are -1.0 and 5.5.
    under_a_name = compile_state_transition(UpdateSyntax.record_calls_own, :under_a_name!, (; low=1.0, high=3.5, scale=2.0);
        outputs=(:scale,))
    @test values(run!(under_a_name)) == (6.5,)
    @test values(transition!(prepare_julia(under_a_name))) == (6.5,)
    # A result with an integer and a real number, by name in another order: 2 * 2.25 and 3 + 1.
    mixed = compile_state_transition(UpdateSyntax.record_mixed, :tally!, (; low=1.0, high=3.5, scale=2.0, steps=1);
        outputs=(:scale, :steps))
    for out in (run!(mixed), transition!(prepare_julia(mixed)))
        @test values(out) == (4.5, 4)
        @test out.scale isa AbstractFloat && out.steps isa Integer
    end
    # The build knows the shape of numbers that a function returns under names, and not of one number that it
    # makes of a named tuple. The copy `scale = width` gives `width` the shape of `scale`. Elsewhere an example gives it.
    equation(name, state=UpdateSyntax.record_equation; kw...) =
        compile_state_transition(state, name, (; low=1.0, high=3.5, scale=2.0); outputs=(:scale,), kw...)
    @test_throws "the build knows no shape for the result of `width = gap_of(" equation(:take_more!)
    for (s, expected) in ((equation(:take!), 5.0), (equation(:take!, UpdateSyntax.record_equation_plain), 5.0),
            (equation(:take_more!; hints=(; width=0.0)), 6.0))
        @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == expected
    end
    # Fields named like no quantity of the state: 2.0 * (3.5 - 1.0), in an update and in an equation. The equation
    # of `width` is set up for `gap!` too, which has no line with `width`: there an example gives it its shape, as
    # for `take_more!`. In `take!` the copy `s = width` does.
    @testset "fields named like no quantity: $name" for (name, hints) in ((:gap!, (; width=0.0)), (:take!, (;)))
        s = compile_state_transition(UpdateSyntax.record_other_names, name, (; a=1.0, b=3.5, s=2.0); outputs=(:s,), hints)
        @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == 5.0
    end
    # The forms that the refusal of `a, = ...` names (`entry_forms`): 2 * 2.0 beside a dropped result, the quotient
    # of 7 by 2 beside a dropped remainder, and the first entry of `v .+ 2.0` under a name of its own, as a part of
    # the results of a method and as what a line computes.
    @testset "the forms in place of one name with a comma: $name" for (name, expected) in (
            (:of_a_call!, (; scale=4.0)), (:of_a_tuple!, (; half=3)), (:of_a_part!, (; scale=4.0, lead=3.0)),
            (:of_an_array!, (; lead=3.0)))
        s = compile_state_transition(UpdateSyntax.entry_forms, name, (; k=7, half=0, scale=2.0, v=[1.0, 2.0], lead=0.0);
            outputs=keys(expected))
        @test values(run!(s)) == values(expected)
        @test values(transition!(prepare_julia(s))) == values(expected)
    end
    # The same forms in methods without `!` (`entry_forms_own`): the refusal is met there too, and the names are the
    # method's own. With them the two forms of the stop of values taken by their place: `widened` gives 2.0 - 1.0
    # under `low` and 2.0 + 1.0 under `high`, read by a name and taken by name.
    @testset "the forms in place of one name with a comma, in a method without `!`: $name" for (name, expected) in (
            (:of_a_call!, (; scale=4.0)), (:of_a_tuple!, (; half=3)), (:of_a_part!, (; lead=3.0)),
            (:of_an_array!, (; lead=3.0)), (:of_named!, (; lead=1.0)), (:by_name!, (; lead=2.0)))
        s = compile_state_transition(UpdateSyntax.entry_forms_own, name, (; k=7, half=0, scale=2.0, v=[1.0, 2.0], lead=0.0);
            outputs=keys(expected))
        @test values(run!(s)) == values(expected)
        @test values(transition!(prepare_julia(s))) == values(expected)
    end
    @test isempty(intersect(UpdateSyntax.record_other_names.fields, (:low, :high)))
    # A named tuple of names is an equation of a state: the names under one name. 0.1.96 refused it ("a state cannot
    # declare a named tuple as an equation").
    for state in (UpdateSyntax.named_ends, UpdateSyntax.named_ends_plain)
        s = compile_state_transition(state, :go!, (; low=1.0, high=3.5); outputs=(:low,))
        @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == 3.5
    end
    # An entry with a dot is a name too, as the refusal below shows it: `leaf.doubled` is the phase point's `value`,
    # twice 1.5, and `leaf.x` is `x`.
    let s = compile_state_transition(UpdateSyntax.measured_leaf, :look!, (; x=1.5); outputs=(:seen,))
        @test only(values(run!(s))) == only(values(transition!(prepare_julia(s)))) == 4.5
    end
    # What is no equation of a state: a named tuple with an entry that is no name.
    refused(text, definition) = @test_throws text macroexpand(UpdateSyntax, definition)
    # The default of a state's input has words of its own.
    refused("`ends = (low = 1.0, high = 2.0)` in the signature of a state: the default of an input cannot be a named " *
        "tuple. Leave the default out and give `ends` its value where the method is built, or declare the fields as " *
        "inputs with defaults of their own", :(@kernel holder(x; ends=(low=1.0, high=2.0)) = begin
            go!() = begin
                x = ends.high
            end
        end))
    for ends in (:((; low, high=high + 1.0)), :((low=low, high=high + 1.0)))
        refused("the record `ends` in a state's equations names quantities, as in `(; position = z.position, error)`; " *
            "give `high + 1.0` a name of its own first", :(@kernel holder(low, high) = begin
                ends = $ends
                go!() = begin
                    low = ends.high
                end
            end))
    end
    # Nor one that is given to something other than one name. The refusal shows the statement as its author wrote it,
    # with the `;` or without. In an arm of a choice that the build may know, each arm is an equation of its own: the
    # refusal shows the arm and the statement.
    for (both, written) in (:((; low, high)) => "`ends.both = (; low, high)`",
            :((low=low, high=high)) => "`ends.both = (low = low, high = high)`",
            :(wide ? (; low, high) : other) => "The arm `(; low, high)` of `ends.both = wide ? (; low, high) : other`",
            :(wide ? (low=low, high=high) : other) =>
                "The arm `(low = low, high = high)` of `ends.both = wide ? (low = low, high = high) : other`")
        refused(written * ": among a state's equations a named tuple of names is given to one name, as in " *
            "`ends = (; low, high)`, and not to `ends.both`", :(@kernel holder(low, high, other, wide) = begin
                ends.both = $both
                go!() = begin
                    low = high
                end
            end))
    end
    refused("only a name takes `nothing` among the equations of a state, as in `part = nothing`", :(@kernel holder(r) = begin
            r.weight = nothing
            go!() = begin
                r.weight = 1.0
            end
        end))
    # `(r=2.0, b=3.0)` is a named tuple and assigns neither `r` nor `b`: the state has no field `b`. It has no `total`
    # either, which is the own name of `scaled`, a method without `!`. In 0.1.96 `total` was the state's one field.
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
        @test state.fields == ()
    end
    # Wherever it stands, it gives the code that it gives with the `;`. The code also quotes the author's text for the words
    # of a refusal, as it was written, and that is left out here.
    unquoted(x) = x isa String || x isa QuoteNode && x.value isa Expr ? "" :
        x isa Expr ? Expr(x.head, map(unquoted, x.args)...) : x
    code(line) = replace(string(unquoted(Base.remove_linenums!(macroexpand(UpdateSyntax, :(@kernel named_elsewhere(y, r) = begin
        go!() = begin
            $line
        end
    end); recursive=false)))), r"#\d+" => "")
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
    # What the rewrite changed is kept for the words of a refusal: every part that holds a rewritten named tuple,
    # with the same part as it was written. A part that it left alone has no entry.
    given = :(begin
        y = f((low=a, high=b), s)
        z = g((; low=a, high=b))
        w = (h((r=1,)), 2)
    end)
    def = ReactiveKernelMethods._kr_semicolons(given)
    table = ReactiveKernelMethods._kr_written!(Dict{Any,Any}(), given, def)
    @test table[:(y = f((; low=a, high=b), s))] == :(y = f((low=a, high=b), s))
    @test table[:(f((; low=a, high=b), s))] == :(f((low=a, high=b), s))
    @test table[:((; low=a, high=b))] == :((low=a, high=b))
    @test table[:(w = (h((; r=1)), 2))] == :(w = (h((r=1,)), 2))
    @test !haskey(table, :(z = g((; low=a, high=b)))) && length(table) == 8
    # The text of a call that comes from ReactiveKernels' record of a kernel passes the rewrite before its names are
    # looked up. A field named like an argument of the kernel, like a value that the kernel captured or like a name of
    # the module stays the name of a field, as with the `;`.
    recorded(text) = ReactiveKernelMethods._field_call_text(text, (:low, :s), Dict{Symbol,Any}(:high => 2.0), UpdateSyntax)
    with, without = recorded(:(told((; low=low, high=s, gap_of=1.0), s))), recorded(:(told((low=low, high=s, gap_of=1.0), s)))
    @test with == without
    @test [field.args[1] for field in without.args[2].args[1].args] == [:low, :high, :gap_of]
end

@testset "an argument that an update assigns and does not read again is refused where the method is built" begin
    build(name) = compile_state_transition(UpdateSyntax.told, name, (; a=1.0, xs=[1.0, 2.0]); outputs=(:a,))
    # An assignment to the name of an argument changes the update's copy of what it was told. The first line
    # says the update, the name and the statement, and the place stands below it.
    @testset "$name" for (name, update, argument, statement) in ((:loses!, "lose!", "x", "x = x + 1"),
            (:totals!, "total!", "total", "total += terms[i]"), (:in_other_arm!, "other_arm!", "x", "x = 2x"),
            (:in_nested!, "nested!", "x", "(one, (x, two)) = (a, (xs, a))"),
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
    # A function of the author's own named `next` is a function as any other: a sum that a loop makes with it is lost too.
    @testset "$name" for (name, update, index) in ((:gathers!, "gather!", "i"), (:gathers_while!, "gather_while!", "k"),
            (:gathers_here!, "gather_here!", "i"))
        @test_throws "`$update` assigns `total`, the name of one of its arguments, in `total = next(total, terms[$index])`, and " *
            "nothing else in it reads `total` after that" compile_state_transition(UpdateSyntaxNext.told, name,
            (; a=1.0, xs=[1.0, 2.0]); outputs=(:a,))
    end
    # Where a routine stands in place of another, `next` is the routine it replaces. That one may keep what it is told,
    # so what the next round hands it is not lost.
    rounds = :(for i in 1:2
        total = next(z, total)
    end)
    unread(layered) = first(ReactiveKernelMethods._kr_unread(:go!, [:z, :total], rounds, @__MODULE__, LineNumberNode(1), layered))
    @test first(unread(false)) === :total
    @test isnothing(unread(true))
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
    # The build knows no type for this one, so it names none of the text's named tuples.
    @test_throws "`raises_one_of_many!` calls `raise!` with `$(shown("ntuple(i -> p, 2)[1]"))`, and `raise!` writes what it is " *
        "told there. The value of" build(:raises_one_of_many!)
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
    unnamed_draw(name) = compile_state_transition(UpdateSyntax.draws_from_unnamed, name, (; rng=random_stream(7), seed=3, t=2,
        x=0.0); outputs=(:rng, :x))
    @test_throws unnamed("from_what_is_lent!", "draw!", "lent(rng)", "rng") unnamed_draw(:from_what_is_lent!)
    # The new named tuple is the update's own, but the part of it that is written is the text's.
    w, rng = (; inner=q), random_stream(7)
    in_a_part(name) = compile_state_transition(UpdateSyntax.told_a_part, name, (; p, w, rng, x=0.5); outputs=(:p, :w, :rng, :x),
        bindings=(; wrapped=v -> (; inner=v), held=v -> (; stream=v)), hints=(; wrapped=(; inner=p), held=(; stream=rng)))
    @testset "$name" for (name, update, part, field, place) in (
            (:raises_in_what_is_returned!, "raise_inner!", "wrapped(p)", "inner", "p"),
            (:raises_in_what_is_written!, "raise_inner!", "(; inner=p)", "inner", "p"),
            (:raises_in_one_without_a_semicolon!, "raise_inner!", "(inner=p, by=x)", "inner", "p"),
            (:raises_in_what_a_method_returns!, "raise_inner!", "enclosed(p)", "inner", "p"),
            (:raises_a_field!, "raise_inner!", "(; inner=w.inner)", "inner", "w.inner"),
            (:copies_into_a_part!, "copy_inner!", "(; inner=p)", "inner", "p"),
            (:raises_before_a_splat!, "raise_inner!", "(; inner=(; first=x, second=x), w...)", "inner", "w.inner"),
            (:raises_a_field_before_a_splat!, "raise_inner!", "(; inner=p, w...)", "inner", "w.inner"),
            (:raises_beside_a_copy!, "raise_inner!", "isnothing(x) ? (; inner=copy(p)) : (; inner=w.inner)", "inner", "w.inner"),
            (:renews_the_field!, "renew_inner!", "(; inner=p)", "inner", "p"),
            (:draws_from_what_is_held!, "draw_held!", "held(rng)", "stream", "rng"))
        given = shown(part)
        @test_throws "`$name` calls `$update` with `$given`, and `$update` writes a field of `($given).$field`, which can be " *
            "`$place`. The value of `$given` has no name, so nothing reads the write after the call. Give the value a name " *
            "first, as in `r = $given`, and call `$update` with `r`; or, if `$update` alone needs the new value, give that a " *
            "name of its own there." in_a_part(name)
    end
    @testset "$name" for (name, expected) in (
            (:raises_in_its_own!, (p, (; inner=(; first=q.first + 2.0, q.second)), rng, q.first + 2.0)),
            (:raises_in_a_copy!, (p, w, rng, p.first + 2.0)), (:raises_in_a_new_one!, (p, w, rng, p.first + 2.0)),
            (:raises_in_what_a_method_makes!, (p, w, rng, p.first + 3.0)), (:raises_behind_a_splat!, (p, w, rng, 2.5)),
            (:raises_in_one_of_two_copies!, (p, w, rng, q.first + 2.0)),
            (:sets_the_field!, (p, w, rng, 1.5)), (:reads_the_part!, (p, w, rng, p.first + p.second)),
            (:renews_under_a_name!, (p, w, rng, 3.0)), (:renews_beside_a_call!, (p, w, rng, 3.0)))
        s = in_a_part(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
    @testset "a draw from a stream that the call makes of two numbers" begin
        s = unnamed_draw(:from_a_new_one!)
        expected = (random_stream(7), ReactiveKernels.random_uniform(random_stream(3, 2, 0).key, 0))
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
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
    # A free update has every name that it assigns to itself, so the same line would leave the caller's as it is. It is
    # refused in the same words where the build holds what the update was told as a record (`told_records`) and where it
    # holds it as one value (`told_copy`).
    @testset "a free update does not assign the name of an argument that was told a named tuple, held as $held" for (held, refused) in
            (("a record", () -> build(:names_another!)),
                ("one value", () -> compile_state_transition(UpdateSyntax.told_copy, :names_another!, (; p, q, out=0.0);
                    outputs=(:out, :p))))
        @test_throws "`to = ...` in `name_another!` gives another value to `to`, an argument that was told a named tuple or " *
            "a stream. A free update has every name that it assigns to itself, so the caller's value would stay as it is. " *
            "Write `copy!(to, ...)` to give it the fields of another value, assign the fields that change, as in " *
            "`to.field = value`, or give the new value a name of its own" refused()
    end
    # The same for a state that another state holds, which the words call a state. `copy!` is what `t = other` means
    # there, and the words name it first.
    @test_throws "`t = ...` in `name_state!` gives another value to `t`, an argument that was told a state that another " *
        "state holds. A free update has every name that it assigns to itself, so the caller's state would stay as it is. " *
        "Write `copy!(t, ...)` to give it the fields of another value" compile_state_transition(
            UpdateSyntax.names_state, :go!, (; a=1.0, b=2.0); outputs=(:a,), constants=(; fast=true))
end

@testset "a method without `!` does not assign the name of an argument that holds a stream, and does not write into it" begin
    drawn(at) = ReactiveKernels.random_uniform(Int64(3), Int64(at))
    rng = random_stream(3, 2)
    one_value(name) = compile_state_transition(UpdateSyntax.given_stream, name, (; y=4.0, v=[1.0, 2.0], rng); outputs=(:y, :v))
    record(name) = compile_state_transition(UpdateSyntax.given_record, name, (; y=4.0, rng); outputs=(:y,))
    # The words are the same however the build holds the stream. Built, `r = ...` would either move the caller's stream,
    # which a method without `!` does not do, or leave it where it was without a word.
    @testset "$name, held as $held" for (held, build) in (("one value", one_value), ("a record", record)),
            (name, method) in ((:restart!, "restarted"), (:replace!, "replaced"), (:late!, "late"), (:default!, "defaulted"))
        @test_throws "`r = ...` in `$method` gives another value to the name of an argument that holds a named tuple or a " *
            "stream. Give the new value a name of its own, as in `mine = (; r..., field=value)`" build(name)
    end
    # A write into the stream, by a field, by `.=` and by `copy!`. Built, it would either change the caller's stream,
    # which a method without `!` does not do, or change a copy without a word.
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
    refusal(who, line, part, places; is="can be", copied="copy") = string(who, " writes into ", join(("`$p`" for p in places),
        " or "), " in `", shown(line), "`, where `", shown(part), "` ", is, " ", length(places) == 1 ?
        "`$(only(places))` itself" : "one of them itself", ". A value is computed once and shared, so what reads `",
        first(places), "` could find it as it was before the write or after it. Write into a copy, `", copied, "(",
        shown(part), ")`, and assign `", first(places), "` its new value where it has to change.")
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
            (:by_two_calls!, "lent(v)", "`x`", "`x` itself"),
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
    # The build computes no function from a value, and says so before it asks what the line writes.
    @testset "no function from a value: $name" for (name, call) in (
            (:by_what_is_called!, "(v -> copy)(sort!(lent(x)))(y)"), (:by_a_constant!, "Returns(x)(1)"))
        state, update, inputs = handed(name)
        @test_throws "the function that `$(ReactiveKernelMethods._statement_said(Meta.parse(call)))` calls is computed from " *
            "`x`, a value of the method here." compile_state_transition(state, update, inputs; outputs=(:y, :t),
                bindings=(; doubled_if_three), fixed...)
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
    # A right side gives `r` a value by an assignment and reads a field of it, and the state has an `r` with such a field. The
    # build would read that one.
    r = (; b=[9.0, 9.0, 9.0])
    @testset "refused with a field of a name of its own: $line" for line in (
            :(t = sum(map(v -> (r = (; a=2 .* v, b=v); sum(r.b)), (x, x)))),
            :(t = sum(map(v -> (r = (; b=y); sum(sort!(r.b))), (x, x)))))
        for said in (refused_alone(line; r), refused_alone(line))
            @test startswith(said, "`go!` reads `r.b` in `") && occursin("`, which gives `r` a value itself\n", said)
        end
    end
    # These read a name that a function, a loop or a `let` binds, and the state's `r` outside of the function that has one of
    # its own.
    @testset "built with a name of its own: $line" for line in (:(t = sum(map(r -> sum(r.b), ((; b=x), (; b=2 .* x))))),
            :(t = sum(sum(r.b) for r in ((; b=x), (; b=2 .* x)))), :(t = sum(map(v -> (r = 2 .* v; sum(r)), (x, x))) + sum(r.b)),
            :(t = let r = r.b; sum(r) end), :(t = let r = (; b=y); sum(r.b) end), :(y .= let r = (; b=x); 2 .* r.b end),
            :(t = let u = 0.0; for r in ((; b=x), (; b=y)); u += sum(r.b); end; u end),
            :(t = sum(map(function (r) sum(r.b) end, ((; b=x), (; b=y))))), :(t = sum(map(v -> let r = (; b=v); sum(r.b) end, (x, x)))))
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
    # A `copy` of a list of arrays has the same arrays, and it is into these that the function writes.
    @testset "copied with its arrays: $line" for line in ("y = map(sort!, [f][1])[1]", "y = map(v -> sort!(v), [f][1])[1]",
            "y = sort!.([f][1])[1]", "t = sum(v -> sum(sort!(v)), [f][1])", "t = sum(sum(sort!(v)) for v in [f][1])",
            "y = sort!([f][1][1])", "y = sort!(first([f][1]))", "y = begin; [f][1][1] .= 0.0; 2 .* x; end",
            "y = begin; [f][1][1] .+= 1.0; 2 .* x; end", "y = begin; getindex([f][1], 1) .= 0.0; 2 .* x; end",
            # Whether the index is a number, and so names one entry, the text does not say.
            "y = begin; [f][1][maximum(at)] .= 0.0; 2 .* x; end",
            # Here `f` is a named tuple. Julia has no `copy` of one.
            "y = begin; [f][1].low .= 0.0; 2 .* x; end")
        said = in_update(Expr(:block, startswith(line, "y = begin; [f][1].low") ? :(f = (; low=x, high=w)) : :(f = [x, w]),
            Meta.parse(line)))
        @test startswith(said, "`go!` writes into `f` in `")
        @test occursin("where `$(shown("[f][1]"))` can be or hold `f` itself. ", said)
        @test occursin("Write into a copy, `deepcopy($(shown("[f][1]")))`, and assign `f`", said)
    end
    # Here the line writes into the array itself.
    @testset "copied: $line" for (line, name) in (("y = begin; [x][1][1] = 0.0; 2 .* x; end", "x"),
            ("y = begin; [x][1][1:2] .= 0.0; 2 .* x; end", "x"), ("y = begin; [x][1][1] += 1.0; 2 .* x; end", "x"),
            ("y = begin; [A][1][1, :] .= 0.0; 2 .* x; end", "A"), ("y = begin; [A][1][1:2, 1] .= 0.0; 2 .* x; end", "A"))
        said = in_update(Meta.parse(line))
        @test occursin("where `$(shown("[$name][1]"))` can be `$name` itself. ", said)
        @test occursin("Write into a copy, `copy($(shown("[$name][1]")))`, and assign `$name`", said)
    end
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
            (:part_before_a_draw!, "y = mul!(parts[place.at], A, randn(rng, length(y)))", A * normals))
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
    # Another refusal of such a line shows it as its author wrote it too.
    picked(name) = compile_state_transition(S.picks_a_part, name, (; y=zeros(3), A, rng=random_stream(7), parts=x,
        place=(; at=order)); outputs=(:y,))
    @test_throws "`part_in_an_unknown_call!` calls `defined_nowhere` in " *
        "`y = defined_nowhere(mul!(parts[place.at], A, randn(rng, length(y))))`, and nothing in its reach defines " *
        "`defined_nowhere`" picked(:part_in_an_unknown_call!)
    @test_throws "the function that `$(ReactiveKernelMethods._statement_said(Meta.parse(
        "(v -> v .* parts[1])(sort!(randn(rng, length(y))))")))` calls is computed from `parts`" picked(:draw_in_a_computed_call!)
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
            (:(foldl((u, v) -> (u .+= v; u), map((copy(x), total_of(w) .* x)) do v; vec(v) end)), 1, 1),
            (:(lmul!((total_of(w), copy(x))...)), 0, 1))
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
    # The second draw is the one after the first, and the stream comes back at 4. With a stream that came back at 2, a
    # caller that carries it from step to step would draw the same numbers again.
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
