# Ordinary Julia in updates, and records in states. Every case states its
# expected value, and runs on the interpreter, as native Julia and under JAX.
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernels

module UpdateSyntax
using ReactiveKernelMethods: @kernel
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
# the Julia function's value.
@traceable doubled!(x) = 2 * x
@kernel scaled!(z; scale) = begin
    z.q = scale .* z.q
    return doubled!(scale)
end
@kernel scaled_both!(z; scale) = begin
    twice = scaled!(z; scale)
    z.p = twice .* z.p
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
# return 1.
@traceable total_with(v, c) = sum(v) + c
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
    numbers=(:(x = total_first(both_numbers(r), nudge!(r))), 4.0),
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
    do_block=(:(x = total_with(given_to(w) do a
        a
    end, poke!())), "given_to((a->a), w)", "w", "poke!"),
    arm=(:(x = total_with(isnothing(part) ? handed_back(w) : 2 .* part, poke!())), "handed_back(w)", "w", "poke!"),
    # A function that the text writes out or gives a name can hand on what it reads itself, and a tuple with a name what is in it.
    function_in_place=(:(x = count_with((i -> r)(1), nudge!(r))), "((i->r))(1)", "r", "nudge!"),
    function_with_a_name=(:(x = count_with(let pick(i) = r; pick(1) end, nudge!(r))),
        "let pick(i) = begin r end pick(1) end", "r", "nudge!"),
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
    # The update of `copies!`, told two records.
    copies_a_record!() = begin
        point = (; first=a, second=2a)
        other = (; first=3a, second=4a)
        onto!(point, other)
        a = point.first + point.second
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
            (:without_shape_of_a_record, 3.0), (:refused_update, 4.0), (:refused_function_new_record, 3.0),
            (:without_shape_new_array, 7.0), (:without_shape_number, 2.5), (:without_shape_do_block, 8.0),
            (:without_shape_function_in_place, 3.0), (:without_shape_function_with_a_name, 3.0),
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
            ("computed_beside_a_step", () -> computed_mean(:step_leaves_it!; state=S.hands_computed), (3.0, (; mu=2.0, n=1.0))),
            # The same without an example of `stats`. The build has one from what `moments_of` returns, so the write of the
            # update is the state's: 3 times 6.
            ("computed_and_written_beside_a_step", () -> owned(S.hands_computed, :scaled!, (; x=3.0, out=0.0), (:stats,)),
                ((; mu=18.0, n=3.0),)),
            # A field that a copy leaves out, and that the method does not read as it was left. `b.total` is copied.
            ("left_out_not_read", () -> left_out(:returned!), (7.0,)),
            ("left_out_given_again", () -> left_out(:given_again!), (20.0,)),
            ("left_out_before", () -> left_out(:before!), (2.0,)),
            ("left_out_nowhere", () -> left_out(:first_values!), (4.0,)),
            # A field of a value that is no named tuple is written, and the whole is not read after that: as in 0.1.95.
            ("factor_told", () -> factor(:told!), (3 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_beside_a_step", () -> factor(:beside_a_step!), (3 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_read_before", () -> factor(:read_before!), (logdet(Symmetric(spd)),)),
            ("factor_by_field", () -> factor(:by_field!), (2 * sum(diag(cholesky(Symmetric(spd)).U)),)),
            ("factor_by_other_field", () -> factor(:by_other_field!), (1.0,)),
            ("told_same_fields", () -> clears(:same!), (0.0, (; mu=1.0, n=3))),
            # The caller's named tuple takes the whole value. In 0.1.95 `stats` stayed as it was.
            ("told_and_assigned", () -> clears(:settled!), (2.0, (; mu=2.0, n=3))),
            # The phase point moves with it. In 0.1.95 a copy of it did, and `out` was 35.0.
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
            # What a function returned in the call itself, which nobody else holds. `clear!` is refused by the rule for an
            # argument that was told as a value and that nothing reads, in that rule's words. `widen!` reads its `r` and
            # is built. No refusal is wanted there, so no fields are named: nothing of a caller's is lost.
            (:fewer_of_result!, "clear!", "(:mu,)", "`clear!` assigns `r`, the name of one of its arguments, in " *
                "`r = (; mu = 0.0)`, and nothing else in it reads `r` after that"),
            (:more_of_result!, "widen!", nothing, (7.0, (; mu=1.0, n=3))))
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

# A dotted call with a keyword written with a comma and nothing after a `;`. For Julia `f.(x, by=n)` is `f.(x; by=n)`.
# ReactiveKernels, 0.2.330 too, writes the first as a call of a function of its own that takes no keywords. So 0.1.96
# defined and built such a text, and its run stopped at a `MethodError` that named nothing of the text. It is refused
# where the text is defined. The words name the function and its keywords, and the same call with a `;`, which the
# next testset builds.
@testset "a dotted call with a keyword written with a comma is refused where the text is defined" begin
    words(keywords, advised) = "the dotted call `shifted.(...)` is given $keywords without a `;`, which the text of a kernel " *
        "cannot do; write its keywords after a `;`, as in `shifted.(...; $advised)`, which is the same call in Julia"
    one, two = words("the keyword `scale`", "scale=..."), words("the keywords `by` and `scale`", "by=..., scale=...")
    @testset "$name" for (name, said, parts) in (
            ("alone on the right side", one, (:(go!() = (v = shifted.(v, scale=2.0))),)),
            ("beside a step", two, (:(go!() = (x = shifted.(by=n, tick!(), scale=1.0))),)),
            ("with a name that the pass made for the keyword", two, (:(go!() = (x = shifted.(1.0, by=n, scale=tick!()))),)),
            ("inside a larger expression", one, (:(go!() = (x = 1 + sum(shifted.(v, scale=n)))),)),
            ("inside an anonymous function", one, (:(go!() = (x = sum(map(a -> sum(shifted.(a, scale=2.0)), v)))),)),
            ("inside a dotted call without a keyword", one, (:(go!() = (v = exp.(shifted.(v, scale=2.0)))),)),
            ("in a condition", one, (:(go!() = begin
                if sum(shifted.(v, scale=n)) > 0
                    x = 1.0
                end
            end),)),
            ("in the argument of an update", one, (:(take!(a) = (x = a)), :(go!() = take!(shifted.(n, scale=2.0))))),
            ("in the default of an argument", one, (:(go!(a = shifted.(n, scale=2.0)) = (x = a)),)),
            ("under `@.`", one, (:(go!() = begin
                @. v = shifted(v, scale=2.0)
            end),)),
            ("in an equation of the state", one, (:(total = sum(shifted.(v, scale=2.0))), :(go!() = (x = total)))))
        @test_throws said macroexpand(UpdateSyntax, :(@kernel dotted_comma(n, v, x) = begin
            tick!() = begin
                n += 1
                return 2n
            end
            $(parts...)
        end))
    end
    @testset "in a free update" begin
        @test_throws one macroexpand(UpdateSyntax, :(@kernel dotted_comma!(z) = begin
            z.x = shifted.(z.x, scale=2.0)
        end))
    end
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
        @test first(julia_within(parts), 2) == expected
        @test run_within(parts) == (expected, expected)
    end
    @testset "$statement" for (statement, expected, said) in ASSIGNED_IN_LET
        @test first(julia_within((:(go!() = $statement),)), 2) == expected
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
        @test first(julia_within(parts(statement)), 2) == expected
        @test refused_within(parts(statement)) == said
    end
    @testset "$name" for (name, expected, statement) in STEP_BUILT
        @test first(julia_within(parts(statement)), 2) == expected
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

# The form that the refusal advises, for two of the refused texts: each has the value that Julia gives for the text
# as it was refused. And the texts beside the refused ones, which are built as before: a keyword written with a comma
# in a call without a dot, and one in a dotted call that stands inside a dotted call with something after its `;`,
# which ReactiveKernels leaves to Julia with all that stands in it.
@testset "`$call` has Julia's value" for (call, refused, expected) in (
        (:(shifted.(tick!(); by=n, scale=1.0)), :(shifted.(by=n, tick!(), scale=1.0)), 12.0),
        (:(shifted.(1.0; by=n, scale=tick!())), :(shifted.(1.0, by=n, scale=tick!())), 11.0),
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
    @test julia(call) == expected
    isnothing(refused) || @test julia(refused) == expected
    state = Core.eval(UpdateSyntax, :(@kernel dotted_semicolon(n, v, x) = begin
        $(text(call).args...)
    end))
    s = Base.invokelatest(compile_state_transition, state, :read_it!, (; n=3.0, v=[1.0, 2.0], x=0.0); outputs=(:x,))
    @test only(values(Base.invokelatest(run!, s))) == expected
    @test only(values(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s)))) == expected
end

# A function of `bindings` is called by an equation of its own, so its call is taken out of the dotted call with the
# `;`, and the dotted call in its argument is no longer one that ReactiveKernels leaves to Julia. That `given` is such
# a function is known where the method is built, so the text is refused there. With the `;` it is built.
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
    @test_throws "the dotted call `shifted.(...)` is given the keyword `scale` without a `;`" built(:with_comma!)
    @test only(values(Base.invokelatest(run!, built(:with_semicolon!)))) == 18.0
end

# What the syntax pass writes for a call of a Julia function that has a keyword written with a comma, without the
# build. The build takes the calls without a dot and the dotted one with a keyword on each side of the `;`. A dotted
# call without a `;` is refused behind the pass, so its order is held here alone, for the day that it is built. The
# statements that the pass writes are plain Julia but for the call of a method, which is written out as a call here,
# and they run as the body of a Julia function. `tick!` adds one to `n`, which is 3, and returns twice the new value,
# and `shifted(x; scale, by)` is `scale * x + by`. Each value is that of the text as written in plain Julia, 1.10.12
# to 1.14.0-beta2.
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
            (:marks_free!, "mark_free!", "v", "v[1] = 10by", "s.v[...] = ..."))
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
            (:copies_a_record!, (7.0, [1.0, 2.0])))
        s = build(name)
        @test Tuple(values(run!(s))) == expected
        @test Tuple(values(transition!(prepare_julia(s)))) == expected
    end
end
