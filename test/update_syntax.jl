# Ordinary Julia in updates, and records in states. Every case states its
# expected value, and runs on the interpreter, as native Julia and under JAX.
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernels

module UpdateSyntax
using ReactiveKernelMethods: @kernel, shifted_sums, diagonal_scale, position_scale, _joined_state
using ReactiveKernels: @traceable
using LinearAlgebra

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
@kernel counted(x, last; rounds) = begin
    count = counting(x; rounds, observe! = see!)
    see!(index) = begin
        last = 10 * index
    end
    run!() = begin
        go!(count)
        mean = count.sum / count.n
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

# ---- calls with keywords, and anonymous functions ------------------------
@traceable shifted(x; scale, by=0.0) = scale * x + by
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
end

# ---- operators that end in an exclamation mark ----------------------------
@kernel negated(flags, done) = begin
    turn!() = begin
        flags = .!flags
        done = !done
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
    tallies = (; count=1.0, amount=4.0, whole_n=1.0, whole_total=2.0)
    walked = (; x=0.0, n=0, total=0.0, seen=0, last=7, step=1.5, limit=2.0, choosy_kept_n=0.0, choosy_kept_total=0.0)
    span = (; x=[1.0, 2.0], v=[0.5, -1.0], path_grown=0)
    updated = (; n=3.0, mu=1.0 + 2.0 / 3.0, var=0.5 + (4.0 - 0.5) / 3.0)
    xs = [0.5, -1.25, 2.0, 0.125, 3.0, -0.75, 1.5, 0.25]
    bank = (; a=0.75, x=xs, v=q, depth=3, heights=4)
    draws = (; position=[1.0 10.0; 2.0 20.0; 3.0 30.0], weight=[1.0, 2.0, 3.0])
    rows, columns, x = [1.0 2.0; 3.0 4.0; 5.0 6.0], zeros(2, 4), [10.0, 20.0]
    ring = (; rows, draws=columns, slot=2, x, picked=true, n=4, count=3)
    with_row(i, v) = (r = copy(rows); r[i, :] = v; r)
    with_columns(ks) = (d = copy(columns); foreach(k -> d[:, k] = k .* x, ks); d)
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
        "break_no_round" => (owned(S.flow, :stop!, (; flow..., n=0), (:a,)), (0.0,), 0),
        "break_between" => (owned(S.flow, :stop_between!, flow, (:a,)), (13.0,), 0),
        "break_between_at_once" => (owned(S.flow, :stop_between!, (; flow..., a=4.0), (:a,)), (5.0,), 0),
        "continue_and_break" => (owned(S.flow, :skip_and_stop!, (; flow..., n=9), (:a,)), (6.0,), 0),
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
        "member_record_made" => (owned(S.spanned, :run!, span, (:path_left, :path_right, :width, :path_grown)),
            ((; x=[1.0, 2.0], v=[0.5, -1.0]), (; x=[2.0, 0.0], v=[0.5, -1.0]), [1.0, -2.0], 2), 0),
        "member_record_handed_on" => (owned(S.spanned, :run_handed!, span, (:path_right, :width)),
            ((; x=[1.5, 1.0], v=[0.5, -1.0]), [0.5, -1.0]), 0),
        "member_bank" => (owned(S.holds_bank, :run!, bank, (:root, :held_root_moment)), Tuple(P.tree(xs, q)), 0),
        "member_record_carried" => (owned(S.summarized, :take!, (; x=3.0, stats_a=(; n=1.0, mu=1.0, var=0.5)),
            (:stats_a, :spread, :center)), ((; n=2.0, mu=2.0, var=2.25), 1.5, 2.0), 0),
        "member_joined" => (owned(S.counted, :run!, (; x=1.5, last=0, rounds=3, count_n=0, count_sum=0.0, count_done=0),
            (:count_n, :count_sum, :count_done, :last, :mean)), (3, 4.5, 1, 30, 1.5), 0),
        "joined_alone" => (owned(S.counting, :go!, (; x=1.5, rounds=3, n=0, sum=0.0, done=0), (:n, :sum, :done)),
            (3, 4.5, 1), 0),
        "joined_observed_inside" => (owned(S.counting_seen, :go!, (; x=1.5, rounds=3, n=0, sum=0.0, done=0, last=0),
            (:n, :last)), (3, 3), 0),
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
    # A state held inside a state is expanded before the method is scheduled,
    # so the scheduled program holds its updates as ordinary instructions and
    # one ReactiveKernels kernel runs them.
    @testset "$name as one kernel" for (name, (s, expected, _)) in cases
        startswith(name, "member_") || continue
        kernel = ReactiveKernels.prepare(resolved_kernel(s); want=:result)
        result = kernel((s.inputs[n] for n in s.program.inputs)...)
        @test all(map(isapprox_record, result isa NamedTuple ? values(result) : (result,), expected))
    end
    @test_throws r"start!.*(recursi|calls itself)" compile_state_transition(S.endless, :step!, (; a=1.0); outputs=(:a,))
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
    @testset "rows[$index] is refused" for (update, index) in ((:last!, "end"), (:first!, "begin"), (:every!, ":"))
        @test_throws "rows[$index]: a bank has no `end`, `begin` or `:`" owned(S.banked, update, bank, (:v,))
    end
    @test_throws "writes every entry at once" ReactiveKernelMethods._kr_entry_write(:(rows[:]), :v, :env, LineNumberNode(1), S)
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
    @test_throws "the input x of path is a value, and an update was given for it" owned(
        S.update_for_value, :run!, walking, (:x,))
    @test_throws "no update `nowhere!` is defined here to give to a state" owned(
        S.unknown_observer, :run!, walking, (:x,))
    @test_throws r"advance!.*calls itself" owned(S.observer_recurses, :run!, walking, (:x,))
    @test_throws "the state has no update for its input `keep!`; bind one, as in `bindings=(; keep! = ...)`" owned(
        S.choosy_walk, :advance!, (; walking..., kept_n=0.0, kept_total=0.0), (:x,))
    expanded(text) = macroexpand(S, Meta.parse(text))
    @test_throws "the input `observe!` is an update, which can only default to `nothing`" expanded(
        "@kernel defaulted(x; observe! = see!) = begin\n go!() = begin\n observe!(x)\n end\nend")
    @test_throws "`observe!` is an input of `named_twice` and one of its updates" expanded(
        "@kernel named_twice(x; observe!) = begin\n observe!() = begin\n x += 1\n end\nend")
    @test_throws "the record `mark` in a state's equations names quantities" expanded(
        "@kernel unnamed(x) = begin\n mark = (; twice = 2x)\n go!() = begin\n x += 1\n end\nend")
    @test_throws "`observe!=see!` reads as `observe != see!`; to give the update `observe!`, write `observe! = see!` with spaces" expanded(
        "@kernel unspaced(x, n; step) = begin\n path = walk(x, n; step, observe!=see!)\n run!() = begin\n advance!(path)\n end\nend")
    @test_throws "sums has no value for its input count; pass it, give it a default, or carry it as `sums_count`" owned(
        S.uncounted_sums, :take!, (; x=[1.0], sums_shift=[0.5], sums_total=[0.0], sums_squares=[0.0]), (:sums_total,))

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
            # A loop whose last statement may leave it does its work in the loop itself,
            # also if a value it makes current is read after it.
            for name in ("break", "stale_before_loop")
                @test !occursin("when_more", read(joinpath(dir, "case_$name.py"), String))
            end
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
            (:whole!, "the branch also assigns `rows` as a whole"))
        @test build(update, :rows) isa SamplerTransition
        @test_throws message build(update, :rows; stored_outside=(:rows, :draws))
    end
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
