# The kernels that test/update_syntax.jl and test/resolved_front_end.jl have in common. Each of
# the two includes this file into its own module, so either runs without the other. A kernel of
# which resolved_front_end.jl holds fewer methods stays in both files.
#
# The module that includes this file has `@kernel` of ReactiveKernelMethods, LinearAlgebra and the
# name `ReactiveKernels`.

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
# A function that names its results: an exponential with its slope. The kernels below are given it as `curve`.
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
# The named results of `curve` and of `tangent`, held by equations of the state.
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
# Two results that an equation takes by their place.
@kernel results_by_place(x, rate, y) = begin
    height, incline = curve(x, rate)
    read!() = begin
        y = height + 2 * incline
    end
end
# A kernel of the module with two results, called by name: the value and then the slope.
ReactiveKernels.@kernel pair(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
    return value, slope
end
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
# A kernel that an update calls at every slice of an axis.
@kernel projection(x, w) = begin
    reach = dot(w, x)
    value = reach^2 / 2
    slope = reach .* w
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
