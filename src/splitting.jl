# Symmetric splittings of a step: the schemes are rows of one table, and one
# text walks a row.
#
# A flow dz/dt = (A + B) z with a part A that moves the position (the drift)
# and a part B that moves the momentum or the direction (the kick) is stepped
# by a product of the two flows,
#
#     kick(b[1] h), drift(a[1] h), kick(b[2] h), ..., drift(a[s] h), kick(b[s + 1] h),
#
# with the kicks at both ends. A row holds the weights `kicks = b` and
# `drifts = a` and the `order` p of the scheme: one step of size h is in error
# by O(h^(p + 1)). The weights of each kind sum to 1 and read the same from
# both ends, which makes the step reversible and its order even. A step costs
# one gradient for each drift, `length(drifts)`: the kick that ends a step and
# the kick that begins the next one stand at the same position.
#
# A weight can be negative (a scheme of an order above two has to hold some),
# so a kick and a drift are written for either sign of their step.

"""
    SYMMETRIC_SPLITTINGS

The symmetric splittings of a step into kicks and drifts, a row for each
scheme: `(; kicks, drifts, order)`. A step of size `h` is

    kick(kicks[1] h), drift(drifts[1] h), kick(kicks[2] h), ..., drift(drifts[end] h), kick(kicks[end] h)

and costs `length(drifts)` gradients. `order` is the order of the scheme: the
error of one step is `O(h^(order + 1))`.

| row | gradients a step | order | scheme |
|---|---|---|---|
| `leapfrog` | 1 | 2 | Störmer and Verlet's: half a kick, a drift, half a kick |
| `minimal_norm` | 2 | 2 | the two-stage scheme with the smallest leading error (Omelyan, Mryglod and Folk 2002, eq. 13 and 16) |
| `yoshida` | 3 | 4 | three leapfrog steps in a row, the middle one backwards (Yoshida 1990) |
| `omelyan` | 4 | 4 | the Forest–Ruth scheme with one more stage and the smallest leading error for a kick that depends on the position alone (Omelyan, Mryglod and Folk 2002, eq. 9 and 19; the paper's VEFRL) |
| `extended_forest_ruth` | 4 | 4 | the same form with the smallest leading error for any kick and drift (the same paper, eq. 9 and 17; its EFRL) |

A method takes a scheme by name, `splitting = :minimal_norm`, or as a row of
the caller's own, `splitting = (; kicks, drifts, order)`: a further scheme is a
further row, and no text changes. The weights of each kind sum to 1 and read
the same from both ends.

`omelyan` and `extended_forest_ruth` are one form with two sets of numbers,
and both are of order four for every flow. The paper makes the leading error
small: for `extended_forest_ruth` all six terms of it, for `omelyan` the four
that are left where the kick depends on the position alone, as a force in
molecular dynamics does. A kick that depends on the momentum or the direction
too, as MCLMC's does, is outside that case: the two terms left out do not
vanish there, and the paper does not say which row is then the closer one.

The names follow the papers, not other packages: the scheme that BlackJAX
calls `yoshida` has three stages with positive weights, which is a scheme of
order two, and its `omelyan` is a scheme of five gradients.

Sources: I. P. Omelyan, I. M. Mryglod and R. Folk, "Optimized Verlet-like
algorithms for molecular dynamics simulations", Phys. Rev. E 65, 056706 (2002),
arXiv:cond-mat/0110438; the same authors, "Optimized Forest–Ruth- and
Suzuki-like algorithms for integration of motion in many-body systems",
Comput. Phys. Commun. 146, 188 (2002), arXiv:cond-mat/0110585; H. Yoshida,
"Construction of higher order symplectic integrators", Phys. Lett. A 150, 262
(1990).
"""
const SYMMETRIC_SPLITTINGS = (;
    leapfrog = (; kicks = [1 / 2, 1 / 2], drifts = [1.0], order = 2),
    # The weight that makes the norm of the two leading error terms smallest, in closed form: 0.19318...
    minimal_norm = let root = cbrt(2 * sqrt(326) + 36), b = 1 / 2 - root / 12 + 1 / (6 * root)
        (; kicks = [b, 1 - 2b, b], drifts = [1 / 2, 1 / 2], order = 2)
    end,
    # Leapfrog steps of the sizes w, 1 - 2w and w, with w = 1 / (2 - 2^(1/3)): their third-order errors cancel.
    yoshida = let w = 1 / (2 - cbrt(2))
        (; kicks = [w / 2, (1 - w) / 2, (1 - w) / 2, w / 2], drifts = [w, 1 - 2w, w], order = 4)
    end,
    # The three numbers are the paper's (eq. 19), found there by a numerical minimization.
    omelyan = let xi = 0.1644986515575760, lambda = -0.02094333910398989, chi = 1.235692651138917
        (; kicks = [xi, chi, 1 - 2 * (chi + xi), chi, xi],
            drifts = [(1 - 2 * lambda) / 2, lambda, lambda, (1 - 2 * lambda) / 2], order = 4)
    end,
    # The same form with the paper's numbers for any two parts (eq. 17), where no term of the leading error is left out.
    extended_forest_ruth = let xi = 0.1720865590295143, lambda = -0.09156203075515678, chi = -0.1616217622107222
        (; kicks = [xi, chi, 1 - 2 * (chi + xi), chi, xi],
            drifts = [(1 - 2 * lambda) / 2, lambda, lambda, (1 - 2 * lambda) / 2], order = 4)
    end,
)

# One step of size `step_size` of a symmetric splitting on the phase point `z`:
# the updates `kick!(z; step_size)` and `drift!(z; step_size)` in turn, with
# the weights of a row. The two updates are arguments, so the text serves
# every phase point that has a kick and a drift. The weights are values of the
# run: a built method steps with any scheme of as many stages as its example.
@kernel symmetric_splitting!(z; kick!, drift!, step_size, kicks, drifts) = begin
    for stage in eachindex(drifts)
        kick!(z; step_size = kicks[stage] * step_size)
        drift!(z; step_size = drifts[stage] * step_size)
    end
    kick!(z; step_size = kicks[length(kicks)] * step_size)
end

# The row that `splitting` names or is, with weights of the type `T`. A row
# of the caller's own is checked for what the text above relies on.
function _splitting_row(::Type{T}, splitting) where T
    if splitting isa Symbol
        haskey(SYMMETRIC_SPLITTINGS, splitting) || throw(ArgumentError(
            "unknown splitting $splitting; the table SYMMETRIC_SPLITTINGS has $(keys(SYMMETRIC_SPLITTINGS)), " *
            "and a scheme of your own is a row `(; kicks, drifts, order)`"))
        splitting = SYMMETRIC_SPLITTINGS[splitting]
    end
    splitting isa NamedTuple && haskey(splitting, :kicks) && haskey(splitting, :drifts) && haskey(splitting, :order) ||
        throw(ArgumentError("a splitting is a name of SYMMETRIC_SPLITTINGS or a row `(; kicks, drifts, order)`"))
    kicks, drifts, order = Vector{T}(splitting.kicks), Vector{T}(splitting.drifts), splitting.order
    _check_weights(T, kicks, drifts)
    _check_order(order)
    (; kicks, drifts, order=Int(order))
end

# What the weights of a row must hold, to the rounding of the type `T` that the method computes in. This is the one
# place that says it: `_splitting_row` asks it of a row where a method is built, and a method that takes `kicks` and
# `drifts` at a call asks it of them there, in the same words. Nothing here makes an array, so a check at every call
# allocates nothing.
function _check_weights(::Type{T}, kicks::AbstractVector, drifts::AbstractVector) where T
    length(drifts) >= 1 && length(kicks) == length(drifts) + 1 || throw(ArgumentError(
        "a splitting has one kick more than it has drifts, and at least one drift; " *
        "got $(length(kicks)) kicks and $(length(drifts)) drifts"))
    all(isfinite, kicks) && all(isfinite, drifts) || throw(ArgumentError("the weights of a splitting must be finite"))
    tolerance = 8 * length(kicks) * eps(T)
    abs(sum(kicks) - 1) <= tolerance && abs(sum(drifts) - 1) <= tolerance ||
        throw(ArgumentError("the kicks of a splitting sum to 1, and so do its drifts"))
    _reversed_distance(kicks) <= tolerance && _reversed_distance(drifts) <= tolerance ||
        throw(ArgumentError("a symmetric splitting reads the same from both ends"))
    nothing
end

# How far a vector is from itself read from its end: the norm of the difference, summed in place.
function _reversed_distance(x::AbstractVector)
    total = zero(float(eltype(x)))
    for i in eachindex(x)
        total += abs2(x[i] - x[firstindex(x) + lastindex(x) - i])
    end
    sqrt(total)
end

# The order of a row, which a call of a tuning gives beside the weights.
function _check_order(order)
    order isa Integer && order >= 2 && iseven(order) ||
        throw(ArgumentError("the order of a symmetric splitting is an even number, at least 2; got $order"))
    nothing
end
