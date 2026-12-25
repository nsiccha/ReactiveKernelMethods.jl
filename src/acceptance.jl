# What the built-in samplers with an acceptance test share: Metropolis, Hamiltonian Monte Carlo, its Riemannian form and
# the exchange between two chains.

# The log of the probability with which a chain takes a proposal. `log_ratio` is the log of the Metropolis ratio, and
# `logdensity` the log density at the proposal. A proposal is refused where its log density is NaN or Inf: no number
# says how it compares with the start, and a chain that stood at Inf would refuse every later proposal. A ratio that is
# NaN refuses too, as from one place at -Inf to another. Every other proposal is taken with min(1, exp(log_ratio)), so
# a chain that starts at -Inf takes the first proposal with a finite log density.
@traceable _proposal_log_acceptance(log_ratio, logdensity) =
    ifelse(isnan(log_ratio) | (logdensity == oftype(logdensity, Inf)), oftype(log_ratio, -Inf),
        min(zero(log_ratio), log_ratio))

# A chain never leaves a start whose own log density is NaN or Inf: the ratio of every proposal is NaN or 0. The text
# of a step hands on a value that decides the acceptance through this function, which throws for such a start. The value
# comes back because a result that nothing reads would leave the text, and the refusal with it. Metropolis reads its
# start for a proposal inside the support alone, so it refuses the start at the first such proposal.
#
# It stands in the text because a build never evaluates a target: only a run finds the log density. It is an
# `ArgumentError` on the interpreter and in compiled Julia, and the JAX module raises it as its runtime checks do. The
# C++ function returns the status 1 and no message. The words are a constant of the text, so they hold no number. Where
# the entry holds the log density (`cached`), `_check_start` refuses it before the text runs, and gives the number.
@traceable function _from_usable_start(value, logdensity)
    logdensity < oftype(logdensity, Inf) || throw(ArgumentError(
        "the log density at `position` is NaN or Inf, and a chain never leaves such a start; give another `position`"))
    value
end
# The same for a sampler that moves along the gradient. With an entry of the start's gradient at NaN or infinite, the
# first half kick makes the momentum so, and it is never finite again: no proposal has a finite kinetic energy, and the
# implicit equations of the Riemannian step have no solution. That holds for a start at -Inf too.
@traceable function _from_usable_point(value, logdensity, finite_gradient)
    usable = _from_usable_start(value, logdensity)
    finite_gradient || throw(ArgumentError(
        "the gradient at `position` is not finite, and a chain never leaves such a start; give another `position`"))
    usable
end
# The same for the two chains of an exchange. A chain at temperature 0 samples the prior, so what the likelihood is
# where it stands is no fault of its start.
@traceable function _from_usable_pair(log_ratio, left, right, beta_left)
    iszero(beta_left) | (left < oftype(left, Inf)) || throw(ArgumentError(
        "the log likelihood at `left` is NaN or Inf, and a chain never leaves such a start; give another `left`"))
    right < oftype(right, Inf) || throw(ArgumentError(
        "the log likelihood at `right` is NaN or Inf, and a chain never leaves such a start; give another `right`"))
    log_ratio
end

# `name` says in words where the caller gave the log density or the gradient.
_check_start(name::String, logdensity) = logdensity < Inf ? nothing : _refuse_start(name, logdensity)
@noinline _refuse_start(name, logdensity) = throw(ArgumentError(
    "$name is $logdensity, and a chain never leaves a start whose log density is NaN or Inf; give another `position`"))
function _check_start_gradient(name::String, gradient)
    at = findfirst(!isfinite, gradient)
    isnothing(at) ? nothing : _refuse_start_gradient(name, at, gradient[at])
end
@noinline _refuse_start_gradient(name, at, entry) = throw(ArgumentError(
    "$name is not finite: its entry $at is $entry, and a chain never leaves such a start; give another `position`"))
# What `_target_cache` made of the keyword `cached`: nothing where the caller gave none.
function _check_cached(cache::NamedTuple)
    isempty(cache) && return
    _check_start("the log density of `cached`", cache.logdensity)
    _check_start_gradient("the gradient of `cached`", cache.gradient)
end
