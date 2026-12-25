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
# of a step hands on a value that it reads in any case through this function, which throws for such a start. The value
# comes back because a result that nothing reads would leave the text, and the refusal with it.
#
# It stands in the text because a build never evaluates a target: only a run finds the log density. It is an
# `ArgumentError` on the interpreter and in compiled Julia, and the JAX module raises it as its runtime checks do. The
# words are a constant of the text, so they hold no number. Where the entry holds the log density (`cached`),
# `_check_start` refuses it before the text runs, and gives the number.
@traceable function _from_usable_start(value, logdensity)
    logdensity < oftype(logdensity, Inf) || throw(ArgumentError(
        "the log density at `position` is NaN or Inf, and a chain never leaves such a start; give another `position`"))
    value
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

# `name` says in words where the caller gave the log density.
_check_start(name::String, logdensity) = logdensity < Inf ? nothing : _refuse_start(name, logdensity)
@noinline _refuse_start(name, logdensity) = throw(ArgumentError(
    "$name is $logdensity, and a chain never leaves a start whose log density is NaN or Inf; give another `position`"))
