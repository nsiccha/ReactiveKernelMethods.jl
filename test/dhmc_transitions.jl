module TestDHMCTransitions

# The eight transitions of test/dhmc_replay/trajectories.toml, which DynamicHMC made
# and this package did not: every position and gradient in the order of evaluation, the
# step count, the depth, why the tree stopped, the acceptance rate, and each leaf's
# energy error and proposal probability. The emitted sampler has to repeat them in the
# interpreter, as a resolved program and in compiled Julia. No package besides this
# one is needed. test/dhmc_replay/reference.jl checks the stored numbers against
# DynamicHMC itself, in an environment of its own.
include("dhmc_replay/candidate.jl")
check_backends()

end
