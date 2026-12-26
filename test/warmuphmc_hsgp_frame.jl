# A warm-up under a centring frame with HSGP cells, in Julia and as an emitted JAX module.
#
# The scale of an HSGP cell is BayesianRegressionModels' `adaptive_centering_log_scale`, which the frame's two maps
# call (`ext/ReactiveKernelMethodsBRMExt.jl`). A warm-up that adapts such a cell differentiates the maps: with the
# backend it is given in Julia, and with `jax.value_and_grad` in an emitted module, where the scale is the translation
# of that package's source.
#
# - A change of the controls takes the retained gradients into the new frame through the derivative of both maps
#   (`_centering_transport`, `src/centering.jl`). Every warm-up that adapts its centring does this.
# - A log density given in the model's coordinates is the chain's target under the map, so every gradient of a round
#   goes through the scale as well (`_chain_density`, `src/warmup_target.jl`).
#
# The first test set emits the warm-up as an exported fit has it, with its target as a function. The second gives the
# warm-up a log density, so that the module needs no target from Python, and holds the module's move into a new frame
# and the round after it against the interpreter's values. The Python check is test/warmuphmc_log_density.py, which
# reads the directory written here as it reads that of test/warmuphmc_log_density.jl.
#
# test/centering_floor.jl has the rule for a cell on its scale floor, and test/brm_centering.jl the frames of models.
#
# Run alone: julia --project=test test/warmuphmc_hsgp_frame.jl, with RK_JAX_PYTHON set to a Python that has JAX.
module WarmupHSGPFrame

using Test
using ReactiveKernelMethods
using ReactiveKernels: @kernel
# ReactiveKernels reads the source of the scale from BayesianRegressionModels' ReactiveKernels extension, which loads
# with ReactiveKernelsPPL.
using BayesianRegressionModels, ReactiveKernelsPPL
import ReactiveKernelMethods as RKM
import DifferentiationInterface as DI
import Enzyme
import JSON

include(joinpath(@__DIR__, "warmuphmc_rounds.jl"))

const AD = DI.AutoEnzyme()

# Two basis weights of one term as BayesianRegressionModels' rows give them: a squared-exponential spectrum on one
# axis with the known length scale 1, and the log of the marginal SD at coordinate 3. A weight's spectral log scale is
# x[3] + log(sqrt(2pi)) / 2 - omega2 / 4 above -110, and it is floored smoothly at -150 below. Weight 1 is on the floor
# wherever a chain goes, and weight 2 is above -110 wherever a chain goes.
const OMEGA2 = (2000.0, 4.0)
known(value) = (; coordinate=0, lower=value, upper=value)
weight(number) = (; cell=number, block=1, effect=number, family=:hsgp, scale=(; spectrum=:exp_quad,
    sigma=(; kind=:log_predictor, intercept=3, z=0, sd=known(0.0)), length_scales=[known(1.0)],
    omega2=[OMEGA2[number]]))
two_weights(::Type{T}=Float64) where {T} = centering_kernels((; blocks=[(; target=0.0, kind=:basis)],
    cells=[weight(1), weight(2)]); float_type=T)

# The settings of the warm-up of test/centering_floor.jl: every window that ends by its budget restarts, so the
# centring selection runs at each such end. Weight 1 starts at the control 0.3, as there. Weight 2 starts at 0.25,
# which is no candidate (0, 0.1, ..., 1): its first selection changes it whichever candidate wins, and until then every
# gradient of the chain goes through its scale.
settings(; given...) = (; n_cells=2, control=[0.3, 0.25], centering=:adapt, indices=[1, 2], n_draws=60,
    n_evaluations=200, recording_target=200, stepsize_adaptation_limit=20, variance_cond_target=1.0,
    segment_evaluations=64, segment_length=32, given...)

# The warm-up of an exported fit (`export_brm_method`) has its target as a function in the sampler's frame, so its
# module differentiates the frame's maps for the move alone. Plain in both precisions, and with collected runtime
# checks, which is how the fit drivers' bundles are written.
@testset "the emitted warm-up of a bound target differentiates the maps of HSGP cells" begin
    for T in (Float64, Float32)
        frame = two_weights(T)
        @test frame.score isa PureKernel && frame.indices == [1, 2]
        prototype = warmuphmc_prototype(T, 3; settings()...)
        target = RKM.BlackBoxKernel(:value_and_gradient;
            native=RKM.NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)))
        method = warmuphmc_method(; value_and_gradient=target, prototype, centering=frame, ad_backend=AD)
        carried = warmuphmc_carried(method)
        @test occursin("jax.value_and_grad", jax_source(method, carried))
        T === Float64 && @test occursin("jax.value_and_grad", jax_source(method, carried; runtime_checks=:checkify))
    end
end

# The model in its own coordinates: standard normal innovations z_1 and z_2 at coordinates 1 and 2, the log SD with a
# standard normal prior at coordinate 3, and one observation y of the second weight s_2 z_2 with noise sigma. Here
# s_2 = exp(x[3] + shift), and `shift` is log(sqrt(2pi)) / 2 - omega2 / 4 of weight 2. The first weight is z_1 times a
# scale of e^-150 and has no part in y.
@kernel weights_density(x, observed) = begin
    residual = observed.y - exp(x[3] + observed.shift) * x[2]
    log_posterior = -sum(abs2, x) / 2 - residual^2 / (2 * observed.sigma^2)
    return log_posterior
end
const OBSERVED = (; y=1.5, sigma=0.1, shift=log(sqrt(2pi)) / 2 - OMEGA2[2] / 4)

# What a chain carries, and the directory that test/warmuphmc_log_density.py reads: one emitted module that goes from
# the interpreter's values `start` to its values `stop`, by a move into a new frame and by `rounds` rounds. These are
# `snapshot` and `rounds_in_jax` of test/warmuphmc_log_density.jl, which has them inside its own module.
snapshot(state, method) = (; position=copy(read!(state, :position)), inverse_mass=copy(read!(state, :inverse_mass)),
    spec=[(; name=String(name), RKM._whmc_spec_value(value)...)
        for (name, value) in zip(warmuphmc_carried(method), values_of(state, method))])
function rounds_in_jax(method, cases...)
    haskey(ENV, "RK_JAX_PYTHON") ||
        return @test_skip "set RK_JAX_PYTHON to run the emitted warm-up of a frame with HSGP cells"
    mktempdir() do directory
        write(joinpath(directory, "interpreted.py"), jax_source(method, warmuphmc_carried(method)))
        write(joinpath(directory, "interpreted.json"), JSON.json(collect(cases)))
        script = joinpath(@__DIR__, "warmuphmc_log_density.py")
        environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
            "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
        @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
    end
end

# One chain up to its first selection that changes a control, the move, and the round after it. Until the move the
# chain does not evaluate. Weight 1 goes to 0 by the rule for a cell on its floor, and weight 2 to a candidate. The
# move takes the halo's gradients through both maps, the metric is fitted again from the moved rows, and the round
# after it runs under the new controls: the module's values after that round are the interpreter's.
@testset "a chain under HSGP cells moves into its first new frame in JAX as in Julia" begin
    frame = two_weights()
    prototype = warmuphmc_prototype(Float64, 3; settings(; key=0, data=OBSERVED)...)
    method = warmuphmc_method(; logdensity=weights_density, ad_backend=AD, prototype, centering=frame,
        randomness=warmuphmc_randomness(:stream))
    # The coordinate of weight 1 and its inverse mass are at the scale e^-45 of its frame, as in
    # test/centering_floor.jl.
    state = warmuphmc_state(method, prototype; key=7, position=[0.4 * exp(0.3 * -150), 0.6, 0.2],
        inverse_mass=[exp(0.6 * -150), 1.0, 1.0])
    rounds = 0
    for _ in 1:2_000
        run!(state, method.method)
        rounds += 1
        (read!(state, :transport_pending) || read!(state, :phase) > 3) && break
    end
    @test read!(state, :transport_pending)
    @test read!(state, :control) == [0.3, 0.25]
    before = snapshot(state, method)
    RKM._between!(state, method)
    @test read!(state, :centering_updates) == 1
    control = copy(read!(state, :control))
    @test control[1] === 0.0
    @test control[2] != 0.25
    evaluations = read!(state, :evaluations)
    run!(state, method.method)
    @test read!(state, :evaluations) > evaluations
    @info "the first change of centring under HSGP cells" rounds control
    rounds_in_jax(method, (; data=OBSERVED, start=before, stop=snapshot(state, method), rounds=1, move=true))
end

end
