# Time to a first native transition, stage by stage. Run each case in a fresh process:
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/startup_native.jl <case>
#
# Cases: `nuts` (one prepared NUTS transition, DynamicHMC's rule, 50 dimensions, cached
# entry), `segment` (four adapting transitions with dual averaging, 20 dimensions, as a
# prepared method and as a compiled kernel), `dynamichmc` and `advancedhmc` (the reference
# samplers: a first transition, then a first short warm-up). Each stage prints
# `STAGE <case> <label> <seconds>`; the seconds are wall time since the previous stage.
#
# The `nuts` case hands its target to `transition!` in one of two forms, by the environment
# variable `RKM_NUTS_TARGET`. `plain` (the default here) is the function compiled into the
# transition: what `transition!` did with a function up to 0.1.95, and what the receipts of
# 0.1.91 and the first-use seconds of the changelog are of. After 0.1.95 that form takes
# `specialize_julia_oracle`. `default` hands the function over as it is, which `transition!`
# binds after 0.1.95; its stages are `first_transition_default` and
# `second_transition_default`, so that no earlier number changes its meaning.
const CASE = ARGS[1]
const TARGET_FORM = get(ENV, "RKM_NUTS_TARGET", "plain")
TARGET_FORM in ("plain", "default") || error("RKM_NUTS_TARGET is `plain` or `default`, not $TARGET_FORM")
const CLOCK = Ref(time_ns())
function stage(label)
    now = time_ns()
    println("STAGE ", CASE, ' ', label, ' ', round((now - CLOCK[]) / 1e9; digits=4))
    flush(stdout)
    CLOCK[] = time_ns()
end

using LinearAlgebra, Random
BLAS.set_num_threads(1)
stage("load_standard_libraries")

destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(x) = nothing

function gaussian!(g, q, control)
    g .= .-q
    -dot(q, q) / 2
end

function nuts_case(RKM)
    d = 50
    binding = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding((q, c) -> (-dot(q, q) / 2, -q)),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=binding, rule=:dynamichmc)
    stage("build_method")
    q = collect(range(-0.4, 0.3; length=d))
    prototypes = RKM.reactive_nuts_prototypes(method; key=UInt64(97), position=q, control=0.0,
        step_size=0.25, inverse_mass=ones(d), max_depth=10, logdensity=-dot(q, q) / 2, gradient=-q)
    inputs = RKM.nuts_inputs(method)
    outputs = (:position, :logdensity, :gradient, :n_states, :diverged)
    program = RKM.resolve_method(method; valid=inputs, outputs)
    stage("resolve_method")
    ws = RKM.prepare_julia(program, prototypes; gradient=:eval)
    stage("prepare_julia")
    args = map(n -> prototypes[n], inputs)
    dest = map(n -> destination(prototypes[n]), outputs)
    plain = isdefined(RKM, :specialize_julia_oracle) ? RKM.specialize_julia_oracle(gaussian!) : gaussian!
    target, suffix = TARGET_FORM == "default" ? (gaussian!, "_default") : (plain, "")
    first_result = RKM.transition!(ws, dest, target; inputs=args)
    stage("first_transition" * suffix)
    RKM.transition!(ws, dest, target; inputs=args)
    stage("second_transition" * suffix)
    println("RESULT nuts leaves=", first_result[4])
end

function segment_case(RKM, target)
    d, n, D = 20, 4, 4
    method = RKM.nuts_segment_method(; value_and_gradient=target, rule=:dynamichmc)
    stage("build_method")
    q = collect(range(-0.4, 0.3; length=d))
    control = ones(d)
    args = (; variates=RKM.nuts_variates(20261223, 1, n, d, D), position=q, logdensity=-dot(q, q) / 2,
        gradient=-q, step_size=0.25, inverse_mass=ones(d), adaptation=RKM.dual_averaging_state(0.25),
        control, n_transitions=n, max_depth=D, divergence_threshold=1000.0)
    inputs, outputs = RKM.nuts_segment_inputs(method), RKM.nuts_segment_outputs(method)
    try
        program = RKM.resolve_method(method; valid=inputs, outputs)
        prototypes = RKM.nuts_segment_prototypes(method; args...)
        stage("resolve_method")
        ws = RKM.prepare_julia(program, prototypes)
        stage("prepare_julia")
        values = map(n -> prototypes[n], inputs)
        dest = map(n -> destination(prototypes[n]), outputs)
        out = RKM.transition!(ws, dest, nothing; inputs=values)
        stage("first_segment")
        RKM.transition!(ws, dest, nothing; inputs=values)
        stage("second_segment")
        println("RESULT segment prepared gradients=", sum(NamedTuple{outputs}(out).gradient_counts))
    catch err
        println("FAILED segment prepared: ", first(sprint(showerror, err), 400))
        stage("prepared_failure")
    end
    entry = RKM.nuts_segment_kernel(method; args...)
    stage("segment_kernel")
    values = map(x -> args[x], entry.have)
    out = RKM.invoke_kernel(entry, values...)
    stage("first_kernel_segment")
    RKM.invoke_kernel(entry, values...)
    stage("second_kernel_segment")
    println("RESULT segment kernel gradients=", sum(out.gradient_counts))
end

struct Gaussian end

if CASE == "nuts"
    import ReactiveKernelMethods
    stage("load_package")
    nuts_case(ReactiveKernelMethods)
elseif CASE == "segment"
    import ReactiveKernelMethods
    @eval using ReactiveKernels: @kernel
    stage("load_package")
    @eval @kernel startup_gaussian(position, control) = begin
        logdensity = -dot(position, control .* position) / 2
        gradient = -(control .* position)
    end
    @eval const STARTUP_TARGET = ReactiveKernelMethods.PureKernel(startup_gaussian;
        have=(:position, :control), want=(:logdensity, :gradient))
    Base.invokelatest(segment_case, ReactiveKernelMethods, Base.invokelatest(getglobal, Main, :STARTUP_TARGET))
elseif CASE == "dynamichmc"
    import DynamicHMC as DH
    import LogDensityProblems as LDP
    stage("load_package")
    LDP.dimension(::Gaussian) = 50
    LDP.capabilities(::Type{Gaussian}) = LDP.LogDensityOrder{1}()
    LDP.logdensity_and_gradient(::Gaussian, q) = (-dot(q, q) / 2, -q)
    rng, q = Xoshiro(1), collect(range(-0.4, 0.3; length=50))
    h = DH.Hamiltonian(DH.GaussianKineticEnergy(50), Gaussian())
    state = DH.evaluate_ℓ(Gaussian(), q)
    stage("build_method")
    state, _ = DH.sample_tree(rng, DH.NUTS(), h, state, 0.25)
    stage("first_transition")
    DH.sample_tree(rng, DH.NUTS(), h, state, 0.25)
    stage("second_transition")
    DH.mcmc_with_warmup(rng, Gaussian(), 100; reporter=DH.NoProgressReport())
    stage("first_warmup_and_100_draws")
    DH.mcmc_with_warmup(rng, Gaussian(), 100; reporter=DH.NoProgressReport())
    stage("second_warmup_and_100_draws")
elseif CASE == "advancedhmc"
    import AdvancedHMC as AH
    import LogDensityProblems as LDP
    stage("load_package")
    LDP.dimension(::Gaussian) = 50
    LDP.capabilities(::Type{Gaussian}) = LDP.LogDensityOrder{1}()
    LDP.logdensity(::Gaussian, q) = -dot(q, q) / 2
    LDP.logdensity_and_gradient(::Gaussian, q) = (-dot(q, q) / 2, -q)
    rng, q = Xoshiro(1), collect(range(-0.4, 0.3; length=50))
    h = AH.Hamiltonian(AH.DiagEuclideanMetric(50), Gaussian())
    kernel = AH.HMCKernel(AH.Trajectory{AH.MultinomialTS}(AH.Leapfrog(0.25), AH.GeneralisedNoUTurn()))
    z = AH.phasepoint(rng, q, h)
    stage("build_method")
    z = AH.transition(rng, h, kernel, z).z
    stage("first_transition")
    AH.transition(rng, h, kernel, z)
    stage("second_transition")
    adaptor = AH.StanHMCAdaptor(AH.MassMatrixAdaptor(h.metric), AH.StepSizeAdaptor(0.8, AH.Leapfrog(0.25)))
    AH.sample(rng, h, kernel, q, 200, adaptor, 100; progress=false, verbose=false)
    stage("first_warmup_and_100_draws")
    adaptor = AH.StanHMCAdaptor(AH.MassMatrixAdaptor(h.metric), AH.StepSizeAdaptor(0.8, AH.Leapfrog(0.25)))
    AH.sample(rng, h, kernel, q, 200, adaptor, 100; progress=false, verbose=false)
    stage("second_warmup_and_100_draws")
else
    error("unknown case $CASE")
end
