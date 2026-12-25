# Bytes that a warm native round of the WarmupHMC warm-up allocates in its first
# window: without a centring frame, with a frame of one two-cell block scored
# as two blocks of one, and with the block's own leaf score. The README states
# the numbers under "With adaptive centring". Run in an environment that has
# the package, DifferentiationInterface and Enzyme (a warm-up that adapts its
# centring names the backend that differentiates its frame's maps):
#   julia --startup-file=no --project=<environment> benchmark/centering/round_bytes.jl
using ReactiveKernelMethods
import ReactiveKernelMethods as RKM
import DifferentiationInterface as DI
import Enzyme

# Two correlated effects of one group: scales 2 and 3, coupling C[2,1] = 0.5.
const SCALES, COUPLING = [2.0, 3.0], 0.5

function block_frame()
    stick = hypot(COUPLING, SCALES[2])
    scale(v) = (; constant=log(v), linear=NamedTuple[], unit=NamedTuple[], bounded=NamedTuple[],
        simplex=NamedTuple[])
    location = (; coefficient=0, terms=NamedTuple[], containers=Int[], walks=NamedTuple[])
    centering_kernels((;
        blocks=[(; target=1.0, log_scales=[scale(SCALES[1]), scale(stick)],
            correlation=(; free=Int[], cpc=[COUPLING / stick]), mixing=Int[])],
        cells=[(; cell=1, block=1, effect=1, family=:ranef, term=1, level_index=1, conditioning=Int[], location),
               (; cell=2, block=1, effect=2, family=:ranef, term=2, level_index=1, conditioning=[1], location)]))
end

# Standard normal innovations seen from the frame with the given controls. The
# gradient is written into the caller's vector, so the target allocates nothing.
function block_target!(gradient, x, control)
    a1, a2 = SCALES[1]^control[1], SCALES[2]^control[2]
    z1 = x[1] / a1
    z2 = (x[2] - control[2] * COUPLING * z1) / a2
    gradient[2] = -z2 / a2
    gradient[1] = (-z1 - control[2] * COUPLING * gradient[2]) / a1
    -(z1^2 + z2^2) / 2 - control[1] * log(SCALES[1]) - control[2] * log(SCALES[2])
end
plain_target!(gradient, x, control) = (gradient .= .-x; -(x[1]^2 + x[2]^2) / 2)
allocating(target!) = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control) -> (gradient = similar(q); (target!(gradient, q, control), gradient))))

# Specialized on the target, so that the measured call is the round alone.
round!(workspace, buffers, target!::F, inputs) where {F} = (transition!(workspace, buffers, target!; inputs); nothing)
function warm_bytes(workspace, buffers, target!::F, inputs) where {F}
    round!(workspace, buffers, target!, inputs)
    round!(workspace, buffers, target!, inputs)
    @allocated round!(workspace, buffers, target!, inputs)
end

# Every round is measured on the prepared program from the interpreted state's
# values, and the interpreted state then takes the same round.
function measure(label, target!::F, prototype; rounds=6, frame...) where {F}
    method = warmuphmc_method(; value_and_gradient=allocating(target!), prototype, frame...)
    carried = warmuphmc_carried(method)
    scratch = Tuple(q.name for q in method.method.graph.quantities if isnothing(q.kernel) && q.name ∉ carried)
    program = resolve_method(method.method; valid=carried, outputs=carried, locals=scratch)
    state = warmuphmc_state(method, prototype; key=UInt64(7), position=[0.3, -0.2], inverse_mass=ones(2))
    values() = map(n -> (v = read!(state, n); v isa SubArray ? collect(v) : v), program.inputs)
    prototypes = merge(method.prototypes, NamedTuple{carried}(values()))
    workspace = prepare_julia(program, prototypes; gradient=:value_and_gradient)
    buffers = map(n -> prototypes[n] isa AbstractArray ? similar(prototypes[n]) : nothing, program.outputs)
    bytes, differing = Int[], 0
    # The bytes of this file, and of the README's table from it, are of a round with the target
    # compiled into it, which `transition!` made of a target handed over as itself up to 0.1.95.
    # After 0.1.95 it binds such a target, and this form takes `specialize_julia_oracle`.
    plain! = specialize_julia_oracle(target!)
    for _ in 1:rounds
        read!(state, :window_index) == 0 || error("the measured rounds are those of the first window")
        inputs = values()
        push!(bytes, warm_bytes(workspace, buffers, plain!, inputs))
        out = transition!(workspace, buffers, plain!; inputs)
        run!(state, method.method)
        differing += count(((n, v),) -> !isequal(v, read!(state, n)), zip(program.outputs, out))
        isempty(frame) || read!(state, :transport_pending) && RKM._between!(state, method)
    end
    evidence = isempty(frame) ? "" :
        ", evidence weight " * string(sum(RKM._candidate_moments(read!(state, :centering_acc)).weight))
    println(label, ": bytes per warm round ", bytes, ", outputs differing from the interpreted round ",
        differing, evidence)
    bytes
end

settings = (; segment_evaluations=64, n_draws=20)
frame = block_frame()
framed = warmuphmc_prototype(Float64, 2; n_cells=2, control=[0.3, 0.8], centering=:adapt,
    indices=frame.indices, settings...)
measure("no frame", plain_target!, warmuphmc_prototype(Float64, 2; settings...))
alone = measure("frame, every cell scored as a block of one", block_target!, framed;
    centering=merge(frame, (; score=nothing)), ad_backend=DI.AutoEnzyme())
block = measure("frame, the block's score", block_target!, framed; centering=frame, ad_backend=DI.AutoEnzyme())
println("the block's score adds ", block .- alone, " bytes per round")
