# The cost of a leapfrog step of the NUTS segment with the low-rank metric
# (a diagonal plus k directions) against the diagonal metric and against a
# dense metric with the same M⁻¹, natively (ReactiveKernels' compiled kernels).
# The target is an anisotropic Gaussian whose gradient costs O(d), so the
# metric's share of a step is as large as it gets.
#
#   julia --project=test benchmark/nuts/lowrank_metric.jl [d=2000] [k=8] [transitions=20] [max_depth=6]
#
# Each arm runs the same transitions from the same variates with a fixed step
# size; the low-rank and dense arms take the same trajectories (to rounding),
# the diagonal arm its own. The reported cost is wall time per gradient
# evaluation (a leapfrog step). Warm every arm, then alternate the order and
# compare pairs measured in the same round.
using ReactiveKernelMethods, LinearAlgebra, Random, Printf, Statistics
using ReactiveKernels: @kernel
BLAS.set_num_threads(1)

@kernel bench_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
const TARGET = PureKernel(bench_gaussian; have=(:position, :control), want=(:logdensity, :gradient))

d, k, n, D = (parse(Int, get(ARGS, i, x)) for (i, x) in enumerate(("2000", "8", "20", "6")))
rng = Xoshiro(20261211)
precision = exp.(randn(rng, d))
q = randn(rng, d) ./ sqrt.(precision)
lp, g = -dot(q, precision .* q) / 2, -(precision .* q)
inverse_mass = 1 ./ precision
U = Matrix(qr(randn(rng, d, k)).Q)[:, 1:k]
S = exp.(randn(rng, k))
variates = nuts_variates(20261211, 1, n, d, D)
step_size = 0.6
start = (; variates, position=q, logdensity=lp, gradient=g, step_size, inverse_mass,
    adaptation=merge(dual_averaging_state(step_size), (; adapting=false)), control=precision,
    n_transitions=n, max_depth=D, divergence_threshold=1000.0)
lowrank_args = merge(start, (; metric_directions=U, metric_variances=S))

function segment_arm(metric, args)
    m = nuts_segment_method(; value_and_gradient=TARGET, metric)
    entry = nuts_segment_kernel(m; args...)
    inputs = map(x -> args[x], entry.have)
    run() = invoke_kernel(entry, inputs...)
    out = run()
    (; run, gradients=sum(out.gradient_counts), depths=out.depths, positions=out.positions)
end

# The dense metric through the portable single transition, once per column,
# with the low-rank arm's momentum map.
function dense_arm(args)
    U, S = args.metric_directions, args.metric_variances
    d, n, D = length(args.position), args.n_transitions, args.max_depth
    r = sqrt.(args.inverse_mass)
    A = r .* (I + U * Diagonal(S .- 1) * U') .* r'
    A = (A + A') / 2
    m = reactive_nuts_method(; value_and_gradient=TARGET, metric=:dense, randomness=nuts_randomness(:injected_graph))
    v = args.variates
    momentum(z) = (z .+ U * ((1 ./ sqrt.(S) .- 1) .* (U' * z))) ./ r
    key(t) = (momentum(v[1][:, t]), v[2][:, t], v[3][:, t], v[4][:, t])
    entry = nuts_transition_kernel(m; key=key(1), position=args.position, control=args.control,
        step_size=args.step_size, inverse_mass=A, max_depth=D, logdensity=args.logdensity,
        gradient=args.gradient)
    keys_ = [key(t) for t in 1:n]
    function run()
        position, logdensity, gradient, gradients = args.position, args.logdensity, args.gradient, 0
        depths, positions = zeros(Int, n), zeros(d, n)
        for t in 1:n
            out = invoke_kernel(entry, keys_[t], position, logdensity, gradient, args.step_size, A,
                args.control, D, args.divergence_threshold)
            position, logdensity, gradient = out.position, out.logdensity, out.gradient
            gradients += out.n_states
            depths[t], positions[:, t] = out.depth, position
        end
        (; gradients, depths, positions)
    end
    out = run()
    (; run, out...)
end

function measure(arms; rounds=12)
    times = zeros(rounds, length(arms))
    for i in 1:rounds
        order = isodd(i) ? eachindex(arms) : reverse(eachindex(arms))
        for j in order
            arm = arms[j]
            times[i, j] = 1e6 * (@elapsed arm.run()) / arm.gradients
        end
        @printf("round %2d  diagonal %.3f  low-rank %.3f  dense %.3f µs/step\n",
            i, times[i, 1], times[i, 2], times[i, 3])
    end
    for (j, name) in enumerate(("diagonal", "low-rank", "dense"))
        ratios = times[:, j] ./ times[:, 1]
        @printf("%-9s %6d steps  median %9.2f µs/step  paired × diagonal %.2f (IQR %.2f–%.2f)\n",
            name, arms[j].gradients, median(times[:, j]), median(ratios), quantile(ratios, 0.25), quantile(ratios, 0.75))
    end
end

diagonal = segment_arm(:diagonal, start)
lowrank = segment_arm(:lowrank, lowrank_args)
dense = dense_arm(lowrank_args)
@assert lowrank.depths == dense.depths && lowrank.gradients == dense.gradients
@assert isapprox(lowrank.positions, dense.positions; rtol=1e-8)
@printf("d = %d, k = %d, %d transitions, max_depth %d, %d Julia and %d BLAS threads\n",
    d, k, n, D, Threads.nthreads(), BLAS.get_num_threads())
measure((diagonal, lowrank, dense))
