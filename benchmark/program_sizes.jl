# The size of each program the package builds against its method's, and the
# text of one program that doubles with every branch of a round.
#
# `resolve_method` schedules a method as a program. A read that only some
# paths can answer is answered by a copy of what follows a branch or a loop,
# where no other answer applies, and a row of such branches multiplies the
# copies. `program_notes` reports a program of more than four times its
# method as `:larger_than_method`. No test holds that for the warm-ups, the
# NUTS programs, MCLMC, L-BFGS or Pathfinder. This prints two tables.
#
# 1. For each method below: the instructions of its scheduled program, those
#    of its method, and their ratio. For a program of more than 1.5 times
#    its method it says which pass made the schedule: the one that avoids
#    copies, or the one with copies alone.
# 2. For the round of `k` branches that test/resolve_method.jl calls
#    `:holder`: the same numbers for `k` from 1 to 6, without a loop and in
#    one, and the texts of the method and of its program in a loop for `k` of
#    2 and 3. In a loop that test holds 20, 35, 58, 97, 168 and 303
#    instructions: the program doubles with every branch. Each part `j` has a
#    state `x_j` that a branch updates, and `h` is one pure equation over all
#    of them, read before the row of branches and after it.
#
# The methods of the first table are built as the tests build them: by
# test/claims_fixtures.jl, which this file includes, and as in
# test/resolver_methods.jl, test/mclmc.jl, test/lbfgs_method.jl,
# test/pathfinder_method.jl and test/pathfinder_start.jl. The stochastic
# variational iteration is not among them: its kernels come from
# BayesianRegressionModels.
#
# It builds methods and schedules them: no step, no chain, no fit and no
# process of its own. A row that cannot be built prints its error, and the
# other rows still print. Run it in an environment that has the package,
# DifferentiationInterface and Enzyme, which the fixtures load for the warm-up
# that adapts its centring, or include it where the three are loaded:
#   julia --startup-file=no --project=<environment> benchmark/program_sizes.jl
module ProgramSizes

using LinearAlgebra: Symmetric, dot, normalize
using ReactiveKernelMethods
import ReactiveKernelMethods as RKM
using ReactiveKernelMethods.ReactiveKernels: @kernel

# The shipped samplers on one small Gaussian, from public constructors.
include(joinpath(@__DIR__, "..", "test", "claims_fixtures.jl"))

const D = 5
const WIDTH = 58

# --- What a row prints ------------------------------------------------------

brief(err) = first(split(sprint(showerror, err), '\n'))

# Which pass scheduled a program. For a list of inputs that was read off a
# schedule (`nuts_inputs`, `nuts_segment_inputs`, `nuts_advance_inputs`),
# `resolve_method` takes that kept schedule and makes none of its own, and a
# schedule made for the list alone can take a copy more. So the kept one is
# asked first: the row's list is the newest when this runs, so it is still
# kept. Any other method is scheduled once more. Either way this is the pass
# of the first schedule: where `resolve_method` took a repeat back and
# scheduled anew, the program is from a later round.
function pass(program, method)
    try
        kept = RKM._kept_schedule(method, program.inputs, program.outputs)
        found = isnothing(kept) ? RKM._resolve_schedule(method, program.inputs, program.outputs) : kept
        found.copies_alone ? "scheduled with copies alone" : "scheduled by the pass that avoids copies"
    catch err
        "the pass is not known: " * brief(err)
    end
end

# `build()` returns the scheduled program and the `MethodSpec` it was scheduled from.
function report(name, build)
    try
        program, method = build()
        large, small = RKM._program_size(program).instructions, RKM._method_size(method.body)
        ratio = small == 0 ? NaN : large / small
        note = ratio > 4 ? "  larger_than_method, " * pass(program, method) :
            ratio > 1.5 ? "  " * pass(program, method) : ""
        println("program_sizes: ", rpad(name, WIDTH), lpad(large, 6), " /", lpad(small, 6),
            lpad(round(ratio; digits=2), 7), note)
        (; program, method)
    catch err
        println("program_sizes: ", rpad(name, WIDTH), " not built: ", brief(err))
        nothing
    end
end

of_transition(transition) = (getfield(transition, :program), getfield(transition, :method))
of_case(case) = (case.program, case.method)

# --- The first table's methods ----------------------------------------------

# The NUTS segment that reads no log density and no gradient on the way in
# (`nuts_segment_inputs(method; cached=false)`), as test/resolver_methods.jl
# schedules it.
function lean_segment(rule)
    method = nuts_segment_method(; value_and_gradient=native_target(), rule, metric=:diagonal)
    inputs, outputs = nuts_segment_inputs(method; cached=false), nuts_segment_outputs(method)
    (resolve_method(method; valid=inputs, outputs), method)
end

# The step-size search has two rules of its own, DynamicHMC's and
# PreWarmupHMC's. It is scheduled as the fixtures' `search_case` schedules
# it, without the prototypes, which a schedule does not read.
function search_of(rule)
    method = nuts_step_size_search_method(; value_and_gradient=native_target(), rule)
    program = resolve_method(method; valid=nuts_step_size_search_inputs(method),
        outputs=nuts_step_size_search_outputs(method), locals=nuts_step_size_search_locals(method))
    (program, method)
end

# A round of a warm-up as a chain runs it: what it carries in is what it carries out.
round_of(case) = (warmup_round(case).program, case.method.method)

# `dense_round` of the fixtures, with its method.
function dense_round_of(d)
    precision = 0.5 .+ rand(Xoshiro(61 + d), d)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, _) -> gaussian(q, precision)))
    prototype = fixed_dense_prototype(Float64, d; segment_evaluations=5, n_draws=12, warmup=40, max_tree_depth=4)
    method = fixed_dense_method(; value_and_gradient=target, prototype)
    carried = warmuphmc_carried(method)
    scratch = Tuple(q.name for q in method.method.graph.quantities if isnothing(q.kernel) && q.name ∉ carried)
    (resolve_method(method.method; valid=carried, outputs=carried, locals=scratch), method.method)
end

# The Gaussian of test/mclmc.jl as a Julia function; `curvature` is its control.
const SCALES = [0.5, 1.0, 1.0, 2.0, 2.0]
const CURVATURE = Matrix(inv(Symmetric([SCALES[i] * 0.6^abs(i - j) * SCALES[j] for i in 1:D, j in 1:D])))
const START = [0.3, -0.8, 0.5, 1.2, -1.5]
const DIRECTION = normalize([1.0, -2.0, 0.5, 1.5, -1.0])
joint(q, curvature) = (-dot(q, curvature * q) / 2, -(curvature * q))

mclmc_step(cached) = mclmc_method(; value_and_gradient=joint, control=CURVATURE, position=START,
    direction=DIRECTION, rng=random_stream(0), step_size=0.1, decoherence_length=sqrt(D), cached)
mclmc_tuning() = mclmc_tuning_method(; value_and_gradient=joint, control=CURVATURE, position=START,
    rng=random_stream(0), n_step_size=2, n_scale=2, n_length=2, step_size=0.4)

# The fixtures' Gaussian takes its diagonal precision as the control.
optimised(constructor; settings...) =
    constructor(; value_and_gradient=gaussian, position=zeros(D), control=fill(1.0, D), settings...)

function first_table()
    println("program_sizes: instructions of the scheduled program / of its method, and their ratio")
    report("Metropolis", () -> of_transition(metropolis_case(D).sampler))
    report("HMC, diagonal metric", () -> of_transition(hmc_case(D).sampler))
    report("HMC, dense metric", () -> of_transition(hmc_case(D; dense=true).sampler))
    report("Riemannian HMC", () -> of_transition(riemannian_case(D).sampler))
    for rule in (:dynamichmc, :stan, :blackjax)
        report("NUTS transition, $rule", () -> of_case(nuts_case(D; rule)))
        report("NUTS leaf step, $rule", () -> of_case(advance_case(D; rule, metric=:diagonal)))
        report("NUTS segment with cached values, $rule", () -> of_case(segment_case(D; rule, metric=:diagonal)))
        report("NUTS segment without cached values, $rule", () -> lean_segment(rule))
    end
    for rule in (:dynamichmc, :prewarmuphmc)
        report("NUTS step-size search, $rule", () -> search_of(rule))
    end
    report("NUTS transition, dynamichmc, dense metric", () -> of_case(nuts_case(D; rule=:dynamichmc, dense=true)))
    report("NUTS segment with cached values, dynamichmc, low rank", () ->
        of_case(segment_case(D; rule=:dynamichmc, metric=:lowrank)))
    report("WarmupHMC's warm-up, a round", () -> round_of(warmup_case(D)))
    report("WarmupHMC's warm-up with adaptive centring, a round", () -> round_of(framed_warmup_case(D)))
    report("chain with a fixed dense metric, a round", () -> dense_round_of(D))
    report("MCLMC step, target's value given", () -> of_transition(mclmc_step(joint(START, CURVATURE))))
    report("MCLMC step, no value given", () -> of_transition(mclmc_step(nothing)))
    report("MCLMC tuning", () -> of_transition(mclmc_tuning()))
    report("L-BFGS", () -> of_transition(optimised(lbfgs_method)))
    report("finite start", () -> of_transition(optimised(finite_start_method; rng=random_stream(0))))
    report("Pathfinder", () -> of_transition(optimised(pathfinder_method; rng=random_stream(0))))
    report("a chain's start from Pathfinder", () ->
        of_transition(optimised(pathfinder_start_method; rng=random_stream(0))))
    report("importance resampling", () ->
        of_transition(importance_resampling_method(; log_ratios=zeros(4), rng=random_stream(0))))
    report("ESS and R-hat", () -> of_transition(ess_rhat_method(; draws=zeros(2, 8), counted=[true, true])))
    nothing
end

# --- The second table: a round of `k` branches ------------------------------

@kernel sum_of_six(u1, u2, u3, u4, u5, u6) = begin
    result = u1 + u2 + u3 + u4 + u5 + u6
end

# `row(:holder, k, looped)` of test/resolve_method.jl, without its record of
# calls. For each part `j` a Boolean `c_j` is computed from the part's mask
# `m_j`, and under `if c_j` the part's state `x_j` is stepped and `e` takes
# it. Before the row each part's terms `t_j` are computed, and after it the
# shared state `g` takes them. `h` is one pure equation over every `x_j`,
# filled up to six inputs by stored values `z_j`. It is read before the row
# and after it.
function holder(k, looped)
    x(j) = Symbol(:x, j)
    m(j) = Symbol(:m, j)
    t(j) = Symbol(:t, j)
    c(j) = Symbol(:c, j)
    z(j) = Symbol(:z, j)
    black_box(name, f) = BlackBoxKernel(name; native=NativeBinding(f))
    update(target, sources...) =
        Transition(target, black_box(Symbol(:to_, target), (args...) -> (3 * sum(args) + 1) % 1000), sources)
    total = PureKernel(sum_of_six; have=(:u1, :u2, :u3, :u4, :u5, :u6), want=:result)
    quantities = Quantity.([:g, :e, :T, :history, :out])
    for j in 1:k
        append!(quantities, Quantity.([x(j), m(j), t(j), c(j)]))
    end
    append!(quantities, [Quantity.(z.(k+1:6)); Quantity(:h, (x.(1:k)..., z.(k+1:6)...), total)])
    ahead, parts = Any[update(:out, :h, :g)], Any[]
    for j in 1:k
        push!(ahead, update(t(j), :g, x(j), m(j)))
    end
    for j in 1:k
        push!(parts, Transition(c(j), black_box(c(j), mask -> mask > 0), (m(j),)),
            Choose(c(j), Sequence(update(x(j), x(j), t(j)), update(:e, :e, x(j))), Sequence()))
    end
    iteration = Sequence(ahead..., parts..., update(:out, :h, :g), update(:g, :g, t.(1:k)...))
    method = MethodSpec(MethodGraph(quantities), looped ? Repeat(:T, iteration) : iteration)
    valid = (:g, :e, :T, :history, :out, x.(1:k)..., m.(1:k)..., z.(k+1:6)...)
    program = resolve_method(method; valid, outputs=(:g, :e, :out, x.(1:k)...), locals=(t.(1:k)..., c.(1:k)...))
    (program, method)
end

function second_table()
    println("program_sizes: a round of k branches with one pure equation over what each arm writes, ",
        "read before the row and after it")
    built = Dict{Int,Any}()
    for looped in (false, true), k in 1:6
        found = report(string(looped ? "in a loop" : "without a loop", ", k = ", k), () -> holder(k, looped))
        looped && (built[k] = found)
    end
    for k in (2, 3)
        found = get(built, k, nothing)
        isnothing(found) && continue
        println("program_sizes: the method in a loop, k = ", k)
        println(method_text(found.method))
        println("program_sizes: its scheduled program, k = ", k)
        println(program_text(found.program))
    end
    nothing
end

function main()
    seconds = @elapsed begin
        first_table()
        second_table()
    end
    println("program_sizes: ", round(seconds; digits=1), " s for both tables, with what they compiled")
end

end # module

ProgramSizes.main()
