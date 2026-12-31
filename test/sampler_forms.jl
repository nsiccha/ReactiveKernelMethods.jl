module SamplerForms

# Samplers against forms. For every shipped sampler this file tries each form
# the package can give a method, on one tiny problem, and records what
# happens: the form runs and agrees with the interpreter, or it is refused,
# with the error. The record is the tracked table `generated/sampler_forms.md`.
# The test fails where a cell computed here differs from the table, in either
# direction: a refusal that starts to work fails it as a new refusal does.
# Nothing here fixes a refusal.
#
# Write the table again with
#
#     RKM_UPDATE_SAMPLER_FORMS=1 RKM_PYTHON_TESTS=1 RK_JAX_PYTHON=<python with JAX> \
#         julia --project=test test/sampler_forms.jl
#
# Two parts need more than the default test environment and keep their
# tracked cells without it: running the emitted modules needs `RK_JAX_PYTHON`,
# and the SVI row, which BRM builds, runs where the other test of BRM's SVI
# iteration does (`brm_svi_iteration.jl`), under `RKM_PYTHON_TESTS`. Neither
# uses a GPU.
using Test
using LinearAlgebra: Cholesky, dot
using Random: Xoshiro
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelsCpp
using ReactiveKernels: @kernel
import JSON
include("claims_fixtures.jl")

const ROOT = pkgdir(ReactiveKernelMethods)
const TABLE = joinpath(ROOT, "generated", "sampler_forms.md")
const UPDATE = get(ENV, "RKM_UPDATE_SAMPLER_FORMS", "") == "1"
const PYTHON = get(ENV, "RK_JAX_PYTHON", "")
const WITH_SVI = haskey(ENV, "RKM_PYTHON_TESTS")
WITH_SVI && include("sampler_forms_svi.jl")

const ROWS = ("Metropolis", "HMC", "Riemannian HMC", "replica exchange pair", "NUTS", "NUTS from a stream",
    "MCLMC", "MCLMC tuning", "WarmupHMC warm-up", "SVI iteration")
const COLUMNS = (:prepared => "Julia, prepared", :jax => "JAX source", :jax_run => "JAX, run",
    :cpp => "C++ source", :kernel => "one kernel", :chains => "many chains, Julia",
    :jax_chains => "many chains, JAX", :evaluation => "one evaluation per call")

const HEADER = """
# Samplers against forms

Which forms each shipped sampler takes today, tried on one tiny problem.
`test/sampler_forms.jl` computes every cell and fails where one differs from
this file; its first lines say how to write the file again. A refusal is
recorded as it is.

The forms:

- **Julia, prepared**: `prepare_julia`, the compiled form that writes into the
  caller's buffers. One step is compared with the interpreter (`run!` or
  `run_resolved`).
- **JAX source**: `jax_source`, for NUTS also `jax_nuts_source`, and for a
  quorum method both `jax_source(method)` and the module with a resolved round.
- **JAX, run**: the emitted module run once on the CPU and compared with the
  interpreter.
- **C++ source**: `cpp_source`, for NUTS `nuts_cpp_source`. Nothing is compiled.
- **one kernel**: `resolved_kernel`, the whole method as one ReactiveKernels
  kernel.
- **many chains, Julia**: `quorum_state` and one round of `advance!` on two
  equal chains, compared with one chain.
- **many chains, JAX**: `jax.vmap` of the emitted transition over two equal
  chains, each compared with the interpreter.
- **one evaluation per call**: `nuts_advance_method`, prepared and compared
  with the interpreter, and `nuts_advance_kernel`. Each call advances a
  transition by one target evaluation.

The cells: `matches`, the form ran and agreed with the reference. `generated`
and `built`, the source or the kernel was made and nothing ran. `refused`,
making the form threw. `fails`, the form was made and running it threw.
`differs`, it ran and disagreed. `no entry`, the package offers no such form of
this sampler. `not tried`, a form exists and this file does not run it.
`no source`, there was nothing to run. `not run`, no session has computed the
cell yet: the row or the column needs a variable that was not set.

The targets: Metropolis, HMC, the replica exchange pair and NUTS take theirs
as ReactiveKernels kernels, so every form can contain it. NUTS takes its
variates as an input, so that Julia and JAX run the same transition. Julia,
C++ and the one kernel read them with graph kernels
(`nuts_randomness(:injected_graph)`). JAX reads them with the package's Python
functions (`:injected`) and takes the target kernel with its input types
declared: `jax_source` refuses a kernel input whose type is not declared, the
graph kernels' `key` included.
MCLMC and its tuning take such a kernel too. They draw inside the method from a
stream, a record of a key and a counter, which is an input and an output of
every form. The tuning's stages of 4, 15 and 8 steps are long enough for both
of its estimates.
NUTS from a stream draws its random numbers itself (`nuts_randomness(:stream)`).
The kernels of its draws declare their input types, so every form takes the
same method.
Riemannian HMC and the SVI iteration call Julia functions, bound again in JAX.
The warm-up's target is a Julia function, given as a ReactiveKernels kernel to
C++ and to the one kernel. Its random draws are kernels of the package
(`warmuphmc_randomness(:stream)`), so the target is the only function of the
host in a round. It is a quorum method, resolved for what a chain carries
between rounds: its sources, and the computed values the package asks to be
carried. One round is one step.

"""

# --- Cells --------------------------------------------------------------------

struct Cell
    status::String
    detail::String
end
Cell(status) = Cell(status, "")

# One line that is the same on every machine and in every session.
function clean(message)
    lines = split(strip(message), '\n')
    line = strip(replace(isempty(lines) ? "" : first(lines), ROOT => ".", '|' => '¦', r"\s+" => " "))
    line = replace(line, r"#+[0-9]+" => "#", r"0x[0-9a-fA-F]{4,}" => "0x…")
    length(line) > 200 ? first(line, 200) * "…" : String(line)
end
function failure(error)
    error isa InterruptException && rethrow()
    name, message = String(nameof(typeof(error))), clean(sprint(showerror, error))
    startswith(message, name) ? message : name * ": " * message
end

same(a::AbstractFloat, b::Real) = isapprox(a, b; rtol=1e-9, atol=1e-11, nans=true)
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(map(same, a, b))
same(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(same, a, b))
same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && same(values(a), values(b))
# A record that a JAX module returned: a dictionary, whose names have an order of their own, or a tuple.
same(a::NamedTuple, b::AbstractDict) = issetequal(String.(keys(a)), keys(b)) && all(n -> same(a[n], b[String(n)]), keys(a))
same(a::NamedTuple, b::Tuple) = same(values(a), b)
same(a::Cholesky, b::Cholesky) = same(a.L, b.L)
same(a, b) = a == b

function compared(names, reference, result)
    length(result) == length(names) ||
        return Cell("differs", "returns $(length(result)) values where the reference has $(length(names))")
    differing = unique!([String(n) for (n, a, b) in zip(names, reference, result) if !same(a, b)])
    isempty(differing) ? Cell("matches") : Cell("differs", "differs from the reference in " * join(differing, ", "))
end

# Make a form and say whether that worked.
function tried(build; built="built")
    try
        build()
        Cell(built)
    catch error
        Cell("refused", failure(error))
    end
end
# Make a form, run it, and compare what it returns with the reference.
function tried(build, run, names, reference)
    form = try
        build()
    catch error
        return Cell("refused", failure(error))
    end
    result = try
        run(form)
    catch error
        return Cell("fails", failure(error))
    end
    compared(names, reference, result)
end
# A cell for two forms: the first one's where both were made, and otherwise both fates.
function also(first::Cell, label, second::Cell)
    made = ("built", "generated", "matches")
    first.status in made && second.status in made && return first
    Cell(string(first.status, "; ", label, " ", second.status), join(filter(!isempty,
        [first.detail, isempty(second.detail) ? "" : label * ": " * second.detail]), "; "))
end

# --- The problem ----------------------------------------------------------------

# An anisotropic Gaussian in two dimensions; `control` is its diagonal precision.
@kernel forms_target(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
@kernel forms_density(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
end
const TARGET = PureKernel(forms_target; have=(:position, :control), want=(:logdensity, :gradient))
# The same kernel with its input types declared, as `jax_source` needs them in a NUTS method.
const TYPED_TARGET = PureKernel(forms_target; have=(:position, :control), want=(:logdensity, :gradient),
    types=(; position=Vector{Float64}, control=Vector{Float64}))
const DENSITY = PureKernel(forms_density; have=(:position, :control), want=:logdensity)

# The warm-up's `control` holds centering controls, so its target takes none.
@kernel forms_unit_target(position, control) = begin
    logdensity = -dot(position, position) / 2
    gradient = -position
end
const UNIT_TARGET = PureKernel(forms_unit_target; have=(:position, :control), want=(:logdensity, :gradient))
unit_gaussian(position, control) = (-dot(position, position) / 2, -position)
unit_gaussian!(gradient, position, control) = (gradient .= .-position; -dot(position, position) / 2)

# A replica's frame is the model's, scaled by `exp(control[1])`, in two dimensions.
@kernel forms_to_model(position, control) = begin
    model_position = position .* exp(control[1])
    log_jacobian = 2 * control[1]
end
@kernel forms_from_model(model_position, control) = begin
    position = model_position .* exp(-control[1])
end
@kernel forms_likelihood(model_position) = begin
    log_likelihood = -dot(model_position, model_position) / 2
end

const GEOMETRY_PYTHON = """
def target(position, control):
    return -jnp.dot(position, control * position) / 2, -(control * position)

def geometry(position, control):
    eye = jnp.eye(position.shape[0], dtype=position.dtype)
    metric = eye + jnp.outer(position, position)
    jacobian = eye[:, None, :] * position[None, :, None] + eye[None, :, :] * position[:, None, None]
    return metric, jacobian

bindings = dict(value_and_gradient=target, metric_and_jacobian=geometry)
"""

const QUORUM_JAX = "this file does not run a quorum module in JAX"

# --- A standard transition: a `SamplerTransition` ---------------------------------

function transition_cells(sampler; python="")
    reference = run!(sampler)
    names = keys(reference)
    cells = Dict{Symbol,Cell}(:chains => Cell("no entry"), :evaluation => Cell("no entry"))
    cells[:prepared] = tried(() -> prepare_julia(sampler),
        prepared -> (result = transition!(prepared); map(n -> result[n], names)), names, reference)
    source = Ref("")
    cells[:jax] = tried(() -> (source[] = jax_source(sampler)); built="generated")
    cells[:cpp] = tried(() -> cpp_source(sampler; name=:step); built="generated")
    cells[:kernel] = tried(() -> resolved_kernel(sampler))
    (; cells, job=(; source=source[], sampler.inputs, python, names, reference))
end

function metropolis_row()
    (; position, control) = start_point(2)
    transition_cells(metropolis_hastings(DENSITY; position, control, noise=[0.3, -0.2], uniform=0.5,
        scale=0.5, cached_logdensity=gaussian_density(position, control)))
end

function hmc_row()
    (; position, control) = start_point(2)
    transition_cells(hamiltonian_monte_carlo(TARGET; position, control, momentum=[0.3, -0.1], uniform=0.5,
        step_size=0.1, n_steps=4, inverse_mass=[1.0, 0.5], cached=gaussian(position, control)))
end

function mclmc_row()
    (; position, control) = start_point(2)
    transition_cells(mclmc_method(; value_and_gradient=TARGET, position, control, direction=[0.6, -0.8],
        rng=random_stream(5), step_size=0.2, decoherence_length=1.5))
end

function mclmc_tuning_row()
    (; position, control) = start_point(2)
    transition_cells(mclmc_tuning_method(; value_and_gradient=TARGET, position, control, rng=random_stream(5),
        step_size=0.2, n_step_size=4, n_scale=15, n_length=8))
end

function riemannian_row()
    (; position, control) = start_point(2)
    transition_cells(riemannian_hmc(gaussian, geometry; position, control, noise=[0.3, -0.1], uniform=0.5,
        step_size=0.05, n_steps=2, cached=gaussian(position, control)); python=GEOMETRY_PYTHON)
end

function replica_row()
    to_model = PureKernel(forms_to_model; have=(:position, :control), want=(:model_position, :log_jacobian))
    from_model = PureKernel(forms_from_model; have=(:model_position, :control), want=:position)
    likelihood = PureKernel(forms_likelihood; have=(:model_position,), want=:log_likelihood)
    transition_cells(replica_exchange_pair(likelihood, to_model, from_model; left=[-1.0, 0.4],
        right=[0.5, 0.2], left_control=[log(0.5)], right_control=[log(2.0)], beta_left=0, beta_right=1,
        uniform=0.5))
end

# --- A resolved program -------------------------------------------------------------

# A program on its prototypes: the entry values and what the interpreter returns.
function program_reference(program, prototypes)
    entry, names = Tuple(program.inputs), Tuple(program.outputs)
    arguments = map(n -> prototypes[n], entry)
    (; entry, names, arguments, reference=run_resolved(program, arguments...))
end

# The JAX source cell of a program and the job that runs its module.
function jax_job(run, jax; python="")
    source = Ref("")
    cell = tried(() -> (source[] = jax()); built="generated")
    cell, (; source=source[], inputs=NamedTuple{run.entry}(run.arguments), python, run.names, run.reference)
end

function program_cells(program, prototypes; gradient=nothing, oracle=nothing, python="",
        jax=() -> jax_source(program), cpp=() -> cpp_source(program, prototypes; name=:step))
    run = program_reference(program, prototypes)
    cells = Dict{Symbol,Cell}(:chains => Cell("no entry"), :evaluation => Cell("no entry"))
    cells[:prepared] = tried(() -> prepare_julia(program, prototypes; gradient),
        workspace -> transition!(workspace, map(destination, run.reference), oracle; inputs=run.arguments),
        run.names, run.reference)
    cells[:jax], job = jax_job(run, jax; python)
    cells[:cpp] = tried(cpp; built="generated")
    cells[:kernel] = tried(() -> resolved_kernel(program, prototypes))
    (; cells, job)
end

# One transition on supplied variates. Julia, C++ and the one kernel take the
# method that reads them with graph kernels, a closed method without a black
# box. `jax_source` refuses that method, because those kernels declare no type
# for `key`. The JAX cells take the same transition from the method that reads
# the variates with the package's Python functions, with a typed target.
function nuts_row()
    d, depth = 2, 3
    (; position, control) = start_point(d)
    rng = Xoshiro(71)
    logdensity, gradient = gaussian(position, control)
    key = (randn(rng, d), rand(rng, Bool, depth), rand(rng, (1 << depth) - 1), rand(rng, depth))
    entry = (; key, position, control, step_size=0.25, inverse_mass=[1.0, 0.5], max_depth=depth,
        logdensity, gradient)
    function variant(target, mode)
        method = reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc,
            randomness=nuts_randomness(mode))
        (; method, prototypes=reactive_nuts_prototypes(method; entry...),
           program=resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method)))
    end
    closed, replayed = variant(TARGET, :injected_graph), variant(TYPED_TARGET, :injected)
    row = program_cells(closed.program, closed.prototypes; jax=() -> "",
        cpp=() -> nuts_cpp_source(closed.method; entry...))
    played = program_reference(replayed.program, replayed.prototypes)
    # The two methods are one transition.
    @test played.names == row.job.names && same(played.reference, row.job.reference)
    row.cells[:jax], job = jax_job(played, () -> (jax_nuts_source(replayed.method);
        jax_source(replayed.program; prototypes=replayed.prototypes)))
    row.cells[:evaluation] = evaluation_cell()
    (; row.cells, job)
end

# The same transition one target evaluation at a time: the method for a Julia
# target, and the kernel for a target that is a kernel.
function evaluation_cell()
    case = advance_case(2; rule=:dynamichmc, metric=:diagonal)
    arguments = map(n -> case.prototypes[n], case.inputs)
    reference = run_resolved(case.program, arguments...)
    method = tried(() -> prepare_julia(case.program, case.prototypes; gradient=case.gradient),
        workspace -> transition!(workspace, map(destination, reference), case.oracle; inputs=arguments),
        case.outputs, reference)
    (; position, control) = start_point(2)
    logdensity, gradient = gaussian(position, control)
    kernel = tried(() -> nuts_advance_kernel(; value_and_gradient=TARGET, rule=:dynamichmc, metric=:diagonal,
        variates=replay_variates(Xoshiro(73), 2, 3, 2), position, logdensity, gradient, step_size=0.25,
        inverse_mass=[1.0, 0.5], control, max_depth=3))
    also(method, "nuts_advance_kernel", kernel)
end

# The transition that draws its random numbers from a chain's stream: one method for every form.
function nuts_stream_row()
    d, max_depth = 2, 3
    (; position, control) = start_point(d)
    logdensity, gradient = gaussian(position, control)
    randomness = nuts_randomness(:stream)
    entry = (; chain_key=17, transition=2, position, control, step_size=0.25, inverse_mass=[1.0, 0.5], max_depth,
        logdensity, gradient)
    method = reactive_nuts_method(; value_and_gradient=TYPED_TARGET, rule=:dynamichmc, randomness)
    program = resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method))
    prototypes = reactive_nuts_prototypes(method; entry...)
    row = program_cells(program, prototypes; jax=() -> (jax_nuts_source(method); jax_source(program; prototypes)),
        cpp=() -> nuts_cpp_source(method; entry...))
    # One target evaluation at a time.
    step = nuts_advance_method(; value_and_gradient=TYPED_TARGET, rule=:dynamichmc, randomness)
    names = nuts_advance_outputs(step)
    advance = resolve_method(step; valid=nuts_advance_inputs(step), outputs=names)
    start = nuts_advance_prototypes(step; entry...)
    arguments = map(n -> start[n], nuts_advance_inputs(step))
    reference = run_resolved(advance, arguments...)
    row.cells[:evaluation] = also(tried(() -> prepare_julia(advance, start),
        workspace -> transition!(workspace, map(destination, reference), nothing; inputs=arguments),
        names, reference), "nuts_advance_kernel",
        tried(() -> nuts_advance_kernel(; value_and_gradient=TYPED_TARGET, rule=:dynamichmc, randomness, entry...)))
    row
end

function svi_row()
    case = svi_case()
    program_cells(case.program, case.prototypes; python=SVI_PYTHON)
end

# --- A quorum method ----------------------------------------------------------------

# What a resolved round carries when the package names no entry: every source
# the first state holds, and the computed flags `jax_source(method, carried)`
# asks for.
function default_carried(method::QuorumMethod, start)
    sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
    names = Symbol[n for n in sources if ReactiveKernelMethods.isvalid(start, n)]
    sync = method.synchronize
    isnothing(sync) || append!(names, (method.synchronize_when, sync.inputs..., sync.outputs...))
    isnothing(method.between) || push!(names, method.between_when)
    Tuple(unique!(names))
end

# A value of every quantity that can be read in `state`, computed where it is not held.
function exemplars(state, graph)
    found = Pair{Symbol,Any}[]
    for q in graph.quantities
        try
            push!(found, q.name => deepcopy(read!(state, q.name)))
        catch error
            error isa InterruptException && rethrow()
        end
    end
    (; found...)
end

# `fresh()` is a chain's first state. One round is the method's body. The
# round is resolved once for `carried` and prepared with the package's
# prototypes, or with a value of every quantity where it supplies none.
function quorum_cells(method::QuorumMethod, fresh; carried=nothing, gradient=nothing, oracle=nothing,
        bindings=(;))
    graph = method.method.graph
    sources = Tuple(q.name for q in graph.quantities if q.kernel === nothing)
    start = fresh()
    carried = something(carried, default_carried(method, start))
    locals = Tuple(n for n in sources if n ∉ carried)
    values = map(n -> deepcopy(read!(start, n)), carried)
    after = fresh()
    run!(after, method.method)
    reference = map(n -> deepcopy(read!(after, n)), carried)
    # Read after `values` and `reference` are copied: computing a quantity changes no source.
    observed = isnothing(method.prototypes) ? merge(exemplars(start, graph), exemplars(after, graph)) : (;)
    prototypes = merge(observed, something(method.prototypes, (;)), NamedTuple{carried}(values))
    resolved = try
        resolve_method(method.method; valid=carried, outputs=carried, locals)
    catch error
        error isa InterruptException && rethrow()
        error
    end
    round() = resolved isa Exception ? throw(resolved) : resolved

    cells = Dict{Symbol,Cell}(:evaluation => Cell("no entry"), :jax_run => Cell("not tried", QUORUM_JAX),
        :jax_chains => Cell("not tried", QUORUM_JAX))
    cells[:prepared] = tried(() -> prepare_julia(round(), prototypes; gradient),
        workspace -> transition!(workspace, map(destination, values), oracle; inputs=values),
        carried, reference)
    cells[:jax] = also(tried(() -> jax_source(method); built="generated"), "resolved round",
        tried(() -> jax_source(method, carried); built="generated"))
    cells[:cpp] = tried(() -> cpp_source(round(), prototypes; name=:warmup_round, bindings); built="generated")
    cells[:kernel] = tried(() -> resolved_kernel(round(), prototypes; bindings))

    alone = fresh()
    advance!(quorum_state([alone], method), 1)
    one = map(n -> deepcopy(read!(alone, n)), carried)
    cells[:chains] = tried(() -> (chains = [fresh(), fresh()]; (chains, quorum_state(chains, method))),
        ((chains, carry),) -> (advance!(carry, 1);
            (map(n -> read!(chains[1], n), carried)..., map(n -> read!(chains[2], n), carried)...)),
        (carried..., carried...), (one..., one...))
    (; cells, job=nothing)
end

function warmup_row()
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding(unit_gaussian))
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8,
        max_tree_depth=3, segment_evaluations=8, segment_length=8, key=0)
    method = warmuphmc_method(; value_and_gradient=target, prototype, randomness=warmuphmc_randomness(:stream))
    fresh() = warmuphmc_state(method, prototype; key=11, position=[0.3, -0.4], inverse_mass=ones(2))
    quorum_cells(method, fresh; carried=warmuphmc_carried(method), gradient=:value_and_gradient,
        oracle=unit_gaussian!, bindings=(; value_and_gradient=UNIT_TARGET))
end

const BUILDERS = ("Metropolis" => metropolis_row, "HMC" => hmc_row, "Riemannian HMC" => riemannian_row,
    "replica exchange pair" => replica_row, "NUTS" => nuts_row, "NUTS from a stream" => nuts_stream_row,
    "MCLMC" => mclmc_row, "MCLMC tuning" => mclmc_tuning_row, "WarmupHMC warm-up" => warmup_row,
    "SVI iteration" => svi_row)

# --- Running the emitted modules ------------------------------------------------------

number(x::AbstractFloat) = repr(Float64(x))
flat(x::AbstractArray) = ndims(x) <= 1 ? vec(x) : vec(permutedims(x, ndims(x):-1:1))
dtype(::Type{Bool}) = "bool"
dtype(::Type{T}) where {T<:Integer} = "int$(8sizeof(T))"
dtype(::Type{T}) where {T<:AbstractFloat} = "float$(8sizeof(T))"
wire(x::Bool) = Dict("k" => "bool", "v" => x)
wire(x::Integer) = Dict("k" => "int", "v" => Int(x))
wire(x::AbstractFloat) = Dict("k" => "float", "v" => number(x))
wire(x::Tuple) = Dict("k" => "tuple", "v" => Any[wire(v) for v in x])
wire(x::NamedTuple) = Dict("k" => "record", "v" => Dict(String(n) => wire(v) for (n, v) in pairs(x)))
wire(x::AbstractArray{T}) where {T<:Union{Bool,Integer}} =
    Dict("k" => "array", "dtype" => dtype(T), "shape" => collect(size(x)), "v" => collect(flat(x)))
wire(x::AbstractArray{T}) where {T<:AbstractFloat} =
    Dict("k" => "array", "dtype" => dtype(T), "shape" => collect(size(x)), "v" => map(number, flat(x)))
wire(x) = throw(ArgumentError("no Python form of a $(typeof(x))"))

function unwire(x)
    x["k"] == "tuple" && return Tuple(map(unwire, x["v"]))
    x["k"] == "record" && return Dict{String,Any}(n => unwire(v) for (n, v) in x["v"])
    shape = Tuple(Int(n) for n in x["shape"])
    values = startswith(x["dtype"], "float") ? Float64[parse(Float64, v) for v in x["v"]] :
        x["dtype"] == "bool" ? Bool[v for v in x["v"]] : Int[v for v in x["v"]]
    isempty(shape) && return only(values)
    length(shape) == 1 ? values : permutedims(reshape(values, reverse(shape)), length(shape):-1:1)
end

# One chain's outputs, or every chain's, against the reference.
function jax_cell(outcome, names, reference)
    haskey(outcome, "error") && return Cell("fails", clean(outcome["error"]))
    chains = outcome["ok"] isa AbstractVector ? outcome["ok"] : [outcome["ok"]]
    cell = Cell("matches")
    for chain in chains
        result = try
            map(n -> unwire(chain[String(n)]), names)
        catch error
            return Cell("fails", failure(error))
        end
        cell = compared(names, reference, result)
        cell.status == "matches" || return cell
    end
    cell
end

# Run every emitted module in one Python process on the CPU.
function jax_runs!(cells, jobs)
    mktempdir() do directory
        rows, sent = Any[], Any[]
        for (label, job) in jobs
            name = "form_" * replace(lowercase(label), r"[^a-z0-9]+" => "_")
            path = joinpath(directory, name * ".py")
            write(path, job.source)
            try
                inputs = Dict(String(n) => wire(v) for (n, v) in pairs(job.inputs))
                push!(rows, Dict("name" => name, "module" => path, "python" => job.python, "inputs" => inputs))
                push!(sent, (name, label, job))
            catch error
                cells[(label, :jax_run)] = cells[(label, :jax_chains)] = Cell("fails", failure(error))
            end
        end
        specification, results = joinpath(directory, "specification.json"), joinpath(directory, "results.json")
        write(specification, JSON.json(Dict("python" => joinpath(ROOT, "python"), "rows" => rows)))
        run(setenv(`$PYTHON $(joinpath(@__DIR__, "sampler_forms.py")) $specification $results`,
            merge(ENV, Dict("JAX_PLATFORMS" => "cpu"))))
        outcomes = JSON.parse(read(results, String))
        for (name, label, job) in sent, (column, call) in (:jax_run => "single", :jax_chains => "chains")
            outcome = outcomes[name][call]
            haskey(outcome, "error") && (outcome["error"] = replace(outcome["error"], directory => "."))
            cells[(label, column)] = jax_cell(outcome, job.names, job.reference)
        end
    end
    cells
end

# --- The table ------------------------------------------------------------------------

# Every cell this session can compute, by row and column key.
function compute()
    cells = Dict{Tuple{String,Symbol},Cell}()
    jobs = Any[]
    for (label, build) in BUILDERS
        label == "SVI iteration" && !WITH_SVI && continue
        # A sampler that cannot be built, or whose reference fails, is an error here, not a cell.
        @testset "$label" begin
            seconds = @elapsed row = build()
            println("sampler_forms: ", label, " (", round(seconds; digits=1), " s)")
            flush(stdout)
            for (column, cell) in row.cells
                cells[(label, column)] = cell
            end
            if !isnothing(row.job) && cells[(label, :jax)].status == "refused"
                cells[(label, :jax_run)] = cells[(label, :jax_chains)] = Cell("no source")
            elseif !isnothing(row.job)
                push!(jobs, label => row.job)
            end
            @test Set(keys(row.cells)) ⊆ Set(first.(COLUMNS))
        end
    end
    isempty(PYTHON) || isempty(jobs) || @testset "emitted modules in Python" begin
        seconds = @elapsed jax_runs!(cells, jobs)
        println("sampler_forms: emitted modules in Python (", round(seconds; digits=1), " s)")
    end
    cells
end

function render(table)
    notes = String[]
    io = IOBuffer()
    print(io, HEADER)
    println(io, "| sampler | ", join(last.(COLUMNS), " | "), " |")
    println(io, "|", repeat("---|", length(COLUMNS) + 1))
    for row in ROWS
        fields = map(COLUMNS) do (column, _)
            cell = table[(row, column)]
            isempty(cell.detail) && return cell.status
            cell.detail in notes || push!(notes, cell.detail)
            string(cell.status, " [", findfirst(==(cell.detail), notes), "]")
        end
        println(io, "| ", row, " | ", join(fields, " | "), " |")
    end
    isempty(notes) || println(io, "\n## Notes")
    for (i, note) in enumerate(notes)
        println(io, "\n[", i, "] ", note)
    end
    String(take!(io))
end

function parse_table(text)
    lines = split(text, '\n')
    notes = Dict{String,String}()
    for line in lines
        m = match(r"^\[([0-9]+)\] (.*)$", line)
        isnothing(m) || (notes[m[1]] = m[2])
    end
    table = Dict{Tuple{String,Symbol},Cell}()
    for line in lines
        startswith(line, "| ") && endswith(line, " |") || continue
        fields = split(chop(line; head=2, tail=2), " | ")
        length(fields) == length(COLUMNS) + 1 && first(fields) in ROWS || continue
        for ((column, _), field) in zip(COLUMNS, fields[2:end])
            m = match(r"^(.*) \[([0-9]+)\]$", field)
            table[(String(first(fields)), column)] =
                isnothing(m) ? Cell(String(field)) : Cell(String(m[1]), get(notes, m[2], ""))
        end
    end
    table
end

tracked() = isfile(TABLE) ? parse_table(read(TABLE, String)) : Dict{Tuple{String,Symbol},Cell}()
complete(table) = Dict((row, column) => get(table, (row, column), Cell("not run"))
    for row in ROWS for (column, _) in COLUMNS)

@testset "samplers against forms: the tracked table" begin
    # The table's own text survives a round trip.
    sample = complete(Dict(("HMC", :cpp) => Cell("refused", "ArgumentError: a ¦ b [3]"),
        ("NUTS", :kernel) => Cell("refused", "ArgumentError: a ¦ b [3]"), ("NUTS", :jax) => Cell("generated"),
        ("SVI iteration", :evaluation) => Cell("fails; other refused", "one; other: two")))
    @test parse_table(render(sample)) == sample

    computed = compute()
    if UPDATE
        mkpath(dirname(TABLE))
        write(TABLE, render(complete(merge(tracked(), computed))))
    end
    table = tracked()
    for row in ROWS, (column, title) in COLUMNS
        haskey(computed, (row, column)) || continue
        @test (row, title, computed[(row, column)]) == (row, title, get(table, (row, column), Cell("not in the table")))
    end
    # The header, the order and the notes are the file's too.
    @test isfile(TABLE) && read(TABLE, String) == render(complete(merge(table, computed)))
    isempty(PYTHON) && @test_skip "set RK_JAX_PYTHON to run the emitted modules"
    WITH_SVI || @test_skip "set RKM_PYTHON_TESTS to try the SVI iteration, which BRM builds"
end

end
