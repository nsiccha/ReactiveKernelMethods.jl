module ClaimsGuards

# Four guards read from the sources. The first two each start from the
# exceptions recorded on the day they were written and fail when that list
# grows. An entry that no longer applies is printed, not failed, so a branch
# that removes exceptions passes; delete the entry when you see the line. The
# third and fourth require exact matches. A further
# guard, on what the emitters pass on whole, is in `claims_samplers.jl`, which
# prepares the samplers anyway.
#
# 1. `python/` holds host code. A module there that computes with JAX is
#    either generated or on the recorded list.
# 2. `src/` and `ext/` use ReactiveKernels through its exported and documented
#    names, except for the recorded private names and field reads. A name
#    that only a later ReactiveKernels has is recorded as well, and is taken
#    under a static test of that name.
# 3. The main module names no printer in code. An extension may name a
#    printer only if it loads with it.
# 4. The form that calls an update in a lowered text is made by one function,
#    and every function that takes one apart is on the list.
using Test, TOML
import ReactiveKernels
import ReactiveKernelMethods as RKM
include("claims_scan.jl")

const ROOT = pkgdir(RKM)
shrinks(what, entries) = isempty(entries) || println("claims_guards: ", what, " can shrink by ", entries)

# --- 1. Numerics in python/ ---------------------------------------------------

# JAX names that move, describe, batch or compile values computed elsewhere.
# An entry ending in a period covers every name below it.
const HOST_JAX = (
    # configuration, devices and synchronization
    "jax.__version__", "jax.config.", "jax.default_backend", "jax.default_device", "jax.devices",
    "jax.device_put", "jax.device_get", "jax.block_until_ready", "jax.copy_to_host_async",
    "jax.effects_barrier", "jax.debug.callback", "jax.enable_x64",
    # types, shapes and errors
    "jax.Array", "jax.ShapeDtypeStruct", "jax.eval_shape", "jax.dtypes.", "jax.errors.",
    "jnp.float64", "jnp.int32", "jnp.int64", "jnp.int_", "jnp.bool_", "jnp.result_type",
    # containers, and compiling or batching a function defined elsewhere
    "jax.tree.", "jax.tree_util.", "jax.jit", "jax.vmap", "jnp.asarray", "jnp.stack",
    # keys as stored data
    "jax.random.key", "jax.random.key_data", "jax.random.key_impl", "jax.random.wrap_key_data",
    # a function's runtime checks returned as a value: the function is defined elsewhere
    "jax.experimental.checkify", "jax.experimental.checkify.",
)

# The modules of `python/` that compute with JAX today: what each computes,
# and every JAX name outside `HOST_JAX` it uses.
const PYTHON_NUMERICS = Dict(
    "rkm_bundle.py" => (computes="differentiates an exported model's log density to give a method its " *
            "value-and-gradient target, and fills the position of a Pathfinder start whose paths draw their " *
            "own points with zeros",
        names=["jax.value_and_grad", "jnp.zeros"]),
    "rkm_checks.py" => (computes="reduces the runtime checks an emitted program returns to one flag, failed in " *
            "any lane or not, for the host to raise on, and runs the two arms of a branch around the target, " *
            "selecting each lane's results and tangents; it computes nothing of a method",
        names=["jax.core.Tracer", "jax.core.eval_jaxpr", "jax.custom_batching.custom_vmap",
            "jax.custom_derivatives.SymbolicZero", "jax.custom_derivatives.zero_from_primal", "jax.custom_jvp",
            "jax.jvp", "jax.lax.cond", "jax.make_jaxpr", "jnp.any", "jnp.inexact", "jnp.issubdtype",
            "jnp.logical_or", "jnp.where", "jnp.zeros", "jnp.zeros_like"]),
    "rkm_fits.py" => (computes="derives each chain's key by folding the seed, fit, chain and purpose into one key",
        names=["jax.random.fold_in"]),
    "rkm_lanes.py" => (computes="schedules chains on lanes: evaluates a refilled lane's start density and " *
            "gradient, and merges lane states under masks and padded row indices",
        names=["jax.value_and_grad", "jnp.arange", "jnp.where"]),
    "rkm_nuts.py" => (computes="turns a scalar log density into a value-and-gradient target with one pullback",
        names=["jax.lax.optimization_barrier", "jax.lax.platform_dependent", "jax.vjp", "jnp.ones_like"]),
    "rkm_nuts_random.py" => (computes="draws a NUTS transition's variates: the momentum (for a dense metric " *
            "through a Cholesky factor it caches between metric updates), doubling directions and proposal choices",
        names=["jax.custom_batching.custom_vmap", "jax.lax.Precision.HIGHEST", "jax.lax.cond",
            "jax.random.bernoulli", "jax.random.fold_in", "jax.random.normal", "jax.random.split",
            "jax.scipy.linalg.cholesky", "jax.scipy.linalg.solve_triangular", "jnp.any", "jnp.broadcast_to",
            "jnp.dot", "jnp.eye", "jnp.sqrt", "jnp.where"]),
    "rkm_replica.py" => (computes="runs replica exchange: one HMC step per temperature on a fresh target " *
            "evaluation, which a chain at a point that HMC cannot start from sits out, the log likelihood that an " *
            "exchange reads, with NaN and Inf as -Inf, and even-odd pair swaps with label and visit bookkeeping",
        names=["jax.lax.cond", "jax.lax.scan", "jax.random.fold_in", "jax.random.split", "jax.random.uniform",
            "jax.value_and_grad", "jnp.all", "jnp.arange", "jnp.inf", "jnp.isfinite", "jnp.minimum", "jnp.tile",
            "jnp.where", "jnp.zeros", "jnp.zeros_like"]),
    "rkm_stream.py" => (computes="a stream's key as a 64-bit integer, the key that ReactiveKernels' " *
            "`random_fold` gives for it, for a dense chain's second key, and the key's two words as a typed JAX " *
            "key, for the keys that a round of a `Float32` module computes",
        # ReactiveKernels gives Python no function for the fold. `test/warmup_draws.jl` holds the two together.
        names=["jax.extend.random.threefry_2x32", # the block that the fold is, JAX's own
            "jax.lax.bitcast_convert_type",    # a signed key as unsigned bits, and the block's bits as a key
            "jnp.uint64",                      # those bits, which are shifted into words without a sign
            "jnp.uint32"]),                    # the two words of a key and of a counter, as the block takes them
    "rkm_svi.py" => (computes="BRM's SVI optimizer around the emitted kernels: centring transforms with their " *
            "tangents, the carried density terms, Newton re-optimization of unit copies, the loading update " *
            "and the optimizer's loop",
        names=["jax.custom_jvp", "jax.lax.cond", "jax.lax.fori_loop", "jax.lax.map", "jax.lax.scan",
            "jax.value_and_grad", "jax.vjp", "jnp.all", "jnp.any", "jnp.arange", "jnp.argmax", "jnp.array",
            "jnp.atleast_1d", "jnp.concatenate", "jnp.dot", "jnp.empty", "jnp.full_like", "jnp.isfinite",
            "jnp.isnan", "jnp.log", "jnp.maximum", "jnp.moveaxis", "jnp.ndim", "jnp.pad", "jnp.reshape",
            "jnp.sum", "jnp.tril", "jnp.vdot", "jnp.where", "jnp.zeros", "jnp.zeros_like"]),
    "rkm_svi_fields.py" => (computes="Vecchia field conditionals for SVI: correlation matrices from an emitted " *
            "kernel, one solve per active geometry, whitening, and the pullback to the length scales",
        names=["jax.jacfwd", "jax.lax.cond", "jax.lax.map", "jax.lax.scan", "jnp.all", "jnp.append",
            "jnp.arange", "jnp.array", "jnp.concatenate", "jnp.diag", "jnp.dot", "jnp.empty", "jnp.eye",
            "jnp.isfinite", "jnp.log", "jnp.max", "jnp.maximum", "jnp.moveaxis", "jnp.searchsorted",
            "jnp.sum", "jnp.tril", "jnp.where", "jnp.zeros", "jnp.zeros_like"]),
    "rkm_svi_sweep.py" => (computes="learned Vecchia field centring for SVI: per-row solves with their " *
            "derivatives, the joint point of all readers, the field map and its reverse sweep",
        names=["jax.jvp", "jax.lax.cond", "jax.lax.dynamic_slice_in_dim", "jax.lax.map", "jax.lax.scan",
            "jax.linearize", "jax.value_and_grad", "jnp.all", "jnp.append", "jnp.arange", "jnp.array",
            "jnp.concatenate", "jnp.empty", "jnp.eye", "jnp.isfinite", "jnp.sum", "jnp.where", "jnp.zeros",
            "jnp.zeros_like"]),
    "rkm_warmuphmc.py" => (computes="the warm-up's keys and halo uniforms: per-transition key folds, " *
            "the kind of a given key, the stream of a typed key as a module of either " *
            "precision reads it, an input filled with one value, and the momentum of a replayed tape",
        names=["jax.random.fold_in", "jax.random.uniform", "jnp.full", "jnp.sqrt",
            # `_key_kind` and `_check_key` refuse a key of the other kind by name. They read types, not numbers.
            "jnp.issubdtype",                  # whether a key's type is JAX's key type or an integer type
            "jnp.integer",                     # the integer types it is compared with
            "jnp.ndim",                        # one integer is a stream's key, two are a JAX key's raw words
            # `key_stream` asks which precision the module has that reads the stream. It reads a type.
            "jnp.dtype",                       # the precision as a type, whatever form it was given in
            "jnp.float32",                     # the precision whose module holds the typed key itself
            # For the other precision it joins the typed key's two words to the one integer that a stream's key is.
            "jnp.uint64",                      # the words, which are shifted and joined without a sign
            "jax.lax.bitcast_convert_type"]),  # the joined bits as a signed key
)

@testset "python/ computes with JAX only in the recorded modules" begin
    # The scan sees a use and ignores comments, strings and attributes of other objects.
    @test jax_vocabulary("""
        import jax
        import jax.numpy as jnp
        from jax.scipy.linalg import cholesky
        '''jax.lax.scan in a docstring'''
        x = jnp.sum(y)  # jnp.dot in a comment
        z = "jax.lax.cond in a string"
        w = jax.vmap(lambda a: cholesky(a))(self.jax.fake(x))
        """) == ["jax.scipy.linalg.cholesky", "jax.vmap", "jnp.sum"]
    directory = joinpath(ROOT, "python")
    modules = filter(endswith(".py"), readdir(directory))
    @test length(modules) >= length(PYTHON_NUMERICS)
    for file in modules
        text = read(joinpath(directory, file), String)
        python_generated(text) && continue
        computed = computed_with(jax_vocabulary(text), HOST_JAX)
        recorded = haskey(PYTHON_NUMERICS, file) ? PYTHON_NUMERICS[file].names : String[]
        @test (file, setdiff(computed, recorded)) == (file, String[])
        shrinks("PYTHON_NUMERICS[\"$file\"]", setdiff(recorded, computed))
    end
    shrinks("PYTHON_NUMERICS", setdiff(keys(PYTHON_NUMERICS), modules))
end

# --- 2. ReactiveKernels private names -------------------------------------------

# Private names of ReactiveKernels, with the number of places `src/` and `ext/`
# name each. A name is private when it is not exported and either starts with
# an underscore, whatever docstring it has, or is not documented. A submodule
# is documented by its own docstring: see `documented`. A name taken from a
# submodule (`ReactiveKernels.Procedures.name`, or through an alias such as
# `const Procedures = ReactiveKernels.Procedures` or an import of the
# submodule) is asked of that submodule and would stand here as
# `Symbol("Procedures.name")`. None is private today.
const RK_PRIVATE = Dict(
    :ADDerivativeKernel => 1, :_GatherStep => 1, :_KernelOmittedArgument => 1, :_KernelPreparedChild => 1,
    :_KernelSignatureCallable => 2, :_KernelSource => 2, :_KernelSourceOp => 1, :_KernelSplit => 1,
    :_MatMulStep => 1, :_MaterializeStep => 1, :_constructor_closure => 1,
    :_kernel_bind_call => 2, :_kernel_call_formals => 1, :_kernel_eval_construction => 1, :_kernel_eval_definition => 1,
    :_native_mul => 1,
    # `_julia_math_step`, which writes a copy that ReactiveKernels put in straight into the result.
    :_owned_copy => 1,
    :_recipe_source_names => 4, :_record_struct => 3, :_source_captures => 2, :_source_record => 2,
    # `_traced_example` checks whether a positional or keyword method has a
    # recorded @traceable body before inferring its result on array inputs.
    :_traceable_source => 1, :_traceable_keyword_source => 1,
    # `_written_names`, which asks the check of writes about a text in the author's words.
    :_written_values => 1,
    :_stable_generated_name => 1, :kernel_sourceop_form => 2,
)

# Names that `src/` and `ext/` take from ReactiveKernels only where it has
# them, with the number of places. ReactiveKernels gained such a name after
# the version that `[compat]` starts at, so the ReactiveKernels of a test run
# may lack it. Each place stands in the first arm of
# `@static if isdefined(ReactiveKernels, :name)`, the arm that is compiled only
# where the name is there. The test set asks that of every place by the parser
# (`names_where_defined`), so an entry excuses nothing but a name taken in this
# form. Where the loaded ReactiveKernels has the name, it is asked like every
# other name and the entry is printed as one that can go.
# None today: `[compat]` starts at a version that has every name in use.
const RK_WHERE_DEFINED = Dict{Symbol,Int}()

# `getfield(x, :field)` reads of ReactiveKernels structs, by file.
const RK_FIELD_READS = Dict(
    # PreparedKernel
    "src/julia.jl" => [:plan => 1, :rebinding => 1],
    # NonAllocatingKernel (ast, callables), _KernelSplit (call), _KernelSource
    # (captures, companion), _KernelSignatureCallable (target)
    "src/julia_math.jl" => [:ast => 1, :call => 1, :callables => 1, :captures => 1, :companion => 1, :target => 1],
    # KernelSpec. Where a method is built, a kernel's fields are read with `getfield`: `spec.ports` would call
    # ReactiveKernels' own `getproperty`, which Julia compiles once for each kernel's specification, and this
    # scanner does not see a read with a dot.
    # `_separate_results`, which finds the one producer of each result of a kernel.
    "src/authoring.jl" => [:graph => 1, :ports => 2],
    # `_factor_operation`, which asks whether a kernel is one operation on a factor.
    "src/bindings.jl" => [:graph => 1],
    # `_equation_end` and `_value_end`, which follow a length to its end
    # through a kernel that the text calls.
    "src/kernel_bank.jl" => [:graph => 1, :ports => 1],
    # `_followed_kernel`, which follows the results of a kernel through its equations.
    "src/kernel_given.jl" => [:ports => 1],
    # `_held_phase!`, which puts the equations of a held state's phase point on the values of its holder, and gives the
    # inputs that the holder leaves out a value of their own.
    "src/kernel_configured.jl" => [:have_names => 1, :port_order => 1],
    # `_kr_several`, which asks for the names of a kernel's results, and `_kr_results_call`, which asks how many inputs it
    # has; and the reads of a kernel that a text calls: in a phase point (`_renamed_ports`), in the cell of a comprehension
    # (`_kernel_map`), by name (`_kernel_calls_named`, `_kernel_named_call`) and with a function of `bindings` among its
    # arguments (`_kernel_passed_call`). `_kernel_with_nothing` and `_cell_function` ask whether a binding takes the inputs
    # and the results that the kernel declares.
    "src/kernel_methods.jl" => [:graph => 1, :have_names => 6, :port_order => 2, :ports => 6, :want_names => 5],
    # A phase point inside a state: `_kernel_instance!` and `_phase_record`.
    "src/kernel_records.jl" => [:have_names => 2, :port_order => 1, :ports => 3],
    # `_kernel_equations`, which asks a kernel that an equation calls for its
    # equations: KernelSpec, PreparedKernel (plan) and _KernelSignatureCallable
    # (target). `_asked_module` and `_without_macros` read the module of _KernelSourceOp (mod).
    "src/kernel_static.jl" => [:graph => 1, :have_names => 1, :mod => 2, :plan => 1, :ports => 1, :target => 1,
        :want_names => 1],
    "src/kernel_transition.jl" => [:graph => 4, :have_names => 5, :port_order => 4, :ports => 5, :want_names => 1],
    # `_is_dead_literal_compute`, which asks whether a kernel is one literal.
    "src/resolve_liveness.jl" => [:graph => 1],
    # `_kernel_line`, which reads the line of a kernel of one equation for the words of a refusal.
    "src/number_types.jl" => [:graph => 1],
    # `_jax_same_static_kernel` and `_jax_static_kernel`, which ask for the values behind a kernel's ports.
    "src/resolved_jax.jl" => [:ports => 3],
    # `_literal_bool` and `_const_bool_recipe`: `spec.graph` would call
    # ReactiveKernels' own `getproperty`, which Julia compiles once for each
    # kernel's specification.
    "src/resolve_method.jl" => [:graph => 2, :ports => 1],
    # `_station_pull_slope`, which gives the derivative of a kernel the kernel's inputs.
    "src/svi_station_terms.jl" => [:have_names => 1],
    # `_sampler_binding`, which makes a kernel of the module a kernel of a method, with its inputs and results.
    "src/sampler_transition.jl" => [:have_names => 1, :want_names => 1],
    # `_kernel_parts`, for the layouts and the types of a kernel's results; `_default_wanted`, which names an argument
    # that a call leaves out; `_without_names`, which asks whether a kernel has several results; and `_kernel_inputs`,
    # which reads the default of an argument that a call leaves out. `_has_choice`, which asks whether a kernel's
    # equations hold a choice.
    "src/source_layout.jl" => [:graph => 2, :have_names => 2, :ports => 1, :provider => 1, :want_names => 2],
    # `_name_returned` and `_known_result`, which ask the type of the port that
    # holds what a target returns, and the second also the layout of that
    # result for examples of the inputs.
    "src/warmup_target.jl" => [:graph => 1, :ports => 3],
    # `_density_input_type` reads a port's declared type, `_model_boundary` the
    # inputs and results, and `_join_part!` the ports to rename before composition.
    "src/density_target.jl" => [:have_names => 1, :port_order => 1, :ports => 2, :want_names => 1],
)

# Whether `mod` documents `name`. Julia keeps the docstring of a module in the
# module itself, under its own name, and not in the table of its parent: a
# submodule of `mod` is documented by the docstring it carries. Without the
# second half every submodule reads as undocumented, and `src/` naming
# `ReactiveKernels.Procedures`, which opens with its docstring, as a private use.
function documented(mod, name)
    haskey(Base.Docs.meta(mod), Base.Docs.Binding(mod, name)) && return true
    isdefined(mod, name) || return false
    sub = getglobal(mod, name)
    sub isa Module && parentmodule(sub) === mod && nameof(sub) === name || return false
    table = Base.Docs.meta(sub; autoinit=false)  # a module without docstrings gets no table from the question
    table !== nothing && haskey(table, Base.Docs.Binding(sub, name))
end
# The rule is asked both ways on these, in the test set below.
module Documented
"A submodule that carries a docstring."
module Told
export shown
shown() = nothing
hidden() = nothing
end
module Untold end
"A function with a docstring."
told() = nothing
untold() = nothing
end
private_name(mod, name) = !Base.isexported(mod, name) && (startswith(String(name), "_") || !documented(mod, name))

# Field names of the struct types a module defines. A closure's captures are not fields.
function struct_fields(mod::Module)
    fields = Set{Symbol}()
    for name in names(mod; all=true)
        startswith(String(name), "#") && continue
        isdefined(mod, name) || continue
        T = getglobal(mod, name)
        T isa Type || continue
        U = Base.unwrap_unionall(T)
        U isa DataType && parentmodule(U) === mod && isstructtype(U) && union!(fields, fieldnames(U))
    end
    fields
end

@testset "src/ and ext/ name no private ReactiveKernels binding beyond the recorded ones" begin
    @test module_names(Meta.parseall("""
        import Other as O
        f(x) = (m = Other; m._hidden(Other.shown(x), O._other))
        using Other: _imported, visible as renamed
        """), :Other) == [:_hidden, :shown, :_other, :_imported, :visible]
    @test literal_getfields(Meta.parseall("f(x, i) = (getfield(x, :a), getfield(getfield(x, :b), i))")) == [:a, :b]
    @test documented(Documented, :Told) && documented(Documented, :told)
    @test !documented(Documented, :Untold) && !documented(Documented, :untold) && !documented(Documented, :absent)
    @test private_name(Documented, :Untold) && !private_name(Documented, :Told)
    # A name is taken from a submodule directly, through an alias, or by import.
    # An alias made with `const` or by an import holds in the other files too,
    # a local one does not.
    @test submodule_names([Meta.parseall("""
        const S = Other.Sub
        f(x) = (m = Other; local_alias = m.Sub; S.shown(Other.Sub._hidden(x), local_alias.second))
        using Other.Sub: _imported, visible as renamed
        import Other.Sub as Short
        import Other: Named as N, Plain
        using Other.Whole
        g() = Short.third
        """), Meta.parseall("""
        h(x, local_alias) = S.fourth(x.field, local_alias.fifth, Other.value, N.sixth, Plain.seventh, Whole.eighth)
        """)], :Other) ==
        [:Sub => :shown, :Sub => :_hidden, :Sub => :second, :Sub => :_imported, :Sub => :visible, :Sub => :third,
         :Sub => :fourth, :Named => :sixth, :Plain => :seventh, :Whole => :eighth]
    @test !private_name(Documented.Told, :shown) && private_name(Documented.Told, :hidden)
    # A name taken in the first arm of the static test of that very name stands
    # where the module has it. A place in the other arm, under the test of
    # another name or of another module, under a test that names the module by
    # an alias, under a plain `if`, or outside is not.
    @test names_where_defined(Meta.parseall("""
        import Other as O
        @static if isdefined(Other, :late)
            using Other: late, early
            f() = O.late
        else
            g() = Other.late
        end
        @static if isdefined(Other, :second)
            h() = (Other.late, Other.second)
        end
        @static if isdefined(Base, :late)
            using Other: late
        end
        @static if isdefined(O, :late)
            m() = (O.late, Other.late)
        end
        if isdefined(Other, :late)
            k() = Other.late
        end
        using Other: late
        """), :Other) == [:late, :late, :second]

    sources = julia_sources(ROOT, ("src", "ext"))
    trees = Dict(file => parse_julia(joinpath(ROOT, file)) for file in sources)
    named = reduce(vcat, [module_names(trees[file], :ReactiveKernels) for file in sources])
    @test length(named) > 100
    # A name that the loaded ReactiveKernels lacks is a recorded one, in no more
    # places than recorded, and each of those places is compiled only where
    # ReactiveKernels has the name. It is not counted as private: it is asked
    # when ReactiveKernels has it.
    absent = filter(n -> !isdefined(ReactiveKernels, n), named)
    where_defined = reduce(vcat, [names_where_defined(trees[file], :ReactiveKernels) for file in sources])
    for (name, places) in tally(absent)
        @test (name, places) <= (name, get(RK_WHERE_DEFINED, name, 0))
        @test (name, places) == (name, count(==(name), where_defined))
    end
    shrinks("RK_WHERE_DEFINED", [n => c for (n, c) in RK_WHERE_DEFINED if count(==(n), absent) < c])
    private = filter(n -> isdefined(ReactiveKernels, n) && private_name(ReactiveKernels, n), named)
    # What `src/` and `ext/` take from a submodule of ReactiveKernels is asked of
    # the submodule: `Procedures.Callee` is public when `Procedures` exports or
    # documents `Callee`.
    below = [getglobal(ReactiveKernels, sub) => name
        for (sub, name) in submodule_names([trees[file] for file in sources], :ReactiveKernels)
        if isdefined(ReactiveKernels, sub) && getglobal(ReactiveKernels, sub) isa Module]
    @test length(below) >= 10
    @test all(((sub, name),) -> isdefined(sub, name), below)
    println("claims_guards: names taken from submodules of ReactiveKernels: ",
        tally([Symbol(nameof(sub), '.', name) for (sub, name) in below]))
    append!(private, [Symbol(nameof(sub), '.', name) for (sub, name) in below if private_name(sub, name)])
    println("claims_guards: ReactiveKernels private names in src/ and ext/: ", tally(private))
    println("claims_guards: documented but not exported: ", tally(filter(n ->
        !Base.isexported(ReactiveKernels, n) && !private_name(ReactiveKernels, n), named)))
    for (name, places) in tally(private)
        @test (name, places) <= (name, get(RK_PRIVATE, name, 0))
    end
    shrinks("RK_PRIVATE", [n => c for (n, c) in RK_PRIVATE if count(==(n), private) < c])

    # Every recorded field, and every field only ReactiveKernels' structs have.
    recorded_fields = Set(first(p) for reads in values(RK_FIELD_READS) for p in reads)
    watched = union(setdiff(struct_fields(ReactiveKernels), struct_fields(RKM)), recorded_fields)
    @test issubset(recorded_fields, struct_fields(ReactiveKernels))
    for file in sources
        reads = filter(in(watched), literal_getfields(trees[file]))
        recorded = Dict(get(RK_FIELD_READS, file, Pair{Symbol,Int}[]))
        for (field, places) in tally(reads)
            @test (file, field, places) <= (file, field, get(recorded, field, 0))
        end
        shrinks("RK_FIELD_READS[\"$file\"]", [f => c for (f, c) in recorded if count(==(f), reads) < c])
    end
end

# --- 3. ReactiveKernels' back-end packages --------------------------------------

# ReactiveKernels' back ends as packages of their own, one for each language it
# writes. They are split off so that a change to one of them leaves every other
# compiled package as it is. For this package that holds as long as its module
# loads none of them: a back end stands in `[weakdeps]`, never in `[deps]`, and
# the code that needs one is in an extension that loads with it.
#
# Only JAX has an extension for the optional precompile workload. Both
# printers register themselves and both have a missing-printer check.
#
# Not caught here: a back end that another package in `[deps]` loads, which
# `Project.toml` does not show, and a package loaded by a name that is put
# together or held in a string (`Symbol("...")`, `Base.require` with a name).
const RK_BACKENDS = (:ReactiveKernelsCpp, :ReactiveKernelsJAX, :ReactiveKernelsJS, :ReactiveKernelsFlatPPL)

@testset "back ends of ReactiveKernels in the main module and extensions" begin
    # The scan sees a name in code, quoted or not, and ignores strings and comments.
    @test spelled_symbols(Meta.parseall("""
        using Back
        import Other: Back as B, Front
        f(x) = Back.g(x) + Other.Back + getglobal(Main, :Back)  # Back in a comment
        const HINT = "load Back with `using Back`"
        """), (:Back, :Absent)) == [:Back, :Back, :Back, :Back, :Back]
    @test literal_includes(Meta.parseall("""
        include("part.jl")
        include(joinpath(@__DIR__, "computed.jl"))
        f() = include("inner/part.jl")
        """)) == ["part.jl", "inner/part.jl"]
    # A file is loaded with every extension that reaches it through includes.
    @test loaded_with(Dict("A" => "ext/A.jl", "B" => "ext/B.jl"),
        Dict("ext/A.jl" => ["ext/shared.jl", "ext/a.jl"], "ext/a.jl" => ["ext/deep.jl"],
            "ext/B.jl" => ["ext/shared.jl"])) ==
        Dict("ext/A.jl" => ["A"], "ext/a.jl" => ["A"], "ext/deep.jl" => ["A"], "ext/B.jl" => ["B"],
            "ext/shared.jl" => ["A", "B"])
    # The listing that this guard and the one on private names read descends.
    mktempdir() do root
        foreach(mkpath, joinpath.(root, ("src/deep/deeper", "ext/Named")))
        foreach(touch, joinpath.(root, ("src/top.jl", "src/notes.md", "src/deep/deeper/low.jl", "ext/Named/Named.jl")))
        @test julia_sources(root, ("src", "ext")) == ["ext/Named/Named.jl", "src/deep/deeper/low.jl", "src/top.jl"]
    end

    project = TOML.parsefile(joinpath(ROOT, "Project.toml"))
    @test isempty(intersect(string.(RK_BACKENDS), keys(project["deps"])))
    # From Julia 1.11 on, Pkg does not read a project file with a source for a
    # package that stands in neither table, and a weak dependency alone does not
    # count. Julia 1.10, on which these tests run, takes such a file.
    @test setdiff(keys(project["sources"]), keys(project["deps"]), keys(project["extras"])) == Set{String}()
    sources = julia_sources(ROOT, ("src",))
    for file in sources
        tree = parse_julia(joinpath(ROOT, file))
        @test (file, spelled_symbols(tree, RK_BACKENDS)) == (file, Symbol[])
    end
    # In `ext/` a file may name the back ends that every extension it is loaded
    # with has among its triggers. A file no extension reaches may name none.
    triggers = Dict(name => Symbol.(packages isa AbstractString ? [packages] : packages)
        for (name, packages) in project["extensions"])
    files = julia_sources(ROOT, ("ext",))
    trees = Dict(file => parse_julia(joinpath(ROOT, file)) for file in files)
    # Julia takes an extension's entry file from `ext/Name.jl`, else from `ext/Name/Name.jl`.
    entry(name) = isfile(joinpath(ROOT, "ext", name * ".jl")) ? joinpath("ext", name * ".jl") :
        joinpath("ext", name, name * ".jl")
    owners = loaded_with(Dict(name => entry(name) for name in keys(triggers)),
        Dict(file => [normpath(joinpath(dirname(file), path)) for path in literal_includes(trees[file])]
            for file in files))
    # The includes of today's `ext/` are literal, so the scan reaches every file.
    @test setdiff(files, keys(owners)) == String[]
    for file in files
        reached = get(owners, file, String[])
        allowed = isempty(reached) ? Symbol[] : intersect((triggers[name] for name in reached)...)
        @test (file, setdiff(spelled_symbols(trees[file], RK_BACKENDS), allowed)) == (file, Symbol[])
    end
end

# --- 4. The call of an update in a lowered text ---------------------------------

# The syntax pass writes the call of an update as `Expr(:kr_call, targets, call, cell, lookup)`.
# Where names stand before a step in one expression, and the pass cannot say from
# the texts whether the step changes what they hold, the statement of the step
# goes to the build inside `Expr(:kr_beside, statement, asked, said)`. A place that
# makes a `kr_call` without asking for such names, or that takes the statement out
# of its `kr_beside`, drops the question without a word, and with it the refusal of
# a wrong value. So one function makes each form, and these are all that name them.
# Before you add one, read what it does with the question.
const NAMES_LOWERED = (
    # `:none` is the constant `_WITHOUT_VALUE`, the forms of a statement that has no value.
    kr_call=(:_step_statement, [:_assignment_within, :_assignments!, :_check_cell_call!, :_is_value_part, :_kernel_locals!,
        :_kr_block, :_kr_effects, :_kr_own_expr!, :_kr_written_arguments!, :_own_statements, :_read_names!,
        :_step_statement, :_values_said!, :_written_records!, :none]),
    kr_beside=(:_ask_beside, [:_ask_beside, :_assignment_within, :_kr_block, :_kr_effects, :_read_names!]))

@testset "one function makes the `$form` of a lowered text" for (form, (maker, names)) in pairs(NAMES_LOWERED)
    tree = Meta.parseall("""
        f(x::T) where {T} = Expr(:$form, x)
        function g(x)::Int
            h(y) = y.head === :$form
            h(x)
        end
        const FORM = :$form
        k(x) = "$form"
        """)
    @test functions_spelling(tree, form) == [:f, :g, :none]
    trees = [parse_julia(joinpath(ROOT, file)) for file in julia_sources(ROOT, ("src", "ext"))]
    @test sort(unique(reduce(vcat, [functions_spelling(tree, form) for tree in trees]))) == names
    # Who writes `Expr(form, ...)`.
    makes(x) = Meta.isexpr(x, :call) && length(x.args) > 1 && x.args[1] === :Expr && x.args[2] == QuoteNode(form)
    made = 0
    for tree in trees
        walk_expr(x -> makes(x) && (made += 1), tree)
    end
    by_maker = 0
    for tree in trees
        walk_expr(tree) do x
            Meta.isexpr(x, (:function, :(=))) && Meta.isexpr(first(x.args), :call) && first(first(x.args).args) === maker &&
                walk_expr(y -> makes(y) && (by_maker += 1), x)
        end
    end
    @test made == by_maker > 0
end

end
