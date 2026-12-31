# The functions whose methods a package extension holds, and what a call of
# one says while that extension is not loaded. A package extension is a module
# of `ext/` that Julia loads once the packages `Project.toml` names for it are
# loaded. It is not an extension of a method that is built from states
# (kernel_extensions.jl).

"""
    export_brm_method(dir, rk; kind, start=brm_start(rk, (;); base=:prior_median), emit=true,
        progress=:state, float_type=Float64, values=(), hsgp=true, hsgp_levels=false,
        fields=false, block_means=true, cdar_coordinates=nothing, warmuphmc=(;), checkpoint=(;),
        runtime_checks=:checkify)

Write `model.py`, `method.py`, `export.json` and, for centring, `centering.py`
to `dir`, for the model `rk` of BayesianRegressionModels (`RKBRMI`). With
`kind = :warmuphmc` it also writes `start.py` and `start_at_point.py`, the
chains' starts from Pathfinder (`write_pathfinder_starts`). The
function has methods once BayesianRegressionModels, ReactiveKernelsPPL,
WarmupHMC, Enzyme and LogDensityProblems are loaded; before that, the error of
a call names the ones that are missing.

By default the native check and the exported centring map use a separate
coordinate for the mean of each eligible grouping, as in BRM's
`adaptive_centering_problem`. Set `block_means=false` for the per-level
coordinates of earlier exports. The export records the choice in
`centering_options`. In either case supply `start` in model coordinates.

The caller chooses `kind`; there is no default. `kind = :warmuphmc`
exports WarmupHMC's warm-up (`warmuphmc_method`). Active `cdar` walks
(`fields=true`) use BRM's level frame and starting controls unless
`cdar_coordinates=:innovations` is requested. The method starts
at fixed centring controls, for a model with or without centring cells; its
`warmuphmc = (; n_draws, segment_length, ...)` settings go to
`warmuphmc_prototype`, whose halo is online (no halo rows) unless the settings
ask for `centering=:adapt` or `halo=:ring`. `kind = :fixed_dense` uses evaluation-stepped
NUTS with per-chain window adaptation and a shared dense sampling metric. It
samples the model's own coordinates, for a model with or without centring
cells: the centring kernels enter only its native checkpoint, which for a
model without cells checks the density and gradient in the model's own
coordinates and records no `log_jacobian`. `float_type` sets the precision of the emitted model, kernels and
method (`export.json["dtype"]`); the native reference checkpoint stays Float64.
`start` is the point of the model, in its unconstrained coordinates, that the
export records as `export.json["start"]`; the default is BRM's start at the
median of the prior. The checkpoint of `kind = :warmuphmc` is taken at this
point and that of `kind = :fixed_dense` at a point drawn near it.
`checkpoint=(; step=1e-5, atol=1e-4, rtol=1e-4)` sets the central-difference
step and slope tolerances for the four directional gradient checks. Supply
individual fields to override their defaults. The native and emitted JSON
record the effective settings and the measured slopes under `check`. A failed
check reports both slopes of every direction and, for each, the difference at
steps from 1e-2 to 1e-7, which is what a step and tolerances are chosen from.
With `emit=true` (the default), load `ReactiveKernelsJAX` first. The export
checks for the printer before creating the directory, then writes
`native-check.json` before emitting code. With `emit=false` it needs no
printer and writes only the native checkpoint.
`values` names model quantities the module's `constrain` also returns, for a
consumer's predictions; they are listed in `export.json["values"]`.
`runtime_checks = :checkify` writes the modules for the fit drivers,
which map them over chains (`python/rkm_checks.py`): a failed runtime check
is then a `jax.experimental.checkify` check, and plain `jax.jit` of a
function of the bundle is refused. Pass `runtime_checks = :raise` to compile
the modules with your own `jax.jit`.
`progress` is what Treebars' `with_progress` starts the export's progress tree
from: a backend such as `:state`, or a node to report under. A snapshot of
the tree is written to the file that `ENV["KB_PROGRESS_FILE"]` names, or to
`export.progress` in `dir`.
"""
function export_brm_method end

function brm_centering_kernels end

# Each of these functions with the extension that holds its methods.
const _PACKAGE_EXTENSION_FUNCTIONS = (
    (export_brm_method, :ReactiveKernelMethodsBRMExportExt),
    (brm_centering_kernels, :ReactiveKernelMethodsBRMExt))

# The packages that each extension waits for. `Project.toml` is the one place
# that names them. It is read while the package is compiled, and the image
# depends on the file, so a changed table builds the package again.
#
# The table is filled by loops at the top level, without a closure or a
# comprehension. What the file holds has no type the compiler knows, and a
# function of this package that worked on it would stand in the image with
# calls that a method of another package drops (test/image_invalidation.jl).
#
# The table is part of the image, so the file is not read again: a system
# image or a bundled application that holds the package has the table without
# the file beside it. Where the file is not there while the package is
# compiled, the table stays empty and the sentence names the extension alone.
const _PACKAGE_EXTENSION_PACKAGES = Dict{Symbol,Vector{Base.PkgId}}()
let file = joinpath(dirname(@__DIR__), "Project.toml")
    if isfile(file)
        include_dependency(file)
        project = TOML.parsefile(file)
        for (extension, packages) in project["extensions"]
            identifiers = Base.PkgId[]
            for name in (packages isa AbstractString ? [packages] : packages)
                # A package that an extension waits for stands in `[weakdeps]`,
                # or in `[deps]` where the package loads it anyway.
                table = haskey(project["weakdeps"], name) ? project["weakdeps"] : project["deps"]
                push!(identifiers, Base.PkgId(Base.UUID(table[name]), name))
            end
            _PACKAGE_EXTENSION_PACKAGES[Symbol(extension)] = identifiers
        end
    end
end

# Whether a package is loaded in this session, or `nothing` where Julia cannot
# be asked. Julia has no public function for the question.
# `Base.root_module_exists` answers it in Julia 1.10 to 1.12 and is not public.
# The sentence stands on the path of an error, so a Julia without the function,
# or one in which it raises, gets `nothing` here and a sentence without the
# part that needs the answer.
function _package_loaded(id::Base.PkgId)
    isdefined(Base, :root_module_exists) || return nothing
    try
        Base.root_module_exists(id)::Bool
    catch
        nothing
    end
end
# `Base.get_extension` is public.
_package_extension_loaded(extension::Symbol) = Base.get_extension(@__MODULE__, extension) !== nothing
_listed(names) = join(names, ", ", " and ")

# A package that others of the same extension load. LogDensityProblems stands
# in `[deps]` of BayesianRegressionModels and of WarmupHMC, so it is loaded
# with either. Julia refuses `using` for a package that the caller's project
# does not list, so the advice does not name it beside a package that loads it.
const _PACKAGE_EXTENSION_LOADED_BY = Dict("LogDensityProblems" => ("BayesianRegressionModels", "WarmupHMC"))
_loaded_by_one_of(name, names) = any(in(names), get(_PACKAGE_EXTENSION_LOADED_BY, name, ()))

# What a call of `f` says while `extension` is not loaded, and `nothing` once
# it is: a call that no method takes then gets Julia's own words. `loaded`
# says whether a package is loaded in this session, or `nothing` where that
# is not known. `packages` is the table above.
function _package_extension_sentence(f, extension::Symbol, loaded, extension_loaded, packages)
    extension_loaded(extension) && return nothing
    waited = get(packages, extension, nothing)
    waited === nothing && return "`$(nameof(f))` is defined once the extension `$extension` is loaded. " *
        "Julia loads it when the packages that `Project.toml` of ReactiveKernelMethods names for it are loaded."
    names = [id.name for id in waited]
    one = length(names) == 1
    defined = "`$(nameof(f))` is defined once $(_listed(names)) $(one ? "is" : "are") loaded. "
    known = [loaded(id) for id in waited]
    if !all(there -> there isa Bool, known)
        one && return defined * "Add `using $(only(names))` if it is not loaded yet."
        brought = [name for name in names if _loaded_by_one_of(name, names)]
        return defined * "Add `using` for each of them that is not loaded yet" *
            (isempty(brought) ? "." : "; loading the others loads $(_listed(brought)) too.")
    end
    absent = [name for (name, there) in zip(names, known) if !there]
    # Julia loads an extension as soon as the last of its packages is loaded.
    # Where it did not, loading the extension raised an error.
    isempty(absent) && return defined * (one ? "It is" : "All of them are") *
        " loaded here, and the extension `$extension` that holds the methods is not. " *
        "If loading it failed, Julia logged the error when the last of them was loaded, " *
        "and `Base.retry_load_extensions()` tries again."
    which = length(absent) < length(names) ? "Not loaded here: $(_listed(absent))." :
        one ? "It is not loaded here." : "None of them is loaded here."
    brought = [name for name in absent if _loaded_by_one_of(name, absent)]
    defined * which * " Add `using $(join(setdiff(absent, brought), ", "))`" *
        (isempty(brought) ? "." : ", which loads $(_listed(brought)) too.")
end

# A `MethodError` of one of these functions carries the sentence. Julia 1.10
# hands the hint the error of a call with keywords as a call of the function
# itself. As raised, that error is one of `Core.kwcall`, whose second argument
# is the function; this form is read too (`test/brm_export.jl` has both).
function _package_extension_error_hint(io, exc, argtypes, kwargs;
        loaded=_package_loaded, extension_loaded=_package_extension_loaded,
        packages=_PACKAGE_EXTENSION_PACKAGES)
    f = exc.f === Core.kwcall && exc.args isa Tuple && length(exc.args) > 1 ? exc.args[2] : exc.f
    for (g, extension) in _PACKAGE_EXTENSION_FUNCTIONS
        f === g || continue
        sentence = _package_extension_sentence(g, extension, loaded, extension_loaded, packages)
        sentence === nothing || print(io, "\n", sentence)
        return
    end
end
