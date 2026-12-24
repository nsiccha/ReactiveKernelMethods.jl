# The functions whose methods a package extension holds, and what a call of
# one says while that extension is not loaded. A package extension is a module
# of `ext/` that Julia loads once the packages `Project.toml` names for it are
# loaded. It is not an extension of a method that is built from states
# (kernel_extensions.jl).

"""
    export_brm_method(dir, rk; kind, start=brm_start(rk, (;); base=:prior_median), emit=true,
        progress=:state, float_type=Float64, values=(), hsgp=true, hsgp_levels=false,
        fields=false, cdar_coordinates=nothing, warmuphmc=(;), checkpoint=(;),
        runtime_checks=:checkify)

Write `model.py`, `method.py`, `export.json` and, for centring, `centering.py`
to `dir`, for the model `rk` of BayesianRegressionModels (`RKBRMI`). The
function has methods once BayesianRegressionModels, ReactiveKernelsPPL,
WarmupHMC, Enzyme and LogDensityProblems are loaded; before that, the error of
a call names the ones that are missing.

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
The checkpoint is written to `native-check.json` before anything is emitted,
and `emit=false` stops there: it writes no module and no `export.json`.
`values` names model quantities the module's `constrain` also returns, for a
consumer's predictions; they are listed in `export.json["values"]`.
`runtime_checks = :checkify` writes the three modules for the fit drivers,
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
const _PACKAGE_EXTENSION_PACKAGES = Dict{Symbol,Vector{Base.PkgId}}()
let file = joinpath(dirname(@__DIR__), "Project.toml")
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

_package_loaded(id::Base.PkgId) = Base.root_module_exists(id)
_package_extension_loaded(extension::Symbol) = Base.get_extension(@__MODULE__, extension) !== nothing
_listed(names) = join(names, ", ", " and ")

# What a call of `f` says while `extension` is not loaded, and `nothing` once
# it is: a call that no method takes then gets Julia's own words. `loaded`
# says whether a package is loaded in this session.
function _package_extension_sentence(f, extension::Symbol, loaded, extension_loaded)
    extension_loaded(extension) && return nothing
    packages = _PACKAGE_EXTENSION_PACKAGES[extension]
    names = [id.name for id in packages]
    absent = [id.name for id in packages if !loaded(id)]
    one = length(names) == 1
    defined = "`$(nameof(f))` is defined once $(_listed(names)) $(one ? "is" : "are") loaded. "
    # Julia loads an extension as soon as the last of its packages is loaded.
    # Where it did not, loading the extension raised an error.
    isempty(absent) && return defined * (one ? "It is" : "All of them are") *
        " loaded here, and the extension `$extension` that holds the methods is not. " *
        "If loading it failed, Julia logged the error when the last of them was loaded, " *
        "and `Base.retry_load_extensions()` tries again."
    which = length(absent) < length(names) ? "Not loaded here: $(_listed(absent))." :
        one ? "It is not loaded here." : "None of them is loaded here."
    defined * which * " Add `using $(join(absent, ", "))`."
end

# A `MethodError` of one of these functions carries the sentence. Julia 1.10
# hands the hint the error of a call with keywords as a call of the function
# itself. As raised, that error is one of `Core.kwcall`, whose second argument
# is the function; this form is read too.
function _package_extension_error_hint(io, exc, argtypes, kwargs;
        loaded=_package_loaded, extension_loaded=_package_extension_loaded)
    f = exc.f === Core.kwcall && exc.args isa Tuple && length(exc.args) > 1 ? exc.args[2] : exc.f
    for (g, extension) in _PACKAGE_EXTENSION_FUNCTIONS
        f === g || continue
        sentence = _package_extension_sentence(g, extension, loaded, extension_loaded)
        sentence === nothing || print(io, "\n", sentence)
        return
    end
end
