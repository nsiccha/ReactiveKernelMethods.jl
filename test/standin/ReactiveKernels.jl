# A hollow ReactiveKernels for the stand-in (see run.jl in this directory): the
# names that the source files of the stand-in mention, and nothing behind them.
# A pure kernel can be neither built nor listed with it.
__precompile__(false)

module ReactiveKernels

struct KernelSpec end

_absent(name) = error("the stand-in has no ReactiveKernels, so `$name` cannot run. " *
    "Use opaque kernels (`BlackBoxKernel`) here, or the package environment.")
plan(args...; kwargs...) = _absent("plan")
prepare(args...; kwargs...) = _absent("prepare")
function recipe_inventory end
# resolved_program.jl exports this name as ReactiveKernels' own.
function only_saves_work end

end
