# The scheduler, the interpreter, the printed form and the checker in a plain
# Julia process of a few seconds, without the package environment.
#
#     julia --startup-file=no test/standin/run.jl
#
# runs `test/program_text.jl` and `test/program_check.jl`, which use opaque
# kernels only so that they run here too. Other files run when they are named,
# each one included as it is:
#
#     julia --startup-file=no test/standin/run.jl test/program_check.jl path/to/a_script.jl
#
# For a session of your own, the two modules of this directory are packages
# once it is on the load path:
#
#     JULIA_LOAD_PATH="$PWD/test/standin:@stdlib" julia --startup-file=no
#     julia> using ReactiveKernelMethods
#
# What it is. `ReactiveKernelMethods.jl` here loads the source files of `src/`
# that define methods, scheduled programs, `resolve_method`, `run_resolved`,
# `method_text`, `program_text` and `check_program`, as they are in this
# checkout. `ReactiveKernels.jl` here is hollow. So a method whose kernels are
# opaque (`BlackBoxKernel`) is scheduled, run, printed and checked by the real
# code. Nothing is precompiled or written anywhere.
#
# What it is not. It has no `@kernel`, no pure kernel, no emitter and no shipped
# sampler. It is a quick way to work on the scheduler and on these tests. A
# result from it is no test result of the package. The suite starts it once,
# in `test/standin_runs.jl`, and asks only that it still loads and that its two
# files pass here.

empty!(LOAD_PATH)
push!(LOAD_PATH, @__DIR__, "@stdlib")

let files = isempty(ARGS) ? [joinpath(dirname(@__DIR__), name) for name in ("program_text.jl", "program_check.jl")] :
        map(abspath, ARGS)
    for file in files
        include(file)
    end
end
