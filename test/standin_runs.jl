# The stand-in under test/standin (see its run.jl) loads source files of `src/` by name, beside a hollow
# ReactiveKernels, and runs test/program_text.jl and test/program_check.jl in a plain Julia process of seconds. No
# other test loads it, so a source commit could break it without a word, in two ways:
#
# - a file that it loads starts to call a function of a file that it does not load, which fails where a test runs
#   the call (`_is_guard`, `_kept_schedule`);
# - a function that it takes by name gets a method for a type that it does not take, which stops the load
#   (`_each_write` and the marks of a copy).
#
# So it runs here once, started as its head says, and has to end well: it loads, and its two files pass there. The
# process is one of its own because the stand-in is a module named like the package. What it prints goes to the
# log of this run: where it fails, its `UndefVarError` names what `_STANDIN_PARTS` of
# test/standin/ReactiveKernelMethods.jl lacks.
#
# Runs alone too, with the standard library: `julia --startup-file=no test/standin_runs.jl`.
using Test

@testset "the stand-in under test/standin loads and runs its two test files" begin
    script = joinpath(@__DIR__, "standin", "run.jl")
    @test success(pipeline(`$(Base.julia_cmd()) --startup-file=no --threads=1 $script`; stdout, stderr))
end
