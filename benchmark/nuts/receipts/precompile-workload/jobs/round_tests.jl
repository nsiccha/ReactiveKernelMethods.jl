# The test files that hold the builders the repair touched, in the order of
# test/runtests.jl and in one process. A file that fails does not stop the next.
#   julia --startup-file=no -t1 --project=<env> .speed/round_tests.jl <file>...
using Test
using ReactiveKernelMethods
using ReactiveKernels: @kernel

@testset verbose=true "the builders the repair touched" begin
    for file in ARGS
        seconds = @elapsed @testset "$file" begin
            include(joinpath(pwd(), "test", file))
        end
        println("=== FILE ", file, " secs=", round(seconds; digits=1))
        flush(stdout)
    end
end
