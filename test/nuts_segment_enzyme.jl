# A segment of NUTS transitions on a target whose gradient static Enzyme takes
# in the emitted C++ (`ad_target.jl`), built and called from the generated C11
# host of `nuts_segment.jl`, on the same cases (`nuts_segment_fixtures.jl`):
# the compiled entry agrees with native. `nuts_segment.jl` checks the same
# segments natively.
#
# The build needs RK_CPP_ENZYME_PLUGIN (`portable_c_host.jl`). Without it each rule
# is skipped with a message, so this file is under [local] in test/groups.toml.
module PortableNUTSSegmentEnzyme
include("nuts_segment_fixtures.jl")

@testset "NUTS segment, AD target, compiled: $rule" for rule in (:dynamichmc, :blackjax)
    if enzyme_available()
        m = segment(rule; model=STUDENT)
        all_cases = cases(; model=STUDENT)
        expected = map(args -> native(m, args), all_cases)
        exemplar = case(Xoshiro(1), 2, 3, 4; model=STUDENT)
        source = nuts_segment_cpp_source(m; exemplar...)
        header = nuts_segment_cpp_header(m; exemplar...)
        lines = output_lines(compile_and_run(source, header, host_source(:nuts_segment, all_cases, expected)))
        segment_parity(lines, all_cases, expected)
    else
        @test_skip "the AD target's compiled segment needs RK_CPP_ENZYME_PLUGIN"
    end
end
end
