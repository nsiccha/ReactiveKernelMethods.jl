# One fixed-metric NUTS transition on a target whose gradient static Enzyme
# takes in the emitted C++ (`ad_target.jl`), built and called from the generated
# C11 host of `nuts_cpp.jl`, on the same cases and failures
# (`nuts_cpp_fixtures.jl`). `nuts_cpp.jl` checks the same variants natively,
# and the text of their C++.
#
# The build needs RK_CPP_ENZYME_PLUGIN (`portable_c_host.jl`). Without it each
# variant is skipped with a message, so this file is under [local] in
# test/groups.toml.
module PortableNUTSEnzyme
include("nuts_cpp_fixtures.jl")

@testset "portable NUTS transition, compiled: $name, $rule, $metric" for (name, rule, metric) in filter(enzyme_variant, MODEL_VARIANTS)
    if enzyme_available()
        check_compiled(emitted(name, rule, metric))
    else
        @test_skip "the AD target's compiled check needs RK_CPP_ENZYME_PLUGIN"
    end
end
end
