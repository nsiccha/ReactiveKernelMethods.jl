# Plain-C acceptance of the portable NUTS segment, the initial step-size
# search and the variate generator, as `nuts_cbe.jl` checks the single
# transition: the emitted C++ goes through `cbe_bundle.jl` to `kernel.c`,
# which a C compiler alone builds and links against the generated C11 host of
# `test/nuts_segment.jl`: for the segment every case as one call and as two
# calls continued in C, for the search and the generator every case, then
# every failure. Deterministic synthetic inputs only: no chain or fit.
#
# Including `test/nuts_segment.jl` and `test/nuts_segment_enzyme.jl` runs their
# native and compiled testsets first. The toolchain variables are documented in
# `cbe_bundle.jl` (`RKM_ENZYME_PLUGIN` and `RKM_LLVM_CBE` are required).
#
# Per entry (the segment under each rule, the segment with the Student-t
# target whose gradient static Enzyme takes in the emitted code
# (`test/ad_target.jl`), the search, the generator) it checks that `kernel.h`
# equals the emitted header byte for byte, that `kernel.o` needs no C++
# runtime, and that the C program prints exactly the lines of the C++ build.
# Keep the generated sources private.
# A session that has loaded them already skips their testsets.
isdefined(Main, :PortableNUTSSegment) || include(joinpath(@__DIR__, "..", "..", "test", "nuts_segment.jl"))
isdefined(Main, :PortableNUTSSegmentEnzyme) || include(joinpath(@__DIR__, "..", "..", "test", "nuts_segment_enzyme.jl"))

module PortableNUTSSegmentCBE
using Test, Random
using ReactiveKernelMethods
using ..PortableNUTSSegment: segment, cases, native, case, failures, host_source, compile_and_run,
    tool, required, llvm_clang, llvm_opt, GAUSSIAN, STUDENT,
    search_method, search_cases, search_native, search_case, search_failures, search_host_source,
    VARIATE_CASES, variate_args, variate_refusals, variates_host_source
include("cbe_bundle.jl")

function variant(rule, root; model=GAUSSIAN, label="segment-$(rule)", tools...)
    m = segment(rule; model)
    all_cases = cases(; model)
    expected = map(args -> native(m, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, 4; model)
    host = host_source(:nuts_segment, all_cases, expected;
        failures=failures(all_cases[end], expected[end]))
    bundle(joinpath(root, label), nuts_segment_cpp_source(m; exemplar...),
        nuts_segment_cpp_header(m; exemplar...), host; tools...)
end

function search_variant(root; tools...)
    m = search_method()
    all_cases = search_cases()
    expected = map(args -> search_native(m, args), all_cases)
    exemplar = search_case(Xoshiro(1), 2)
    host = search_host_source(all_cases, expected; failures=search_failures(all_cases[2]))
    bundle(joinpath(root, "step-size-search"), nuts_step_size_search_cpp_source(m; exemplar...),
        nuts_step_size_search_cpp_header(m; exemplar...), host; tools...)
end

function variates_variant(root; tools...)
    all_cases = map(variate_args, VARIATE_CASES)
    expected = map(a -> nuts_variates(a...), all_cases)
    host = variates_host_source(all_cases, expected; refusals=variate_refusals(all_cases[1], expected[1]))
    bundle(joinpath(root, "variates"), nuts_variates_cpp_source(), nuts_variates_cpp_header(), host; tools...)
end

function main()
    tools, root = toolchain(), output_root()
    @testset "portable NUTS segment, search and variates, plain C via LLVM-CBE: $label" for (label, build) in (
            "segment dynamichmc" => () -> variant(:dynamichmc, root; tools...),
            "segment blackjax" => () -> variant(:blackjax, root; tools...),
            "segment dynamichmc, AD target" => () -> variant(:dynamichmc, root; model=STUDENT,
                label="segment-dynamichmc-student", tools...),
            "step-size search" => () -> search_variant(root; tools...),
            "variates" => () -> variates_variant(root; tools...))
        check_bundle(label, build())
    end
    root
end
end

PortableNUTSSegmentCBE.main()
