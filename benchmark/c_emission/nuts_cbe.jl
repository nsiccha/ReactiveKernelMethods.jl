# Plain-C acceptance of the portable NUTS transition: the emitted C++ goes
# through ReactiveKernels' maintainer driver (`benchmark/cpp_export/export.py`:
# clang++ -> LLVM -> Enzyme pass -> opt -> llvm-cbe) to `kernel.c`, which a C
# compiler alone builds and links against the same generated C11 host as
# `test/nuts_cpp.jl`. Deterministic synthetic inputs only: no chain or fit.
#
# Including `test/nuts_cpp.jl` and `test/nuts_cpp_enzyme.jl` runs their native
# and compiled testsets first; this script only adds the C path. The toolchain
# variables are documented in `cbe_bundle.jl` (`RKM_ENZYME_PLUGIN` and
# `RKM_LLVM_CBE` are required).
#
# Per variant it checks that `kernel.h` equals `nuts_cpp_header` byte for byte,
# that `kernel.o` needs no C++ runtime, and that the C program prints exactly
# the lines of the C++ build (whose agreement with native is tested by
# `test/nuts_cpp.jl`, and by `test/nuts_cpp_enzyme.jl` for the Student-t
# target). The variants are those of the two files: the Gaussian target with a
# written gradient in all four rule/metric variants, and the Student-t target
# whose gradient static Enzyme takes in the emitted code
# (`test/ad_target.jl`), whose `kernel.c` therefore needs no Enzyme either.
# Keep the generated sources private.
# A session that has loaded them already skips their testsets.
isdefined(Main, :PortableNUTS) || include(joinpath(@__DIR__, "..", "..", "test", "nuts_cpp.jl"))
isdefined(Main, :PortableNUTSEnzyme) || include(joinpath(@__DIR__, "..", "..", "test", "nuts_cpp_enzyme.jl"))

module PortableNUTSCBE
using Test, Random
using ReactiveKernelMethods
using ..PortableNUTS: method, cases, native, case, failures, host_source, compile_and_run,
    tool, required, llvm_clang, llvm_opt, MODELS, MODEL_VARIANTS
include("cbe_bundle.jl")

function variant(name, rule, metric, root; tools...)
    model = MODELS[name]
    graph = method(rule, metric, :injected_graph; model)
    all_cases = cases(metric; model)
    expected = map(args -> native(graph, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, metric; model)
    host = host_source(:nuts_transition, all_cases, expected;
        failures=vcat(failures(all_cases[end], expected[end], metric), model.failures(all_cases[end], expected[end])))
    bundle(joinpath(root, "$(name)-$(rule)-$(metric)"), nuts_cpp_source(graph; exemplar...),
        nuts_cpp_header(graph; exemplar...), host; tools...)
end

function main()
    tools, root = toolchain(), output_root()
    @testset "portable NUTS transition, plain C via LLVM-CBE: $name, $rule, $metric" for (name, rule, metric) in MODEL_VARIANTS
        check_bundle("$name $rule $metric", variant(name, rule, metric, root; tools...))
    end
    root
end
end

PortableNUTSCBE.main()
