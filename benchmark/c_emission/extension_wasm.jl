# wasm32 acceptance of a method with extensions (src/kernel_extensions.jl): the
# transition of `test/extensions.jl` with a layer, three observers and an input
# of an observer's own, emitted to C++, built natively and for wasm32-wasip1
# (`wasm_bundle.jl`) and run in Node. The two programs print the same lines,
# and those lines are the interpreter's values: counts and flags exactly,
# floats to rounding (`test/portable_c_host.jl`).
#
# Including `test/extensions.jl` runs its testsets first, unless a session has
# loaded it already. The toolchain variables are documented in `wasm_bundle.jl`.
isdefined(Main, :KernelExtensions) || include(joinpath(@__DIR__, "..", "..", "test", "extensions.jl"))

module ExtendedTransitionWasm
using Test
using ReactiveKernelMethods
using ..KernelExtensions: extended_transition, one_call, compile_and_run, output_lines, parity, tool, required
include("wasm_bundle.jl")

@testset "a transition with extensions, wasm32" begin
    (; extended, outputs, entry, args, own, expected) = extended_transition()
    source = nuts_cpp_source(extended; outputs, args..., inputs=own)
    # `nuts_cpp_header` adds a comment on the added input; the export's own header is compared without it.
    header = ReactiveKernelMethods._portable_cpp_header(
        ReactiveKernelMethods._nuts_cpp_spec(extended; outputs, args..., inputs=own), :nuts_transition)
    @test endswith(nuts_cpp_header(extended; outputs, args..., inputs=own), header[findfirst("typedef struct nuts_transition_inputs {", header)[1]:end])
    host = one_call(:nuts_transition, entry, merge(args, own), expected)
    r = wasm_host_bundle(joinpath(wasm_output_root(), "extended_transition"), source, header, host; wasm_toolchain()...)
    check_wasm_host_bundle("extended transition", r)
    lines = output_lines(read(joinpath(r.dir, "wasm.out"), String))
    @test lines[("case", "1")] == "status 0"
    @test all(name -> parity(lines, 1, "$name", expected[name]), outputs)
end
end
