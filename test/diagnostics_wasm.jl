# The ESS, R-hat and PSIS kernels and the method on the first (src/diagnostics.jl, src/psis.jl and
# src/diagnostics_method.jl) as wasm32 modules, run in Node and held to the recorded values on the cases that
# test/diagnostics.jl runs as portable C++ (diagnostics_fixtures.jl holds both). A module is the same C++ built for
# another target, so its own lines are held, and `Float32` values are not run again.
#
# The modules need RKM_ENZYME_PLUGIN and RKM_ISYSTEM, with the other variables of
# benchmark/c_emission/wasm_bundle.jl. Without them each entry is skipped with a message, so this file is under
# [local] in test/groups.toml.
module DiagnosticsWasmTests
using Test
using ReactiveKernelMethods

include("diagnostics_fixtures.jl")

const WASM_READY = isfile(get(ENV, "RKM_ENZYME_PLUGIN", "")) && !isempty(get(ENV, "RKM_ISYSTEM", ""))
WASM_READY && include(joinpath(pkgdir(ReactiveKernelMethods), "benchmark", "c_emission", "wasm_bundle.jl"))

# The pairs of kernel and target that `emitted` may refuse here (diagnostics_fixtures.jl).
const NOT_TRANSLATED = Set{Tuple{Symbol,Symbol}}()

@testset "ESS, R-hat and PSIS, wasm32: $(e.name)" for e in ENTRIES
    if !WASM_READY
        @test_skip "set RKM_ENZYME_PLUGIN and RKM_ISYSTEM to build the module (benchmark/c_emission/wasm_bundle.jl)"
    else
        code = portable(e, :wasm)
        if code !== nothing
            mktempdir() do dir
                host = host_source(e.name, e.cases, native_outputs(e); e.record)
                built = wasm_host_bundle(dir, code.source, code.header, host; wasm_toolchain()...)
                @test built.header_same
                # The module's own lines, from Node: held to the recorded values, not to the native build's bits.
                lines = output_lines(read(joinpath(dir, "wasm.out"), String))
                @test all(lines[("case", "$k")] == "status 0" for k in eachindex(e.cases))
                e.hold(lines, e.cases)
            end
        end
    end
end

@testset "ESS, R-hat and PSIS: what the targets translate" begin
    @test Set(keys(REFUSED)) == NOT_TRANSLATED
end
end
