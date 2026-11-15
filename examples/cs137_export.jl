# Rebuild the preserved Cs137 declaration over its exported inputs. No study
# source, data, fit, or existing GPU checkpoint is changed.
# julia --project=test examples/cs137_export.jl [--native-only] <migration-root> <new-output-dir>
include(joinpath(@__DIR__, "brm_export.jl"))
using Distributions, SHA

function decode_input(x::AbstractArray)
    values = map(decode_input, x)
    if all(v -> v isa AbstractString, values)
        String.(values)
    elseif all(v -> v isa Integer, values)
        Int.(values)
    elseif all(v -> v isa Real, values)
        Float64.(values)
    else
        values
    end
end
decode_input(x::AbstractDict) = (; (Symbol(k) => decode_input(v) for (k, v) in x)...)
decode_input(x::AbstractString) = x == "-inf" ? -Inf : x == "inf" ? Inf : x == "nan" ? NaN : x
decode_input(x) = x

native_only = !isempty(ARGS) && first(ARGS) == "--native-only"
arguments = native_only ? ARGS[2:end] : ARGS
length(arguments) == 2 || error("usage: cs137_export.jl [--native-only] <migration-root> <new-output-dir>")
source_root, output = abspath.(arguments)
ispath(output) && error("output already exists: $output")
declaration = joinpath(source_root, "src", "cs137", "model.jl")
original_export = joinpath(source_root, ".cache", "cs137", "export-posterior", "export.json")
include(declaration)
original = JSON.parsefile(original_export)
inputs = merge(decode_input(original["inputs"]), CS_SETTINGS)
rk = RKBRMI(CS_MODEL(inputs))
identities = string.(collect(ReactiveKernelsPPL.coordinate_identities(rk.model.layout)))
identities == String.(original["identities"]) || error("Cs137 coordinate identities differ from the native reference")
export_brm_method(output, rk; start=Float64.(original["start"]), emit=!native_only)
open(joinpath(output, "reference.json"), "w") do io
    JSON.print(io, (; declaration, declaration_sha256=bytes2hex(open(sha256, declaration)),
        original_export, original_export_sha256=bytes2hex(open(sha256, original_export)),
        dimension=length(identities), samples=original["samples"], emitted=!native_only,
        historical_control_comparison="unavailable",
        historical_control_decision="Portfolio:snag.prepare-the-expl-26f1218f/decisions/2026-11-15T10-38-03-204-0qk3ack",
        original_posterior_sha256="256793410c4ae35dd41d0d8ffd4e5e16541b73043ab0677d8b252fc0da721c82",
        original_posterior=original["posterior"],
        note="Density/map agreement export. The original native controls are unavailable " *
             "under the user's decision; this comparison did not pass. The existing " *
             "posterior reference and its selection warning remain in force."))
end
println("Cs137 native-frame agreement export: ", output)
