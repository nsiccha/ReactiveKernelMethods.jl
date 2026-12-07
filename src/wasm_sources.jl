# A browser module of emitted entries: their portable C++, the JavaScript binding ReactiveKernels generates for
# them, the inputs fixed on the Julia side, and the driver (`js/resumable_driver.mjs`), which calls one resumable
# entry until the entry says it has finished. The driver computes nothing and decides nothing: every number and every
# choice of what to run next comes from an entry or from the inputs written here.

const _RESUMABLE_DRIVER = joinpath(dirname(@__DIR__), "js", "resumable_driver.mjs")

# A JavaScript literal of an input fixed on the Julia side, in the form ReactiveKernels' binding takes it: numbers print
# as Julia's shortest round-trip form, which JavaScript parses to the same double (NaN and the infinities by name);
# vectors become typed arrays, matrices `{ data, rows, cols }` with `data` in column order.
_js_literal(x::Bool) = x ? "true" : "false"
_js_literal(x::Integer) = string(x)
_js_literal(x::AbstractFloat) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Infinity" : "-Infinity") : repr(Float64(x))
_js_literal(x::AbstractVector{<:AbstractFloat}) = "Float64Array.of(" * join(_js_literal.(x), ", ") * ")"
_js_literal(x::AbstractVector{<:Integer}) = "[" * join(_js_literal.(x), ", ") * "]"
_js_literal(x::AbstractMatrix{<:Union{AbstractFloat,Integer}}) =
    "{ data: $(_js_literal(vec(collect(x)))), rows: $(size(x, 1)), cols: $(size(x, 2)) }"
_js_literal(x::NamedTuple) = "{ " * join(("$k: $(_js_literal(v))" for (k, v) in pairs(x)), ", ") * " }"
_js_literal(x) = throw(ArgumentError("no JavaScript literal for an input of type $(typeof(x))"))

"""
    wasm_sources(dir, entries; inputs=nothing)

Write a browser module of ReactiveKernels `CppEntry`s `entries` to `dir` and return `(; dir, entries, paths)`:

- `<name>.cpp` for each entry (portable C++, record ABI). Compile each for wasm32 with ReactiveKernels'
  `benchmark/cpp_export/export.py --target wasm32-wasip1`;
- `bindings.c` and `bindings.mjs`, ReactiveKernels' `cpp_wasm_bindings` of all of them: link `bindings.c`'s wasm32
  object with the entries' objects into one module, with no entry point;
- `resumable_driver.mjs`, whose `runResumable` calls one resumable entry of that module until it reports `finished`
  (see `reactivekernelmethods-use`, portable C emission);
- with `inputs` (a `NamedTuple` of numbers, vectors, matrices and named tuples), `inputs.mjs` exporting them as
  `inputs`, in the form the binding takes them, so that values fixed on the Julia side (settings, defaults, a
  resumable entry's first report buffers) reach the page as Julia has them, bit for bit.

Keep the generated sources private.
"""
function wasm_sources(dir::AbstractString, entries::AbstractVector; inputs::Union{Nothing,NamedTuple}=nothing)
    isempty(entries) && throw(ArgumentError("wasm_sources needs at least one entry"))
    names = [e.name for e in entries]
    allunique(names) || throw(ArgumentError("entry names must be distinct, got $(names)"))
    mkpath(dir)
    paths = Dict{Symbol,String}()
    for e in entries
        paths[e.name] = joinpath(dir, "$(e.name).cpp")
        write(paths[e.name], e.source)
    end
    wasm = ReactiveKernels.cpp_wasm_bindings(entries)
    paths[:bindings_c] = joinpath(dir, "bindings.c")
    write(paths[:bindings_c], wasm.c)
    paths[:bindings] = joinpath(dir, "bindings.mjs")
    write(paths[:bindings], wasm.js)
    if inputs !== nothing
        paths[:inputs] = joinpath(dir, "inputs.mjs")
        write(paths[:inputs], "// Written by ReactiveKernelMethods.wasm_sources: inputs fixed on the Julia side.\n" *
            "export const inputs = $(_js_literal(inputs));\n")
    end
    paths[:driver] = joinpath(dir, "resumable_driver.mjs")
    cp(_RESUMABLE_DRIVER, paths[:driver]; force=true)
    (; dir, entries, paths=NamedTuple(paths))
end
