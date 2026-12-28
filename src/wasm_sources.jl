# A browser module of emitted entries: their portable C++, the JavaScript binding ReactiveKernels generates for
# them, the inputs fixed on the Julia side, what the outputs mean (`meta`), the driver (`js/resumable_driver.mjs`),
# which calls one resumable entry until the entry says it has finished, and the reader of packed outputs
# (`js/layout.mjs`). The driver computes nothing and decides nothing: every number and every choice of what to run
# next comes from an entry or from the inputs written here.

const _RESUMABLE_DRIVER = joinpath(dirname(@__DIR__), "js", "resumable_driver.mjs")
const _LAYOUT_READER = joinpath(dirname(@__DIR__), "js", "layout.mjs")

# A JavaScript literal of a value fixed on the Julia side, in the form ReactiveKernels' binding takes an input:
# numbers print as Julia's shortest round-trip form, which JavaScript parses to the same double (NaN and the
# infinities by name); float vectors become `Float64Array`s, integer and Bool vectors arrays, matrices
# `{ data, rows, cols }` with `data` in column order, named tuples objects. For `meta`, also: strings and symbols
# become strings, `nothing` null, tuples and other vectors arrays.
_js_literal(x::Bool) = x ? "true" : "false"
_js_literal(x::Integer) = string(x)
_js_literal(x::AbstractFloat) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Infinity" : "-Infinity") : repr(Float64(x))
# A float vector is built from an array literal, which JavaScript reads at any length (test/wasm_sources.jl reads
# 65,536 numbers back); `Float64Array.of(x1, x2, ...)` would pass every number as an argument, and an engine takes only
# so many. One of +0.0s only, as a first report buffer often is, is written as its length: a new `Float64Array` holds
# +0.0s.
_js_literal(x::AbstractVector{<:AbstractFloat}) = all(v -> iszero(v) && !signbit(v), x) ?
    "new Float64Array($(length(x)))" : "new Float64Array([" * join(_js_literal.(x), ", ") * "])"
_js_literal(x::AbstractVector{<:Integer}) = "[" * join(_js_literal.(x), ", ") * "]"
_js_literal(x::AbstractMatrix{<:Union{AbstractFloat,Integer}}) =
    "{ data: $(_js_literal(vec(collect(x)))), rows: $(size(x, 1)), cols: $(size(x, 2)) }"
_js_literal(x::NamedTuple) = "{ " * join(("$(_js_key(k)): $(_js_literal(v))" for (k, v) in pairs(x)), ", ") * " }"
_js_literal(x::AbstractString) = _js_string(x)
_js_literal(x::Symbol) = _js_string(String(x))
_js_literal(::Nothing) = "null"
_js_literal(x::Union{Tuple,AbstractVector}) = "[" * join((_js_literal(v) for v in x), ", ") * "]"
_js_literal(x) = throw(ArgumentError("no JavaScript literal for a value of type $(typeof(x))"))

# A key as written in an object literal: bare when it is an identifier, else a string.
_js_key(k::Symbol) = occursin(r"^[A-Za-z_$][A-Za-z0-9_$]*$", String(k)) ? String(k) : _js_string(String(k))

# A string literal JavaScript reads back to the same characters: quote and backslash escaped, control characters
# and the line and paragraph separators as \u escapes, everything else as written (the file is UTF-8).
function _js_string(s::AbstractString)
    isvalid(s) || throw(ArgumentError("a string for JavaScript must be valid UTF-8, got $(repr(s))"))
    io = IOBuffer()
    print(io, '"')
    for c in s
        if c == '"' || c == '\\'
            print(io, '\\', c)
        elseif c < ' ' || c == '\x7f' || c == ' ' || c == ' '
            print(io, "\\u", string(UInt32(c); base=16, pad=4))
        else
            print(io, c)
        end
    end
    print(io, '"')
    String(take!(io))
end

"""
    packed_layout(parts)

Where each part of a vector of numbers packed one after another lies, for a module's `meta` (see
[`wasm_sources`](@ref)) and for [`unpack_layout`](@ref). `parts` is a `NamedTuple` of shapes in packing order:
`()` for a number, `(n,)` for a vector, `(rows, cols)` for a matrix in column order. Or a tuple or vector of names
(strings or symbols), each a number, such as the fields of a trace row.

Returns `(; length, fields)`: `length` numbers in all, and `fields` the tuple of `(name, (; offset, shape))` in
packing order, where `name` is a `String` and `offset` counts the numbers before the part (0 for the first).
Written into `meta`, it reads `{ length, fields: [[name, { offset, shape }], ...] }`, which the module's
`layout.mjs` unpacks with `unpackLayout(layout, values)`.

Declare a layout where the code that packs the vector lives, and check it there against that code with
`unpack_layout`, so the page that reads the vector never repeats it.
"""
function packed_layout(parts::NamedTuple)
    offset = 0
    fields = Tuple{String,@NamedTuple{offset::Int, shape::Tuple{Vararg{Int}}}}[]
    for (name, shape) in pairs(parts)
        shape isa Tuple && length(shape) <= 2 && all(n -> n isa Integer && n >= 0, shape) ||
            throw(ArgumentError("the shape of part $name must be (), (n,) or (rows, cols) with counts ≥ 0, got $(repr(shape))"))
        shape = Tuple(Int.(shape))
        push!(fields, (String(name), (; offset, shape)))
        offset += prod(shape; init=1)
    end
    (; length=offset, fields=Tuple(fields))
end
function packed_layout(names::Union{Tuple,AbstractVector})
    all(n -> n isa Union{AbstractString,Symbol}, names) ||
        throw(ArgumentError("give the parts as a NamedTuple of shapes, or names (strings or symbols) of numbers"))
    symbols = Tuple(Symbol.(names))
    allunique(symbols) || throw(ArgumentError("the names of packed parts must be distinct, got $(repr(names))"))
    packed_layout(NamedTuple{symbols}(ntuple(_ -> (), length(symbols))))
end

"""
    unpack_layout(layout, values)

The parts of `values`, packed as [`packed_layout`](@ref)'s `layout` says, as a `NamedTuple` by part name: a
number, a vector or a matrix (fresh copies; `values` is not aliased). Throws a `DimensionMismatch` unless `values`
holds exactly `layout.length` numbers. The module's `layout.mjs` exports the same reader for JavaScript,
`unpackLayout(layout, values)`, with numbers, typed-array slices and `{ data, rows, cols }` matrices.
"""
function unpack_layout(layout::NamedTuple, values::AbstractVector)
    length(values) == layout.length || throw(DimensionMismatch(
        "the layout holds $(layout.length) numbers, the vector $(length(values))"))
    names = Tuple(Symbol(field[1]) for field in layout.fields)
    parts = map(layout.fields) do field
        offset, shape = field[2].offset, field[2].shape
        isempty(shape) ? values[offset+1] : reshape(values[offset+1:offset+prod(shape)], shape)
    end
    NamedTuple{names}(parts)
end

"""
    wasm_sources(dir, entries; inputs=nothing, meta=nothing)

Write a browser module of ReactiveKernels `CppEntry`s `entries` to `dir` and return `(; dir, entries, paths)`:

- `<name>.cpp` for each entry (portable C++, record ABI). Compile each for wasm32 with ReactiveKernels'
  `benchmark/cpp_export/export.py --target wasm32-wasip1`;
- `bindings.c` and `bindings.mjs`, ReactiveKernels' `cpp_wasm_bindings` of all of them: link `bindings.c`'s wasm32
  object with the entries' objects into one module, with no entry point. `bindings.mjs` also exports `entries`,
  each entry's inputs and outputs by name; a `SamplerTransition`'s outputs carry its public names (0.1.40);
- `resumable_driver.mjs`, whose `runResumable` calls one resumable entry of that module until it reports `finished`
  (see `reactivekernelmethods-use`, portable C emission);
- `layout.mjs`, whose `unpackLayout(layout, values)` reads a packed vector output by a [`packed_layout`](@ref);
- with `inputs` (a `NamedTuple` of numbers, vectors, matrices and named tuples), `inputs.mjs` exporting them as
  `inputs`, in the form the binding takes them, so that values fixed on the Julia side (settings, defaults, a
  resumable entry's first report buffers) reach the page as Julia has them, bit for bit;
- with `meta` (a `NamedTuple`), `meta.mjs` exporting it as `meta`: what a page needs to read the outputs and that
  no entry takes, such as the field names of a trace row, the [`packed_layout`](@ref) of a packed output, or the
  model's coordinate names. It takes what `inputs` takes, and strings, symbols (as strings), `nothing` (null),
  tuples and vectors of any of these (arrays). Pass the values from the code that defines them, so the page
  imports them instead of repeating them.

Load ReactiveKernelsCpp first (`using ReactiveKernelsCpp`). Emitted sources take the publication scope of the model and data they embed: code from a private model stays private.
"""
function wasm_sources(dir::AbstractString, entries::AbstractVector; inputs::Union{Nothing,NamedTuple}=nothing,
        meta::Union{Nothing,NamedTuple}=nothing)
    _need_back_end(:cpp, :wasm_sources)
    isempty(entries) && throw(ArgumentError("wasm_sources needs at least one entry"))
    names = [e.name for e in entries]
    allunique(names) || throw(ArgumentError("entry names must be distinct, got $(names)"))
    # Every literal first, so an unwritable value leaves no partial module behind.
    inputs_js = inputs === nothing ? nothing : _js_literal(inputs)
    meta_js = meta === nothing ? nothing : _js_literal(meta)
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
    if inputs_js !== nothing
        paths[:inputs] = joinpath(dir, "inputs.mjs")
        write(paths[:inputs], "// Written by ReactiveKernelMethods.wasm_sources: inputs fixed on the Julia side.\n" *
            "export const inputs = $(inputs_js);\n")
    end
    if meta_js !== nothing
        paths[:meta] = joinpath(dir, "meta.mjs")
        write(paths[:meta], "// Written by ReactiveKernelMethods.wasm_sources: what the module's outputs mean, " *
            "fixed on the Julia side.\nexport const meta = $(meta_js);\n")
    end
    paths[:driver] = joinpath(dir, "resumable_driver.mjs")
    cp(_RESUMABLE_DRIVER, paths[:driver]; force=true)
    paths[:layout] = joinpath(dir, "layout.mjs")
    cp(_LAYOUT_READER, paths[:layout]; force=true)
    (; dir, entries, paths=NamedTuple(paths))
end
