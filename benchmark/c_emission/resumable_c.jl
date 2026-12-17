# A resumable driver in plain C for several record-ABI entries of one emitted bundle: the C counterpart of
# `runResumable` (js/resumable_driver.mjs), for a host such as an R package's `.Call` (todo 15frl60).
#
#   resumable_c(entries; prefix = "rkr", barrier = nothing) -> (; header, source)
#
# `entries` are ReactiveKernels `CppEntry`s (record ABI), their C++ sources, or `(; header)` records holding an
# entry's C header (`ReactiveKernels.cpp_header`, as saved beside a build). The driver is written from each
# entry's C header (`ReactiveKernels.cpp_header`) alone; it holds no sampler arithmetic, decides no count, phase or
# number, and calls nothing but the entries.
#
# The record. One C struct `<prefix>_record` holds every field any entry takes or returns, by name: a scalar by value,
# a vector or matrix as a view (`const T *data` with `length`, or `rows` and `cols`), a nested input record (such as
# a model's `data`) as the first entry's C struct of it. Each call reads its inputs from the record by name and, once
# it has succeeded, points the record's fields of its outputs at what it wrote, so the next call takes them back as
# its inputs, as `runResumable` calls `entry({ ...inputs, ...last })`.
#
# Memory. The driver struct `<prefix>_driver` is the caller's: the driver keeps no global or static state, and frees
# what it allocated in `<prefix>_free`. Each entry writes into output buffers the driver owns, in one of several sets
# whose capacities it grows on the entry's own short-buffer status: on status 6 it asks the entry for the sizes
# (null buffers of capacity zero, an evaluation of its own) and calls it again. The first call of an entry asks for the
# sizes first, and no call passes a null buffer: ReactiveKernels reads a null output of capacity zero as a size query,
# which returns 0 having written nothing. Arrays the caller puts into the
# record (settings, seeds, the model's data, starting points) stay the caller's and must outlive the calls that
# read them. Each entry has its own ReactiveKernels workspace.
#
# Failure. A function returns the first nonzero status of an entry (ReactiveKernels' codes: 1 input shape, 2
# length, 3 bounds, 4 domain, 5 allocation, 6 output capacity, ...), 5 when the driver cannot allocate, 1 when its own
# arguments or the record's arrays are malformed (masks that are no partition, an array without one equal block a
# chain), or 2 when a group returns an array of another size than its chains' blocks. It never aborts or longjmps, and a
# failed function leaves the record as it was: calls write only into sets the committed record does not refer to, and the
# record is replaced only when every call of the function has succeeded. So the caller can resume, or stop.
#
# Functions (for an entry `e`, a record field `f`):
#   int  <prefix>_init(<prefix>_driver *d)              zero the driver; the caller then sets d->rec's inputs
#   void <prefix>_free(<prefix>_driver *d)              free every buffer and workspace the driver allocated
#   int  <prefix>_<e>(<prefix>_driver *d)                one call of e on d->rec
#   int  <prefix>_run(<prefix>_driver *d, int (*call)(<prefix>_driver *), int (*stop)(void *),
#                     int (*each)(const <prefix>_driver *, int64_t, void *), void *ctx, int64_t *calls)
#        `call` until the record's Bool `finished` holds, checking `stop(ctx)` before each call (nonzero: return
#        0 with the record where it is, as `runResumable`'s stopRequested); `each` sees the record after each call
#        and may end the run with a nonzero return, which `run` returns. Needs a field `finished`.
# With `barrier = (; group, coordinate, inputs, outputs)`, also
#   int  <prefix>_barrier(<prefix>_driver *d, const bool *masks, int64_t groups, int64_t chains)
#        one barrier of a grouped run, all or nothing: `group` once for each mask (row g of `masks`, `chains` Bools a
#        group; every chain in exactly one group, no group empty), all from the same record, then `coordinate` on the
#        record with every group's outputs in it. Set d->rec.stop before it to end the run there.
# `group` and `coordinate` name two of the entries. `inputs` and `outputs` name the group entry's arrays that hold
# something a chain, as PreWarmupHMC's `online_entries(...; groups = true).groups.per_chain` gives them: each is one block
# a chain along its last axis, in chain order, all of one size. A group's call gets its own chains' blocks of each of
# `inputs` and the record's value of every other input; `outputs`, all of the group entry's outputs, are blocks of the
# same chains, written back to their places. Cutting and joining moves bytes only.
#
# The header holds every entry's C header (each under its own guard, as ReactiveKernels writes them) and the
# driver's declarations; the source includes it and links with the entries' exported C.

const _RKR_SCALARS = Dict("double" => 8, "float" => 4, "int64_t" => 8, "int32_t" => 4, "uint64_t" => 8,
                          "uint32_t" => 4, "bool" => 1, "uint8_t" => 1)

# struct name => [(C type, member)], from a C header ReactiveKernels wrote
function _rkr_structs(header)
    structs = Dict{String,Vector{Tuple{String,String}}}()
    for m in eachmatch(r"typedef struct (\w+) \{\n(.*?)\n\} \1;"s, header)
        structs[m[1]] = map(split(m[2], '\n')) do line
            s = strip(line)
            k = findlast(' ', s)
            (strip(s[1:k-1]), String(rstrip(s[k+1:end], ';')))
        end
    end
    structs
end

# A field's kind: (:scalar, T) | (:vector, T) | (:matrix, T) | (:record, ctype); `output` for an output's buffer
function _rkr_kind(structs, ctype; output = false)
    haskey(_RKR_SCALARS, ctype) && return (:scalar, ctype)
    haskey(structs, ctype) || error("C type $ctype is neither a scalar nor a struct of the header")
    fields = structs[ctype]
    names = last.(fields)
    if names == (output ? ["data", "capacity", "length"] : ["data", "length"])
        return (:vector, replace(first(fields)[1], "const " => "", "*" => ""))
    elseif names == (output ? ["data", "capacity", "rows", "cols"] : ["data", "rows", "cols"])
        return (:matrix, replace(first(fields)[1], "const " => "", "*" => ""))
    end
    output && error("output struct $ctype is not a vector or matrix buffer: $names")
    (:record, ctype)
end

# The entry's name, its input fields and its output fields: name => (kind, C type, member path)
function _rkr_entry(source_or_entry)
    header = source_or_entry isa NamedTuple ? String(source_or_entry.header) :
             ReactiveKernels.cpp_header(source_or_entry isa AbstractString ? source_or_entry : source_or_entry.source)
    m = match(r"int (\w+)\(const (\w+)_inputs\* rk_inputs, \2_outputs\* rk_outputs\);", header)
    (m === nothing || m[1] != m[2]) && error("no record-ABI entry declaration in the header")
    name = m[1]
    occursin("rk_cpp_workspace* $(name)_workspace_new(void);", header) ||
        error("$name: the header declares no workspace (ReactiveKernels 0.1.579 or later)")
    structs = _rkr_structs(header)
    member(f) = String(chopprefix(f, "rk_"))
    inputs = [(member(f), _rkr_kind(structs, t), "rk_inputs." * f) for (t, f) in structs["$(name)_inputs"]]
    top = structs["$(name)_outputs"]
    # one WANT that is a named tuple (`want = :result`) is a record `rk_result` of the named fields: flatten it
    outputs = if length(top) == 1 && top[1][2] == "rk_result" && haskey(structs, top[1][1]) &&
                 !(last.(structs[top[1][1]]) in (["data", "capacity", "length"], ["data", "capacity", "rows", "cols"]))
        [(member(f), _rkr_kind(structs, t; output = true), "rk_result." * f) for (t, f) in structs[top[1][1]]]
    else
        [(member(f), _rkr_kind(structs, t; output = true), f) for (t, f) in top]
    end
    (; name, header, structs, inputs, outputs)
end

_rkr_view_type(prefix, kind) = kind[1] === :vector ? "$(prefix)_vec_$(replace(kind[2], " " => "_"))" :
                               kind[1] === :matrix ? "$(prefix)_mat_$(replace(kind[2], " " => "_"))" :
                               kind[1] === :scalar ? kind[2] : kind[2]

# Copy an input record of one entry's C type into another's, member by member (the same layout, other names)
function _rkr_copy_record!(lines, structs, dst_t, src_t, dst, src, indent)
    df, sf = structs[dst_t], structs[src_t]
    last.(df) == last.(sf) || error("the input records $dst_t and $src_t have different members")
    for ((dt, m), (st, _)) in zip(df, sf)
        dk, sk = _rkr_kind(structs, dt), _rkr_kind(structs, st)
        dk[1] == sk[1] || error("$dst_t.$m and $src_t.$m differ in kind")
        if dk[1] === :scalar
            push!(lines, "$indent$dst.$m = $src.$m;")
        elseif dk[1] === :vector
            push!(lines, "$indent$dst.$m.data = $src.$m.data;", "$indent$dst.$m.length = $src.$m.length;")
        elseif dk[1] === :matrix
            push!(lines, "$indent$dst.$m.data = $src.$m.data;", "$indent$dst.$m.rows = $src.$m.rows;",
                  "$indent$dst.$m.cols = $src.$m.cols;")
        else
            _rkr_copy_record!(lines, structs, dk[2], sk[2], "$dst.$m", "$src.$m", indent)
        end
    end
end

# The barrier's two entries and the names that hold a block a chain, checked against the entries' headers
function _rkr_barrier(E, fields, barrier)
    entry(x) = (k = findfirst(e -> e.name == string(x), E);
                k === nothing ? throw(ArgumentError("barrier entry `$x` is not among the entries")) : E[k])
    group, coordinate = entry(barrier.group), entry(barrier.coordinate)
    inputs, outputs = collect(String, string.(barrier.inputs)), collect(String, string.(barrier.outputs))
    allunique(inputs) && allunique(outputs) || throw(ArgumentError("a barrier's inputs and outputs are distinct names"))
    taken, returned = first.(group.inputs), first.(group.outputs)
    for n in inputs
        n in taken || throw(ArgumentError("$(group.name) takes no input `$n`"))
        fields[n][1] in (:vector, :matrix) || throw(ArgumentError("`$n` holds no block a chain: it is no array"))
    end
    Set(outputs) == Set(returned) || throw(ArgumentError("the barrier's outputs are not the outputs of $(group.name): " *
        join(sort(collect(symdiff(Set(outputs), Set(returned)))), ", ")))
    # a joined array has the shape of the record's, which the group must then have read
    extra = setdiff(outputs, inputs)
    isempty(extra) || throw(ArgumentError("the group's outputs are not all among the barrier's inputs: " * join(extra, ", ")))
    (; group = group.name, coordinate = coordinate.name, inputs, outputs)
end

function resumable_c(entries; prefix::AbstractString = "rkr", barrier = nothing)
    occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", prefix) || throw(ArgumentError("prefix `$prefix` is not a C identifier"))
    E = map(_rkr_entry, collect(entries))
    allunique(getfield.(E, :name)) || throw(ArgumentError("entry names must be distinct"))
    structs = merge(getfield.(E, :structs)...)
    # the record's fields: a name's kind must agree wherever it appears (a nested record by its members)
    fields = Dict{String,Any}()
    order = String[]
    note(name, kind, where) = begin
        if haskey(fields, name)
            k = fields[name]
            same = k[1] == kind[1] && (kind[1] !== :record ? k[2] == kind[2] :
                                       last.(structs[k[2]]) == last.(structs[kind[2]]))
            same || throw(ArgumentError("field `$name` is $(k) in one entry and $(kind) in $where"))
        else
            fields[name] = kind
            push!(order, name)
        end
    end
    for e in E
        for (n, k, _) in e.inputs
            note(n, k, e.name)
        end
        for (n, k, _) in e.outputs
            k[1] === :record && throw(ArgumentError("$(e.name): output `$n` is a record; the driver takes arrays and scalars"))
            note(n, k, e.name)
        end
    end
    haskey(fields, "finished") && fields["finished"] != (:scalar, "bool") &&
        throw(ArgumentError("`finished` must be a Bool scalar"))
    p = prefix
    B = barrier === nothing ? nothing : _rkr_barrier(E, fields, barrier)
    views = unique([k for k in values(fields) if k[1] in (:vector, :matrix)])
    h = String["/* Generated by ReactiveKernelMethods' benchmark/c_emission/resumable_c.jl: a resumable driver of the",
        "   entries " * join(getfield.(E, :name), ", ") * " (plain C11; the C counterpart of runResumable). */",
        "#ifndef $(uppercase(p))_DRIVER_H", "#define $(uppercase(p))_DRIVER_H", "#include <stdint.h>",
        "#include <stdbool.h>", ""]
    for e in E
        push!(h, e.header)
    end
    for k in sort(views; by = string)
        t = _rkr_view_type(p, k)
        push!(h, "typedef struct $t {", "  const $(k[2])* data;",
              k[1] === :vector ? "  int64_t length;" : "  int64_t rows;\n  int64_t cols;", "} $t;")
    end
    push!(h, "/* every field an entry takes or returns, by its name */", "typedef struct $(p)_record {")
    for n in order
        push!(h, "  $(_rkr_view_type(p, fields[n])) $n;")
    end
    push!(h, "} $(p)_record;")
    for e in E
        push!(h, "typedef struct $(p)_entry_$(e.name) {", "  rk_cpp_workspace* workspace;",
              "  int64_t sets;           /* output sets allocated */", "  $(e.name)_outputs* out;   /* each with its buffers */",
              "  int64_t committed;      /* the set the committed record refers to, or -1 */",
              "  int64_t written;        /* the set the open function last wrote, or -1 */",
              "  int64_t* sizes;         /* the elements each array output needed at the last size query */",
              "} $(p)_entry_$(e.name);")
    end
    B === nothing || push!(h, "typedef struct $(p)_buffer {", "  void* data;", "  int64_t bytes;", "} $(p)_buffer;")
    push!(h, "typedef struct $(p)_driver {", "  $(p)_record rec;      /* the committed record: the caller sets its inputs */")
    for e in E
        push!(h, "  $(p)_entry_$(e.name) $(e.name);")
    end
    B === nothing || push!(h, "  $(p)_buffer cut[$(length(B.inputs))];      /* one group's blocks of each input */",
                           "  $(p)_buffer join[2][$(length(B.outputs))];  /* two sets of joined outputs */",
                           "  int64_t joined;         /* the set the committed record refers to, or -1 */")
    push!(h, "} $(p)_driver;", "", "int $(p)_init($(p)_driver *d);", "void $(p)_free($(p)_driver *d);",
          "int64_t $(p)_sizeof(void);  /* sizeof($(p)_driver), for a host that allocates it without this header */")
    for e in E
        push!(h, "int $(p)_$(e.name)($(p)_driver *d);")
    end
    push!(h, "int $(p)_run($(p)_driver *d, int (*call)($(p)_driver *), int (*stop)(void *),",
          "            int (*each)(const $(p)_driver *, int64_t, void *), void *ctx, int64_t *calls);")
    B === nothing ||
        push!(h, "int $(p)_barrier($(p)_driver *d, const bool *masks, int64_t groups, int64_t chains);")
    push!(h, "#endif", "")

    c = String["/* Generated by ReactiveKernelMethods' benchmark/c_emission/resumable_c.jl (see $(p)_driver.h). */",
        "#include <stdlib.h>", "#include <string.h>", "#include \"$(p)_driver.h\"", ""]
    for e in E
        n = e.name
        arrays = [(m, k, path) for (m, k, path) in e.outputs if k[1] in (:vector, :matrix)]
        na = length(arrays)
        T = "$(n)_outputs"
        push!(c, "/* $n: $(length(e.inputs)) inputs, $(length(e.outputs)) outputs, $na of them arrays */")
        # buffers of one set, of the sizes known
        push!(c, "static int $(p)_$(n)_grow($(p)_entry_$(n) *e, int64_t set, const int64_t *need) {",
              "  $T *o = &e->out[set];")
        na == 0 && push!(c, "  (void)o; (void)need;")
        # never a NULL buffer: a NULL output of capacity zero is ReactiveKernels' size query, which writes nothing
        for (j, (m, k, path)) in enumerate(arrays)
            push!(c, "  if (o->$path.data == NULL || o->$path.capacity < need[$(j-1)]) {",
                  "    int64_t n = need[$(j-1)] > 0 ? need[$(j-1)] : 1;",
                  "    void *b = realloc(o->$path.data, (size_t)n * sizeof($(k[2])));",
                  "    if (b == NULL) return 5;", "    o->$path.data = ($(k[2]) *)b;", "    o->$path.capacity = n;",
                  "  }")
        end
        push!(c, "  return 0;", "}")
        push!(c, "static int $(p)_$(n)_sets($(p)_entry_$(n) *e, int64_t sets) {", "  if (e->sets >= sets) return 0;",
              "  $T *o = ($T *)realloc(e->out, (size_t)sets * sizeof($T));", "  if (o == NULL) return 5;",
              "  memset(o + e->sets, 0, (size_t)(sets - e->sets) * sizeof($T));", "  e->out = o;",
              "  int64_t from = e->sets;", "  e->sets = sets;",
              "  if (e->sizes != NULL)", "    for (int64_t s = from; s < sets; ++s) {",
              "      int status = $(p)_$(n)_grow(e, s, e->sizes);", "      if (status) return status;", "    }",
              "  return 0;", "}")
        # one call: inputs from rec, outputs into a set that neither the committed record nor this function's refers to,
        # published to rec
        push!(c, "static int $(p)_call_$(n)($(p)_driver *d, $(p)_record *rec) {",
              "  $(p)_entry_$(n) *e = &d->$n;", "  $(n)_inputs in;", "  memset(&in, 0, sizeof in);")
        isempty(e.inputs) && push!(c, "  (void)rec;")
        for (m, k, path) in e.inputs
            src = "rec->$m"
            f = chopprefix(path, "rk_inputs.")
            if k[1] === :scalar
                push!(c, "  in.$f = $src;")
            elseif k[1] === :vector
                push!(c, "  in.$f.data = $src.data;", "  in.$f.length = $src.length;")
            elseif k[1] === :matrix
                push!(c, "  in.$f.data = $src.data;", "  in.$f.rows = $src.rows;", "  in.$f.cols = $src.cols;")
            else
                _rkr_copy_record!(c, structs, k[2], fields[m][2], "in.$f", src, "  ")
            end
        end
        push!(c, "  if (e->workspace == NULL) e->workspace = $(n)_workspace_new();", "  if (e->workspace == NULL) return 5;",
              "  int64_t set = 0;", "  while (set == e->committed || set == e->written) ++set;",
              "  int status = 0;")
        if na > 0
            # the size query (ReactiveKernels' null buffers of capacity zero: an evaluation that writes only lengths)
            push!(c, "  int64_t got[$na];")
            query = String["    $T q;", "    memset(&q, 0, sizeof q);",
                           "    status = $(n)_ws(e->workspace, &in, &q);", "    if (status) return status;",
                           "    if (e->sizes == NULL && (e->sizes = (int64_t *)calloc($na, sizeof(int64_t))) == NULL) return 5;"]
            for (j, (m, k, path)) in enumerate(arrays)
                size = k[1] === :vector ? "q.$path.length" : "q.$path.rows * q.$path.cols"
                push!(query, "    got[$(j-1)] = $size;", "    if (e->sizes[$(j-1)] < got[$(j-1)]) e->sizes[$(j-1)] = got[$(j-1)];")
            end
            push!(c, "  (void)got;", "  if (e->sizes == NULL) {", query..., "  }")
        end
        push!(c, "  status = $(p)_$(n)_sets(e, set + 1);", "  if (status) return status;",
              na > 0 ? "  if ((status = $(p)_$(n)_grow(e, set, e->sizes)) != 0) return status;" : "",
              "  $T *o = &e->out[set];", "  status = $(n)_ws(e->workspace, &in, o);")
        if na > 0
            # short buffers (an output grew since the sizes were known): ask again, grow, call again
            push!(c, "  if (status == 6) {", query..., "    status = $(p)_$(n)_grow(e, set, e->sizes);",
                  "    if (status) return status;", "    status = $(n)_ws(e->workspace, &in, o);", "  }")
        end
        push!(c, "  if (status) return status;")
        for (m, k, path) in e.outputs
            if k[1] === :scalar
                push!(c, "  rec->$m = o->$path;")
            elseif k[1] === :vector
                push!(c, "  rec->$m.data = o->$path.data;", "  rec->$m.length = o->$path.length;")
            else
                push!(c, "  rec->$m.data = o->$path.data;", "  rec->$m.rows = o->$path.rows;",
                      "  rec->$m.cols = o->$path.cols;")
            end
        end
        push!(c, "  e->written = set;", "  return 0;", "}")
    end
    # transactions
    push!(c, "static void $(p)_begin($(p)_driver *d) {", ["  d->$(e.name).written = -1;" for e in E]..., "}",
          "static void $(p)_commit($(p)_driver *d, const $(p)_record *rec) {")
    for e in E
        push!(c, "  if (d->$(e.name).written >= 0) d->$(e.name).committed = d->$(e.name).written;")
    end
    push!(c, "  d->rec = *rec;", "  $(p)_begin(d);", "}")
    push!(c, "int $(p)_init($(p)_driver *d) {", "  memset(d, 0, sizeof *d);")
    for e in E
        push!(c, "  d->$(e.name).committed = -1;", "  d->$(e.name).written = -1;")
    end
    B === nothing || push!(c, "  d->joined = -1;")
    push!(c, "  return 0;", "}", "int64_t $(p)_sizeof(void) { return (int64_t)sizeof($(p)_driver); }")
    push!(c, "void $(p)_free($(p)_driver *d) {")
    for e in E
        n = e.name
        arrays = [path for (m, k, path) in e.outputs if k[1] in (:vector, :matrix)]
        push!(c, "  for (int64_t s = 0; s < d->$n.sets; ++s) {",
              ["    free(d->$n.out[s].$path.data);" for path in arrays]..., "  }", "  free(d->$n.out);",
              "  free(d->$n.sizes);", "  if (d->$n.workspace != NULL) $(n)_workspace_free(d->$n.workspace);")
    end
    B === nothing || push!(c, "  for (int64_t j = 0; j < $(length(B.inputs)); ++j) free(d->cut[j].data);",
                           "  for (int64_t j = 0; j < $(length(B.outputs)); ++j) {", "    free(d->join[0][j].data);",
                           "    free(d->join[1][j].data);", "  }")
    push!(c, "  memset(d, 0, sizeof *d);", "}")
    for e in E
        push!(c, "int $(p)_$(e.name)($(p)_driver *d) {", "  $(p)_record rec = d->rec;", "  $(p)_begin(d);",
              "  int status = $(p)_call_$(e.name)(d, &rec);", "  if (status) { $(p)_begin(d); return status; }",
              "  $(p)_commit(d, &rec);", "  return 0;", "}")
    end
    fin = haskey(fields, "finished")
    push!(c, "int $(p)_run($(p)_driver *d, int (*call)($(p)_driver *), int (*stop)(void *),",
          "            int (*each)(const $(p)_driver *, int64_t, void *), void *ctx, int64_t *calls) {",
          "  int64_t n = 0;", "  int status = 0;")
    if fin
        push!(c, "  while (!d->rec.finished) {", "    if (stop != NULL && stop(ctx)) break;",
              "    status = call(d);", "    if (status) break;", "    ++n;",
              "    if (each != NULL && (status = each(d, n, ctx)) != 0) break;", "  }")
    else
        push!(c, "  (void)call; (void)stop; (void)each; (void)ctx;", "  status = 1;  /* no entry returns `finished` */")
    end
    push!(c, "  if (calls != NULL) *calls = n;", "  return status;", "}")
    B === nothing || _rkr_barrier_c!(c, p, B, fields)
    (; header = join(h, "\n"), source = join(c, "\n") * "\n", entries = getfield.(E, :name),
       fields = [(n, fields[n]) for n in order])
end

# The C of `<prefix>_barrier`: for each group cut its blocks out of the committed record, call the group entry on them,
# and write the returned blocks to the same chains' places in a set of joined arrays the committed record does not refer
# to; then the coordinator on the record that refers to that set.
function _rkr_barrier_c!(c, p, B, fields)
    size_of(k) = "(int64_t)sizeof($(k[2]))"
    rows(k, x) = k[1] === :vector ? "1" : "$x.rows"
    last(k, x) = k[1] === :vector ? "$x.length" : "$x.cols"
    push!(c, "/* the bytes of one chain's block in an array of rows x cols elements, or -1 when it holds no equal blocks */",
          "static int64_t $(p)_block(const void *data, int64_t rows, int64_t cols, int64_t chains, int64_t size) {",
          "  if (rows < 0 || cols < 0 || cols % chains != 0) return -1;",
          "  int64_t bytes = rows * (cols / chains) * size;", "  return bytes > 0 && data == NULL ? -1 : bytes;", "}",
          "static int $(p)_reserve($(p)_buffer *b, int64_t bytes) {",
          "  if (b->data != NULL && b->bytes >= bytes) return 0;", "  int64_t n = bytes > 0 ? bytes : 1;",
          "  void *data = realloc(b->data, (size_t)n);", "  if (data == NULL) return 5;", "  b->data = data;",
          "  b->bytes = n;", "  return 0;", "}",
          "/* the blocks of the mask's chains, between their places among all chains' and one after another */",
          "static void $(p)_cut(void *part, const void *all, int64_t block, const bool *mask, int64_t chains) {",
          "  char *to = (char *)part;", "  for (int64_t c = 0; c < chains && block > 0; ++c)", "    if (mask[c]) {",
          "      memcpy(to, (const char *)all + c * block, (size_t)block);", "      to += block;", "    }", "}",
          "static void $(p)_join(void *all, const void *part, int64_t block, const bool *mask, int64_t chains) {",
          "  const char *from = (const char *)part;", "  for (int64_t c = 0; c < chains && block > 0; ++c)",
          "    if (mask[c]) {", "      memcpy((char *)all + c * block, from, (size_t)block);", "      from += block;", "    }", "}")
    push!(c, "int $(p)_barrier($(p)_driver *d, const bool *masks, int64_t groups, int64_t chains) {",
          "  if (masks == NULL || groups < 1 || chains < 1) return 1;",
          "  for (int64_t c = 0; c < chains; ++c) {", "    int64_t in = 0;",
          "    for (int64_t k = 0; k < groups; ++k) in += masks[k * chains + c] ? 1 : 0;",
          "    if (in != 1) return 1;  /* every chain in exactly one group */", "  }",
          "  const $(p)_record *all = &d->rec;", "  const int64_t set = d->joined == 0 ? 1 : 0;",
          "  $(p)_buffer *joined = d->join[set];", "  int status = 0;", "  /* the bytes a chain of each per-chain array */",
          "  int64_t block[$(length(B.inputs))];")
    for (j, n) in enumerate(B.inputs)
        k = fields[n]
        push!(c, "  block[$(j-1)] = $(p)_block(all->$n.data, $(rows(k, "all->$n")), $(last(k, "all->$n")), chains, $(size_of(k)));  /* $n */")
    end
    push!(c, "  for (int64_t j = 0; j < $(length(B.inputs)); ++j)", "    if (block[j] < 0) return 1;")
    at = [findfirst(==(n), B.inputs) - 1 for n in B.outputs]
    for (j, n) in enumerate(B.outputs)
        push!(c, "  if ((status = $(p)_reserve(&joined[$(j-1)], block[$(at[j])] * chains)) != 0) return status;")
    end
    push!(c, "  $(p)_begin(d);", "  for (int64_t k = 0; k < groups; ++k) {", "    const bool *mask = masks + k * chains;",
          "    int64_t mine = 0;", "    for (int64_t c = 0; c < chains; ++c) mine += mask[c] ? 1 : 0;",
          "    if (mine == 0) { $(p)_begin(d); return 1; }", "    $(p)_record part = *all;",
          "    for (int64_t j = 0; j < $(length(B.inputs)); ++j)",
          "      if ((status = $(p)_reserve(&d->cut[j], block[j] * mine)) != 0) { $(p)_begin(d); return status; }")
    for (j, n) in enumerate(B.inputs)
        k = fields[n]
        push!(c, "    $(p)_cut(d->cut[$(j-1)].data, all->$n.data, block[$(j-1)], mask, chains);",
              "    part.$n.data = (const $(k[2]) *)d->cut[$(j-1)].data;",
              "    part.$(last(k, n)) = $(last(k, "all->$n")) / chains * mine;")
    end
    push!(c, "    if ((status = $(p)_call_$(B.group)(d, &part)) != 0) { $(p)_begin(d); return status; }")
    for (j, n) in enumerate(B.outputs)
        k = fields[n]
        shape = "part.$(last(k, n)) != $(last(k, "all->$n")) / chains * mine"
        k[1] === :matrix && (shape *= " || part.$n.rows != all->$n.rows")
        push!(c, "    if ($shape) { $(p)_begin(d); return 2; }",
              "    $(p)_join(joined[$(j-1)].data, part.$n.data, block[$(at[j])], mask, chains);")
    end
    push!(c, "    d->$(B.group).written = -1;  /* joined: the record never refers to a group's own outputs */", "  }",
          "  $(p)_record rec = *all;")
    for (j, n) in enumerate(B.outputs)
        push!(c, "  rec.$n.data = (const $(fields[n][2]) *)joined[$(j-1)].data;")
    end
    push!(c, "  if ((status = $(p)_call_$(B.coordinate)(d, &rec)) != 0) { $(p)_begin(d); return status; }",
          "  d->joined = set;", "  $(p)_commit(d, &rec);", "  return 0;", "}")
end
