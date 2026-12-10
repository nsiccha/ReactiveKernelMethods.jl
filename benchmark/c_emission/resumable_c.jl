# A resumable driver in plain C for several record-ABI entries of one emitted bundle: the C counterpart of
# `runResumable` (js/resumable_driver.mjs), for a host such as an R package's `.Call` (todo 15frl60).
#
#   resumable_c(entries; prefix = "rkr", aux = "b_", barrier = nothing) -> (; header, source)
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
# its inputs, as `runResumable` calls `entry({ ...inputs, ...last })`. An input named `<aux><name>` reads `<name>`
# from a second record (`b_X` from a group's part, as PreWarmupHMC's absorb takes it).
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
# length, 3 bounds, 4 domain, 5 allocation, 6 output capacity, ...), 5 when the driver cannot allocate, or 1 when
# its own arguments are malformed (a mask that is not a partition). It never aborts or longjmps, and a failed
# function leaves the record as it was: calls write only into sets the committed record does not refer to, and the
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
# With `barrier = (; group, absorb, coordinate, mine = :mine)` (entry names), also
#   int  <prefix>_barrier(<prefix>_driver *d, const bool *masks, int64_t groups, int64_t chains)
#        one barrier of a grouped run: `group` once for each mask (row g of `masks`, `chains` Bools a group, every
#        chain in exactly one group) from the same record, each group's outputs folded in by `absorb` in order, then
#        `coordinate`, all or nothing. Set d->rec.stop before it to end the run there.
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

function resumable_c(entries; prefix::AbstractString = "rkr", aux::AbstractString = "b_", barrier = nothing)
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
            startswith(n, aux) && continue
            note(n, k, e.name)
        end
        for (n, k, _) in e.outputs
            k[1] === :record && throw(ArgumentError("$(e.name): output `$n` is a record; the driver takes arrays and scalars"))
            note(n, k, e.name)
        end
    end
    for e in E, (n, k, _) in e.inputs
        startswith(n, aux) || continue
        haskey(fields, chopprefix(n, aux)) || throw(ArgumentError("$(e.name) takes `$n`, but no entry has `$(chopprefix(n, aux))`"))
    end
    haskey(fields, "finished") && fields["finished"] != (:scalar, "bool") &&
        throw(ArgumentError("`finished` must be a Bool scalar"))
    p = prefix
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
    push!(h, "typedef struct $(p)_driver {", "  $(p)_record rec;      /* the committed record: the caller sets its inputs */")
    for e in E
        push!(h, "  $(p)_entry_$(e.name) $(e.name);")
    end
    barrier === nothing || push!(h, "  $(p)_record* parts;    /* a barrier's group outputs */", "  int64_t nparts;")
    push!(h, "} $(p)_driver;", "", "int $(p)_init($(p)_driver *d);", "void $(p)_free($(p)_driver *d);",
          "int64_t $(p)_sizeof(void);  /* sizeof($(p)_driver), for a host that allocates it without this header */")
    for e in E
        push!(h, "int $(p)_$(e.name)($(p)_driver *d);")
    end
    push!(h, "int $(p)_run($(p)_driver *d, int (*call)($(p)_driver *), int (*stop)(void *),",
          "            int (*each)(const $(p)_driver *, int64_t, void *), void *ctx, int64_t *calls);")
    barrier === nothing ||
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
        # one call: inputs from rec (and aux), outputs into `set` (or the next free one), published to rec
        push!(c, "static int $(p)_call_$(n)($(p)_driver *d, $(p)_record *rec, const $(p)_record *aux, int64_t set) {",
              "  $(p)_entry_$(n) *e = &d->$n;", "  $(n)_inputs in;", "  memset(&in, 0, sizeof in);")
        any(i -> startswith(i[1], aux), e.inputs) || push!(c, "  (void)aux;")
        for (m, k, path) in e.inputs
            src = startswith(m, aux) ? "aux->$(chopprefix(m, aux))" : "rec->$m"
            f = chopprefix(path, "rk_inputs.")
            if startswith(m, aux)
                push!(c, "  if (aux == NULL) return 1;")
            end
            if k[1] === :scalar
                push!(c, "  in.$f = $src;")
            elseif k[1] === :vector
                push!(c, "  in.$f.data = $src.data;", "  in.$f.length = $src.length;")
            elseif k[1] === :matrix
                push!(c, "  in.$f.data = $src.data;", "  in.$f.rows = $src.rows;", "  in.$f.cols = $src.cols;")
            else
                rt = fields[startswith(m, aux) ? chopprefix(m, aux) : m][2]
                _rkr_copy_record!(c, structs, k[2], rt, "in.$f", src, "  ")
            end
        end
        push!(c, "  if (e->workspace == NULL) e->workspace = $(n)_workspace_new();", "  if (e->workspace == NULL) return 5;",
              "  if (set < 0) {", "    set = 0;", "    while (set == e->committed || set == e->written) ++set;", "  }",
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
    push!(c, "  return 0;", "}", "int64_t $(p)_sizeof(void) { return (int64_t)sizeof($(p)_driver); }")
    push!(c, "void $(p)_free($(p)_driver *d) {")
    for e in E
        n = e.name
        arrays = [path for (m, k, path) in e.outputs if k[1] in (:vector, :matrix)]
        push!(c, "  for (int64_t s = 0; s < d->$n.sets; ++s) {",
              ["    free(d->$n.out[s].$path.data);" for path in arrays]..., "  }", "  free(d->$n.out);",
              "  free(d->$n.sizes);", "  if (d->$n.workspace != NULL) $(n)_workspace_free(d->$n.workspace);")
    end
    barrier === nothing || push!(c, "  free(d->parts);")
    push!(c, "  memset(d, 0, sizeof *d);", "}")
    for e in E
        push!(c, "int $(p)_$(e.name)($(p)_driver *d) {", "  $(p)_record rec = d->rec;", "  $(p)_begin(d);",
              "  int status = $(p)_call_$(e.name)(d, &rec, NULL, -1);", "  if (status) { $(p)_begin(d); return status; }",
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
    if barrier !== nothing
        g, a, co, mine = string(barrier.group), string(barrier.absorb), string(barrier.coordinate), string(get(barrier, :mine, :mine))
        for x in (g, a, co)
            x in getfield.(E, :name) || throw(ArgumentError("barrier entry `$x` is not among the entries"))
        end
        get(fields, mine, nothing) == (:vector, "bool") || throw(ArgumentError("`$mine` must be a Bool vector"))
        push!(c, "int $(p)_barrier($(p)_driver *d, const bool *masks, int64_t groups, int64_t chains) {",
              "  if (masks == NULL || groups < 1 || chains < 1) return 1;",
              "  for (int64_t c = 0; c < chains; ++c) {", "    int64_t in = 0;",
              "    for (int64_t k = 0; k < groups; ++k) in += masks[k * chains + c] ? 1 : 0;",
              "    if (in != 1) return 1;  /* every chain in exactly one group */", "  }",
              "  if (d->nparts < groups) {",
              "    $(p)_record *parts = ($(p)_record *)realloc(d->parts, (size_t)groups * sizeof($(p)_record));",
              "    if (parts == NULL) return 5;", "    d->parts = parts;", "    d->nparts = groups;", "  }",
              "  $(p)_begin(d);", "  int status = 0;", "  for (int64_t k = 0; k < groups && status == 0; ++k) {",
              "    d->parts[k] = d->rec;", "    d->parts[k].$mine.data = masks + k * chains;",
              "    d->parts[k].$mine.length = chains;",
              "    /* group k's own set, never one the committed record refers to (a one-call $g) */",
              "    int64_t set = k + (d->$g.committed >= 0 && k >= d->$g.committed ? 1 : 0);",
              "    status = $(p)_call_$g(d, &d->parts[k], NULL, set);", "  }",
              "  d->$g.written = -1;  /* the groups' outputs reach the record through $a only */",
              "  $(p)_record rec = d->rec;", "  for (int64_t k = 0; k < groups && status == 0; ++k) {",
              "    rec.$mine.data = masks + k * chains;", "    rec.$mine.length = chains;",
              "    status = $(p)_call_$a(d, &rec, &d->parts[k], -1);", "  }",
              "  rec.$mine = d->rec.$mine;",
              "  if (status == 0) status = $(p)_call_$co(d, &rec, NULL, -1);",
              "  if (status) { $(p)_begin(d); return status; }", "  $(p)_commit(d, &rec);", "  return 0;", "}")
    end
    (; header = join(h, "\n"), source = join(c, "\n") * "\n", entries = getfield.(E, :name),
       fields = [(n, fields[n]) for n in order])
end
