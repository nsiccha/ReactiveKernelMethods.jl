# wasm32 acceptance of the browser pieces: the NUTS segment, the initial
# step-size search and the variate generator built for wasm32-wasip1 and run
# in Node, and the JavaScript driver (`js/resumable_driver.mjs`) calling a
# resumable entry through ReactiveKernels' generated binding. Deterministic
# synthetic inputs only: no fit.
#
# 1. Entries: `segment_cbe.jl`'s generated C11 hosts, built natively and for
#    wasm32 (`wasm_bundle.jl`), print the same lines: every case, the split
#    runs and every failure. The segments are those of `segment_cbe.jl`: both
#    rules on the Gaussian target, and DynamicHMC's on the Student-t target
#    whose gradient static Enzyme takes in the emitted code.
# 2. The driver: `wasm_sources` of a synthetic resumable entry (it sums a
#    vector a chunk at a time; its state, the next index and the running total,
#    are outputs it takes back) and its start entry, linked into one module that
#    imports nothing, runs in Node until the entry reports `finished`. Every
#    call's outputs equal the same entries run natively in Julia bit for bit, a
#    stop request ends the run between calls, and the stopped run resumed from
#    the outputs it returned ends as the whole run does.
# 3. Eigen: the low-rank segment, whose metric's matrix-vector products use
#    Eigen (the wasm target's default backend), is also an entry of step 1. Its
#    objects linked alone as a library module import nothing; the same source
#    with Eigen's assertions taken back makes a module that imports WASI's
#    stdio, which `wasm_link` refuses.
#
# Including `test/nuts_segment.jl` and `test/nuts_segment_enzyme.jl` runs their
# native and compiled testsets first, unless a session has loaded them already.
# The toolchain variables are documented in `wasm_bundle.jl`. Keep the generated
# sources private.
isdefined(Main, :PortableNUTSSegment) || include(joinpath(@__DIR__, "..", "..", "test", "nuts_segment.jl"))
isdefined(Main, :PortableNUTSSegmentEnzyme) || include(joinpath(@__DIR__, "..", "..", "test", "nuts_segment_enzyme.jl"))

module PortableNUTSSegmentWasm
using Test, Random
using ReactiveKernelMethods
using ..PortableNUTSSegment: segment, cases, native, case, failures, host_source, compile_and_run,
    tool, required, llvm_clang, llvm_opt, GAUSSIAN, STUDENT,
    lowrank_segment, lowrank_cases, with_directions, LOWRANK_ENTRY,
    search_method, search_cases, search_native, search_case, search_failures, search_host_source,
    VARIATE_CASES, variate_args, variate_refusals, variates_host_source
const RKM = ReactiveKernelMethods
include("cbe_bundle.jl")   # tool, required
include("wasm_bundle.jl")

# ---------------------------------------------------------------- 1. the entries

# The low-rank segment's metric multiplies by its directions, so its C++ calls Eigen, the wasm target's default
# matrix-vector backend; the other entries make no matrix-vector product.
const LOWRANK_EXEMPLAR = with_directions(Xoshiro(1), case(Xoshiro(1), 2, 3, 4), 2)
lowrank_source(m) = nuts_segment_cpp_source(m; LOWRANK_EXEMPLAR...)

# The segment of one rule and target model; the Student-t target's gradient is static Enzyme's in the emitted code
# (`test/ad_target.jl`), so its wasm32 object is the one that shows the Enzyme pass works for that target.
function segment_build(rule, root, label; model=GAUSSIAN, tools...)
    m = segment(rule; model)
    all_cases = cases(; model)
    expected = map(args -> native(m, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, 4; model)
    host = host_source(:nuts_segment, all_cases, expected; failures=failures(all_cases[end], expected[end]))
    wasm_host_bundle(joinpath(root, label), nuts_segment_cpp_source(m; exemplar...),
        nuts_segment_cpp_header(m; exemplar...), host; tools...)
end

function entry_bundles(root; tools...)
    builds = Pair{String,Function}[]
    for rule in (:dynamichmc, :blackjax)
        push!(builds, "segment $rule" => () -> segment_build(rule, root, "segment-$rule"; tools...))
    end
    push!(builds, "segment dynamichmc, AD target" =>
        () -> segment_build(:dynamichmc, root, "segment-dynamichmc-student"; model=STUDENT, tools...))
    push!(builds, "segment dynamichmc, low-rank metric" => () -> begin
        m = lowrank_segment(:dynamichmc)
        all_cases = lowrank_cases(3)
        expected = map(a -> native(m, a), all_cases)
        host = host_source(:nuts_segment, all_cases, expected; entry=LOWRANK_ENTRY)
        wasm_host_bundle(joinpath(root, "segment-dynamichmc-lowrank"), lowrank_source(m),
            nuts_segment_cpp_header(m; LOWRANK_EXEMPLAR...), host; tools...)
    end)
    push!(builds, "step-size search" => () -> begin
        m = search_method()
        all_cases = search_cases()
        expected = map(args -> search_native(m, args), all_cases)
        ex = search_case(Xoshiro(1), 2)
        host = search_host_source(all_cases, expected; failures=search_failures(all_cases[2]))
        wasm_host_bundle(joinpath(root, "step-size-search"), nuts_step_size_search_cpp_source(m; ex...),
            nuts_step_size_search_cpp_header(m; ex...), host; tools...)
    end)
    push!(builds, "variates" => () -> begin
        all_cases = map(variate_args, VARIATE_CASES)
        expected = map(a -> nuts_variates(a...), all_cases)
        host = variates_host_source(all_cases, expected; refusals=variate_refusals(all_cases[1], expected[1]))
        wasm_host_bundle(joinpath(root, "variates"), nuts_variates_cpp_source(), nuts_variates_cpp_header(), host;
            tools...)
    end)
    builds
end

# ---------------------------------------------------------------- 2. the driver

# `js/resumable_driver.mjs` calls one resumable entry until the entry reports `finished`, giving each call back what
# the last returned. A synthetic entry with that contract: it sums `values` a chunk at a time; its state, the next index
# and the running total, are separate outputs it also takes, as PreWarmupHMC's warm-up entries carry theirs.
# `chunk_start` computes the first state, as a sampler's start entry would.
ReactiveKernels.@kernel chunk_start(offset::Int64) = begin
    result = (next = offset, total = 0.0)
end
ReactiveKernels.@kernel chunk_sum(values::Vector{Float64}, chunk::Int64, next::Int64, total::Float64) = begin
    result = begin
        last_index = min(next + chunk - 1, length(values))
        taken = [values[i] for i in next:last_index]
        (next = last_index + 1, total = total + sum(taken), taken = taken, finished = last_index >= length(values))
    end
end
const VALUES = [0.5, -1.25, 2.0, 0.75, 3.5, -0.125, 1.0, 4.25, -2.5, 0.375]   # dyadic: every sum is exact
const CHUNK = 4

chunk_entries() = [ReactiveKernels.cpp_entry(chunk_start; want=:result, name=:chunk_start),
                   ReactiveKernels.cpp_entry(chunk_sum; want=:result, name=:chunk_sum)]

# The bundle linked into one module with no entry point.
function resumable_module(dir; tools...)
    bundle = wasm_sources(dir, chunk_entries(); inputs=(; values=VALUES, chunk=CHUNK))
    objects = String[]
    for e in bundle.entries
        append!(objects, wasm_object(bundle.paths[e.name], joinpath(dir, "export-$(e.name)"); tools...).objects)
    end
    push!(objects, wasm_c_object(bundle.paths.bindings_c, joinpath(dir, "bindings.o"); strict=false, tools...))
    (; bundle, wasm=wasm_link(joinpath(dir, "resumable.wasm"), objects; command=false, tools...))
end

function run_resumable(dir, wasm; stop_after=nothing, then_resume::Bool=false, node, _...)
    spec = joinpath(dir, "run-$(something(stop_after, "all"))$(then_resume ? "-resumed" : "").json")
    write(spec, stop_after === nothing ? "{}" : "{\"stopAfter\": $stop_after, \"thenResume\": $then_resume}")
    read(`$node --no-warnings $(joinpath(@__DIR__, "run_resumable.mjs")) $dir $wasm $spec`, String)
end

# The lines `run_resumable.mjs` prints, from the same entries run natively in Julia.
bits(x::Float64) = string(reinterpret(UInt64, x); base=16, pad=16)
function native_lines(; stop_after=nothing)
    start, step = ReactiveKernels.prepare(chunk_start; want=:result), ReactiveKernels.prepare(chunk_sum; want=:result)
    state, calls, io = start(1), 0, IOBuffer()
    while true
        stop_after !== nothing && calls >= stop_after && break
        state = step(VALUES, CHUNK, state.next, state.total)
        calls += 1
        println(io, "call $calls next $(state.next) finished $(state.finished)")
        println(io, join(["taken"; bits.(collect(state.taken))], ' '))
        println(io, "total $(bits(state.total))")
        state.finished && return String(take!(io)) *
            "end finished true stopped false calls $calls next $(state.next) total $(bits(state.total))\n"
    end
    String(take!(io)) * "end finished false stopped true calls $calls next $(state.next) total $(bits(state.total))\n"
end

# `inputs.mjs` as Node imports it: every number as its IEEE bits, matrices as `rows cols` then their data. The inputs
# cover what a resumable entry's fixed inputs hold: NaN report buffers, infinities, signed zero, integer and Bool
# vectors, float and integer matrices, a nested record.
const LITERALS = (; nan=NaN, low=-Inf, high=Inf, zero=-0.0, tenth=0.1, n=3, flags=[true, false],
                  v=[NaN, 0.5, -1e-300], ints=[1, -2, 3], m=[1.0 2.5; -3.0 0.125; 4.0 NaN], im=[1 2; 3 4],
                  record=(; a=1.5, b=[7, 8]))
literal_line(k, x::Bool) = "$k bool $x"
literal_line(k, x::Integer) = "$k int $x"
literal_line(k, x::AbstractFloat) = "$k f64 $(bits(x))"
literal_line(k, x::AbstractVector{Bool}) = "$k bools $(join(x, ' '))"
literal_line(k, x::AbstractVector{<:Integer}) = "$k ints $(join(x, ' '))"
literal_line(k, x::AbstractVector{<:AbstractFloat}) = "$k f64s $(join(bits.(x), ' '))"
literal_line(k, x::AbstractMatrix{<:Integer}) = "$k matrix $(size(x, 1)) $(size(x, 2)) ints $(join(vec(x), ' '))"
literal_line(k, x::AbstractMatrix{<:AbstractFloat}) = "$k matrix $(size(x, 1)) $(size(x, 2)) f64s $(join(bits.(vec(x)), ' '))"
literal_line(k, x::NamedTuple) = join((literal_line("$k.$j", y) for (j, y) in pairs(x)), '\n')
function literal_inputs(root; node, _...)
    dir = mkpath(joinpath(root, "literals"))
    bundle = wasm_sources(dir, chunk_entries(); inputs=LITERALS)
    script = """
    const { inputs } = await import(process.argv[1]);
    const view = new DataView(new ArrayBuffer(8));
    const bits = (x) => (view.setFloat64(0, x), view.getBigUint64(0).toString(16).padStart(16, '0'));
    const line = (k, x) => {
      if (typeof x === 'boolean') return `\${k} bool \${x}`;
      // every float of LITERALS is non-integral or -0.0, so an integral number is an integer input
      if (typeof x === 'number') return Number.isInteger(x) && !Object.is(x, -0) ? `\${k} int \${x}` : `\${k} f64 \${bits(x)}`;
      if (x instanceof Float64Array) return `\${k} f64s \${Array.from(x, bits).join(' ')}`;
      if (Array.isArray(x)) return typeof x[0] === 'boolean' ? `\${k} bools \${x.join(' ')}` : `\${k} ints \${x.join(' ')}`;
      if ('data' in x) return `\${k} matrix \${x.rows} \${x.cols} ` +
        (x.data instanceof Float64Array ? `f64s \${Array.from(x.data, bits).join(' ')}` : `ints \${x.data.join(' ')}`);
      return Object.entries(x).map(([j, y]) => line(`\${k}.\${j}`, y)).join('\\n');
    };
    console.log(Object.entries(inputs).map(([k, x]) => line(k, x)).join('\\n'));
    """
    got = read(`$node --no-warnings --input-type=module -e $script $(bundle.paths.inputs)`, String)
    want = join((literal_line(k, x) for (k, x) in pairs(LITERALS)), '\n') * "\n"
    (; got, want, path=bundle.paths.inputs)
end

# What the module imports and exports, from its own sections (Node's WebAssembly.Module).
function module_interface(wasm; node, _...)
    script = "const m = new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));" *
        "console.log(JSON.stringify({imports: WebAssembly.Module.imports(m).length, " *
        "exports: WebAssembly.Module.exports(m).map(e => e.name).sort()}))"
    read(`$node --no-warnings -e $script $wasm`, String)
end

function driver_checks(root; tools...)
    dir = mkpath(joinpath(root, "driver"))
    (; bundle, wasm) = resumable_module(dir; tools...)
    full = run_resumable(dir, wasm; tools...)
    write(joinpath(dir, "node.out"), full)
    calls = count(startswith("call "), split(full, '\n'))
    interface = module_interface(wasm; tools...)
    println("driver: $calls calls in Node, equals native Julia=$(full == native_lines()), module $(filesize(wasm)) bytes, ",
        "$interface -> $dir")
    @testset "the driver calls the entry until it reports finished" begin
        @test calls == cld(length(VALUES), CHUNK)
        @test full == native_lines()
        @test endswith(full, "end finished true stopped false calls $calls next $(length(VALUES) + 1) " *
            "total $(bits(sum(VALUES)))\n")
    end
    @testset "a stop request ends the run between calls" begin
        stopped = run_resumable(dir, wasm; stop_after=2, tools...)
        @test stopped == native_lines(; stop_after=2)
        @test startswith(full, first(stopped, findlast("end ", stopped).start - 1))
        @test endswith(stopped, "\n") && occursin("end finished false stopped true calls 2 ", stopped)
    end
    @testset "a stopped run resumes from the outputs it returned" begin
        # the stopped run's lines, then the whole run's after its first two calls (three lines each)
        resumed = run_resumable(dir, wasm; stop_after=2, then_resume=true, tools...)
        rest = join(split(full, '\n')[7:end], '\n')
        @test resumed == native_lines(; stop_after=2) * rest
    end
    @testset "inputs.mjs holds the inputs bit for bit" begin
        literals = literal_inputs(root; tools...)
        @test literals.got == literals.want
        literals.got == literals.want || println(literals.got, "\nwanted\n", literals.want)
    end
    @testset "the module imports nothing" begin
        @test interface == "{\"imports\":0,\"exports\":[\"chunk_start\",\"chunk_sum\",\"memory\",\"rk_wasm_alloc\",\"rk_wasm_free\"]}\n"
    end
    dir
end

# ---------------------------------------------------------------- 3. a module that calls Eigen

# The low-rank segment's entry linked alone as a library module that exports it imports nothing: ReactiveKernels
# 0.2.92's export.py compiles with EIGEN_NO_DEBUG and supplies operator-new.o. The control is the same source with
# Eigen's assertions taken back (`#undef EIGEN_NO_DEBUG`, as RK's export README says): its failure handler writes to
# standard error, so that module imports WASI's stdio, and `wasm_link` refuses it.
function eigen_checks(root; tools...)
    dir = mkpath(joinpath(root, "eigen"))
    source = lowrank_source(lowrank_segment(:dynamichmc))
    write(joinpath(dir, "kernel.cpp"), source)
    write(joinpath(dir, "asserting.cpp"), "#undef EIGEN_NO_DEBUG\n" * source)
    kernel = wasm_object(joinpath(dir, "kernel.cpp"), joinpath(dir, "export"); tools...)
    wasm = wasm_link(joinpath(dir, "lowrank.wasm"), kernel.objects; command=false, exports=["nuts_segment"], tools...)
    asserting = wasm_object(joinpath(dir, "asserting.cpp"), joinpath(dir, "export-asserting"); tools...)
    refused = try
        wasm_link(joinpath(dir, "asserting.wasm"), asserting.objects; command=false, exports=["nuts_segment"], tools...)
        nothing
    catch e
        e
    end
    imports = wasm_imports(wasm; tools...)
    println("Eigen: the low-rank entry's module $(filesize(wasm)) bytes imports $(isempty(imports) ? "nothing" : imports); ",
        "with Eigen's assertions: ", refused === nothing ? "linked" : sprint(showerror, refused), " -> $dir")
    @testset "a module that calls Eigen imports nothing" begin
        @test occursin("Eigen", source)
        @test isempty(imports)
        @test "nuts_segment" in wasm_exports(wasm; tools...)
        @test refused isa ErrorException && occursin("wasi_snapshot_preview1.fd_write", refused.msg)
    end
end

# What a module exports, by name (Node's WebAssembly.Module.exports).
function wasm_exports(wasm; node, _...)
    script = "const m = new WebAssembly.Module(require('fs').readFileSync(process.argv[1]));" *
        "for (const e of WebAssembly.Module.exports(m)) console.log(e.name)"
    split(read(`$node --no-warnings -e $script $wasm`, String))
end

function main()
    tools, root = wasm_toolchain(), wasm_output_root()
    @testset "wasm32 under Node" begin
        @testset "the browser driver" begin
            driver_checks(root; tools...)
        end
        @testset "a module that calls Eigen" begin
            eigen_checks(root; tools...)
        end
        @testset "portable NUTS entries: $label" for (label, build) in entry_bundles(root; tools...)
            check_wasm_host_bundle(label, build())
        end
    end
    root
end
end

PortableNUTSSegmentWasm.main()
