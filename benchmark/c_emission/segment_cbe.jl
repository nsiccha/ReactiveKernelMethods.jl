# Plain-C acceptance of the portable NUTS segment and the initial step-size
# search, as `nuts_cbe.jl` checks the single transition: the emitted C++ goes
# through ReactiveKernels' maintainer driver (`benchmark/cpp_export/export.py`:
# clang++ -> LLVM -> Enzyme pass -> opt -> llvm-cbe) to `kernel.c`, which a C
# compiler alone builds and links against the generated C11 host of
# `test/nuts_segment.jl`: for the segment every case as one call and as two
# calls continued in C, for the search every case, then every failure.
# Deterministic synthetic inputs only: no chain or fit.
#
# Including `test/nuts_segment.jl` runs its native and compiled testsets first.
# The toolchain variables are `nuts_cbe.jl`'s (`RKM_ENZYME_PLUGIN` and
# `RKM_LLVM_CBE` required; `RKM_CLANG`, `RKM_OPT`, `RKM_CC`, `RKM_CBE_OUT`).
#
# Per entry (the segment under each rule, the search) it checks that
# `kernel.h` equals the emitted header byte for byte, that `kernel.o` needs no
# C++ runtime, and that the C program prints exactly the lines of the C++
# build. Keep the generated sources private.
include(joinpath(@__DIR__, "..", "..", "test", "nuts_segment.jl"))

module PortableNUTSSegmentCBE
using Test, Random, ReactiveKernels
using ReactiveKernelMethods
using ..PortableNUTSSegment: segment, cases, native, case, failures, host_source, compile_and_run,
    search_method, search_cases, search_native, search_case, search_failures, search_host_source

function tool(variable, fallbacks...)
    path = get(ENV, variable, "")
    isempty(path) || return path
    for f in fallbacks
        found = Sys.which(f)
        found === nothing || return found
        isfile(f) && return f
    end
    error("set $variable: no fallback among $(fallbacks) exists")
end
required(variable) = (p = get(ENV, variable, ""); isfile(p) ? p :
    error("set $variable to an existing file (see benchmark/c_emission/nuts_cbe.jl)"))

# A C++ runtime symbol (`_Znwm`, `__cxa_*`, unwinding) means kernel.c is not
# plain C; the C library and libm are allowed and reported.
cxx_symbol(s) = startswith(s, "_Z") || startswith(s, "__cxa") || startswith(s, "__gxx") || occursin("Unwind", s)

# Emit, build as C++ and as C through export.py, and compare the two programs.
function bundle(dir, source, header, host; export_py, clang, opt, enzyme, cbe, cc)
    mkpath(dir)
    write(joinpath(dir, "segment.cpp"), source)
    write(joinpath(dir, "host.c"), host)
    cpp_lines = compile_and_run(source, header, host)
    write(joinpath(dir, "cpp.out"), cpp_lines)
    bundle = joinpath(dir, "export")
    rm(bundle; force=true, recursive=true)
    run(`python3 -I $export_py --clang $clang --opt $opt --enzyme $enzyme --cbe $cbe $(joinpath(dir, "segment.cpp")) $bundle`)
    kernel_h = read(joinpath(bundle, "kernel.h"), String)
    # The host includes "segment.h": the exported header under that name.
    write(joinpath(bundle, "segment.h"), kernel_h)
    kernel_o, host_o, check = joinpath.(bundle, ("kernel.o", "host.o", "check"))
    run(`$cc -std=c11 -O1 -ffp-contract=off -w -c $(joinpath(bundle, "kernel.c")) -o $kernel_o`)
    run(`$cc -std=c11 -Wall -Werror -ffp-contract=off -I$bundle -c $(joinpath(dir, "host.c")) -o $host_o`)
    run(`$cc $host_o $kernel_o -lm -o $check`)
    undefined = [last(split(l)) for l in eachline(`nm -u $kernel_o`) if !isempty(strip(l))]
    c_lines = read(`$check`, String)
    write(joinpath(dir, "c.out"), c_lines)
    (; dir, header_same=kernel_h == header, undefined,
       cxx=filter(cxx_symbol, undefined), c_same=c_lines == cpp_lines, lines=count(==('\n'), c_lines))
end

function variant(rule, root; tools...)
    m = segment(rule)
    all_cases = cases()
    expected = map(args -> native(m, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, 4)
    host = host_source(:nuts_segment, all_cases, expected;
        failures=failures(all_cases[end], expected[end]))
    bundle(joinpath(root, "segment-$(rule)"), nuts_segment_cpp_source(m; exemplar...),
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

function main()
    export_py = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_export", "export.py")
    isfile(export_py) || error("ReactiveKernels checkout has no $export_py")
    tools = (; export_py, clang=tool("RKM_CLANG", "clang++-21", "/usr/lib/llvm-21/bin/clang++"),
        opt=tool("RKM_OPT", "opt-21", "/usr/lib/llvm-21/bin/opt"),
        enzyme=required("RKM_ENZYME_PLUGIN"), cbe=required("RKM_LLVM_CBE"), cc=tool("RKM_CC", "cc"))
    root = get(ENV, "RKM_CBE_OUT", "")
    root = isempty(root) ? mktempdir() : mkpath(root)
    @testset "portable NUTS segment and search, plain C via LLVM-CBE: $label" for (label, build) in (
            "segment dynamichmc" => () -> variant(:dynamichmc, root; tools...),
            "segment blackjax" => () -> variant(:blackjax, root; tools...),
            "step-size search" => () -> search_variant(root; tools...))
        r = build()
        println("$label: $(r.lines) lines, header identical=$(r.header_same), C equals C++=$(r.c_same), ",
            "undefined=$(join(r.undefined, ' ')) -> $(r.dir)")
        @test r.header_same
        @test isempty(r.cxx)
        @test r.c_same
    end
    root
end
end

PortableNUTSSegmentCBE.main()
