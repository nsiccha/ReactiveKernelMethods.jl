# Plain-C acceptance of the portable NUTS transition: the emitted C++ goes
# through ReactiveKernels' maintainer driver (`benchmark/cpp_export/export.py`:
# clang++ -> LLVM -> Enzyme pass -> opt -> llvm-cbe) to `kernel.c`, which a C
# compiler alone builds and links against the same generated C11 host as
# `test/nuts_cpp.jl`. Deterministic synthetic inputs only: no chain or fit.
#
# Including `test/nuts_cpp.jl` runs its native and compiled testsets first; this
# script only adds the C path. Set the toolchain through the environment:
#
#   RKM_ENZYME_PLUGIN  LLVMEnzyme-<llvm>.so for the clang/opt below (required)
#   RKM_LLVM_CBE       the llvm-cbe executable (required)
#   RKM_CLANG          clang++ (default: clang++-21 on PATH)
#   RKM_OPT            opt (default: opt-21, else /usr/lib/llvm-21/bin/opt)
#   RKM_CC             the C compiler for kernel.c (default: cc)
#   RKM_CBE_OUT        directory for the per-variant bundles (default: a temporary one)
#
# Per variant it checks that `kernel.h` equals `nuts_cpp_header` byte for byte,
# that `kernel.o` needs no C++ runtime, and that the C program prints exactly
# the lines of the C++ build (whose agreement with native is tested by
# `test/nuts_cpp.jl`). Keep the generated sources private.
include(joinpath(@__DIR__, "..", "..", "test", "nuts_cpp.jl"))

module PortableNUTSCBE
using Test, Random, ReactiveKernels
using ReactiveKernelMethods
using ..PortableNUTS: method, cases, native, case, failures, host_source, compile_and_run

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

function variant(rule, metric, root; export_py, clang, opt, enzyme, cbe, cc)
    graph = method(rule, metric, :injected_graph)
    all_cases = cases(metric)
    expected = map(args -> native(graph, args), all_cases)
    exemplar = case(Xoshiro(1), 2, 3, metric)
    source = nuts_cpp_source(graph; exemplar...)
    header = nuts_cpp_header(graph; exemplar...)
    host = host_source(:nuts_transition, all_cases, expected;
        failures=failures(all_cases[end], expected[end], metric))
    dir = mkpath(joinpath(root, "$(rule)-$(metric)"))
    write(joinpath(dir, "nuts.cpp"), source)
    write(joinpath(dir, "host.c"), host)
    cpp_lines = compile_and_run(source, header, host)
    write(joinpath(dir, "cpp.out"), cpp_lines)
    bundle = joinpath(dir, "export")
    rm(bundle; force=true, recursive=true)
    run(`python3 -I $export_py --clang $clang --opt $opt --enzyme $enzyme --cbe $cbe $(joinpath(dir, "nuts.cpp")) $bundle`)
    kernel_h = read(joinpath(bundle, "kernel.h"), String)
    # The host includes "nuts.h": the exported header under that name.
    write(joinpath(bundle, "nuts.h"), kernel_h)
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

function main()
    export_py = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_export", "export.py")
    isfile(export_py) || error("ReactiveKernels checkout has no $export_py")
    tools = (; export_py, clang=tool("RKM_CLANG", "clang++-21", "/usr/lib/llvm-21/bin/clang++"),
        opt=tool("RKM_OPT", "opt-21", "/usr/lib/llvm-21/bin/opt"),
        enzyme=required("RKM_ENZYME_PLUGIN"), cbe=required("RKM_LLVM_CBE"), cc=tool("RKM_CC", "cc"))
    root = get(ENV, "RKM_CBE_OUT", "")
    root = isempty(root) ? mktempdir() : mkpath(root)
    @testset "portable NUTS transition, plain C via LLVM-CBE: $rule, $metric" for rule in (:dynamichmc, :blackjax), metric in (:diagonal, :dense)
        r = variant(rule, metric, root; tools...)
        println("$rule $metric: $(r.lines) lines, header identical=$(r.header_same), C equals C++=$(r.c_same), ",
            "undefined=$(join(r.undefined, ' ')) -> $(r.dir)")
        @test r.header_same
        @test isempty(r.cxx)
        @test r.c_same
    end
    root
end
end

PortableNUTSCBE.main()
