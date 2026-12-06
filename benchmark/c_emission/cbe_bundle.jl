# The plain-C path of `nuts_cbe.jl` and `segment_cbe.jl`: emitted C++ through
# ReactiveKernels' maintainer driver (`benchmark/cpp_export/export.py`:
# clang++ -> LLVM -> Enzyme pass -> opt -> llvm-cbe) to `kernel.c`, built with a
# C compiler alone and linked against a generated C11 host. Each script
# includes this file in its module, where `compile_and_run` of
# `test/portable_c_host.jl` is in scope. The toolchain comes from the
# environment:
#
#   RKM_ENZYME_PLUGIN  LLVMEnzyme-<llvm>.so for the clang/opt below (required)
#   RKM_LLVM_CBE       the llvm-cbe executable (required)
#   RKM_CLANG          clang++ (default: clang++-21 on PATH)
#   RKM_OPT            opt (default: opt-21, else /usr/lib/llvm-21/bin/opt)
#   RKM_CC             the C compiler for kernel.c (default: cc)
#   RKM_CBE_OUT        directory for the bundles (default: a temporary one)
using Test, ReactiveKernels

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
    error("set $variable to an existing file (see benchmark/c_emission/cbe_bundle.jl)"))

function toolchain()
    export_py = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_export", "export.py")
    isfile(export_py) || error("ReactiveKernels checkout has no $export_py")
    (; export_py, clang=tool("RKM_CLANG", "clang++-21", "/usr/lib/llvm-21/bin/clang++"),
       opt=tool("RKM_OPT", "opt-21", "/usr/lib/llvm-21/bin/opt"),
       enzyme=required("RKM_ENZYME_PLUGIN"), cbe=required("RKM_LLVM_CBE"), cc=tool("RKM_CC", "cc"))
end
output_root() = (root = get(ENV, "RKM_CBE_OUT", ""); isempty(root) ? mktempdir() : mkpath(root))

# A C++ runtime symbol (`_Znwm`, `__cxa_*`, unwinding) means kernel.c is not
# plain C; the C library and libm are allowed and reported.
cxx_symbol(s) = startswith(s, "_Z") || startswith(s, "__cxa") || startswith(s, "__gxx") || occursin("Unwind", s)

# Build the host against the C++ and against the exported C; report whether
# `kernel.h` equals the emitted header, what `kernel.o` leaves undefined, and
# whether the two programs print the same lines.
function bundle(dir, source, header, host; export_py, clang, opt, enzyme, cbe, cc)
    mkpath(dir)
    write(joinpath(dir, "kernel.cpp"), source)
    write(joinpath(dir, "host.c"), host)
    cpp_lines = compile_and_run(source, header, host)
    write(joinpath(dir, "cpp.out"), cpp_lines)
    bundle = joinpath(dir, "export")
    rm(bundle; force=true, recursive=true)
    run(`python3 -I $export_py --clang $clang --opt $opt --enzyme $enzyme --cbe $cbe $(joinpath(dir, "kernel.cpp")) $bundle`)
    kernel_h = read(joinpath(bundle, "kernel.h"), String)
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

# The checks of one bundle, with a line naming its results.
function check_bundle(label, r)
    println("$label: $(r.lines) lines, header identical=$(r.header_same), C equals C++=$(r.c_same), ",
        "undefined=$(join(r.undefined, ' ')) -> $(r.dir)")
    @test r.header_same
    @test isempty(r.cxx)
    @test r.c_same
end
