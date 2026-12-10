# The wasm32 path of `segment_wasm.jl`: emitted C++ through ReactiveKernels'
# maintainer driver with `--target wasm32-wasip1` (clang++ -> LLVM -> Enzyme
# pass -> opt -> wasm32 object), linked with wasm-ld and run in Node. The
# script includes this file in its module, where `compile_and_run` of
# `test/portable_c_host.jl` is in scope. The toolchain comes from the
# environment:
#
#   RKM_ENZYME_PLUGIN  LLVMEnzyme-<llvm>.so for the clang/opt below (required;
#                      export.py always runs the Enzyme pass, and on wasm32 it
#                      needs Enzyme bd648461 or later, see its README)
#   RKM_WASI_SDK       a wasi-sdk 34 tree (default ~/.local/opt/wasi-sdk-34.0,
#                      installed locally): its wasi-sysroot and wasm32 compiler-rt builtins
#   RKM_CLANG          clang++ (default: clang++-21 on PATH)
#   RKM_CC_WASM        clang for the C sources (default: clang-21)
#   RKM_OPT            opt (default: opt-21, else /usr/lib/llvm-21/bin/opt)
#   RKM_WASM_LD        wasm-ld (default: wasm-ld-21)
#   RKM_NODE           node (default: node on PATH)
#   RKM_WASM_OUT       directory for the bundles (default: a temporary one)
#   RKM_ISYSTEM        system include directories of the emitted C++, separated
#                      by `:` (default: none), passed to export.py's --isystem:
#                      the Boost headers that `loggamma`'s digamma and the ODE
#                      solves include (for example, a boost_jll artifact's include/)
using Test, ReactiveKernels

function wasm_toolchain()
    export_py = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_export", "export.py")
    isfile(export_py) || error("ReactiveKernels checkout has no $export_py")
    sdk = get(ENV, "RKM_WASI_SDK", joinpath(homedir(), ".local", "opt", "wasi-sdk-34.0"))
    sysroot = joinpath(sdk, "wasi-sysroot")
    builtins = joinpath(sdk, "libclang_rt", "wasm32-unknown-wasip1", "libclang_rt.builtins.a")
    isdir(sysroot) && isfile(builtins) ||
        error("set RKM_WASI_SDK to a wasi-sdk 34 tree with wasi-sysroot/ and libclang_rt/ (see wasm_bundle.jl)")
    (; export_py, sysroot, builtins, clang=tool("RKM_CLANG", "clang++-21", "/usr/lib/llvm-21/bin/clang++"),
       cc=tool("RKM_CC_WASM", "clang-21", "/usr/lib/llvm-21/bin/clang"),
       opt=tool("RKM_OPT", "opt-21", "/usr/lib/llvm-21/bin/opt"), enzyme=required("RKM_ENZYME_PLUGIN"),
       wasm_ld=tool("RKM_WASM_LD", "wasm-ld-21", "/usr/lib/llvm-21/bin/wasm-ld"), node=tool("RKM_NODE", "node"),
       isystem=wasm_isystem())
end
function wasm_isystem()
    dirs = filter(!isempty, split(get(ENV, "RKM_ISYSTEM", ""), ':'))
    for d in dirs
        isdir(d) || error("RKM_ISYSTEM names $d, which is not a directory")
    end
    String.(dirs)
end
wasm_output_root() = (root = get(ENV, "RKM_WASM_OUT", ""); isempty(root) ? mktempdir() : mkpath(root))

# One translation unit to a wasm32 object through export.py; returns the
# object and the directory export.py wrote (kernel.h, manifest, IR, logs).
function wasm_object(cpp, out; export_py, sysroot, clang, opt, enzyme, isystem=String[], _...)
    rm(out; force=true, recursive=true)
    includes = collect(Iterators.flatten(("--isystem", d) for d in isystem))
    run(`python3 -I $export_py --clang $clang --opt $opt --enzyme $enzyme --target wasm32-wasip1
        --sysroot $sysroot $includes $cpp $out`)
    (; object=joinpath(out, "kernel.o"), dir=out)
end

# A C source to a wasm32 object, without floating-point contraction; `strict`
# turns warnings into errors (the generated hosts), not for ReactiveKernels' shim.
function wasm_c_object(c, object; include_dirs=String[], strict::Bool=true, sysroot, cc, _...)
    includes = ["-I$d" for d in include_dirs]
    warnings = strict ? ["-Wall", "-Werror"] : String[]
    run(`$cc --target=wasm32-wasip1 --sysroot=$sysroot -std=c11 -O1 $warnings -ffp-contract=off
        $includes -c $c -o $object`)
    object
end

# Link objects with wasi-libc and the wasm32 builtins, in that order. A
# `command` module runs `main` through crt1-command.o; a library has no entry
# point and exports what its objects mark with `export_name`.
function wasm_link(wasm, objects; command::Bool, sysroot, builtins, wasm_ld, _...)
    lib = joinpath(sysroot, "lib", "wasm32-wasip1")
    start = command ? [joinpath(lib, "crt1-command.o")] : String[]
    entry = command ? String[] : ["--no-entry"]
    run(`$wasm_ld $entry -z stack-size=8388608 -o $wasm $start $objects $(joinpath(lib, "libc.a")) $builtins`)
    wasm
end

const RUN_WASI = joinpath(@__DIR__, "run_wasi.mjs")

# Build a generated C11 host (`test/portable_c_host.jl`) against the C++ natively
# and for wasm32, run the second in Node's WASI, and report whether the export's
# `kernel.h` equals the emitted header and the two programs print the same lines.
function wasm_host_bundle(dir, source, header, host; tools...)
    mkpath(dir)
    write(joinpath(dir, "kernel.cpp"), source)
    write(joinpath(dir, "host.c"), host)
    cpp_lines = compile_and_run(source, header, host)
    write(joinpath(dir, "cpp.out"), cpp_lines)
    kernel = wasm_object(joinpath(dir, "kernel.cpp"), joinpath(dir, "export"); tools...)
    host_o = wasm_c_object(joinpath(dir, "host.c"), joinpath(kernel.dir, "host.o"); include_dirs=[kernel.dir], tools...)
    wasm = wasm_link(joinpath(kernel.dir, "check.wasm"), [host_o, kernel.object]; command=true, tools...)
    wasm_lines = read(`$(tools[:node]) --no-warnings $RUN_WASI $wasm`, String)
    write(joinpath(dir, "wasm.out"), wasm_lines)
    (; dir, header_same=read(joinpath(kernel.dir, "kernel.h"), String) == header,
       wasm_same=wasm_lines == cpp_lines, lines=count(==('\n'), cpp_lines), bytes=filesize(wasm))
end

function check_wasm_host_bundle(label, r)
    println("$label: $(r.lines) lines, header identical=$(r.header_same), wasm32 equals native C++=$(r.wasm_same), ",
        "module $(r.bytes) bytes -> $(r.dir)")
    @test r.header_same
    @test r.wasm_same
end
