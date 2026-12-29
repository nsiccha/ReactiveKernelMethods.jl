module PythonImportTests
using Test, PythonCall, ReactiveKernelMethods, BayesianRegressionModels

const EXT = Base.get_extension(ReactiveKernelMethods, :ReactiveKernelMethodsBRMPythonCallExt)

function snapshot(dir)
    Dict(relpath(joinpath(root, name), dir) => read(joinpath(root, name))
         for (root, _, files) in walkdir(dir) for name in files)
end

@testset "Python imports preserve Julia package sources" begin
    @test EXT !== nothing
    sys = pyimport("sys")
    original_policy = pyconvert(Bool, sys.dont_write_bytecode)
    original_prefix = sys.pycache_prefix
    original_path = sys.path.copy()
    names = ("rkm_bytecode_control", "rkm_bytecode_first", "rkm_bytecode_later")
    try
        sys.pycache_prefix = nothing
        mktempdir() do dir
            for name in names
                write(joinpath(dir, name * ".py"), "answer = 42\n")
            end
            sys.path.insert(0, dir)
            sys.dont_write_bytecode = false
            @test pyconvert(Int, pyimport(names[1]).answer) == 42
            @test isdir(joinpath(dir, "__pycache__")) # Positive write control.
            before = snapshot(dir)
            EXT._python_path(dir) # The path is already present: still protect it.
            @test pyconvert(Bool, sys.dont_write_bytecode)
            @test pyconvert(Int, sys.path.count(dir)) == 1
            @test pyconvert(Int, pyimport(names[2]).answer) == 42
            # A later import must remain protected after _python_path returns.
            @test pyconvert(Int, pyimport(names[3]).answer) == 42
            @test snapshot(dir) == before
            sys.dont_write_bytecode = false
            EXT._python_path(nothing)
            @test pyconvert(Bool, sys.dont_write_bytecode)
        end
        # Exercise the actual extension entry and its late SVI import on CPU.
        # No model, fit, GPU, or numerical compilation is needed for imports.
        dirs = (joinpath(pkgdir(ReactiveKernelMethods), "python"), EXT._treebars_python())
        before = map(snapshot, dirs)
        runtime = EXT._python()
        @test pyconvert(String, runtime.modules.__name__) == "rkm_jax"
        @test pyconvert(String, runtime.bundle.__name__) == "rkm_bundle"
        @test pyconvert(String, runtime.fits.__name__) == "rkm_fits"
        @test pyconvert(String, pyimport("rkm_svi").__name__) == "rkm_svi"
        @test map(snapshot, dirs) == before
    finally
        sys.dont_write_bytecode = original_policy
        sys.pycache_prefix = original_prefix
        sys.path = original_path
        for name in names
            sys.modules.pop(name, nothing)
        end
    end
end

# The fresh-source checks of the bundled helpers and of every Python script of
# the repository, in processes of their own, with the interpreter of PythonCall.
@testset "Python scripts start without writing bytecode" begin
    python = pyconvert(String, pyimport("sys").executable)
    script = joinpath(@__DIR__, "python_imports.py")
    @test success(pipeline(`$python -B $script $(EXT._treebars_python())`; stdout, stderr))
end
end
