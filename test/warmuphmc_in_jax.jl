# Rounds of an emitted warm-up in JAX, from values that a chain of the interpreter carried to values that it carried
# later. The tests of warm-ups with a log density include this file in their own modules, after
# test/warmuphmc_rounds.jl, and test/warmuphmc_log_density.py runs the emitted modules and compares.
using Test, ReactiveKernelMethods
import ReactiveKernelsJAX
import JSON

# What a chain carries, in the form of `warmuphmc_state_spec`: a module in JAX starts from one of these and ends at
# another.
snapshot(state, method) = (; position=copy(read!(state, :position)), inverse_mass=copy(read!(state, :inverse_mass)),
    spec=[(; name=String(name), ReactiveKernelMethods._whmc_spec_value(value)...)
        for (name, value) in zip(warmuphmc_carried(method), values_of(state, method))])
function in_jax(write_files)
    haskey(ENV, "RK_JAX_PYTHON") ||
        return @test_skip "set RK_JAX_PYTHON to run rounds of a JAX module that is given its data"
    mktempdir() do directory
        write_files(directory)
        script = joinpath(@__DIR__, "warmuphmc_log_density.py")
        environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
            "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
        @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
    end
end
# One emitted module goes, with the data of each case, from the interpreter's values `start` to its values `stop`: by a
# move into a new frame where `move` says so, and by `rounds` rounds. A case with `thresholds` is a fit, with a value of
# each for every chain, and goes to the end of its quorum.
rounds_in_jax(method, cases...) = in_jax() do directory
    write(joinpath(directory, "interpreted.py"), emitted(method))
    write(joinpath(directory, "interpreted.json"), JSON.json(collect(cases)))
end
emitted(method) = jax_source(method, warmuphmc_carried(method))
