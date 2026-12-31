# Time the quorum's admission in emitted JAX, as `run_fits` compiles it.
#
#   RK_JAX_PYTHON=<python with jax> julia --project=<environment> \
#       benchmark/admission/admit_time.jl [fits=1] [calls=20] [Float64|Float32]
#
# Writes the admission kernel as a JAX module with `runtime_checks = :checkify`
# into a temporary directory and runs `admit_time.py` on it, which says what it
# times and prints one JSON line per device and number of chains.
using ReactiveKernelMethods
import ReactiveKernelsJAX

python = get(ENV, "RK_JAX_PYTHON", "")
isempty(python) && error("set RK_JAX_PYTHON to a Python with jax")
precision = length(ARGS) >= 3 ? ARGS[3] : "Float64"
precision in ("Float64", "Float32") || error("the third argument is Float64 or Float32")
T = precision == "Float64" ? Float64 : Float32
mktempdir() do dir
    kernels = (; admit=ReactiveKernelMethods._centering_admission(T))
    write(joinpath(dir, "admission.py"), jax_kernels(kernels; runtime_checks=:checkify))
    path = joinpath(pkgdir(ReactiveKernelMethods), "python") * ":" * get(ENV, "PYTHONPATH", "")
    script = joinpath(@__DIR__, "admit_time.py")
    run(addenv(`$python -B $script $dir $(get(ARGS, 1, "1")) $(get(ARGS, 2, "20")) $precision`, "PYTHONPATH" => path))
end
