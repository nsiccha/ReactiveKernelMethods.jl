# Every output of the NUTS family as bits, with target-call counts, for one
# version of ReactiveKernelMethods. Run it once per version and compare the two
# result files: lines that do not start with `#` must be equal.
#
#   julia --project=ENV benchmark/nuts/bits.jl PACKAGE RESULT [small] [PART...]
#
# PACKAGE is the package's checkout; it is loaded from there, and ENV supplies
# its dependencies. RESULT is the file to write. `small` runs one small case of
# each part. PART selects among
#   single-Float64-dynamichmc  single-Float64-blackjax
#   single-Float32-dynamichmc  single-Float32-blackjax
#   segment  advance  search  jax  time
# Without a PART, all but `time` run. `jax` writes the emitted modules to
# RESULT.jax/ and, with RK_JAX_PYTHON set, runs each at two dimensions and
# depths. `time` (also with RK_JAX_PYTHON) times many chains of one emitted
# module on the device JAX picks, on lines that start with `#`.
#
# Uses only what both versions export. A part that fails writes one line that
# starts with `PART`, and the other parts still run.
const PACKAGE = realpath(ARGS[1])
pushfirst!(LOAD_PATH, PACKAGE)
using ReactiveKernelMethods, LinearAlgebra, Random
using ReactiveKernels: @kernel
pkgdir(ReactiveKernelMethods) == PACKAGE || error("ReactiveKernelMethods loads from $(pkgdir(ReactiveKernelMethods)), not from $PACKAGE")
const RESULT = abspath(ARGS[2])
const SMALL = "small" in ARGS
const ALL = ["single-Float64-dynamichmc", "single-Float64-blackjax", "single-Float32-dynamichmc",
    "single-Float32-blackjax", "segment", "advance", "search", "jax"]
const PARTS = let chosen = filter(a -> a != "small", ARGS[3:end])
    isempty(chosen) ? (SMALL ? ["single-Float64-dynamichmc", "single-Float64-blackjax", "segment", "advance", "search", "jax"] : ALL) : chosen
end
# Before 0.1.103 the package loads the JAX printer itself, and an environment of
# such a version need not name it.
if ("jax" in PARTS || "time" in PARTS) && pkgversion(ReactiveKernelMethods) >= v"0.1.103"
    import ReactiveKernelsJAX
end
const OUT = open(RESULT, "w")
println(OUT, "# ReactiveKernelMethods ", pkgversion(ReactiveKernelMethods), " at ", PACKAGE, SMALL ? " (small)" : "")

hex(x::Bool) = string(x)
hex(x::Integer) = string(x)
hex(x::Float64) = string(reinterpret(UInt64, x); base=16)
hex(x::Float32) = string(reinterpret(UInt32, x); base=16)
hex(x::AbstractArray) = "[" * join(hex.(x), ",") * "]"
hex(x::Union{Tuple,NamedTuple}) = "(" * join((string(k, "=", hex(v)) for (k, v) in pairs(x)), " ") * ")"
line(label, value, calls="") = println(OUT, label, " | ", hex(value), " | ", calls)

# ---- targets -------------------------------------------------------------
gauss(q) = (-dot(q, q ./ (1:length(q))) / 2, -q ./ (1:length(q)))
function funnel(q)
    v, x2, k = q[1], sum(abs2, @view q[2:end]), length(q) - 1
    T = eltype(q)
    -v^2 / 18 - k * v / 2 - exp(-v) * x2 / 2, vcat(-v / 9 - T(k) / 2 + exp(-v) * x2 / 2, -exp(-v) .* q[2:end])
end
quartic(q) = (-dot(q, q) / 2 - sum(abs2, q .* q) / 8, .-q .- q .* q .* q ./ 2)
const TARGETS = (; gauss, funnel, quartic)

function injected_key(rng, ::Type{T}, d, D, mass) where {T}
    z = randn(rng, T, d)
    p = mass isa AbstractVector ? z ./ sqrt.(mass) : cholesky(Symmetric(mass)).U \ z
    (p, rand(rng, Bool, D), rand(rng, T, (1 << D) - 1), rand(rng, T, D))
end
dense_mass(::Type{T}, d) where {T} = (v = collect(T, range(0.5, 1.5; length=d));
    Matrix{T}(I, d, d) .* T(0.9) .+ T(0.1) .* (v * v') ./ d)

# One chain of `n` transitions; every output of every transition, on the three runners.
function single(::Type{T}, rule, metric, mode, record, tname, d, step, D, n) where {T}
    f = TARGETS[tname]
    calls = Ref(0)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, _) -> (calls[] += 1; f(q))), jax=JAXBinding("m", "f"))
    method = reactive_nuts_method(; value_and_gradient=target, float_type=T, rule, metric,
        randomness=nuts_randomness(mode), record_leaves=record)
    inputs, outputs = nuts_inputs(method), nuts_outputs(method)
    mass = metric === :dense ? dense_mass(T, d) : collect(T, range(0.7, 1.6; length=d))
    q0 = collect(T, range(0.3, -0.4; length=d))
    label = "single $T $rule $metric $mode record=$record $tname d=$d step=$step D=$D"
    proto(q, l, key) = reactive_nuts_prototypes(method; position=q, logdensity=l[1], gradient=l[2], inverse_mass=mass,
        step_size=T(step), max_depth=D, key, control=())
    keyof(rng) = mode === :native ? rand(rng, UInt64) : injected_key(rng, T, d, D, mass)
    # The interpreter on a method state.
    let rng = Xoshiro(11), q = copy(q0), l = f(q0)
        for t in 1:n
            key = keyof(rng)
            s = reactive_nuts_state(method; key, position=q, logdensity=l[1], gradient=l[2], control=(),
                step_size=T(step), inverse_mass=mass, max_depth=D)
            calls[] = 0
            run!(s, method)
            r = NamedTuple{outputs}(map(o -> read!(s, o), outputs))
            line("$label state $t", r, "target:$(calls[])")
            q, l = copy(r.position), (r.logdensity, copy(r.gradient))
        end
    end
    # The resolved program, interpreted.
    program = resolve_method(method; valid=inputs, outputs)
    let rng = Xoshiro(11), q = copy(q0), l = f(q0)
        for t in 1:n
            key = keyof(rng); P = proto(q, l, key)
            calls[] = 0
            r = NamedTuple{outputs}(run_resolved(program, map(i -> P[i], inputs)...))
            line("$label resolved $t", r, "target:$(calls[])")
            q, l = copy(r.position), (r.logdensity, copy(r.gradient))
        end
    end
    # Compiled Julia.
    native = prepare_julia(program, proto(q0, f(q0), keyof(Xoshiro(1))); gradient=:eval)
    ncalls = Ref(0)
    oracle!(g, q, c) = (ncalls[] += 1; r = f(q); g .= r[2]; r[1])
    let rng = Xoshiro(11), q = copy(q0), l = f(q0)
        for t in 1:n
            key = keyof(rng); P = proto(q, l, key)
            dest = map(o -> P[o] isa AbstractArray ? similar(P[o]) : nothing, outputs)
            ncalls[] = 0
            r = NamedTuple{outputs}(transition!(native, dest, oracle!; inputs=Tuple(NamedTuple{inputs}(P))))
            line("$label native $t", map(x -> x isa AbstractArray ? copy(x) : x, r), "target:$(ncalls[])")
            q, l = copy(r.position), (r.logdensity, copy(r.gradient))
        end
    end
    # Bytes that one warm compiled transition allocates.
    let P = proto(q0, f(q0), keyof(Xoshiro(1)))
        dest = map(o -> P[o] isa AbstractArray ? similar(P[o]) : nothing, outputs)
        args = Tuple(NamedTuple{inputs}(P))
        g() = @allocated transition!(native, dest, oracle!; inputs=args)
        g(); g()
        println(OUT, "$label native warm bytes | ", g(), " | ")
    end
    flush(OUT)
end

function single_part(T, rule)
    if SMALL
        single(T, rule, :diagonal, :native, false, :gauss, 3, 0.35, 4, 6)
        single(T, rule, :diagonal, :injected, true, :gauss, 2, 0.4, 3, 4)
        return
    end
    for metric in (:diagonal, :dense), mode in (:native, :injected)
        for (tname, d, step, D) in ((:gauss, 1, 0.9, 3), (:gauss, 3, 0.35, 6), (:gauss, 3, 0.35, 1), (:gauss, 5, 0.02, 4),
                (:funnel, 4, 0.6, 6), (:quartic, 2, 1.7, 5), (:gauss, 2, 2.5, 1))
            single(T, rule, metric, mode, false, tname, d, step, D, tname === :funnel ? 60 : 25)
        end
        single(T, rule, metric, mode, true, :funnel, 3, 0.5, 4, 25)
        single(T, rule, metric, mode, true, :gauss, 2, 0.4, 3, 10)
    end
end

# ---- segments, single leaves and step-size searches on an emittable target ----
@kernel portable_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
const TARGET = PureKernel(portable_gaussian; have=(:position, :control), want=(:logdensity, :gradient))
gaussian(q, c) = (-dot(q, c .* q) / 2, -(c .* q))

function segment_case(rng, d, D, n; adapting=true, metric=:diagonal, k=2)
    position = randn(rng, d); control = 0.5 .+ rand(rng, d)
    logdensity, gradient = gaussian(position, control)
    variates = (randn(rng, d, n), rand(rng, Bool, D, n), rand(rng, (1 << D) - 1, n), rand(rng, D, n))
    step_size = 0.1 + rand(rng)
    a = (; variates, position, logdensity, gradient, step_size, inverse_mass=0.5 .+ rand(rng, d),
        adaptation=merge(dual_averaging_state(step_size), (; adapting)), control, n_transitions=n, max_depth=D,
        divergence_threshold=1000.0)
    metric === :diagonal && return a
    U = Matrix(qr(randn(rng, d, min(k, d))).Q)[:, 1:min(k, d)]
    (; a..., metric_directions=U, metric_variances=0.5 .+ rand(rng, min(k, d)))
end

function segment_part()
    cases = ((1, 1, 3, true), (3, 4, 6, true), (5, 7, 8, false), (3, 1, 2, true), (2, 5, 12, true), (4, 6, 0, true), (6, 3, 9, false))
    for rule in (:dynamichmc, :blackjax), metric in (SMALL ? (:diagonal,) : (:diagonal, :lowrank))
        m = nuts_segment_method(; value_and_gradient=TARGET, rule, metric)
        inputs, outputs = nuts_segment_inputs(m), nuts_segment_outputs(m)
        program = resolve_method(m; valid=inputs, outputs)
        rng = Xoshiro(20261222)
        for (i, (d, D, n, adapting)) in enumerate(SMALL ? cases[2:2] : cases)
            a = segment_case(rng, d, D, n; adapting, metric)
            values = nuts_segment_prototypes(m; a...)
            r = NamedTuple{outputs}(run_resolved(program, map(x -> values[x], inputs)...))
            line("segment $rule $metric case $i d=$d D=$D n=$n adapting=$adapting", r)
        end
        flush(OUT)
    end
end

# One leapfrog step per call. The tree is opaque and version-specific: every other result is written.
# Versions up to 0.1.91 make it from the rule alone.
advance_tree(a, rule, metric) = hasmethod(nuts_advance_state, Tuple{Vector{Float64},Int}, (:rule, :metric)) ?
    nuts_advance_state(a.position, a.max_depth; rule, metric) : nuts_advance_state(a.position, a.max_depth; rule)
function advance_part()
    cases = ((3, 4, 6, 0.01), (3, 4, 6, 1.1), (2, 1, 3, 0.2), (5, 6, 5, 0.3), (3, 3, 2, 9.0))
    for rule in (:dynamichmc, :blackjax), metric in (SMALL ? (:diagonal,) : (:diagonal, :lowrank))
        rng = Xoshiro(20261223)
        for (i, (d, D, n, step)) in enumerate(SMALL ? ((3, 3, 2, 0.6),) : cases)
            a = segment_case(rng, d, D, n; metric)
            a = merge(a, (; step_size=step, divergence_threshold=i == 5 ? 0.0 : 1000.0))
            entry = Base.structdiff(a, (; adaptation=0, n_transitions=0))
            k = nuts_advance_kernel(; value_and_gradient=TARGET, metric, rule, entry...)
            current = (; entry..., tree=advance_tree(a, rule, metric), transition=1)
            leaves = 0
            while current.transition <= n && leaves < 4000
                out = invoke_kernel(k, map(x -> current[x], k.have)...)
                leaves += 1
                line("advance $rule $metric case $i leaf $leaves", Base.structdiff(out, (; tree=0)))
                current = merge(current, out, (; transition=current.transition + out.done))
            end
        end
        flush(OUT)
    end
end

function search_part()
    for rule in (:dynamichmc, :prewarmuphmc), metric in (SMALL ? (:diagonal,) : (:diagonal, :lowrank))
        m = nuts_step_size_search_method(; value_and_gradient=TARGET, rule, metric)
        inputs, outputs = nuts_step_size_search_inputs(m), nuts_step_size_search_outputs(m)
        program = resolve_method(m; valid=inputs, outputs, locals=nuts_step_size_search_locals(m))
        rng = Xoshiro(20261224)
        for (i, d) in enumerate(SMALL ? (3,) : (1, 3, 6)), initial in (SMALL ? (3.0,) : (0.1, 3.0, 40.0))
            q = randn(rng, d); c = 0.5 .+ rand(rng, d); l = gaussian(q, c)
            lowrank = metric === :lowrank ? (; metric_directions=Matrix(qr(randn(rng, d, min(2, d))).Q)[:, 1:min(2, d)],
                metric_variances=0.5 .+ rand(rng, min(2, d))) : (;)
            settings = rule === :dynamichmc ? (; log_threshold=log(0.8), max_iterations=400) :
                (; acceptance_threshold=0.8, max_iterations=220, max_step_size=1e6, min_step_size=1e-250, step_size_floor=1e-290)
            values = nuts_step_size_search_prototypes(m; normals=randn(rng, d), position=q, logdensity=l[1], gradient=l[2],
                inverse_mass=0.5 .+ rand(rng, d), lowrank..., control=c, initial_step_size=initial, settings...)
            r = NamedTuple{outputs}(run_resolved(program, map(x -> values[x], inputs)...))
            line("search $rule $metric d=$d initial=$initial", r)
        end
        flush(OUT)
    end
end

# ---- emitted JAX ---------------------------------------------------------
# The modules of the single transition, run through `rkm_nuts.bind_nuts` as a
# caller runs them: chains at two dimensions and depths per module.
const RUNNER = raw"""
import sys, os, time, importlib
sys.dont_write_bytecode = True
jaxdir, pydir, mode = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [jaxdir, pydir]
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from rkm_nuts import bind_nuts

def bits(a):
    a = np.asarray(a)
    if a.dtype == np.bool_:
        return "[" + ",".join("true" if x else "false" for x in a.ravel()) + "]"
    if a.dtype.kind in "iu":
        return "[" + ",".join(str(int(x)) for x in a.ravel()) + "]"
    u = a.view(np.uint32 if a.dtype == np.float32 else np.uint64)
    return "[" + ",".join(format(int(x), "x") for x in u.ravel()) + "]"

def gauss(q, control):
    s = jnp.arange(1, q.shape[0] + 1, dtype=q.dtype)
    return -(q @ (q / s)) / 2, -q / s

def mass(name, d, T):
    if "_dense_" in name:
        v = np.linspace(0.5, 1.5, d).astype(T)
        return (np.eye(d, dtype=T) * T(0.9) + T(0.1) * np.outer(v, v) / d).astype(T)
    return np.linspace(0.7, 1.6, d).astype(T)

def key(name, rng, t, d, D, T, m):
    if "_native_" in name:
        return jax.random.fold_in(jax.random.key(20261222), t)
    z = rng.standard_normal(d).astype(T)
    p = z / np.sqrt(m) if m.ndim == 1 else np.linalg.solve(np.linalg.cholesky(m).T, z).astype(T)
    return (jnp.asarray(p), jnp.asarray(rng.random(max(D, 1)) < 0.5), jnp.asarray(rng.random(max((1 << D) - 1, 1)).astype(T)),
            jnp.asarray(rng.random(max(D, 1)).astype(T)))

names = sorted(f[:-3] for f in os.listdir(jaxdir) if f.startswith("nuts_") and f.endswith(".py"))
if mode == "time":
    d, D, chains, steps = 100, 8, 512, 20
    for name in names:
        module = importlib.import_module(name)
        step = bind_nuts(module, value_and_gradient=gauss, max_depth=D)
        q = jnp.asarray(np.linspace(0.3, -0.4, d)); m = jnp.asarray(mass(name, d, np.float64))
        def many(keys, q):
            def one(k, q):
                l, g = gauss(q, ())
                r = step(k, q, l, g, jnp.asarray(0.2), m, ())
                return r["position"], r["n_states"]
            return jax.vmap(one)(keys, q)
        run = jax.jit(many)
        out = (jnp.tile(q, (chains, 1)),)
        times = []; states = 0
        for i in range(steps + 1):
            keys = jax.random.split(jax.random.key(1 + i), chains)
            t0 = time.perf_counter(); out = run(keys, out[0]); jax.block_until_ready(out); times.append(time.perf_counter() - t0)
            states += int(np.sum(np.asarray(out[1])))
        print(f"# time {name} device={jax.devices()[0]} d={d} max_depth={D} chains={chains}: first call {times[0]:.2f} s, "
              f"median of {steps} later calls {1000 * float(np.median(times[1:])):.1f} ms, {states} states in all", flush=True)
    sys.exit(0)
cases = [(3, 4, 0.35, 4)] if mode == "small" else [(2, 3, 0.4, 6), (5, 6, 0.2, 6)]
if mode == "small":
    names = [n for n in names if "diagonal_float64" in n and ("native_summary" in n or "injected_leaves" in n)]
for name in names:
    module = importlib.import_module(name)
    T = np.float32 if "float32" in name else np.float64
    for d, D, h, n in cases:
        step = jax.jit(bind_nuts(module, value_and_gradient=gauss, max_depth=D))
        rng = np.random.default_rng(d * 100 + D)
        m = mass(name, d, T)
        q = jnp.asarray(np.linspace(0.3, -0.4, d).astype(T))
        for t in range(n):
            l, g = gauss(q, ())
            r = step(key(name, rng, t, d, D, T, m), q, l, g, T(h), jnp.asarray(m), ())
            print(f"jax {name} d={d} D={D} step={h} {t + 1} | " + " ".join(f"{k}={bits(r[k])}" for k in module.OUTPUTS) + " | ", flush=True)
            q = r["position"]
"""

function jax_modules(dir, mode)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> error("supply a model target")),
        jax=JAXBinding("rkm_nuts", "value_gradient"))
    chosen = mode == "time" ? ((Float64, :dynamichmc, :diagonal, :native, false), (Float64, :blackjax, :diagonal, :native, false)) :
        SMALL ? ((Float64, :dynamichmc, :diagonal, :native, false), (Float64, :blackjax, :diagonal, :native, false),
            (Float64, :dynamichmc, :diagonal, :injected, true), (Float64, :blackjax, :diagonal, :injected, true)) :
        ((T, rule, metric, mode, record) for T in (Float64, Float32), rule in (:dynamichmc, :blackjax),
            metric in (:diagonal, :dense), mode in (:native, :injected), record in (false, true)
            if (T === Float64 && (!record || metric === :diagonal)) || (metric === :diagonal && mode === :native && !record))
    for (T, rule, metric, mode, record) in chosen
        method = reactive_nuts_method(; value_and_gradient=target, rule, metric, float_type=T,
            randomness=nuts_randomness(mode), record_leaves=record)
        name = join(("nuts", rule, metric, lowercase(string(T)), mode, record ? "leaves" : "summary"), "_")
        write(joinpath(dir, name * ".py"), jax_nuts_source(method))
        println(OUT, "# emitted $name: ", length(nuts_inputs(method)), " inputs")
    end
end

function jax_part(mode)
    dir = RESULT * (mode == "time" ? ".time" : ".jax"); mkpath(dir)
    jax_modules(dir, mode)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        println(OUT, "# jax modules written to $dir; not run, because RK_JAX_PYTHON is not set")
        return
    end
    runner = joinpath(dir, "runner.py")
    write(runner, RUNNER)
    flush(OUT)
    run(pipeline(`$python $runner $dir $(joinpath(PACKAGE, "python")) $mode`; stdout=OUT, stderr=stderr))
end

for part in PARTS
    seconds = @elapsed try
        if startswith(part, "single")
            _, Ts, rule = split(part, "-")
            single_part(Ts == "Float32" ? Float32 : Float64, Symbol(rule))
        elseif part == "segment"
            segment_part()
        elseif part == "advance"
            advance_part()
        elseif part == "search"
            search_part()
        elseif part == "jax"
            jax_part(SMALL ? "small" : "full")
        elseif part == "time"
            jax_part("time")
        else
            error("unknown part $part; choose among $(join(ALL, ", ")), time")
        end
    catch err
        println(OUT, "PART $part FAILED: ", first(sprint(showerror, err), 800))
    end
    println(OUT, "# part $part took ", round(seconds; digits=1), " s")
    flush(OUT)
end
close(OUT)
println(RESULT, ": ", count(l -> !startswith(l, "#"), eachline(RESULT)), " result lines, ",
    count(l -> startswith(l, "PART"), eachline(RESULT)), " failed parts")
