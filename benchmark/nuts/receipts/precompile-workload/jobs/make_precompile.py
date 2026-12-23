#!/usr/bin/env python3
"""Compose src/precompile.jl from the committed file and the NUTS block for a chosen set of parts.
Usage: make_precompile.py <base file> <out file> <part>...   parts: segment warmup"""
import sys
base, out, parts = sys.argv[1], sys.argv[2], set(sys.argv[3:])
src = open(base).read()
anchor = "using PrecompileTools: @setup_workload, @compile_workload\n\n"
assert src.count(anchor) == 1
goes = ["the method, its program, its driver and one transition under both stopping rules",
        "the JAX text with a diagonal and a dense metric"]
if "segment" in parts:
    goes.append("an adapting segment as a prepared method")
if "warmup" in parts:
    goes.append("the warm-up method with its JAX text")
through = ", ".join(goes[:-1]) + " and " + goes[-1]
import textwrap
def comment(text, width=78):
    return "".join("# " + line + "\n" for line in textwrap.wrap(text, width - 2))
head = comment(
    "A first NUTS in a fresh process. The builders of the NUTS method, of its resolved program, "
    "of its compiled driver and of its JAX text are the same code for every target, so the package "
    "image can hold them compiled. This block goes through a first use on a small closed target "
    f"with a fixed key: {through}. It needs no Python and writes no file. It comes before the "
    "workload below" + (", and it empties the one table it fills." if "segment" in parts else ", and it fills no table of the package."))
head += "#\n" + comment(
    "Where it runs. The block makes the build of the image several times as long and the image "
    "several times as large, so a build runs it only where a user gains from it. The package's "
    "preference `precompile_workload` decides: `true` runs it, `false` runs no workload of this "
    "file (PrecompileTools reads the same preference). Where no environment sets the preference, "
    "an installed package runs the block and a git checkout does not: whoever edits the source "
    "builds the image after every change. A first use timed in a checkout is therefore slower "
    "than a user's.")
rule = '''
"""Whether this image was built with the NUTS workload of `src/precompile.jl`."""
const _NUTS_WORKLOAD = Ref(false)

_precompile_nuts(setting, checkout::Bool) = setting isa Bool ? setting : !checkout
_precompile_nuts() = _precompile_nuts(
    get(Base.get_preferences(Base.PkgId(@__MODULE__).uuid), "precompile_workload", nothing),
    ispath(joinpath(dirname(@__DIR__), ".git")))

'''
gaussian = '''@kernel _precompile_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end

'''
helpers = '''function _precompile_filled!(gradient, position, control)
    gradient .= .-position
    -sum(abs2, position) / 2
end

_precompile_destination(x::AbstractArray) = similar(x)
_precompile_destination(x::Union{Tuple,NamedTuple}) = map(_precompile_destination, x)
_precompile_destination(x) = nothing

'''
core = '''@setup_workload begin
    if _precompile_nuts()
        # A block of its own: PrecompileTools before 1.3 gives the setup no scope.
        let q = [-0.4, 0.1, 0.3], d = length(q), value = -sum(abs2, q) / 2,
                outputs = (:position, :logdensity, :gradient, :n_states, :diverged),
                black_box = BlackBoxKernel(:eval; native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)),
                    jax=JAXBinding("rkm_nuts", "value_gradient"))
            @compile_workload begin
                for rule in (:dynamichmc, :blackjax)
                    method = reactive_nuts_method(; value_and_gradient=black_box, rule)
                    prototypes = reactive_nuts_prototypes(method; key=UInt64(97), position=q, control=0.0,
                        step_size=0.25, inverse_mass=ones(d), max_depth=3, logdensity=value, gradient=-q)
                    inputs = nuts_inputs(method)
                    program = resolve_method(method; valid=inputs, outputs)
                    workspace = prepare_julia(program, prototypes; gradient=:eval)
                    arguments = resolved_inputs(NamedTuple{inputs}(prototypes),
                        (; key=UInt64(98), position=q, logdensity=value, gradient=-q))
                    transition!(workspace, map(n -> _precompile_destination(prototypes[n]), outputs),
                        _precompile_filled!; inputs=arguments)
                end
                for metric in (:diagonal, :dense)
                    jax_nuts_source(reactive_nuts_method(; value_and_gradient=black_box, rule=:blackjax, metric))
                end
'''
segment = '''                let target = PureKernel(_precompile_gaussian; have=(:position, :control),
                        want=(:logdensity, :gradient))
                    method = nuts_segment_method(; value_and_gradient=target, rule=:dynamichmc)
                    inputs, results = nuts_segment_inputs(method), nuts_segment_outputs(method)
                    program = resolve_method(method; valid=inputs, outputs=results)
                    prototypes = nuts_segment_prototypes(method; variates=nuts_variates(20261223, 1, 2, d, 2),
                        position=q, logdensity=value, gradient=-q, step_size=0.25, inverse_mass=ones(d),
                        adaptation=dual_averaging_state(0.25), control=ones(d), n_transitions=2, max_depth=2,
                        divergence_threshold=1000.0)
                    workspace = prepare_julia(program, prototypes)
                    transition!(workspace, map(n -> _precompile_destination(prototypes[n]), results), nothing;
                        inputs=map(n -> prototypes[n], inputs))
                end
'''
warmup = '''                let prototype = warmuphmc_prototype(Float64, d; n_draws=1000, segment_evaluations=256,
                        segment_length=64, max_tree_depth=8)
                    warmup = warmuphmc_method(; prototype, value_and_gradient=BlackBoxKernel(:value_and_gradient;
                        native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q))))
                    jax_source(warmup, warmuphmc_carried(warmup))
                end
'''
end = '''            end
        end
'''
if "segment" in parts:
    end += '''        # `nuts_variates` keeps its prepared kernel: a session makes it again at
        # its first call.
        _NUTS_VARIATES[] = nothing
'''
end += '''        _NUTS_WORKLOAD[] = true
    end
end

'''
block = head + rule + (gaussian if "segment" in parts else "") + helpers + core
block += (segment if "segment" in parts else "") + (warmup if "warmup" in parts else "") + end
open(out, "w").write(src.replace(anchor, anchor + block))
print(out, sorted(parts), len(block.splitlines()), "lines in the block")
