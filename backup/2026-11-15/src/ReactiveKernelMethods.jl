"""
    ReactiveKernelMethods

The iterative-method compiler for ReactiveKernels: its `@kernel` (imported
explicitly) builds stateful objects and free update methods, which it compiles
into state machines (`compile_stateful`,
`compile_state_transition`, `functionalize_stateful`), with effect ports,
host-drained observations, functionalized randomness (`rng_provider`,
`OrderedRNGReplay`) and the experimental captured-program interface
(`prepare_transpiled`). It is built on ReactiveKernels' pure kernels and uses its
internals; ReactiveKernels does not depend on it.
"""
module ReactiveKernelMethods

using ReactiveKernels
# ReactiveKernels internals the front end and the compiler read.
import ReactiveKernels: _canon_int, _check_canon_ints, _kernel_body_has_methods,
    _kernel_body_mutates_subject, _kernel_body_statements, _kernel_capture_child,
    _kernel_definition_parts, _kernel_dot_root, _kernel_expand,
    _kernel_is_assign_head, _kernel_is_bangbang_name, _kernel_is_node_macro,
    _kernel_is_subject_place, _kernel_object_definition, _kernel_peel_signature,
    _kernel_reconstruct, _kernel_resolve_binding, _kernel_signature_annotations,
    _kernel_signature_invoke, _kernel_snapshot_port_names, _kernel_top_field,
    _KernelCallSignature, _KernelSignatureCallable, _KernelSourceOp,
    _PrecompileWarmFunction, kernel_endpoint_names, kernel_port_names,
    kernel_sourceop_form, kernel_spec, rename
using RuntimeGeneratedFunctions
using LinearAlgebra
import LogExpFunctions
using Random
RuntimeGeneratedFunctions.init(@__MODULE__)

# Lowered compiler bodies name this package's functions, so they compile with
# their global names resolved here rather than in ReactiveKernels.
macro _native_context(ast)
    ast
end
compile(ast::Expr) = ReactiveKernels._compile(ast, @__MODULE__,
    GlobalRef(@__MODULE__, Symbol("@_native_context")))

include("frontend.jl")
include("kernel_methodir.jl")
include("kernel_factory.jl")
include("binders.jl")
include("markers.jl")
include("kernel_lowering.jl")
include("kernel_codegen.jl")
include("kernel_execution.jl")
include("kernel_control.jl")
include("kernel_adaptation.jl")
include("kernel_structural_container.jl")
include("native_slot_compiler.jl")
using .NativeSlotCompiler: prepare_transpiled, initial_transpiled_state, transpiled_endpoint

# The stateful `@kernel` is imported explicitly (`using ReactiveKernelMethods: @kernel`),
# since ReactiveKernels exports its own.
export copy!!
export PartialFunction, partial
# Experimental captured-control consumer interface.
export prepare_transpiled, initial_transpiled_state, transpiled_endpoint
export CompiledStateTransition, compile_state_transition, initial_transition_state
export compile_stateful, stateful_compiler_bindings
export pure_callable_port, effect_callable_port, effect_lowering_port,
       structured_state_port, rng_provider
export StatefulStateValue, OrderedRNGReplay, total_functional_lowering
export initial_transition_effects, transition_with_effects
export drain_observations!
export ValidatedCompiledTransition, validated_compiled_transition
export StatefulControlBounds, stateful_control_bounds
export functionalize_stateful, stateful_snapshot

end # module ReactiveKernelMethods
