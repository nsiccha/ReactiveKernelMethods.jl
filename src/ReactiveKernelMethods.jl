"""
    ReactiveKernelMethods

The iterative-method compiler for ReactiveKernels: it compiles stateful
`@kernel` objects and free update methods into state machines (`compile_stateful`,
`compile_state_transition`, `functionalize_stateful`), with effect ports,
host-drained observations, functionalized randomness (`rng_provider`,
`OrderedRNGReplay`) and the experimental captured-program interface
(`prepare_transpiled`). It is built on ReactiveKernels' pure kernels and uses its
internals; ReactiveKernels does not depend on it.
"""
module ReactiveKernelMethods

using ReactiveKernels
# ReactiveKernels internals the compiler reads.
import ReactiveKernels: _canon_int, _CapturedCalleeRef, _check_canon_ints,
    kernel_callee_registrations, _kernel_dom_builtin, _kernel_dom_container,
    _kernel_dom_diag, _kernel_dom_int_scalar, _kernel_dom_lmul_lhs,
    _kernel_dom_num_array, _kernel_dom_num_matrix, _kernel_dom_num_scalar,
    _kernel_dom_rng, _kernel_effect_callee_domain_ok, _kernel_formal_base_name,
    _kernel_is_node_macro, kernel_methods, kernel_module, _kernel_peel_signature,
    kernel_port_names, _kernel_pure_callee_domain_ok, _kernel_pure_primitive_value,
    kernel_rebound, kernel_recipe_ast, kernel_registration, _kernel_resolve_binding,
    _kernel_resolve_captured_ref, _kernel_signature_invoke, kernel_sourceop_form,
    kernel_spec, kernel_subject, _kernel_thaw_ast, kernel_token,
    kernel_type_authorities, kernel_write_roots, _KernelCallSignature, KernelObject,
    _KernelRegistration, _KernelSignatureCallable, _KernelSourceOp,
    _Mode2KernelSkeleton, _PrecompileWarmFunction, _PrimitiveEffect, rename,
    _StatefulKernelSkeleton
using RuntimeGeneratedFunctions
using LinearAlgebra
using Random
RuntimeGeneratedFunctions.init(@__MODULE__)

# Lowered compiler bodies name this package's functions, so they compile with
# their global names resolved here rather than in ReactiveKernels.
macro _native_context(ast)
    ast
end
compile(ast::Expr) = ReactiveKernels._compile(ast, @__MODULE__,
    GlobalRef(@__MODULE__, Symbol("@_native_context")))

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
