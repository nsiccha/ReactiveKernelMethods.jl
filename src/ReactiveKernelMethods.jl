module ReactiveKernelMethods

import DifferentiationInterface
import LinearAlgebra
import LogExpFunctions
import ReactiveKernels
import MutatingFunctions
import TOML
import Treebars
import RuntimeGeneratedFunctions
RuntimeGeneratedFunctions.init(@__MODULE__)
import Base: isvalid, read!
import ReactiveKernels: jax_source, cpp_source, cpp_header
using ReactiveKernels: @traceable, prepare, random_fold, random_normal, random_uniform, random_bool

export Quantity, MethodGraph, MethodState, read!, assign!, isvalid,
       PureKernel, BlackBoxKernel, MappedKernel, NativeBinding, JAXBinding,
       invoke_kernel, target_binding, dependencies, invalidated_by,
       centering_map, centering_inverse, candidate_observations,
       moment_update, moment_merge, candidate_losses, select_controls
export Materialize, Assign, Transition, Sequence, Repeat, While, Choose, MethodSpec,
       Publish, SetValue, run!, jax_source, jax_kernels, centering_primitives,
       QuorumMethod, QuorumState, quorum_state, advance!, advance_streaming!, CENTERING_PHASES, CENTERING_STATUSES,
       CHAIN_SCORE_DEFAULTS, CHAIN_VERDICT_DEFAULTS
export centering_kernels, brm_centering_kernels
export export_brm_method
export fixed_dense_method, fixed_dense_prototype, fixed_dense_state
export run_reader
export SamplerTransition, metropolis_hastings, hamiltonian_monte_carlo, riemannian_hmc
export random_stream, draws_from
export SYMMETRIC_SPLITTINGS, mclmc_method, mclmc_tuning_method
export prepare_julia, transition!, julia_expr, bind_julia_oracle, specialize_julia_oracle
export prepare_device, device_failure
export compile_state_transition
export replica_exchange_pair, write_replica_exchange
export resolve_method, run_resolved, resolved_inputs, resolved_kernel_sites
export method_text, program_text, check_program, program_notes, ProgramCheckError, only_saves_work, check_only_saves_work
export resolved_procedure, resolved_kernel, cpp_source, cpp_header
export nuts_transition_kernel, nuts_segment_kernel, nuts_step_size_search_kernel
export reactive_nuts_method, reactive_nuts_state, reactive_nuts_prototypes,
       nuts_inputs, nuts_outputs, nuts_randomness, jax_nuts_source, nuts_cpp_source, nuts_cpp_header
export NUTSRule, DynamicHMCRule, StanRule, BlackJAXRule, nuts_pieces
export nuts_tree
export nuts_advance_kernel, nuts_advance_state, nuts_advance_method, nuts_advance_inputs, nuts_advance_outputs,
    nuts_advance_prototypes, nuts_advance_result
export nuts_variates_kernel
export nuts_segment_method, nuts_segment_inputs, nuts_segment_outputs, nuts_segment_prototypes,
       nuts_segment_cpp_source, nuts_segment_cpp_header, dual_averaging_rule, dual_averaging_state,
    dual_averaging_settings, dual_averaging_start, dual_averaging_restart, dual_averaging_update,
    dual_averaging_update_used, dual_averaging_averaged_step_size, nuts_step_size_search_method,
    nuts_step_size_search_inputs, nuts_step_size_search_locals, nuts_step_size_search_outputs,
    nuts_step_size_search_prototypes, nuts_step_size_search_cpp_source, nuts_step_size_search_cpp_header,
    nuts_variates, nuts_variates_cpp_source, nuts_variates_cpp_header,
    wasm_sources, packed_layout, unpack_layout
export WarmupHMCGPU, minibatch_svi_method, MINIBATCH_SVI_STATE, MINIBATCH_SVI_DRAWS, MINIBATCH_SVI_CONTROLS
export warmuphmc_method, warmuphmc_prototype, warmuphmc_state, warmuphmc_state_spec, warmuphmc_carried,
       warmuphmc_randomness, warmuphmc_replay_tapes, warmuphmc_halo, warmuphmc_centering,
       WARMUPHMC_PHASES, WARMUPHMC_DEFAULTS
export effective_sample_size, split_rhat, coordinate_ess_rhat, worst_ess_rhat, psis_log_weights,
       kish_effective_size
export ess_rhat_method
export lbfgs_method, pathfinder_method, pathfinder_start_method, finite_start_method, importance_resampling_method,
       write_pathfinder_starts

include("back_ends.jl")
include("emitter_fallbacks.jl")
include("bindings.jl")
include("indexed.jl")
include("state.jl")
include("kernel_syntax.jl")
include("kernel_forms.jl")
include("kernel_bank.jl")
include("kernel_methods.jl")
include("kernel_static.jl")
include("kernel_known.jl")
include("kernel_given.jl")
include("kernel_extensions.jl")
include("diagnostics.jl")
include("psis.jl")
include("centering.jl")
include("centering_metadata.jl")
include("centering_spectra.jl")
include("centering_cells.jl")
include("centering_means.jl")
include("cdar.jl")
include("program.jl")
include("kernel_extension_bodies.jl")
include("named_axes.jl")
include("source_layout.jl")
include("algebra_layout.jl")
include("authoring.jl")
include("size_layout.jl")
include("kernel_records.jl")
include("kernel_configured.jl")
include("kernel_names.jl")
include("stored_outside.jl")
include("resolved_program.jl")
# After the instructions that it walks. state.jl and program.jl call it at a run.
include("number_types.jl")
# Before julia.jl, whose plans keep the value flows it computes.
include("resolve_liveness.jl")
# The Julia planner assigns storage from each name's lifetime.
include("julia_banks.jl")
# Before julia.jl, which gives it each finished driver.
include("julia_lent.jl")
include("julia.jl")
include("forward_copies.jl")
include("resolve_method.jl")
include("resolved_entry.jl")
include("resolved_procedure.jl")
include("resolved_kernel.jl")
include("prepare_device.jl")
include("quorum.jl")
include("jax.jl")
include("jax_data.jl")
include("resolved_jax.jl")
include("mapped.jl")
include("resolved_quorum.jl")
include("cdar_selection.jl")
include("streaming.jl")
include("reader.jl")
include("adaptation.jl")
include("window_adaptation.jl")
include("density_target.jl")
include("warmup_target.jl")
include("fixed.jl")
include("nuts_random.jl")
include("nuts_kernels.jl")
include("leapfrog.jl")
include("nuts.jl")
include("nuts_state.jl")
include("nuts_tree.jl")
include("nuts_jax.jl")
include("nuts_cpp.jl")
include("nuts_segment.jl")
include("nuts_advance.jl")
include("wasm_sources.jl")
include("pathfinder_metric.jl")
include("reflection_metric.jl")
include("warmuphmc.jl")
include("warmuphmc_gpu.jl")
include("minibatch_svi.jl")
include("field_kernels.jl")
include("sampler_transition.jl")
include("kernel_transition.jl")
include("diagnostics_method.jl")
include("random_draws.jl")
include("acceptance.jl")
include("metropolis.jl")
include("hamiltonian.jl")
include("splitting.jl")
include("mclmc.jl")
include("replica_exchange.jl")
include("riemannian.jl")
include("svi_sites.jl")
include("svi_globals.jl")
include("svi_coupling.jl")
include("svi_newton_copies.jl")
include("svi_centering.jl")
include("svi_station_terms.jl")
include("svi_fields.jl")
include("svi_sweep.jl")
include("svi_iteration.jl")
include("lbfgs.jl")
include("pathfinder.jl")
include("program_steps.jl")
include("program_text.jl")
include("program_check.jl")

include("package_extensions.jl")

# A `MethodError` of any function that is given a state says what a state is (kernel_methods.jl),
# and one of a function whose methods a package extension holds says which packages to load
# (package_extensions.jl).
# Each hint is registered by a call that the compiler does not resolve. `register_error_hint` stores
# into a table of Base whose `setindex!` converts a value of unknown type, and a `convert` method of
# another package takes every compiled caller of that out of this package's image.
function __init__()
    Base.invokelatest(Base.Experimental.register_error_hint, _state_error_hint, MethodError)
    Base.invokelatest(Base.Experimental.register_error_hint, _package_extension_error_hint, MethodError)
end

include("precompile.jl")

end
