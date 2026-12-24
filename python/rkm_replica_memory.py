"""Plan the physical width of one replica batch before allocating its lane state."""
import math

import jax
import numpy as np

from rkm_jax import allocation_error, allocator_budget
from rkm_lanes import BETWEEN, _WAITING


TUNING_FIELDS = ("position", "control", "inverse_mass", "step_size", "evaluations", "transitions",
                 "warmup_divergences", "restarts", "phase", "search_iterations")


def _batched(tree, *axes):
    return jax.tree.map(lambda a: jax.ShapeDtypeStruct((*axes, *a.shape), a.dtype), tree)


def _lane_shapes(tree, shared, *axes):
    """The prepared inputs `tree` as shapes with the leading `axes`; an input in `shared` has none."""
    leaves, structure = jax.tree.flatten(tree)
    if shared is None:
        shared = (False,) * len(leaves)
    return jax.tree.unflatten(structure, [jax.ShapeDtypeStruct(a.shape if once else (*axes, *a.shape), a.dtype)
                                         for once, a in zip(shared, leaves)])


def _bytes(tree):
    return sum(math.prod(a.shape) * a.dtype.itemsize for a in jax.tree.leaves(tree))


def _working_bytes(lowered, live_inputs):
    memory = lowered.compile().memory_analysis()
    if memory is None:
        raise RuntimeError("JAX did not report compiled replica workspace on this device")
    # A pruned argument can still be held by the caller. Reserve inputs and
    # outputs separately even for donated buffers. The allocator can need an
    # additional contiguous block while a previous operation still holds one.
    return (max(live_inputs, memory.argument_size_in_bytes) + memory.output_size_in_bytes
            + memory.temp_size_in_bytes)


def _stage_bytes(bundle, warmup, sample, state, data, initial, key, width, segment, shared=None):
    levels = bundle.levels
    ladders = width // levels
    states = _batched(state, width)
    per_lane = (_lane_shapes(data, shared, width), jax.ShapeDtypeStruct((width,), bundle.dtype))
    starts = _batched(initial, width)
    keys = _batched(key, width)
    index_type = jax.dtypes.canonicalize_dtype(np.int64)
    index = jax.ShapeDtypeStruct((), index_type)
    rows = _batched(index, width)
    mask = jax.ShapeDtypeStruct((width,), np.bool_)
    resident = _bytes((states, per_lane))
    start_args = (per_lane, states, mask, rows, starts, keys)
    run_args = (per_lane, rows, states, index)
    phases = dict(start=_working_bytes(warmup.start.lower(*start_args), _bytes(start_args)),
                  round=_working_bytes(warmup.run.lower(*run_args), _bytes(run_args)))
    if warmup.between_flag is not None:
        args = (per_lane, rows, states, _batched(index, BETWEEN), index)
        phases["centering"] = _working_bytes(warmup.between.lower(*args), _bytes(args))
    for name, fields in (("phase", ("phase",)), ("tuning", TUNING_FIELDS)):
        # The per-lane model inputs survive each read and the gather of
        # finished tuning rows can briefly coexist with the full readout.
        read = warmup.read.lower(states, fields)
        phases[name] = _bytes(per_lane) + _working_bytes(read, _bytes(states)) + _bytes(read.out_info)
    # Refills can replace prepared inputs while the previous inputs are live;
    # narrowing a sparse pool gathers state and data before releasing either.
    phases["refill"] = resident + 2 * _bytes(per_lane)
    phases["compaction"] = resident + (resident // width) * min(width, max(2, width // 4))

    prod = _batched(initial, ladders, levels)
    labels = _batched(index, ladders, levels)
    epsilon = jax.ShapeDtypeStruct(labels.shape, bundle.dtype)
    # One ladder's blocks, in the order of `_BLOCKS` in rkm_replica.py.
    dimension, count = len(bundle.coordinates), bundle.kernels.SCORE["blocks"]
    blocks = tuple(jax.ShapeDtypeStruct((ladders, *shape), bundle.dtype) for shape in (
        (dimension, count), (dimension, count), (dimension, 2), (count,), (count,), ()))
    args = (_lane_shapes(data, shared, ladders), prod["position"], prod["control"], prod["inverse_mass"],
            epsilon, _batched(key, ladders), labels, blocks, index)
    # A suspended warm-up may retain look-ahead state during production.
    # Include the transfer of inputs selected from this chunk alongside it.
    size = min(segment, bundle.draws)
    phases["sampling"] = resident + _bytes(args[0]) + _working_bytes(sample.lower(*args, size), _bytes(args))
    return phases


def replica_lane_plan(bundle, warmup, sample, data, initials, key, lanes, nfits, segment, *, shared=None):
    """The physical lanes of a replica batch that fit the device's memory, with what was measured.

    `shared` names the prepared inputs `data` that every fit of the batch
    shares, in leaf order, as `warmup` and `sample` were built with them
    (`rkm_replica._batch_operations`): such an input is in memory once and has
    no lane axis in the stages this plan compiles. Without it every input has
    a row for each lane.
    """
    device = key.device
    levels = bundle.levels
    width = min(lanes, nfits * bundle.chains * levels)
    plan = dict(requested_lanes=int(lanes), physical_lanes=int(width), budget_bytes=None,
                estimated_peak_bytes=None, limiting_phase=None)
    budget = allocator_budget(device)
    if budget is None and device.platform == "cpu":
        return plan
    if budget is None:
        raise RuntimeError(f"{device} does not report the allocator limit and usage for replica lane sizing")
    state = jax.eval_shape(lambda: bundle.template((data, bundle.betas[0]), segment))
    initial = jax.tree.map(lambda a: a[0, 0], initials)
    # Keys for queued temperatures live across chunks. Admission processes
    # summaries for the whole batch even if the physical pool is small.
    fixed = nfits * bundle.chains * key.dtype.itemsize * (levels + 1)
    summaries = jax.ShapeDtypeStruct((nfits, bundle.chains, len(_WAITING)), bundle.dtype)
    verdicts = jax.ShapeDtypeStruct((nfits, bundle.chains, 4), bundle.dtype)
    admission_inputs = _bytes((summaries, verdicts, bundle.thresholds))
    admission = max(_working_bytes(warmup.admit.lower(summaries, verdicts, settle, bundle.thresholds),
                                   admission_inputs) for settle in (False, True))
    state_bytes = _bytes(state)
    # A lane's own prepared inputs, and the inputs that all lanes share.
    leaves = jax.tree.leaves(data)
    lane_data_bytes = _bytes([a for once, a in zip(shared or (False,) * len(leaves), leaves) if not once])
    shared_bytes = _bytes(data) - lane_data_bytes
    lane_bytes = state_bytes + lane_data_bytes + bundle.dtype.itemsize
    while True:
        # Reject obviously oversized shapes before compiling them.
        peaks = {"start": shared_bytes + width * (lane_bytes + state_bytes)}
        if fixed + peaks["start"] <= budget:
            try:
                peaks = _stage_bytes(bundle, warmup, sample, state, data, initial, key, width, segment, shared)
            except (MemoryError, jax.errors.JaxRuntimeError) as error:
                if not allocation_error(error):
                    raise
                if width == levels:
                    raise MemoryError(f"Could not compile one replica ladder ({levels} lanes) "
                                      f"within the {budget}-byte allocator budget") from error
                width = max(levels, width // 2)
                continue
            peaks["admission"] = shared_bytes + width * lane_bytes + admission
            remaining = allocator_budget(device)
            if remaining is not None:
                budget = min(budget, remaining)
        phase = max(peaks, key=peaks.get)
        peak = fixed + peaks[phase]
        if peak <= budget:
            plan.update(physical_lanes=int(width), budget_bytes=budget, state_bytes_per_lane=state_bytes,
                        prepared_bytes_per_lane=lane_data_bytes, shared_prepared_bytes=shared_bytes,
                        estimated_peak_bytes=peak,
                        limiting_phase=phase, stage_bytes={k: fixed + v for k, v in peaks.items()})
            return plan
        if width == levels:
            raise MemoryError(f"One replica ladder ({levels} lanes) needs an estimated {peak} bytes "
                              f"during {phase}; the allocator budget is {budget} bytes")
        width = max(levels, width // 2)
