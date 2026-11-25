"""Stream a pure per-draw JAX read to an ordered host sink."""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from time import perf_counter

import jax
import jaxlib
import numpy as np
import treebars as tb

from rkm_jax import compiler_options
from rkm_storage import atomic_json, canonical, digest


@dataclass
class ReaderStats:
    draws: int = 0
    blocks: int = 0
    block_size: int = 0
    working_bytes: int = 0
    overlap: bool = False
    retries: int = 0
    compile_seconds: float = 0.0
    read_seconds: float = 0.0
    copy_wait_seconds: float = 0.0
    sink_seconds: float = 0.0


def _allocation_error(error):
    message = str(error).lower()
    return isinstance(error, MemoryError) or (
        isinstance(error, jax.errors.JaxRuntimeError)
        and any(s in message for s in ("out of memory", "failed to allocate", "cuda_error_out_of_memory")))


def _check_dtype(value):
    if hasattr(value, "dtype") and jax.dtypes.canonicalize_dtype(value.dtype) != value.dtype:
        raise ValueError(f"JAX would narrow {value.dtype}; configure JAX precision before reading")


def _host_draws(draws, axes):
    if not isinstance(draws, (tuple, list)) or not draws:
        raise ValueError("pass draw arrays as a nonempty tuple or list")
    if axes is None:
        axes = (-1,) * len(draws)
    if len(axes) != len(draws):
        raise ValueError("supply one draw axis per input")
    arrays = []
    for draw, axis in zip(draws, axes):
        if isinstance(draw, jax.Array) and any(d.platform != "cpu" for d in draw.devices()):
            raise ValueError("pass host draw arrays so only the current block occupies the device")
        array = np.moveaxis(np.asarray(draw), axis, -1)
        _check_dtype(array)
        arrays.append(array)
    if len({a.shape[-1] for a in arrays}) != 1:
        raise ValueError("draw axes have different lengths")
    return tuple(arrays)


def _block(array, start, size):
    part = array[..., start:start + size]
    missing = size - part.shape[-1]
    if missing:
        # A valid draw is safe padding even for constrained or indexed reads.
        part = np.pad(part, [(0, 0)] * (part.ndim - 1) + [(0, missing)], mode="edge")
    return np.ascontiguousarray(part)


def _available(device, budget):
    stats = device.memory_stats() or {}
    if "bytes_limit" in stats and "bytes_in_use" in stats:
        # Leave room for allocator rounding and other work on this device.
        budget = min(budget, int(0.9 * (stats["bytes_limit"] - stats["bytes_in_use"])))
    elif device.platform != "cpu" and math.isinf(budget):
        raise ValueError("device reports no free allocator memory; supply memory_budget_bytes")
    return budget


@dataclass
class _Plan:
    executable: object
    size: int
    working_bytes: int
    overlap: bool


class _Reader:
    def __init__(self, read, draws, prepared, reduce, reduction_data, device, budget, stats):
        self.draws = draws
        self.device = device
        self.budget = budget
        self.stats = stats
        constants = (prepared, reduction_data)
        for leaf in jax.tree.leaves(constants):
            _check_dtype(leaf)
        self.constants = jax.block_until_ready(jax.device_put(constants, device))
        self.options = compiler_options(device.platform)

        def one(args, shared):
            data, reduction = shared
            result = read(*args, **data)
            return result if reduce is None else reduce(result, **reduction)

        self.batched = jax.jit(jax.vmap(one, in_axes=((-1,) * len(draws), None), out_axes=-1))

    def lower(self, size):
        args = tuple(jax.ShapeDtypeStruct((*a.shape[:-1], size), a.dtype) for a in self.draws)
        return self.batched.lower(args, self.constants)

    def plan(self, size):
        start = perf_counter()
        try:
            executable = self.lower(size).compile(compiler_options=self.options)
        finally:
            self.stats.compile_seconds += perf_counter() - start
        memory = executable.memory_analysis()
        if memory is None:
            raise RuntimeError("JAX did not report compiled reader memory on this device")
        inputs = sum(math.prod(a.shape[:-1]) * a.itemsize for a in self.draws) * size
        # Shared inputs already occupy the device. Reserve the draw buffers,
        # transfer staging, workspace and output; take no credit for aliasing.
        output = memory.output_size_in_bytes
        working = 2 * inputs + memory.temp_size_in_bytes + output
        available = _available(self.device, self.budget)
        if working > available:
            raise MemoryError(f"{size} draws need {working} working bytes; {available} available")
        return _Plan(executable, size, working, working + output <= available)

    def launch(self, plan, start):
        before = perf_counter()
        args = tuple(jax.device_put(_block(a, start, plan.size), self.device) for a in self.draws)
        result = jax.block_until_ready(plan.executable(args, self.constants))
        self.stats.read_seconds += perf_counter() - before
        before = perf_counter()
        jax.copy_to_host_async(result)
        self.stats.copy_wait_seconds += perf_counter() - before
        return result

    def host(self, result, count):
        before = perf_counter()
        host = jax.tree.map(lambda a: np.asarray(a)[..., :count], result)
        self.stats.copy_wait_seconds += perf_counter() - before
        return host


def _profile(reader, root):
    # Lower one canonical shape without compiling it. StableHLO captures the
    # actual read and reduction, shapes, dtypes and static preparation fields.
    module = reader.lower(1).as_text()
    key = digest(canonical(["reader-rates-v1", digest(module.encode()), jax.__version__, jaxlib.__version__,
                            reader.device.platform, reader.device.device_kind, reader.options]))
    path = root / "rates" / key
    path.mkdir(parents=True, exist_ok=True)
    return path


def _fitting_rates(profile, limit, available):
    rates = {}
    for path in profile.glob("*.json"):
        size = int(path.stem)
        if size <= limit:
            sample = json.loads(path.read_bytes())
            if sample["working_bytes"] <= available:
                rates[size] = sample["draws_per_second"]
    return rates


def _record(profile, plan, rate):
    # Independent sizes have independent commit points, also across processes.
    atomic_json(profile / f"{plan.size}.json", dict(draws_per_second=rate, working_bytes=plan.working_bytes))


def _tune(reader, profile, cold, limit, progress):
    size = max(1, cold // 2)
    candidates = None
    while True:
        tb.update_progress(progress, f"Timing {size} draws")
        try:
            plan = reader.plan(size)
            reader.host(reader.launch(plan, 0), size)
            start = perf_counter()
            reader.host(reader.launch(plan, 0), size)
            _record(profile, plan, size / (perf_counter() - start))
        except (MemoryError, jax.errors.JaxRuntimeError) as error:
            if not _allocation_error(error) or size == 1:
                raise
            if candidates is not None:
                return
            size //= 2
            continue
        if candidates is None:
            # Size a bounded sweep from the first measured footprint. Every
            # proposed shape still gets its own compiler estimate and live check.
            available = _available(reader.device, reader.budget)
            upper = min(limit, cold * 64)
            if math.isfinite(available):
                upper = min(upper, size * available // max(1, plan.working_bytes))
            upper = max(size, upper)
            candidates = iter(sorted({round(n) for n in np.geomspace(size, upper, 4)} - {size}))
        size = next(candidates, None)
        if size is None:
            return


def _blocks(reader, plan, start, total, overlap):
    def transfer(offset):
        stop = min(offset + plan.size, total)
        return slice(offset, stop), reader.launch(plan, offset)

    # Deliver the first result immediately. Thereafter at most one completed
    # device result is copying while the next block uses the workspace.
    first, result = transfer(start)
    yield first, reader.host(result, first.stop - first.start)
    del result
    start = first.stop
    pending = None
    while start < total:
        index, result = transfer(start)
        if pending is not None:
            previous, old = pending
            yield previous, reader.host(old, previous.stop - previous.start)
            del old
        if overlap:
            pending = (index, result)
        else:
            yield index, reader.host(result, index.stop - index.start)
        del result
        start = index.stop
    if pending is not None:
        index, result = pending
        yield index, reader.host(result, index.stop - index.start)


def _stream(reader, profile, rates, cold, total, progress):
    size = max(rates, key=rates.get) if rates else cold
    stats = reader.stats
    serialize = False
    while stats.draws < total:
        plan = None
        try:
            tb.update_progress(progress, f"Preparing blocks of {size} draws")
            plan = reader.plan(size)
            overlap = plan.overlap and not serialize
            stats.block_size, stats.working_bytes, stats.overlap = size, plan.working_bytes, overlap
            start = stats.draws
            before = stats.read_seconds + stats.copy_wait_seconds
            tb.update_progress(progress, "Reading draws")
            yield from _blocks(reader, plan, start, total, overlap)
        except (MemoryError, jax.errors.JaxRuntimeError) as error:
            if not _allocation_error(error):
                raise
            # Sink calls are outside this generator. Restart at the exact
            # committed cursor, first releasing the extra transfer if in use.
            if plan is not None and overlap and stats.draws > start:
                serialize = True
            elif size > 1:
                smaller = {s: r for s, r in rates.items() if s < size}
                size = max(smaller, key=smaller.get) if smaller else size // 2
                serialize = False
            else:
                raise
            stats.retries += 1
        else:
            elapsed = stats.read_seconds + stats.copy_wait_seconds - before
            if size not in rates:
                _record(profile, plan, (stats.draws - start) / elapsed)
        finally:
            plan = None


def run_reader(read, draws, prepared, sink, *, in_axes=None, reduce=None, reduction_data=None,
               device=None, max_block_size=None, memory_budget_bytes=None, tune=False, progress=None):
    """Call sink(slice(start, stop), host_values) in order, with the draw axis last.

    read(*single_draws, **prepared) and reduce(value, **reduction_data) are pure
    JAX functions. Inputs may be host NumPy arrays or memmaps. Each input axis
    defaults to its last dimension. memory_budget_bytes caps additional working
    device memory after placement of shared inputs. max_block_size caps all probes.
    First use starts at up to 128 draws. tune=True times up to four shapes first.
    Rates are local to XDG_CACHE_HOME; JAX uses its configured compilation cache
    or the RKM user cache. See ReaderStats for cumulative stage timings.
    """
    draws = _host_draws(draws, in_axes)
    for name, value in (("max_block_size", max_block_size), ("memory_budget_bytes", memory_budget_bytes)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} must be a positive integer")
    stats = ReaderStats()
    total = draws[0].shape[-1]
    if not total:
        return stats
    if device is None:
        device = jax.device_put(0).device
    limit = min(total, max_block_size or total)
    cold = min(128, limit)
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "reactivekernelmethods"
    if not jax.config.jax_compilation_cache_dir:
        jax.config.update("jax_compilation_cache_dir", str(root / "jax"))
    options = {} if progress is not None else {"snapshot": os.environ.get("KB_PROGRESS_FILE")}
    with jax.default_device(device), tb.with_progress(
            progress if progress is not None else "state", total, description="Posterior reader", **options) as node:
        reader = _Reader(read, draws, prepared, reduce, reduction_data or {}, device,
                         memory_budget_bytes or math.inf, stats)
        profile = _profile(reader, root)
        if tune:
            _tune(reader, profile, cold, limit, node)
        rates = _fitting_rates(profile, limit, _available(device, reader.budget))
        for index, values in _stream(reader, profile, rates, cold, total, node):
            start = perf_counter()
            sink(index, values)
            stats.sink_seconds += perf_counter() - start
            stats.blocks += 1
            count = index.stop - index.start
            stats.draws += count
            tb.update_progress(node, tb.IncrementBy(count))
    return stats
