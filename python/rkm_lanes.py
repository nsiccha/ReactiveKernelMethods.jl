"""Lane scheduling of chains across fits, for methods batched by gradient evaluation.

An evaluation-stepped export runs each chain on a lane of a vmapped batch; every round is
a fixed number of gradient evaluations per lane. After each round the host
streams the lanes' traces into their fits' blocks, judges every fit's
completion quorum (chains not yet started count as still running), releases
lanes whose chain finished or whose fit settled, and refills them with queued
chains of unsettled fits. The emitted method owns all numerical decisions; this
module only moves chains between lanes and indexes their traces.
"""
from collections import deque
import time

import jax
import jax.numpy as jnp
import numpy as np

from rkm_checks import unchecked
from rkm_jax import compiler_options
from rkm_storage import canonical, digest
from rkm_state import value
from rkm_trace import TraceIndex

# Summary row of a chain that has not started: running, keeping no draws, without
# a score or a window end (the columns of `_chain_summary_value` in src/streaming.jl).
_WAITING = (2.0, 1.0, 0.0, np.nan, np.nan, 0.0, np.nan, np.nan, np.nan)
_REPORT = ("phase", "draw_index", "restarts", "window_index", "warmup_divergences",
           "sampling_divergences", "transitions", "evaluations", "step_size", "initial_step",
           "warmup_depths", "sampling_depths", "gate_restarts")


# A chain has ended from this phase code on: completed, then exhausted.
_ENDED = 4


def _where(mask, new, old):
    def pick(n, o):
        if jax.dtypes.issubdtype(n.dtype, jax.dtypes.prng_key):
            data = _where(mask, jax.random.key_data(n), jax.random.key_data(o))
            return jax.random.wrap_key_data(data, impl=jax.random.key_impl(n))
        return jnp.where(mask.reshape(mask.shape + (1,) * (n.ndim - 1)), n, o)
    return jax.tree.map(pick, new, old)


def _scatter(states, rows, moved):
    """Replace selected lane rows, dropping out-of-range padding."""
    def put(x, y):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            data = jax.random.key_data(x).at[rows].set(jax.random.key_data(y), mode="drop")
            return jax.random.wrap_key_data(data, impl=jax.random.key_impl(x))
        return x.at[rows].set(y, mode="drop")
    return jax.tree.map(put, states, moved)


def shared_leaves(trees):
    """Which leaves of the fits' prepared inputs are equal in every fit, in leaf order.

    Equal is the same shape, type and bytes, so that a fit sees the values it
    would see by itself. `run_lanes` and the replica scheduler pass such a leaf
    to their compiled operations once, without a row for each fit
    (`stack_prepared`, `lane_inputs`). Under the lanes' map an index array
    that has a row for each fit makes every gather and scatter by it a batched
    one; one that every lane shares indexes as in a single fit. In the one
    timing so far that made no difference to a round's seconds: 8 fits of a
    four-term panel on 4 lanes of a card, with one shared array of 8,640
    bytes (benchmark/shared_inputs/receipts). A model whose shared arrays
    are large is not measured.
    """
    structure = jax.tree.structure(trees[0])
    if any(jax.tree.structure(tree) != structure for tree in trees[1:]):
        raise ValueError("the fits' prepared inputs differ in structure")

    def equal(column):
        first = np.asarray(column[0])
        content = first.tobytes()
        return all(other.dtype == first.dtype and other.shape == first.shape and other.tobytes() == content
                   for other in map(np.asarray, column[1:]))

    return tuple(equal(column) for column in zip(*(jax.tree.leaves(tree) for tree in trees)))


def shared_inputs(tree, shared):
    """The names of the inputs that a batch is given once, for its manifest, in sorted order.

    `tree` holds the prepared inputs of one of its fits and `shared` is
    `shared_leaves` of them all. A leaf need not be one input: a model that
    ReactiveKernels wrote keeps its prepared numbers in one array for each
    type (`PreparedData`), and such an array is shared or stacked whole. So
    the flags are read by name, as the model reads its data. An input is
    named when every number of it is in a shared leaf. A static value, which
    is part of the tree's structure, is not named.
    """
    leaves, structure = jax.tree.flatten(tree)
    flags = jax.tree.unflatten(structure, [np.broadcast_to(np.bool_(once), np.shape(leaf))
                                           for once, leaf in zip(shared, leaves)])
    entries = {name: jax.tree.leaves(flags[name]) for name in flags}
    return sorted(name for name, parts in entries.items() if parts and all(np.all(part) for part in parts))


def mapped_leaves(function, stacked, shared):
    """`stacked` with `function` at its leaves that have a row for each fit or lane.

    A shared leaf stays as it is. `shared` is in leaf order, as `shared_leaves`
    gives it; `None` says that no leaf is shared.
    """
    leaves, structure = jax.tree.flatten(stacked)
    if shared is None:
        shared = (False,) * len(leaves)
    if len(shared) != len(leaves):
        raise ValueError(f"{len(shared)} leaves are named as shared or not; the prepared inputs have {len(leaves)}")
    return jax.tree.unflatten(structure, [x if once else function(x) for once, x in zip(shared, leaves)])


def stack_prepared(trees, shared=None):
    """One tree of the prepared inputs of `trees`, one tree for each fit.

    A shared leaf is there once, as the first fit has it; every other leaf is
    stacked over the fits. `shared` is `shared_leaves(trees)` unless it is
    given, as it is where `trees` are only some of a batch's fits. Returns the
    tree and `shared`.
    """
    if shared is None:
        shared = shared_leaves(trees)
    structure = jax.tree.structure(trees[0])
    columns = list(zip(*(jax.tree.leaves(tree) for tree in trees)))
    if len(shared) != len(columns):
        raise ValueError(f"{len(shared)} leaves are named as shared or not; the prepared inputs have {len(columns)}")
    return jax.tree.unflatten(structure, [jnp.asarray(column[0]) if once else jnp.stack(column)
                                         for once, column in zip(shared, columns)]), tuple(shared)


def lane_axes(tree, shared=None):
    """The `in_axes` of a map over lanes for an argument that is a tree of `stack_prepared`.

    0 at a leaf with a row for each lane, and `None`, not mapped, at a shared
    one. Without `shared` every leaf has a row: 0.
    """
    if shared is None:
        return 0
    leaves, structure = jax.tree.flatten(tree)
    if len(shared) != len(leaves):
        raise ValueError(f"{len(shared)} leaves are named as shared or not; the prepared inputs have {len(leaves)}")
    return jax.tree.unflatten(structure, [None if once else 0 for once in shared])


def lane_inputs(shared=None):
    """The function `(stacked, row) -> one fit's prepared inputs`, for a tree of `stack_prepared`.

    It takes a leaf with a row for each fit at `row` and returns a shared leaf
    as it is, never indexed: under the lanes' map that leaf has no lane axis.
    """
    return lambda stacked, row: mapped_leaves(lambda x: x[row], stacked, shared)


# A round's loops (its evaluations and NUTS's subtree merges) run as CUDA graphs
# with conditional nodes instead of host-driven loops: without them the host
# waits on the device at every loop test.
COMMAND_BUFFERS = {"xla_gpu_enable_command_buffer": "FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL",
                   "xla_gpu_graph_min_graph_size": 1}

# The fewest rows of a round that is compiled with `COMMAND_BUFFERS`. The
# replica scheduler has kept two rows since it first narrowed its rounds on a
# card, with the words "at width one the CUDA command-buffer round can corrupt
# an otherwise valid phase". No measurement behind those words is kept, and
# none was made of the round of `run_lanes`: the corruption is unmeasured
# there. Until it is measured, no round is compiled at one row where the
# options apply. `round_rows` gives a single lane an idle row beside it, and
# the replica scheduler narrows no further than this on any backend.
COMMAND_BUFFER_ROWS = 2


def command_buffered():
    """Whether a round compiled in this process takes `COMMAND_BUFFERS`: on a GPU."""
    return jax.default_backend() == "gpu"


def round_rows(lanes):
    """The rows a round of `lanes` lanes is compiled and run at.

    `lanes`, and at least `COMMAND_BUFFER_ROWS` where `COMMAND_BUFFERS` apply.
    A row beyond `lanes` is idle: no chain is assigned to it.
    """
    return max(lanes, COMMAND_BUFFER_ROWS) if command_buffered() else lanes


# Where the quorum's admission runs: a platform name, or None for JAX's
# default device. The admission's inputs are put together on the host and its
# verdicts go back there, and its loops are short and many (one over a fit's
# chains in every pass), so on a GPU the host can wait on the device at every
# loop test. `benchmark/admission/admit_time.jl` times it on both, and its
# receipt is beside it: with one fit per batch in Float64, at 4, 64 and 1,024
# chains, a call on the CPU was 5 to 29 times faster than on an RTX 5060 Ti in
# the median of 20 calls. A batch of many fits and Float32 were not measured.
# Set None to try the default device there (the script takes the number of
# fits and the precision). A process whose JAX has no CPU platform, such as
# one with `JAX_PLATFORMS=cuda`, is refused when its lane executables are
# built (`admission_device`): add `cpu` to `JAX_PLATFORMS` there, or set None.
# A card may be named "gpu" or "cuda": a dense bundle's admission gets the
# compiler's options of the platform JAX reports for the device, which is
# "gpu" under either name (`admission_options`).
ADMISSION_DEVICE = "cpu"


def mapped_admission(module, lanes):
    """`module.admit` over a batch of fits: summaries (fits, chains, 9), verdicts (fits, chains, 4)."""
    def admit(summaries, verdicts, settle, thresholds):
        return lanes(lambda s, v: module.admit(s, v, settle, thresholds))(summaries, verdicts)
    return admit


def admission_inputs(*arrays, device=None):
    """Host arrays as arguments of the admission, on `device` (a platform name) or JAX's default device.

    A compiled program runs where its arguments are.
    """
    if device is None:
        return tuple(jnp.asarray(a) for a in arrays)
    target = jax.devices(device)[0]
    return tuple(jax.device_put(np.asarray(a), target) for a in arrays)


def admission_device(name):
    """`name`, once this process's JAX is known to have it: None, or a platform name.

    `LaneExecutables` asks when it is built, so a process without the platform
    stops before it computes anything, and not at its first admission. There
    is no fallback to the default device: on a GPU that would slow the
    admission down without a word.
    """
    if name is None:
        return None
    try:
        jax.devices(name)
    except RuntimeError as error:
        raise RuntimeError(
            f"ADMISSION_DEVICE = {name!r} in rkm_lanes.py, and this process's JAX has no such platform "
            f"(JAX_PLATFORMS is {jax.config.jax_platforms!r}; JAX: {error}). Add {name!r} to "
            "JAX_PLATFORMS, or set rkm_lanes.ADMISSION_DEVICE = None to run the admission on JAX's "
            "default device.") from error
    return name


def admission_options(device):
    """The compiler's options for a dense bundle's admission on `device` (None: JAX's default device).

    They are those of the platform JAX reports for the device, not of the
    name `ADMISSION_DEVICE` spells: a card is "gpu" there, whether it was
    named "gpu" or "cuda", and `compiler_options` knows it by that name.
    """
    return compiler_options(jax.devices(device)[0].platform)


class LaneExecutables:
    """Compiled lane operations for one bundle, batch of fits and lane count.

    On a GPU the round is compiled with `COMMAND_BUFFERS` unless
    `command_buffers=False`. With them it takes at least `COMMAND_BUFFER_ROWS`
    rows of lanes: `round_rows` says how many rows a number of lanes needs.

    `shared` names the leaves of the prepared inputs that the operations are
    given once, as `stack_prepared` returns it. Without it every leaf has a
    row for each fit.
    """

    def __init__(self, bundle, segment_draws, *, shared=None, command_buffers=True):
        # First, so that a process whose JAX lacks the admission's platform
        # is refused before anything is built.
        device = admission_device(ADMISSION_DEVICE)
        module, quantities = bundle.module, bundle.module.QUANTITIES
        lanes, compiled = bundle.checks.lanes, bundle.checks.compiled
        index = quantities.index
        deterministic = compiler_options() if bundle.kind == "fixed_dense" else {}
        self.shared = None if shared is None else tuple(shared)
        gather = lane_inputs(self.shared)

        def fresh(stacked, fit, initial, key):
            prepared = gather(stacked, fit)
            method = bundle.bind(prepared)
            state = bundle.template(prepared, segment_draws)
            if self.sync_flag is not None:
                # The resolved entry carries the cached target across leaves.
                # A refill must evaluate that lane's own start and prepared data.
                position = initial["model_position"]
                density, gradient = jax.value_and_grad(bundle.logdensity(prepared))(position, initial["control"])
                initial = dict(initial, position=position, logdensity=density, gradient=gradient)
            for name, v in initial.items():
                state = method.WRITERS[index(name)](state, v)
            return method.WRITERS[index("chain_key")](state, key)

        def start(stacked, states, mask, fit, initial, key):
            new = lanes(fresh, in_axes=(None, 0, 0, 0))(stacked, fit, initial, key)
            return _where(mask, new, states)

        # Every lane runs the same number of evaluations per round. The count is
        # passed unbatched: a per-lane loop bound would make `vmap` select every
        # carried array, the halo included, at every evaluation.
        evaluations_at = index("segment_evaluations")

        def run(stacked, fit, states, evaluations):
            def one(f, s):
                old = module.READERS[evaluations_at](s)[1]
                s = module.WRITERS[evaluations_at](s, evaluations.astype(old.dtype))
                return bundle.bind(gather(stacked, f)).run(s)
            return lanes(one)(fit, states)

        def judge(states):
            return lanes(module.summary)(states)

        admit = mapped_admission(module, lanes)

        def read(states, names):
            return {n: lanes(lambda s: module.READERS[index(n)](s)[1])(states) for n in names}

        # The method's between-rounds step (the warm-up's centring transport),
        # for the lanes whose flag is set: `take` names BETWEEN lanes (repeats
        # pad it) and only the first `count` are written back.
        self.between_flag = None
        if getattr(module, "BETWEEN_WHEN", None) is not None:
            self.between_flag = quantities[module.BETWEEN_WHEN]

            def between(stacked, fit, states, take, count):
                chosen = jax.tree.map(lambda x: x[take], states)
                moved = lanes(lambda f, s: bundle.bind(gather(stacked, f)).between(s))(fit[take], chosen)
                rows = jnp.where(jnp.arange(take.shape[0]) < count, take, fit.shape[0])
                return _scatter(states, rows, moved)

        self.sync_flag = None
        if getattr(module, "SYNC_WHEN", None) is not None:
            self.sync_flag = quantities[module.SYNC_WHEN]

            def share(states, rows):
                group = jax.tree.map(lambda x: x[rows], states)
                return _scatter(states, rows, module.synchronize(group))

            self.share = compiled(share, donate_argnums=0, compiler_options=deterministic)

        # Lane states are large (the halo): every operation that returns them
        # updates them in place, so the card never holds two copies.
        self.start = compiled(start, donate_argnums=1, compiler_options=deterministic)
        options = dict(deterministic)
        if command_buffers and command_buffered():
            options.update(COMMAND_BUFFERS)
        self.run = compiled(run, donate_argnums=2, compiler_options=options)
        self.judge = compiled(judge, compiler_options=deterministic)
        # The admission is compiled for the device `settle_quorums` puts its inputs on.
        admission = admission_options(device) if bundle.kind == "fixed_dense" else {}
        self.admit = compiled(admit, static_argnums=2, compiler_options=admission)
        self.read = compiled(read, static_argnums=1)
        self.verdicts = compiled(lanes(module.WRITERS[index("verdict")]), donate_argnums=0)
        if self.between_flag is not None:
            self.between = compiled(between, donate_argnums=2, compiler_options=options)

    def transport_pending(self, stacked, fit, states, busy):
        if self.between_flag is None:
            return states
        flag = self.between_flag
        pending = np.flatnonzero(np.asarray(self.read(states, (flag,))[flag]) & busy)
        for start in range(0, len(pending), BETWEEN):
            chunk = pending[start:start + BETWEEN]
            take = np.pad(chunk, (0, BETWEEN - len(chunk)), mode="edge")
            states = self.between(stacked, fit, states, jnp.asarray(take), jnp.asarray(len(chunk)))
        return states


# Lanes whose between-rounds step runs together, in one compiled call.
BETWEEN = 8

# A checkpoint copies every lane's state to the host and writes it. After a
# round, the run commits one once the time since the last commit is at least
# this many times what that commit took, so checkpoints take at most about a
# twentieth of the run. Small states commit after every round; a stop loses
# the rounds since the last commit, which a resume then runs again.
COMMIT_SPACING = 20


class Commits:
    """A run's checkpoints, spaced by what each one cost (`COMMIT_SPACING`).

    `record(*args)` builds a checkpoint's record and `on_commit` commits it;
    `timing["checkpoint"]` adds up both. Without `on_commit` there are none.
    """

    def __init__(self, on_commit, record, timing):
        self.on_commit, self.record, self.timing = on_commit, record, timing
        self.cost, self.at = 0.0, time.perf_counter()

    def __call__(self, *args, force=False):
        start = time.perf_counter()
        if self.on_commit is None or not (force or start - self.at >= COMMIT_SPACING * self.cost):
            return
        self.on_commit(self.record(*args))
        self.at = time.perf_counter()
        self.cost = self.at - start
        self.timing["checkpoint"] += self.cost


def settle_quorums(executables, bundle, summaries, verdicts, settled):
    """Judge the unsettled fits on their chains' summaries; return the verdicts.

    A fit settles, in `settled`, once enough of its chains are admitted or none
    is still running. Its verdicts are then final.
    """
    def admit(verdicts, settle):
        summary, verdict, thresholds = admission_inputs(summaries, verdicts, bundle.thresholds,
                                                        device=ADMISSION_DEVICE)
        return [np.asarray(x) for x in jax.device_get(executables.admit(summary, verdict, settle, thresholds))]
    new, admitted, active = admit(verdicts, False)
    verdicts = np.where(settled[:, None, None], verdicts, new)
    finishing = ~settled & ((admitted >= bundle.min_completed) | ~active)
    if np.any(finishing):
        verdicts = np.where(finishing[:, None, None], admit(verdicts, True)[0], verdicts)
        settled |= finishing
    return verdicts


def _round_blocks(ids, indices, lane_fit, lane_chain, lanes_with, fields, big, verdicts):
    """Yield one sparse round in the per-fit layout, in original chain order."""
    by_fit = {}
    for k, lane in enumerate(lanes_with):
        by_fit.setdefault(lane_fit[lane], []).append((k, lane))
    C = verdicts.shape[1]
    _, d, width = big["draws"].shape
    dtype = big["draws"].dtype
    counts = fields["trace_count"]
    for f, rows in by_fit.items():
        block = dict(draws=np.zeros((C, d, width), dtype),
                     log_density=np.zeros((C, width), dtype), divergent=np.zeros((C, width), bool),
                     count=np.zeros(C, np.int64), epoch=np.zeros(C, np.int64), start=np.zeros(C, np.int64),
                     transition_start=np.zeros(C, np.int64), phase_after_round=np.zeros(C, np.int64),
                     verdict_before_judging=np.asarray(verdicts[f]).copy())
        for k, l in rows:
            c = lane_chain[l]
            n = int(counts[l])
            block["draws"][c, :, :n] = big["draws"][k][:, :n]
            block["log_density"][c, :n] = big["log_densities"][k][:n]
            block["divergent"][c, :n] = big["trace_divergent"][k][:n]
            for name in ("count", "epoch", "start", "transition_start"):
                block[name][c] = fields["trace_" + name][l] if name != "count" else n
            block["phase_after_round"][c] = fields["phase"][l]
        indices[f].append(block)
        yield ids[f], block


def run_lanes(bundle, jobs, prepared, initials, keys, *, lanes, segment_draws, store, on_round=None,
              on_commit=None, saved=None):
    """Run every chain of `jobs` (one FitJob each) on at most `lanes` lanes.

    A round has `round_rows` rows: where `COMMAND_BUFFERS` apply, a single
    lane has an idle row beside it.

    A prepared leaf that is equal in every fit of `jobs` is passed to the
    compiled operations once (`shared_leaves`); the others are stacked over
    the fits and each lane takes its fit's row.

    `initials[fit_id]` holds per-chain start arrays, `keys[fit_id]` the chains'
    root keys. Returns per-fit traces (block references), outcomes and timing,
    and in `shared_inputs` the names of the inputs that were passed once.

    `timing` is in seconds: `device` for the rounds and the steps between them,
    `judge` for reading every chain's summary row off the device, `admission`
    for the quorum's verdicts (`settle_quorums`), `transfer` for a round's small
    fields and draws, `checkpoint`, `compile` for the round and `initialize`.
    The first round's `judge` and `admission` hold their compilation.

    With `on_commit`, the run checkpoints its complete state between rounds:
    every lane's state, which chain each lane runs, the queue, the quorum
    inputs and the reports, with the traces written so far. It passes each
    checkpoint as a JSON-ready record to `on_commit`, which must commit it.
    `saved`, such a record, continues the run from that round exactly.
    """
    timing = {k: 0.0 for k in ("compile", "initialize", "device", "judge", "admission", "transfer",
                               "checkpoint")}
    ids = [j.fit_id for j in jobs]
    F, C = len(ids), bundle.chains
    used = min(lanes, F * C)
    # A single lane on a card has an idle row beside it (`COMMAND_BUFFER_ROWS`).
    L = round_rows(used)
    started_at = time.perf_counter()
    stacked, shared = stack_prepared([prepared[i] for i in ids])
    starts = jax.tree.map(lambda *xs: jnp.stack(xs), *[initials[i] for i in ids])   # (F, C, ...)
    chain_keys = jnp.stack([keys[i] for i in ids])                                  # (F, C)
    width = bundle.segment_evaluations or segment_draws
    if bundle.kind == "fixed_dense" and (used < C or width > segment_draws):
        raise ValueError("fixed_dense needs lanes >= chains and segment_draws >= segment_evaluations")
    # Keep compiled functions, never data or chain states, across batches.
    # The compiled operations index a leaf or take it whole, so the signature
    # names the shared leaves: the shapes need not tell, since a shared leaf
    # can have as many rows of its own as another batch has fits.
    signature = (L, segment_draws, jax.default_backend(), jax.config.jax_enable_x64,
                 digest(canonical(bundle.identity)), jax.tree.structure(stacked), shared,
                 tuple((a.shape, a.dtype) for a in jax.tree.leaves(stacked)))
    if signature not in bundle.executables:
        bundle.executables[signature] = LaneExecutables(bundle, segment_draws, shared=shared)
    executables = bundle.executables[signature]
    evaluations = jnp.asarray(width)
    order = [(f, c) for f in range(F) for c in range(C)]
    queue = deque(order)
    lane_fit, lane_chain = np.zeros(L, np.int32), np.zeros(L, np.int32)
    busy = np.zeros(L, bool)
    started, done = np.zeros((F, C), bool), np.zeros((F, C), bool)
    summaries = np.tile(np.asarray(_WAITING, bundle.dtype), (F, C, 1))
    verdicts = np.tile(np.asarray([0.0, np.nan, np.nan, np.nan], bundle.dtype), (F, C, 1))
    settled = np.zeros(F, bool)
    indices = [TraceIndex(C) for _ in ids]
    traces = {i: [] for i in ids}
    reports = {i: [dict(chain=c + 1, started=False) for c in range(C)] for i in ids}
    timing["initialize"] += time.perf_counter() - started_at

    def assign(states):
        # Among the lanes: a row beyond them stays idle.
        free = deque(l for l in range(used) if not busy[l])
        take = []
        while free and queue:
            f, c = queue.popleft()
            if settled[f]:
                continue
            l = free.popleft()
            lane_fit[l], lane_chain[l], busy[l] = f, c, True
            started[f, c] = True
            reports[ids[f]][c]["started"] = True
            take.append(l)
        if not take:
            return states
        mask = np.zeros(L, bool)
        mask[take] = True
        pick = lambda tree: jax.tree.map(lambda x: x[lane_fit, lane_chain], tree)
        return executables.start(stacked, states, jnp.asarray(mask), jnp.asarray(lane_fit),
                                 pick(starts), chain_keys[lane_fit, lane_chain])

    rounds = 0

    def scheduler(states):
        # Everything the next round reads besides the traces and the reports.
        # The queue is always a suffix of `order`: `assign` only takes from its front.
        return dict(states=states, lane_fit=lane_fit, lane_chain=lane_chain, busy=busy, started=started,
                    done=done, summaries=summaries, verdicts=verdicts, settled=settled,
                    queued=np.int64(len(queue)), rounds=np.int64(rounds))

    def checkpoint(states):
        return dict(checkpoint=store.checkpoint(scheduler(states)), rounds=rounds, traces=traces,
                    reports=reports, timing=dict(timing), compilations=compilations)

    commit = Commits(on_commit, checkpoint, timing)

    # Every lane starts with a placeholder state: the first fit's template in
    # the phase of a chain that has ended, which a round leaves as it is. A
    # lane that is assigned a chain takes that chain's fresh state whole; a
    # row that never is (`round_rows`) stays idle.
    t0 = time.perf_counter()
    phase = bundle.module.QUANTITIES.index("phase")

    def placeholder(_):
        state = bundle.template(prepared[ids[0]], segment_draws)
        code = jnp.asarray(_ENDED, bundle.module.READERS[phase](state)[1].dtype)
        return bundle.module.WRITERS[phase](state, code)

    template = unchecked(placeholder)(jnp.arange(L))
    if saved is None:
        states = assign(template)
        jax.block_until_ready(states)
        timing["compile"] += time.perf_counter() - t0
    else:
        restored = store.restore(saved["checkpoint"], scheduler(template))
        states = restored.pop("states")
        host = {name: np.array(v) for name, v in restored.items()}
        for name, array in (("lane_fit", lane_fit), ("lane_chain", lane_chain), ("busy", busy),
                            ("started", started), ("done", done), ("summaries", summaries),
                            ("verdicts", verdicts), ("settled", settled)):
            array[...] = host[name]
        queue.clear()
        queue.extend(order[len(order) - int(host["queued"]):])
        rounds = int(host["rounds"])
        if rounds != saved["rounds"]:
            raise ValueError("lane checkpoint round differs from its record")
        traces.update(saved["traces"])
        reports.update(saved["reports"])
        for f, fit_id in enumerate(ids):
            for reference in traces[fit_id]:
                indices[f].append(store.read_arrays(reference))
        for name in timing:
            timing[name] += saved["timing"][name]
        timing["initialize"] += time.perf_counter() - t0
    # The round compiles ahead of the loop, so its minutes of compilation are
    # reported as such rather than inside the first round's device time.
    t0 = time.perf_counter()
    reused = hasattr(executables, "compiled")
    if not reused:
        executables.compiled = executables.run.lower(stacked, jnp.asarray(lane_fit), states, evaluations).compile()
        if executables.sync_flag is not None:
            # Inspection text is audit evidence. It need not be stable across compilations.
            representation = executables.compiled.as_text()
            executables.graph = digest(representation.encode()) if representation else None
    run_round = executables.compiled
    compilations = saved.get("compilations", []) if saved else []
    if executables.sync_flag is not None:
        compilations = compilations + [dict(graph_sha256=dict(round=executables.graph), reused=reused)]
    timing["compile"] += time.perf_counter() - t0
    if saved is None:
        commit(states, force=True)
    small = ("trace_count", "trace_epoch", "trace_start", "trace_transition_start", "phase",
             "draw_index", "restarts", "verdict")
    # The status of a chain the quorum left out while it ran (`_admit` in src/quorum.jl).
    stopped = bundle.module.STATUSES.index("stuck_stepsize")
    if executables.sync_flag is not None:
        small += (executables.sync_flag,)
    while not np.all(settled):
        t0 = time.perf_counter()
        states = jax.block_until_ready(run_round(stacked, jnp.asarray(lane_fit), states, evaluations))
        states = executables.transport_pending(stacked, jnp.asarray(lane_fit), states, busy)
        jax.block_until_ready(states)
        timing["device"] += time.perf_counter() - t0
        rounds += 1
        t0 = time.perf_counter()
        fields = {k: np.asarray(v) for k, v in jax.device_get(executables.read(states, small)).items()}
        if executables.sync_flag is not None:
            # Siblings can be noncontiguous after refill. Never include a stale
            # row, an unstarted sibling or a chain belonging to a different fit.
            groups = {}
            for lane in np.flatnonzero(busy & fields[executables.sync_flag]):
                groups.setdefault(lane_fit[lane], []).append(lane)
            for rows in groups.values():
                if len(rows) == C:
                    rows.sort(key=lambda i: lane_chain[i])
                    states = executables.share(states, jnp.asarray(rows))
            if any(len(rows) == C for rows in groups.values()):
                fields["phase"] = np.asarray(executables.read(states, ("phase",))["phase"])
        counts = fields["trace_count"] * busy
        width = int(counts.max(initial=0))
        if width:
            # Only the trace fields of the lanes with draws, cut to the round's width.
            lanes_with = np.flatnonzero(counts)
            data = executables.read(states, ("draws", "log_densities", "trace_divergent"))
            # Small dense rounds have many distinct (lanes, width) pairs.
            # Slice them on the host to avoid compiling a gather for each pair.
            if executables.sync_flag is not None and sum(x.nbytes for x in data.values()) <= 2**20:
                big = {k: x[lanes_with, ..., :width] for k, x in jax.device_get(data).items()}
            else:
                take = jnp.asarray(lanes_with)
                big = jax.device_get({k: x[take][..., :width] for k, x in data.items()})
        timing["transfer"] += time.perf_counter() - t0
        if width:
            t0 = time.perf_counter()
            blocks = _round_blocks(ids, indices, lane_fit, lane_chain, lanes_with, fields, big, verdicts)
            for fit_id, reference in store.write_round(blocks).items():
                traces[fit_id].append(reference)
            timing["checkpoint"] += time.perf_counter() - t0
        # A chain is judged on what its state carries. Its committed trace must
        # hold the same draws of its current epoch.
        for l in np.flatnonzero(busy):
            indices[lane_fit[l]].check(lane_chain[l], fields["restarts"][l], fields["draw_index"][l])
        # Every busy lane's summary row, from the blocks its chain carries, then every fit's quorum.
        t0 = time.perf_counter()
        rows = np.asarray(jax.device_get(executables.judge(states)))
        for l in np.flatnonzero(busy):
            summaries[lane_fit[l], lane_chain[l]] = rows[l]
        judged = time.perf_counter()
        verdicts = settle_quorums(executables, bundle, summaries, verdicts, settled)
        admitted = time.perf_counter()
        lane_verdicts = verdicts[lane_fit, lane_chain]
        states = executables.verdicts(states, jnp.asarray(lane_verdicts))
        timing["judge"] += judged - t0
        timing["admission"] += admitted - judged
        timing["device"] += time.perf_counter() - admitted
        # Release lanes whose chain ended or was left out while it ran, or whose
        # fit settled, with each chain's report.
        release = busy & ((fields["phase"] >= _ENDED) | (lane_verdicts[:, 0] == stopped) | settled[lane_fit])
        if np.any(release):
            names = _REPORT + tuple(n for n in _CENTRING_REPORT + _RISING_REPORT
                                    if n in bundle.module.QUANTITIES)
            report = {k: np.asarray(v) for k, v in jax.device_get(executables.read(states, names)).items()}
            for l in np.flatnonzero(release):
                f, c = lane_fit[l], lane_chain[l]
                done[f, c] = True
                reports[ids[f]][c].update(_chain_report(bundle.module, report, l, verdicts[f, c]))
            busy &= ~release
        if on_round is not None:
            on_round(rounds, settled, busy)
        states = assign(states)
        commit(states)
    # A chain's verdict can settle after its lane was released: report the final one.
    for f, fit_id in enumerate(ids):
        for c in range(C):
            if not started[f, c]:
                reports[fit_id][c].update(status="not_started")
            else:
                reports[fit_id][c].update(_verdict_report(bundle.module, verdicts[f, c]))
                if executables.sync_flag is not None:
                    reports[fit_id][c]["epochs_recorded"] = sorted(indices[f].chains[c])
    memory = run_round.memory_analysis()
    allocation = None if memory is None else dict(argument_bytes=memory.argument_size_in_bytes,
        output_bytes=memory.output_size_in_bytes, temporary_bytes=memory.temp_size_in_bytes,
        alias_bytes=memory.alias_size_in_bytes)
    # `lanes` counts the lanes that chains ran on, not the rows of the round.
    return dict(traces=traces, outcomes=reports, rounds=rounds, timing=timing, lanes=used,
                allocation=allocation, reused=reused, compilations=compilations,
                shared_inputs=shared_inputs(prepared[ids[0]], shared))


def _reference(v):
    return None if np.isnan(v) else float(v) if np.isfinite(v) else str(float(v))


def _verdict_report(module, verdict):
    return dict(status=module.STATUSES[int(verdict[0])], reference_step_size=_reference(verdict[1]),
                reference_log_mass=_reference(verdict[2]), reference_log_mass_se=_reference(verdict[3]))


# Reported when the method carries them: the warm-up's centring controls, how
# many centring updates it accepted and rejected and how many restarts its
# centring caused, and what the rising log-density gate did. A module exported
# before the warm-up had the centring part of the restart test and the rising
# gate has neither of the last two.
_CENTRING_REPORT = ("control", "centering_updates", "centering_rejections", "centering_restarts")
_RISING_REPORT = ("rising_restarts", "still_rising")


def _chain_report(module, report, lane, verdict):
    centring = {n: (report[n][lane].tolist() if n == "control" else int(report[n][lane]))
                for n in _CENTRING_REPORT if n in report}
    # A chain that returned draws whose log density still rose says so.
    rising = {n: (bool(report[n][lane]) if n == "still_rising" else int(report[n][lane]))
              for n in _RISING_REPORT if n in report}
    return dict(_verdict_report(module, verdict), **centring, **rising,
        phase=module.PHASES[int(report["phase"][lane]) - 1],
        windows=int(report["window_index"][lane]), retained_draws=int(report["draw_index"][lane]),
        restarts=int(report["restarts"][lane]), gate_restarts=int(report["gate_restarts"][lane]),
        warmup_divergences=int(report["warmup_divergences"][lane]),
        sampling_divergences=int(report["sampling_divergences"][lane]),
        transitions=int(report["transitions"][lane]), evaluations=int(report["evaluations"][lane]),
        step_size=float(report["step_size"][lane]), initial_step_size=float(report["initial_step"][lane]),
        warmup_depths=report["warmup_depths"][lane].tolist(),
        sampling_depths=report["sampling_depths"][lane].tolist())
