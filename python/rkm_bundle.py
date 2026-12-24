"""Public exported-model adapter for the shared fit runner."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np

from rkm_checks import Checks
from rkm_state import quorum_thresholds
from rkm_storage import file_digest, digest, canonical
from rkm_jax import load_module


def _rhat_threshold(value):
    if not np.isfinite(value) or value < 1:
        raise ValueError("rhat_threshold must be finite and at least 1")
    return float(value)


@dataclass(frozen=True)
class FitJob:
    fit_id: str
    inputs: dict
    seed: int
    initial: dict | None = None
    parent: dict | None = None


class _ExportedModel:
    """Shared host-side loading and data contract for exported model bundles."""

    def _read_export(self, directory, kinds, mismatch):
        """Read export.json: the method kind, coordinate names and precision."""
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "export.json").read_text())
        if self.metadata.get("kind") not in kinds:
            raise ValueError(mismatch)
        self.coordinates = tuple(self.metadata["names"])
        if not self.coordinates or len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("coordinate names must be nonempty and unique")
        self.dtype = np.dtype(self.metadata.get("dtype", "float64"))
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("export dtype must be float32 or float64")
        if self.dtype == np.dtype("float64") and not jax.config.jax_enable_x64:
            raise ValueError("enable jax_enable_x64 before loading a float64 export")

    def _load_sources(self, centering):
        names = ["model.py", "method.py", "export.json"]
        if centering:
            names.append("centering.py")
        self.sources = {name: file_digest(self.directory / name) for name in names}
        self.model = load_module(self.directory / "model.py")
        self.module = load_module(self.directory / "method.py")
        self.maps = load_module(self.directory / "centering.py") if centering else None
        # The method says how the bundle's programs report a failed runtime
        # check; every driver maps and compiles them through `checks`.
        self.checks = Checks.of(self.module, "method.py")
        if centering:
            self.checks.require(self.maps, "centering.py")

    @property
    def identity(self):
        return dict(sources=self.sources, coordinates=self.coordinates, frame="model",
                    dtype=self.dtype.str, settings=self.settings)

    def prepare(self, inputs):
        # Preserve integer/boolean metadata. The export owns preparation and
        # data names; no perturbation or private prepared-leaf discovery.
        prepared = self.model.prepare_data(**inputs)
        if hasattr(self.model, "dimension") and self.model.dimension(prepared) != len(self.coordinates):
            raise ValueError("prepared data changes the exported coordinate layout; export a new bundle")
        return jax.tree.map(lambda x: np.asarray(x, dtype=self.dtype) if np.asarray(x).dtype.kind == "f"
                            else np.asarray(x), prepared)

    def logdensity(self, prepared):
        """The sampler-frame log density at fixed controls."""
        def logdensity(position, control):
            if self.maps is None:
                return self.model.log_density(position, **prepared)
            model_position, jacobian = self.maps.map(position, control)
            return self.model.log_density(model_position, **prepared) + jacobian
        return logdensity

    def bind(self, prepared):
        logdensity = self.logdensity(prepared)
        def value_and_gradient(position, control):
            return jax.value_and_grad(logdensity)(position, control)
        return self.module.bind(value_and_gradient=value_and_gradient)


class ExportBundle(_ExportedModel):
    """Dense NUTS with per-chain window adaptation, then frozen shared tuning.

    Supply kind="fixed_dense". A round defaults to segment_draws evaluations,
    so even one-step trajectories fit in the streaming buffer.
    """
    def __init__(self, directory, *, kind=None, chains=4, draws=1000, warmup=1000,
                 target_acceptance=0.8, max_tree_depth=10, segment_evaluations=None,
                 rhat_threshold=1.02, **legacy):
        if kind == "centering":
            raise ValueError("fixed-window centering was retired. Re-export kind=:warmuphmc "
                             "with centering=:adapt and run a WarmupHMCBundle")
        if kind != "fixed_dense":
            raise ValueError(("choose" if kind is None else f"unknown exported method kind {kind!r}. Please choose")
                             + ' kind="fixed_dense" or export kind=:warmuphmc and run a WarmupHMCBundle')
        # These options never affected dense tuning or its all-chain policy.
        unknown = set(legacy) - {"window_length", "max_windows", "min_completed", "initial_control",
                                 "variance_cond_target", "thresholds"}
        if unknown:
            raise TypeError(f"unknown dense fit settings: {sorted(unknown)}")
        counts = (chains, draws, warmup, max_tree_depth, 1 if segment_evaluations is None else segment_evaluations)
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in counts):
            raise ValueError("fit counts must be integers")
        if chains < 1 or draws < 0 or warmup < 3 or counts[-1] < 1:
            raise ValueError("invalid fit settings")
        if not 0 < target_acceptance < 1 or not 1 <= max_tree_depth <= (62 if jax.config.jax_enable_x64 else 30):
            raise ValueError("invalid NUTS settings")
        # Exports written before the kind was recorded are dense.
        self._read_export(directory, (None, kind), "exported method kind differs from requested kind")
        chains, draws, warmup, max_tree_depth = map(int, counts[:4])
        target_acceptance = float(self.dtype.type(target_acceptance))
        if not 0 < target_acceptance < 1:
            raise ValueError("target_acceptance rounds to a boundary in the export precision")
        if segment_evaluations is not None:
            segment_evaluations = int(segment_evaluations)
        self.kind, self.chains, self.min_completed = kind, chains, chains
        self.segment_evaluations = segment_evaluations
        self.settings = dict(rhat_threshold=_rhat_threshold(rhat_threshold), kind=kind, chains=chains,
            draws=draws, warmup=warmup, target_acceptance=target_acceptance, min_completed=chains,
            max_tree_depth=max_tree_depth, segment_evaluations=segment_evaluations)
        self.thresholds = np.asarray(quorum_thresholds(), dtype=self.dtype)
        self._load_sources(False)
        if "state_spec" not in self.metadata or not hasattr(self.module, "SYNC_WHEN"):
            raise ValueError("re-export fixed_dense with evaluation rounds and shared tuning")
        self.executables = {}

    def initial_values(self, job, prepared=None):
        c, d = self.chains, len(self.coordinates)
        start = np.asarray(self.metadata["start"], dtype=self.dtype)
        if start.shape != (d,):
            raise ValueError("exported start must match the coordinate layout")
        initial = dict(model_position=np.broadcast_to(start, (c, d)).copy(),
            control=np.empty((c, 0), dtype=self.dtype), step_size=np.ones(c, dtype=self.dtype),
            inverse_mass=np.broadcast_to(np.eye(d, dtype=self.dtype), (c, d, d)).copy())
        if job.parent is not None and job.initial is None:
            raise ValueError("a warm-start parent requires explicit mapped initial values")
        if job.parent is not None:
            parent = job.parent
            required = {"identity", "coordinate_mapping", "source_coordinates", "source_frame", "target_frame"}
            if not required.issubset(parent) or not re.fullmatch(r"[0-9a-f]{64}", parent["identity"]):
                raise ValueError("warm starts require a parent identity and explicit coordinate/frame mapping")
            if parent["source_frame"] != "model" or parent["target_frame"] != "model":
                raise ValueError("initial positions must be mapped into the exported model frame")
            mapping = parent["coordinate_mapping"]
            if (not set(mapping).issubset(self.coordinates)
                    or not set(mapping.values()).issubset(parent["source_coordinates"])
                    or len(set(mapping.values())) != len(mapping)):
                raise ValueError("warm-start coordinate mapping is invalid or duplicates a source coordinate")
        if job.initial is not None:
            if set(job.initial) - set(initial):
                raise ValueError("initial values contain unsupported state; exact resume uses checkpoints")
            for name, value in job.initial.items():
                array = np.asarray(value, dtype=self.dtype)
                if array.shape != initial[name].shape:
                    raise ValueError(f"initial {name} has shape {array.shape}; expected {initial[name].shape}")
                initial[name] = array.copy()
        if any(not np.all(np.isfinite(a)) for a in initial.values()):
            raise ValueError("initial values must be finite")
        if np.any(initial["step_size"] <= 0):
            raise ValueError("invalid initial step size")
        metric = initial["inverse_mass"]
        if not np.allclose(metric, np.swapaxes(metric, -1, -2)):
            raise ValueError("initial dense metrics must be symmetric")
        np.linalg.cholesky(metric)
        return initial

    def template(self, prepared, segment_draws):
        from rkm_warmuphmc import warmuphmc_state
        d, depth = len(self.coordinates), self.settings["max_tree_depth"]
        # The export fixes the model dimension. Only depth and stream capacity
        # resize work arrays when the caller supplies run-time fit settings.
        # An export from before 0.1.91 calls the waiting runs `checkpoint_...`.
        waiting = ("pending_first", "pending_sum", "checkpoint_first", "checkpoint_sum")
        shapes = dict(dict.fromkeys(waiting, (depth, d)),
            warmup_depths=(depth + 1,), sampling_depths=(depth + 1,), draws=(d, segment_draws),
            log_densities=(segment_draws,), trace_divergent=(segment_draws,))
        spec = [dict(e, shape=shapes[e["name"]]) if e["name"] in shapes else e
                for e in self.metadata["state_spec"]]
        state = warmuphmc_state(self.module, spec, key=jax.random.key(0),
            position=np.zeros(d, self.dtype), inverse_mass=np.eye(d, dtype=self.dtype), dtype=self.dtype)
        settings = dict(segment_length=segment_draws, warmup=self.settings["warmup"],
            n_draws=self.settings["draws"], max_depth=depth,
            target_acceptance=jnp.asarray(self.settings["target_acceptance"], self.dtype))
        for name, value in settings.items():
            state = self.module.WRITERS[self.module.QUANTITIES.index(name)](state, jnp.asarray(value))
        return state


class WarmupHMCBundle(_ExportedModel):
    """An export of ``warmuphmc_method`` (``export_brm_method(...; kind=:warmuphmc)``).

    WarmupHMC's adaptive warm-up per chain with WarmupHMC's completion quorum,
    in rounds of the exported ``segment_evaluations`` gradient evaluations per
    lane; a round streams at most ``segment_length`` draws per chain.
    ``init="pathfinder"`` (WarmupHMC's default) starts each chain at a draw of
    Pathfinder from a ``Uniform(-2, 2)`` start, with the diagonal of its
    covariance as the first metric. ``init="pathfinder_from_start"`` runs
    Pathfinder from the exported start. In either mode a per-chain
    ``FitJob.initial["position"]`` gives Pathfinder its starting points.
    Supply both position and inverse_mass to use them directly, or choose
    ``init="start"`` for a direct start with a default unit metric. Centring
    controls default to those the export records: BRM's level-frame starts
    for walk states, and for cells without walk states the controls the method
    was exported with (zero unless the export set them). A scalar
    ``initial_control`` sets every c and starts each chain share at 1-c.
    Adaptive methods can then change both. The exported start is a point of
    the model: an export with centring cells has it mapped into the sampler's
    frame at the controls the chains start with, so the chains start at that
    point of the model whatever the controls. An export with cells and no
    walk states from before the controls were recorded has none: loaded
    without ``initial_control`` it starts as it did, at zero and at its start
    as given; with ``initial_control`` its start is mapped like any other.
    A ``FitJob.initial["position"]`` is in the sampler's frame and is taken
    as given.
    """
    kind = "warmuphmc"

    def __init__(self, directory, *, chains=4, min_completed=None, init="pathfinder",
                 initial_control=None, thresholds=(), rhat_threshold=1.02):
        if chains < 1 or init not in ("pathfinder", "pathfinder_from_start", "start"):
            raise ValueError("invalid fit settings")
        self._read_export(directory, (self.kind,), "the export is not a warmuphmc method")
        self.chains = chains
        self.min_completed = max(1, chains - 1) if min_completed is None else min_completed
        if not 1 <= self.min_completed <= chains:
            raise ValueError("invalid completion quorum")
        # The arguments of `quorum_thresholds`: by name in a dict, or in its order.
        self.thresholds = np.asarray(quorum_thresholds(**thresholds) if isinstance(thresholds, dict)
                                     else quorum_thresholds(*thresholds), dtype=self.dtype)
        self.spec = self.metadata["state_spec"]
        self.segment_length = int(self.metadata["segment_length"])
        if "segment_evaluations" not in self.metadata["settings"]:
            raise ValueError("the export does not record segment_evaluations; re-export it")
        self.segment_evaluations = int(self.metadata["settings"]["segment_evaluations"])
        self.n_cells = len(self.metadata.get("indices", []))
        states = self.metadata.get("n_states", 0)
        shares = states if self.metadata["settings"].get("centering") == "adapt" else 0
        # The exported start is mapped at the chains' controls where the export
        # records its controls or the caller sets one. An export with cells and
        # no walk states from before that record, loaded without a control,
        # keeps its start as given.
        self._maps_start = self.n_cells > 0 and (
            "initial_control" in self.metadata or states > 0 or initial_control is not None)
        if initial_control is None:
            initial_control = self.metadata.get("initial_control", 0.0)
        elif shares:
            initial_control = [initial_control] * self.n_cells + [1 - initial_control] * shares
        self.n_controls = self.n_cells + shares
        self.settings = dict(rhat_threshold=_rhat_threshold(rhat_threshold), kind=self.kind, chains=chains, init=init, initial_control=initial_control,
            min_completed=self.min_completed, method=self.metadata["settings"],
            thresholds=[float(x) if np.isfinite(x) else str(float(x)) for x in self.thresholds])
        self._load_sources(self.n_cells > 0)
        self.executables = {}
        self._starts = self.checks.compiled(self._pathfinder_starts)

    def _pathfinder_starts(self, prepared, keys, points, control):
        from rkm_warmuphmc import _pathfinder_start
        logdensity = self.logdensity(prepared)
        def one(key, point):
            return _pathfinder_start(key, lambda q: logdensity(q, control), len(self.coordinates),
                                     self.dtype, start=point)
        # One shared point (d,) and control give one deterministic L-BFGS path.
        # Per-chain points (chains, d) map that path too.
        axis = 0 if points is not None and points.ndim == 2 else None
        return self.checks.lanes(one, in_axes=(0, axis))(keys, points)

    def initial_values(self, job, prepared):
        from rkm_fits import fit_key
        c, d = self.chains, len(self.coordinates)
        control = np.full((c, self.n_controls), self.settings["initial_control"], dtype=self.dtype)
        given = {}
        for name, value in (job.initial or {}).items():
            if name not in ("position", "inverse_mass"):
                raise ValueError("initial values contain unsupported state; exact resume uses checkpoints")
            array = np.asarray(value, dtype=self.dtype)
            if array.shape != (c, d):
                raise ValueError(f"initial {name} has shape {array.shape}; expected {(c, d)}")
            given[name] = array.copy()

        mode = self.settings["init"]
        position = given.get("position")
        inverse_mass = given.get("inverse_mass")
        if inverse_mass is not None and not np.all(np.isfinite(inverse_mass) & (inverse_mass > 0)):
            raise ValueError("initial inverse masses must be finite and positive")
        if not np.all(np.isfinite(control)):
            raise ValueError("initial centring control must be finite")
        direct = mode == "start" or (position is not None and inverse_mass is not None)
        if position is None and mode in ("start", "pathfinder_from_start"):
            position = np.asarray(self.metadata["start"], dtype=self.dtype)
            if position.shape != (d,):
                raise ValueError("exported start must match the coordinate layout")
            if self._maps_start:
                position = np.asarray(self.maps.inverse(jnp.asarray(position), jnp.asarray(control[0])))

        if direct:
            if position.ndim == 1:
                position = np.broadcast_to(position, (c, d)).copy()
            if not np.all(np.isfinite(position)):
                raise ValueError("initial positions must be finite")
            if inverse_mass is None:
                inverse_mass = np.ones((c, d), dtype=self.dtype)
        else:
            keys = jnp.stack([fit_key(job.seed, job.fit_id, i, "initialization") for i in range(c)])
            position, metric, usable, valid = jax.device_get(
                self._starts(prepared, keys, position, control[0]))
            if not np.all(valid):
                raise ValueError("Pathfinder start has nonfinite position, density or gradient for chains "
                                 f"{np.flatnonzero(~valid) + 1}")
            if not np.all(usable):
                raise ValueError(f"Pathfinder found no finite start for chains {np.flatnonzero(~usable) + 1}")
            if inverse_mass is None:
                inverse_mass = metric
        return dict(position=position, inverse_mass=inverse_mass, control=control)

    def template(self, prepared, segment_draws):
        from rkm_warmuphmc import warmuphmc_state
        if segment_draws != self.segment_length:
            raise ValueError(f"segment_draws must equal the exported segment_length {self.segment_length}")
        d = len(self.coordinates)
        return warmuphmc_state(self.module, self.spec, key=jax.random.key(0),
            position=np.zeros(d, dtype=self.dtype), inverse_mass=np.ones(d, dtype=self.dtype),
            dtype=self.dtype)
