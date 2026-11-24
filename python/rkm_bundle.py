"""Public exported-model adapter for the shared fit runner."""
from dataclasses import dataclass
import json
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np

from rkm_state import centering_state, fixed_state, quorum_thresholds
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


class ExportBundle:
    """An RKM export plus explicit sampler settings; no inferred data leaves.

    ``kind`` is ``"centering"`` or ``"fixed_dense"``. The method must be
    emitted with streaming enabled (fixed_shared_method always streams).
    Export metadata supplies ``names``, ``start``, ``indices`` and ``dtype``.
    The public model ``prepare_data`` runs once for each fit on the host.
    """
    def __init__(self, directory, *, kind="centering", chains=4, draws=1000,
                 window_length=100, warmup=1000, max_windows=16, min_completed=None,
                 initial_control=0.0, variance_cond_target=2.0, target_acceptance=0.8,
                 max_tree_depth=10, thresholds=(10.0, 0.1, 25.0), rhat_threshold=1.02):
        if kind not in ("centering", "fixed_dense"):
            raise ValueError("unknown exported method kind")
        if chains < 1 or draws < 0 or window_length < 3 or warmup < 3 or max_windows < 1:
            raise ValueError("invalid fit settings")
        if not 0 < target_acceptance < 1 or max_tree_depth < 1:
            raise ValueError("invalid BlackJAX settings")
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "export.json").read_text())
        if self.metadata.get("kind", kind) != kind:
            raise ValueError("exported method kind differs from requested kind")
        self.coordinates = tuple(self.metadata["names"])
        if not self.coordinates or len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("coordinate names must be nonempty and unique")
        self.dtype = np.dtype(self.metadata.get("dtype", "float64"))
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("export dtype must be float32 or float64")
        if self.dtype == np.dtype("float64") and not jax.config.jax_enable_x64:
            raise ValueError("enable jax_enable_x64 before loading a float64 export")
        self.kind, self.chains = kind, chains
        self.settings = dict(rhat_threshold=_rhat_threshold(rhat_threshold), kind=kind, chains=chains, draws=draws, window_length=window_length,
            warmup=warmup, max_windows=max_windows, initial_control=initial_control,
            variance_cond_target=variance_cond_target, target_acceptance=target_acceptance,
            max_tree_depth=max_tree_depth)
        self.min_completed = chains if kind == "fixed_dense" else (
            max(1, chains - 1) if min_completed is None else min_completed)
        if not 1 <= self.min_completed <= chains:
            raise ValueError("invalid completion quorum")
        self.thresholds = np.asarray(quorum_thresholds(*thresholds), dtype=self.dtype)
        self.settings.update(min_completed=self.min_completed,
                             thresholds=[float(x) if np.isfinite(x) else str(float(x)) for x in self.thresholds])
        names = ["model.py", "method.py", "export.json"]
        if kind == "centering":
            names.append("centering.py")
        self.sources = {name: file_digest(self.directory / name) for name in names}
        self.model = load_module(self.directory / "model.py")
        self.module = load_module(self.directory / "method.py")
        self.maps = load_module(self.directory / "centering.py") if kind == "centering" else None
        if "trace_count" not in self.module.QUANTITIES:
            raise ValueError("re-export the method with bounded streaming enabled")
        # The runner's compiled executables for this bundle, by identity, prepared
        # shapes, batch length and segment length; reused within this process.
        self.executables = {}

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

    def bind(self, prepared):
        # BlackJAX initializes a JAX backend on import. Readers and CPU
        # report finalizers only need the bundle interface.
        from rkm_blackjax import make_adaptive_nuts

        def factory(control):
            def logdensity(position):
                if self.maps is None:
                    return self.model.log_density(position, **prepared)
                model_position, jacobian = self.maps.map(position, control)
                return self.model.log_density(model_position, **prepared) + jacobian
            return logdensity
        length = self.settings["warmup" if self.kind == "fixed_dense" else "window_length"]
        return self.module.bind(**make_adaptive_nuts(factory, window_length=length,
            target_acceptance_rate=self.settings["target_acceptance"],
            max_tree_depth=self.settings["max_tree_depth"],
            is_mass_matrix_diagonal=self.kind != "fixed_dense"))

    def initial_values(self, job, prepared=None):
        c, d = self.chains, len(self.coordinates)
        start = np.asarray(self.metadata["start"], dtype=self.dtype)
        if start.shape != (d,):
            raise ValueError("exported start must match the coordinate layout")
        indices = self.metadata.get("indices", []) if self.kind == "centering" else []
        initial = dict(model_position=np.broadcast_to(start, (c, d)).copy(),
            control=np.full((c, len(indices)), self.settings["initial_control"], dtype=self.dtype),
            step_size=np.ones(c, dtype=self.dtype),
            inverse_mass=np.broadcast_to(np.eye(d, dtype=self.dtype) if self.kind == "fixed_dense"
                                         else np.ones(d, dtype=self.dtype),
                                         (c, d, d) if self.kind == "fixed_dense" else (c, d)).copy())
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
        if np.any(initial["step_size"] <= 0) or np.any((initial["control"] < 0) | (initial["control"] > 1)):
            raise ValueError("invalid initial step size or centring control")
        metric = initial["inverse_mass"]
        if self.kind == "fixed_dense":
            if not np.allclose(metric, np.swapaxes(metric, -1, -2)):
                raise ValueError("initial dense metrics must be symmetric")
            np.linalg.cholesky(metric)
        elif np.any(metric <= 0):
            raise ValueError("initial diagonal metrics must be positive")
        return initial

    def template(self, prepared, segment_draws):
        method = self.bind(prepared)
        start = np.asarray(self.metadata["start"], dtype=self.dtype)
        if self.kind == "fixed_dense":
            return fixed_state(method, key=jax.random.key(0), sampling_key=jax.random.key(1),
                model_position=start, warmup=self.settings["warmup"], segment_draws=segment_draws,
                n_draws=self.settings["draws"])
        if segment_draws != self.settings["window_length"]:
            raise ValueError("centring segments must equal the method's window_length")
        indices = self.metadata["indices"]
        return centering_state(method, key=jax.random.key(0), model_position=start,
            control=np.full(len(indices), self.settings["initial_control"], dtype=self.dtype),
            indices=np.asarray(indices, dtype=np.int64), window_length=self.settings["window_length"],
            n_draws=self.settings["draws"], max_windows=self.settings["max_windows"],
            variance_cond_target=self.settings["variance_cond_target"])


class WarmupHMCBundle:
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
    controls, when the model has cells, stay at ``initial_control``.
    """
    kind = "warmuphmc"

    def __init__(self, directory, *, chains=4, min_completed=None, init="pathfinder",
                 initial_control=0.0, thresholds=(10.0, 0.1, 25.0), rhat_threshold=1.02):
        if chains < 1 or init not in ("pathfinder", "pathfinder_from_start", "start"):
            raise ValueError("invalid fit settings")
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "export.json").read_text())
        if self.metadata.get("kind") != self.kind:
            raise ValueError("the export is not a warmuphmc method")
        self.coordinates = tuple(self.metadata["names"])
        if not self.coordinates or len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("coordinate names must be nonempty and unique")
        self.dtype = np.dtype(self.metadata.get("dtype", "float64"))
        if self.dtype == np.dtype("float64") and not jax.config.jax_enable_x64:
            raise ValueError("enable jax_enable_x64 before loading a float64 export")
        self.chains = chains
        self.min_completed = max(1, chains - 1) if min_completed is None else min_completed
        if not 1 <= self.min_completed <= chains:
            raise ValueError("invalid completion quorum")
        self.thresholds = np.asarray(quorum_thresholds(*thresholds), dtype=self.dtype)
        self.spec = self.metadata["state_spec"]
        self.segment_length = int(self.metadata["segment_length"])
        if "segment_evaluations" not in self.metadata["settings"]:
            raise ValueError("the export does not record segment_evaluations; re-export it")
        self.segment_evaluations = int(self.metadata["settings"]["segment_evaluations"])
        self.n_cells = len(self.metadata.get("indices", []))
        self.settings = dict(rhat_threshold=_rhat_threshold(rhat_threshold), kind=self.kind, chains=chains, init=init, initial_control=initial_control,
            min_completed=self.min_completed, method=self.metadata["settings"],
            thresholds=[float(x) if np.isfinite(x) else str(float(x)) for x in self.thresholds])
        names = ["model.py", "method.py", "export.json"] + (["centering.py"] if self.n_cells else [])
        self.sources = {name: file_digest(self.directory / name) for name in names}
        self.model = load_module(self.directory / "model.py")
        self.module = load_module(self.directory / "method.py")
        self.maps = load_module(self.directory / "centering.py") if self.n_cells else None
        self.executables = {}
        self._starts = jax.jit(self._pathfinder_starts)

    @property
    def identity(self):
        return dict(sources=self.sources, coordinates=self.coordinates, frame="model",
                    dtype=self.dtype.str, settings=self.settings)

    def prepare(self, inputs):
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

    def _pathfinder_starts(self, prepared, keys, points, control):
        from rkm_warmuphmc import _pathfinder_start
        logdensity = self.logdensity(prepared)
        def one(key, point):
            return _pathfinder_start(key, lambda q: logdensity(q, control), len(self.coordinates),
                                     self.dtype, start=point)
        # One shared point (d,) and control give one deterministic L-BFGS path.
        # Per-chain points (chains, d) map that path too.
        axis = 0 if points is not None and points.ndim == 2 else None
        return jax.vmap(one, in_axes=(0, axis))(keys, points)

    def initial_values(self, job, prepared):
        from rkm_fits import fit_key
        c, d = self.chains, len(self.coordinates)
        control = np.full((c, self.n_cells), self.settings["initial_control"], dtype=self.dtype)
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
