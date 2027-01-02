"""Bind the station densities and scan the emitted BRM optimizer on its device.

The model's data, the fixed point and every index or coefficient table are
arguments of the compiled block, held on the device and passed at each call.
The compiled program depends on their shapes and on the model's structure, not
on their values, so one compilation serves every dataset of the same shapes.
"""
from functools import partial as _partial

import jax
import jax.numpy as jnp

from rkm_checks import collected, compiled
from rkm_jax import compiler_options


def by_name(module, *, mapped=None, **bindings):
    """A generated module's transition, taking its inputs and giving its results by name.

    A generated module takes its inputs in the order of the text it was built
    from (`INPUTS`) and returns its results in the order of `OUTPUTS`. Called by
    position, a changed order whose shapes still fit computes with the wrong
    values and raises nothing, so every generated module is called through
    here. `bindings` are the functions the module takes at `bind`.

    `mapped` gives, by name, the axis along which an input holds one value per
    call. The transition then runs for all of them together, and each result
    holds one value per call along its last axis.
    """
    bound = module.bind(**bindings)
    inputs, outputs, transition = tuple(bound.INPUTS), tuple(bound.OUTPUTS), bound.transition
    if mapped is not None:
        unknown = sorted(set(mapped) - set(inputs))
        if unknown:
            raise ValueError(f"the generated module has no input {unknown}; it takes {inputs}")
        transition = jax.vmap(transition, tuple(mapped.get(name) for name in inputs), out_axes=-1)

    def call(**given):
        if given.keys() != set(inputs):
            missing, unknown = sorted(set(inputs) - given.keys()), sorted(given.keys() - set(inputs))
            raise TypeError(f"the generated module takes {inputs}: not given {missing}, not an input {unknown}")
        return dict(zip(outputs, transition(*(given[name] for name in inputs))))
    return call


# The reader sites' state, in the order in which the host uploads and reads it.
SITE_STATE = ("precision", "pull", "seen", "precision_sum", "pull_sum")


def _compiled_block(block):
    """`block` under `jax.jit`. A runtime check of its modules that fails is raised after the call.

    The generated modules and the model's are emitted with
    `runtime_checks = :checkify`, so their checks are values that the program
    returns. A module emitted with `:raise` would call the host from the program.
    """
    return compiled(collected(block), static_argnames=("history", "polish"), compiler_options=compiler_options())


class Block:
    """A jitted block whose first argument is the model's bound device data."""
    def __init__(self, function, bound):
        self.function = function
        self.bound = bound

    def __call__(self, *args, **static):
        return self.function(self.bound, *args, **static)

    def lower(self, *args, **static):
        return Lowered(self.function.lower(self.bound, *args, **static), self.bound)


class Lowered:
    """A lowered block; its compiled executable takes the block's own arguments."""
    def __init__(self, lowered, bound):
        self.lowered = lowered
        self.bound = bound

    def as_text(self, *args, **kwargs):
        return self.lowered.as_text(*args, **kwargs)

    def compile(self):
        return _partial(self.lowered.compile(), self.bound)


def _port(outputs, path):
    for name in path:
        outputs = outputs[name]
    return outputs["return"] if isinstance(outputs, dict) else outputs


_CENTERING_TABLES = ("positions", "cells", "elements", "constant", "location", "family_index")


def _centering_values(spec):
    """The centring plan's numeric values; `spec` keeps its structure."""
    families = [{name: jnp.asarray(f[name]) for name in ("known", "cor") if f[name] is not None}
                for f in spec["families"]]
    instances = [{name: jnp.asarray(inst[name]) for name in _CENTERING_TABLES if name in inst}
                 for inst in spec["instances"]]
    return dict(families=families, instances=instances, scale_floor=jnp.asarray(spec["scale_floor"]),
                exact_scale=jnp.asarray(spec["exact_scale"]))


def _centering(model, prepared, base, globals_, spec, values, kernels):
    # Families describe shared constrained model values. A block's unit-local
    # positions and population location coefficients can vary between stations.
    # `spec` holds the plan's structure and `values` its numbers.
    paths = spec["paths"]
    families = list(zip(spec["families"], values["families"]))
    instances = list(zip(spec["instances"], values["instances"]))
    @jax.custom_jvp
    def control(x):
        return kernels.centering_control(x)

    @control.defjvp
    def control_tangent(primals, tangents):
        # The saved +/-infinite logits fix a cell at a boundary. Differentiate
        # the logistic by its value so an unselected exponential stays inert.
        (x,), (dx,) = primals, tangents
        c = control(x)
        return c, dx * c * (1 - c)
    controls = jax.vmap(control)

    def frame(g):
        out = model.constrain(base.at[globals_].set(g), **prepared)
        ports = [_port(out, path) for path in paths]
        factors = []
        for f, numbers in families:
            stratum = f["stratum"]

            def select(k):
                v = ports[k]
                return v if stratum is None else v[stratum]

            if f["scales"] is None:
                scale = jnp.atleast_1d(select(f["scale"]))
            else:
                scale = jnp.stack([numbers["known"][j] if k is None else select(k)
                                   for j, k in enumerate(f["scales"])])
            if f["spectral"]:
                # The soft floor of log(scale) is log(scale + exp(floor)).
                scale = jnp.where(scale > values["exact_scale"], scale, scale + values["scale_floor"])
            cor = numbers.get("cor")
            if f["L"] is not None:
                cor = ports[f["L"]]
                if stratum is not None:
                    cor = cor[:, :, stratum]
            factors.append(scale if cor is None else scale[:, None] * jnp.asarray(cor))
        return ports, factors

    def transform(g, unit, z, logits, *, inverse=False):
        ports, factors = frame(g)
        c = controls(jnp.where(jnp.isnan(logits), 0., logits) if inverse else logits)
        y, jacobian = z, 0.
        for inst, tables in instances:
            pos = tables["positions"][unit]
            cells = tables["cells"][unit]
            packed = 0. if "families" in inst else 1.
            if inverse:
                # Saved logits are indexed by position. NaN denotes a coordinate
                # that was already in the model's packed frame in the old window.
                x = jnp.where(jnp.isnan(logits[pos]), packed, c[pos])
            else:
                x = c[cells]

            def cell(position, control, location, log_scale):
                src, dst = (packed, control) if inverse else (control, packed)
                return kernels.center_cell(position, src, dst, location, log_scale)

            if "families" in inst:
                choices = [factors[k] for k in inst["families"]]
                factor = choices[0] if len(choices) == 1 else jnp.stack(choices)[tables["family_index"][unit]]
                loc = tables["constant"][unit] + tables["location"][unit] @ g
                if factor.ndim == 2:
                    # Each row reads the earlier packed coordinates of this block.
                    def row(j, carry):
                        prev, jac = carry
                        earlier = z[pos] if inverse else prev
                        mu = loc[j] + jnp.dot(jnp.tril(factor, -1)[j], earlier)
                        v, lj = cell(z[pos[j]], x[j], mu, jnp.log(factor[j, j]))
                        return prev.at[j].set(v), jac + lj
                    values, lj = jax.lax.fori_loop(0, len(pos), row, (jnp.zeros_like(x), 0.))
                else:
                    values, delta = jax.vmap(cell)(z[pos], x, loc, jnp.log(factor))
                    lj = jnp.sum(delta)
            else:
                ix = tables["elements"][unit]

                def at_elements(port):
                    # A mean or scale that is one number is shared by every
                    # element, so it is read at index 0. An element's index is
                    # out of range there: JAX clamps such a read and drops its
                    # derivative in reverse mode.
                    return jnp.atleast_1d(port)[ix if jnp.ndim(port) else jnp.zeros_like(ix)]

                loc, scale = at_elements(ports[inst["mean"]]), at_elements(ports[inst["scale"]])
                values, delta = jax.vmap(cell)(z[pos], x, loc, jnp.log(scale))
                lj = jnp.sum(delta)
            y = y.at[pos].set(values)
            jacobian += lj
        return y, jacobian
    return transform


def _carried_density(prior, kernels):
    """Use BRM's gradients in the old frame. JAX transports them through both frames."""
    coupling = prior["coupling"]

    def term(i, g, z):
        delta = z - prior["mean"][i]
        if coupling is not None:
            shift = kernels.carried_shift(coupling["weights"][i], g[coupling["columns"][i]],
                                          coupling["center"][i])
            delta = delta.at[coupling["rows"][i]].add(-shift)
        if "precision" in prior:
            return kernels.streaming_dense(delta, prior["precision"][i], prior["root"][i])
        scale, loading = prior["log_scale"][i], prior["loading"][i]
        return kernels.streaming_unit(delta, kernels.structured_precision(scale, loading, delta),
                                      -kernels.global_logdet(scale, loading) / 2)

    @jax.custom_jvp
    def density(i, g, z):
        return term(i, g, z)[0]

    @density.defjvp
    def tangent(primals, tangents):
        i, g, z = primals
        _, dg, dz = tangents
        value, gradient = term(i, g, z)
        change = jnp.vdot(gradient, dz)
        if coupling is not None:
            shared = kernels.carried_gradient(coupling["weights"][i], gradient[coupling["rows"][i]])
            change += jnp.vdot(shared, dg[coupling["columns"][i]])
        return value, change
    return density


def prepare(model, raw, owners):
    """The model's prepared data and station partition, placed on the device once."""
    prepared = model.prepare_data(*(raw[k] for k in model.DATA))
    partition = model.prepare_partition(prepared, owners)
    shared = partition.get("prepared") is prepared
    partition = jax.device_put(partition)
    return (partition["prepared"] if shared else jax.device_put(prepared)), partition


def _global_term(module, model, partition, base, gx, frozen):
    """Bind the model's joint-point density and slope or the frozen Gaussian tables."""
    if frozen is None:
        density = _partial(model.global_log_density, **partition)
        step = by_name(module, global_logdensity_slope=jax.value_and_grad(density))
        data = dict(base=base, entries=gx + 1)
    else:
        step = by_name(module)
        data = dict(mean=frozen["mean"], scale=frozen["s"], V=frozen["V"],
                    lower=frozen["lower"], logdet_cov=frozen["logdet_cov"])

    def evaluate(g):
        term = step(globals=g, **data)
        return term["value"], term["slope"]
    return evaluate


def _station_term(module, model, partition, prepared, paths, data):
    """One station's term and its slopes from the generated text (src/svi_station_terms.jl).

    `data` holds, by name, the tables of the bucket and the arrays that the
    module collects its cells in. `paths` say where the model's output holds
    the values that centering reads, in their order.
    """
    density = jax.value_and_grad(lambda joint, owner: model.unit_log_density(joint, owner, **partition))
    calls = dict(station_logdensity_slope=density)
    if paths is not None:
        def values(joint):
            out = model.constrain(joint, **prepared)
            return tuple(_port(out, path) for path in paths)

        def values_slope(joint, weights):
            weights = weights.values() if isinstance(weights, dict) else weights
            return jax.vjp(values, joint)[1](tuple(weights))[0]
        calls.update(model_values=values, model_values_slope=values_slope)
    step = by_name(module, **calls)

    def evaluate(g, z, label, logits):
        term = step(globals=g, point=z, station=label, logits=logits, **data)
        return term["value"], (term["point_slope"], term["global_slope"], term["logit_slope"])
    return evaluate


def bind(model, method, raw, owners, point, global_indices, unit_indices, metadata,
         coupling, kernels, structured=False, labels=None, partial=False, *, global_step, data=None,
         frozen=None, carried=None, coupling_step=None, newton=None, station_step=None,
         station_data=None):
    """The compiled block of one station bucket, as a `Block` over its device values.

    With `partial`, returns the block's builder and those values for `bind_buckets`.
    `global_step` is the generated global term shared by the buckets.
    `coupling_step` and `newton` are the generated modules of one station's coupling
    update (`station_coupling_step`) and of a batch's Newton copies (`newton_copies`).
    `station_step` is the generated term of one station, and `station_data` the
    tables it reads. Without it the block differentiates the hand-written term.
    """
    prepared, partition = prepare(model, raw, owners) if data is None else data
    bound = dict(partition=partition, frozen=frozen, carried=jax.device_put(carried),
                 base=jnp.asarray(point), gx=jnp.asarray(global_indices),
                 ux=jnp.asarray(unit_indices),
                 labels=jnp.arange(1, len(unit_indices) + 1) if labels is None else jnp.asarray(labels),
                 station_data=jax.device_put(station_data))
    if metadata is not None:
        bound.update(prepared=prepared, centering=_centering_values(metadata))
    if coupling is not None:
        bound.update(rows=jnp.asarray(coupling["rows"]), columns=jnp.asarray(coupling["columns"]),
                     trust=jnp.asarray(coupling["trust"]))

    def build(bound, field=None):
        return _build(model, method, bound, metadata, coupling, kernels, structured, partial, field,
                      global_step, coupling_step, newton, station_step)
    build.centering = lambda b: _centering(model, b["prepared"], b["base"], b["gx"],
                                            metadata, b["centering"], kernels)
    if partial:
        return build, bound

    def block(bound, carry, draws, settings, *, history, polish):
        return build(bound)[0](carry, draws, settings, history=history, polish=polish)
    return Block(_compiled_block(block), bound)


def _build(model, method, bound, metadata, coupling, kernels, structured, partial, field,
           global_step, coupling_step, newton, station_step):
    # Called while a block is traced: `bound` holds that block's arguments, so
    # the densities and updates below read the data as inputs.
    partition, base, gx, ux, labels = (bound[k] for k in ("partition", "base", "gx", "ux", "labels"))
    units = ux.shape[0]
    if metadata is not None:
        transform = _centering(model, bound["prepared"], base, gx, metadata, bound["centering"], kernels)
    if coupling is not None:
        rows, columns, trust = bound["rows"], bound["columns"], bound["trust"]

    global_vg = _global_term(global_step, model, partition, base, gx, bound["frozen"])
    carried = bound["carried"]
    if carried is not None:
        previous_density = _carried_density(carried, kernels)

    def unit_density(g, z, label, logits, mapped=None):
        i = label - 1
        y, jac = (z, 0.) if metadata is None else transform(g, i, z, logits)
        point = base.at[gx].set(g).at[ux[i]].set(y)
        if mapped is not None:
            point = apply_field_map(point, frame.sections, mapped)
        value = model.unit_log_density(point, labels[i], **partition) + jac
        if carried is not None:
            old = y
            if metadata is not None and carried["controls"] is not None:
                old, inverse_jac = transform(g, i, y, carried["controls"][i], inverse=True)
                value += inverse_jac
            value += previous_density(i, g, old)
        return value

    if station_step is None:
        per_draw = jax.value_and_grad(unit_density, argnums=(1, 0, 3))
    else:
        per_draw = _station_term(station_step, model, partition, bound.get("prepared"),
                                 None if metadata is None else metadata["paths"], bound["station_data"])
    # The baseline of the coupling update reads the term without any field term, which is noisy.
    plain_draw = per_draw

    sweep = field is not None and "sweep" in field
    if sweep:
        from rkm_svi_sweep import apply_field_map, shared_term, station
        frame, fk = field["sweep"], field["kernels"]
        base_global = global_vg

        def global_vg(g):
            value, gg = base_global(g)
            part, shared = shared_term(fk, frame, g)
            return value + part, gg + shared

        def likelihood(point, owner):
            return model.unit_log_density(point, owner, **partition)
        per_draw = station(fk, frame, labels, unit_density, likelihood)
    elif field is not None:
        from rkm_svi_fields import contribution
        frame, group, fk = field["packed"], field["group"], field["kernels"]
        base_global, base_draw = global_vg, per_draw

        def global_vg(g):
            value, gg = base_global(g)
            part, shared, _ = contribution(fk, frame, None, 0, 0, g, jnp.empty(0))
            return value + part, gg + shared

        # Packed field coordinates are unchanged by non-field centering.
        def per_draw(g, z, label, logits):
            value, (local, shared, control) = base_draw(g, z, label, logits)
            part, gg, gz = contribution(fk, frame, group, label - 1, labels[label - 1], g, z)
            return value + part, (local + gz, shared + gg, control)

    axes = (None, 1, None, None, None) if sweep else (None, 1, None, None)
    per_station = jax.vmap(per_draw, axes, out_axes=-1)

    def station_terms(g, points, batch, logits=None):
        if logits is None:
            logits = jnp.empty((0, batch.size))
        def station(inputs):
            z, label, x, j = inputs
            return per_station(g, z, label, x, j) if sweep else per_station(g, z, label, x)
        values, (local, shared, control), *neighbors = jax.lax.map(
            station, (jnp.moveaxis(points, -1, 0), batch, logits.T, jnp.arange(batch.size)))
        result = tuple(jnp.moveaxis(v, 0, -1) for v in (values, local, shared, control))
        if sweep and newton is not None:
            return (*result, neighbors[0].T)
        return result[:3] if metadata is None else result

    bindings = dict(global_term=global_vg, station_terms=station_terms)
    if newton is not None:
        # The generated copies take a station's terms unnested, and count slots
        # from one as every generated module does (design/svi-source.md, "Indices").
        def copy_terms(g, points, label, logits, *slot):
            value, (local, shared, _), *neighbors = per_station(g, points, label, logits, *(j - 1 for j in slot))
            return (value, local, shared, *neighbors)
        copies = by_name(newton, station_terms=copy_terms)

        def reoptimize(g, batch, mask, means, roots, values, local, shared, curvature,
                       positive, extra, logits=None, *neighbors):
            if logits is None:
                logits = jnp.empty((0, batch.size))
            result = copies(scores=shared, g=g, batch=batch, mask=mask, means=means, roots=roots, values=values,
                            gradients=local, curvatures=curvature, positive=positive, normals=extra, logits=logits,
                            **dict(zip(("neighbor_plus", "neighbor_minus"), neighbors)))
            return (result["scores"], result["trials"]) if sweep else result["scores"]
        bindings["reoptimize"] = reoptimize
    step = method.bind(**bindings).transition
    unit_ids = jnp.arange(1, units + 1)

    def baseline(g, means, batch, logits):
        def evaluate(slot):
            m, i, x = slot
            value, (gradient, _, _) = plain_draw(g, m, i, x)
            return kernels.coupling_baseline(value, gradient)
        return jax.lax.map(evaluate, (means.T, batch, logits.T)).T

    if coupling is not None:
        # One station's update, for the stations of a batch together: each
        # input named here holds one station along that axis. The generated
        # update takes the factor as one record.
        if coupling_step is None:
            raise ValueError("a coupled bucket needs the generated module of its coupling step (`coupling_step`)")
        update_loading = by_name(coupling_step, mapped=dict(loading=-1, noise=-1, updates=0, rows=0, gradient=-1,
                                                             zeta=0, factor=-1))
        factor_fields = ("log_scale", "low_rank") if structured else ("root", "precision")

    def block(carry, draws, settings, *, history, polish):
        def one(carry, row):
            state, center, coupled, averages, unit_opt = carry
            (batch, mask, weights, epsilon, eta, normals, rate, unit_rate, rank_step,
             structured_rate, structured_rank, coupling_rate, *extra_normals, count) = row
            whiten, positive, sd_bound, beta1, beta2, clip, unit_trust, mean_trust = settings
            indices = batch - 1
            dest = jnp.where(mask, indices, units)
            slots = tuple(x[..., indices] for x in center)
            means = state[7][:, indices]
            first_factor, second_factor = (x[..., indices] for x in state[8:10])
            narrow = ()
            if hasattr(kernels, "narrow_geometry"):
                # BRM's diagonal-plus-low-rank kernels hold only while this is
                # false for the factors this update reads.
                stepped = (jax.vmap(kernels.narrow_geometry, (-1, -1))(first_factor, second_factor) & mask
                           if structured else jnp.zeros(batch.shape, bool))
                narrow = (kernels.narrow_geometry(state[1], state[2]), stepped)
            local_slots = ()
            if structured:
                local_slots = (*(x[..., indices] for x in unit_opt[:3]), structured_rate, structured_rank)
            shift = ()
            if coupling is not None:
                unit_rows = rows[indices]
                zeta = jax.vmap(kernels.coupling_noise, (None, 0, None))(epsilon, columns[indices], eta)
                V, noise, updates = (x[..., indices] for x in coupled)
                delta = jax.vmap(kernels.coupled_mean, (None, -1, 0))(
                    jnp.zeros(unit_rows.shape[1]), V, zeta)
                shift = (jnp.zeros_like(means.T).at[jnp.arange(batch.size)[:, None], unit_rows].set(delta).T,)
                logits = slots[0] if slots else jnp.empty((0, batch.size))
                aux = 0.
                if coupling["baseline"]:
                    # Only the coupling's update reads the baseline, and that
                    # update changes nothing unless its rate is positive. BRM
                    # holds the rate at zero while a fit explores with
                    # `coupling_warmup`. The test stands outside the map over
                    # the batch's slots, so an iteration at rate zero takes no
                    # gradient for the baseline. Both sides have the shape and
                    # type of `means`: the baseline is, for each slot, the
                    # gradient with respect to that slot's column of `means`,
                    # or zeros in its place (`kernels.coupling_baseline`).
                    aux = jax.lax.cond(coupling_rate > 0,
                                       lambda: baseline(state[0], means, batch, logits),
                                       lambda: jnp.zeros_like(means))
            out = step(*state, batch, mask, weights, epsilon, eta, normals, unit_ids, rate, unit_rate,
                       whiten, rank_step, positive, sd_bound, beta1, beta2, clip, unit_trust,
                       mean_trust, *local_slots, *slots, *shift, *extra_normals)
            state, value = tuple(out[:12]), out[12]
            trials = jnp.zeros_like(batch)
            if sweep and extra_normals:
                trials = out[-3]
                out = (*out[:-3], *out[-2:])
            def scatter(old, new):
                return old.at[..., dest].set(new, mode="drop")
            pos = 13
            if structured:
                moment, variance, visits, clipped = out[pos:pos+4]
                unit_opt = tuple(map(scatter, unit_opt, (moment, variance, visits, unit_opt[3][indices] + clipped)))
                pos += 4
            if metadata is not None:
                center = tuple(map(scatter, center[:4], out[pos:pos+4])) + (center[-1],)
            if coupling is not None:
                factor = dict(zip(factor_fields, (first_factor, second_factor)))
                # `unit_rows` counts from zero and the generated update from one ("Indices").
                next_coupled = update_loading(loading=V, noise=noise, updates=updates, rows=unit_rows + 1,
                                              gradient=out[-3 if partial else -1] - aux, zeta=zeta, factor=factor,
                                              rate=coupling_rate, trust=trust)
                coupled = tuple(scatter(old, next_coupled[name])
                                for old, name in zip(coupled, ("loading", "noise", "updates")))
            if polish:
                avg_g, avg_mean, avg_factors, through, avg_V = averages
                prev = count - 1
                w = (prev - through[indices]) / jnp.maximum(1, prev)
                factors = ((first_factor, second_factor) if structured else
                           (jax.vmap(kernels.unit_covariance, -1, out_axes=-1)(second_factor),))
                def blend(old, values):
                    current = old[..., indices]
                    return scatter(old, kernels.weighted_average(current, values, w))
                avg_mean = blend(avg_mean, means)
                avg_factors = tuple(map(blend, avg_factors, factors))
                if coupling is not None:
                    avg_V = blend(avg_V, V)
                through = scatter(through, jnp.full_like(indices, prev))
                avg_g = tuple(kernels.running_average(a, x, count) for a, x in zip(avg_g, state[:3]))
                averages = (avg_g, avg_mean, avg_factors, through, avg_V)

            records = ()
            if history:
                means = state[7][:, indices]
                marginal = jax.vmap(jax.vmap(kernels.marginal_logsd), (-1, -1), out_axes=-1)
                if structured:
                    widths = marginal(state[8][:, indices], state[9][:, :, indices])
                else:
                    widths = jax.vmap(kernels.dense_logsd, in_axes=-1, out_axes=-1)(state[9][:, :, indices])
                global_widths = jax.vmap(kernels.marginal_logsd)(state[1], state[2])
                extra = ()
                if metadata is not None:
                    extra += (jax.vmap(jax.vmap(kernels.centering_control))(center[0][:, indices]),)
                if coupling is not None:
                    V = coupled[0][:,:,indices]
                    at = (unit_rows.T, jnp.arange(batch.size))
                    widths = widths.at[at].set(marginal(widths[at], V))
                    extra += (jnp.reshape(V, (-1,batch.size), order="F"),)
                records = (jnp.concatenate((state[0], global_widths)), jnp.concatenate((means, widths, *extra)))
            checked = (*(x[..., indices] for x in state[7:11]), *(x[..., indices] for x in unit_opt[:2]))
            if partial:
                checked += out[-2:]
            else:
                checked += (*state[:5], state[11], value)
            finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in checked]))
            if center:
                # Infinite logits are BRM's exact centred/noncentred boundaries.
                finite &= ~jnp.any(jnp.isnan(center[0][:, indices]))
                finite &= jnp.all(jnp.isfinite(center[1][:, indices]))
                finite &= jnp.all(jnp.isfinite(center[2][:, indices]))
            if coupled:
                finite &= jnp.all(jnp.isfinite(coupled[0][:, :, indices]))
                finite &= jnp.all(jnp.isfinite(coupled[1][:, indices]))
            result = (value, records, finite, narrow, *out[-2:]) if partial else (value, records, finite, narrow)
            if sweep:
                result += (trials,)
            return (state, center, coupled, averages, unit_opt), result
        if partial:
            def skipped(carry, row):
                state, center, coupled, _, _ = carry
                B, D = row[0].shape[0], state[0].shape[0]
                record = ()
                if history:
                    width = 2 * state[7].shape[0]
                    if center:
                        width += center[0].shape[0]
                    if coupled:
                        width += coupled[0].shape[0] * coupled[0].shape[1]
                    record = (jnp.zeros(2 * D), jnp.zeros((width, B)))
                narrow = ((jnp.array(False), jnp.zeros(B, bool))
                          if hasattr(kernels, "narrow_geometry") else ())
                result = (jnp.zeros(()), record, jnp.array(True), narrow, jnp.zeros(B), jnp.zeros((D, B)))
                return carry, result + ((jnp.zeros_like(row[0]),) if sweep else ())

            def selected(carry, row):
                return jax.lax.cond(jnp.any(row[1]), one, skipped, carry, row)
            return jax.lax.scan(selected, carry, draws)
        return jax.lax.scan(one, carry, draws)
    return block, global_vg


def bind_buckets(step, buckets, kernels, *, sites=None, visit=None, fields=None, field_kernels=None,
                 sweep=False, authored=True):
    """Scan shape-specialized unit updates, reducing their contributions in batch order.

    Each bucket is the builder and device values a partial `bind` returned.
    `visit` is the generated module of the reader sites' visit.
    """
    builders = [b[0] for b in buckets]
    bound = (tuple(b[1] for b in buckets), jax.device_put(sites), jax.device_put(fields))
    if sites is not None and visit is None:
        raise ValueError("a layout of reader sites needs the generated module of their visit (`visit`)")
    visit_sites = None if sites is None else by_name(visit)

    def block(bound, carry, draws, settings, *, history, polish):
        buckets, layout, fields = bound

        def one(carry, rows):
            states, entropy_sum, *site_state = carry
            if fields is not None:
                rows, field_inputs = rows
            if layout is not None:
                rows, site_inputs = rows
            global_old = states[0][0][:7]
            # Each bucket uses the original batch slots. Its other weights are zero.
            weights = sum(row[2] for row in rows)
            epsilon, eta = rows[0][3:5]
            rate, rank_step, count = rows[0][6], rows[0][8], rows[0][-1]
            whiten, _, sd_bound, beta1, beta2, clip, _, _ = settings
            field_valid = jnp.array(True)
            if fields is not None:
                draw = field_kernels.global_draw(*global_old[:3], epsilon, eta)
                if sweep:
                    import rkm_svi_sweep
                    transforms = [build.centering(b) for build, b in zip(builders, buckets)]
                    frame, field_valid, reader = rkm_svi_sweep.prepare(
                        field_kernels, fields, buckets, transforms, states, field_inputs, draw, epsilon, eta, authored)
                else:
                    from rkm_svi_fields import prepare
                    frame, field_valid, reader = prepare(field_kernels, fields, buckets, states,
                                                         field_inputs, draw, epsilon, eta)
            def field_for(i):
                if fields is None:
                    return None
                if not sweep:
                    return dict(packed=frame, group=i, kernels=field_kernels)
                # The bucket repeats its first real unit at masked slots.
                # Keep the visits aligned with that choice, even for padding.
                mask = rows[i][1]
                src = jnp.where(mask, jnp.arange(mask.size), jnp.argmax(mask))
                visits = jax.tree.map(lambda x: x[src], frame.visits)
                return dict(sweep=frame._replace(visits=visits), kernels=field_kernels)
            built = [build(values, field_for(i)) for i, (build, values) in enumerate(zip(builders, buckets))]
            methods = [b[0] for b in built]
            shared = step.bind(global_term=built[0][1]).transition
            visited = []
            values = []
            gradients = []
            delta_entropy = []
            records = []
            valid = []
            narrow_units = []
            trials = []
            for method, state, row in zip(methods, states, rows):
                labels, mask = row[:2]
                carry_out, result = method(state, jax.tree.map(lambda x: x[None], row), settings,
                                           history=history, polish=polish)
                _, record, finite, narrow, value, gradient, *counts = result
                if sweep:
                    trials.append(jnp.where(mask, counts[0][0], 0))
                if narrow:
                    narrow_units.append(narrow[1][0])
                visited.append(carry_out)
                valid.append(finite[0])
                values.append(jnp.where(mask, value[0], 0.))
                gradients.append(jnp.where(mask[None, :], gradient[0], 0.))
                old_entropy = state[0][10][labels-1]
                new_entropy = carry_out[0][10][labels-1]
                delta_entropy.append(jnp.where(mask, new_entropy-old_entropy, 0.))
                if history:
                    records.append(jnp.where(mask[None, :], record[1][0], 0.))

            entropy_sum = entropy_sum + jnp.sum(sum(delta_entropy))
            gradient = sum(gradients)
            totals = ()
            if layout is not None:
                batch, site_step, site_scale = site_inputs
                mean, log_scale, loading = global_old[:3]
                # The station derivative includes each reader's centering transform.
                updated = visit_sites(offsets=layout["offsets"], coordinate=layout["coordinate"],
                                      position=layout["position"], batch=batch, mean=mean, log_scale=log_scale,
                                      draw=kernels.global_draw(mean, log_scale, loading, epsilon, eta),
                                      epsilon=epsilon, gradient=gradient, step=site_step, scale=site_scale,
                                      **dict(zip(SITE_STATE, site_state[0])))
                site_state = (tuple(updated[name] for name in SITE_STATE),)
                totals = (layout["slot"], updated["precision_sum"], updated["pull_sum"])
                # Ordinary sites add zero entropy. Only the global gradient changes.
            out = shared(*global_old, epsilon, eta, weights, sum(values), gradient,
                         entropy_sum, rate, whiten, rank_step, sd_bound, beta1, beta2, clip, *totals)
            globals_, elbo = tuple(out[:7]), out[7]
            if polish:
                avg_g = tuple(kernels.running_average(a, x, count)
                              for a, x in zip(states[0][3][0], globals_[:3]))
            combined = []
            for state, center, coupled, averages, opt in visited:
                if polish:
                    averages = (avg_g, *averages[1:])
                combined.append(((*globals_, *state[7:]), center, coupled, averages, opt))
            history_out = ()
            if history:
                width = max(r.shape[0] for r in records)
                units = sum(jnp.pad(r, ((0, width - r.shape[0]), (0, 0))) for r in records)
                widths = jax.vmap(kernels.marginal_logsd)(globals_[1], globals_[2])
                history_out = (jnp.concatenate((globals_[0], widths)), units)
            finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in (*globals_[:5], elbo)]))
            narrow = ()
            if hasattr(kernels, "narrow_geometry"):
                # A bucket with no visit reports nothing, so the shared global
                # factor is tested here, on the state every bucket read.
                narrow = (kernels.narrow_geometry(global_old[1], global_old[2]), tuple(narrow_units))
                if fields is not None:
                    narrow += (reader,)
            result = (elbo, history_out, field_valid & finite & jnp.all(jnp.stack(valid)), narrow)
            return (tuple(combined), entropy_sum, *site_state), result + ((sum(trials),) if sweep else ())
        return jax.lax.scan(one, carry, draws)

    return Block(_compiled_block(block), bound)
