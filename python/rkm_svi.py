"""Bind the station densities and scan the emitted BRM optimizer on its device."""
import jax
import jax.numpy as jnp

from rkm_jax import compiler_options


def _port(outputs, path):
    for name in path:
        outputs = outputs[name]
    return outputs["return"] if isinstance(outputs, dict) else outputs


def _centering(model, prepared, base, globals_, spec, kernels):
    # Families describe shared constrained model values. A block's unit-local
    # positions and population location coefficients can vary between stations.
    paths = spec["paths"]
    families = spec["families"]
    instances = spec["instances"]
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
        for f in families:
            stratum = f["stratum"]

            def select(k):
                v = ports[k]
                return v if stratum is None else v[stratum]

            if f["scales"] is None:
                scale = jnp.atleast_1d(select(f["scale"]))
            else:
                scale = jnp.stack([known if k is None else select(k)
                                   for k, known in zip(f["scales"], f["known"])])
            if f["spectral"]:
                # The soft floor of log(scale) is log(scale + exp(floor)).
                scale = jnp.where(scale > spec["exact_scale"], scale, scale + spec["scale_floor"])
            cor = f["cor"]
            if f["L"] is not None:
                cor = ports[f["L"]]
                if stratum is not None:
                    cor = cor[:, :, stratum]
            factors.append(scale if cor is None else scale[:, None] * jnp.asarray(cor))
        return ports, factors

    def transform(g, unit, z, logits):
        ports, factors = frame(g)
        c = controls(logits)
        y, jacobian = z, 0.
        for inst in instances:
            pos = inst["positions"][unit]
            cells = inst["cells"][unit]
            x = c[cells]
            if "families" in inst:
                choices = [factors[k] for k in inst["families"]]
                factor = choices[0] if len(choices) == 1 else jnp.stack(choices)[inst["family_index"][unit]]
                loc = inst["constant"][unit] + inst["location"][unit] @ g
                if factor.ndim == 2:
                    # Each row reads the earlier packed coordinates of this block.
                    def row(j, carry):
                        prev, jac = carry
                        mu = loc[j] + jnp.dot(jnp.tril(factor, -1)[j], prev)
                        v, lj = kernels.center_cell(z[pos[j]], x[j], 0., mu, jnp.log(factor[j, j]))
                        return prev.at[j].set(v), jac + lj
                    values, lj = jax.lax.fori_loop(0, len(pos), row, (jnp.zeros_like(x), 0.))
                else:
                    values, delta = jax.vmap(kernels.center_cell, (0, 0, None, 0, 0))(
                        z[pos], x, 0., loc, jnp.log(factor))
                    lj = jnp.sum(delta)
            else:
                ix = inst["elements"][unit]
                loc = jnp.atleast_1d(ports[inst["mean"]])[ix]
                scale = jnp.atleast_1d(ports[inst["scale"]])[ix]
                values, delta = jax.vmap(kernels.center_cell, (0, 0, None, 0, 0))(
                    z[pos], x, 1., loc, jnp.log(scale))
                lj = jnp.sum(delta)
            y = y.at[pos].set(values)
            jacobian += lj
        return y, jacobian
    return transform


def bind(model, method, raw, partition, point, global_indices, unit_indices, metadata, coupling, kernels):
    prepared = model.prepare_data(*(raw[k] for k in model.DATA))
    partition = model.prepare_partition(prepared, partition)
    base = jnp.asarray(point)
    gx = jnp.asarray(global_indices)
    ux = jnp.asarray(unit_indices)
    if metadata is not None:
        for inst in metadata["instances"]:
            for name in ("positions", "cells", "elements", "constant", "location", "family_index"):
                if name in inst:
                    inst[name] = jnp.asarray(inst[name])
        transform = _centering(model, prepared, base, gx, metadata, kernels)

    if coupling is not None:
        rows = jnp.asarray(coupling["rows"])
        columns = jnp.asarray(coupling["columns"])
    def global_density(g):
        return model.global_log_density(base.at[gx].set(g), **partition)

    def unit_density(g, z, label, logits):
        i = label - 1
        y, jac = (z, 0.) if metadata is None else transform(g, i, z, logits)
        point = base.at[gx].set(g).at[ux[i]].set(y)
        return model.unit_log_density(point, label, **partition) + jac

    per_draw = jax.value_and_grad(unit_density, argnums=(1, 0, 3))
    per_station = jax.vmap(per_draw, (None, 1, None, None), out_axes=-1)

    def station_terms(g, points, batch, logits=None):
        if logits is None:
            logits = jnp.empty((0, batch.size))
        def station(inputs):
            z, label, x = inputs
            return per_station(g, z, label, x)
        values, (local, shared, control) = jax.lax.map(
            station, (jnp.moveaxis(points, -1, 0), batch, logits.T))
        result = tuple(jnp.moveaxis(v, 0, -1) for v in (values, local, shared, control))
        return result[:3] if metadata is None else result

    step = method.bind(global_term=jax.value_and_grad(global_density), station_terms=station_terms).transition
    unit_ids = jnp.arange(1, len(ux) + 1)

    baseline_vg = jax.value_and_grad(unit_density, 1)

    def baseline(g, means, batch, logits):
        def evaluate(slot):
            m, i, x = slot
            value, gradient = baseline_vg(g, m, i, x)
            return kernels.coupling_baseline(value, gradient)
        return jax.lax.map(evaluate, (means.T, batch, logits.T)).T

    def update_loading(V, old_noise, updates, grad, zeta, precision, root, rows, rate):
        # BRM uses the factor from before the natural-gradient update.
        if rows.size != precision.shape[0]:
            precision = precision[jnp.ix_(rows, rows)]
            root = jnp.linalg.cholesky(precision.T, symmetrize_input=False)
        g = grad[rows]
        direction = kernels.coupling_direction(root, g)
        if coupling["scaled"]:
            scale, noise, count = kernels.coupling_row_update(
                old_noise, updates, direction, kernels.coupling_variances(root))
            scaled = scale * direction
            metric = jnp.where(jnp.all(scale == 1), jnp.vdot(g, direction),
                               kernels.coupling_metric(precision, scaled))
        else:
            scaled, metric, noise, count = direction, jnp.vdot(g, direction), old_noise, updates
        next_V = kernels.coupling_step(V, scaled, zeta, metric, rate, coupling["trust"])
        active = (rate > 0) & jnp.any(zeta != 0)
        return tuple(jnp.where(active, new, old)
                     for new, old in zip((next_V, noise, count), (V, old_noise, updates)))

    def block(carry, draws, settings, *, history, polish):
        def one(carry, row):
            state, center, coupled, averages = carry
            batch, mask, weights, epsilon, eta, normals, rate, unit_rate, rank_step, coupling_rate, count = row
            whiten, positive, sd_bound, beta1, beta2, clip, unit_trust, mean_trust = settings
            indices = batch - 1
            dest = jnp.where(mask, indices, len(ux))
            slots = tuple(x[..., indices] for x in center)
            means = state[7][:, indices]
            precision = state[9][:, :, indices]
            roots = state[8][:, :, indices]
            shift = ()
            if coupling is not None:
                unit_rows = rows[indices]
                zeta = jax.vmap(kernels.coupling_noise, (None, 0, None))(epsilon, columns[indices], eta)
                V, noise, updates = (x[..., indices] for x in coupled)
                delta = jax.vmap(kernels.coupled_mean, (None, -1, 0))(
                    jnp.zeros(unit_rows.shape[1]), V, zeta)
                shift = (jnp.zeros_like(means.T).at[jnp.arange(batch.size)[:, None], unit_rows].set(delta).T,)
                logits = slots[0] if slots else jnp.empty((0, batch.size))
                aux = baseline(state[0], means, batch, logits) if coupling["baseline"] else 0.
            out = step(*state, batch, mask, weights, epsilon, eta, normals, unit_ids, rate, unit_rate,
                       whiten, rank_step, positive, sd_bound, beta1, beta2, clip, unit_trust,
                       mean_trust, *slots, *shift)
            state, value = tuple(out[:12]), out[12]
            def scatter(old, new):
                return old.at[..., dest].set(new, mode="drop")
            if metadata is not None:
                center = tuple(scatter(old, new) for old, new in zip(center[:4], out[13:17])) + (center[-1],)
            if coupling is not None:
                update = jax.vmap(update_loading, (-1, -1, 0, -1, 0, -1, -1, 0, None), out_axes=-1)
                next_coupled = update(V, noise, updates, out[-1] - aux, zeta, precision, roots,
                                      unit_rows, coupling_rate)
                coupled = tuple(map(scatter, coupled, next_coupled))
            if polish:
                avg_g, avg_mean, avg_cov, through, avg_V = averages
                prev = count - 1
                w = (prev - through[indices]) / jnp.maximum(1, prev)
                cov = jax.vmap(kernels.unit_covariance, -1, out_axes=-1)(precision)
                def blend(old, values):
                    current = old[..., indices]
                    return scatter(old, kernels.weighted_average(current, values, w))
                avg_mean, avg_cov = blend(avg_mean, means), blend(avg_cov, cov)
                if coupling is not None:
                    avg_V = blend(avg_V, V)
                through = scatter(through, jnp.full_like(indices, prev))
                avg_g = tuple(kernels.running_average(a, x, count) for a, x in zip(avg_g, state[:3]))
                averages = (avg_g, avg_mean, avg_cov, through, avg_V)

            records = ()
            if history:
                means = state[7][:, indices]
                widths = jax.vmap(kernels.dense_logsd, in_axes=-1, out_axes=-1)(state[9][:,:,indices])
                global_widths = jax.vmap(kernels.marginal_logsd)(state[1], state[2])
                extra = ()
                if metadata is not None:
                    extra += (jax.vmap(jax.vmap(kernels.centering_control))(center[0][:, indices]),)
                if coupling is not None:
                    V = coupled[0][:,:,indices]
                    at = (unit_rows.T, jnp.arange(batch.size))
                    marginal = jax.vmap(jax.vmap(kernels.marginal_logsd), (-1, -1), out_axes=-1)
                    widths = widths.at[at].set(marginal(widths[at], V))
                    extra += (jnp.reshape(V, (-1,batch.size), order="F"),)
                records = (jnp.concatenate((state[0], global_widths)), jnp.concatenate((means, widths, *extra)))
            checked = (*state[:5], state[7][:, indices], state[8][:, :, indices],
                       state[9][:, :, indices], state[10][indices], state[11], value)
            finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in checked]))
            if center:
                # Infinite logits are BRM's exact centred/noncentred boundaries.
                finite &= ~jnp.any(jnp.isnan(center[0][:, indices]))
                finite &= jnp.all(jnp.isfinite(center[1][:, indices]))
                finite &= jnp.all(jnp.isfinite(center[2][:, indices]))
            if coupled:
                finite &= jnp.all(jnp.isfinite(coupled[0][:, :, indices]))
                finite &= jnp.all(jnp.isfinite(coupled[1][:, indices]))
            return (state, center, coupled, averages), (value, records, finite)
        return jax.lax.scan(one, carry, draws)
    return jax.jit(block, static_argnames=("history", "polish"), compiler_options=compiler_options())
