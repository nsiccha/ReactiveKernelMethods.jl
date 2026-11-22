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


def prepare(model, raw, owners):
    prepared = model.prepare_data(*(raw[k] for k in model.DATA))
    return prepared, model.prepare_partition(prepared, owners)


def bind(model, method, raw, owners, point, global_indices, unit_indices, metadata,
         coupling, kernels, structured=False, labels=None, partial=False, *, data=None):
    prepared, partition = prepare(model, raw, owners) if data is None else data
    base = jnp.asarray(point)
    gx = jnp.asarray(global_indices)
    ux = jnp.asarray(unit_indices)
    labels = jnp.arange(1, len(ux) + 1) if labels is None else jnp.asarray(labels)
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
        return model.unit_log_density(point, labels[i], **partition) + jac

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

    global_vg = jax.value_and_grad(global_density)
    step = method.bind(global_term=global_vg, station_terms=station_terms).transition
    unit_ids = jnp.arange(1, len(ux) + 1)

    baseline_vg = jax.value_and_grad(unit_density, 1)

    def baseline(g, means, batch, logits):
        def evaluate(slot):
            m, i, x = slot
            value, gradient = baseline_vg(g, m, i, x)
            return kernels.coupling_baseline(value, gradient)
        return jax.lax.map(evaluate, (means.T, batch, logits.T)).T

    def update_loading(V, old_noise, updates, grad, zeta, first_factor, second_factor, rows, rate):
        # BRM uses the factor from before the natural-gradient update.
        g = grad[rows]
        if structured:
            log_scale = first_factor[rows]
            loading = second_factor[rows]
            direction = kernels.structured_direction(log_scale, loading, g)
        else:
            root, precision = first_factor, second_factor
            if rows.size != precision.shape[0]:
                precision = precision[jnp.ix_(rows, rows)]
                root = jnp.linalg.cholesky(precision.T, symmetrize_input=False)
            direction = kernels.coupling_direction(root, g)
        if coupling["scaled"]:
            variance = (kernels.structured_variances(log_scale, loading) if structured
                        else kernels.coupling_variances(root))
            scale, noise, count = kernels.coupling_row_update(old_noise, updates, direction, variance)
            scaled = scale * direction
            metric = (kernels.structured_metric(log_scale, loading, scaled) if structured
                      else kernels.coupling_metric(precision, scaled))
            metric = jnp.where(jnp.all(scale == 1), jnp.vdot(g, direction), metric)
        else:
            scaled, metric, noise, count = direction, jnp.vdot(g, direction), old_noise, updates
        next_V = kernels.coupling_step(V, scaled, zeta, metric, rate, coupling["trust"])
        active = (rate > 0) & jnp.any(zeta != 0)
        return tuple(jnp.where(active, new, old)
                     for new, old in zip((next_V, noise, count), (V, old_noise, updates)))

    def block(carry, draws, settings, *, history, polish):
        def one(carry, row):
            state, center, coupled, averages, unit_opt = carry
            (batch, mask, weights, epsilon, eta, normals, rate, unit_rate, rank_step,
             structured_rate, structured_rank, coupling_rate, count) = row
            whiten, positive, sd_bound, beta1, beta2, clip, unit_trust, mean_trust = settings
            indices = batch - 1
            dest = jnp.where(mask, indices, len(ux))
            slots = tuple(x[..., indices] for x in center)
            means = state[7][:, indices]
            first_factor, second_factor = (x[..., indices] for x in state[8:10])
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
                aux = baseline(state[0], means, batch, logits) if coupling["baseline"] else 0.
            out = step(*state, batch, mask, weights, epsilon, eta, normals, unit_ids, rate, unit_rate,
                       whiten, rank_step, positive, sd_bound, beta1, beta2, clip, unit_trust,
                       mean_trust, *local_slots, *slots, *shift)
            state, value = tuple(out[:12]), out[12]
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
                update = jax.vmap(update_loading, (-1, -1, 0, -1, 0, -1, -1, 0, None), out_axes=-1)
                next_coupled = update(V, noise, updates, out[-3 if partial else -1] - aux, zeta, first_factor, second_factor,
                                      unit_rows, coupling_rate)
                coupled = tuple(map(scatter, coupled, next_coupled))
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
            result = (value, records, finite, *out[-2:]) if partial else (value, records, finite)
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
                return carry, (jnp.zeros(()), record, jnp.array(True), jnp.zeros(B), jnp.zeros((D, B)))

            def selected(carry, row):
                return jax.lax.cond(jnp.any(row[1]), one, skipped, carry, row)
            return jax.lax.scan(selected, carry, draws)
        return jax.lax.scan(one, carry, draws)
    if partial:
        return block, global_vg
    return jax.jit(block, static_argnames=("history", "polish"), compiler_options=compiler_options())


def bind_buckets(step, buckets, kernels):
    """Scan shape-specialized unit updates, reducing their contributions in batch order."""
    methods = [b[0] for b in buckets]
    shared = step.bind(global_term=buckets[0][1]).transition

    def block(carry, draws, settings, *, history, polish):
        def one(carry, rows):
            states, entropy_sum = carry
            global_old = states[0][0][:7]
            # Each bucket uses the original batch slots. Its other weights are zero.
            weights = sum(row[2] for row in rows)
            epsilon, eta = rows[0][3:5]
            rate, rank_step, count = rows[0][6], rows[0][8], rows[0][-1]
            whiten, _, sd_bound, beta1, beta2, clip, _, _ = settings
            visited = []
            values = []
            gradients = []
            delta_entropy = []
            records = []
            valid = []
            for method, state, row in zip(methods, states, rows):
                labels, mask = row[:2]
                carry_out, result = method(state, jax.tree.map(lambda x: x[None], row), settings,
                                           history=history, polish=polish)
                _, record, finite, value, gradient = result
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
            out = shared(*global_old, epsilon, eta, weights, sum(values), sum(gradients),
                         entropy_sum, rate, whiten, rank_step, sd_bound, beta1, beta2, clip)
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
            return (tuple(combined), entropy_sum), (elbo, history_out, finite & jnp.all(jnp.stack(valid)))
        return jax.lax.scan(one, carry, draws)

    return jax.jit(block, static_argnames=("history", "polish"), compiler_options=compiler_options())
