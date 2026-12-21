"""Packed Vecchia conditionals for BRM's field_states=:units device plans."""
import jax
import jax.numpy as jnp


def _correlation(k, spatial, temporal, geometry):
    east, north, lag, active = (geometry[x] for x in ("east", "north", "lag", "active"))
    def covariance(i, j):
        # BRM takes one-based indices and supplies both length derivatives.
        return k.sweep_correlation(east, north, lag, active, i, j, spatial, temporal)

    ids = jnp.arange(1, active.size + 1)
    return jax.vmap(jax.vmap(covariance, (None, 0)), (0, None))(ids, ids)


def _pattern(k, spatial, temporal, geometry):
    """Solve one active geometry. Slot zero is the child."""
    cov, ds, dt = _correlation(k, spatial, temporal, geometry)
    if cov.shape[0] == 1:
        return jnp.zeros(0), jnp.array(1.), jnp.empty((0, 0)), ds, dt, jnp.array(True)
    b, variance, factor, pivot = k.field_system(cov[1:, 1:], cov[1:, 0])
    valid = (pivot == 1.) & (variance > 0.) & jnp.isfinite(variance)
    return b, jnp.where(valid, variance, 1.), factor, ds, dt, valid


def _lengths(k, pattern, numerator, bar):
    """Pull back one pattern's accumulated weight and variance derivatives."""
    b, variance, factor, ds, dt, _ = pattern
    if b.size == 0:
        return jnp.zeros(2)
    w = k.field_solve(factor, numerator)
    cross = jax.vmap(k.field_cross_bar, (0, None, None, 0))(w, variance, bar, b)
    def row(x, y):
        return jax.vmap(k.field_matrix_bar, (None, None, None, None, 0))(x, variance, bar, y, b)
    matrix = jax.vmap(row)(w, b)
    def contract(slope):
        return jnp.dot(cross, slope[0, 1:]) + jnp.sum(matrix * slope[1:, 1:])
    return jnp.stack((contract(ds), contract(dt)))


def _whiten(k, L, x, *, reverse=False):
    """Whiten the channels at each selected state, or pull back their scores."""
    result = []
    order = range(len(L) - 1, -1, -1) if reverse else range(len(L))
    for c in order:
        value = x[c]
        for j in (range(c + 1, len(L)) if reverse else range(c)):
            weight = L[j, c] if reverse else L[c, j]
            previous = result[len(L) - 1 - j] if reverse else result[j]
            value = jax.vmap(k.field_residual, (0, None, 0, None))(value, weight, previous, True)
        result.append(value / L[c, c])
    return jnp.stack(result[::-1] if reverse else result)


def piece(k, L, patterns, plan, x):
    """Return owned density, owned state scores, total state scores, length and channel scores.

    Each plan indexes its own compact states and distinct patterns. The
    extra terms read this unit as a parent and affect only its local score.
    """
    z = _whiten(k, L, x)
    channels = L.shape[0]
    state, owned, active, pattern = (plan[name] for name in ("state", "owned", "active", "pattern"))
    parent, mask = plan["parent"], plan["parent_mask"]
    weights, variance = patterns[:2]
    width = parent.shape[0]

    def term(s, parents, used, mine, present, p):
        b, F = weights[p], variance[p]
        def channel(values):
            def subtract(r, args):
                return k.field_residual(r, *args), None
            others = values[parents]
            r = jax.lax.scan(subtract, values[s], (b, others, used))[0] if width else values[s]
            square, score = k.field_score(r, F, present, mine)
            dx, db = jax.vmap(k.field_parent, (0, None, None, 0, 0, None))(b, score, r, others, used, mine)
            return square, -score, dx, db
        q, child, dx, db = jax.vmap(channel)(z)
        return jnp.sum(q), child, dx, jnp.sum(db, axis=0)

    q, child, dx, db = jax.vmap(term)(state, parent.T, mask.T, owned, active, pattern)
    def scores(selected):
        out = jnp.zeros_like(z).at[:, state].add((selected[:, None] * child).T)
        return out.at[:, parent.T].add(jnp.moveaxis(selected[:, None, None] * dx, 1, 0))

    # Group terms sharing a pattern before the solve, as in the Julia loop.
    def accumulate(a):
        return jnp.zeros((variance.size, *a.shape[1:]), dtype=a.dtype).at[pattern].add(a)
    counts = accumulate(owned.astype(jnp.int64)) * channels
    density, bar = jax.vmap(k.field_density)(accumulate(q), counts, variance)
    pull = jax.vmap(lambda p, v, w: _lengths(k, p, v, w))(patterns, accumulate(db), bar)
    n = jnp.sum(owned)
    value = jnp.sum(density) + k.field_normalizer(n, channels, jnp.sum(jnp.log(jnp.diag(L))))
    own = scores(owned)
    grad = _whiten(k, L, own, reverse=True)
    total = _whiten(k, L, own + scores(active & ~owned), reverse=True)

    def back(carry, pair):
        g, u = pair
        outer = jax.vmap(jax.vmap(k.field_channel_bar, (0, None, 0)), (0, 0, None))
        return outer(carry, g, u), None
    dL = jax.lax.scan(back, jnp.zeros_like(L), (grad.T, z.T))[0]
    dL = jnp.tril(dL) - jnp.diag(n / jnp.diag(L))
    return value, grad, total, jnp.sum(pull, axis=0), dL


def _length(k, g, h):
    p = h["place"]
    return k.field_length(h["known"], h["floor"], jnp.append(g, 0.)[p], p >= 0)


def _law(k, f, g, ids):
    spatial, dx = _length(k, g, f["spatial"])
    temporal, dy = _length(k, g, f["temporal"])
    L, jac = f["known"], None
    if L is None:
        def transform(v):
            factor = k.field_lkj(v, f["channels"])
            return factor.T.reshape(-1), factor
        jac, L = jax.jacfwd(transform, has_aux=True)(g[f["places"]])
    geometry = f["geometry"]
    n, m = geometry["active"].shape
    width = m - 1
    def solve(p):
        return _pattern(k, spatial, temporal, jax.tree.map(lambda a: a[p], geometry))
    def empty(_):
        return (jnp.zeros(width), jnp.array(1.), jnp.eye(width),
                jnp.zeros((m, m)), jnp.zeros((m, m)), jnp.array(True))
    solved = jax.lax.map(lambda p: jax.lax.cond(p < n, solve, empty, p), ids)
    valid = (jnp.all(solved[-1]) & jnp.isfinite(spatial) & (spatial > 0) &
             jnp.isfinite(temporal) & (temporal > 0))
    return (L, jac, jnp.stack((dx, dy)), ids, solved), valid


def _readers(k, buckets, states, inputs, epsilon, eta):
    # One offset per owner and a contiguous array of the selected draws.
    n = sum(b["labels"].shape[0] for b in buckets)
    offsets = jnp.zeros(n + 1, dtype=jnp.int64)
    values = []
    start = 0
    narrow_reader = jnp.int64(0)
    for bucket, carry, draw in zip(buckets, states, inputs):
        state, _, coupling = carry[:3]
        ids = draw["index"]
        if not ids.size:
            continue
        d = state[7].shape[0]
        def one(i, noise):
            mean = state[7][:, i]
            if coupling:
                rows = bucket["rows"][i]
                zeta = k.coupling_noise(epsilon, bucket["columns"][i], eta)
                mean = mean.at[rows].set(k.coupled_mean(mean[rows], coupling[0][..., i], zeta))
            if state[8].ndim == 2:
                rho, B = state[8][:, i], state[9][..., i]
                shift = k.structured_offset(rho, B, noise[:d], noise[d:])
                narrow = k.narrow_geometry(rho, B)
            else:
                shift = k.unit_offset(state[8][..., i], noise)
                narrow = jnp.array(False)
            return k.field_reader(mean, shift), narrow
        def slot(args):
            i, noise = args
            return jax.lax.cond(i >= 0, one, lambda *_: (jnp.zeros(d), jnp.array(False)), i, noise)
        drawn, narrow = jax.lax.map(slot, (ids, draw["noise"]))
        labels = jnp.where(ids >= 0, bucket["labels"][ids], n + 1)
        narrow_reader = jnp.maximum(narrow_reader, jnp.max(jnp.where(narrow, labels, 0)))
        offsets = offsets.at[labels].set(start + jnp.arange(ids.size) * d, mode="drop")
        values.append(drawn.reshape(-1))
        start += ids.size * d
    return (offsets, jnp.concatenate(values) if values else jnp.zeros(0)), narrow_reader


def prepare(k, fields, buckets, states, inputs, g, epsilon, eta):
    readers, narrow = _readers(k, buckets, states, inputs["readers"], epsilon, eta)
    valid = jnp.array(True)
    laws = []
    for field, ids in zip(fields, inputs["patterns"]):
        law, ok = _law(k, field, g, ids)
        valid &= ok
        laws.append(law)
    return (fields, laws, readers), valid, narrow


def contribution(k, frame, group, label, owner, g, z):
    """Gather only the states read by this owner, using the current design at its own slots."""
    fields, laws, (offsets, other) = frame
    value = jnp.zeros(())
    gg, gz = jnp.zeros_like(g), jnp.zeros_like(z)
    for field, law in zip(fields, laws):
        if group is None:
            plan = field["shared"]
        else:
            plans = field["owners"][group]
            plan = None if plans is None else jax.tree.map(lambda a: a[label], plans)
        if plan is None:
            continue
        L, jac, multiplier, ids, solved = law
        pos = jnp.searchsorted(ids, plan["patterns"])
        pats = jax.tree.map(lambda a: a[pos], solved)
        slots, owners = plan["slot"], plan["owner"]
        # Padded states repeat the first real state, including its owner.
        shared = owners == 0
        mine = (owners == owner) & (owner != 0)
        source = jnp.where(shared, 0, jnp.where(mine, g.size, g.size + z.size + offsets[owners]))
        x = jnp.concatenate((g, z, other))[slots + source]
        density, own, total, lengths, dL = piece(k, L, pats, plan, x)
        value += density
        gg = gg.at[jnp.where(shared & plan["state_mask"], slots, g.size)].add(own, mode="drop")
        gz = gz.at[jnp.where(mine & plan["state_mask"], slots, z.size)].add(total, mode="drop")
        places = jnp.stack((field["spatial"]["place"], field["temporal"]["place"]))
        gg = gg.at[jnp.where(places >= 0, places, g.size)].add(lengths * multiplier, mode="drop")
        if jac is not None:
            gg = gg.at[field["places"]].add(k.field_law_gradient(jac, dL))
    return value, gg, gz
