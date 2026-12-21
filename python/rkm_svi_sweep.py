"""Learned Vecchia field centering for the BRM SVI device runner.

Each section addresses the compact union of field inputs for one batch.
Parent indices address rows in that union. Slots index an owner's factor,
positions index the joint point and cells index the owner's control logits.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rkm_svi_fields import _correlation, _length


class Sweep(NamedTuple):
    sections: list
    point: jax.Array
    visits: dict
    authored: bool


def _rows(k, f, plan, g):
    """Solve once per requested pattern and channel, with compact derivatives."""
    x = g[f["hyper"]]
    pattern = f["pattern"][plan["ids"]]
    n, width = plan["parent"].shape
    if f["values"] is not None:
        return f["values"][pattern], jnp.zeros((n, width + 1, 0)), jnp.array(True)
    s, ds = _length(k, x, f["spatial"])
    t, dt = _length(k, x, f["temporal"])
    directions = jnp.eye(x.size)
    def channel(u):
        return k.field_lkj(u[f["places"]], f["channels"])
    if f["known"] is None:
        L, push = jax.linearize(channel, x)
        dL = jax.vmap(push)(directions)
    else:
        L = f["known"]
        dL = jnp.zeros((x.size, *L.shape))
    zeros = jnp.zeros((width + 1, x.size))

    def solve(r):
        p = pattern[r]
        geo = jax.tree.map(lambda a: a[p], f["geometry"])
        K, Ks, Kt = _correlation(k, s, t, geo)

        def row(A, factor):
            b, v, _, pivot = k.field_system(A[1:, 1:], A[1:, 0])
            ok = (pivot == 1.) & (v > 0) & jnp.isfinite(v)
            return k.sweep_row(b, jnp.where(ok, v, 1.), f["count"][p], factor, f["c"][p]), ok
        values, valid = row(K, L)

        def slopes(full):
            # Use explicit length derivatives, including at coincident locations.
            def direction(u, d):
                u = jnp.append(u, 0.)
                dK = Ks * (ds * u[f["spatial"]["place"]]) + Kt * (dt * u[f["temporal"]["place"]])
                def selected(A, factor):
                    v = row(A, factor)[0]
                    return v if full else v[-1]
                return jax.jvp(selected, (K, L), (dK, d))[1]
            J = jax.vmap(direction)(directions, dL).T
            return J if full else zeros.at[-1].set(J)

        J = jax.lax.cond(plan["full"][r], lambda: slopes(True),
                         lambda: jax.lax.cond(plan["scale_only"][r], lambda: slopes(False), lambda: zeros))
        logsd, partials = k.sweep_logsd(values[-1], J[-1])
        return values.at[-1].set(logsd), J.at[-1].set(partials), valid

    def entry(r):
        used = plan["active"][r] & (plan["row"][r] == r)
        return jax.lax.cond(used, solve, lambda _: (jnp.zeros(width + 1), zeros, jnp.array(True)), r)
    values, J, valid = jax.lax.map(entry, jnp.arange(n))
    ok = jnp.all(valid) & (s > 0) & jnp.isfinite(s) & (t > 0) & jnp.isfinite(t)
    return values[plan["row"]], J[plan["row"]], ok


def _joint_point(k, buckets, transforms, states, inputs, g, epsilon, eta):
    """Apply ordinary centering to each reader once. Its field cells stay raw."""
    from rkm_svi_fields import _readers
    (offsets, draws), narrow = _readers(k, buckets, states, inputs, epsilon, eta)
    point = buckets[0]["base"].at[buckets[0]["gx"]].set(g)
    logits = []
    for b, transform, state, draw in zip(buckets, transforms, states, inputs):
        x = state[1][0]
        logits.append(x.T.reshape(-1))
        ids = draw["index"]
        d = b["ux"].shape[1]
        if not ids.size or not d:
            continue
        def read(i):
            raw = jax.lax.dynamic_slice_in_dim(draws, offsets[b["labels"][i]], d)
            return transform(g, i, raw, x[:, i])[0]
        ys = jax.lax.map(lambda i: jax.lax.cond(i >= 0, read, lambda _: jnp.zeros(d), i), ids)
        pos = jnp.where(ids[:, None] >= 0, b["ux"][ids], point.size)
        point = point.at[pos].set(ys, mode="drop")
    return point, jnp.append(jnp.concatenate(logits), 0.), narrow


def prepare(k, fields, buckets, transforms, states, inputs, g, epsilon, eta, authored):
    point, logits, narrow = _joint_point(k, buckets, transforms, states, inputs["readers"], g, epsilon, eta)
    valid = jnp.array(True)
    sections = []
    for f, plan in zip(fields, inputs["plans"]):
        values, J, ok = _rows(k, f, plan, g)
        valid &= ok
        ids = plan["ids"]
        control = f["control"][ids]
        c = jnp.where(control >= 0, jax.vmap(k.centering_control)(logits[control]), f["fixed"][ids])
        D, H, logD = jax.vmap(k.sweep_map)(c, values[:, -1])
        pos = f["position"][ids]
        raw = point[pos]
        retained = f["retained"]
        slopes = None
        if retained is not None:
            j = retained["index"][ids]
            saved = plan["raw"]
            if retained["columns"].shape[1]:
                cols, weights = retained["columns"][j], retained["weights"][j]
                def shift(w, x, center):
                    return k.carried_shift(w[None], x, center)[0]
                saved += jax.vmap(shift)(weights, g[cols], retained["center"][j])
                slopes = cols, weights, j >= 0
            raw = jnp.where(j >= 0, saved, raw)
        sections.append(dict(plan=plan, owner=f["owner"][ids], slot=f["slot"][ids], pos=pos,
                             cell=f["cell"][ids], raw=raw, c=c, D=D, H=H, logD=logD, slopes=slopes,
                             w=values[:, :-1], ell=values[:, -1], J=J, hyper=f["hyper"]))
    return Sweep(sections, point, inputs["visits"], authored), valid, narrow


def _map(k, a, focus, z):
    p, mask = a["plan"]["parent"], a["plan"]["mask"]
    raw = a["raw"]
    if z.size:
        raw = jnp.where(a["owner"] == focus, z[a["slot"]], raw)
    terms = jax.vmap(jax.vmap(k.sweep_location))(a["w"], a["D"][p], raw[p], mask)
    loc = jnp.sum(terms, axis=1)
    return jax.vmap(k.sweep_value)(a["D"], a["H"], raw, loc), (raw, loc)


def apply_field_map(point, sections, mapped):
    # Shared coordinates are already packed in g. Keep their direct gradient.
    for a, y in zip(sections, mapped):
        pos = jnp.where(a["plan"]["active"] & (a["owner"] > 0), a["pos"], point.size)
        point = point.at[pos].set(y, mode="drop")
    return point


def _prior(k, a, y, owner, share):
    p, mask = a["plan"]["parent"], a["plan"]["mask"]
    mine = a["plan"]["active"] & (a["owner"] == owner)
    parents = jnp.where(mask, y[p], 0.)
    mean = jnp.sum(a["w"] * parents, axis=1)
    v, score, scale = jax.vmap(k.sweep_prior)(y, mean, a["ell"], mine)
    gy = (-score).at[p].add(jnp.where(mask, a["w"] * score[:, None], 0.))
    dh = jnp.zeros(a["hyper"].shape)
    if share and dh.size:
        J = a["J"]
        dmean = jnp.sum(J[:, :-1] * parents[:, :, None], axis=1)
        back = jax.vmap(jax.vmap(k.sweep_prior_gradient, (None, 0, None, 0)))
        dh = jnp.sum(back(score, dmean, scale, J[:, -1]), axis=0)
    return jnp.sum(v), gy, dh


def _reverse(k, a, aux, gy, focus, share, authored, gg, gu, gc):
    """BRM's map pullback, restricted to local slots and (for the focal term) globals."""
    raw, loc = aux
    p, mask = a["plan"]["parent"], a["plan"]["mask"]
    c, D, H, ell = (a[x] for x in ("c", "D", "H", "ell"))
    mapped = (a["cell"] >= 0) | (a["slot"] < 0)
    mine = a["plan"]["active"] & (a["owner"] == focus) & (focus > 0)
    jac = (mine & authored & share).astype(gy.dtype)
    parent = jax.vmap(jax.vmap(k.sweep_parent, (None, None, 0, 0, 0, 0, 0)))
    x, xb, du, dc = parent(gy, H, a["w"], D[p], raw[p], ell[p], mask & mapped[:, None])
    local, logbar = jax.vmap(k.sweep_control)(gy, raw, loc, c, D, ell, jac)
    draw = (D * gy).at[p].add(du)
    if gu.size:
        gu = gu.at[jnp.where(mine, a["slot"], gu.size)].add(draw, mode="drop")
    if authored and gc.size:
        total = local.at[p].add(dc)
        gc = gc.at[jnp.where(mine & mapped, a["cell"], gc.size)].add(total * c * (1 - c), mode="drop")

    if share:
        shared = a["plan"]["active"] & (a["owner"] == 0) & (a["slot"] >= 0)
        gg = gg.at[jnp.where(shared, a["slot"], gg.size)].add(draw, mode="drop")
        if a["slopes"] is not None:
            cols, weights, saved = a["slopes"]
            slope = jax.vmap(jax.vmap(k.sweep_slope, (0, None, None)))
            gg = gg.at[cols].add(slope(weights, draw, saved & a["plan"]["active"]))
    if share and a["hyper"].size:
        # Map over hyperparameters, parents of a row and finally rows.
        J = a["J"]
        derivative = jax.vmap(k.sweep_hyper, (None, None, None, 0, None, None, 0, None))
        parents = jax.vmap(derivative, (None, None, 0, 0, 0, 0, 0, None))
        hyper = jax.vmap(parents, (0, 0, 0, 0, 0, 0, 0, None))
        delta = hyper(gy, H, x, J[:, :-1], xb, c[p], J[p, -1], True)
        bars = jnp.where(mapped, logbar, 0.)
        gg = gg.at[a["hyper"]].add(jnp.sum(delta, axis=(0, 1)) + bars @ J[:, -1])
    return gg, gu, gc


def shared_term(k, frame, g):
    sections, _, _, authored = frame
    value, gg = jnp.zeros(()), jnp.zeros_like(g)
    if authored:
        empty = jnp.empty(0)
        for a in sections:
            y, aux = _map(k, a, 0, empty)
            v, gy, dh = _prior(k, a, y, 0, True)
            value += v
            gg, _, _ = _reverse(k, a, aux, gy, 0, True, True, gg.at[a["hyper"]].add(dh), empty, empty)
    return value, gg


def station(k, frame, labels, unit_density, likelihood):
    """Focal terms supply the ELBO and shared score. Others affect only local steps."""
    sections, point, visits, authored = frame
    focal = jax.value_and_grad(unit_density, (1, 0, 3, 4))
    def other(mapped, owner):
        return likelihood(apply_field_map(point, sections, mapped), owner)
    external = jax.value_and_grad(other)

    def evaluate(g, z, label, logits, slot):
        focus = labels[label-1]
        mapped, aux = zip(*(_map(k, a, focus, z) for a in sections))
        value, (gu, gg, gc, gy) = focal(g, z, label, logits, mapped)
        neighbor = jnp.zeros(())
        for a, y, info, dy in zip(sections, mapped, aux, gy):
            if authored:
                v, prior, dh = _prior(k, a, y, focus, True)
                mine = a["plan"]["active"] & (a["owner"] == focus)
                value += v + jnp.sum(jnp.where(mine, a["logD"], 0.))
                gg = gg.at[a["hyper"]].add(dh)
                dy += prior
            gg, gu, gc = _reverse(k, a, info, dy, focus, True, authored, gg, gu, gc)

        def visit(state, term):
            o, w, active = term
            def add(state):
                neighbor, local, control = state
                v, gradients = jax.lax.cond(o > 0, lambda: external(mapped, o),
                    lambda: (jnp.zeros(()), tuple(jnp.zeros_like(y) for y in mapped)))
                for a, y, info, dy in zip(sections, mapped, aux, gradients):
                    if authored:
                        density, prior, _ = _prior(k, a, y, o, False)
                        v += density
                        dy += prior
                    _, local, control = _reverse(k, a, info, w * dy, focus, False, authored, gg, local, control)
                return neighbor + k.sweep_objective(v, w, False, active)[1], local, control
            return jax.lax.cond(active & (o != focus), add, lambda x: x, state), None

        terms = tuple(visits[name][slot] for name in ("owner", "weight", "active"))
        (neighbor, gu, gc), _ = jax.lax.scan(visit, (neighbor, gu, gc), terms)
        return value, (gu, gg, gc), neighbor
    return evaluate
