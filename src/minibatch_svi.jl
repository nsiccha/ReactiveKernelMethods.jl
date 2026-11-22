# BRM's station-minibatched SVI iteration (todo 04c5low, design/svi-device.md),
# composed from the RK kernels BRM shares as `problem.kernels`. RKM owns only
# the batch's gather, scatter and sums; every update equation is BRM's.
#
# Layout: the last axis indexes units (`unit_mean (d, N)`, `unit_root (d, d, N)`)
# or batch slots (`normals (d, d, B)`), so a slot is a column or a matrix slice
# and `MappedKernel` maps BRM's per-unit kernels over the batch.

# Gather and scatter by a one-hot matrix `onehot[n, k] = (index[k] == n) & mask[k]`:
# a column of a matrix product then holds one nonzero term, so a distinct
# index set gathers and scatters exactly, with no data-dependent indexing to
# emit. (Non-finite factors would spread through the products; an iteration
# with non-finite terms fails before it updates.)
@kernel _svi_onehot(index, mask, unit_ids) = begin
    result = Float64.((reshape(unit_ids, length(unit_ids), 1) .== reshape(index, 1, length(index))) .&
        reshape(mask, 1, length(mask)))
end
# Gathers read every slot, a padded one repeating a batch unit, so its terms stay
# finite at weight zero; only the scatter is masked.
@kernel _svi_index_onehot(index, unit_ids) = begin
    result = Float64.(reshape(unit_ids, length(unit_ids), 1) .== reshape(index, 1, length(index)))
end
@kernel _svi_gather_columns(a, onehot) = begin
    result = a * onehot
end
@kernel _svi_gather_slices(a, onehot) = begin
    d = size(a, 1)
    result = reshape(reshape(a, d * size(a, 2), size(a, 3)) * onehot, d, size(a, 2), size(onehot, 2))
end
@kernel _svi_gather_entries(a, onehot) = begin
    result = transpose(onehot) * a
end
# A slot whose `mask` is false (a padded work-sampling slot) leaves its unit
# unchanged: its one-hot column is zero.
@kernel _svi_scatter_columns(a, onehot, values) = begin
    untouched = 1 .- vec(sum(onehot; dims=2))
    result = a .* reshape(untouched, 1, length(untouched)) .+ values * transpose(onehot)
end
@kernel _svi_scatter_slices(a, onehot, values) = begin
    d = size(a, 1)
    untouched = 1 .- vec(sum(onehot; dims=2))
    flat = reshape(a, d * size(a, 2), size(a, 3)) .* reshape(untouched, 1, length(untouched)) .+
        reshape(values, d * size(values, 2), size(values, 3)) * transpose(onehot)
    result = reshape(flat, size(a))
end
@kernel _svi_scatter_entries(a, onehot, values) = begin
    untouched = 1 .- vec(sum(onehot; dims=2))
    result = a .* untouched .+ onehot * values
end

# One unit's terms on its orthogonal design, from the station terms at the d
# pairs z± (columns): the value and the coordinate gradient averaged over the 2d
# draws, the global gradient in the pair's convention (the sum over a pair) and
# the half gradient differences the curvature estimate whitens
# (`_brm_svi_unit_design_terms`).
@kernel _svi_design_terms(value_plus, value_minus, local_plus, local_minus, global_plus, global_minus) = begin
    d = length(value_plus)
    value = sum(value_plus .+ value_minus) / (2 * d)
    local_gradient = vec(sum(local_plus .+ local_minus; dims=2)) ./ (2 * d)
    global_gradient = vec(sum(global_plus .+ global_minus; dims=2)) ./ d
    half_difference = (local_plus .- local_minus) ./ 2
    result = (value, local_gradient, global_gradient, half_difference)
end

# The ELBO's gradient in the globals: the global term's plus each batch
# unit's `weight / 2` times its pair-convention gradient, and the batch's
# weighted value (`_brm_svi_iteration!`). Masked slots carry weight zero.
@kernel _svi_batch_globals(global_gradient, weights, unit_gradients) = begin
    result = global_gradient .+ unit_gradients * (weights ./ 2)
end
@kernel _svi_batch_value(global_value, weights, values) = begin
    result = global_value + sum(weights .* values)
end

@kernel _svi_global_vector(mean, log_scale, loading) = begin
    result = vcat(mean, log_scale, vec(loading))
end
@kernel _svi_split_globals(x, mean, loading) = begin
    D = length(mean)
    next_mean = x[1:D]
    next_log_scale = x[D+1:2*D]
    next_loading = reshape(x[2*D+1:end], size(loading))
    result = (next_mean, next_log_scale, next_loading)
end
@kernel _svi_scaled(scale, gradient) = begin
    result = scale .* gradient
end
@kernel _svi_take_step(x, scale, step) = begin
    result = x .+ scale .* step
end
# Adam's bias corrections for its next count and the clip's for its last one
# (`_brm_svi_step!`, `_brm_svi_clip`: no clip before the first step).
@kernel _svi_corrections(step_count, beta1, beta2) = begin
    next = step_count + 1
    result = (1 - beta1^next, 1 - beta2^next, 1 - beta2^step_count, next)
end
@kernel _svi_clip_count(clipped, step_count, gradient, bounded) = begin
    result = clipped + ifelse((step_count > 0) & any(gradient .!= bounded), 1, 0)
end
@kernel _svi_pick_clip(step_count, gradient, bounded) = begin
    result = ifelse.(step_count > 0, bounded, gradient)
end
@kernel _svi_same(x) = begin
    result = x
end
@kernel _svi_zero(x) = begin
    result = zero(x)
end
# The ELBO the trace records: the iteration's value, the units' entropy and
# half the global factor's log determinant (`_brm_svi_numerical_step!`).
@kernel _svi_entropy_sum(entropy_sum, old_entropy, new_entropy, mask) = begin
    result = entropy_sum + sum(ifelse.(mask, new_entropy .- old_entropy, 0.0))
end
@kernel _svi_trace_value(value, entropy_sum, logdet) = begin
    result = value + entropy_sum + logdet / 2
end
@kernel _svi_vec(x) = begin
    result = vec(x)
end
@kernel _svi_exp(x) = begin
    result = exp.(x)
end
# Exploration steps μ in absolute units, settling and polishing in units of
# exp(ρ) (`_brm_svi_exploration_global_step!`, `_brm_svi_polish_global_step!`).
@kernel _svi_mean_scale(whiten, log_scale) = begin
    result = ifelse.(whiten, exp.(log_scale), 1.0)
end

# A station's derivative in its centering logits, averaged over both signs
# and the columns of its orthogonal design.
@kernel _svi_center_gradient(plus, minus) = begin
    result = vec(sum(plus .+ minus; dims=2)) ./ (2 * size(plus, 2))
end
@kernel _svi_control_corrections(count, beta1, beta2) = begin
    next = count + 1
    result = (1 - beta1^next, 1 - beta2^next, next)
end
@kernel _svi_center_step(whiten, logits, moment, variance, count, x, m, v, t) = begin
    freeze = whiten | (length(logits) == 0)
    result = (ifelse.(freeze, logits, x), ifelse.(freeze, moment, m),
        ifelse.(freeze, variance, v), ifelse(freeze, count, t))
end
@kernel _svi_split_noise(noise, mean) = begin
    d = length(mean)
    result = (noise[1:d], noise[d+1:end])
end
@kernel _svi_column(x) = begin
    result = reshape(x, length(x), 1)
end
@kernel _svi_half(x) = begin
    result = x / 2
end

const MINIBATCH_SVI_STRUCTURED_INPUTS = (:unit_moment, :unit_variance, :unit_count, :structured_rate, :structured_rank)
const MINIBATCH_SVI_STRUCTURED_OUTPUTS = (:next_unit_moment, :next_unit_variance, :next_unit_count, :unit_did_clip)
const MINIBATCH_SVI_CENTER_INPUTS = (:batch_logits, :center_moment, :center_variance, :center_count, :center_rate)
const MINIBATCH_SVI_CENTER_OUTPUTS = (:next_logits, :next_center_moment, :next_center_variance, :next_center_count)
const MINIBATCH_SVI_STATE = (:mean, :log_scale, :loading, :moment, :variance, :step_count,
    :clipped, :unit_mean, :unit_root, :unit_precision, :unit_entropy, :entropy_sum)
const MINIBATCH_SVI_DRAWS = (:batch, :mask, :weights, :epsilon, :eta, :normals)
const MINIBATCH_SVI_CONTROLS = (:unit_ids, :rate, :unit_rate, :whiten, :rank_step, :positive, :sd_bound,
    :beta1, :beta2, :clip_multiplier, :unit_trust, :mean_trust)

"""
    minibatch_svi_method(kernels; global_term, station_terms, globals, rank, unit_dimension,
        units, batch_size, orthogonal=true, structured=false, centered=false, coupled=false)

One iteration of BRM's station-minibatched SVI with dense or diagonal-plus-low-rank units, composed from BRM's shared RK kernels
(`problem.kernels`), as a `ResolvedMethod` whose positional `transition` takes
`MINIBATCH_SVI_STATE`, then `MINIBATCH_SVI_DRAWS`, then `MINIBATCH_SVI_CONTROLS` in the default configuration. It
returns the next state followed by the iteration's ELBO trace value.
`built.inputs` and `built.outputs` give the complete positional interface for the selected options.

The draws are one row of BRM's `problem.iteration_draws`: `batch` (B unit
indices, padded slots repeating a batch unit), `mask` (false for a padded
slot, whose weight is 0), `weights`, `epsilon` (`globals`), `eta` (`rank`) and
`normals (d, d, B)`, the raw normal matrices `unit_design` turns into designs.
With `orthogonal=false`, each pair uses one normal vector and `normals` has
shape `(d, 1, B)`. The controls include `unit_ids = collect(1:units)`, the
step sizes from BRM's `problem.iteration_controls`, and the fit's trust bounds.

`global_term(g) -> (value, gradient)` is the shared term at the global draw.
`station_terms(g, points, batch) -> (values (d, B), local (d, d, B), global
(D, d, B))` evaluates every unit's term at the d design points (columns of
`points (d, d, B)`) of its slot: the value, the gradient in the unit's
coordinates and in the globals. Both are black boxes with a native callable;
the JAX module takes them through `bind`. With `centered=true`, station terms
also take the selected logits and return the gradient in those logits at each
design point. The method updates their Adam state for the selected stations.
With `structured=true`, each unit uses one antithetic pair. Supply the unit log
scales and loadings in the two factor slots, unit noise of shape `(d+r, B)`,
and the selected units' Adam moments and counts followed by their step and
rank rates. The extra outputs carry their next moments, counts and clip flags.
With `coupled=true`, the method takes a shift of each selected station's
conditional mean and returns the local gradient used for its coupling step.
"""
function minibatch_svi_method(kernels; global_term::BlackBoxKernel, station_terms::BlackBoxKernel,
        globals::Integer, rank::Integer, unit_dimension::Integer, units::Integer, batch_size::Integer,
        centered::Bool=false, coupled::Bool=false, orthogonal::Bool=true, structured::Bool=false)
    D, r, d, N, B = globals, rank, unit_dimension, units, batch_size
    T, V, M, A, I, VI, VB = Float64, Vector{Float64}, Matrix{Float64}, Array{Float64,3}, Int, Vector{Int}, Vector{Bool}
    k(spec, have; want=:result, types...) = PureKernel(spec; have, want, types=(; types...))
    mapped(kernel, flags...) = MappedKernel(kernel; mapped=flags)
    rk(spec, have; types...) = k(spec, have; types...)
    K = kernels
    steps = Any[]
    names = Symbol[]
    step!(outputs, kernel, inputs) = (push!(steps, Transition(outputs, kernel, inputs)); append!(names, outputs))

    step!((:g,), k(K.global_draw, (:mean, :log_scale, :loading, :epsilon, :eta);
        mean=V, log_scale=V, loading=M, epsilon=V, eta=V), (:mean, :log_scale, :loading, :epsilon, :eta))
    step!((:global_value, :global_gradient), global_term, (:g,))
    step!((:onehot,), rk(_svi_onehot, (:index, :mask, :unit_ids); index=VI, mask=VB, unit_ids=VI), (:batch, :mask, :unit_ids))
    step!((:reader,), rk(_svi_index_onehot, (:index, :unit_ids); index=VI, unit_ids=VI), (:batch, :unit_ids))
    step!((:batch_mean,), rk(_svi_gather_columns, (:a, :onehot); a=M, onehot=M), (:unit_mean, :reader))
    if structured
        step!((:batch_log_scale,), rk(_svi_gather_columns, (:a, :onehot); a=M, onehot=M), (:unit_log_scale, :reader))
        step!((:batch_loading,), rk(_svi_gather_slices, (:a, :onehot); a=A, onehot=M), (:unit_loading, :reader))
        step!((:local_epsilon, :local_eta), mapped(k(_svi_split_noise, (:noise, :mean); noise=V, mean=V),
            true, true), (:normals, :batch_mean))
        step!((:local_offset,), mapped(k(K.structured_offset, (:log_scale, :loading, :epsilon, :eta);
            log_scale=V, loading=M, epsilon=V, eta=V), true, true, true, true),
            (:batch_log_scale, :batch_loading, :local_epsilon, :local_eta))
        step!((:offsets,), mapped(k(_svi_column, (:x,); x=V), true), (:local_offset,))
    elseif d == 0
        step!((:offsets,), k(_svi_same, (:x,); x=A), (:normals,))
    else
        step!((:batch_root,), rk(_svi_gather_slices, (:a, :onehot); a=A, onehot=M), (:unit_root, :reader))
        design = :normals
        if orthogonal
            step!((:design,), mapped(k(K.unit_design, (:normals,); normals=M), true), (:normals,))
            design = :design
        end
        step!((:offsets,), mapped(k(K.unit_offset, (:root, :epsilon); root=M, epsilon=M), true, true),
            (:batch_root, design))
    end
    draw_mean = :batch_mean
    if coupled
        step!((:shifted_mean,), k(_svi_shifted_mean, (:mean, :shift); mean=M, shift=M), (:batch_mean, :shift))
        draw_mean = :shifted_mean
    end
    step!((:points_plus, :points_minus), mapped(k(K.antithetic_pair, (:mean, :offset); mean=V, offset=M), true, true),
        (draw_mean, :offsets))
    for (points, outputs, control) in (
            (:points_plus, (:values_plus, :local_plus, :global_plus), :control_plus),
            (:points_minus, (:values_minus, :local_minus, :global_minus), :control_minus))
        inputs = (:g, points, :batch)
        step!(centered ? (outputs..., control) : outputs, station_terms,
            centered ? (inputs..., :batch_logits) : inputs)
    end
    if centered
        step!((:center_gradient,), mapped(k(_svi_center_gradient, (:plus, :minus); plus=M, minus=M),
            true, true), (:control_plus, :control_minus))
        step!((:center_b1, :center_b2, :center_t),
            mapped(k(_svi_control_corrections, (:count, :beta1, :beta2); count=I, beta1=T, beta2=T),
                true, false, false), (:center_count, :beta1, :beta2))
        step!((:center_x, :center_m, :center_v), mapped(k(K.adam,
            (:x, :moment, :variance, :gradient, :beta1, :beta2, :correction1, :correction2, :rate);
            x=V, moment=V, variance=V, gradient=V, beta1=T, beta2=T, correction1=T, correction2=T, rate=T),
            true, true, true, true, false, false, true, true, true),
            (:batch_logits, :center_moment, :center_variance, :center_gradient, :beta1, :beta2,
            :center_b1, :center_b2, :center_rate))
        step!(MINIBATCH_SVI_CENTER_OUTPUTS, mapped(k(_svi_center_step,
            (:whiten, :logits, :moment, :variance, :count, :x, :m, :v, :t);
            whiten=Bool, logits=V, moment=V, variance=V, count=I, x=V, m=V, v=V, t=I),
            false, true, true, true, true, true, true, true, true),
            (:whiten, :batch_logits, :center_moment, :center_variance, :center_count,
                :center_x, :center_m, :center_v, :center_t))
    end
    step!((:unit_value, :unit_local, :unit_global, :half_difference),
        mapped(rk(_svi_design_terms, (:value_plus, :value_minus, :local_plus, :local_minus, :global_plus, :global_minus);
            value_plus=V, value_minus=V, local_plus=M, local_minus=M, global_plus=M, global_minus=M),
            true, true, true, true, true, true),
        (:values_plus, :values_minus, :local_plus, :local_minus, :global_plus, :global_minus))
    step!((:w,), rk(_svi_batch_globals, (:global_gradient, :weights, :unit_gradients);
        global_gradient=V, weights=V, unit_gradients=M), (:global_gradient, :weights, :unit_global))
    step!((:batch_value,), rk(_svi_batch_value, (:global_value, :weights, :values); global_value=T, weights=V, values=V),
        (:global_value, :weights, :unit_value))
    step!((:entropy_diagonal, :entropy_loading), k(K.global_entropy, (:log_scale, :loading); log_scale=V, loading=M),
        (:log_scale, :loading))
    step!((:scale,), rk(_svi_exp, (:x,); x=V), (:log_scale,))
    step!((:gradient,), k(K.global_gradient, (:w, :epsilon, :eta, :scale, :entropy_diagonal, :entropy_loading);
        w=V, epsilon=V, eta=V, scale=V, entropy_diagonal=V, entropy_loading=M),
        (:w, :epsilon, :eta, :scale, :entropy_diagonal, :entropy_loading))
    step!((:clip,), k(K.batch_clip, (:weights, :multiplier); weights=V, multiplier=T), (:weights, :clip_multiplier))
    step!((:mean_scale,), rk(_svi_mean_scale, (:whiten, :log_scale); whiten=Bool, log_scale=V), (:whiten, :log_scale))
    step!((:step_scale,), k(K.global_step_scale, (:log_scale, :loading, :mean_scale, :rank_step);
        log_scale=V, loading=M, mean_scale=V, rank_step=T), (:log_scale, :loading, :mean_scale, :rank_step))
    step!((:scaled_gradient,), rk(_svi_scaled, (:scale, :gradient); scale=V, gradient=V), (:step_scale, :gradient))
    step!((:correction1, :correction2, :previous_correction2, :next_count),
        rk(_svi_corrections, (:step_count, :beta1, :beta2); step_count=I, beta1=T, beta2=T),
        (:step_count, :beta1, :beta2))
    step!((:bounded,), k(K.clip_gradient, (:gradient, :variance, :correction, :clip);
        gradient=V, variance=V, correction=T, clip=T), (:scaled_gradient, :variance, :previous_correction2, :clip))
    step!((:next_clipped,), rk(_svi_clip_count, (:clipped, :step_count, :gradient, :bounded);
        clipped=I, step_count=I, gradient=V, bounded=V), (:clipped, :step_count, :scaled_gradient, :bounded))
    step!((:step_gradient,), rk(_svi_pick_clip, (:step_count, :gradient, :bounded); step_count=I, gradient=V, bounded=V),
        (:step_count, :scaled_gradient, :bounded))
    step!((:zero_step,), rk(_svi_zero, (:x,); x=V), (:step_gradient,))
    step!((:global_step, :next_moment, :next_variance), k(K.adam,
        (:x, :moment, :variance, :gradient, :beta1, :beta2, :correction1, :correction2, :rate);
        x=V, moment=V, variance=V, gradient=V, beta1=T, beta2=T, correction1=T, correction2=T, rate=T),
        (:zero_step, :moment, :variance, :step_gradient, :beta1, :beta2, :correction1, :correction2, :rate))
    step!((:global_x,), rk(_svi_global_vector, (:mean, :log_scale, :loading); mean=V, log_scale=V, loading=M),
        (:mean, :log_scale, :loading))
    step!((:next_x,), rk(_svi_take_step, (:x, :scale, :step); x=V, scale=V, step=V), (:global_x, :step_scale, :global_step))
    step!((:next_mean, :stepped_log_scale, :stepped_loading), rk(_svi_split_globals, (:x, :mean, :loading);
        x=V, mean=V, loading=M), (:next_x, :mean, :loading))
    step!((:next_log_scale, :next_loading), k(K.bound_sd, (:log_scale, :loading, :bound);
        log_scale=V, loading=M, bound=V), (:stepped_log_scale, :stepped_loading, :sd_bound))
    if structured
        step!((:difference,), mapped(k(_svi_vec, (:x,); x=M), true), (:half_difference,))
        step!((:local_gradient,), mapped(k(K.structured_gradient,
            (:log_scale, :loading, :mean_gradient, :difference, :epsilon, :eta);
            log_scale=V, loading=M, mean_gradient=V, difference=V, epsilon=V, eta=V),
            true, true, true, true, true, true),
            (:batch_log_scale, :batch_loading, :unit_local, :difference, :local_epsilon, :local_eta))
        step!((:local_x,), mapped(k(_svi_global_vector, (:mean, :log_scale, :loading);
            mean=V, log_scale=V, loading=M), true, true, true), (:batch_mean, :batch_log_scale, :batch_loading))
        step!((:proposed, MINIBATCH_SVI_STRUCTURED_OUTPUTS...), mapped(k(K.structured_adam,
            (:log_scale, :loading, :x, :gradient, :moment, :variance, :count, :beta1, :beta2, :rate, :rank_step, :clip);
            log_scale=V, loading=M, x=V, gradient=V, moment=V, variance=V, count=I, beta1=T, beta2=T, rate=T,
            rank_step=T, clip=T), true, true, true, true, true, true, true, false, false, false, false, false),
            (:batch_log_scale, :batch_loading, :local_x, :local_gradient, :unit_moment, :unit_variance,
             :unit_count, :beta1, :beta2, :structured_rate, :structured_rank, :clip_multiplier))
        step!((:next_local_x,), mapped(k(K.structured_trust, (:log_scale, :loading, :old, :proposed);
            log_scale=V, loading=M, old=V, proposed=V), true, true, true, true),
            (:batch_log_scale, :batch_loading, :local_x, :proposed))
        step!((:next_batch_mean, :next_batch_log_scale, :next_batch_loading), mapped(k(_svi_split_globals,
            (:x, :mean, :loading); x=V, mean=V, loading=M), true, true, true), (:next_local_x, :batch_mean, :batch_loading))
        step!((:next_unit_log_scale,), rk(_svi_scatter_columns, (:a, :onehot, :values); a=M, onehot=M, values=M),
            (:unit_log_scale, :onehot, :next_batch_log_scale))
        step!((:next_unit_loading,), rk(_svi_scatter_slices, (:a, :onehot, :values); a=A, onehot=M, values=A),
            (:unit_loading, :onehot, :next_batch_loading))
        step!((:unit_logdet,), mapped(k(K.global_logdet, (:log_scale, :loading); log_scale=V, loading=M),
            true, true), (:next_batch_log_scale, :next_batch_loading))
        step!((:new_entropy,), mapped(k(_svi_half, (:x,); x=T), true), (:unit_logdet,))
    elseif d == 0
        # A promoted unit's observation term still contributes to the globals.
        step!((:next_batch_mean,), k(_svi_same, (:x,); x=M), (:batch_mean,))
        step!((:next_unit_precision,), k(_svi_same, (:x,); x=A), (:unit_precision,))
        step!((:next_unit_root,), k(_svi_same, (:x,); x=A), (:unit_root,))
        step!((:new_entropy,), rk(_svi_gather_entries, (:a, :onehot); a=V, onehot=M), (:unit_entropy, :reader))
    else
        step!((:whitened,), mapped(k(K.whitened_difference, (:root, :difference); root=M, difference=M), true, true),
            (:batch_root, :half_difference))
        if orthogonal
            step!((:curvature,), mapped(k(K.design_curvature, (:whitened, :design); whitened=M, design=M), true, true),
                (:whitened, :design))
            step!((:gap, :radius), mapped(k(K.orthogonal_gap, (:curvature, :positive); curvature=M, positive=Bool), true, false),
                (:curvature, :positive))
            step!((:stack, :unit_step), mapped(k(K.orthogonal_stack, (:root, :gap, :radius, :rate, :trust);
                root=M, gap=M, radius=T, rate=T, trust=T), true, true, true, false, false),
                (:batch_root, :gap, :radius, :unit_rate, :unit_trust))
        else
            as_vectors = mapped(k(_svi_vec, (:x,); x=M), true)
            step!((:difference,), as_vectors, (:whitened,))
            step!((:pair_noise,), as_vectors, (:normals,))
            step!((:lambda, :axis), mapped(k(K.curvature_axis, (:w, :epsilon); w=V, epsilon=V), true, true),
                (:difference, :pair_noise))
            step!((:batch_precision,), rk(_svi_gather_slices, (:a, :onehot); a=A, onehot=M),
                (:unit_precision, :reader))
            step!((:stack, :unit_step), mapped(k(K.pair_stack, (:root, :precision, :lambda, :axis, :rate, :trust);
                root=M, precision=M, lambda=T, axis=V, rate=T, trust=T), true, true, true, true, false, false),
                (:batch_root, :batch_precision, :lambda, :axis, :unit_rate, :unit_trust))
        end
        step!((:next_batch_mean, :next_batch_precision, :next_batch_root), mapped(k(K.dense_update,
            (:mean, :old_root, :stack, :gradient, :rate, :trust); mean=V, old_root=M, stack=M, gradient=V, rate=T, trust=T),
            true, true, true, true, true, false), (:batch_mean, :batch_root, :stack, :unit_local, :unit_step, :mean_trust))
        step!((:next_unit_precision,), rk(_svi_scatter_slices, (:a, :onehot, :values); a=A, onehot=M, values=A),
            (:unit_precision, :onehot, :next_batch_precision))
        step!((:next_unit_root,), rk(_svi_scatter_slices, (:a, :onehot, :values); a=A, onehot=M, values=A),
            (:unit_root, :onehot, :next_batch_root))
        step!((:new_entropy,), mapped(k(K.unit_entropy, (:root,); root=M), true), (:next_batch_root,))
    end
    step!((:next_unit_mean,), rk(_svi_scatter_columns, (:a, :onehot, :values); a=M, onehot=M, values=M),
        (:unit_mean, :onehot, :next_batch_mean))
    step!((:old_entropy,), rk(_svi_gather_entries, (:a, :onehot); a=V, onehot=M), (:unit_entropy, :reader))
    step!((:next_entropy_sum,), rk(_svi_entropy_sum, (:entropy_sum, :old_entropy, :new_entropy, :mask);
        entropy_sum=T, old_entropy=V, new_entropy=V, mask=VB), (:entropy_sum, :old_entropy, :new_entropy, :mask))
    step!((:next_unit_entropy,), rk(_svi_scatter_entries, (:a, :onehot, :values); a=V, onehot=M, values=V),
        (:unit_entropy, :onehot, :new_entropy))
    step!((:logdet,), k(K.global_logdet, (:log_scale, :loading); log_scale=V, loading=M), (:next_log_scale, :next_loading))
    step!((:trace_value,), rk(_svi_trace_value, (:value, :entropy_sum, :logdet); value=T, entropy_sum=T, logdet=T),
        (:batch_value, :next_entropy_sum, :logdet))

    factors = structured ? (:unit_log_scale, :unit_loading) : (:unit_root, :unit_precision)
    state = (MINIBATCH_SVI_STATE[1:8]..., factors..., :unit_entropy, :entropy_sum)
    inputs = (state..., MINIBATCH_SVI_DRAWS..., MINIBATCH_SVI_CONTROLS...)
    structured && (inputs = (inputs..., MINIBATCH_SVI_STRUCTURED_INPUTS...))
    centered && (inputs = (inputs..., MINIBATCH_SVI_CENTER_INPUTS...))
    coupled && (inputs = (inputs..., :shift))
    graph = MethodGraph([Quantity(n) for n in unique((inputs..., names...))])
    method = MethodSpec(graph, Sequence(steps...))
    outputs = (:next_mean, :next_log_scale, :next_loading, :next_moment, :next_variance, :next_count,
        :next_clipped, :next_unit_mean, map(n -> Symbol(:next_, n), factors)..., :next_unit_entropy,
        :next_entropy_sum, :trace_value)
    structured && (outputs = (outputs..., MINIBATCH_SVI_STRUCTURED_OUTPUTS...))
    centered && (outputs = (outputs..., MINIBATCH_SVI_CENTER_OUTPUTS...))
    coupled && (outputs = (outputs..., :unit_local))
    locals = Tuple(n for n in unique(names) if n ∉ inputs)
    (; method, program=resolve_method(method; valid=inputs, outputs, locals), inputs, outputs,
       shapes=(; globals=D, rank=r, unit_dimension=d, units=N, batch_size=B))
end

@kernel _svi_shifted_mean(mean, shift) = begin
    result = mean .+ shift
end

@kernel _svi_center_cell(position, control, packed, location, log_scale) = begin
    log_jacobian = (packed - control) * log_scale
    value = packed * location + (position - control * location) * exp(log_jacobian)
    result = (value, log_jacobian)
end

# The same BRM primitives used for the checkpoint histories and the
# control-logit gradient through the target's change of coordinates.
function _svi_auxiliary_source(K; structured=false)
    T, V, M = Float64, Vector{Float64}, Matrix{Float64}
    specs = (
        center_cell=(_svi_center_cell, (; position=T, control=T, packed=T, location=T, log_scale=T)),
        centering_control=(K.centering_control, (; x=T)),
        marginal_logsd=(K.marginal_logsd, (; log_scale=T, loading_row=V)),
        dense_logsd=(K.dense_logsd, (; precision=M)),
        coupling_noise=(K.coupling_noise, (; epsilon=V, columns=Vector{Int}, eta=V)),
        coupled_mean=(K.coupled_mean, (; mean_rows=V, loading=M, noise=V)),
        coupling_baseline=(K.coupling_baseline, (; value=T, gradient=V)),
        coupling_direction=(K.coupling_direction, (; root=M, gradient=V)),
        coupling_variances=(K.coupling_variances, (; root=M)),
        coupling_row_update=(K.coupling_row_update, (; noise=V, updates=Int, direction=V, variance=V)),
        coupling_metric=(K.coupling_metric, (; precision=M, direction=V)),
        coupling_step=(K.coupling_step, (; loading=M, direction=V, noise=V, metric=T, rate=T, trust=T)),
        unit_covariance=(K.unit_covariance, (; precision=M)),
        running_average=(K.running_average, (; previous=V, current=V, count=Int)),
        weighted_average=(K.weighted_average, (; previous=V, current=V, weight=T)))
    if structured
        specs = merge(specs, (;
            structured_direction=(K.structured_direction, (; log_scale=V, loading=M, gradient=V)),
            structured_variances=(K.structured_variances, (; log_scale=V, loading=M)),
            structured_metric=(K.structured_metric, (; log_scale=V, loading=M, direction=V))))
    end
    if haskey(K, :narrow_geometry)
        # BRM 0.2.382 and later: the test for the regime its diagonal-plus-
        # low-rank kernels do not cover, for the global and structured factors.
        specs = merge(specs, (; narrow_geometry=(K.narrow_geometry, (; log_scale=V, loading=M))))
    end
    kernels = map(specs) do (spec, types)
        PureKernel(spec; have=keys(types), want=:result, types)
    end
    jax_kernels(kernels)
end

# The shared global update sees the original order and weights of all selected
# stations. The unit submethods emit one column per slot for this interface.
function _svi_global_method(built)
    inputs = (:mean, :log_scale, :loading, :moment, :variance, :step_count, :clipped,
        :epsilon, :eta, :weights, :unit_value, :unit_global, :next_entropy_sum,
        :rate, :whiten, :rank_step, :sd_bound, :beta1, :beta2, :clip_multiplier)
    outputs = (:next_mean, :next_log_scale, :next_loading, :next_moment, :next_variance,
        :next_count, :next_clipped, :trace_value)
    # Each intermediate in minibatch_svi_method has one writer. Walk back
    # from the requested outputs, stopping at the station contributions.
    required = Set(outputs)
    selected = Transition[]
    for node in Iterators.reverse(built.method.body.instructions)
        any(in(required), node.outputs) || continue
        push!(selected, node)
        setdiff!(required, node.outputs)
        union!(required, node.inputs)
        setdiff!(required, inputs)
    end
    isempty(required) || error("unbound SVI global quantities ", required)
    reverse!(selected)
    locals = Tuple(unique(n for node in selected for n in node.outputs))
    graph = MethodGraph([Quantity(n) for n in (inputs..., locals...)])
    method = MethodSpec(graph, Sequence(selected...))
    resolve_method(method; valid=inputs, outputs, locals)
end
