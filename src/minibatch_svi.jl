# BRM's station-minibatched SVI iteration (todo 04c5low, design/svi-device.md),
# composed from the RK kernels BRM shares as `problem.kernels`. RKM owns only
# the batch's gather, scatter and sums; every update equation is BRM's.
#
# Layout: the last axis indexes units (`unit_mean (d, N)`, `unit_root (d, d, N)`)
# or batch slots (`normals (d, d, B)`), so a slot is a column or a matrix slice
# and `MappedKernel` maps BRM's per-unit kernels over the batch.

# Gather each batch slot directly along the unit axis (`(d, N)`, `(d, d, N)`,
# `(N,)`). Padded slots repeat a valid batch unit so their evaluated terms stay
# finite at weight zero; only the scatter is masked, leaving padded slots'
# units untouched.
@kernel _svi_gather_columns(a, index) = begin
    result = a[:, index]
end
@kernel _svi_gather_slices(a, index) = begin
    result = a[:, :, index]
end
@kernel _svi_gather_entries(a, index) = begin
    result = a[index]
end

@traceable function _svi_scatter_columns_impl(a, index, mask, values)
    result = copy(a)
    for k in eachindex(index)
        u = index[k]
        m = mask[k]
        result[:, u] = ifelse.(m, values[:, k], result[:, u])
    end
    result
end
@traceable function _svi_scatter_slices_impl(a, index, mask, values)
    result = copy(a)
    for k in eachindex(index)
        u = index[k]
        m = mask[k]
        result[:, :, u] = ifelse.(m, values[:, :, k], result[:, :, u])
    end
    result
end
@traceable function _svi_scatter_entries_impl(a, index, mask, values)
    result = copy(a)
    for k in eachindex(index)
        u = index[k]
        result[u] = ifelse(mask[k], values[k], result[u])
    end
    result
end
_julia_scatters_last(::Union{typeof(_svi_scatter_columns_impl),typeof(_svi_scatter_slices_impl),
    typeof(_svi_scatter_entries_impl)}) = true

@kernel _svi_scatter_columns(a, index, mask, values) = begin
    result = _svi_scatter_columns_impl(a, index, mask, values)
end
@kernel _svi_scatter_slices(a, index, mask, values) = begin
    result = _svi_scatter_slices_impl(a, index, mask, values)
end
@kernel _svi_scatter_entries(a, index, mask, values) = begin
    result = _svi_scatter_entries_impl(a, index, mask, values)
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
# For a sparse global, retain only the global term here. Its reader sites
# enter *after* the reparameterized draw and entropy gradients, before Adam.
@kernel _svi_site_inputs(global_gradient, combined, slot, precision_sum, pull_sum) = begin
    sparse = slot .> 0
    index = max.(slot, 1)
    result = (ifelse.(sparse, global_gradient, combined),
        ifelse.(sparse, precision_sum[index], 0.0), ifelse.(sparse, pull_sum[index], 0.0))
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
# The moment length fixes the projection width for a compiled phase. It
# selects no columns in exploration and the pre-step loading in full later.
@kernel _svi_projection_inputs(gradient, mean, loading, moment) = begin
    columns = length(moment) - length(gradient)
    result = (loading[:, 1:columns], gradient[1:length(mean)])
end
@kernel _svi_append_projection(scaled, projected) = begin
    result = vcat(scaled, projected)
end
@kernel _svi_split_step(step, scale) = begin
    n = length(scale)
    result = (step[1:n], step[n+1:end])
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
const MINIBATCH_SVI_SITES = (:site_slot, :precision_sum, :pull_sum)
const MINIBATCH_SVI_CONTROLS = (:unit_ids, :rate, :unit_rate, :whiten, :rank_step, :positive, :sd_bound,
    :beta1, :beta2, :clip_multiplier, :unit_trust, :mean_trust)

"""
    minibatch_svi_method(kernels; global_term, station_terms, globals, rank, unit_dimension,
        units, batch_size, orthogonal=true, structured=false, centered=false, coupled=false,
        sites=false, reoptimize=nothing, neighbors=false)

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
With `sites=true`, append the global-to-site slot vector (zero for minibatch
globals) and the precision and pull totals **after** visiting this batch.
The device runner visits readers in batch order across all station buckets.
With a `reoptimize` binding for a dense orthogonal bucket, append the extra
design normals. The binding returns the global derivative from the accepted
copy. The local update, coupling, control gradients and ELBO keep the original
station terms. With `neighbors=true`, the station binding supplies a
separate neighbor objective per point for Newton acceptance. The copy
binding returns the actual number of trials alongside the global score.

For `n = 2 * globals + globals * rank` global parameters the global Adam
moment and variance each have length `n` in exploration and `n + rank` for
whitened steps. Append zeros on the first such step and retain all entries
thereafter. The device runner handles the change on upload.
"""
function minibatch_svi_method(kernels; global_term::BlackBoxKernel, station_terms::BlackBoxKernel,
        globals::Integer, rank::Integer, unit_dimension::Integer, units::Integer, batch_size::Integer,
        centered::Bool=false, coupled::Bool=false, orthogonal::Bool=true, structured::Bool=false,
        sites::Bool=false, reoptimize::Union{Nothing,BlackBoxKernel}=nothing, neighbors::Bool=false)
    D, r, d, N, B = globals, rank, unit_dimension, units, batch_size
    copies = !isnothing(reoptimize)
    copies && (structured || d == 0 || !orthogonal) &&
        throw(ArgumentError("unit re-optimization needs a nonempty dense orthogonal design"))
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
    step!((:batch_mean,), rk(_svi_gather_columns, (:a, :index); a=M, index=VI), (:unit_mean, :batch))
    if structured
        step!((:batch_log_scale,), rk(_svi_gather_columns, (:a, :index); a=M, index=VI), (:unit_log_scale, :batch))
        step!((:batch_loading,), rk(_svi_gather_slices, (:a, :index); a=A, index=VI), (:unit_loading, :batch))
        step!((:local_epsilon, :local_eta), mapped(k(_svi_split_noise, (:noise, :mean); noise=V, mean=V),
            true, true), (:normals, :batch_mean))
        step!((:local_offset,), mapped(k(K.structured_offset, (:log_scale, :loading, :epsilon, :eta);
            log_scale=V, loading=M, epsilon=V, eta=V), true, true, true, true),
            (:batch_log_scale, :batch_loading, :local_epsilon, :local_eta))
        step!((:offsets,), mapped(k(_svi_column, (:x,); x=V), true), (:local_offset,))
    elseif d == 0
        step!((:offsets,), k(_svi_same, (:x,); x=A), (:normals,))
    else
        step!((:batch_root,), rk(_svi_gather_slices, (:a, :index); a=A, index=VI), (:unit_root, :batch))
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
        terms = centered ? (outputs..., control) : outputs
        if copies && neighbors
            terms = (terms..., points === :points_plus ? :neighbor_plus : :neighbor_minus)
        end
        step!(terms, station_terms,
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
    step!((:unit_value, :unit_local, copies ? :base_global : :unit_global, :half_difference),
        mapped(rk(_svi_design_terms, (:value_plus, :value_minus, :local_plus, :local_minus, :global_plus, :global_minus);
            value_plus=V, value_minus=V, local_plus=M, local_minus=M, global_plus=M, global_minus=M),
            true, true, true, true, true, true),
        (:values_plus, :values_minus, :local_plus, :local_minus, :global_plus, :global_minus))
    if !structured && d > 0
        step!((:whitened,), mapped(k(K.whitened_difference, (:root, :difference); root=M, difference=M), true, true),
            (:batch_root, :half_difference))
        if orthogonal
            step!((:curvature,), mapped(k(K.design_curvature, (:whitened, :design); whitened=M, design=M), true, true),
                (:whitened, :design))
        end
    end
    if copies
        args = (:g, :batch, :mask, draw_mean, :batch_root, :unit_value, :unit_local,
            :base_global, :curvature, :positive, :extra_normals)
        centered && (args = (args..., :batch_logits))
        neighbors && (args = (args..., :neighbor_plus, :neighbor_minus))
        step!(neighbors ? (:unit_global, :trials) : (:unit_global,), reoptimize, args)
    end
    step!((sites ? :combined : :w,), rk(_svi_batch_globals, (:global_gradient, :weights, :unit_gradients);
        global_gradient=V, weights=V, unit_gradients=M), (:global_gradient, :weights, :unit_global))
    if sites
        step!((:w, :site_precision, :site_pull), k(_svi_site_inputs,
            (:global_gradient, :combined, :slot, :precision_sum, :pull_sum);
            global_gradient=V, combined=V, slot=VI, precision_sum=V, pull_sum=V),
            (:global_gradient, :combined, MINIBATCH_SVI_SITES...))
    end
    step!((:batch_value,), rk(_svi_batch_value, (:global_value, :weights, :values); global_value=T, weights=V, values=V),
        (:global_value, :weights, :unit_value))
    step!((:entropy_diagonal, :entropy_loading), k(K.global_entropy, (:log_scale, :loading); log_scale=V, loading=M),
        (:log_scale, :loading))
    step!((:scale,), rk(_svi_exp, (:x,); x=V), (:log_scale,))
    step!((sites ? :base_gradient : :gradient,), k(K.global_gradient, (:w, :epsilon, :eta, :scale, :entropy_diagonal, :entropy_loading);
        w=V, epsilon=V, eta=V, scale=V, entropy_diagonal=V, entropy_loading=M),
        (:w, :epsilon, :eta, :scale, :entropy_diagonal, :entropy_loading))
    if sites
        step!((:grad_mean, :grad_log_scale, :grad_loading), k(_svi_split_globals,
            (:x, :mean, :loading); x=V, mean=V, loading=M), (:base_gradient, :mean, :loading))
        step!((:reader_mean, :reader_log_scale), mapped(k(K.site_gradient,
            (:mean, :log_scale, :precision_sum, :pull_sum, :grad_mean, :grad_log_scale);
            mean=T, log_scale=T, precision_sum=T, pull_sum=T, grad_mean=T, grad_log_scale=T),
            true, true, true, true, true, true),
            (:mean, :log_scale, :site_precision, :site_pull, :grad_mean, :grad_log_scale))
        step!((:reader_loading,), k(K.site_loading_gradient, (:loading, :precision_sum, :grad_loading);
            loading=M, precision_sum=V, grad_loading=M), (:loading, :site_precision, :grad_loading))
        step!((:gradient,), k(_svi_global_vector, (:mean, :log_scale, :loading);
            mean=V, log_scale=V, loading=M), (:reader_mean, :reader_log_scale, :reader_loading))
    end
    step!((:clip,), k(K.batch_clip, (:weights, :multiplier); weights=V, multiplier=T), (:weights, :clip_multiplier))
    step!((:mean_scale,), rk(_svi_mean_scale, (:whiten, :log_scale); whiten=Bool, log_scale=V), (:whiten, :log_scale))
    step!((:step_scale,), k(K.global_step_scale, (:log_scale, :loading, :mean_scale, :rank_step);
        log_scale=V, loading=M, mean_scale=V, rank_step=T), (:log_scale, :loading, :mean_scale, :rank_step))
    step!((r > 0 ? :scaled_parameters : :scaled_gradient,), rk(_svi_scaled, (:scale, :gradient);
        scale=V, gradient=V), (:step_scale, :gradient))
    if r > 0
        step!((:directions, :mean_gradient), k(_svi_projection_inputs, (:gradient, :mean, :loading, :moment);
            gradient=V, mean=V, loading=M, moment=V), (:gradient, :mean, :loading, :moment))
        step!((:projected,), k(K.global_mean_projection, (:loading, :mean_gradient);
            loading=M, mean_gradient=V), (:directions, :mean_gradient))
        step!((:scaled_gradient,), k(_svi_append_projection, (:scaled, :projected);
            scaled=V, projected=V), (:scaled_parameters, :projected))
    end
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
    step!((r > 0 ? :joint_step : :global_step, :next_moment, :next_variance), k(K.adam,
        (:x, :moment, :variance, :gradient, :beta1, :beta2, :correction1, :correction2, :rate);
        x=V, moment=V, variance=V, gradient=V, beta1=T, beta2=T, correction1=T, correction2=T, rate=T),
        (:zero_step, :moment, :variance, :step_gradient, :beta1, :beta2, :correction1, :correction2, :rate))
    if r > 0
        step!((:global_step, :coefficients), k(_svi_split_step, (:step, :scale); step=V, scale=V),
            (:joint_step, :step_scale))
        step!((:displacement,), k(K.global_mean_displacement, (:loading, :coefficients, :rate);
            loading=M, coefficients=V, rate=T), (:directions, :coefficients, :rate))
    end
    step!((:global_x,), rk(_svi_global_vector, (:mean, :log_scale, :loading); mean=V, log_scale=V, loading=M),
        (:mean, :log_scale, :loading))
    step!((:next_x,), rk(_svi_take_step, (:x, :scale, :step); x=V, scale=V, step=V), (:global_x, :step_scale, :global_step))
    step!((r > 0 ? :stepped_mean : :next_mean, :stepped_log_scale, :stepped_loading), rk(_svi_split_globals, (:x, :mean, :loading);
        x=V, mean=V, loading=M), (:next_x, :mean, :loading))
    if r > 0
        step!((:next_mean,), k(_svi_shifted_mean, (:mean, :shift); mean=V, shift=V),
            (:stepped_mean, :displacement))
    end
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
        step!((:next_unit_log_scale,), rk(_svi_scatter_columns, (:a, :index, :mask, :values); a=M, index=VI, mask=VB, values=M),
            (:unit_log_scale, :batch, :mask, :next_batch_log_scale))
        step!((:next_unit_loading,), rk(_svi_scatter_slices, (:a, :index, :mask, :values); a=A, index=VI, mask=VB, values=A),
            (:unit_loading, :batch, :mask, :next_batch_loading))
        step!((:unit_logdet,), mapped(k(K.global_logdet, (:log_scale, :loading); log_scale=V, loading=M),
            true, true), (:next_batch_log_scale, :next_batch_loading))
        step!((:new_entropy,), mapped(k(_svi_half, (:x,); x=T), true), (:unit_logdet,))
    elseif d == 0
        # A promoted unit's observation term still contributes to the globals.
        step!((:next_batch_mean,), k(_svi_same, (:x,); x=M), (:batch_mean,))
        step!((:next_unit_precision,), k(_svi_same, (:x,); x=A), (:unit_precision,))
        step!((:next_unit_root,), k(_svi_same, (:x,); x=A), (:unit_root,))
        step!((:new_entropy,), rk(_svi_gather_entries, (:a, :index); a=V, index=VI), (:unit_entropy, :batch))
    else
        if orthogonal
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
            step!((:batch_precision,), rk(_svi_gather_slices, (:a, :index); a=A, index=VI),
                (:unit_precision, :batch))
            step!((:stack, :unit_step), mapped(k(K.pair_stack, (:root, :precision, :lambda, :axis, :rate, :trust);
                root=M, precision=M, lambda=T, axis=V, rate=T, trust=T), true, true, true, true, false, false),
                (:batch_root, :batch_precision, :lambda, :axis, :unit_rate, :unit_trust))
        end
        step!((:next_batch_mean, :next_batch_precision, :next_batch_root), mapped(k(K.dense_update,
            (:mean, :old_root, :stack, :gradient, :rate, :trust); mean=V, old_root=M, stack=M, gradient=V, rate=T, trust=T),
            true, true, true, true, true, false), (:batch_mean, :batch_root, :stack, :unit_local, :unit_step, :mean_trust))
        step!((:next_unit_precision,), rk(_svi_scatter_slices, (:a, :index, :mask, :values); a=A, index=VI, mask=VB, values=A),
            (:unit_precision, :batch, :mask, :next_batch_precision))
        step!((:next_unit_root,), rk(_svi_scatter_slices, (:a, :index, :mask, :values); a=A, index=VI, mask=VB, values=A),
            (:unit_root, :batch, :mask, :next_batch_root))
        step!((:new_entropy,), mapped(k(K.unit_entropy, (:root,); root=M), true), (:next_batch_root,))
    end
    step!((:next_unit_mean,), rk(_svi_scatter_columns, (:a, :index, :mask, :values); a=M, index=VI, mask=VB, values=M),
        (:unit_mean, :batch, :mask, :next_batch_mean))
    step!((:old_entropy,), rk(_svi_gather_entries, (:a, :index); a=V, index=VI), (:unit_entropy, :batch))
    step!((:next_entropy_sum,), rk(_svi_entropy_sum, (:entropy_sum, :old_entropy, :new_entropy, :mask);
        entropy_sum=T, old_entropy=V, new_entropy=V, mask=VB), (:entropy_sum, :old_entropy, :new_entropy, :mask))
    step!((:next_unit_entropy,), rk(_svi_scatter_entries, (:a, :index, :mask, :values); a=V, index=VI, mask=VB, values=V),
        (:unit_entropy, :batch, :mask, :new_entropy))
    step!((:logdet,), k(K.global_logdet, (:log_scale, :loading); log_scale=V, loading=M), (:next_log_scale, :next_loading))
    step!((:trace_value,), rk(_svi_trace_value, (:value, :entropy_sum, :logdet); value=T, entropy_sum=T, logdet=T),
        (:batch_value, :next_entropy_sum, :logdet))

    factors = structured ? (:unit_log_scale, :unit_loading) : (:unit_root, :unit_precision)
    state = (MINIBATCH_SVI_STATE[1:8]..., factors..., :unit_entropy, :entropy_sum)
    inputs = (state..., MINIBATCH_SVI_DRAWS..., MINIBATCH_SVI_CONTROLS...)
    structured && (inputs = (inputs..., MINIBATCH_SVI_STRUCTURED_INPUTS...))
    centered && (inputs = (inputs..., MINIBATCH_SVI_CENTER_INPUTS...))
    coupled && (inputs = (inputs..., :shift))
    sites && (inputs = (inputs..., MINIBATCH_SVI_SITES...))
    copies && (inputs = (inputs..., :extra_normals))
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
function _svi_auxiliary_source(K; structured=false, sites=false, streaming=false, copies=false)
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
    if sites
        specs = merge(specs, (;
            global_draw=(K.global_draw, (; mean=V, log_scale=V, loading=M, epsilon=V, eta=V)),
            site_visit=(K.site_visit, (; precision=T, pull=T, seen=Bool, mean=T, log_scale=T,
                draw=T, epsilon=T, gradient_sum=T, site_step=T, site_scale=T))))
    end
    if copies
        specs = merge(specs, (;
            unit_design=(K.unit_design, (; normals=M)),
            unit_offset=(K.unit_offset, (; root=M, epsilon=M)),
            antithetic_pair=(K.antithetic_pair, (; mean=V, offset=M)),
            design_terms=(_svi_design_terms, (; value_plus=V, value_minus=V, local_plus=M, local_minus=M,
                global_plus=M, global_minus=M)),
            whitened_difference=(K.whitened_difference, (; root=M, difference=M)),
            design_curvature=(K.design_curvature, (; whitened=M, design=M)),
            newton_factor=(K.newton_factor, (; root=M, gradient=V, curvature=M, positive=Bool)),
            unit_objective=(K.unit_objective, (; value=T, neighbor_value=T, root=M)),
            newton_accept=(K.newton_accept, (; valid=Bool, curvature=M, gradient=V, objective=T, best=T))))
    end
    if streaming
        specs = merge(specs, (;
            factor_precision=(K.factor_precision, (; scale=V, V=M, lower=M, x=V)),
            streaming_global=(K.streaming_global, (; delta=V, precision_delta=V, logdet_cov=T)),
            carried_shift=(K.carried_shift, (; weights=M, globals=V, center=V)),
            carried_gradient=(K.carried_gradient, (; weights=M, gradient=V)),
            streaming_dense=(K.streaming_dense, (; delta=V, precision=M, root=M)),
            structured_precision=(K.structured_precision, (; log_scale=V, loading=M, x=V)),
            global_logdet=(K.global_logdet, (; log_scale=V, loading=M)),
            streaming_unit=(K.streaming_unit, (; delta=V, precision_delta=V, logdet_root=T))))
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
    :site_slot in built.inputs && (inputs = (inputs..., MINIBATCH_SVI_SITES...))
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
