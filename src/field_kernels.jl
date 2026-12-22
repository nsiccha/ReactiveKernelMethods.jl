# The names of the numbers that BRM's kernels return, for the kernels that
# return several. The source of the SVI fields (`svi_fields.jl`, `svi_sweep.jl`)
# reads a result by these names, so each of these kernels is bound there as a
# kernel that returns a record.
const _SVI_FIELD_RESULTS = (;
    field_length=(:value, :slope),
    field_system=(:weights, :variance, :factor, :pivot),
    sweep_correlation=(:value, :spatial_slope, :temporal_slope),
    field_score=(:square, :score),
    field_parent=(:parent_bar, :weight_bar),
    field_density=(:density, :variance_bar),
    sweep_logsd=(:logsd, :partials),
    sweep_map=(:D, :H, :logD),
    sweep_parent=(:x, :x_bar, :raw_bar, :control_bar),
    sweep_control=(:control_bar, :logsd_bar),
    sweep_prior=(:density, :score, :logsd_bar),
    sweep_objective=(:own, :neighbour))

function _svi_field_kernels(K; sweep=false)
    T, V, M, I, B = Float64, Vector{Float64}, Matrix{Float64}, Int, Bool
    types = (;
        global_draw=(; mean=V, log_scale=V, loading=M, epsilon=V, eta=V),
        unit_offset=(; root=M, epsilon=V),
        structured_offset=(; log_scale=V, loading=M, epsilon=V, eta=V),
        coupling_noise=(; epsilon=V, columns=Vector{Int}, eta=V),
        coupled_mean=(; mean_rows=V, loading=M, noise=V),
        narrow_geometry=(; log_scale=V, loading=M),
        field_reader=(; mean=V, offset=V),
        field_length=(; known=T, floor=T, coordinate=T, sampled=B),
        field_lkj=(; segment=V, channels=Vector{Int}),
        field_law_gradient=(; jacobian=M, gradient=M),
        field_system=(; matrix=M, cross=V),
        field_solve=(; factor=M, v=V),
        sweep_correlation=(; east=V, north=V, lag=V, mask=Vector{Bool}, i=I, j=I, spatial=T, temporal=T),
        field_residual=(; residual=T, coefficient=T, parent=T, active=B),
        field_score=(; residual=T, variance=T, active=B, owned=B),
        field_parent=(; weight=T, score=T, residual=T, parent=T, active=B, owned=B),
        field_density=(; q=T, count=I, variance=T),
        field_normalizer=(; count=I, channels=I, logdet=T),
        field_cross_bar=(; w=T, divisor=T, variance_bar=T, b=T),
        field_matrix_bar=(; w=T, divisor=T, variance_bar=T, b=T, other=T),
        field_channel_bar=(; previous=T, gradient=T, whitened=T))
    if sweep
        types = merge(types, (;
            sweep_row=(; weights=V, variance=T, count=I, L=M, c=I),
            sweep_logsd=(; sd=T, partials=V),
            sweep_map=(; c=T, logsd=T),
            sweep_location=(; coefficient=T, multiplier=T, raw=T, active=B),
            sweep_value=(; D=T, H=T, raw=T, location=T),
            sweep_parent=(; ybar=T, H=T, weight=T, D=T, raw=T, logsd=T, active=B),
            sweep_hyper=(; ybar=T, H=T, x=T, dw=T, xb=T, c=T, dlogsd=T, share=B),
            sweep_control=(; ybar=T, raw=T, location=T, c=T, D=T, logsd=T, jac=T),
            sweep_prior=(; value=T, location=T, logsd=T, active=B),
            sweep_prior_gradient=(; score=T, dmean=T, scale_bar=T, dlogsd=T),
            sweep_slope=(; slope=T, delta=T, active=B),
            sweep_objective=(; value=T, weight=T, share=B, active=B),
            centering_control=(; x=T),
            carried_shift=(; weights=M, globals=V, center=V)))
    end
    map(NamedTuple{keys(types)}(K), types) do spec, ports
        PureKernel(spec; have=keys(ports), want=:result, types=ports)
    end
end
