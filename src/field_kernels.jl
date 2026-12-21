function _svi_field_kernels(K)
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
    map(NamedTuple{keys(types)}(K), types) do spec, ports
        PureKernel(spec; have=keys(ports), want=:result, types=ports)
    end
end
