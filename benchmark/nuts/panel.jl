include(joinpath(@__DIR__, "..", "..", "examples", "panel_export.jl"))

"""Verify the exported native checkpoint and construct the fixed timing target."""
function panel_target(config)
    payload = JSON.parsefile(joinpath(@__DIR__, "..", "..", "generated", "panel", "export.json"))
    check = payload["check"]
    rk = RKBRMI(panel_model(panel(; seed=1)))
    String.(coordinate_names(rk.model.layout)) == payload["names"] || error("panel layout differs")
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    base = rk_logdensity_problem(rk; ad_backend=backend)
    make_problem(c) = adaptive_centering_problem(rk, base, backend; centeredness=c, block_means=false)
    original = make_problem(Float64.(check["control"]))
    point = Float64.(check["point"])
    value, gradient = LogDensityProblems.logdensity_and_gradient(original, point)
    isapprox(value, check["value"]; rtol=1e-10, atol=1e-9) || error("panel density differs")
    expected = Float64.(check["gradient"])
    all(isapprox.(gradient, expected; rtol=1e-8, atol=1e-8)) || error("panel gradient differs")
    # A sampler can retain both ends of its tree across gradient calls.
    problem = make_problem(fill(config["centering"], length(check["control"])))
    start = Float64.(config["start"])
    start_value, other = LogDensityProblems.logdensity_and_gradient(problem, start)
    isapprox(start_value, config["start_value"]; rtol=1e-10) || error("panel start density differs")
    _, next_gradient = LogDensityProblems.logdensity_and_gradient(problem, start .+ 1e-6)
    Base.mightalias(next_gradient, other) && error("native panel target reuses its returned gradient")
    (; problem, point=start, value_error=abs(value - check["value"]), gradient_error=maximum(abs, gradient - expected))
end
