include(joinpath(@__DIR__, "../../nuts/panel.jl"))

mutable struct PanelOracle{P}
    problem::P
    calls::Int
end
function (m::PanelOracle)(dst::Vector{Float64}, q::Vector{Float64}, control::Float64)
    m.calls += 1
    value, gradient = LogDensityProblems.logdensity_and_gradient(m.problem, q)
    copyto!(dst, gradient)
    value
end

function make_panel(settings)
    config = settings["panel"]
    rk = RKBRMI(panel_model(panel(; seed=1)))
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    base = rk_logdensity_problem(rk; ad_backend=backend)
    # The centering policy stays fixed during this NUTS benchmark.
    count = length(adaptive_centering_cells(rk).cells)
    problem = adaptive_centering_problem(rk, base, backend;
        centeredness=fill(config["centering"], count), block_means=false)
    (; target=PanelOracle(problem, 0), q=Float64.(config["start"]),
        control=config["centering"], step_size=config["step_size"])
end

function verify_panel(model, initial, settings)
    config = settings["panel"]
    # This reference also checks layout, all checkpoint coordinates at a different
    # centering, and that successive AD calls return independent gradient values.
    reference = panel_target(config)
    value, gradient = LogDensityProblems.logdensity_and_gradient(reference.problem, model.q)
    @assert isequal(value, initial.value) && isequal(gradient, initial.gradient)
    @assert isapprox(value, config["start_value"]; rtol=1e-10)
    (; reference.value_error, reference.gradient_error, start_value=value)
end
