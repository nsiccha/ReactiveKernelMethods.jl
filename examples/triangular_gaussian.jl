import LogDensityProblems

"""Analytic test density: standard normal in the non-centred model frame."""
struct TriangularGaussian
    control::Float64
end
LogDensityProblems.dimension(::TriangularGaussian) = 3
LogDensityProblems.capabilities(::Type{TriangularGaussian}) = LogDensityProblems.LogDensityOrder{1}()
function LogDensityProblems.logdensity_and_gradient(p::TriangularGaussian, v)
    c = p.control
    a = exp(-c * v[3])
    z = (v[1] - c * v[2]) * a
    density = -(z^2 + v[2]^2 + v[3]^2) / 2 - c * v[3]
    gradient = [-z * a, -v[2] + c * z * a, -v[3] + c * z^2 - c]
    density, gradient
end
LogDensityProblems.logdensity(p::TriangularGaussian, v) = first(LogDensityProblems.logdensity_and_gradient(p, v))
