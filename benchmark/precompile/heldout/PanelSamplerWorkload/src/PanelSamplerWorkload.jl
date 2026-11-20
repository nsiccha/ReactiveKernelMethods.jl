module PanelSamplerWorkload

using PrecompileTools: @compile_workload
import ReactiveKernelMethods as RKM
import RKMSamplerConsumer as C
import BayesianRegressionModels, ReactiveKernelsPPL, ReactiveKernels
import WarmupHMC, LogDensityProblems, Enzyme, DifferentiationInterface
import JSON, Treebars, CategoricalArrays, Distributions

const trained_workspace = Ref{Type}()

# Exercise the same cheap training model after the deployment's methods and
# extensions have loaded. No concrete panel, AD problem or callback is saved.
@compile_workload let data = C.fixture()
    trained_workspace[] = typeof(data.workspace)
    model = C.TrainingGaussian()
    C.step(data, model)
    C.step(data, RKM.bind_julia_oracle(data.workspace, model))
end

end
