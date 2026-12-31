module ReactiveKernelMethodsJAXExt

import ReactiveKernelMethods as RKM
import ReactiveKernelsJAX
using PrecompileTools: @setup_workload, @compile_workload

# The printer registers itself with ReactiveKernels. Only its optional workload
# belongs here. Keep the record in the image that actually ran the workload.
const _NUTS_JAX_WORKLOAD = Ref(false)

@setup_workload begin
    if RKM._NUTS_WORKLOAD[] && RKM._nuts_preference() === true
        let target = RKM._precompile_target()
            @compile_workload begin
                for metric in (:diagonal, :dense)
                    method = RKM.reactive_nuts_method(; value_and_gradient=target, rule=:blackjax, metric)
                    RKM.jax_nuts_source(method)
                end
                prototype = RKM.warmuphmc_prototype(Float64, 3; n_draws=1000, segment_evaluations=256,
                    segment_length=64, max_tree_depth=8)
                warmup = RKM.warmuphmc_method(; prototype, value_and_gradient=RKM.BlackBoxKernel(:value_and_gradient;
                    native=RKM.NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q))))
                RKM.jax_source(warmup, RKM.warmuphmc_carried(warmup))
                _NUTS_JAX_WORKLOAD[] = true
            end
        end
    end
end

end
