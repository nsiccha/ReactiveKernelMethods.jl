# Callers load ReactiveKernelsJAX or ReactiveKernelsCpp when they want text.
# Check before building a module or creating files so a missing printer names
# the requested operation, even when it would emit no individual kernels.
function _need_back_end(target::Symbol, request::Symbol)
    ReactiveKernels.Emission.has_target(target) ||
        throw(ReactiveKernels.Emission.MissingTargetError(target, request))
    nothing
end
