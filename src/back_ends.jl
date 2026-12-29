# ReactiveKernels writes C++ in a package of its own, ReactiveKernelsCpp. This
# module does not load it, so that a change to that printer rebuilds that package
# and leaves this one's image as it is. Whoever asks for C++ text or for the
# sources of a browser module loads it first (`using ReactiveKernelsCpp`).
#
# Every function here that writes such text asks before it starts work, and
# raises ReactiveKernels' own error under its own name where the printer is not
# loaded. Without the question the same error would come from the first kernel
# that is written, after the method was built, and would name `cpp_source`
# whatever was called.
function _need_back_end(target::Symbol, request::Symbol)
    ReactiveKernels.Emission.has_target(target) ||
        throw(ReactiveKernels.Emission.MissingTargetError(target, request))
    nothing
end
