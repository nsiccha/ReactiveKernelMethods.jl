using ReactiveKernels
using ReactiveKernelMethods
using Test

# Source-marker recognition for captured stateful source (src/markers.jl): the
# syntactic candidate matches by name; the authoritative kind confirms the
# binding's identity (ReactiveKernels' `@node`, `Base.deepcopy`, this
# package's `partial`). Moved from ReactiveKernels' test_kernel_stateful.jl.
module TestMarkers
using ReactiveKernels, ReactiveKernelMethods, Test

module MarkerSpoof
deepcopy(x) = x                    # NOT Base.deepcopy
partial(x) = x                     # NOT ReactiveKernelMethods.partial
macro node(ex); esc(ex); end       # NOT ReactiveKernels.@node
end

marker_step!(state; stepsize) = state

@testset "source markers" begin
    @testset "marker recognition: candidate (syntactic) vs kind (identity-confirmed)" begin
        # the syntactic classifier is a NON-AUTHORITATIVE candidate — matches by name,
        # including a foreign binding...
        @test ReactiveKernelMethods._kernel_marker_candidate(:(@node(logdet(m)))) === :node
        @test ReactiveKernelMethods._kernel_marker_candidate(:(deepcopy(init))) === :deepcopy
        @test ReactiveKernelMethods._kernel_marker_candidate(:(MarkerSpoof.deepcopy(init))) === :deepcopy
        @test ReactiveKernelMethods._kernel_marker_candidate(:(partial(f; k = 1))) === :partial
        @test ReactiveKernelMethods._kernel_marker_candidate(:(f(x))) === nothing
        # ...the AUTHORITATIVE (mod, ex) form CONFIRMS the actual binding identity
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(@node(x))) === :node
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(deepcopy(x))) === :deepcopy
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(Base.deepcopy(x))) === :deepcopy
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(partial(marker_step!; stepsize = 0.1))) === :partial
        # spoofs (same name, foreign binding) are REJECTED by identity confirmation
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(MarkerSpoof.deepcopy(x))) === nothing
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(MarkerSpoof.partial(x))) === nothing
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(MarkerSpoof.@node(x))) === nothing
        @test ReactiveKernelMethods._kernel_marker_kind(@__MODULE__, :(f(x))) === nothing
    end

end
end # module TestMarkers
