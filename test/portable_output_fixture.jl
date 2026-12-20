# Both the C host and the browser binding must see the public names of
# local outputs, even though the resolved slots have different names.
ReactiveKernels.@kernel squared(x) = begin
    result = x * x
end
@kernel point(step, target) = begin
    value = target(step)
end
@kernel halve_local!(s; limit) = begin
    tries = 0
    while tries < limit
        s.step /= 2
        tries += 1
    end
    accepted = tries == limit
    return tries, accepted
end

function halving_transition()
    compile_state_transition(point, halve_local!, (; step=1.0, limit=3);
        bindings=(; target=squared), outputs=(:accepted, :tries, :step))
end
