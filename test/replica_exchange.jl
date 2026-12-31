using Test, Random, ReactiveKernelMethods
import ReactiveKernelsJAX

@testset "likelihood exchange in two different sampler frames" begin
    # The even quartic likelihood gives two wells in a standard normal prior.
    ll(q) = -(only(q)^2 - 4)^2
    forward(q, c) = (q .* exp.(c), only(c))
    inverse(q, c) = q .* exp.(-c)
    for T in (Float32, Float64)
        left, right = T[-2], T[0.5]
        c1, c2 = T[log(0.5)], T[log(2)]
        pair = replica_exchange_pair(ll, forward, inverse; left, right, left_control=c1,
            right_control=c2, beta_left=0, beta_right=1, uniform=T(0.5))
        step = prepare_julia(pair)
        yes = transition!(step)
        @test yes.accepted && yes.log_ratio ≈ 0
        @test yes.left ≈ T[2] && yes.right ≈ T[-0.5]
        no = transition!(step; left=T[0], right=T[1])
        @test !no.accepted && no.log_ratio ≈ -16
        @test no.left == T[0] && no.right == T[1]
        yes = transition!(step; left=T[0], right=T[1], uniform=zero(T))
        @test yes.accepted && yes.left ≈ T[4] && yes.right == T[0]
    end
end
@testset "an exchange gives no chain a log likelihood of NaN or Inf" begin
    # NaN at 1, Inf at 2, -Inf at 3 and -q^2 / 2 elsewhere, in one frame for both chains.
    told(q) = (x = only(q); T = typeof(x); x == 1 ? T(NaN) : x == 2 ? T(Inf) : x == 3 ? T(-Inf) : -x^2 / 2)
    same(q, c) = (q, zero(eltype(q)))
    back(q, c) = q
    for T in (Float32, Float64), beta_left in (0, 0.5)
        pair = replica_exchange_pair(told, same, back; left=T[0], right=T[0], beta_left, beta_right=1, uniform=T(0))
        prepared = prepare_julia(pair)
        for exchange in ((; kw...) -> run!(pair; kw...), (; kw...) -> transition!(prepared; kw...))
            swapped(a, b) = (out = exchange(; left=T[a], right=T[b]);
                @test (out.left, out.right) == (out.accepted ? (T[b], T[a]) : (T[a], T[b])); out.accepted)
            @test swapped(0, 0.5) && swapped(0.5, 0)
            # A chain at temperature 0 samples the prior, so it can stand where the likelihood is NaN or Inf. The
            # chain at 1 samples the model and does not take that position.
            if beta_left == 0
                @test !swapped(1, 0.5) && !swapped(2, 0.5)
            else
                for a in (1, 2)
                    @test_throws ArgumentError swapped(a, 0.5)
                    @test_throws "the log likelihood at `left` is NaN or Inf" swapped(a, 0.5)
                end
            end
            # -Inf goes to the hotter chain, which leaves it, and not to the colder one.
            @test swapped(0.5, 3) && !swapped(3, 0.5) && !swapped(3, 3)
            for b in (1, 2), a in (0.5, 3)
                @test_throws ArgumentError swapped(a, b)
                @test_throws "the log likelihood at `right` is NaN or Inf" swapped(a, b)
            end
        end
    end
end

@testset "stationary cold mixture with alternating HMC and exchange" begin
    # At beta=1, phi(x) * cosh(a*x) normalizes to an equal mixture of
    # N(-a,1) and N(a,1). The beta=0 marginal is exactly standard normal.
    a = 3.0
    ll(q) = abs(a*q[1]) + log1p(exp(-2abs(a*q[1]))) - log(2)
    target(q, beta) = (-sum(abs2,q)/2 + beta*ll(q), [-q[1] + beta*a*tanh(a*q[1])])
    forward(q,c) = (q,0.0)
    inverse(q,c) = q
    betas = [0.0, 0.4, 1.0]
    kernels = [prepare_julia(hamiltonian_monte_carlo(target; position=[0.0], control=b,
                    n_steps=5, step_size=0.4)) for b in betas]
    pairs = [prepare_julia(replica_exchange_pair(ll,forward,inverse; left=[0.0],right=[0.0],
                    beta_left=betas[i],beta_right=betas[i+1],uniform=0.5)) for i in 1:2]
    rng = Random.Xoshiro(58062)
    points = [[randn(rng)] for b in betas]
    cold = Float64[]
    hot = Float64[]
    for t in 1:6000
        for i in eachindex(points)
            points[i] = copy(transition!(kernels[i], rng; position=points[i]).position)
        end
        i = isodd(t) ? 1 : 2
        swapped = transition!(pairs[i]; left=points[i], right=points[i+1], uniform=rand(rng))
        points[i], points[i+1] = copy(swapped.left), copy(swapped.right)
        if t > 1000
            push!(cold, points[end][1])
            push!(hot, points[1][1])
        end
    end
    @test abs(sum(>(0),cold)/length(cold) - 0.5) < 0.08
    @test abs(sum(abs2,cold)/length(cold) - (1+a^2)) < 0.7
    @test abs(sum(abs2,hot)/length(hot) - 1) < 0.12
end

@testset "the replica modules are written as text and carry the score's constants" begin
    # No Python is needed: the files are read back as bytes.
    mktempdir() do directory
        @test write_replica_exchange(directory, Float64) == directory
        for name in ("replica_hmc.py", "replica_pair.py", "replica_kernels.py")
            bytes = read(joinpath(directory, name))
            # A number handed to `write` beside strings goes out as raw bytes,
            # and Python refuses a module that holds a null byte.
            @test !any(iszero, bytes)
            @test isvalid(String, bytes)
        end
        lines = split(read(joinpath(directory, "replica_kernels.py"), String), '\n')
        @test "DTYPE = \"float64\"" in lines
        score = only(filter(startswith("SCORE = {"), lines))
        @test endswith(score, "}")
        found = Dict(m[1] => parse(Float64, m[2]) for m in eachmatch(r"\"(\w+)\": ([^,}]+)", score))
        @test found == Dict(string(name) => Float64(value) for (name, value) in pairs(CHAIN_SCORE_DEFAULTS))
    end
end
