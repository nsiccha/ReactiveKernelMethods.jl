# Random draws

```@setup kernels
using Main.KernelPages: code, files
```

A method draws its random numbers where a paper writes them: `p ~ N(0, M)` becomes a line of the update. The update receives a stream and calls `rand`, `randn` or `randexp` on it.

## The calls

| Call | Draw |
| --- | --- |
| `rand(rng)` | a uniform number in the open interval (0, 1) |
| `rand(rng, Bool)` | a fair coin |
| `rand(rng, 1:n)` | a uniform index from 1 to `n`; `n` can differ from call to call |
| `rand(rng, length(x))` | a vector of uniform numbers, as long as `x` |
| `randn(rng)` | a standard normal number |
| `randn(rng, length(x))` | a vector of standard normal numbers, as long as `x` |
| `randexp(rng)` | an exponential number with rate 1 |

## The stream

`rng` is a stream made with `random_stream(key)`: the pair of a key and a counter. A draw is number `counter` of the stream `key`, and it moves the counter on by the number of values it took. The same key and counter always give the same number, so a step that receives the same stream repeats itself.

`random_stream(seed, t, 0)` is the stream of transition `t` of the chain `seed`. A chain that gives each transition its own stream is the same whatever calls it is split into and wherever it stands in a batch.

```@eval kernels
code("examples/random_draws.jl"; from=r"^function hmc_chain", to=r"^end$")
```

A transition that draws also returns `rng`, the stream after its draws. Pass it to the next transition to continue one stream instead.

## A draw as the default of an argument

A value that a caller may want to supply is an argument of the update, and its draw is the default. Hamiltonian Monte Carlo has its momentum and its acceptance uniform this way. `kinetic_momentum(M⁻¹, ξ)` is the momentum `M^½ ξ` of standard normal numbers `ξ`: the constructor gives the method `ξ ./ sqrt.(M⁻¹)` for a diagonal inverse mass and `L' \ ξ` for a matrix `M⁻¹ = L L'`.

```@eval kernels
code("src/hamiltonian.jl"; from=r"^@kernel hmc!", to=r"^\s*z\.momentum = momentum")
```

`hamiltonian_monte_carlo(target; position, step_size, n_steps, rng = random_stream(key))` builds the transition that draws both. With `momentum` and `uniform` in place of `rng` it builds the transition that takes them from its caller, which repeats a step exactly and needs no stream. Defaults are evaluated in the order they are written: the momentum takes the first numbers of the stream and the uniform the next one.

`transition!(prepared, generator)` with a Julia generator takes one key from it for the step. An error in the other inputs is found first and leaves the generator as it was.

## Draws in the body, in a loop and in a branch

A draw can stand anywhere in the body. This is the HMC step with each draw where it is used; a caller can repeat it with the same stream, and cannot supply the momentum itself.

```@eval kernels
code("examples/random_draws.jl"; from=r"^@kernel hmc_in_body!", to=r"^end$", limit=12)
```

A draw in a loop or a branch moves the stream on only when it runs. The first update below draws until a value lies between `low` and `high`. The second takes an exponential draw only when a coin shows heads.

```@eval kernels
code("examples/random_draws.jl"; from=r"^@kernel truncated_normal!", to=r"^end$", limit=12)
```

```@eval kernels
code("examples/random_draws.jl"; from=r"^@kernel coin_walk!", to=r"^end$", limit=10)
```

In a batch, every chain has its own stream and its own counter, so the result of a chain does not depend on the chains beside it.

## A drawn index

The index that `rand(rng, 1:n)` returns can choose the entry that is written. This is one step of reservoir sampling.

```@eval kernels
code("examples/random_draws.jl"; from=r"^@kernel keep!", to=r"^end$")
```

## Draws named by purpose and position

With one counter, the place of a draw in the stream depends on the draws before it. A draw that must stay where it is when another draw is skipped or added names its own place instead: a stream for a purpose and an index, and a position in that stream. The functions are ReactiveKernels' `random_fold`, `random_uniform`, `random_normal` and `random_bool` on the stream's key.

```@eval kernels
code("examples/random_draws.jl"; from=r"^@kernel tree_draws!", to=r"^end$")
```

"Leaf choice, doubling 3, leaf 5" is draw 5 of the stream that the purpose 2 and the doubling 3 give. The stream's counter plays no part in these draws.

## What is the same on every target

Each draw is one equation of the method, over ReactiveKernels' counter-based draws (Threefry2x32 with 20 rounds). Compiled Julia, JAX and C++ are generated from that one equation.

- Uniform numbers, coins and indices have the same bits on every target.
- Normal and exponential numbers can differ in the last places, where a target rounds `log`, `sqrt` or a fused multiply-add differently. Between compiled Julia and JAX on the same processor the largest difference measured is 4 units in the last place.
- The draws are not the numbers that Julia's own generators give for a seed.

## Limits

- The draws are 64-bit numbers, and the built-in samplers refuse a stream for a `Float32` position. ReactiveKernels can emit the draws in a 32-bit JAX module from version 0.2.243; the samplers do not use that yet.
- With ReactiveKernels before 0.2.244, JAX computes a vector of `n` draws in a loop of `n` steps, and a batch of chains runs that loop once for all of them. From 0.2.244 it is one vector operation with the same numbers.
- With a matrix as inverse mass, `hamiltonian_monte_carlo` factors the matrix in every transition to draw the momentum, as the draw at `transition!(prepared, rng)` does. Compiled Julia allocates one vector per transition there, the result of the triangular solve; with a diagonal inverse mass a step with a stream allocates nothing.

```@eval kernels
files("The examples of this page" => "examples/random_draws.jl", "The draws" => "src/random_draws.jl")
```
