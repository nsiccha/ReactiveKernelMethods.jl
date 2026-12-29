# Random draws

```@setup kernels
using Main.KernelPages: code, files
```

A method draws its random numbers where a paper writes them: `p ~ N(0, M)` becomes a line of the update. The update calls `rand`, `randn` or `randexp` on a stream, which it receives or makes itself.

## The calls

| Call | Draw |
| :-- | :-- |
| `rand(rng)` | a uniform number in the open interval (0, 1) |
| `rand(rng, Bool)` | a fair coin |
| `rand(rng, 1:n)` | a uniform index from 1 to `n`; `n` can differ from call to call |
| `rand(rng, length(x))` | a vector of uniform numbers, as long as `x`, and `Float32` where `x` is a `Float32` vector |
| `randn(rng)` | a standard normal number |
| `randn(rng, length(x))` | a vector of standard normal numbers, as long as `x`, and `Float32` where `x` is a `Float32` vector |
| `rand(rng, Float64, length(x))`, `randn(rng, Float64, length(x))` | the same vectors as 64-bit numbers, whatever `x` is |
| `randexp(rng)` | an exponential number with rate 1 |

## The stream

`rng` is a stream made with `random_stream(key)`: the pair of a key and a counter. A draw is number `counter` of the stream `key`, and it moves the counter on by the number of values it took. The same key and counter always give the same number, so a step that receives the same stream repeats itself.

`random_stream(seed, t, 0)` is the stream of transition `t` of the chain `seed`. A chain that gives each transition its own stream is the same whatever calls it is split into and wherever it stands in a batch.

```@eval kernels
code("examples/random_draws.jl"; from=r"^function hmc_chain", to=r"^end$")
```

A transition that draws from `rng` also returns `rng`, the stream after its draws. Pass it to the next transition to continue one stream instead.

An update can also make a stream itself, as a named tuple of two integers, `key` and `counter`: `made = stream_at(n)`, where `stream_at` is a `@traceable` function that returns `(; key, counter)`. A draw from `made` leaves every other stream where it is. A stream made from the same values gives the same numbers again, at another step and in another chain. So make its key from something that each step and each chain has to itself. `test/random_draws.jl` draws from such a stream in an update, in a loop, under a condition and in a method without `!`.

## A draw as the default of an argument

A value that a caller may want to supply is an argument of the update, and its draw is the default. Hamiltonian Monte Carlo has its momentum and its acceptance uniform this way. `kinetic_momentum(M⁻¹, ξ)` is the momentum `M^½ ξ` of standard normal numbers `ξ`: the constructor gives the method `ξ ./ sqrt.(M⁻¹)` for a diagonal inverse mass and `L' \ ξ` for a matrix `M⁻¹ = L L'`.

```@eval kernels
code("src/hamiltonian.jl"; from=r"^@kernel hmc!", to=r"^\s*z\.momentum = momentum")
```

`hamiltonian_monte_carlo(target; position, step_size, n_steps, rng = random_stream(key))` builds the transition that draws both. With `momentum` and `uniform` in place of `rng` it builds the transition that takes them from its caller, which repeats a step exactly and needs no stream. Defaults are evaluated in the order they are written, as in Julia: the momentum takes the first numbers of the stream and the uniform the next one. A default sees the arguments declared before it, as `momentum` sees `rng`, and none declared after it: such a name is what it means outside the call, also where the call gives the later argument.

The method keeps the stream that it was built with as the default of `rng`. A call that gives neither a stream nor a generator starts from that stream again, so every such call draws the same numbers. Give each step of a chain its own stream, `transition!(prepared; rng = random_stream(seed, t, 0))`.

`transition!(prepared, generator)` with a Julia generator takes one key from it for the step. An error in the other inputs is found first and leaves the generator as it was.

## Draws in the body, in a loop and in a branch

A draw can stand anywhere in the body. This is the HMC step with each draw where it is used; a caller can repeat it with the same stream, and cannot supply the momentum itself.

```@eval kernels
code("examples/random_draws.jl"; from=r"^@kernel hmc_in_body!", to=r"^end$", limit=13)
```

`_from_usable_point` and `_proposal_log_acceptance` are the package's own: the refusal of a start that no chain leaves, and the rule by which every sampler here takes a proposal ([Hamiltonian Monte Carlo](samplers/hmc.md) shows it).

Two draws in one call come in Julia's order: the arguments from left to right, and those after a `;` last. In `f(randn(rng); scale=randn(rng))` the first number is the positional argument's.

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

"Leaf choice, doubling 3, leaf 5" is draw 5 of the stream that the purpose 2 and the doubling 3 give. The stream's counter plays no part in these draws. NUTS draws this way from one integer for each chain: see [No-U-Turn sampler](samplers/nuts.md).

## What is the same on every target

Each draw is one equation of the method, over ReactiveKernels' counter-based draws (Threefry2x32 with 20 rounds). Compiled Julia, JAX and C++ are generated from that one equation.

- Uniform numbers, coins and indices have the same bits on every target.
- Normal and exponential numbers can differ in the last places, where a target rounds `log`, `sqrt` or a fused multiply-add differently. `test/random_draws.py` holds compiled Julia and JAX on the same processor to 8 units in the last place.
- The draws are not the numbers that Julia's own generators give for a seed.

## A `Float32` method

A draw is a 64-bit number. A vector of draws as long as a `Float32` vector is `Float32`, so that `randn(rng, length(x))` can stand where `x` stands: the normal numbers are the 64-bit ones rounded, and the uniform numbers are the 64-bit ones rounded toward zero, which keeps them between 0 and 1. `hamiltonian_monte_carlo` and `metropolis_hastings` with a `Float32` position and a stream draw this way. Their acceptance test compares the logarithm of the 64-bit uniform number.

The vector can be an input of the method or a vector that the method computes in the lines before the draw. The build chooses the type of a draw where it builds the draw. It has the type of an input by then, and for a computed vector it asks the lines before the draw. A draw as long as a computed vector so has the float type of that vector: `Float32` for a `Float32` vector, and 64-bit numbers for a `Float64` vector and for a vector of integers. `test/random_draws.jl` draws as long as a computed vector of each of the three, and holds those numbers from the interpreter and from compiled Julia. It also asks the build which draw it took, so that a build which did not find the vector's type fails the test. Up to 0.1.96 the build did not ask, and a draw as long as a computed `Float32` vector was 64-bit numbers.

A draw as long as a `Float32` matrix is a vector of 64-bit numbers, as it is for a `Float64` matrix, whether the matrix is an input or computed. Only a vector can stand where the vector of draws stands. `test/random_draws.jl` draws as long as a `Float32` matrix of one row and of several rows, given and computed.

Where the lines before the draw do not give the vector's type, the build takes a draw that converts its numbers when the method runs, to the float type of the vector's elements. That is the same rule: `Float32` numbers for a `Float32` vector, and the 64-bit numbers as they are for a `Float64` vector and for a vector of integers. No test has a method whose own draw gets there, so `test/random_draws.jl` calls the two updates of that draw by name, for a `Float32`, a `Float64` and an `Int` vector. One thing differs in that place: a `Float32` matrix gets `Float32` numbers there, since the build does not know there that it is no vector.

A draw written with its type, `rand(rng, Float64, length(x))` or `randn(rng, Float64, length(x))`, is a vector of 64-bit numbers for every `x`.

A JAX module of such a method runs without JAX's 64-bit mode and draws in 32 bits. Its coins and indices are Julia's, its uniform numbers are the 64-bit ones rounded toward zero, and its normal numbers agree with Julia's to `Float32` rounding. A transition whose acceptance probability lies within rounding of its uniform number can therefore decide differently in Julia and in JAX.

Such a module holds an integer in 32 bits, so a key beyond 32 bits cannot enter it as an integer. The key of `random_stream(seed, t, 0)` is such a key: it is `random_fold(seed, t)`, a full 64-bit number. It enters a 32-bit module as one of JAX's typed keys, made from the key's two 32-bit words, the high word first:

```python
bits = key % 2**64
typed = jax.random.wrap_key_data(jnp.asarray(np.array([bits >> 32, bits & 0xFFFFFFFF], dtype=np.uint32)), impl="threefry2x32")
```

`test/random_draws.jl` gives the `hmc` module two such streams and holds each step to compiled Julia's: the decision exactly, the position and the logarithm of the acceptance probability to `Float32` rounding. The stream that the step returns has to be the one it was given: its key as a typed key of the same two words, and its counter the one that compiled Julia returns. A stream whose key fits in 32 bits is given as a 32-bit integer there, as before. Up to 0.1.96 a 32-bit module refused a typed key: "ValueError: Cannot convert_element_type from key<fry> to int32". The step that reads the key out of the stream draws nothing, and ReactiveKernels hands a typed key on in such a step from its 0.2.345.

## Limits

- With a matrix as inverse mass, `hamiltonian_monte_carlo` factors the matrix in every transition to draw the momentum, as the draw at `transition!(prepared, rng)` does. A step with a stream allocates nothing in compiled Julia, for a diagonal inverse mass and for a matrix.
- A single draw is a 64-bit number whatever the method computes in. Convert a normal or an exponential number where a `Float32` value is needed: `oftype(x, randn(rng))`. Do not convert a uniform number this way. `oftype(x, rand(rng))` rounds to the nearest `Float32`, and every number from `1 - 2^-25` rounds to 1, so once in 2^25 draws the number is 1 and no longer inside (0, 1). Compare the 64-bit number as it is, as the samplers do, or take the number from a vector, `rand(rng, length(x))`, whose numbers are rounded toward zero and stay below 1.

```@eval kernels
files("The examples of this page" => "examples/random_draws.jl", "The draws" => "src/random_draws.jl")
```
