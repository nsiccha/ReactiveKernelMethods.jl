# ReactiveKernelMethods.jl

Write a sampler as Julia equations and control flow. RKM tracks which derived
quantities are current, schedules their evaluation, and emits a native Julia
transition and a JAX module. ReactiveKernels compiles each numerical recipe.

## Install

The package supports Julia 1.10 and later. It is not registered, and several
compiler dependencies use fixes on public forks, so an environment names them.

On Julia 1.12 with a registered Enzyme, a model whose log density has a loop
that reads the array of the pass before in another order, as
`v = view(v, length(v):-1:1) .+ 1`, gets a wrong log density and gradient
without an error. `CHANGELOG.md` names the versions, under 0.1.97.

**To use the package,** add it with those dependencies to an environment of
your own:

```julia
using Pkg
Pkg.activate("rkm-env")
Pkg.add([
    PackageSpec(url="https://github.com/nsiccha/LogExpFunctions.jl.git", rev="e6105c2f6238776e6e78883deea2820479eb267b"),
    PackageSpec(url="https://github.com/nsiccha/MutatingFunctions.jl.git", rev="5f87cfd65561ce9bfdd771f8b9dd75f82fd31457"),
    PackageSpec(url="https://github.com/nsiccha/ReactiveKernels.jl.git", rev="9d851c9999f1346d22f8209ae6960ec34d0d0bdd", subdir="packages/ReactiveKernels"),
    # For native Julia alone, omit both printer packages below.
    PackageSpec(url="https://github.com/nsiccha/ReactiveKernels.jl.git", rev="9d851c9999f1346d22f8209ae6960ec34d0d0bdd", subdir="packages/ReactiveKernelsCpp"),
    PackageSpec(url="https://github.com/nsiccha/ReactiveKernels.jl.git", rev="9d851c9999f1346d22f8209ae6960ec34d0d0bdd", subdir="packages/ReactiveKernelsJAX"),
    PackageSpec(url="https://github.com/nsiccha/SpecialFunctions.jl.git", rev="dogfood"),
    PackageSpec(url="https://github.com/nsiccha/Treebars.jl.git", rev="d0d1b3925d5e7a02f37a364b83ba9ec5a33087e4"),
    PackageSpec(url="https://github.com/nsiccha/OutputSignatures.jl.git", rev="3c8788e3aaed0a7b2ad2c73181e5af6bbb4e0b3b"),
])
Pkg.add(url="https://github.com/nsiccha/ReactiveKernelMethods.jl.git")
using ReactiveKernelMethods
```

This lists the unregistered transitive dependency OutputSignatures explicitly;
with the Pkg of Julia 1.12 or older, `Pkg.instantiate()` alone does not
discover its source from ReactiveKernels.
Keep both printers at the same commit as ReactiveKernels. This recipe selects
ReactiveKernels 0.2.555, ReactiveKernelsCpp 0.1.45 and ReactiveKernelsJAX 0.1.82.
Load the printer for the language you want. From 0.1.103, add
`using ReactiveKernelsJAX` before the first JAX export, including BRM exports
and GPU fits that generate code. The printer can load before or after
ReactiveKernelMethods. Native sampling and running existing Python modules
need neither printer. For C++ exports, write `using ReactiveKernelsCpp`
([Portable C++ and C](#portable-c-and-c)).
The resulting Manifest records the resolved versions.

From 0.1.97, `Pkg.add` precompiles Julia sampling with the No-U-Turn Sampler
(NUTS). Generating JAX code for the first time in each process can take
minutes. In a test with 100 coordinates, loading the package, preparing the
warm-up and generating its JAX code took about four minutes in total.

To precompile **both Julia sampling and JAX generation**, install
ReactiveKernelsJAX as above and add these lines to
the active project that names ReactiveKernelMethods (`rkm-env/Project.toml`
above) and start a fresh Julia session.

```toml
[preferences.ReactiveKernelMethods]
nuts_workload = true
```

Julia precompiles the printer workload in an extension. In a fresh
session, load both packages to use that image. It covers NUTS and warm-up
code generation. Generating Pathfinder start files still takes time on
first use. See [Development](#development) for memory costs and the other settings.

**To work on the package,** clone it and give the same commands in the clone,
with `Pkg.activate(".local-env")` and, in place of the last `Pkg.add`,

```julia
Pkg.develop(path=".")
```

Run the core examples with `julia --project=.local-env`. The larger `test/`
environment additionally loads optional integrations and their fork sources
from its Project file. A clone or an unpacked source tree precompiles only
the small driver by default, since every edit can rebuild the image. The
same setting in `.local-env/Project.toml` enables both workloads there too.

Python emission is optional. To execute the emitted examples, use a Python
environment with JAX and NumPy; the tests also need BlackJAX, ODE examples Diffrax,
and fit diagnostics need `python/requirements-fits.txt`. Select that interpreter
with `RK_JAX_PYTHON` when a Julia test launches Python. CUDA execution needs a
CUDA-enabled JAX installation. Core Julia compilation needs no Python or GPU.

When importing bundled Python helpers or emitted modules, start Python with
`-B` (for example, `python3 -B`) or set `PYTHONDONTWRITEBYTECODE=1`
before starting it. This keeps `__pycache__` out of installed Julia package
trees. In an existing interpreter, set `sys.dont_write_bytecode = True` before
the first bundled import. Setting it inside the imported module is too late
to protect that module itself. RKM's standalone drivers set this policy at
startup; from RKM 0.1.35 the PythonCall bridge also sets it before adding
package paths and keeps it active for later imports in that interpreter.

## Author a sampler

RKM needs ReactiveKernels 0.2.555 or later in the 0.2 series. The recipe above
names its commit.
In a pure `@kernel`, define names before use and give each new value its
own name. When `energy = potential(q)` already defines `energy`, write
`@recipe (energy, force) = joint(q)` to offer a second way to compute it.
Ordered updates such as `leapfrog!` below still allow reassignment.

The phase point defines its Hamiltonian and its two derivatives. The integrator
reads those fields as it updates momentum, position and momentum. A separate
method repeats the same step for a runtime number of iterations. This example
uses a unit mass and a harmonic potential.

```julia
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using LinearAlgebra: dot

# Unit mass and a standard normal target.
@kernel harmonic_phasepoint(q, p) = begin
    dham_dpos = q
    dham_dmom = p
    energy = (dot(q, q) + dot(p, p)) / 2
end

@kernel leapfrog!(point; dt) = begin
    @. point.p -= (dt / 2) * point.dham_dpos
    @. point.q += dt * point.dham_dmom
    @. point.p -= (dt / 2) * point.dham_dpos
end

@kernel integrate!(point; dt, steps) = begin
    for _ in 1:steps
        leapfrog!(point; dt)
    end
end

function harmonic_trajectory(q, p, dt, steps)
    compile_state_transition(harmonic_phasepoint, integrate!, (; q, p, dt, steps);
        outputs=(:q, :p, :energy))
end

sampler = harmonic_trajectory([0.25, -0.5], [1.0, 0.0], 0.1, 4)
prepared = prepare_julia(sampler)
draw = transition!(prepared)
using ReactiveKernelsJAX
write("harmonic_trajectory.py", jax_source(sampler))
```

`run!(sampler)` interprets the same definition. Inspect the emitted Julia
loop with `julia_expr(prepared)`. The runnable example writes both generated
sources to the specified directory.

```sh
julia --project=.local-env examples/authored_leapfrog.jl /tmp/rkm-trajectory
```

```python
import jax, jax.numpy as jnp
from harmonic_trajectory import transition

jax.config.update("jax_enable_x64", True)
q, p, energy = jax.jit(transition)(
    jnp.array([0.25, -0.5]), jnp.array([1.0, 0.0]), 0.1, 4)
```

Put the output directory on `PYTHONPATH` to import the module. Its `INPUTS`
and `OUTPUTS` give the positional order. A numeric function captured by
ReactiveKernels can be emitted with the method. For an external model, supply
a callable and a result shape example, then bind its JAX implementation by
name before JIT compilation. Sampler construction never calls the model.

A module's runtime checks (an index outside an array, the logarithm of a
negative number) raise through a host callback, and `jax.jit(transition)`
compiles the function. Under your own `jax.vmap`, JAX runs both arms of a
`jax.lax.cond` and the finished lanes of a `jax.lax.while_loop` for every
chain, so such a check can raise for a chain that never took the branch. To
map a module over chains, emit it with `runtime_checks = :checkify` and use
`python/rkm_checks.py`, which the module imports (put this repository's
`python/` directory on `PYTHONPATH`):

```python
from rkm_checks import compiled, lanes

step = compiled(lanes(module.transition))  # in place of jax.jit(jax.vmap(module.transition))
```

A failed check is then a `jax.experimental.checkify` check, which belongs to
the chain that ran it, and the call raises it on the host as checkify's
`JaxRuntimeError`. That is a `ValueError`, also where a direct call of a
default module raises `IndexError`. Plain `jax.jit` of a function that runs
a check is refused by JAX with `Cannot abstractly evaluate a checkify.check`;
a function that runs none compiles as before. `jax_source`, `jax_kernels` and
`jax_nuts_source` take the keyword; the default is `:raise`.

On a graphics card every check of a `:raise` module is a wait for the host, in
each step of a compiled loop. `runtime_checks = :debug_check` leaves the checks
out of the compiled program: `jax.jit` and `jax.vmap` compile the module as if
it had none, and a failed check goes unnoticed. The numbers are those of the
other two modes. What the default refuses and such a module does not, under
plain `jax.jit`: an index outside an array, which reads another entry, and for
NUTS a transition number below 1, whose draws repeat those of the step-size
search. So count the transitions from 1, and collect the checks once, for
example in the first step of a run:

```python
from jax.experimental import checkify

step = jax.jit(jax.vmap(module.transition))                        # checks nothing
checked = jax.jit(jax.vmap(checkify.checkify(module.transition)))  # returns (error, result)
```

`error.get()` says what failed and in which chain (`at mapped index 0`, counted
from 0), or is `None`, and `error.throw()` raises it without the chain. Collect
inside the map, as here: around it JAX reports branches that no chain took. The
fit drivers in `python/` refuse a module of this mode.

The host also tests every loop and every `jax.lax.cond` of a program on a
graphics card, unless XLA records them as part of one CUDA graph. Ask for that
where you compile:

```python
step = jax.jit(jax.vmap(module.transition), compiler_options={
    "xla_gpu_enable_command_buffer": "FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL",
    "xla_gpu_graph_min_graph_size": 1,
})
```

Give the options to the outermost `jax.jit`, and map over two chains or more. The
fit drivers in `python/` set them for their rounds, and never for a round of one
chain: an old note says that such a program can corrupt a result there. We have
not seen that, and one short comparison does not rule it out. They took 30 to 51 percent off the time of a whole NUTS
transition, for 1 to 1,024 chains. For one leapfrog step inside a compiled loop
they took 13 to 27 percent off that of a `:debug_check` module. The results were
the same bits. That was one card (RTX 5060 Ti) and a cheap target; an expensive
target gains less.

XLA also times several forms of some operations when it compiles for a card, and
keeps the fastest. So one program can give another last digit, for example of a
log density, when another process compiles it. The option
`"xla_gpu_autotune_level": 0` leaves the timing out.

Where chains differ in the condition of a `jax.lax.cond`, `jax.vmap` first
copies everything that an arm reads once per chain, also the data of a target
that all chains share. A resolved module of `:checkify` therefore writes a
branch that evaluates the target as `rkm_checks.guarded(condition, yes, no)`.
It gives the same results up to rounding and keeps one copy of what the chains
share. A module of the default `:raise` keeps `jax.lax.cond`, and so copies.

For a state that owns its update methods, define those methods inside its
`@kernel` and select the entry by name, for example
`compile_state_transition(state, :step!, inputs; outputs)`. Update methods
support field and tuple assignments, named helper calls, `if`, `while`, and
counted `for` loops. The examples below use this form for their acceptance
and stopping rules.

What a definition under this package's `@kernel` is follows from one rule,
and a method's name says what the method does:

- **A definition with methods is a state**, also when none of its methods
  changes it. A definition without methods is a kernel of ReactiveKernels,
  as `harmonic_phasepoint` above, and a definition named with a final `!` is
  a free update, as `leapfrog!`.
- **A state or free update checks each expression where it occurs.** For
  example, a `let` can supply the right side of an assignment. A `let` in
  an index is refused. For `y = w[let i = n; i end]`, write
  `j = let i = n; i end` and then `y = w[j]`, with a new name `j`. Keep
  the calculation inside any branch that guards it and preserve the order
  of reads, writes and draws. Names, storage and shapes have their own
  checks. Pure kernels follow ReactiveKernels' syntax rules.
- **A method named with a final `!` changes the state.** A name it assigns
  is a field of the state unless it is an argument or a declared local.
- **A dotted assignment fills its destination.** In `M[:, k] .= next!()`,
  Julia selects the column before calling `next!()`. Even if the call changes
  `k`, its result fills the original column. A single number fills every
  entry and each entry keeps its type. In `M[:, k] = next!()` the call runs
  first and must supply a replacement column. For a vector, use `w .= 4.0`
  to fill it. The build refuses `w[:] .= 4.0`. To fill a matrix `M` in
  column order from a vector `v` with one value per entry, write
  `M .= reshape(v, size(M))`.
- **Where you put the index matters.** With ordinary matrices,
  `(c ? M[:, 1] : w) .= next!()` fills a copy of the column when `c` is
  true. The call still runs once and the fill leaves `M` alone. When `c`
  is false the result fills `w`. To change the first column of either `M` or
  `N`, write `(c ? M : N)[:, 1] .= next!()`.
- **When an assignment inside an expression is refused**, split the expression
  into statements in evaluation order. Keep the write inside the same branches
  and loops. For example, in `x = w[1] + (w .= 4.0; sum(w))`, save
  `before = w[1]`, then write `w .= 4.0` and `x = before + sum(w)`. If a
  choice selects the destination, account for both arms. A view or an
  adjoint can change the original array.
- **In either kind of method, `local a` gives this call its own `a`.** It
  can have a different shape from the state's `a`. The declaration covers
  its whole scope, even the lines above it. A `begin` or an `if` shares
  the enclosing scope. A loop body has its own scope. Assign the local on
  every path to a read. For example, `local a = a + 1` would read the local
  before assigning it. Other methods and an output named `a` still see the
  state's `a`. Use a plain name after `local`, as in `local a = v`.
- **The variable of a loop is the loop's own,** as in Julia. `for k in 1:3`
  leaves the state's `k` as it is, and so does an assignment to `k` inside
  the loop. What the loop calls reads the state's `k`, and so does an
  equation. Hand the variable over where a call needs it, as in `add!(k)`,
  and assign it to a name of the state, as in `last = k`, to read it after
  the loop.
- **A method without `!` returns its value and changes nothing but a stream
  that it draws from.** It can hold a loop. The names it assigns are its own,
  one set for each call. To reuse the name of a state input or equation,
  declare it with `local`. A plain assignment to such a name is refused
  because it would leave the state's value unchanged. A name that only methods
  with `!` give may be the method's own too, and the state's value of it
  stays. A read of such a name before its first assignment is refused. So is a
  method that writes a field of the state, an entry of an argument
  (`v[1] = x`) or a field of a stream (`rng.counter = 0`), also through a
  routine it calls. It may give an argument another value, as
  `r = (; r..., counter=0)`, and the caller's stays as it is. It may draw,
  `noise(rng) = randn(rng)`: `randn(rng)` has no `!` either. A call of such a
  method that stands alone as a statement and changes nothing, no stream
  either, is refused: use what it returns, or give the method a name with `!`.
  So is one that stands alone while the method assigns a name that the state
  has.
- A method without `!` can be the entry of `compile_state_transition`. Its
  outputs are what it returns and the values that the state has. A name that
  it assigns and does not return is no output.
- What a name holds has names of its own in the method. `inner_total` is
  `total` of the state held as `inner`, and `z_position` is `position` of the
  phase point or named tuple `z`. Use such a name in `outputs`, and in the
  inputs to carry the value. A text that assigns `inner_total` as a value of
  its own is refused, because the two would be one. Write
  `inner.total = ...` to change what `inner` holds, or use another name. An
  input `n` that the line of the held state does not give is the text's own
  `inner_n`, which the text may assign.
- A method is written `name(args) = ...` or `function name(args) ... end`. A
  return type or a `where` in its signature is refused with the reason: a
  result has the type its equations give it for the example the method is
  built from.
- A state is no kernel object of ReactiveKernels. Write a kernel object whose
  inner methods are its endpoints with `ReactiveKernels.@kernel`. Calling a
  state as a function, or giving it to `PureKernel`, `invoke_kernel` or
  `bindings`, is refused with this rule.
- A `begin ... end` among the statements of a body is read as its
  statements, as in Julia, where a block opens no scope. A method or an
  equation in one stands in the body, and a method whose body ends in one
  has the value of the block's last expression. A body that is filled with a
  quoted block of methods, as in `@eval @kernel name(x) = $BLOCK`, defines a
  state.
- A method stands among the statements of the body. One under an `if`, in a
  `let`, in a loop or behind a macro is not looked for, and the definition
  is refused with the method and the place. A docstring before a method is
  allowed, also one written with `@doc`: the method is read without it, and
  its text is dropped. A body of one statement may define a function for
  that statement's own use, as a helper that an arm of an `if` calls; a
  function there that nothing in the statement reads is refused. A
  `@node(...)` that is the last statement of a body of several statements
  has the same rule where no method stands among those statements. In a
  state a function behind `@node` is refused, read or not.
- Every name that a method calls is defined by the time the method is built:
  in the module, also below the text, in `bindings`, or as a method of the
  state. A call of any other name is refused with the update, the statement
  and its line.
- An argument of an update means what it means in Julia. A write into an array,
  as `x[i] = v`, `x .= v` or `copy!(x, v)`, reaches the caller's array. An
  assignment to the name, as `x = 2 .* x` or `x += 1`, gives the name a new
  value, and the caller's stays as it is. An update that assigns the name and
  then neither reads it for anything else nor returns it is refused when the
  method is built.
- An update works on a copy of the array where it both writes into the array and
  gives `x` or the caller's name another value, and where an equation of the
  state gives the array. The method is then refused if a line reads the array
  under the one name after a write under the other, or if the caller gets it back
  without the write. Return the new value (`x = add!(x, y)`), use the caller's
  name in the update, or hand the update the state and write through a dot
  (`s.x = ...`, `s.x[i] = ...`). Hand over `copy(x)` where the caller's array is
  to stay.
- In an update, `z = y` gives `z` a copy of the array, and so does a field of a
  new named tuple, as `a` of `(; a=y)`. In Julia both names are one array. So a
  method is refused when it is built where a line writes into one of the two, as
  `z .= 2 .* z` or `z[1] = 0.0`, and a later line reads the other one or the
  caller gets it back. Write `z = copy(y)` where `z` is to have its own array, and
  write into `y` itself where both are to change. The same holds for `y'`,
  `transpose(y)` and `vec(y)`, for a choice, as `c ? y : w`, for a `let`, as
  `let v = y; v end`, for a field of a named tuple that one of these makes, as
  `c ? (; a=y) : (; a=w)`, for an equation of the state, as `e = y`, for a named
  tuple with two names, and for an argument that the call leaves out and whose
  default names the value. A second name that is only read, or that is read before
  the write alone, is right as it stands. `copy!(z, q)` between named tuples gives
  each field of `z` a new value, and does not write into the array that the field
  had.
- A random stream with two names, as after `other = rng`, is one stream in Julia.
  A method that draws from one of the names while the stream has both, and uses
  the other one, is refused, also where it uses that one only before the draw.
  Draw from `rng` throughout, or write `other = copy(rng)` for a second stream
  that gives equal numbers on purpose. After `rng, mate = mate, rng` each stream
  has one name again. The counter alone, `rng.counter`, is a number: it can be read
  under either name before the first draw, also in the line of the draw, as in
  `other.counter + randn(rng)`. A method that reads it under the other name after
  the draw is refused.
- In `for q in eachcol(A)` and `for q in eachrow(A)`, `q` shows a column or a row
  of `A`, as in Julia: `q[1] = 0.0`, `q .= x` and `copy!(q, x)` write into `A`. A
  method is refused when it is built where a write would be missed: where an
  update that is given `q` writes into it, where a second name of `q` is written,
  and where `q` is read after a write into `A`. Go over the numbers there: in
  `for k in axes(A, 2)`, take the column with `q = A[:, k]` and put it back with
  `A[:, k] = q`.
- A loop goes on over the array that it began with, as in Julia, also after the
  body gives the name of that array another value, as `v = 2 .* v` in
  `for x in v`. Where an update that the body calls does that, the method is
  refused. Write `rounds = copy(v)` before the loop and go over `rounds`.
- The build does not see a second name in three places: where a function of Julia
  gives back the very array that it was given, as `same(y) = y`, or one of the
  named tuple that it was given, as `first_field(z) = z.p`, where a name lasts
  from one method of a state to the next, and in an entry of a bank or of a tuple
  of named tuples, as `row = rows[i]`. Write `copy` there if one of the two is
  written.
- A named tuple, a random stream or a state that is handed whole to an update is
  the caller's own. `copy!(r, q)` gives the caller's the whole value,
  `r.counter = 0` writes its field, and a random stream moves with each draw. An
  assignment to the name of a named tuple or a stream, as
  `r = (; r..., counter=0)` or `r = q`, gives the name a new value, and the
  caller's stays as it is. What the update does to `r` after that line, it does
  to the new value.
- An update that writes a field of such an argument, copies onto it or draws from
  it, and gives the name another value in a later line, is refused when the method
  is built. So is an assignment to the name of an argument that holds a state.
  Give the new value a name of its own there, as in `moved = (; r..., counter=0)`.
- If the update gives the caller's own name another value, as
  `d = (; d..., low=1.0)` in an update that is called as `act!(d)`, its argument
  stays what the call gave, as in Julia. So does `p` in `act!(p; a=p)`, where
  the call itself made the value and a line assigns `a`. An update that also
  writes into one of the two is refused there.
- In Julia an argument keeps the value of the call where a later line gives the
  caller's name another one. Two arguments cannot do that yet, and a read after
  such a line is refused when the method is built. One holds a state whose name
  the update gives another state: `q.u` after `inner = other`, in an update that is
  called as `act!(inner)`. The other is a named tuple that an equation writes out,
  as `e = (; a=total, k=x)` with `total = sum(w)`: `r.a` after `w[1] = 9.0`, in an
  update that is called as `act!(e)`. Read the field in a line before, as in
  `before = r.a`, or call `act!(copy(e))`. A write into a field of a state is no
  such line: `q.total` after `inner.u = 5.0` follows the state, as in Julia.
- `copy!(to, from)`, `copy!!(to, from)` and `copyto!(to, from)` between two
  named tuples of values take the same fields: with other fields the copy is
  refused when the method is built. Where one of the two is a state, the copy
  takes the fields that both have: what an equation of `to` gives follows the
  copy, the other inputs of `to` stay as they are, and a field that `to`
  lacks is not copied. A state is here a state that the text holds, as in
  `gate = switched(...)`, a phase point, for which the method is given a
  kernel, a group that names results of such a kernel, and a named tuple of
  which the equations of the state give a field. A named tuple that an
  update makes with `(; ...)` is one of values, and so is a copy of it under
  another name: a field of it that an equation of a state gave keeps its
  value where another field is written. A copy of a state, as in
  `y = copy(x)`, is a state of the update's own: a field of it that has an
  equation follows a write to the copy's inputs, and `x` stays as it is. A
  state that stands whole in a named tuple, as in `t = (; part=x)`, is such a
  copy too, and `y = c ? x : w` between two states of one kind gives a state
  as well. Each input of the copy is a value of its own, also one that `x` was
  given from an equation. Where `x` was given one quantity for two inputs, as
  in `x = state(a, a)`, a read of what its equations make of them is refused
  after a line has given one of the two another value: the equations do not
  know which is which. In two places a name gets the values of a state and
  not its equations: what a function makes of a state is one value, also where
  it gives the state back, and `y = x` keeps the equations of `y` where `y`
  held a named tuple or a state of another kind. A read of a field that the
  equations of `x` compute is refused there after a write to an input, unless
  a line gives the field its value too. Between states of two kinds
  `copy!(to, from)` leaves out what an equation of `to` gives.
  An assignment gives a name the whole of the other value, so
  `to = from` between a state and a value with other fields is refused, in
  words that name the copy. A name that a free update assigns is its own,
  as is one that a method without `!` assigns, and takes another named tuple
  as in Julia: from the line on it stands for the new one, and a read of a
  field that the new one lacks is refused. Under a condition or in a loop
  that the run decides it takes the same fields only. So does a name that a
  method with `!` assigns, which is the state's. A name that holds one value,
  as what a function returned, takes no named tuple under such a condition.
  And a name that holds a named tuple takes no one value: give what the
  function returned a name of its own, and write the fields, as in
  `t_made = moments_of(x)` and `t = (; mu=t_made.mu, n=t_made.n)`.
  The fields of what a function of `bindings` returned are known from `hints`
  alone, and an input that shares the value's name does not say them.

A method is built for the example it is given. Where its text asks
`isnothing(x)` or `x === nothing`, `x isa T`, or compares `size(x, d)` or
`length(x)`, the build decides the branch for that example and builds only
the chosen arm. A field of a state that the text holds can be asked in the
same way, as in `isnothing(inner.centering)`.
`program_text` prints each such decision as `holds at entry: ...`, and every
way of running the method refuses inputs that decide it the other way (a
`DimensionMismatch` for a size, an `ArgumentError` for a type). Build one
method for each case, or test a number the method is given as an input. A
method of NUTS asks the range of its depth limit in the same places
(`holds at entry: max_depth in 1:62`). JAX asks a number only where it knows it
while it traces: a limit among the arguments of `jax.jit(module.transition)` is
not asked.

Every other `if` is a branch on every target, and under `jax.vmap` a branch
runs both arms for every chain. Where statements change no result when a
condition is false, and are skipped only to save work, say so:

```julia
if only_saves_work(height > 0)
    turned = turned | turns(a.v_first, b.v_first, a.rho .+ b.first) | turns(a.v_last, b.v_last, a.last .+ b.rho)
end
```

| Target | What it does with the guard |
| :-- | :-- |
| Compiled Julia (`prepare_julia`) and the interpreters | Tests the condition and skips the statements. |
| Native execution, C, C++ and WebAssembly from `resolved_kernel` | Test the condition and skip the statements when it is false. |
| Emitted JAX (`jax_source`, `jax_nuts_source`) | Runs the statements always. The module has no branch for the guard. |
| JAX from `resolved_kernel` | Takes the first arm for a dynamic condition. A static condition can select its arm when tracing. |
| `resolved_procedure`, including procedures cut at a model call | Keeps the statements without the test on every target. |

Statements that call a kernel no target sees into (a `BlackBoxKernel`, as a
rule the model), or that write what its value depends on, are the exception:
every target tests such a guard as an ordinary `if`. Run always, they would
cost a call of that kernel at every pass. That is what the branch saves for
one chain, in C, C++ and WebAssembly, and in a kernel that is cut at the call
so that chains wait for the model together. Under `jax.vmap` the kept branch
runs both arms as any branch does: there it saves no call, and costs no more
than the text without the word. `program_text` says on the line of each
guarded branch which of the two it is.

The claim is the author's, and no emitter can check it. Check it in your own
tests: `check_only_saves_work(program, entry values...)` runs a scheduled
program in the interpreter with the guards tested and with their statements
run always. It returns the outputs that are not the same bits (`differ`) and
how often a guard was false (`skipped`); the claim held on those values when
`differ` is empty, and was exercised when `skipped > 0`. For a transition `s`
of `compile_state_transition` call
`check_only_saves_work(s.program, (s.inputs[n] for n in s.program.inputs)...)`.
The printed program marks the branch, and `check_program` holds that nothing
but the guard's own `if` reads its condition. Statements whose results agree
only to rounding are not this construct: write an ordinary `if`, which every
target tests. The statements must also be able to run where the condition is
false: an index out of range or a check that fails there is an error on the
targets that run them always, and `check_only_saves_work` then throws instead
of reporting. The form is fixed: no `else`, no `return`, `break` or `continue`
under it, the `if` is a statement and not a value, and no routine has the
name.

## Standard transitions

| Constructor | Target and update |
| --- | --- |
| `metropolis_hastings` | Log density and a Gaussian random walk, or a proposal returning the new position and the reverse-minus-forward log proposal density. An optional support test guards the target. |
| `hamiltonian_monte_carlo` | Joint log density and gradient, a diagonal or dense inverse mass, and a fixed number of leapfrog steps. |
| `riemannian_hmc` | Joint target and position-dependent mass with its derivatives. Generalized leapfrog solves the implicit momentum and position updates, then checks the reverse trajectory before accepting. |
| `reactive_nuts_method` | Fixed-metric NUTS with the DynamicHMC or BlackJAX stopping rule and optional leaf recording. |
| `lbfgs_method` | Joint log density and gradient. The maximum by L-BFGS: the two-loop recursion over stored pairs, a diagonal or scalar first inverse Hessian, and a step length that meets the sufficient-increase and the curvature condition by doubling and bisection. |
| `finite_start_method` | The same target. A start drawn uniformly around zero, again until the value and the gradient are finite there. |
| `pathfinder_method` | The same target. One path of Pathfinder: a Gaussian at every iterate of the L-BFGS path, its ELBO from draws, and draws from the best Gaussian with their smoothed importance weights and resampled columns. |
| `pathfinder_start_method` | The same target. A start for a chain: a point and a first diagonal metric from the best of several Pathfinder paths, with a check of the draw and of the Gaussian. A start that was not found is a result, `usable = false`, and raises nothing. |
| `importance_resampling_method` | Log ratios of draws. Their Pareto-smoothed weights with the Pareto shape and the effective size, and systematic resampling with one uniform number. |
| `mclmc_method` | Joint log density and gradient. One step of microcanonical Langevin Monte Carlo: a position and a unit direction, a splitting from `SYMMETRIC_SPLITTINGS`, a partial refresh of the direction, and no accept step. The chain is biased by its step size. |
| `mclmc_tuning_method` | The same target. MCLMC's tuning as one call of three stages: the step size from the variance of the energy error per dimension, a diagonal scale, and the decoherence length from the effective sample size. |

```julia
using Random

joint(q, control) = (-dot(q,q) / 2, -q)
step = hamiltonian_monte_carlo(joint; position=zeros(3), step_size=0.2, n_steps=5,
                               cached=(0.0, zeros(3)))
p = prepare_julia(step)
rng = Xoshiro(17)
a = transition!(p, rng)
b = transition!(p, rng; position=a.position, logdensity=a.logdensity, gradient=a.gradient)
```

For fixed-length HMC, the four NUTS methods, L-BFGS, a finite start,
Pathfinder and MCLMC, a model kernel can supply the log density alone.
Give the builder `logdensity` and `ad_backend` in place of `value_and_gradient`.
The method differentiates in the position. A second input takes the model's
data as `control`. For NUTS, give it to the state or prototypes.

```julia
using ReactiveKernelMethods
using ReactiveKernels: @kernel
using DifferentiationInterface: AutoEnzyme
import Enzyme

@kernel quadratic(q, centre) = begin
    lp = -sum(abs2, q .- centre) / 2
    return lp
end
step = hamiltonian_monte_carlo(; logdensity=quadratic, ad_backend=AutoEnzyme(),
    position=zeros(3), control=ones(3), step_size=0.2, n_steps=5, rng=random_stream(17))
draw = run!(step)
draw.position, draw.gradient
```

A cached HMC step evaluates the target once per leapfrog step. Prepared Julia
steps borrow result arrays from two alternating buffers. Copy retained draws
when collecting a chain. To replay an HMC step on both targets, pass the same
momentum and acceptance uniform. Each constructor's docstring describes its
variates and cache inputs.

For Metropolis–Hastings and both HMC variants, supply a noise or momentum
vector with one element per position coordinate. The same rule applies to a
cached gradient. Julia checks these shapes on entry and generated JAX checks
them when tracing. Supply either an RNG or explicit variates on a call.
Julia rejects invalid entry arguments before drawing, so you can correct
the inputs and retry with the same RNG. A target or proposal that fails
after the draw can still advance the RNG.

Prepared ReactiveKernels calls use MutatingFunctions 0.1.16 or later for dense-array
addition and subtraction. Each workspace owns its kernel caches and retains
borrowed results in fixed-shape state buffers.
Caller inputs remain unchanged, and low-level `transition!` fills the
disjoint output destinations supplied by the caller.

`examples/samplers/` has one runnable Julia and JAX script for each of these
constructors, and `generated/samplers/` holds the Julia driver and JAX module
each one emits, beside its method and its scheduled program as text
([below](#read-and-check-a-scheduled-program)). After a change to an emitter
or to the scheduler, refresh them with

```sh
RK_JAX_PYTHON=python3 julia --startup-file=no --project=.local-env examples/emit_samplers.jl
```

`test/sampler_programs.jl` fails when a tracked program differs from what the
compiler emits.

## Read and check a scheduled program

`resolve_method` schedules a method: it decides which equation is evaluated
where, and returns every instruction in the order it runs. The method and the
scheduled program print as text, and the program can be checked without running
it. All three functions take a sampler transition such as `step` above, or a
`MethodSpec` and the `ResolvedMethod` made of it.

```julia
print(method_text(step))    # the quantities, their equations and the authored instructions
print(program_text(step))   # the scheduled program
print(program_text(step; layouts=true))  # include the type and size of each quantity
check_program(step)         # returns `step`, or raises a `ProgramCheckError`
```

The REPL displays a `MethodSpec` and a `ResolvedMethod` as the same text. The
scheduled program of `step` begins

```text
scheduled program: 21 instructions
  inputs: position, momentum, uniform, step_size, n_steps, inverse_mass, control, logdensity,
      gradient
  outputs: position, logdensity, gradient, accepted, log_acceptance, energy_error
  call sites: velocity 3, energy 2, finite_gradient 1, energy0 1, momentum 2, position 1,
      value_and_gradient() 1, gradient 1, logdensity 1, energy_error 2, log_acceptance 1, accepted 1
```

and its leapfrog loop reads

```text
  repeat n_steps times
    carried: position, momentum, gradient, #joint10
    merged: position, logdensity, gradient, energy_error
    body:
      update momentum = momentum .+ (step_size / 2) .* gradient
      compute velocity = inverse_mass .* momentum
      update position = position .+ step_size .* velocity
      compute #joint10 = value_and_gradient(position, control)
      compute gradient = #joint10[2]
      update momentum = momentum .+ (step_size / 2) .* gradient
    finish:  # after the last trip, when n_steps > 0
      compute velocity = inverse_mass .* momentum
      compute logdensity = #joint10[1]
      compute energy = dot(momentum, velocity) / 2 - logdensity
      update energy_error = energy - energy0
    empty:  # when n_steps == 0
      update energy_error = energy - energy0
```

The first line counts the instructions; a branch or a loop counts as one, and
so does each instruction inside it. `call sites` lists every kernel with the
number of places that call it: `value_and_gradient() 1` is the target, called
at one place, in the body of the loop, which every trip runs. Where the first
trip runs other code than the later ones, the loop is headed `the first one
apart` and has both. A kernel with a name of its own is written `name()`, and
an equation appears under the quantity it computes. A scheduled program that is
much larger than its method shows in these lines.

A local of an update method is printed under its name in the source of that
method: `accepted` of `hmc!` above, and `z0_energy` for its `z0.energy`. In
the graph it is `#hmc!_13_accepted`. Where two quantities would read alike, as
the locals of a method that is called twice do, each keeps its name in the
graph, and `graph_names=true` prints every quantity under that name. A name
that starts with `#`, such as `#joint10`, was made by the compiler.

`compute x = ...` evaluates the equation of `x`, `update x = ...` gives `x` a
new value from a kernel, `copy` copies, and `set` gives a literal value. The
docstring of `program_text` explains every word of the text.

Both printers take `layouts=true`. An axis written as `size(position, 1)`
follows the input on each call. A number such as `4` is fixed. An
`unresolved` axis has only an example, for instance from a hint for an
opaque result. If JAX needs to reserve storage for it, export warns which
axis and which size the module will keep. Other axes can still vary.

A generated JAX module lists integer inputs needed for reserve sizes in
`STATIC_INPUTS` and integer fields in `STATIC_FIELDS`, when present. An
array's shape alone needs neither. For `STATIC_FIELDS = ("info.count",)`,
pass the count as a static argument and construct the record inside the
traced wrapper. This lets `x` change independently of the count.

```python
def call(count, x, *rest):
    return transition({"count": count, "x": x}, *rest)

step = jax.jit(call, static_argnums=(0,))
```

In `resolved_procedure`, a reserve can take an array's sizes from its axes
or from a matching value. A record is reserved as a whole. The
ReactiveKernels 0.2.555 interpreter accepts a record without sizes.
For a loop to carry a record with array fields, ReactiveKernelsJAX 0.1.82
needs an available record of the same layout (`like`). ReactiveKernels
accepts a Cholesky factor as an input and refuses a reserve for one.
The direct `jax_source(step)` printer can reserve both using the declared axes.

`check_program` follows every path through the program and runs no kernel. A
`ProgramCheckError` names the quantity, the place and the instruction of each
fault, for example `at program[6].body[3]`. The faults are

- a value read where it is not current, or has no value on a path;
- an output that is not current at the end of every path;
- a condition or a count tested before it is produced;
- a name the graph does not have;
- a `reserve` that takes its layout from a quantity without a value;
- a missing field or invalid array axis in a layout, a reserve with
  mismatched layouts, or an incompatible copy, condition or loop count;
- a cache flag that is true where its quantity is stale and can still be read.
  Where nothing reads the quantity any more, a wrong flag is not reported. The
  program then reads no stale value, but it can leave out an evaluation, and
  its result can differ from the method's: a later copy of fields that finds a
  field not current leaves it out, and the program computes the destination
  from its own equation.

`check_program(step; readonly=(:control,))` also refuses a write to a listed
input. `check_program(step; strict=true)` also refuses an instruction that
computes a quantity from its equation where a path arrives with it already
current. It lets one such instruction pass, the one the scheduler makes on
purpose: where a pure field is current on some paths only after a branch, the
scheduler computes the field again at a read that stands in no loop. That
costs one evaluation more at most for each later branch that reads it in one
arm, each time the program runs, and it keeps the scheduler from copying
everything after the first branch into both arms. `program_notes(step)` lists
these computations with their places; a field that is costly to evaluate is
better read before the branch that leaves it current on some paths only. The
strict check accepts the computation under the same conditions: a pure field
that holds what its equation gives on every path that arrives with it, an
instruction in no loop, and a path that arrives without the field. It reports
every other repeated computation: one in the body or the test of a loop, one
of a black box, and one that every path reaches with the quantity current.

The scheduler still makes an instruction that the strict check reports, in
three ways, and `program_notes(step)` lists each as `:reported_by_strict`. Two
are rules kept from 0.1.91, which compute a pure field again inside a loop.
After a loop on a Boolean that may make no round, a field that only a round
computes is computed at the next read, also where a round ran; inside another
loop that is one evaluation more for every outer round (NUTS computes
`velocity` so at two places). And a method with a loop that no copy sets apart
is scheduled with copies alone, which computes a pure field at every read
that finds it current on some paths only (the Riemannian sampler, at twelve
places, ten of them in loops). `test/sampler_programs.jl` holds both counts.
The third is rare: where the strict check
reports a computation that the scheduler made on purpose, the scheduler takes
it back, and if the method cannot be scheduled without it, the program keeps
that one evaluation in place of a refusal. The check also reports a
computation that is needed, because it cannot see what a method makes stale
with no instruction: an assignment of a quantity to itself, or a copy of
fields that reaches a field whose source is not current.

Inside a loop the new rule never computes a field again, because that would
be one evaluation for every round: there a copy answers the read, as before.
Two shapes of a round with a row of `k` branches after one another are
therefore still scheduled far larger than they are written. A pure equation
of what the round writes at its end, read only inside the arms of the
branches, gives `2(k+1)^2` instructions. An equation over what each arm
writes, read before the row and after it, gives `4 * 2^k + 7k + 5`
instructions, measured for one to six branches: 303 for six. Write such a
quantity as a stored field that a statement updates, and the program is as
large as the method. Outside a loop both shapes are that already. With a
black box in place of the first equation the program is large there too,
because a black box is never called again on purpose: `2(k+1)^2 - 1`
instructions outside a loop and `2(k+1)^2` in one. `program_notes(step)` says
when the program has more than four times the instructions of its method; for
a program of `resolve_method`, pass the method as
`program_notes(program; method)`.

`generated/samplers/methods/` and `generated/samplers/programs/` hold both
texts for every example, and the NUTS leaf step as `nuts_advance.txt`. The
script that writes them checks each program first.

## Documentation

The manual of the `master` branch is online at
<https://nsiccha.github.io/ReactiveKernelMethods.jl/>.

`docs/` shows each authored method beside its generated Julia and JAX programs.
Every excerpt, complete file and result on its pages comes from this repository
when the site is built, and the build stops on a stale program. To build it from
the consumer environment above, add the documentation dependencies:

```julia
using Pkg
Pkg.activate(".local-env")
Pkg.add([
    PackageSpec(name="Documenter", version="1.20.0"),
    PackageSpec(url="https://github.com/nsiccha/DocumenterVitepress.jl", rev="35f9df9da53662dfc20d7ee2f7dcc0d243e60073"),
    PackageSpec(url="https://github.com/nsiccha/NodeJS.jl", rev="0d6d10698fac72c61f7094bfbe4b65f67330d84c"),
])
```

Then, from the repository root, install the site's npm packages as
`docs/package-lock.json` names them, and build the site:

```sh
julia --project=.local-env -e 'using DocumenterVitepress; cd("docs") do; run(`$(DocumenterVitepress.npm_cmd()) ci --ignore-scripts --engine-strict --strict-peer-deps`); end'
julia --project=.local-env docs/make.jl
```

The build writes `docs/build/1/`; preview it with
`python3 -m http.server --directory docs/build/1 8000`. After a change of
`docs/package.json`, run the first command once with `install` in the place of
`ci`, and commit the new lock file with it.

The site is built at every push to `master` (`.github/workflows/Docs.yml`), in
an environment of its own that names no address a second time:
`julia --startup-file=no docs/environment.jl <directory>` reads the `[sources]`
tables of `docs/Project.toml`, of `Project.toml` and of the pinned packages and
builds the environment in `<directory>`. The two commands above, with
`--project=<directory>`, then build the manual in it. With `--pins` in the
place of the directory, the script prints each pin and the table it comes from
and builds nothing.

## Reactive state

A `MethodGraph` contains named source and derived `Quantity` values. A derived
quantity has ordered dependencies and either a `PureKernel` (a prepared RK
specification) or a `BlackBoxKernel` (one implementation per target).
`read!` computes only an invalid requested quantity and its dependencies.
`assign!` publishes a replacement and invalidates its transitive dependents.
Values passed in or read out are read-only; later updates do not overwrite them.

```julia
using ReactiveKernels, ReactiveKernelMethods

@kernel shift(x::Float64, control::Float64) = begin
    shifted = x + control
end
kernel = PureKernel(shift; have=(:x, :control), want=:shifted)
graph = MethodGraph([
    Quantity(:x), Quantity(:control), Quantity(:iterations),
    Quantity(:next, (:x, :control), kernel),
])
method = MethodSpec(graph, Repeat(:iterations, Assign(:x, :next)))
state = MethodState(graph; x=1.0, control=0.5, iterations=4)
run!(state, method)
read!(state, :x) # 3.0
using ReactiveKernelsJAX
write("method.py", jax_source(method))
```

`Sequence`, `Transition`, `Repeat`, `Choose` and `Publish` describe state updates and
control flow once. Native execution reads that definition; JAX emission lowers
it to explicit value/validity carries and `lax.fori_loop` / `lax.cond`.
Pure numerical code is emitted by ReactiveKernels. A black-box implementation
is imported from its declared Python module.

The graph above is made by hand. Over the graph of a method that a `@kernel`
text built, `MethodSpec` takes an instruction that writes the name an array's
number of entries comes from (`n` in `rows = Vector{typeof(x)}(undef, n)`) only
where the text has the same write: the build followed the length through the
instructions it was given. Write such a step as a method of the text and build
it together with the method.

The generated module's `initialize(**values)` needs every source value. It
computes missing derived shape/dtype prototypes once during setup, then marks
derived caches invalid. Supplying explicit prototypes avoids those setup calls.
For example, pass `next=0.0` with the three sources in the method above.
`jax.jit(module.run)` returns a new state without changing the input state.
`module.bind(name=callable)` replaces a declared black-box implementation before
compilation. It raises a `TypeError` for a name that the module does not take,
and says which names it takes. `module.BINDINGS` holds those names, as a tuple
of strings. Cache structures, shapes and dtypes must remain fixed during a run.

## Fixed-metric NUTS

`reactive_nuts_method` describes one transition with a pre-test expansion
loop, leapfrog updates and progressive proposal sampling. RK supplies the pure
numerical recipes. RKM schedules reads, publishes state and carries endpoint
values through loops. Use `:blackjax` for the BlackJAX stopping rule or
`:dynamichmc` for the full and cross-subtree checks used by DynamicHMC.

```julia
using ReactiveKernelMethods

target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> (-sum(abs2, q) / 2, -q)),
    jax=JAXBinding("rkm_nuts", "value_gradient"))
m = reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc)
entry = (; key=UInt64(17), position=[0.3, -0.2], control=(), step_size=0.25,
    inverse_mass=[1.0, 1.0], max_depth=5)
s = reactive_nuts_state(m; entry...)
run!(s, m)
read!(s, :position), read!(s, :n_states)
```

Pass a known `logdensity` and `gradient` together to reuse the initial target
evaluation. The method evaluates its joint target once per visited leaf.
With `record_leaves=true`, the first `n_states + 1` rows contain the starting
point and the visited leaves in evaluation order, including the proposal
probabilities after the last doubling. Checkpoints occupy one row per depth.
The optional recording arrays have capacity `2^max_depth`.

`resolve_method(m, s; outputs=nuts_outputs(m))` specializes to a state's
current valid values. `resolved_inputs(program, s)` packs them in signature
order. `resolved_kernel_sites(program)` shows each black-box call and its
enclosing branches and loops. For compiled Julia execution, build shape
exemplars with `reactive_nuts_prototypes`, call `prepare_julia`, and pass
the target separately as `oracle!(gradient_destination, position, control)`.
It writes the gradient and returns the scalar density. `julia_expr(workspace)`
returns the emitted driver.

For repeated transitions, prepare `template = NamedTuple{program.inputs}(prototypes)`
once. `resolved_inputs(template, (; key, position, logdensity, gradient))`
replaces those four fields and borrows the other values in signature order.
Hand the target over as it is:
`transition!(workspace, destinations, oracle!; inputs=args)`.

Julia compiles the transition once for a workspace's types, and for a new
`oracle!` only the call of `oracle!` itself: the workspace calls every function
through one signature. Up to 0.1.95 that took a handle,
`bound = bind_julia_oracle(workspace, oracle!)`, handed over in the function's
place. The handle is still there, for a caller who holds several targets and
hands them over in turn. Each call of the target is dispatched at run time:
about 65 ns for each gradient of an 8-coordinate Gaussian, and nothing that
showed beside the host's spread for a 56-coordinate panel model differentiated
by Enzyme. That was measured for 0.1.7
([the measurement and its conditions](benchmark/precompile/heldout/README.md)).

A warm transition allocates nothing for arguments of the prepared array types.
An array of another type, a view for one, is copied on each call, and the
target is handed the copy. A call with another function than the last allocates
once, 16 bytes for a closure over one value (`test/julia.jl`). The workspace
keeps the function that it was last handed alive, and two tasks never share a
workspace.

`specialize_julia_oracle(oracle!)` in the function's place has Julia compile
the transition for that function, as it did for every function up to 0.1.95.
Julia can then inline the target, and each new function costs the compilation
of the transition.

[`examples/samplers/nuts.jl`](examples/samplers/nuts.jl) is this first use
from the method to the result. From 0.1.95 the image of an installed package
holds the transition that the example runs: the NUTS workload makes the
example's call, under either stopping rule. Its types are a `Vector{Float64}`
position, a `UInt64` key, no control (`control=()`), the diagonal metric,
`gradient=:eval` and every output of `nuts_outputs(method)`. The number of
coordinates and `max_depth` are values of a workspace and not types, so they
can be any. A call with another control's type or another list of outputs has
its transition compiled at the first call, once for every target.

From 0.1.7, a downstream package can train this Julia sampler once in the same
way and use it with new callable types. Keep the model out of the control and
workspace types. Supply fresh or recomputed density and gradient inputs when
changing the target.
The [downstream package fixture](test/precompile_consumer/RKMSamplerConsumer/src/RKMSamplerConsumer.jl)
shows the two top-level precompile workloads. The first prepares the kernel
methods. The second prepares a workspace and runs the transition with a
stand-in target. Load the dependencies used in deployment before training,
and check the first call in a fresh process with the actual model stack.
From the repository root, run `julia --project=/path/to/resolved/env test/precompile_consumer/runtests.jl`
with an environment that includes this RKM checkout and ReactiveKernelsJAX. The [held-out model benchmark](benchmark/precompile/heldout/README.md)
measures model setup and the first transition separately for a Gaussian and a BRM panel.

Generate the BlackJAX-rule JAX modules in a directory of your choice with
`julia --project=.local-env examples/emit_nuts.jl /tmp/rkm-nuts`. Add that directory
and this checkout's `python` directory to `PYTHONPATH`.

```python
import jax
import jax.numpy as jnp
import nuts_blackjax_diagonal_float32_native_summary as module
from rkm_nuts import bind_nuts

def logdensity(q, control):
    return -jnp.vdot(q, q) / 2

q = jnp.array([0.3, -0.2], dtype=jnp.float32)
step = jax.jit(bind_nuts(module, logdensity=logdensity, max_depth=5))
draw = step(jax.random.key(17), q, logdensity(q, ()), -q, 0.25, jnp.ones_like(q))
```

Each call takes a fresh transition key and returns the retained state,
endpoint states and trajectory diagnostics. `jax.vmap` can batch independent
keys and states. For an uneven batch the returned leapfrog counts describe
each chain's logical trajectory. The longest-running lanes also determine
how much work the compiled nested loops execute.

### Portable C++ and C

From 0.1.37 (with ReactiveKernels 0.1.533 or later), the same transition is
emitted as one portable C++17 function through ReactiveKernels' record ABI.
The target must be a `PureKernel` (or a black box closed with
`bindings=(; name=PureKernel(...))`) and the randomness
`nuts_randomness(:injected_graph)` or `nuts_randomness(:stream)`, so emission
evaluates no target and draws nothing:

```julia
using ReactiveKernelsCpp   # the C++ printer, which ReactiveKernelMethods does not load
target = PureKernel(my_target; have=(:position, :control), want=(:logdensity, :gradient))
m = reactive_nuts_method(; value_and_gradient=target, rule=:dynamichmc,
    metric=:diagonal, randomness=nuts_randomness(:injected_graph))
source = nuts_cpp_source(m; exemplar...)   # exemplar: reactive_nuts_prototypes' keywords
header = nuts_cpp_header(m; exemplar...)   # C declarations for the entry
```

From 0.1.99 every function here that writes C++ (`cpp_source`, `cpp_header`, the
`nuts_…_cpp_source` and `nuts_…_cpp_header` functions, and `wasm_sources`) needs
`using ReactiveKernelsCpp` once in the session. Without it the call stops before
any work and names the package.

The entry is `int nuts_transition(const nuts_transition_inputs*,
nuts_transition_outputs*)`. The caller supplies every variate in the key record
and owns every output buffer. With `nuts_randomness(:stream)` the entry draws
its random numbers itself, and the caller supplies two integers, the chain's
key and the number of the transition. The call checks shapes first: status 1 is
a shape error and status 6 a short output buffer, and a failed call writes no
output.

Some of these sources call [Eigen](https://eigen.tuxfamily.org), a C++ library
that consists of headers only. Give the compiler their directory
(`-isystem /path/to/eigen3`), or set the macro where the table names it:

| Metric | What the source needs |
|---|---|
| `:diagonal` | nothing |
| `:dense` with supplied variates, and `:lowrank` (segments) | Eigen's headers, or `-DRK_CPP_MATVEC_LOOP`, which runs the matrix products as plain loops |
| `:dense` with `nuts_randomness(:stream)` | Eigen's headers, also with the macro: it factors the metric in every transition |

A target with a matrix product or a factorization of its own needs them for
the same reasons.

`resolved_kernel(program, prototypes)` re-expresses any
`resolve_method` result as one RK `KernelSpec`; `cpp_source` and `cpp_header`
emit it the same way. `resolved_procedure(program, prototypes)` gives the same
method as ReactiveKernels' structured method form, with every unbound black
box left as an open call, for ReactiveKernels to cut, batch and print. RK's `benchmark/cpp_export/export.py` lowers the C++ to
plain C11; [benchmark/c_emission](benchmark/c_emission/README.md) drives and
checks that path. Initialization and warm-up are not emitted yet. The portable
runtime frees each loop iteration's dead arrays, so the peak memory of one call
grows with the tree depth and not with the number of visited leaves. By a probe
with ReactiveKernels 0.1.536 it grew by 12 (DynamicHMC) or 8 (BlackJAX)
position-length vectors per doubling, and each leaf made 34 to 40 short-lived
allocations ([its numbers](benchmark/c_emission/README.md)).

## Many chains on a device

`prepare_device` compiles a resolved method into ReactiveKernels'
device form and runs it for many chains at once, on a graphics card or on the
CPU. It is used as `prepare_julia` is for one chain, with every value under the
method's own name:

```julia
using ReactiveKernelMethods
using ReactiveKernels: @kernel
using ReactiveKernels.ProceduresDevice: keep!, kept
using KernelAbstractions: CPU

@kernel pulled(x, centre, rate) = begin
    moved = x .+ rate .* (centre .- x)
end
pull = PureKernel(pulled; have=(:x, :centre, :rate), want=:moved)
graph = MethodGraph([Quantity(:x), Quantity(:centre), Quantity(:rate), Quantity(:steps)])
method = MethodSpec(graph, Repeat(:steps, Transition(:x, pull, (:x, :centre, :rate))))
program = resolve_method(method; valid=(:x, :centre, :rate, :steps), outputs=(:x,))

device = prepare_device(program, (; x=zeros(2), centre=ones(2), rate=0.1, steps=5);
    chains=4, shared=:centre, keep=:x, backend=CPU())
keep!(device, :x, [0.0 1.0 2.0 3.0; 3.0 2.0 1.0 0.0])
failures = transition!(device, (;), (; centre=ones(2), rate=[0.1, 0.2, 0.3, 0.4], steps=[5, 3, 1, 0]))
all(iszero, failures) || error(device_failure(device, first(filter(!iszero, failures))))
kept(device, :x)
```

An array has the chains on its last axis. `shared` names the inputs that are the
same for all chains, such as a model's data, and `keep` the values that stay on
the device from one call to the next. A kept input has to be an output of the
program too, so that a call starts where the last one ended. Every chain takes
its own number of passes and its own branches.

`transition!` returns a number for each chain, 0 where it succeeded. Look at it
after every call: use no result of a chain that failed, and the others are not
touched by it. `device_failure` says what a number means. An error that a target
throws inside a kernel ends its chain alone on a back end, with the number -9. With ordinary
arrays and no back end it ends the call for all chains instead, as `log(-1.0)`
does, and no number says which chain it was; what the chains keep then has to
be set again. Return `NaN` or `-Inf` where a target has no value: that is a
result wherever the chain runs.

A method draws random numbers inside the kernel where it takes a stream
(`random_stream`) or makes one itself, or a NUTS method or a warm-up is built
with one (`nuts_randomness(:stream)`, `warmuphmc_randomness(:stream)`). Give
every chain a stream or a key of its own, never one in `shared`, and no number
there from which alone the method makes its stream. A NUTS method with a stream
counts a chain's transitions from 1, and a number below 1 is an error that its
kernel throws.

By default the gradient is evaluated inside the kernel.
`gradient = :eval => kernel` inlines a `PureKernel`, and
`bindings = (; eval = f)` calls a function that returns the value and the
gradient. A gradient that ReactiveKernels derives, by
`ad_value_and_gradient_kernel` with `AutoEnzyme()`, is taken inside the kernel as
well. `prepare_device` refuses a method with a black box that nothing answers.
One call is one launch, and the host waits for it, so resolve the method to a
whole transition, a segment or a round and not to one leapfrog step.

When a separate library evaluates the gradient, **opt in** to a host call
between launches. Name the target alone in `gradient`. For a NUTS segment
whose target `eval(position, control)` returns one pair, the call looks like this
on ordinary arrays.

```julia
device = prepare_device(program, prototypes; chains=6, gradient=:eval)
function supply!(((values, gradients),), (positions, controls), waiting)
    for s in findall(waiting)
        values[s], gradients[:, s] = value_and_gradient(positions[:, s], controls[:, s])
    end
end
failures = transition!(device, results, supply!, inputs)
```

Preparation measures one chain with the target's native function. Choose
prototypes that reach the target and create all arrays carried between launches.
Pass the state as inputs and results. A cut method cannot use `keep`.
The host waits at each batch of requests. The callback reads only the waiting
chains and must fill all their outputs before it returns. The buffers are
reused, so an unwritten value can be stale. Neither stale values nor `NaN`
automatically signal failure. Keep the inputs separate from the results.
If the callback throws, some results may already have been written. Discard
all results and failure numbers for that call and retry from the saved inputs.
See [the segment test](test/device/nuts_advance.jl) for a complete example.

For a graphics card, load its package, pass `to = CuArray` or its like, and give
arrays of that device. This package depends on no back end.

### A target outside the kernel

A target that cannot run inside the kernel, such as another package's gradient,
can stay outside it. Cut the method at the call: the kernel then returns where
the method would call the target, and goes on behind the call when it is entered
again. The method is written as for one chain. With `graph` and `pull` from
above:

```julia
using ReactiveKernels.Procedures: cut_at
using ReactiveKernels.ProceduresDevice: launch!

centre_of(x) = tanh.(x)
outside = BlackBoxKernel(:centre_of; native=NativeBinding(centre_of))
method = MethodSpec(graph, Repeat(:steps, Sequence(
    Transition(:centre, outside, (:x,)), Transition(:x, pull, (:x, :centre, :rate)))))
program = resolve_method(method; valid=(:x, :rate, :steps), outputs=(:x,))

form = resolved_procedure(program, (; x=zeros(2), centre=zeros(2), rate=0.1, steps=5))
device = prepare_device(cut_at(form.procedure, :centre_of), 4, centre_of, zeros(2), 0.1, 5)
answer!((centres,), (xs,), waiting) = for chain in findall(waiting)
    centres[:, chain] = centre_of(xs[:, chain])
end
moved = zeros(2, 4)
failures = launch!(device, answer!, zeros(Int, 4), (moved,),
    ([0.0 1.0 2.0 3.0; 3.0 2.0 1.0 0.0], [0.1, 0.2, 0.3, 0.4], [5, 3, 1, 0]))
```

`prepare_device` runs one chain to measure its storage, so give it arguments with
which the method calls the target. `launch!` calls `answer!` between two kernels.
It fills the results of the chains that `waiting` names, which wait for the call,
and all arrays have the chains on the last axis. Every chain makes the calls that
it makes by itself.

All chains stop at every call, and nothing stays on the device from one `launch!`
to the next, so let the target run inside the kernel where it can. If the method
writes slices of its arrays, as NUTS does, prepare
`Cut(cut, update_in_place(cut.procedure))`, both from `ReactiveKernels.Procedures`:
a slice is then written into its array, and the array is not copied for it.
`test/device/nuts_advance.jl` runs a segment of NUTS transitions this way, cut at
its gradient. For one chain, `ReactiveKernels.Procedures.run_cut` is the same loop.

## Convergence diagnostics and PSIS

Bulk and tail effective sample size (ESS), rank-normalized split R-hat and
Pareto-smoothed importance sampling (PSIS) are functions of the package: one
source that runs in Julia and that ReactiveKernels emits to JAX, portable C++
and WebAssembly. The ESS is the rule of MCMCDiagnosticTools 0.3.20, written
out in this package, with every lag summed. The R-hat is that library's too,
which is numpyro 0.22's `split_gelman_rubin` of the same scores. PSIS follows
arviz-stats 1.3's `psislw`. `test/diagnostics.jl`, and
`test/diagnostics_wasm.jl` for WebAssembly, hold them to those libraries'
recorded outputs: ESS and R-hat within 1e-9 of the larger of the
value and 1, PSIS within 1e-12. The ESS and R-hat are held natively on
eighteen cases of synthetic draws and on three more for the upper tail at a
draw, and on each target on the sixteen of them with at most 257 draws a
chain.

```julia
using ReactiveKernelMethods

# One coordinate: m chains of n draws, chain by chain in one vector.
bulk, tail, rhat = coordinate_ess_rhat(v, m, n)

# Every coordinate of saved draws: a coordinate a row, the chains side by
# side, `size(draws, 2) ÷ length(counted)` columns a chain.
counted = [true, true, false, true]                     # the chains that count
bulk, tail, rhat, finite = worst_ess_rhat(draws, counted, n)   # their first n draws

# The smoothed, normalized log weights of n log importance ratios, and the
# Pareto shape. `Inf` and `NaN` (always below 30 ratios) say that none was
# estimated, so ask `k <= 0.7` and not `k > 0.7`, which a `NaN` passes as good.
log_weights, k = psis_log_weights(log_ratios, n)
effective = kish_effective_size(log_weights, n)
```

- `worst_ess_rhat` returns the smallest bulk ESS, the smallest tail ESS and the
  largest R-hat over the coordinates. It reads only the first `n` draws of the
  chains that count, one entry at a time, so `draws` can be any
  `AbstractMatrix`, such as a lazy view over a longer history, and the working
  memory is that of one coordinate.
- A value that is not finite is reported as `finite == false` and not judged.
  Which chains count, how short a chain may be and what a non-finite value
  means are the caller's rules.
- An array holds its values in its first `n` entries, and `n` is a run-time
  number. Array sizes never depend on it, so one compiled JAX program serves
  every `n`.
- The values may be `Float32`. In Julia each is made a `Float64` where it is
  read, so the result is that of the same values as `Float64`. A JAX module
  emitted for `Float32` (`float_type = Float32`, which `jax_source` of an
  `ess_rhat_method` with `Float32` draws chooses) computes every float in
  single precision; the test holds its numbers within 1e-3 of the `Float64`
  ones. The method's module for `Float32` and the PSIS kernel's run without
  JAX's 64-bit mode. With that mode on the method's floats stay single
  precision, and `n` has to be a 64-bit integer.
- The rule of the ESS, for one coordinate. The draws of all chains are ranked
  together and the ranks made normal scores. Each chain is cut in two, and the
  middle draw of an odd length is left out. The autocorrelations of the halves
  are summed in pairs of lags: a pair counts for no more than the pair before
  it, and the first pair that is not above zero ends the sum. The result is at
  most `N log10(N)` for the `N` draws of the halves. The bulk ESS is that of
  the scores. The tail ESS is the smaller of those of two indicators: a draw
  at or below the 5% quantile, and a draw at or below the 95% quantile. A
  coordinate of fewer than ten draws a chain has no ESS, and the result is
  NaN.
- The last lag of the sum is an argument, `maxlag`, and by default every lag
  is summed, up to four below the length of a half. This default is not the
  library's, which sums to lag 250 at most:
  `coordinate_ess_rhat(v, m, n; maxlag = 250)` gives the library's default.
  For chains of at most 509 draws the two are the same.
- Two answers are not the library's.
  - A coordinate that never changes has no ESS and no R-hat (NaN), which is
    asked of the values before any arithmetic. The library gives NaN there
    too, unless rounding gives the copies a variance: for four chains of
    sixty copies of 0.3 its ESS of the values (`kind = :basic`) came out as
    8.66 with each chain cut in two and as 4.15 without, on the processor
    that recorded them.
  - Where the 95% quantile of all draws is itself a draw, that draw is at or
    below the quantile and counts for the upper tail. The library can leave
    it out. The quantile is a draw where the number of all draws less one is
    a multiple of 20, which takes an odd number of chains with an odd number
    of draws each: four chains never have it. The library marks a draw with
    Julia's `quantile`. In Julia 1.10 its position comes out a last place
    below the whole number at 55 of the 100 such totals up to 2001, 41 and
    61 among them, and its value is then mostly just below the draw.
    The lower tail is the same in both.
    The tail ESS is then that of another indicator. Recorded with the
    library under Julia 1.10.12: 51 here and 27 there, and 24 and 43, for one
    chain of 41 draws; 558 and 540, and 554 and 568, for three chains of 187
    (`test/diagnostics_reference_values_more.jl`).
    The difference is that of Julia 1.10. A later `quantile` (Statistics
    1.11.5) takes the position in one rounding, which gives the whole
    number, so the library marks the draw there as this package does; that
    was read and not run.
- arviz-stats 1.3.3 gives the same numbers within the test's tolerance where
  four things hold: ten draws or more a chain and an even number of them, a
  sum that ends by itself before the last lag, a coordinate that changes, and
  two chains or more for the R-hat. The test's table `ARVIZ_DIFFERS` names the
  six causes of another number, each with the cases that show it.
- Stan (as CmdStan 2.40 has it) and the paper of Vehtari, Gelman, Simpson,
  Carpenter and Bürkner (2021) are the design and not the numbers. By Stan's
  source, which was read and not run: it cuts each chain in two before it
  ranks the draws, where the library ranks first; it takes the upper tail as
  the draws at or above the 95% quantile, where the library takes those at or
  below it; and its sum has its own last lag. Nothing here is held to it.
- `effective_sample_size(Z, m, n)` is the sum alone, on the chains as they are
  given: it does not rank and does not cut, and it needs five draws a chain.
  `coordinate_ess_rhat` hands it the halves. `split_rhat(Z, m, n)` cuts the
  chains itself. Both take the values as they are given.
- Six names are exported: `coordinate_ess_rhat`, `worst_ess_rhat`,
  `effective_sample_size`, `split_rhat`, `psis_log_weights` and
  `kish_effective_size`. Each is a ReactiveKernels `@traceable` function, so a
  `@kernel` of your own calls it and emits with it:

  ```julia
  using ReactiveKernels: @kernel

  using ReactiveKernelsJAX

  @kernel smoothed(lr, n) = begin
      log_weights, shape = psis_log_weights(lr, n)
  end
  jax_source(smoothed; have=(:lr, :n), functions=(; psis=(:log_weights, :shape)),
      types=(; lr=Vector{Float64}, n=Int64))
  ```

- Their parts are documented and not exported; reach them as
  `ReactiveKernelMethods.<name>`: `prefix_sortperm`, `average_ranks`,
  `rank_normal_scores`, `normal_quantile` (Wichura's AS 241),
  `linear_quantile`, `chain_variances`, `chain_autocovariance`,
  `chain_autocovariances`, and for PSIS `psis_tail_length`,
  `generalized_pareto_fit` and `normalized_log_weights`.
- `ess_rhat_method` is the look at saved draws as a method, on the kernel
  `ReactiveKernelMethods.ess_rhat_point`. Its inputs are `draws`, `counted`
  and `n`, its outputs `ess_bulk`, `ess_tail`, `rhat` and `finite`. The
  examples give the sizes and the element type of `draws`:

  ```julia
  look = ess_rhat_method(; draws, counted)
  run!(look; n=100).rhat                                  # interpreted
  prepared = prepare_julia(look)
  transition!(prepared; draws=later, n=250).ess_bulk      # compiled Julia
  using ReactiveKernelsJAX                                # the JAX printer
  jax_source(look)                                        # as a JAX module
  using ReactiveKernelsCpp                                # the C++ printer
  cpp_source(look; name=:ess_rhat)                        # as portable C++
  ```

  A state of your own holds the kernel under a name in its equations,
  `look = ess_rhat_point(draws, counted, n)`, and reads `look.rhat`. The
  numbers are computed again only after `draws`, `counted` or `n` changed.
  It can also call `worst_ess_rhat` in an equation of its own,
  `look = worst_ess_rhat(draws, counted, n)`, and read `look[1]` to `look[4]`.
- What the method costs in Julia, timed once with version 0.1.96 on one CPU
  of a busy host, for 100 coordinates and 4 chains of 1,000 draws
  (`benchmark/diagnostics/time.jl`). Building the method took 4.2 s,
  `prepare_julia` 1.7 s and the first call 0.5 s: 6.4 s to the first result.
  These are the first of each in a new Julia process and include what Julia
  compiles then. The fastest of five later calls took 68.5 ms and allocated
  89 MB. The fastest of five calls of `worst_ess_rhat` on the same draws
  took 64.4 ms and allocated the same 89 MB. The method's kernel calls the
  function in one equation, and a compiled method runs such a call as the
  function is written. So in Julia the method is the function behind a
  call, and speed is no reason to take it in place of the function.

`prefix_sortperm(v, n)` is the stable order of the first `n` values:
`sortperm` of a copy in which every later entry is NaN, which ReactiveKernels
translates to JAX from 0.2.258 on. Equal values keep the order of the draws.
Ranks, quantiles, ESS and R-hat do not depend on the order of equal values.
PSIS does, in which of several draws with equal ratios receives which
smoothed weight: the earlier draw receives the smaller one, and of a tie
across the start of the tail the later draws are smoothed. arviz-stats
leaves that to numpy's `argsort`, which is not stable; the Pareto shape and
the weights as a set are the same either way.

The functions were moved from PreWarmupHMC with their arithmetic unchanged;
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) names the projects they
follow.

## Centring primitives

`centering_primitives()` provides prepared kernels for the map, inverse,
candidate observations, weighted centred moments, moment merging, losses and
selection. `jax_kernels(centering_primitives())` emits the same kernels as a
standalone Python module; `generated/centering_kernels.py` is checked in.

Controls use `0` for non-centred and `1` for centred. Locations and log scales
must be evaluated in the model frame, in dependency order for a hierarchy.
Selection minimizes finite position–gradient correlations and retains the
current control if every candidate loss is nonfinite. The accumulator counts
trajectory groups separately from observation weights; fewer than three groups
produce an unavailable (`NaN`) loss. No observations are silently filtered.

The losses match WarmupHMC's `candidate_scoring_losses` on identical weighted
observations. The candidate observations are those of a block with one cell;
a frame with larger blocks or with HSGP cells has its own leaf score (see BRM
integration).

## Quorum

A warm-up is a `QuorumMethod`: one chain's round, run in lockstep over a batch
of chains. `run!(states, method; min_completed)` runs rounds until
`min_completed` chains are admitted or none is active, then settles the rest.
Admission is WarmupHMC's
completion quorum (`completion_warmup_mcmc`, WarmupHMC 0.3.53), with its
defaults, which `CHAIN_VERDICT_DEFAULTS` names:

- At most 10 % of a chain's retained draws are divergent.
- Its step size is at least a tenth of the median of the siblings that keep
  draws.
- Its score is not both more than 25 nats and more than 4 combined standard
  errors below the reference. The score is the estimated log mass: the mean
  model-frame log density plus the sum of log coordinate standard deviations,
  corrected for slow mixing. The reference is the highest score that has an
  error.
- A chain whose score has no error is read at its ceiling, the highest score
  any weighting of its draws can reach, against the reference 4 of the
  reference's errors low. It is left out when even that gap exceeds 25 nats.
- A chain that still runs is left out when its step size at each of its last
  two window ends is 100 times below that median. Such a chain's step size
  has collapsed, and its remaining windows would cost far more than its
  siblings'. Its state and its counters stay as they are from then on, and
  `run_fits` gives its lane to the next chain.

Scores are judged again at every pass until the fit settles. A chain left out
for its score comes back when a later reference has a larger error, and an
admitted chain is left out when a far better sibling finishes. Statuses are
`CENTERING_STATUSES`: `admitted`, `stuck_divergence`, `stuck_stepsize`,
`stuck_low_mass`, `unconverged` (budget spent), `unfinished` (still running at
quorum), plus the transient `running` and `awaiting_reference`.

With `min_completed` below the number of chains, which chains are kept depends
on when they finish, and that can depend on where they are: long trees take
long. What this does to the kept draws, for three of four chains (the default
of `WarmupHMCBundle`):

- Where every chain explores the posterior, the mean of the kept draws moves
  by at most 0.6 of its standard error, towards places with short trees. This
  bound takes the chains' means and finishing times as jointly normal. It is
  reached only if a quantity alone decides the finishing time; at a correlation
  of 0.5 it is 0.3. One fit cannot show it. An average over hundreds of fits
  can.
- Where the chains disagree, the one that is left out can be the odd one. A
  single chain in another mode whose trees are slower ends as `unfinished`. The
  three that are kept agree, and R-hat over them can be good, although the
  chains found two modes. The score speaks against the three only if the running
  chain has at least 64 draws and lies in a mode with far more mass, by the
  limits above. The fit's `diagnostics` compare the draws of the `unfinished`
  chain with those of the three and then read `disagree`.

`run_fits` computes R-hat and the ESS from the kept chains and lists every other
chain under `diagnostics.left_out` (see "What a fit's diagnostics say" below).
The draws of a chain that was left out are in the trace, which
`rkm_trace.posterior_blocks(store, fit_manifest, include_excluded=True)` reads.
`min_completed=chains` waits for every chain and selects none by its time, as
the native `run!` does by default. It also asks more of a fit: a single chain
that is left out for its divergences, its step size or its score then makes the
fit `quorum_failed`, and `admitted_draws` raises. The outcomes and the draws are
then in the batch's manifest and trace.

Three details differ from WarmupHMC:

- The batch is judged after each lockstep round, so many chains can come up
  for a step-size verdict at once. They are judged together, and then again
  without the ones just left out, until nobody more is left out: a chain that
  was just left out is no sibling of the others. The verdict does not depend
  on the order of the chains. WarmupHMC judges its chains one after the other
  in the order of its slots, so its verdict can. The two agree when
  WarmupHMC's slots come in ascending order of the step size that is judged.
  In another order WarmupHMC can keep a chain that is left out here: with
  step sizes of 1e-6, 0.06, 1, 1 and 1e-6 the 0.06 chain is left out here,
  against a median of 1, and WarmupHMC admits it when its slot comes first,
  while both collapsed chains still pull its median down to 0.5. One case
  falls outside that agreement: a running chain whose window steps collapsed
  while its own step size did not still counts as a sibling in the pass that
  leaves it out.
- A chain that still runs can be the reference of a score once it has an
  error (`running_reference`, on by default). WarmupHMC compares finished
  chains only; `running_reference=false` does the same.
- A score's error is WarmupHMC's block jackknife on 16 equal blocks of the
  chain's `n_draws` draws and on the 8 pairs of neighbouring blocks: the larger
  of the two. Each counts only where at least 8 of its blocks hold draws and
  the blocks are at least the square root of the number of draws wide, as in
  WarmupHMC, and at least two correlation times of the log density. A chain
  therefore has no error below 64 draws, and none while neither counts. The
  width is the average of the blocks that hold draws. In a finished chain every
  block has it. The last block of a chain that still samples can be far
  narrower: with `n_draws = 1000` and 440 draws the eighth block holds 3
  draws, and the chain has an error.
  WarmupHMC sizes its blocks from the largest of three correlation times: the
  log density's, that of the volume's fluctuation, and that of both together.
  The blocks here hold what the first needs only. So a chain whose log density
  mixes quickly while its coordinates mix slowly has an error here, from
  blocks that are too narrow, and none in WarmupHMC.

A chain sums its draws up in those blocks once per round (`CHAIN_SCORE_DEFAULTS`
names the constants), so judging a chain again reads no draws. For an odd
`n_draws` the middle draw counts in the second half of the correction for slow
mixing; WarmupHMC leaves it out of both halves. A chain that mixes slowly then
scores lower here than there, by `d / (2n)` nats on average for a random walk
in `d` coordinates over `n` draws. That is no bound: one coordinate differs by
about `(z^2 - 1) / (2n)`, where `z` is the middle draw's distance from the
mean of the second half in its standard deviations. An even `n_draws` has no
such difference. Natively one pass of the admission kernel over a fit's chains
sorts their step sizes once and is otherwise linear in their number. Each of
the two step-size verdicts takes one pass when it leaves nobody out, and one
more for every pass that leaves a chain out. In emitted JAX under the map over
fits, as `run_fits` runs it, every chain's verdict selects the fit's whole
verdict arrays, so a pass moves a number of values that grows with the square
of the number of chains.
An emitted JAX module has the same loop as `run_quorum(states, min_completed,
thresholds)`, one `jax.lax.while_loop` over `jax.vmap` rounds;
`quorum_thresholds` in `python/rkm_state.py` builds the thresholds. Under
`vmap` a finished or left-out chain's lane still computes (and discards) its
round until the loop stops, so each round costs as much as the slowest lane's.
With `runtime_checks = :checkify`, `run_quorum`, `advance_quorum` and
`round_quorum` compile only for a round whose loops run equally long in every
chain: the `checkify` of JAX 0.12.2 refuses a mapped loop that does not. The
fork of JAX that `test/requirements-jax.txt` pins runs such a loop from its
commit `d9060efac` on, where neither the loop's condition nor its body holds a
check of its own, as inside `rkm_checks.lanes`. The fit drivers schedule chains
on their own lanes and have no such limit.

A method can name source quantities that every chain of a batch holds with the
same value: `QuorumMethod(...; common = (:steps,))`. `warmuphmc_method` names
`segment_evaluations`, the number of evaluations in a round. `quorum_state`
and the emitted `begin_quorum` refuse a batch whose chains differ in a common
quantity. The emitted round reads it from the first chain and gives it to
every chain as one value, so a loop that counts to it runs equally long in
every chain. With a count per chain, `jax.vmap` selects every value such a
loop carries, at each of its steps, by whether the chain still runs.

## WarmupHMC warm-up

`warmuphmc_method` combines reactive NUTS with the diagonal warm-up of
WarmupHMC 0.3.14 for batched GPU fits. It uses budgeted windows, a step-size
search, dual averaging, the halo, the restart test, the diagonal refit and the
divergence gate, with fixed or adaptive centring controls. The default metric is
diagonal. Householder reflections and Pathfinder's factor are options, described
below.

For a fresh history, the default rule shares its dual averaging code with
WarmupHMC 0.3.65. The first update gives the proposed log step weight one.
Start a fresh history when upgrading to RKM 0.1.103. Older histories count
one extra update and use different weights. At adaptation limits of 0 and 1 the
chain skips fitting and uses the search rule from WarmupHMC 0.3.61.

Other changes since WarmupHMC 0.3.14 include the whole-chain check of level walks
(0.3.46), the one-sided limit of the diagonal scale (0.3.20), the rising
log-density gate (0.3.31, `max_log_density_rise`), the round-trip check of a
centring update (0.3.19) and the centring part of the restart test (0.3.44 as
0.3.54 runs it, `centering_restart_gap`). Draws can still differ from
WarmupHMC's. Each chain steps one gradient evaluation at a time on its own
tree. Each lane has a budget of gradient evaluations per round.
`design/warmuphmc-jax.md` maps the method to
WarmupHMC's and DynamicHMC's code. `export_brm_method(...; kind=:warmuphmc)`
exports BRM models with or without centring cells, and `run_fits` runs a
`WarmupHMCBundle`'s chains on refilled lanes (`python/rkm_lanes.py`).

WarmupHMC's halo is a ring of the last `recording_target` (1000) picked
leaves: two `recording_target × d` matrices per chain, 19 MB at d = 1,205 and
49 MB at d = 3,075 in Float64. The method's default halo (`halo=:online`)
stores no rows. It keeps running sums of the leaves picked in the current
window, restarted at every window end, which picks the same leaves and differs
from WarmupHMC only when a window picks more or fewer than `recording_target`
of them. A chain's state then stays O(d), so the card's memory does not set a
batch's lane count.
`halo=:ring` keeps WarmupHMC's ring. Adaptive centring and reflection fitting
both select it automatically and share the same rows.

To fit Householder reflections, set `max_reflections` on the prototype.
The default of zero leaves the current metric rules in place.

```julia
p = warmuphmc_prototype(Float64, d; max_reflections=16)
q = warmuphmc_method(; prototype=p, value_and_gradient)
```

Each chain can select either the diagonal or the refitted reflection frame
at restart. To include Pathfinder's factor, also pass `metric=:pathfinder` to
the prototype and to `pathfinder_start_method`. Use the complete start.
The lowest mean product of position and gradient standard deviations wins.
The fit uses the chain's own window between rounds. A caller that runs
individual rounds must run the `between` step when `window_pending` is set.
The quorum driver does this automatically.

With reflections enabled, a window can restart even when the marginal
scales fit. For example, a narrow ridge can run diagonally across two axes
whose individual scales look right. The winning frame must improve the
score and change the shape by at least `variance_cond_target` each. For a
reflection fit that improves the mean by a factor above 1.1, the reduction
in the worst coordinate's score can also meet the score threshold.

The shape check **estimates** the condition number of the change of scale.
Julia uses Lanczos and JAX uses LOBPCG. They act on vectors in the two
frames, with the same fixed starting vector as WarmupHMC 0.3.64. Either
solver can miss a leading direction even with a small residual. If either
estimate fails its residual check the chain gets no evidence for a shape
restart. Other restart tests still apply.

For a cap k from 1 to 16 the fitted directions take k × d numbers per
chain, plus d variances and the ring above. Fitting also uses temporary
copies of the window, a thin library SVD and a bounded number of length-d
vectors for the two eigenvalue estimates. WarmupHMC 0.3.64 uses a
truncated SVD in parts of its search. Ties and nearly singular directions
can therefore give different frames.

The fits can take most of a warm-up when the target is cheap. Median times
for windows of 1,000 rows in Float64, on one core of a busy Ryzen 9 9950X and
on an RTX 5060 Ti:

| d | reflections fitted | one fit, CPU | fits of 256 chains, GPU | round of 256 leaves for 256 chains, GPU |
| --- | --- | --- | --- | --- |
| 10 | 2 | 3 ms | 3.2 s | 0.17 s |
| 100 | 2 | 27 ms | 14 s | 0.07 s |
| 100 | 16 | 150 ms | not run, about 125 s from 56 chains | 0.15 s |

A fit happens at most once per window and chain. The GPU times are those of
`run_fits`, which fits the waiting chains in groups of eight. The quorum driver
fits all chains as soon as one waits, so there one waiting chain costs as much
as 256. The option also makes a leaf slower before any reflection is in use,
because every chain keeps its window: on the CPU from 2.2 to 3.4 microseconds
at d = 100, and from 16 to 46 at d = 1000, for a target whose gradient takes
0.02 and 0.08.

With adaptive centring, ordinary pairs collect evidence from every good NUTS
leaf. At a restart the method selects controls and moves the retained halo and
current point to the selected frame between rounds. The move costs one target
evaluation, at the current point. Level walks also run the whole-chain
comparisons below.

A candidate `t` for a cell is scored with the gradient with respect to the
cell's innovation, divided by `s^t`. For a block of one cell that gradient is
`s^c * g`. In a block of more than one cell (correlated random effects,
grouped HSGP levels) it also carries the later cells centred on the cell,
`h_k = s_k^c_k * g_k + sum over j > k of c_j * C[j,k] * g_j` with `C` the
block's factor, so no other cell's control enters a cell's score. This is
BRM's rule for a block. A frame with such a block brings this score as
`score`, and a warm-up that adapts its centring takes the whole frame:
`warmuphmc_method(; value_and_gradient, prototype, centering=k, ad_backend)`,
with `k` what `centering_kernels` or `brm_centering_kernels` returns. A frame
written by hand is a named tuple with `map`, `from_model`, `geometry` and
`score`; one without `score` is refused. A prototype with fixed centring takes
the frame's map only, `to_model=k.map`.

When a chain changes its controls, its retained halo rows go into the new
frame. A row's position goes through the frame's two maps, and its gradient
through their derivative: with `S` the map from the new frame back to the old
one, the moved gradient is the gradient of `lj_new(x) - lj_old(S(x)) +
dot(g_old, S(x))`. ReactiveKernels differentiates this number. `ad_backend`
names the DifferentiationInterface backend for the native path, as in
`ad_backend=AutoEnzyme()` after `using DifferentiationInterface, Enzyme`;
emitted JAX uses `jax.value_and_grad`. The backend's package must be loaded
when the method is built, also where only JAX is emitted. The target is
evaluated once per change, for the chain's current point. Through 0.1.96 it
was evaluated at every retained row as well, up to 1,000 times per change with
the default `recording_target`.

An HSGP cell reads its spectral log scale as it is above -110 and floored
smoothly at -150 below; the scale and its floor are BRM's function
`adaptive_centering_log_scale`. A cell on that floor (spectral log scale at or below
-110) is scored with scale 1 and location 0 for every candidate: each
candidate sees the cell's innovation, the gradient with respect to it and no
change in log-Jacobian. This is BRM's rule for such a cell. Near -150 the
floored scale is practically constant, so without the rule the candidates'
losses tie up to rounding and rounding picks the control, and a control above
0 picked that way is a funnel once the length scale shortens. Between -110 and
about -145 the floored scale still follows the raw one; the rule starts at
-110 all the same, as BRM's does. With the rule the losses of a cell that
stays on the floor are equal bit for bit, and once more than two trajectories
have scored the cell in the window the selection keeps the first candidate,
`c = 0`. The map and the geometry keep the floored scale, and a cell above
-110 is scored as before. The rule holds for basis weights and for the levels
of a grouped term, where a level is on the floor by its spectral scale. A
frame with HSGP cells brings it as `score`, also where every block has one
cell.

In single precision the rule has a limit: the innovation `x / s^c` needs
`c * |log scale|` below 88.7, the log of the largest `Float32`. A cell at -150
with a control of 0.6 or more, or at -110 with a control of 0.9 or more, gets
an infinite innovation, no finite loss, and keeps its control. Its sampler
coordinate and the gradient there leave the `Float32` range at the same point.

On the native path a block's score copies the gradient once per scored leaf:
80 bytes at two coordinates in Float64. A warm native round with a centring
frame allocates under either score. Measured on 28 December 2026 with the code
of 0.1.98, ReactiveKernels 0.2.417 and Julia 1.10, the target handed over
through `specialize_julia_oracle`: 29280 to 34560 bytes a round of 64
evaluations with every cell scored as a block of one, and 4880 to 5120 bytes
more with the block's score (one block of two cells, Float64, the first
window's six rounds); without a frame the same rounds allocated nothing. No
round of this measurement had its target handed over as itself. The same
rounds made 49776 to 56656 bytes with 0.1.96 and ReactiveKernels 0.2.267.
The bytes are those of the frame's own maps. One call of the map makes 240,
and one of its geometry as many, each called alone. Both run at every scored
leaf: four of the six rounds are 480 times their 61 to 64 scored leaves,
which the block's score counts at 80 bytes each. The other two have 960 and
3840 bytes more, which is the map's 240 for each of 4 and 16 draws, and the
case asks for 20. The leaf score itself makes none, which
`test/claims_samplers.jl` holds for the score prepared alone.
`benchmark/centering/round_bytes.jl` measures the three cases.
The score of a frame with HSGP cells copies the leaf's position, gradient,
location and log scale once more per scored leaf, and computes each cell's
spectral log scale once more; that benchmark has no such frame.

## BRM integration

Load BayesianRegressionModels (BRM) and call `brm_centering_kernels(rk)` on an
RKBRMI model. With their defaults, these kernels and BRM's
`adaptive_centering_problem` have the same coordinates. If you followed the
0.1.97 advice to set `block_means=false` on the wrapper, set it on the kernels
too. From 0.1.99 nothing reports two different settings: 0.1.98 raised an
`ArgumentError` when the keyword was left out and the setting mattered.

The extension reads BRM's public `adaptive_centering_frame`. When reading it
directly, specify the same `block_means` setting. The frame defaults to `false`
in BRM 0.3.173 to 0.3.193 and to `true` from 0.3.194.
`centering_kernels(rows)` follows the supplied rows.
Both return `indices`, `map`, `to_model`, `log_jacobian`, `from_model`,
`geometry` and `score`. `invoke_kernel(kernels.map, position, control)` returns
the model-frame point and the log absolute Jacobian. `score` is the leaf score
of a frame in which a block has more than one cell or a cell is an HSGP
weight, and `nothing` otherwise.

Metadata is captured once; the numerical map, inverse and hierarchical geometry
are RK kernels. They include correlated, nested, Student-t, known-scale,
bounded-scale, stratified and factor-level cells described by BRM, including
the simplex transform each R2D2 row names. From 0.1.4 (BRM 0.2.332 or newer)
they also include every other cell family an RKBRMI's rows describe:

- HSGP (Hilbert-space Gaussian process) basis weights, each centred on zero at
  its spectral scale, with sampled, known or bounded hyperparameters. BRM
  adapts these by default, so the kernels cover them without an HSGP switch.
- Grouped HSGP level cells (`hsgp_levels = true`): one correlated block per
  basis function across the levels, each level centred on its conditional mean
  given the earlier levels, with bounded or predicted hyperparameters.
- From 0.1.97 (BRM 0.3.173 or newer) the scale of an HSGP cell is BRM's own
  function of the cell's scale record, `adaptive_centering_log_scale`, and
  this package has no formulas for the spectra. A frame therefore covers every
  spectrum and hyperparameter kind that function has. In BRM 0.3.173 these
  are the squared-exponential, Matérn and periodic spectra and space by
  period (`hsgp(east, north, month; periodic=:month)`), and a level's
  predicted SD or length scale with covariates
  (`log(sd(hsgp(x))) ~ 1 + z + (1 | g)`). BRM refuses a record it has no
  formula for with an `ArgumentError` that names it.
- Areal `car` fields (conditional autoregressive, `:icar` and `:bym2`) and
  `cdar` walks (per-group stationary AR(1) deviations), under `fields = true`.
  The level frame also covers population cells with a sampled prior scale.

From 0.1.19 (BRM 0.2.387 or newer) a random-effect cell's location also reads
BRM's weighted terms: a factor level, covariates projected on the level's own
design, and a sum-to-zero `rw(...)` walk's path scaled by its SD. It reads the
effects of the walk cells it lies on too: a zero-start `rw(...)` walk's
innovations are cells of their own (`family = :rw`), mapped before the
random-effect cells.

The kernels follow the model coverage of BRM’s native wrapper.

The optional integration requires BRM 0.3.196 or later in the 0.3 series.
This is the first release that guarantees linear allocation when collecting
reader sites for a sparse SVI fit. BRM 0.3.196 requires ReactiveKernels
0.2.441 or later and ReactiveKernelsPPL 0.2.170 or later in their 0.2 series.

Rows with an HSGP cell need BRM loaded, also where `centering_kernels(rows)`
takes rows written by hand: without it the call raises an `ArgumentError` that
names the package. To emit such a frame, ReactiveKernels reads the source of
BRM's function from BRM's ReactiveKernels extension, which loads once
ReactiveKernelsPPL is loaded too. A session that built an `RKBRMI` model has
both. BRM computes the scale with double-precision constants; a frame with
`float_type=Float32` converts it to single precision.
BRM reads model code outside formulas as plain Julia. Write one observation
per row as `y .~ Normal.(mu, sigma)`.

`brm_centering_kernels(rk)` takes `block_means=true, hsgp=true, hsgp_levels=false, fields=false`,
the defaults of `adaptive_centering_problem`. An eligible grouping has a
mean and contrasts. The population coefficient absorbs the weighted mean effect
of each matching grouping. Even at control zero, convert a model point with
`invoke_kernel(k.from_model, start, control)` before using it in the sampler.
Pass `block_means=false` to both functions for the previous per-level coordinates.

`export_brm_method` chooses `block_means=true` by default for new exports.
It records the choice in `centering_options` and applies it to the native
checkpoint, kernels and exported inventory together. Existing exports keep
their own maps. For `kind=:fixed_dense` only the checkpoint uses the centring map.

Supply `start` in model coordinates. A Python `FitJob.initial["position"]`
is already in sampler coordinates. To reuse an old sampler position, keep
the same controls and coordinate choice, including `block_means=false` for
the per-level frame. Keep the original bundle for an exact resume.

### Stationary walks in level coordinates

```julia
k = brm_centering_kernels(rk; fields=true)
point = invoke_kernel(k.from_model, start, k.initial_control)
model_point, logjac = invoke_kernel(k.map, point, k.initial_control)
using ReactiveKernelsJAX
export_brm_method(dir, rk; kind=:warmuphmc, fields=true,
                  warmuphmc=(; centering=:adapt))
```

With active `cdar` walks, `fields=true` selects
BRM’s level frame by default. It shifts sampled walk scales and rotates
shared effects into a common component and contrasts. The controls and
`indices` follow BRM’s pair cells, then states in path, group, step order.
`initial_control` contains one c per index. Each state starts at c=1 and
phi=0, where c controls the noise scale and phi the share of the conditional
mean. A longer control vector appends one independent phi per state.
`geometry` reports the conditional mean including the baseline and the log
noise scale for each state.

`WarmupHMCBundle` uses the declared starts for these exports. Passing
`initial_control=x` sets every c to x and starts each phi at 1-x. Fixed
centring keeps the chosen controls for the fit. Adaptive centring uses the
retained halo to regress each state on its conditional mean, then scores
the scale grid using gradients in the new frame. Unlike a streaming
WarmupHMC leaf sample, this uses the same rows as the metric refit.

An export of a model with centring cells and no walk states records its
controls too: those its method was given (`warmuphmc = (; control)`), zero
without them. They are the controls of its native checkpoint, and
`WarmupHMCBundle` starts its chains there; `initial_control=x` sets every c
to x. The exported start is a point of the model, and the bundle maps it
into the sampler's frame at the controls the chains start with, so the chains
start at that point whatever the controls. An export of such a model from
before this record has no controls: its chains start at control zero, at its
exported point of the model. Before, they started at that vector read in the
sampler's frame.
Whole-chain comparisons use up to 32 groups of walks and 500 rows per
group. A row's gradient in a trial frame is its stored gradient taken through
the frame's maps, including the effects on parent coordinates; the target is
not evaluated there. Dense exports still sample in model coordinates.

To select the older per-innovation map, pass
`cdar_coordinates=:innovations`.
A row family these kernels do not build raises an
`ArgumentError` naming it. That is the case for an SBBRMI's exact-total and
sum-to-zero rows (`family = :scalar`), which an RKBRMI never returns.

`examples/panel_export.jl` preserves the recovered four-term panel's exact data
and priors, asserts its fingerprints, and records both native reference
environments. Prior parameters are runtime inputs with the benchmark's defaults.
Panel exports use `kind=:warmuphmc` with `centering=:adapt` and
400 draws. They specify `block_means=false` to preserve the benchmark's
per-level coordinates. Load them with `WarmupHMCBundle`.

`generated/panel/` holds this panel's emitted model and centring map with its
native checkpoint and reference metadata. The NUTS benchmark
(`benchmark/nuts/`) times its density from there.

The Julia exporters accept `--native-only` to check the original density,
map, inverse, Jacobian and four directional gradients without JAX emission.
They record Treebars phases in `export.progress` (or `KB_PROGRESS_FILE` when
set) and save `native-check.json` before emission starts.
The ReactiveKernels dependency includes captured-metadata emission and indexed
tuple-write support. Native checks alone do not establish BRM parity on JAX.


## Shared fit orchestration

The shared Python runner owns fit batching, trace transfer and durable restart.
The emitted Julia method owns all numerical transitions and admission decisions.
Add this repository's `python/` directory and Treebars' `python/` directory to
`PYTHONPATH`; the runtime uses JAX and NumPy, with no Julia dependency.

Export a BRM model with bounded output using `export_brm_method`. It is a
function of this package, and its methods are in an extension that Julia loads
once BayesianRegressionModels, ReactiveKernelsPPL, WarmupHMC, Enzyme and
LogDensityProblems are loaded. BayesianRegressionModels loads
LogDensityProblems, so a script need not name it. If the extension has yet to load,
the error of a call names the missing packages. For the default
`emit=true`, load ReactiveKernelsJAX too. A native checkpoint
(`emit=false` or `examples/panel_export.jl --native-only`) needs no printer.
Choose `kind` explicitly. There is no default.

```julia
using ReactiveKernelMethods, BayesianRegressionModels, ReactiveKernelsPPL
using WarmupHMC, Enzyme, ReactiveKernelsJAX
# WarmupHMC's warm-up, run by a `WarmupHMCBundle`:
export_brm_method("my-export", rk; kind=:warmuphmc)
# Adaptive centring, also run by WarmupHMCBundle
export_brm_method("my-centring-export", rk; kind=:warmuphmc,
                  warmuphmc=(; centering=:adapt, n_draws=1000))
# Explicit dense/shared fixed policy, without centring or quorum exclusions:
export_brm_method("my-fixed-export", rk; kind=:fixed_dense)
# Float32 for the device, with model quantities a consumer predicts from:
export_brm_method("my-device-export", rk; kind=:fixed_dense, float_type=Float32, values=(:mu,))
```

Each export contains `model.py`, `method.py`, `export.json` and, for centring,
`centering.py`. An export of `kind=:warmuphmc` also contains `start.py` and
`start_at_point.py`, the chains' starts from Pathfinder
(`pathfinder_start_method`). Metadata names each unconstrained model-frame coordinate,
the initial point, centring indices and precision. Custom models can emit the
same contract through RK; `test/orchestration_export.jl` is a small example, and
`write_pathfinder_starts` writes the two starts for one.
The fit drivers map a bundle over chains, so `export_brm_method` and
`write_replica_exchange` write their modules with `runtime_checks = :checkify`.
`method.py` says so in `RUNTIME_CHECKS` (absent for `:raise`), the drivers map
and compile accordingly, and a bundle whose modules disagree is refused when
it is loaded. To map or compile a function of a bundle yourself (its model
density, for example), use `bundle.checks.lanes` in place of `jax.vmap` and
`bundle.checks.compiled` in place of `jax.jit`, and wrap a function you
compile without a map in `rkm_checks.collected`; or export with
`runtime_checks = :raise`. Your own `jax.jit(jax.vmap(f))` still compiles a
function that runs no check.
The BRM helper exports Float64 unless `float_type=Float32` is passed, which sets
the precision of the emitted model, centring kernels and method; its native
reference checkpoint always runs in Float64. `values` names model quantities
that `model.constrain(position, **prepared)` returns beside the parameters, and
`export.json["values"]` lists them. Shape-setting prepared integers remain static
pytrees supplied by the model; the runner preserves their public representation.
A changed coordinate layout needs a new bundle, with its own coordinate names.

```python
import jax
jax.config.update("jax_enable_x64", True)  # before constructing a Float64 bundle
from rkm_bundle import WarmupHMCBundle
from rkm_fits import FitJob, run_fits

bundle = WarmupHMCBundle("my-export", chains=4, min_completed=3)
jobs = [FitJob("trial-001", inputs1, seed=51),
        FitJob("trial-002", inputs2, seed=52)]
ledger = run_fits(bundle, jobs, "fit-output", batch_size=2,
                  segment_draws=bundle.segment_length)
# After an interruption, repeat the same inputs/settings and add resume=True.
```

For a small model that needs a shared dense metric, choose `fixed_dense`.
As of 0.1.78, re-export earlier dense bundles and start in a new output
directory. The previous `centering` export has retired. Use the adaptive
`warmuphmc` example above with `WarmupHMCBundle`. Its adaptation and
admission rules differ from that export's.

```python
from rkm_fits import ExportBundle
bundle = ExportBundle("my-fixed-export", kind="fixed_dense", chains=4,
                      warmup=1000, draws=1000, segment_evaluations=100)
ledger = run_fits(bundle, jobs, "dense-output", batch_size=2, lanes=6, segment_draws=100)
```

To check an export against a saved fit before loading any generated Python,
compare the SHA-256 digests by filename.

```python
from rkm_bundle import export_sources
from rkm_fits import fit_ledger

saved = fit_ledger("fit-output")["identity"]["bundle"]["sources"]
if export_sources("my-export", kind="warmuphmc") != saved:
    raise ValueError("The export differs from the one used for these fits")
```

Use `kind="fixed_dense"` for dense fits, including older exports without a
recorded kind. A different kind raises `ValueError`. Both kinds hash
`model.py`, `method.py` and `export.json`. WarmupHMC also hashes
`centering.py` whenever `indices` is nonempty, even with fixed centring,
and every file listed in `pathfinder`, even with `init="start"`. Missing
files raise `FileNotFoundError`. Unlisted files do not count.

This checks only the export. Replica exchange records additional sources.
Exact resume also checks the inputs, settings, batching and runtime files,
including `rkm_bundle.py`. Keep the original runtime for interrupted fits.

To release a GPU allocation before computing chain agreement, split the run
between two jobs that share the output directory (RKM 0.1.24).

```python
# GPU job. Exit after this call so the scheduler can release the card.
from rkm_fits import sample_fits
ledger = sample_fits(bundle, jobs, "fit-output", batch_size=2, segment_draws=100)
```

```python
# Later, in a CPU-only fit-runner environment.
from rkm_fits import finalize_fit_diagnostics
ledger = finalize_fit_diagnostics("fit-output")
```

An attempt with status `sampled` has durable traces and chain outcomes and
is waiting for its report. The CPU job needs only the output directory. It
checks the trace blocks, computes the report using the saved coordinates and
R-hat threshold, and marks the batch complete in one atomic write. A retry
skips completed batches. `run_fits` does both stages in one call and can
compute one batch's report while it samples the next.

`inputs1` and `inputs2` are the generated `model.prepare_data` inputs, such as
the BRM export's `export.json["inputs"]`; study preprocessing and predictive
policy remain with the consumer. Preparation runs once per fit. Compatible
prepared shapes, dtypes and static values are grouped, sorted by fit ID and
batched as fits × chains. Each fit owns its quorum and tuning. No padding is
used; a final smaller batch compiles at its actual size. Duplicate IDs fail.
Prepared data that is equal in every fit of a batch is passed to the compiled
round once, without a row for each fit: an index array that every fit shares
then indexes as in a single fit. Data that differs is stacked over the fits. A
batch of one fit shares everything. The two layouts are two programs, so the
draws for the same seeds can differ between them. The batch manifest's
`shared_inputs` names the inputs that were passed once, as the prepared data
names them: a ragged input has several names there.

What is compared is each array that `prepare_data` returns, after the cast to
the export's precision, by its type, shape and bytes. There is no tolerance,
and the arrays need not be one object. `0.0` beside `-0.0`, or a NaN with other
bits, counts as different; the array is then stacked, with a row for each fit
on the device. A `model.py` that ReactiveKernels wrote, as in every export of
`export_brm_method`, keeps its prepared numbers in one array for each type.
There all inputs of a type are shared or none is. With an outcome of reals that
differs between the fits, the index arrays are passed once and the covariates
are stacked; with an outcome of counts, held in the type of the indices, the
index arrays are stacked too. A `prepare_data` that returns a dict of arrays has
each compared by itself.

Passing an array once has shown no gain in time. In the one timing so far, 8
fits of a four-term panel ran on 4 lanes of a card and shared one array of
8,640 bytes beside 25,952 bytes a fit: the least round took the same 0.65 s
with the array passed once and with a row for each fit, and the medians, 0.85 s
and 0.73 s on a host under load, show no gain. A model whose shared arrays are
large is not measured. `benchmark/shared_inputs/receipts` has the numbers.

Batches with the same prepared shapes and length use one compilation if the same
arrays are shared in each. A study whose batches differ in whether an array
happens to be equal compiles one round for each case, and no setting turns the
rule off. The bundle keeps a compiled round for later `run_fits` calls in the
same process, so a study that calls the runner repeatedly should reuse one
bundle object.

`fixed_dense_method` advances every active chain by one leapfrog evaluation
at a time using RKM's BlackJAX NUTS rule. A tree can cross a round boundary.
Its final evaluation also completes the transition, updates warm-up statistics
or records the draw. Each chain runs the BlackJAX window schedule for at least
`warmup` transitions (default 1,000). Early finishers continue step-size
adaptation with their last metric. At the first round boundary when every
sibling is ready, the fit freezes the arithmetic mean inverse mass and the
minimum averaged step size. Sampling starts at each chain's last complete
point, discarding any unfinished extra warm-up tree. All chains contribute
and retain all requested draws. This changes seeded trajectories.

Dense metrics require quadratic space per lane. Choose `lanes >= chains`
so that one whole fit can reach the sharing step. Lanes refill between
rounds while the queue has work. Empty lanes at the end of a batch can
still cost device time. On a GPU a round has at least two rows
(`rkm_lanes.COMMAND_BUFFER_ROWS`): a batch that takes one lane runs it
beside a row that stays idle. `segment_evaluations` defaults to `segment_draws`
and cannot exceed it, so even one-step trees fit in the output buffer.
Julia callers can construct a `fixed_dense_prototype`, pass it with
`value_and_gradient`, or with a model's `logdensity` and an `ad_backend`,
to `fixed_dense_method` and start each
`fixed_dense_state` with separate `key` and `sampling_key`.

Device buffers hold one segment plus sampler/adaptation state. Every sampling
draw is written without thinning, including partial excluded chains and epochs
later invalidated by a centring restart. Disk storage grows with the trace;
the host keeps only how many draws each chain's epochs hold. Blocks record chain rows, model-frame draws and densities,
divergence flags, epoch, draw offsets, transition offsets, the phase after the
round and the verdict before that round's admission pass. The group manifest
maps rows to fit IDs and coordinates and records final outcomes for every chain.
Transition offsets are zero-based: a block's first draw is at
`transition_start`; successive draws increment it by one.

A chain's score comes from blocks the chain carries: 16 equal blocks of its
`n_draws` draws, summed up once per round from that round's buffer. Judging
needs nothing from the host. Sums in blocks round differently from one pass
over all draws, so a value exactly at an admission boundary can differ. The
next round reuses a streamed method's buffer. Use `run_fits`, which stores
every round, rather than a monolithic `run_quorum` call, which returns only
the last round's draws. The default full-buffer method still supports that call.

SHA256-derived keys belong to stable fit IDs, chain indices and purpose domains,
independently of order or batching. Centring has one continuous method stream
across warm-up, sampling and restarts; the fixed policy has separate warm-up and
sampling streams. The PRNG implementation is recorded. Changing a compiled
batch shape can change floating-point results despite identical owned keys.

The dense runner requests deterministic GPU operations and disables
autotuning for initialization and the round. The batch manifest records a
fingerprint of the compiled round and whether the bundle reused it. JAX
inspection text can vary across compilations. The fingerprint is for audit
only. WarmupHMC retains its own GPU compilation settings.

An exact resume checks source hashes, model/input bytes, coordinate layout,
initial values, settings, dtype, PRNG scheme, runtime/dependency/device context
and batch configuration. It restores reactive validity bits, partial trees, tuning state,
keys, counters and trace offsets into a freshly initialized schema. Checkpoints
are numeric array archives read without pickle. Checksummed blocks are fsynced
before the manifest is atomically replaced; blocks outside that manifest are
uncommitted and ignored. One writer holds the output directory lock. Corruption
or identity changes raise and leave an error record. A resume continues interrupted and pending batches. It skips batches in which
every fit has reached its final status.

Dense and `WarmupHMCBundle` batches run on lanes. Between rounds the runner commits
a checkpoint to the batch manifest's `lane_state`. The checkpoint holds every
lane's state, which chain each lane runs, the queue of chains not yet started,
the quorum inputs, the chain reports and the trace references written so far.
A resume continues from it exactly, so a batch that runs for hours can run as
a series of shorter jobs into the same output. A stop loses the rounds since
the last commit, and the resume runs them again. A commit replaces the
previous checkpoint block, and the sampling commit removes the last one. The
run commits after a round once the time since the last commit is at least 20
times what that commit took, so checkpoints take at most about a twentieth of
the run. On a CPU, the resumed batch writes the same trace blocks and
outcomes as an uninterrupted one. On a
GPU, the WarmupHMC lane round compiles without the determinism options above, so later
rounds match an uninterrupted run only as far as two compilations of that
round agree. A `ReplicaExchangeBundle` batch commits the same way (RKM 0.1.77),
between calibration rounds and between sampling segments; see
[replica exchange](#likelihood-replica-exchange-on-lanes).

### Explicit post-consumer trace compaction

RKM 0.1.30 adds `register_fit_consumer` and `compact_fit_traces` in `rkm_fits`.
Full raw retention remains the default. Register **all** consumers of a fit
before its first release, either after sampling or before consuming the draws:

```python
from rkm_fits import register_fit_consumer, compact_fit_traces, fit_ledger

register_fit_consumer(output, "study-results-v1", fit_ids)
# The consumer now commits and verifies its immutable checkpoint and outputs.
# Each artifact is {"path": absolute_path, "sha256": expected_sha256}.
result = compact_fit_traces(
    output, consumer="study-results-v1", fit_ids=fit_ids,
    checkpoint=checkpoint_artifact, outputs=output_artifacts,
    validate=validate_current_consumer,
)
# Retry an interrupted removal using the same current-state validation:
result = compact_fit_traces(output, validate=validate_current_consumer)
```

The required `validate(fit_id, consumer, receipt)` callback must return exactly
`True` after checking the consumer's current checkpoint, schema, completeness
and artifact identities. Missing, rolled-back or obsolete checkpoints must
raise or return `False`. `receipt` is exactly
`{"checkpoint": {"path": ..., "sha256": ...}, "outputs": [{"path": ..., "sha256": ...}, ...]}`,
with canonical absolute paths (outside the fit directory is supported).
The callback runs under the RKM writer lock, after artifact hashes/fsync and
before committing release evidence; it runs again for each batch immediately
before the compaction commit and unlink, including on retries. It must be
read-only, must not acquire the same lock, and can be called several times.
Consumers must keep retained artifacts immutable and coordinate any live
mutation with this lock. The package verifies bytes; the consumer verifies
that they contain its scientific results and continuation state. A validation
callback is required even when retrying without a new release.

Registration is idempotent and only adds obligations. After a consumer's first
release its fit membership cannot grow; after a fit's first release no unknown
consumer can join it. Re-registering known membership changes nothing, even
after compaction. A release is immutable. It requires a finalized fit
(`complete` or `quorum_failed`), a checkpoint, and at least one output artifact.
Consumer evidence must preserve compact scientific results and any inputs
needed by later consumers, including their carry/adaptation inputs. Register
those later consumers too while they still need raw traces.

All registered consumers of every fit sharing a physical file must release it.
An incomplete batch, unregistered fit, unreleased consumer, or non-trace storage
reference to the same file prevents its deletion. Collection removes only
manifest-referenced raw `.npz`/`.npzpack` files whose complete contents are
accounted for. It does not collect old carries or orphan blocks. `removed`
and `blocked` list physical files and owners; `removed_bytes` counts bytes
unlinked by this call, so a retry can return zero after an earlier unlink.

Root `manifest.json` changes for registrations/releases; never use its active
path as immutable consumer evidence. Save a separate immutable snapshot if
needed. Batch sampling manifests stay byte-for-byte unchanged, retaining all
chain outcomes (including failures), diagnostics, selection warnings and raw
references. Each batch's atomic `compaction.json` records its manifest hash,
run identity, releases and removed-file hashes **before** unlink. A crash
before that commit keeps the raw contract; after it, readers refuse the marked
files even if their unlink is unfinished. Retry revalidates current consumer
state and the exact retained bytes before removing anything else.

Read `fit_ledger(output)["attempts"][fit_id].get("trace_disposition", "retained")`
before raw-dependent recovery. `partial` or `compacted` carries
`recompute_required=True`; fit status and scientific outcomes stay unchanged.
This is metadata recovery, not a raw integrity audit. `admitted_draws`, trace
readers, `Store.read_arrays`, diagnostic recalculation and exact resume raise
`rkm_storage.CompactedTraceError` when their raw inputs have been compacted.
Whole-run resume refuses before model preparation if any batch was compacted.
Recomputation requires an explicit new output; nothing refits automatically.
Before a durable consumer checkpoint/release, the existing raw crash recovery
and resume rules remain unchanged.

By default each dense chain uses the exported start, unit metric, step size 1
and an empty control vector. A cold dense fit may override any of the
per-chain fields `model_position`, `control`, `step_size` and `inverse_mass`
with `FitJob(initial=...)` and no parent, with the shapes of
`bundle.initial_values(cold_job)`; fields left out keep their defaults.
Dispersed starts and a smaller first step size are consumer policy:
`fit_key(seed, fit_id, chain, "initialization")` is a stable key reserved for
drawing them, which the runner itself never uses. Initial values are part of
restart identity.

Changed-target dense starts use `FitJob(initial=..., parent=...)` in a new output,
with the same allowed fields.
The parent records `identity` (the source run's SHA256 identity),
`source_coordinates`, `coordinate_mapping` (target name → source name),
`source_frame="model"` and `target_frame="model"`. The consumer explicitly maps
the values and supplies cold values for new coordinates. The runner validates
the mapping and values, initializes new target-dependent caches, and adapts
again. It never carries gradients, log densities or adaptation state from the
old target. This feature is opt-in; it is separate from `resume=True`.

The root ledger records every attempt. After sampling, `attempt["quorum"]`
gives the `admitted` and `required` chain counts (cold chains for replica
exchange). The status is `sampled` until finalization, then `complete` if
the fit met its quorum or `quorum_failed` if it fell short. Both statuses
are terminal on resume. Other fits in the batch finish independently.
`admitted_draws` and Julia's GPU sampler report a shortfall before returning
samples. All chain outcomes and traces remain available in the batch.
`admitted_draws` also returns the fit's report as `diagnostics`. It warns for
every status of the report but `ok`; the draws stay the same.
Read `rkm_fits.fit_ledger(output)` after a hard stop or for an older run.
It reconciles pending, interrupted and sampled attempts and derives missing
quorum counts from the original outcomes and settings.
Treebars shows the batch in progress. Each fit's initial state is built from its own
prepared data; no stored state holds values computed from another fit's data.
Install the fit diagnostics dependency in the runner's Python environment with
`python -m pip install -r python/requirements-fits.txt`. Each completed fit
records `diagnostics.finite` over all recorded chains and epochs. Across the
admitted chains' final draws it reports `max_rhat` (rank-normalized split
R-hat), `min_bulk_ess`, `min_tail_ess`, their locations in `worst`, and
`divergences` and `divergent_percent`. All exported coordinates and the log
density enter the extrema. Both bundle constructors accept `rhat_threshold`
(default 1.02). Infinite R-hat is serialized as `"Infinity"`.

**What a fit's diagnostics say.** `diagnostics.left_out` has an entry for each
chain that was not kept: its number (from 0, as in `admitted_chains`), its
status, its draws since its last restart, and the `divergent_percent` of these.
The fit's own `divergent_percent` counts the kept chains alone. A chain left out
as `unfinished` was judged on nothing but its time, so its draws are compared
with the kept ones in location and in spread, for each coordinate and the log
density. Both go by the draws' ranks among the kept ones. Where these are normal,
a shift of 1 in location is one of their standard deviations. The entry's
`result` is

- `disagrees` if a shift is above 1.5 where the draws have an ESS of at least 25,
  and the chain has settled as a whole: 80 % of the locations have that ESS, and
  the correlation of neighbouring draws puts none below 10;
- `unchecked` if a shift is above 1 otherwise, or if fewer than half of the
  locations have an ESS of 25;
- `agrees` otherwise.

`not_judged` counts the coordinates with a smaller ESS, for location and spread.
`worst` names the largest shift. Its ESS is the smaller one of ArviZ's and of the
one that the correlation of neighbouring draws gives, and for a spread at most
that of the log density. A chain with another status has no `result`.
`diagnostics.status` is then

| Status | What it rests on |
|---|---|
| `ok` | R-hat of the kept chains is at most the threshold, and every `unfinished` chain agrees with them. |
| `disagree` | R-hat is above the threshold, or an `unfinished` chain disagrees with the kept ones. |
| `unchecked` | R-hat is at most the threshold, and an `unfinished` chain neither clearly agrees nor clearly disagrees, mostly for want of draws. |
| `unavailable` | R-hat could not be computed: too few chains, short or unequal lengths, or an undefined value. |
| `nonfinite` | Some recorded draw of any chain, in any epoch, is not finite. This takes precedence. |
| `error` | The report itself failed. The entry has the exception. |

In Python, `run_fits` writes the status into its ledger and says nothing.
`admitted_draws` gives a `UserWarning` for every status but `ok`, with the reason
and, where they were computed, the largest R-hat and the smallest ESS.
`warn=False` turns that off.

Julia's GPU sampler (`WarmupHMCGPU`) warns if the status is not `ok`, and names
the reason. It takes the same `rhat_threshold`; its docstring says when short
chains need a looser one. BayesianRegressionModels' fit has the whole report as
`fit.execution.diagnostics`, there with every chain counted from 1.

What the words do not say:

- **`ok` does not say that the posterior has one mode.** No chain may have found
  the other one. A chain that was left out for its step size, its score or its
  divergences is listed and not compared, wherever it lies. A chain that spent
  only the first tenth of its draws in the other mode still agrees, and so does
  one whose shift is less than 1.
- **`disagree` can be wrong for a left-out chain.** One that has not arrived yet
  and lies far off looks like one in another mode. A few dozen draws can also
  hide that the chain is slow. The worst case found: 1,000 coordinates, 150 of
  them around 50 slow means that are no coordinates themselves, and 100 draws.
  There 5 of 100 simulated chains read `disagrees` although they sampled the kept
  chains' distribution.
- **`unchecked` can hide another mode.** Of simulated chains with one of 20
  coordinates in another mode, 275 of 276 read `disagrees` with 100 draws at an
  autocorrelation of 0.3. At 0.9 it was 33 of 78 with 600 draws and 93 of 94 with
  900. The others read `unchecked`, and so does a chain that is five times too
  narrow in a coordinate.

How often a healthy fit reads `unchecked` depends on the left-out chain's draws,
on their autocorrelation and on the number of coordinates. In 1,000 simulated
fits whose chains all sampled one posterior, under the default warm-up's rules,
it was fewer than 1 % with 10 or 20 coordinates and 5 % (3 of 60) with 100. Each
of these left-out chains had fewer than 60 draws. No fit read `disagree` for its
left-out chain alone. With 1,000 coordinates, 60 draws were enough at an
autocorrelation of 0.3 and not at 0.5, where every chain read `unchecked`.

Infrastructure failures stop the batch and preserve pending attempts. Predictive
checks remain with the consumer. `rkm_trace.posterior_blocks(store,
fit_manifest)` offers an unthinned current-epoch admitted-chain view;
`include_excluded=True` includes partial chains. Completion-based selection can
bias inference, and diagnostics of the selected draws cannot rule out that bias.

Group manifests separate compilation, initialization, device execution, transfer,
checkpoint and diagnostic times and record compiled allocation estimates.
A batch that reuses a compilation records zero compilation time.
Checkpoint time includes block serialization/checksum/fsync and earlier manifest
commits; the last manifest cannot include its own completed write time. These
are measured costs in the recorded host context, not throughput benchmarks.
Treebars reports groups and completed rounds through `KB_PROGRESS_FILE`.

For an unstreamed native method, `carry = quorum_state(states, method; ...)`
followed by `advance!(carry, max_rounds)` pauses without settling the quorum.
The emitted equivalents are `begin_quorum` and `advance_quorum`. Zero rounds
is a no-op; finished carries are unchanged. The split `round_quorum` /
`judge_quorum` operations are each idempotent until their counterpart runs.

In both `jax_source(q)` and `jax_source(q, carried)`, `run(state)` runs one
chain's round. The batch operation `round_quorum` also checks `between_when`
on the resulting states, applies `between` to chains that requested it, then
synchronizes if all chains are ready. If no chain requests the step, the
batch skips it. Otherwise JAX evaluates it across the batch and keeps the
previous values for chains that did not request it. `judge_quorum` sees the
result after synchronization.

In the stateful module from `jax_source(q)`, a negative repeat count in
`between` fails the round only for a chain that requested the step. The
general limit on host callbacks under `vmap` applies to this internal map
too. For checks inside a kernel or a nested branch, use
`runtime_checks = :checkify` with `rkm_checks.compiled`, subject to the
mapped loop limits above. A `SetValue` in the step keeps the width of a
scalar of the same kind, so a literal `0.0` can reset a Float32 value even
when JAX has 64-bit types enabled.

### Likelihood replica exchange on lanes

For a WarmupHMC export with a model-frame log prior, log likelihood and log Jacobian,
`write_replica_exchange("methods", Float64)` emits the local HMC and exchange
modules. Use the export's precision. Exports with centring cells must provide both
forward and inverse maps in `centering.py`.

```python
from rkm_replica import ReplicaExchangeBundle
from rkm_fits import run_fits

bundle = ReplicaExchangeBundle("export", methods="methods", temperatures=[0, .1, .4, 1],
                               chains=4, min_completed=3, steps=8, draws=2000)
run_fits(bundle, jobs, "run", batch_size=2, segment_draws=bundle.segment_length, lanes=32)
```

Each chain has one ladder. During warm-up a finished temperature releases its
lane for a queued temperature, including one from a later ladder or fit in the
batch. The runner narrows the batch when few calibrations remain. Sampling and
admission use groups of up to `lanes // len(temperatures)` ladders in the original
fit and chain order. When a fit settles, the runner drops any calibrations it
began for later ladders of that fit. Each temperature keeps its random stream.
Changing the batch width can change floating-point rounding during calibration,
so a seeded fit can produce different trajectories and admission outcomes.
Each replica's local HMC transitions use
its frozen metric, step size and centring controls. Exchanges move positions in
the model frame. An exchange can put a chain where its gradient is not finite,
since the prior goes there and the exchange asks the log likelihood alone. The
chain then sits out its local steps, each counted as a divergence, until an
exchange takes the position away. The quorum leaves out a cold chain with
divergences at more than a tenth of its draws. A step that would take the chain
to such a point counts too, so their share is larger than the share of the
posterior there. If your posterior has such a region, raise the limit;
`thresholds=dict(max_admitted_divergent_fraction=1)` switches it off.
The runner streams one
posterior draw per completed cold transition and applies the usual quorum to
independent cold chains. Each started chain reports tuning work for every
temperature. A sampled chain also reports local divergences, gradient evaluations,
swap counts per edge and cold–hot–cold round trips per labelled walker.
The ladder, sample length, local step count and random-key scheme enter restart identity.

An interrupted replica batch resumes with `resume=True` (RKM 0.1.77). Between
calibration rounds, and between the sampling segments of a group, it commits a
checkpoint to the batch manifest's `lane_state`: the calibration lanes and their
queue, temperatures tuned but not yet sampled, the ladders being sampled, the
quorum inputs and the reports, with the traces written so far. Commits are spaced
as for other lane batches. A resume continues on the physical lane count the batch
started with, and refuses a device that cannot fit it. On a CPU, the resumed batch
writes the same trace blocks and outcomes as an uninterrupted one. The batch's first
commit follows the sizing of its lanes. A batch that stops before it, as when the
sizing finds no room on the card for one ladder, leaves no manifest: `resume=True`
starts it again in the same folder and goes on to the batches after it.

Prepared data that is equal in every fit of a replica batch is passed once
here too, by the same rule, and named in the manifest's `shared_inputs`: the
warm-up's lanes, the ladders of a sampling segment and the sizing of the lanes
take it without a lane axis. The sizing counts it once where it counted it for
every lane, so on a card a batch can be given more physical lanes than before,
and with them another order of its temperatures. The manifest's `lane_plan` has
the bytes of a lane's own inputs as `prepared_bytes_per_lane` and those of the
shared inputs as `shared_prepared_bytes`.

## Development

### Precompilation

The Julia sampler workload builds the NUTS method, resolves it, prepares
its driver, runs a transition under each stopping rule and prepares and runs
an adapting segment. It also prepares one transition for a target kernel as a
procedure that allocates nothing (`resolved_procedure`, then ReactiveKernels'
`prepare_nonallocating`). The optional JAX work generates code for diagonal and
dense NUTS and for the warm-up. It runs only in the extension that Julia
builds when ReactiveKernelsJAX is installed. It needs no Python. The setting
controls precompilation alone. Load the printer for JAX exports with any setting.

| Preference in `[preferences.ReactiveKernelMethods]` | Installed by `Pkg.add` | Checkout or unpacked path |
| :-- | :-- | :-- |
| Unset | Small driver and Julia sampler | Small driver |
| `nuts_workload = true` | Driver, Julia sampler and JAX if installed | Driver, Julia sampler and JAX if installed |
| `nuts_workload = false` | Small driver | Small driver |
| `precompile_workload = false` | No workloads | No workloads |

An installed copy lives at `packages/ReactiveKernelMethods/<slug>` in any
Julia depot and has no `.git` file or directory. To measure a user's first
call with the default settings, use such a copy and leave both preferences
unset. On one core, with Julia 1.10.12, ReactiveKernels 0.2.373 and the
dependencies already built, the Julia sampler build peaked at 2.94 GiB of
resident memory and took 254 seconds. The build with JAX was measured on an
earlier commit of 0.1.97 alone: 6.82 GiB and 758 seconds, where the Julia
sampler build took 2.45 GiB and 188 seconds. Expect more from this version.

Set the preferences as shown under [Install](#install) or with
`Preferences.set_preferences!`. PrecompileTools' `precompile_workload = false`
takes precedence even over `nuts_workload = true`. On Julia 1.10.12, replacing
`nuts_workload = false` with `precompile_workload = false` can reuse the old
image, so run `Base.compilecache(Base.identify_package("ReactiveKernelMethods"))`
in a fresh session of that project before importing the package to force a
new build.

`test/precompile_consumer/runtests.jl` checks the core and JAX images and the active
project's settings. The root, test and documentation projects of this
repository set `nuts_workload = false`.

## Verification

After resolving the environment, run:

```sh
julia --startup-file=no --project=test test/runtests.jl
python3 -B test/jax_parity.py
julia --startup-file=no --project=test test/brm_centering.jl
julia --startup-file=no --project=test test/brm_export.jl
julia --startup-file=no --project=test test/fit_diagnostics.jl
python3 -B test/left_out_chain.py
python3 -B test/fit_draws_report.py
julia --startup-file=no --project=test test/panel_export.jl
julia --startup-file=no --project=test test/orchestration_export.jl
python3 -B test/fit_acceptance.py /new/artifacts --kind fixed_dense --dtype Float64 --extended
python3 -B test/fit_edges.py /new/edge-artifacts
julia --startup-file=no --project=test test/fixed_dense_emit.jl /new/dense-replay
python3 -B test/warmuphmc_jax.py /new/dense-replay
julia --startup-file=no --project=test test/warmuphmc_emit.jl /new/replay-case
python3 -B test/warmuphmc_jax.py /new/replay-case
julia --startup-file=no --project=test test/warmuphmc_emit.jl /new/online-case online
python3 -B test/warmuphmc_jax.py /new/online-case
julia --startup-file=no --project=test test/warmuphmc_emit.jl /new/centring-case centring
python3 -B test/warmuphmc_jax.py /new/centring-case
julia --startup-file=no --project=test test/warmuphmc_bundle.jl /new/one-cell-bundle centring
python3 -B test/warmuphmc_lanes.py /new/one-cell-bundle /new/centring-lanes
julia --startup-file=no --project=test test/warmuphmc_bundle.jl /new/gaussian-bundle
python3 -B test/warmuphmc_lanes.py /new/gaussian-bundle /new/lane-output
julia --startup-file=no --project=test test/warmuphmc_ode_bundle.jl /new/ode-bundles
python3 -B test/warmuphmc_ode_bundle.py /new/ode-bundles
julia --startup-file=no --project=test test/warmuphmc_bundle.jl /new/precision-bundles precision
python3 -B test/warmuphmc_lanes.py /new/precision-bundles
julia --startup-file=no --project=test test/warmuphmc_pathfinder.jl
```

The import regression checks and the check of the warning that Julia's GPU sampler
gives run on CPU with a Python environment with JAX and the packages of
`python/requirements-fits.txt`:

```sh
JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE="$(python3 -B -c 'import sys; print(sys.executable)')" julia --startup-file=no --project=test test/python_imports.jl
JULIA_CONDAPKG_BACKEND=Null JULIA_PYTHONCALL_EXE="$(python3 -B -c 'import sys; print(sys.executable)')" julia --startup-file=no --project=test test/gpu_diagnostics.jl
python3 -B test/python_imports.py "$(julia --startup-file=no --project=test -e 'using Treebars; print(joinpath(pkgdir(Treebars), "python"))')"
```

`RKM_PYTHON_TESTS=1` includes the PythonCall checks in `runtests.jl` when that
interpreter is configured. The import tests compare fresh source trees before and
after imports and include a control that demonstrates bytecode writes;
`test/python_imports.jl` also starts `test/python_imports.py`. The flag also
includes the SVI row of `test/sampler_forms.jl`, which BRM builds.

`test/warmuphmc_rules.jl` (in `runtests.jl`) replays the method's NUTS
transitions through WarmupHMC's window code with a fresh step-size history.
It compares every step size, window, budget, halo, restart,
metric and draw, and it compares outcomes over seeds with native WarmupHMC.
WarmupHMC runs from a diagonal start and without reflections there, on targets
where its later rules do not act, so a pass does not show agreement with those.
`test/warmuphmc_later_rules.jl` checks four of the later rules the method has:
the one-sided limit, the rising gate, the round-trip check and the centring
part of the restart test. Each is compared with WarmupHMC's own function. The
limit, the gate and the centring part are also compared with WarmupHMC's
window code in runs where the rule acts. The round-trip check has no such
run: its test shows an update refused with an inverse that is made wrong for
the test. The whole-chain check of level walks is tested with the level
frames. The replay tests require WarmupHMC 0.3.65 or later.
`test/warmuphmc_transport.jl` checks the centring transport by itself: the
moved gradients against WarmupHMC's `_jointly_transport_halo!` and against the
target evaluated again in the new frame, in a frame of two coupled cells
against central differences, and that a change of centring evaluates the
target once. The whole warm-up with that transport is compared with
WarmupHMC's window code in `test/warmuphmc_rules.jl`.
`test/warmuphmc_jax.py` replays the same variates in the emitted module and
compares every carried value of every chain with the native run; set
`XLA_FLAGS=--xla_gpu_autotune_level=0` for CUDA. `test/warmuphmc_pathfinder.jl`
compares the starts of `pathfinder_start_method` with WarmupHMC's own in
distribution, 200 of each: on two Gaussians where each starts and how far its
first diagonal metric is from the true variances, and on a target with slow
tails how many starts are lost there and how many Gaussians are refused. The ODE bundle pair exports a
small model with an `rk_ode_rk45_tol` solve in Float32 and Float64 and checks
that the Float32 density and gradient evaluate in float32 with 64-bit mode on
and agree with the Float64 ones. Put `python/` (and
Treebars' `python/` for the lane test and the ODE bundle) on `PYTHONPATH`.

Run the fresh-process dense acceptance in both `Float32` and `Float64`.
It compares trace blocks and outcomes after warm-up and sampling interruptions
with queued chains, including an uncommitted tail. `--extended` also compares
standardized means and covariance matrices with a known Gaussian and the
old four-chain BlackJAX policy. The replay compares every carried value
between native Julia and JAX using the same random tapes.
`RKM_BRM_FIT_EXPORT=/new/bundles` enables streamed BRM exports in
`test/brm_export.jl`; `test/brm_fits.py /new/bundles /new/results` exercises their
public prepared-data interface through the same runner.

Set `RK_JAX_PYTHON` to the Python executable with JAX. Then
`test/brm_centering.jl` calls `test/brm_centering.py` to compare the emitted maps
with the native values, and `test/brm_export.jl` calls `test/brm_cdar.py` to check
the JAX start, density, gradient and adaptive restart against Julia. To keep the
fixtures for another run, set `RKM_BRM_OUTPUT` to an empty directory before
running the Julia tests. Setting `RKM_BRM_EMIT=0` skips map emission and the
Python check in `test/brm_centering.jl`.

The native tests write the method fixture used by the Python agreement test.
The fleet's canonical resolver supplies unregistered dependencies. Heavy runs
use the fleet compute token; GPU runs also require its GPU slot.

The `cdar` case of `test/brm_centering.jl` needs Enzyme's `dogfood` line in the
resolved environment (an exact `Enzyme=<checkout>=<commit>` overlay), as
`test/environment.jl` takes it. On registered Enzyme 0.13.220, BRM's native
gradient preparation for a `cdar` model raised `ConcurrencyViolationError`
before any centring kernel ran (November 2026). `export_brm_method` on such a
model prepares the same gradient.

The tests' BlackJAX reference (`test/rkm_blackjax.py`) was checked with BlackJAX 1.7.1
and JAX 0.12.0.1. Only the extended `fixed_dense` comparison uses BlackJAX's
deprecated `window_adaptation.base()` to generate reference draws.

## License and earlier implementation

This package is MIT-licensed; see [LICENSE](LICENSE) and
[third-party notices](THIRD_PARTY_NOTICES.md) for its reference implementations.
The compiler was restarted on 15 November 2026. The retired implementation is
preserved in repository history at commit
`42f22144292d3d893e52a46b9f96e8aa9a35fd18`, under `backup/2026-11-15/`.
The current tree retains only the historical authoring fixture used by the
documentation, in `docs/examples/archived_nuts_kernel.jl`. The archived compiler
is not a supported API.
