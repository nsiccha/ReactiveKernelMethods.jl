# Changelog

All notable changes to ReactiveKernelMethods.jl are documented here, newest
first. Historical entries also cover the retired nested packages.

Every landing that adds or changes public API (an export, a macro, a keyword,
a method, or documented behaviour a dependant can rely on) bumps the patch
digit in `Project.toml` and adds its entry under a new heading at the top of
this file. An entry that breaks something a dependant relies on says
**Breaking:** and what to change.

## 0.1.109

### ReactiveKernels 0.2.555

- **Breaking:** use ReactiveKernels 0.2.555 or later in the 0.2 series,
  ReactiveKernelsCpp 0.1.45 or later and ReactiveKernelsJAX 0.1.82 or later, both
  in the 0.1 series. Take the commits from [Install](README.md#install).
- **Breaking:** with ReactiveKernelsPPL, use 0.2.197 or later in the 0.2 series.
- **Breaking:** ReactiveKernels' `merge` and `compose` refuse two kernels that
  define one name by different callables, also where the callables say that they
  are equal. Use the same object in both, or choose one with `replace = (:name,)`.
- **Recompute results** of a model or kernel of yours in these cases. Earlier
  versions could give a number without an error.
  - It is prepared without allocations, and a condition or an arm of a branch
    gives a name its value, as `f(x) = (m = x[1]; m > 0) ? m : 0.0`.
  - It is prepared without allocations or for `prepare_device`, and a struct that
    holds an array asks for the array's type or has methods of its own, such as
    `length`. It now runs on Julia's own arrays and can allocate.
  - It calls a callable of yours that has an `==` or a `hash` of its own.
- **Print again, for JAX,** a module with one of these, which could be wrong
  without an error: a branch whose condition has a comprehension, in a kernel that
  a `Procedure` calls; the slope of `hypot` at the origin, or of `acosh` and
  `asech` at 1; a plate inside a plate over rows of which some have one entry.
  Then run `prepare_data` again.
- **Print again, for C++,** a file that you compile with GCC and
  `-march=native`, or for arm64. A product is now rounded before it is added, as in
  Julia. Before, `sqrt(a * a - b * b)` with `a == b` could give `NaN`. The functions
  for R and JavaScript evaluate the C++ once per call, where they did it up to three
  times.

### An argument of a bound call reads a reassigned variable when it runs

- A pure `@kernel` can again call a function of `bindings` with an argument that
  reads a local variable assigned more than once around the kernel, as in
  `value = told(c > 0 ? s : -s, s)`. The argument has the value that `c` has when
  the method runs, as in Julia. Earlier versions refused such a method when it
  was built, or kept the value that `c` had then. The name of its own that the
  refusal asked for, `c_now = c`, still works and fixes the value.
- The build takes no shape from such a variable. Where it finds none for the
  argument without it, as for `told(2c, s)`, it refuses and says what to write:
  an equation of its own, `a = 2c`, and an example of it in `hints`.
  `resolved_procedure` takes such an equation where the variable has a declared
  type, as in `local c::Float64 = 2.0`.
- A variable that has no value yet raises `UndefVarError` in the run that reads
  it, and the method runs once it has one.
- `jax_source`, `cpp_source` and `cpp_header` refuse a method with an equation
  that reads such a variable, and name the variable, since a printed program
  could only hold the value that it has now.

### A loop over columns, rows or entries means what it means in Julia

- **Another value than before, now Julia's:** in an update, a write into the
  variable of a loop over `eachcol(A)` or `eachrow(A)` now reaches `A`. In earlier
  versions `for q in eachcol(A); q[1] = 0.0; end` left `A` as it was, without an
  error. The same holds for `q .= x`, `q .+= x`, `copy!(q, x)`, a write in a branch
  or an inner loop, and `for (j, q) in enumerate(eachcol(A))`. **What to look
  for:** an update that writes into the variable of such a loop and uses it as a
  buffer of its own. Write `q = copy(q)` in its first line.
- **Another value than before, now Julia's:** a loop goes on over the array that it
  began with when its body gives the name of that array another value, as in
  `for x in v; s += x; v = 2 .* v; end`. In earlier versions the next round read the
  new array. The same holds for `eachcol(A)`, `eachrow(A)` and `enumerate(v)`. A
  write into the array, as `v .= 2 .* v`, is seen by later rounds as before.
- **Breaking:** an update is refused when it is built where such a loop would miss
  a write or a new array. In earlier versions most of these gave another value
  than Julia without an error. The message says what to write.
  - An update that the loop calls with `q` writes into it, a second name of `q` is
    written, or `q` is read after a line or a call has written into `A`. Go over the
    numbers: in `for k in axes(A, 2)`, take `q = A[:, k]` and put it back with
    `A[:, k] = q`.
  - An update that the loop calls gives the array another value. Write
    `rounds = copy(v)` before the loop and go over `rounds`. This is refused also
    where the loop makes no further round after the call, which was right before.
  - The loop both writes into the array and gives its name another value. Give the
    new value a name of its own in the loop.
- A loop that only reads its columns, rows or entries, and gives the array no other
  value, is built as before.

### An argument that would follow a later line is refused

- **Breaking:** an update is refused when it is built where it reads one of these
  after the line. Earlier versions gave another value than Julia, without an error.
  - A field of an argument that holds a state, after a line gives the caller's name
    another state: `q.u` after `inner = other`, in an update that is called as
    `act!(inner)`. It was the `u` of `other`. In Julia `q` is still the old state.
  - A field of an argument that holds a named tuple which an equation writes out,
    after a line changes what the field is computed from: `r.a` after `w[1] = 9.0`,
    with `total = sum(w)`, `e = (; a=total, k=x)` and the call `act!(e)`. It was
    the new sum. In Julia `r.a` is the sum at the call.
- **What to write:** for the value of the call, read the field in a line before, as
  in `before = r.a`, or call `act!(copy(e))`. For the new value, read the caller's
  name, `inner.u` or `total`. A later version can give the value of the call here.
- **Breaking:** an update that is called as `act!(inner)`, gives `inner` another state
  and also writes a field of it, as `q.u = 5.0` or `inner.u = 5.0`, is refused where it
  reads `q` after any line that gives a name a value or calls an update. That
  includes methods that were right, as `q.u = 5.0; n = 5; out = q.u; inner = other`.
  Read the field before such a line.
- What an equation makes of a state or a phase point follows a write into it, as
  before: `z.velocity` after `z.momentum = p`. An update that is not refused is built
  as before. The sampler programs under `generated/samplers` are the same.

### More lines that a method can have

Earlier versions refused each of these. No number changes in a method that built
before.

- **A comprehension over `a:b`** where both ends are sizes or numbers of the text:
  `D = length(v)` and `[f(v[k]) for k in 1:D]`, `[v[k] - v[k - 1] for k in 2:D]`
  or `[v[i] * p[j] for i in 1:n, j in 1:m]`. Over a number that the run gives it
  is still refused, since the build does not know how long the result is.
- **`zip` over tuples of tuples or of named tuples** that the update makes:
  `ps = ((v, w), (w, v))` and `for (a,) in zip(ps)`. The refusal asked for a tuple,
  which the text had.
- **Several names in one equation of a state:** `r, q = (w,), v` or
  `r, q = 2 .* w, v .+ 1`.
- **`first(x)` and `last(x)`** of a tuple or an array inside a value that is
  written to an entry, as in `out[2] = sum(first(pair))`.

### Refusals that name the cause

- A write to a field that `constants` fixes names the field and its value:
  "`t.inner.fast` is true, fixed when the method is built".
- `prepare_julia` names the input field that holds a `Symbol`, and shows the
  `constants` that take its place.
- `out[4:5] .+= v[1:2]` is refused as a range of entries, with the loop to write
  instead. It was "cannot infer sampler layout for a value that has no name".
- `r = 1:2` is refused as a range under a name. The advice to start the name from
  `zero(x)` is gone there.
- An array of another size than its name holds is refused with both sizes.
- `q = pair!()` for an update that returns two values, and
  `for (a, y) in zip((v, w), ps)` with a tuple written out in `zip`, say how to
  write the line.

### Faster steps of `prepare_julia`

- Each broadcast of a compiled method runs in a small function of its own, and
  no longer inside the one large function of the method. In a NUTS step with a
  diagonal metric and a cheap target, this took about 0.6 of the time with 100
  coordinates and about 0.9 with 10. With a dense metric the gain was 3 to 4
  percent. The machine was busy, so take these as rough figures.
- The results are the same to the last digit, and a warm call allocates what it
  did before. The first NUTS transition of a session was faster as well, and the
  package image did not grow.
- `julia_expr` shows the new form, `_julia_apart(bank) .= x .+ s .* y`. It is
  Julia's own broadcast, with its check of the lengths and its copy of an operand
  that overlaps the destination. Nothing changes for a caller.

### A function on JAX that compares a fixed `Symbol`

- `jax_source` prints a method whose Julia function is given a whole state, or
  another record, and compares a `Symbol` in it that the build fixed. An
  example is `mode_of(inner)` with `mode_of(t) = t.mode === :plain ? 1.0 : 2.0`,
  where `inner` was given the table `(; mode=:plain)` of `constants`. It was
  refused with "`===` of values that depend on data". A length that the build
  fixed, as in `zeros(t.k)`, is known to the function in the same way.
- A method that JAX refused is printed a second time, with the calls that built
  its records. If that is refused too, the message can name both refusals. The
  text of a method that printed before does not change.
- The refusal of a size, a loop bound or a branch no longer advises to declare an
  input as `data` that the method assigns. Such an input cannot be declared.
- Use ReactiveKernelsJAX 0.1.81 or later to print such a module. With an earlier
  one, Python prints a `SyntaxWarning` about `is` when it first loads the module,
  and does not load it where warnings are errors, as with `python -W error`. Print
  a module again if you have one from an earlier version.

### NUTS in JAX without a wait for the host at each step

- `jax_source`, `jax_kernels` and `jax_nuts_source` take
  `runtime_checks = :debug_check`. A failed check is then a
  `checkify.debug_check`, which a compiled program leaves out unless the caller
  collects it with `checkify`. On a graphics card each check of the default
  waits for the host. **Such a module refuses less under plain `jax.jit`**: an
  index outside an array reads another entry, and NUTS takes a transition number
  below 1, whose draws repeat those of the step-size search. The default stays
  `:raise`, and the fit drivers refuse a module of the new mode.
- A NUTS call checks the number of its transition once, before it does any work,
  and not a second time when it ends. It refuses the same numbers, with one
  exception: a single leapfrog step (`nuts_advance_method`) also refuses the
  largest integer where its transition does not end yet.
- The rules `:dynamichmc` and `:stan` store the state of a leapfrog step also
  where it diverged, and nothing reads it. Under `jax.vmap` the step therefore
  no longer copies the arrays of the waiting subtrees.
- Every draw and count is as before, to the last bit.
- **On a graphics card, also pass XLA's options for recorded loops** when you
  compile a module yourself. The README names them under "Author a sampler". A
  leapfrog step for many chains then took 18 to 45 percent less time than in
  0.1.108 by default, and 21 to 47 percent less with `:debug_check`. That was one
  card and a cheap target.

### Emitted C++, C and WebAssembly hold the round of a counted loop once

- A counted loop with two exits had its first round apart in the structured
  form of a method, as a second copy of the round, also where that copy was
  the same code. `resolved_procedure` now has the round once, and so do
  `resolved_kernel`, `cpp_source` and everything built from them. A step of
  the documented HMC sampler calls its target at one place there where it
  called it at two, as the printed program and compiled Julia do since 0.1.97.
- The rounds that run are the same, so the values and the number of target
  evaluations are too. A first round that is other code still stands apart.

### BRM's minibatch SVI on a GPU

- No check of a fit with `brm_svi_fit(...; device=:gpu)` calls the host from the
  compiled program any more. The checks of the model's own module still did. One
  that fails is now raised after the block of iterations, as the others are since
  0.1.108. Nothing changes in your call, and the numbers are the same. What this
  does to the time of a fit is not measured.

### The gradient of a field's hyperparameters in native Julia

- The step of the SVI fit with learned field centering no longer warns that
  `through_rows` is not concretely typed. Julia 1.10 infers no element type for a
  comprehension over two ranges inside another comprehension, so the terms now
  stand in an array of their own. They are added in the same order as before.

## 0.1.108

### ReactiveKernels 0.2.538

- **Breaking:** use ReactiveKernels 0.2.538 or later in the 0.2 series and
  ReactiveKernelsJAX 0.1.73 or later in the 0.1 series. The minimum versions of
  ReactiveKernelsCpp (0.1.36) and ReactiveKernelsPPL (0.2.188) stay. Take the
  commits from [Install](README.md#install), which now selects
  ReactiveKernelsCpp 0.1.39.
- **Breaking, for JAX:** a slice whose end lies outside the array now raises a
  `BoundsError` where the module gave numbers: `z[1:4]` of three rows that a
  `plate` computes, and `a[1:k]` of prepared rows, `z[1:k]` of a plate's rows or
  `A[:, 1:k]` of a matrix where `k` is data. With `runtime_checks = :nan` or
  `:checkify`, a module with a slice whose ends are data, or with a slice of a
  group's rows, now needs the JAX fork that `test/requirements-jax.txt` names.
- **Breaking, for C++ with ReactiveKernelsCpp 0.1.37 or later:** an exported
  function cannot have a name that the headers of macOS or Windows use, such as
  `time`, `signal`, `wait` or `itoa`. Give it another `name`, as `time_kernel`.
- **Breaking:** in a kernel, a `@traceable` helper with `on_error = :ignore`
  converts its result to the type that it declares. `f(x)::Int = x[1]` returned
  `1.5` for `[1.5]` and now stops with an `InexactError`.
- **Recompute results** of a model or kernel of yours in these cases. Earlier
  versions could give a number without an error.
  - It is prepared without allocations, and a `@traceable` helper takes an
    integer to a power that stands under a name and is negative, as
    `f(x, p) = x[1]^p` called with `p = -1`. It gave `0.5` for `x = [2, 3]` and
    now stops with Julia's `DomainError`. `x[1]^-1` is allowed as before.
  - A cell of a `plate` with bound data calls a method with an argument of the
    wrong type in an arm below a condition on a live value, as
    `x > 0 ? part(x, k / 2) : -x` for a `part(s::Float64, k::Int)`. It now stops
    with a `MethodError`, as in Julia.
  - A prepared `Procedure`, or a method from `prepare_device` on a processor,
    calls a function that draws from a generator, counts or assigns a global,
    and a later kernel collects parts of several vectors in a list. The function
    could run twice for one chain.
- **Export JAX modules again** in these cases, and recompute what they gave.
  - It has one of the slices above.
  - It takes `sqrt`, a logarithm, `asin`, `acos`, `atanh`, `acosh`, `logit`,
    `erfinv`, a fractional power or `Int` of a sum or difference of products, as
    `sqrt(a*a - b*b)`. On a CPU, JAX rounded such a product together with the sum:
    for `a == b` the root was `NaN` or about `1e-8` and is now 0, as in Julia.
  - An operand of a chain of comparisons gives a name of the chain another value,
    as in `n < (n = 9.0; 5.0) < 10.0`. The module compared with the old value.
  - It has an ODE whose right-hand side takes a `sqrt` without a domain check,
    as `sqrt(abs(x))`, and runs on a graphics card. Its numbers were right. A
    module of ReactiveKernelsJAX 0.1.66 to 0.1.69 takes the slower solver.
- **Export C++ again** if an operand of a chain of comparisons gives a name of
  the chain another value, as in `0 < k < (k = 50; 3) < 9`. The C++ read the name
  once and compared with the old value.
- C++ export takes a kernel that reads, after a `while true` loop, a local that
  only the loop assigns (ReactiveKernelsCpp 0.1.39). It stopped with "read before
  assignment".
- A kernel prepared without allocations no longer allocates for `sum(m; dims)`,
  `cumsum`, `maximum` or `dropdims` in a `@traceable` helper where the axis
  stands under a name. Copy such a result before you keep it. Column sums of
  `abs2` of a difference of two matrices are as fast again as before
  ReactiveKernels 0.2.510.
- On Julia 1.10, loading a package such as CategoricalArrays, DataStructures or
  NLopt after the first export or preparation no longer makes Julia compile parts
  of ReactiveKernels again.

### `prepare_device` measured a card's storage as a processor's

- `prepare_device(program, prototypes; to = CuArray)` without `storage` now
  works out the storage that a chain needs on the card. It took the number of a
  processor. Where `bindings` has a Julia function and a kernel of the method
  collects parts of several vectors in a list, a card can need more. The chains
  then failed, and `device_failure` said that their storage can have run out. No
  result was wrong. A `storage` that you gave by hand for this reason can go.

### A variable reassigned around a kernel in an argument of a bound call

- **Breaking:** an argument of a call to a function of `bindings` inside a pure
  `@kernel` that reads a local variable assigned more than once around the
  kernel is now refused when the method is built, as in
  `value = told(c > 0 ? s : -s, s)` with `c` reassigned in the enclosing
  function. In earlier versions, cases whose shape was known from the other
  operands built and read the variable's value when the method ran, whereas the
  method would now keep the value from the build instead. Give the value a name of its
  own before the kernel, as in `c_now = c`. A plain equation without a bound
  call, such as `value = 2 * c + s` with `hints`, still builds and reads the
  variable at the run.

### Shapes in pure `@kernel` equations

- A named tuple written without a semicolon in a pure `@kernel` equation, as in
  `r = (a=x, b=2.0)`, now has a shape without `hints`. It was refused before.

### The arguments of an update mean what they mean in Julia

- An update that writes into an array argument, as `x[i] = v`, `x .= v` or
  `copy!(x, v)`, writes into the caller's array. In earlier versions the update had a
  copy, and the method was refused if nothing in the update read the array after
  the write, or if anything else did. Write `add!(x, y)` where a refusal had you
  write `x = add!(x, y)`; the second form works as before.
- **Another value than before, now Julia's:** in earlier versions the write was lost
  without an error where the update also read the array after it, as in
  `r[1] = 9.0; out = sum(r)`, and no line of the method read the caller's array
  after the call. The array then kept its old value in a `MethodState` that you
  use for several calls of `run!`, and so did an observer's field that is written
  once per tree, also on a chain. Now it has the new value, and the next run goes
  on from that. An update that returns its new array is not affected, nor is a
  result of `compile_state_transition`, which starts from its inputs at each call.
- An update can give an argument that holds a named tuple or a random stream
  another value, as `r = (; r..., counter=0)` or `r = q`. The name stands for the
  new value from there on, and the caller's value stays as it is. Earlier
  versions refused such a line.
- Still refused, with the line to write instead:
  - An update writes into an array argument, and in another line gives the
    argument or the caller's name another array. The same holds for an array that
    the call shows through an expression, as `view(w, 1:2)` or `c ? w : y`, if the
    caller's array is read afterwards.
  - An update writes a field of a named tuple, copies onto it or draws from a
    stream, and gives the argument another value in a later line.
  - A line gives the name of an argument that holds a state another value.
  - A line gives the name of an argument a named tuple, and the build does not know
    the fields of what the call gave. Name them with `hints`.
- **Still another value than in Julia,** without an error, as in earlier versions.
  Read the field in a line before the write:
  - An update that is called as `act!(inner)` and assigns `inner = other`, both of
    them states, reads from its argument what `other` has.
  - An update that is told a named tuple with a field that an equation computes,
    and writes what the equation reads, reads the new value of the field.

### A depth limit above the arrays of a state

- **Breaking:** a call whose `max_depth` is above the number of levels that the
  given arrays were made for is refused at its start, before anything is
  written. Before, Julia stopped with a `BoundsError`, and only once a
  trajectory got that deep. The JAX module of a NUTS transition did not stop
  under plain `jax.jit`: it read and wrote the last level in place of the missing
  one, and went on with wrong trees and finite numbers. 0.1.105–0.1.107 do
  this. A dense chain stopped with "index outside array axis 1", since its counts
  of the depths were too short as well, and went on where only those were longer.
- **Who is affected:** whoever raises `max_depth` in a state that exists, or
  calls a resolved program or its JAX module with arrays made for a smaller one.
  `reactive_nuts_state`, `jax_nuts_source`, `bind_nuts` and the fit runners make
  the arrays from the same limit.
- **What to do:** make a new state, or build again, with the larger limit. In a
  state that you keep, write the larger arrays first and `max_depth` after them.
- The same holds for every array that an author's text declares with an input as
  its length, as `Vector{typeof(x)}(undef, n)` or `2^n`. `program_text` lists
  each as a line such as `holds at entry: size(pending_first, 1) >= max_depth`.
- In a JAX module the writer of `max_depth` in `WRITERS` refuses a known number,
  and so does a round. A traced number is a `checkify` check, which a module of
  `runtime_checks=:checkify` reports. Under plain `jax.jit`, a traced
  `max_depth` that did not come through the writer is still not refused.

### A dense metric that is not symmetric

- A dense `inverse_mass` that is not symmetric is refused with words of its own.
  They name two entries that differ and the ways out, `Symmetric(M)` for the
  upper half and `Symmetric(M, :L)` for the lower one. Before, the refusal was
  "must be positive definite", also for a product `L * L'` that is symmetric but
  for the last digit. This holds for NUTS, for `hamiltonian_monte_carlo` and for
  the start of a dense chain.

### NUTS where the log density is `+Inf` or NaN

- **Fixed: with `rule=:blackjax`, and so in `fixed_dense_method`, a chain could
  draw a state whose log density is `+Inf`, and then never moved again.** Every
  later transition diverged and returned that state. Such a state now has no
  weight, and the trajectory ends there as a divergence, as under `:dynamichmc`
  and `:stan` since 0.1.91. An observer gets the energy error `-Inf` there,
  which was `+Inf`, and the state no longer counts as accepted in
  `acceptance_rate`.
- **This is the one departure of `:blackjax` from BlackJAX,** which accepts
  such a state. For a target that never returns `+Inf` the draws are BlackJAX's,
  as before.
- **Fixed under every rule: a chain that stands at a log density of `+Inf` or
  NaN can now leave it.** Its caller may have started it there or moved it there.
  Before, no other state had weight against it, so each transition diverged and
  returned it. It now counts as a start at `-Inf` always has: the first state
  with a finite log density takes the draw. In the tree of
  `nuts_advance_state`, `energy0` is then `+Inf`, which was `-Inf` or NaN.
- **Fixed: `record_leaves=true` gave NaN in `leaf_weights` for a transition
  that leaves a start at `-Inf`.** All the probability now stands on the state
  that became the draw, also for a start at `+Inf` or NaN.
- **Not changed:** at a state whose gradient is not finite either, each
  transition diverges and returns that state. Give another start.
- **Not changed: the warm-up of `fixed_dense_method` can fail to leave such a
  start, also one at `-Inf`.** The step-size rule shortens the step after every
  transition that fails, so a chain that is still there after about three
  transitions stays for good, and every transition diverges. Start each chain
  where the log density is finite.
- **What changes for you:** for a target that never returns `+Inf`, with starts
  whose log density is not NaN, every draw stays the same to the last bit.
  Export a module or C++ source of NUTS again to get the repair. The text of
  every such export changes. Finish a fit with the export that began it:
  `resume=True` checks the files and refuses another export.

### BRM's minibatch SVI on a GPU

- **A failed runtime check of `brm_svi_fit(...; device=:gpu)` is now raised after
  the block of iterations in which it failed.** Before, every check called the
  host from inside the compiled program, in the loop over the stations. The
  checks of the model's own module still do.
- The term of the globals is generated from the package's source, also where
  BRM's Gaussian of an earlier window takes its place. The baseline of the
  coupling update comes from the station term that the fit already has. Both give
  the numbers of BRM's own fit as before, within the tolerance of the tests, `1e-9`.
- **The term of one station can be generated too, and this is switched off.** On a
  GPU the generated term took 1.2 to 2.1 times as long as the hand-written one,
  and its derivative needs Enzyme loaded. A fit takes the hand-written one, and
  there is no public option for the other.
- Nothing changes in your call. The time of a fit against 0.1.106 is not measured.

### `map` over a tuple, and sizes that the build knows

- `map(f, xs)` over a tuple of known length, with an `f` that calls no method of
  the state, now works in JAX, as in `xs = map(r -> r.x, records)`. The build
  writes the call out for each entry. A `map` over an array stays as it was.
- A condition on the size of an array that is made from sizes is decided when the
  method is built: `if length(v) > 0` after `v = zeros(0)`. Before, both arms
  stayed, and JAX refused `v[1]` in the arm that never runs. This holds where
  every line that gives `v` a value is `zeros`, `ones` or `fill` of sizes.
- `jax_source` takes a state that holds a record with a part that is `nothing`. It
  stopped there.

## 0.1.107

- `rkm_bundle.export_sources(directory, *, kind)` returns the export file
  digests recorded by WarmupHMC and fixed dense fits without importing
  generated Python. See [Shared fit orchestration](README.md#shared-fit-orchestration).
  To resume an interrupted fit, keep its original runtime. The restart
  identity includes `rkm_bundle.py`, which changed in this version.

## 0.1.106

### ReactiveKernels 0.2.531

- **Breaking:** use ReactiveKernels 0.2.531 or later in the 0.2 series,
  ReactiveKernelsJAX 0.1.69 or later in the 0.1 series and, for C++,
  ReactiveKernelsCpp 0.1.36 or later in the 0.1 series. `export_brm_method`
  needs ReactiveKernelsPPL 0.2.188 or later in the 0.2 series. Take the commits
  from [Install](README.md#install); earlier commits numbered 0.2.531 lack the
  loop running-time repair below.
- **Breaking:** `jax_source` and `jax_kernels` refuse a method whose functions
  read a global that is not `const`, as `scaled(w) = scale .* w` does after
  `scale = 2.0`. Before, the module kept the value that the global had at the
  export, also after it had changed. Declare it `const`, or make it an input of
  the method. This also holds for functions that a BRM model calls. Methods are
  built for Julia as before.
- **Breaking:** in a kernel, a name that is an input or a local value now always
  means that value. A kernel with an input `beta` that also calls the
  distribution `beta(a, b).logpdf(x)` stops with a `MethodError`. Rename the
  input, or write the distribution with its module.
- **Breaking:** `@kernel` finds more writes into inputs and shared values, and
  refuses them: through a tuple assignment, a splatted argument, a local
  function that assigns a name again, and `dropdims`. Make the array in the
  statement that writes into it. Where the module has a `copy` or `similar` of
  its own, write `Base.copy` or `Base.similar` there.
- **Breaking:** a size check that a kernel makes of its inputs
  (`input_check!`) now runs at each call from another kernel, also in a `plate`
  or a `scan`, and in JAX and C++. A call with a wrong size gave a wrong number
  there and now stops. An export stops if the check has no translation.
- **Breaking, with `prepare_device`:** for a target with a derivative rule of
  its own, two inputs that share memory are refused, and so is a write into an
  input by a function that the target calls. Pass a `copy`. `launch!` no longer
  compiles such a gradient for a device. Without a backend it runs on the CPU.
- **Breaking, on Julia 1.12:** the gradient of a dense regression with bound
  data can stop with an error that asks for Enzyme's `dogfood` line. Without
  that repair slopes could silently be zero. Enzyme also stops on gradients
  through a scaled `Diagonal` (`2.0 .* Diagonal(u)`; write `Diagonal(2.0 .* u)`)
  and through `Diagonal(u) .+ c` at `c = 0.0`, where slopes were wrong.
- **Breaking, for C++:** comparing a computed tuple with a constant one by
  `===`, or a field that holds `π` with `π`, now stops export with a
  `CppEmissionError`. Both were false without an error where Julia can give
  true.
- Prepared procedures with loops run faster (in measurements by the repair's
  handler, NUTS and HMC steps are at 0.90 to 1.06 of RKM's own Julia emitter's
  time, where NUTS took about twice as long with 0.2.496), and such a method
  starts with room for 4,096 numbers of each element type instead of 256.
- A prepared kernel that computes a `Bidiagonal` or a matrix whose type depends
  on input values (`Diagonal(u) .+ c`), and a gradient through any matrix that
  is not a plain array (`Diagonal`, triangular, tridiagonal, sparse or static),
  now allocates anew on each call instead of reusing a dense buffer (also in
  cells of a `plate` that return arrays).
- Preparing a fit with Householder reflections (`max_reflections`) no longer
  emits the false type-stability warnings about KrylovKit's solver
  (`rk_try_largest_eigenvalue`); ReactiveKernels 0.2.524 no longer counts
  untyped storage inside Julia's own inlined `deepcopy` and `@sync` as the
  caller's.
- More JAX modules written with `runtime_checks = :checkify` need the JAX fork
  that `test/requirements-jax.txt` names, and refuse another JAX on import:
  those that write into rows that the kernel computes, or read a slice of them
  whose ends are data.
- **Recompute results** of a model or kernel of yours in these cases. Earlier
  versions could give a wrong number without an error.
  - It calls `D.logpdf(z)` or `Mod.child(x)` with an input or a local value `D`
    or `Mod`, while a kernel object or a module of that name was in scope.
  - Several threads call one prepared kernel that was defined inside a
    function, and a statement assigns a name that the function also has.
  - It is prepared without allocations, and a declaration converts an array, as
    `p::Vector{Float32} = x + w` does for `Float64` vectors.
  - It is prepared (`prepare_nonallocating` or `prepare_ad`) and computes a
    `Diagonal`, triangular, tridiagonal, sparse or static array (such as
    `2.0 .* Diagonal(u)` or `SVector(1.0, 2.0) .* u`), or a matrix whose type
    depends on input values (`Diagonal(u) .+ c`), and passes it to a function
    with different methods for those types.
  - A prepared `Procedure` or device method passes a tuple or named tuple that
    holds one array twice, as `(n, n)`, to a helper that writes into it, or a
    kernel does so with one view held twice, as `(v, v)`.
  - It has the gradient of an ODE solve in the start time or in an output time
    at which the right-hand side jumps.
  - It is a Gaussian regression with bound data that divides by a very small
    scale, or whose bound integers can wrap.
- **Export C++ again** if a kernel or method compares a `Symbol` held in C++
  (from a named tuple, a tuple, a vector or a condition) with a literal
  `Symbol` by `===` or `!==`, as in `t.mode === :plain`, or compares a `Symbol`
  with a string of the same text by `==`. Before ReactiveKernelsCpp 0.1.36,
  `===` was always false (`!==` always true) and `==` with a string was true,
  without an error. C++ printed by 0.1.105 or earlier versions stays wrong
  until it is printed again. Two held `Symbol`s can now be compared by `===`
  as well.
- **Export JAX modules again** in these cases, and recompute what they gave.
  - A `plate` takes one argument with a single entry beside others with
    several.
  - It reads or writes `rows[k]` of rows that the kernel computes, with an index
    that can lie outside them.
  - A check of an input's size was left out where `prepare_data` alone read the
    input.
  - Its gradient passes `sqrt` at 0. The slope there is now 0, as in Julia, and
    was infinite.

### A field that a held state fixes when the method is built

- A state can hold another one whose equation the build decides, as
  `centering = isnothing(prior) ? nothing : prior.shift`. Without a prior,
  `centering` is `nothing`. The state that holds it as `inner` can now ask for
  the field: `isnothing(inner.centering)` is decided when the method is built,
  as in the held state's own text. The same holds for `outer.inner.centering`,
  for an update that is handed the state, for the field as an input of another
  state or as an argument, and for a `Symbol` and a `Bool` from a table of
  `constants`. Earlier versions stopped with "cannot infer sampler layout for
  inner_centering".
- A wrong result without an error is repaired. Where the call gave an input
  `inner_centering` and there was no prior, the held state took the arm for
  `nothing` and its holder the arm for a value. Both take the arm for `nothing`
  now, and the input has no effect, as where no state holds `centering`. Rerun
  a method that was given such an input. An input with that name in the header
  of the text itself is the text's own value, as before.
- `isnothing(inner.seen)` is decided too where an update of `inner` has given
  `seen` the value `nothing`. It was refused.
- A field of this kind among the `outputs` is refused in words that say why.
  For a state that nobody holds, the call ended in a `TypeError`.
- A copy has such a field too: `isnothing(snap.centering)` after
  `snap = inner` or `snap = copy(inner)`, and `isnothing(rec.centering)`
  after `rec = (; inner..., extra)`. Once a line has given the copy's field a
  value of the run, as `snap.centering = 3.0` does, it has that value.
- **Breaking:** The field of a copy cannot be `nothing` or a `Symbol` in one
  place and a value of the run in another. A text that reads it before the
  line that writes it, or after a line that the run can leave out, is refused
  when the method is built. Read `inner.centering`, or give the value of the
  run a name of its own. Most of these texts were refused before. One kind
  gave a wrong result without an error: after
  `if n > 5; snap.centering = 3.0; end`, the question
  `isnothing(snap.centering)` was answered with `false` where the run had
  left that line out. Rerun a method with such a text. Giving the copy to a
  function, copying it again and returning it among the `outputs` each count
  as a read of the field, also where nothing uses it.
- The method keeps the field under the name `snap_centering`, and a text
  that asks for that name gets the same answer and the same refusals.
- A function of Julia that is given the whole state, as in `f(inner)`, gets
  such a field too, `nothing` or a `Symbol`. The field was left out of the
  named tuple that the function got: a function that read it stopped the run
  with "type NamedTuple has no field centering", and one that only counted the
  fields or asked `hasproperty` gave a wrong result without an error. Rerun a
  method with such a function. A named tuple among the `outputs` has the same
  fields as before, without this one.
- Compiled Julia runs a function that is given a record with a `Symbol` in
  it, as `f(inner)` where `inner` was given the table `cfg = (; mode=:plain)`
  of `constants`, and gives such a record back as an output. The method was
  built, and the run stopped with "Julia scalar result does not match its
  prototype" or "unsupported Julia quantity Symbol".
- A line that only asks whether a value is there, as `on = isnothing(prior)`,
  `on = !isnothing(prior)` or `on = prior !== nothing`, gets the answer when
  the method is built. Without a prior it was refused with "cannot infer
  sampler layout for on", and so was the comparison of a prior that is a named
  tuple, and the question for an argument that a call leaves out.
  `on = isnothing(prior) ? true : false` was the way around it.
- Where a held state holds another one as `inner` and the call gives a value
  `outer_inner`, the refusal "names two things here" says `outer_inner`, and
  not `inner`.

### `check_program` accepts a copy of which the scheduler left out one half

- With `cache_mode=:auto`, a copy of fields carries a field and its cache
  flag, and the scheduler leaves out the half that nothing needs.
  `check_program` refused some programs with such a copy, although they give
  the right values: "tests the cache flag ..., which is true on a path where
  ... is not current" where nothing reads the field any more, and "copies ...,
  which is not available on every path" where the flag is written again before
  a branch tests it. It now accepts both. An instruction or an output that
  reads a stale field is refused as before.
- In return, `check_program` no longer reports a cache flag that is wrongly true
  where nothing reads its field any more. Such a program reads no stale value,
  but it can leave out an evaluation that the method asks for, and its result
  can differ from the method's: a later copy of fields that finds a field not
  current leaves it out, and the program computes the destination from its own
  equation.

### What a loop wrote into a nested tuple was lost

- **Rerun a method that has such a loop.** A loop over `zip(rows.items)`, or
  over `zip(row)` inside a loop over `zip(rows)`, could write the entries, and
  the method then gave `rows` back as it came in. There was no error. Versions
  up to 0.1.105 do this. A loop over `zip(rows)` itself was right.

### A call with another value than `constants` fixed took the wrong branch

- **Check calls of a method that was built with
  `constants=(; bucket=(; fast=true))` and the input `bucket`.** A call with
  `fast=false` in `bucket` ran the branch for `true`, without an error.
  Versions since 0.1.94 do this. The call is now refused, and the error names
  the field and both values.
- The interpreter, compiled Julia and a resolved program check each field. C++,
  C and wasm check flags and integers. A refused call returns the status 1 there,
  without a message, and writes no output.
- JAX checks a value that it can read while it traces. **It cannot see one that
  `jax.jit` traces or that `jax.vmap` maps.** Leave such a field out of the
  traced or mapped record, or mark it static. A `Symbol` is not checked there.

### A slice that the interpreter returned changed with its array

- **Rerun code that keeps a slice from `run!` and then writes into the array
  that the slice came from.** For `y = a[:, k]`, `run!` returned a view of
  `a`. A later write into `a`, by the caller or by a later run, changed the `y`
  that was kept. There was no error. Versions up to 0.1.105 do this. The slice
  is now a copy, as in Julia. Compiled Julia was right.
- A kernel of `bindings` that declares the types of its inputs takes such a slice
  in the interpreter too. It was refused.

### JAX read a transposed vector in a tuple as a vector

- **Rerun JAX modules of a method in which a tuple or a named tuple holds a vector
  first and a transposed vector there later.** With `r = (w, v)` and then
  `r = (w', v)`, `sum(r[1] .* w)` was the sum of the squares of `w`. Julia adds the
  products of all pairs. There was no error. Versions up to 0.1.105 do this.
- `jax_source` now refuses such a line and names the part, as it does for `r = w'`
  after a vector. Compiled Julia stops there when it runs, and the interpreter has
  Julia's value.

### A tuple with one part was read as the part

- **Rerun methods that give a tuple with one part to a name, as in `r = (w,)` or
  `r, q = (w,), v`, or that return one, as in `return (w,)`.** `r` was `w` itself,
  so `r[1]` was the first entry of `w`: with `w = [2.0, 3.0]`, `sum(r[1] .* w)` was
  10.0, where Julia has 13.0. There was no error. Versions up to 0.1.105 do this in
  the interpreter, in compiled Julia and in JAX.
- `r` is now the tuple. An equation of a state, a tuple with two or more parts and a
  named tuple were right.
- An update that is written outside a state now also takes `r = (w, v)` and
  `a, b = r`. Both stopped with "method tuple assignment".

### Lists of parts, and states that an update makes

- `made = map(part -> scaled(part.x, part), parts)` calls a method for each
  entry of a tuple. The values can differ in size and can be named tuples.
  Several lists go side by side: `map((part, w) -> ..., parts, weights)`. For
  an array the form is a comprehension.
- A state can hold a list of states: `parts = map(member, xs, ys)` makes one for
  each entry of the lists. An update runs over them with
  `for (part, step) in zip(parts, steps)`, and `parts[1]` is the first of them.
  A part can be an argument of another part's method.
- A text that gets such a list as an argument can call the parts' methods, also
  those without `!`: `y = scaled(part; by=step)` or `move!(part; by=step)` in a
  loop `for (part, step) in zip(parts, steps)`, and
  `map(part -> scaled(part; by=2.0), parts)`.
- An update can make a state of its own, as in `c = counter(0, 0.0)`, step it
  and read it. The line makes the state anew each time it runs. In a loop over
  `zip`, each part has one of its own. Where the text has a method `counter`
  itself, `c = counter(x)` calls that method.
- Define a state above the text that holds it or makes it.
- `constants` can fix some fields of the named tuples in a tuple that is an
  input too, as in `constants=(; parts=((; wide=true), (; wide=false)))`. The
  other fields are values of the run.

### `nothing` and defaults

- An argument of the built method that has a default, as in `step!(; by=2.0)`,
  takes it where the inputs have no value for it. The build was refused.
- A kernel of `bindings` can be given `nothing`: written out, by a name that
  the build knows to be `nothing`, or by a name of `constants`.
- A method can hand `nothing` on by a name of its own, or by a default that is
  left out. A branch such as `isnothing(sweeps)` in the method that it calls is
  decided when the method is built. Where the other arm called an update, the
  build stopped with "no update `pull!` is defined here".

### More values have a shape without `hints`

- Arrays made from sizes: `zeros(d, length(x))`, `ones(size(x))`,
  `fill(1.0, 2 * d)`, also with a name that only such a size is given to, as in
  `d = length(x)`. `zeros(d, d)` with one such name twice has a translation to
  JAX too.
- `repeat(x, n)` and `repeat(x, n, m)`.
- A choice by a size, as in `size(V, 2) == 0 ? a : b`, where the two arms can
  differ in size. It has the shape of the arm that is taken.
- A choice between two matrices of one row, or between two transposed vectors.
  Between one of each there is still no shape.
- Parts between sizes: `x[d+1:end]`, `T[2:end, 2:end]` and `reshape(x, size(T))`.
- Linear algebra: triangles, `Diagonal`, `diagm`, `tril`, `triu`, `inv`, `\` and
  `/`, and the parts of `cholesky`, `qr` and `eigen`. Also `vcat` and `hcat`,
  `sum(A; dims=2)` and its kin, `only`, and `zero(eltype(x))`.
- A comprehension that alone gives a name its value, as in
  `r = [d[p[k]] for k in eachindex(p)]`. A range `1:n` still needs an example,
  since the run gives `n`.
- Arrays whose sizes do not go together are refused with both sizes.
- `zeros(Int, n)` and a size that two arms give differently still have no shape.

### Comprehensions and indices in updates

- The cell of a comprehension can call a function of `bindings`, as in
  `out = [f(v[j]) for j in eachindex(v)]`. JAX maps the cells and has no loop.
  `sum(f(x) for x in v)` stays refused for such an `f`.
- In a loop over `k`, a comprehension can call a method with a column of the
  round, as in `[cell(data[:, k], s) for s in shifts]`. It was refused.
- In a loop over `k`, `rows = table[:, k]` followed by `x[rows]` or `x[rows] = y`
  reads and writes at all these indices. The method was built and stopped with a
  `MethodError` when it ran.

## 0.1.105

### ReactiveKernels 0.2.496

- **Breaking:** use ReactiveKernels 0.2.496 or later in the 0.2 series,
  ReactiveKernelsJAX 0.1.58 or later in the 0.1 series and, for C++,
  ReactiveKernelsCpp 0.1.32 or later in the 0.1 series. ReactiveKernels
  now also needs MutatingFunctions 0.1.16 and EnzymeCore 0.8.13 or later.
  Take the commits from [Install](README.md#install).
- **Breaking:** a kernel that calls another kernel checks more of the types
  that the called one declares. An argument of another type can now raise a
  `MethodError` where it went through before, also in a kernel passed as an
  input and in a `plate` over bound rows. Supply the declared type or widen
  the declaration.
- **Breaking:** a kernel that only wraps a typed result of another one keeps
  that type. Giving it the result through `have` as a value of another type
  can raise a `MethodError`. Give `4.0`, not `4`, for a `Float64`.
- **Breaking, with `prepare_device`:** if a branch or a loop has to copy an
  array whose type the kernel inspects, the build or the first `launch!`
  stops and names the input. Give the reassigned array a name of its own.
- **Breaking, if your own `value_and_gradient` runs Enzyme on a kernel prepared
  with `bound` data:** a gradient that worked can now stop with an error. The
  same holds if such a kernel is a step of another kernel.
  - The kernel returns an array that may be one stored at binding:
    `repeat(w)`, an array inside a list or a `Ref`, a result of a function
    outside Julia such as `logistic.(w)`, or a result of an input without a
    concrete declared type. Declare the type of the result and return a copy:
    `x::Vector{Float64} = logistic.(w)`, then `copy(x)`.
  - The kernel has a call with an empty list of keywords, as in `*(A, q;)`.
    Leave out the `;`.
  - The kernel returns a matrix together with a column or the `vec` of it.
    Registered Enzyme 0.13.242 refuses this, and Enzyme's `dogfood` line
    differentiates it since `fe200e1fb`.
  - Enzyme raises `EnzymeRuntimeActivityError`, also for a kernel that returns
    a number. This can happen for a loop inside a dotted call, as in
    `2.0 .* [w[i] * q[i] for i in 1:n]`. `prepare_ad` on its sum and
    `prepare_ad_pullback` on its vector work on the `dogfood` line, and raise
    the same error on 0.13.242. On 0.13.242 it can also happen for a `plate`
    whose bound data choose between branches. Use `prepare_ad_pullback` there.

  A target given as `logdensity` with `ad_backend` binds no data: the data are
  an input, and the result is a number. These limits can reach it only if the
  model itself calls a kernel prepared with `bound` data.
- **Recompute results** of a model or kernel of yours in these cases.
  Earlier versions could give a wrong number without an error.
  - A `let` binds a name to a value computed from the same name, as in
    `let a = exp(a); log(a); end`. Export such a kernel again too.
  - Two kernels in different modules have the same text and call functions
    or read data of the same name. The second could use those of the first.
  - You prepared a kernel with `bound` data and wrote into an array that it
    returned. Later calls returned what you had written.
  - A function that the kernel calls asks for the type of an array it is
    given. A view could pass as an `Array`.
  - You used `prepare_ad` on a non-allocating kernel that gives a comparison
    such as `w .> 0` to a function with a method for `BitVector`. The function
    could get a `Vector{Bool}`, and the value and the gradient could be wrong.
- **Regenerate JAX modules** in these cases.
  - They call `cld`, or `div` and `rem` with `RoundUp` or `RoundNearest`, on
    floats. `cld(3, 0.3)` gave 10 in place of 11.
  - They put a type into a tuple, or read a name after `let a` or `local a`
    before it has a value. The second kind now stops at export, also for a
    name that only a loop assigns if that loop may take no step. Give the
    name a value before the loop.
  - They pass an array inside a tuple or a record to a function that has a
    separate method for `Vector`. Export now stops where the module cannot
    tell a view from a `Vector`. Declare the input's type.
  - Under `jax.jit` their gradient failed with `UnexpectedTracerError`.
  - You put a module function in a branch of your own `jax.lax.cond`, and an
    array that it reads can be empty. JAX stopped there while tracing, also
    where the branch is not taken.
- C++ printed for the exception runtime from `vec` of a computed matrix, or
  from `permutedims` of a vector, works with clang. Print it again.
- The stored modules in `generated/centering_kernels.py`,
  `generated/samplers/jax/riemannian.py`, `test/generated/synchronized.py`
  and the dense bundles of the tests have new text for the reads, the writes
  and the `min` and `max` of an array that can be empty. For arrays with
  entries JAX traces the same operations as before, and the results are equal
  bit for bit.
- `test/requirements-jax.txt` names the commit of the JAX fork that
  `jax_requirements` of this ReactiveKernels selects. It can differentiate a
  scan with a runtime check inside `jax.checkpoint`.

### Chains share the target's data in a mapped JAX module

- A resolved module written with `runtime_checks = :checkify` no longer copies
  data that chains share once per chain where a branch evaluates the target.
  Under `jax.vmap`, `jax.lax.cond` copies all that its arms read when chains
  differ in the condition. Such a branch is now
  `rkm_checks.guarded(condition, yes, no)`, which keeps one copy.
- In one round of 64 chains on a 1003 by 100 matrix, a copy for each chain was
  an array of 51 MB. On the CPU the temporary memory of the compiled round
  falls from 71 to 20 MB in the dense warm-up and from 53 to 14 MB in the
  adaptive one.
- Each chain uses its random keys as before. A density or a gradient can
  differ in its last digits, since one matrix for all chains may be summed in
  another order than a copy for each. A long run with the same seed can then
  follow another path, as after any change in rounding.
- **Breaking:** a module written by this version needs the `rkm_checks.py` of
  this version. Take both from one release. Existing modules run with the new
  `rkm_checks.py`. Modules of the default `runtime_checks = :raise` still
  write `jax.lax.cond`.

### Transposed vectors that the build missed

A name keeps a transposed vector as a matrix of one row, so the build refuses a
line that treats the two differently. It missed the cases below. Compiled Julia
or a JAX module then gave another value than plain Julia, without a message.

- **Breaking:** a comparison is refused where the shape of an operand depends
  on this. After `r = transpose(w)`, the line `x = r * w == 5.0 ? 1.0 : 2.0`
  gave 2.0 in compiled Julia for `w = [1.0, 2.0]`, where Julia gives 1.0. Write
  `dot(w, w) == 5.0`.
  - The same holds for each part of a chain, as in `u < 3.0 < r * w`, for
    `r * w in (5.0, 6.0)`, `cmp(r * w, 5.0)` and `allequal((r * w, 5.0))`.
  - `r * w == r * v` and `5.0 in r * w` are built as before.
  - The build does not see a comparison inside a function, as before. With
    `seen(v) = v == 5.0`, the calls `seen(r * w)` and `any(seen, (r * w, u))`
    are built, and compiled Julia can give another value than Julia, without an
    error. The same holds for `any(v -> v == 5.0, (r * w, u))` and for the
    generator in `any(v == 5.0 for v in (r * w, u))`. Write `dot(w, w)` there in
    place of `r * w`, and give a function `w` in place of `r`.
- **Breaking:** the build finds a transposed vector by the type of a result, as
  in `r = transpose(f(w))` with a function `f` of your own. Before, `r` could
  take its shape from `hints` or from an earlier `r = zero(A)`. A later
  `p = r * w` is now refused. `sum(r)` and `r .* A` are built as before.
- **Breaking:** the arms of a choice are compared by their types too, where the
  build knows no shape: `u > 0 ? A : transpose(f(w))` is refused, and so is
  `u > 0 ? w : g(w)` where Julia infers that `g` returns a matrix. The entry of
  0.1.99 named this gap. For the second one the interpreter was wrong as well,
  where a line asked for `size(r, 1)`.
- **Breaking:** `jax_source` refuses a line whose result has another number of
  axes than its example, or can have. This matters where Julia infers no type,
  as for `g(w) = transpose(scale .* w)` with a global `scale` that is not
  `const`.
  - After `r = u > 0 ? w : g(w)`, the module gave 10.0 for `sum(r .* w)` with
    `w = [1.0, 2.0]`, `scale = 2.0` and `u = -1.0`, where Julia gives 18.0.
    Write `vec(g(w))`.
  - The same holds for an array in a record or a tuple, and for each name of
    `r, q = f(w)`. A choice between two such records is also refused where only
    their numbers differ in type, since their arrays cannot be compared then.
  - Some lines that gave the right value are refused with these, such as
    `sum(r)` after the `r` above.
  - Such a method is still built for Julia. Compiled Julia stops with a
    `DimensionMismatch` when the arm of the other shape runs, as before.
- Where the type leaves open whether a name holds a transposed vector or a
  matrix, only a line that treats the two differently is refused. Write
  `r = vec(f(w))` and then `transpose(r) * w` for a vector, or `r = zero(A)` and
  then `r .= f(w)` for a matrix.

### Householder reflections in the batched warm-up

- `warmuphmc_prototype(T, d; max_reflections=16)` adds the `:adaptive` frame
  of WarmupHMC 0.3.64 to `warmuphmc_method`, in Julia and in JAX. At the end of
  a window each chain can replace its diagonal metric by up to 16 Householder
  reflections with a diagonal of their own. This helps where a narrow direction
  runs across several coordinates whose separate scales look right. Any cap
  from 1 to 16 is accepted.
- With `metric=:pathfinder` each restart chooses among the diagonal,
  Pathfinder's factor and the reflections.
- The default stays `max_reflections=0`, the diagonal metric. It emits the same
  JAX module and runs the same program in Julia as before.
- The option selects `halo=:ring`, so a chain stores its window: 1.5 MiB at
  d = 100 and 15 MiB at d = 1000 in Float64. It also makes a leaf slower, and
  fits on a GPU are slow: 14 s for 256 chains at d = 100, where a round of 256
  leaves takes 0.07 s. The [README](README.md#warmuphmc-warm-up) has the
  measured times.
- A few narrow directions among many coordinates can go unnoticed, because the
  restart test uses the mean over all coordinates, as WarmupHMC does. In a
  window of 1,000 coordinates that already had the right separate scales, two
  narrow directions did not make the chain leave its diagonal.
- A caller that runs single rounds must run the method's `between` step
  when `window_pending` is set. `run_fits` and the quorum driver do so.

### Faster first use of NUTS as a procedure

- An installed copy also precompiles a NUTS transition that is prepared as
  one procedure without allocations (`resolved_procedure`, then
  ReactiveKernels' `prepare_nonallocating`). On 0.1.103 with one CPU, preparing
  one and calling it once in a new session took 6 to 8 seconds with this step,
  and 44 without it. Building the package took 47 seconds of CPU time more, and
  its image 21 MiB more. Checkouts, and copies with `nuts_workload = false`,
  are built as before.

## 0.1.104

### A name that a held value already has

- **Breaking:** A text that gives `inner_total` a value of its own, and holds
  a state as `inner` that keeps a value `total`, is refused when the method
  is built. The method keeps `inner.total` under the name `inner_total`, so
  the two were one value, and earlier versions gave a wrong number without an
  error. With `inner_total = 10 * inner.total` in an update, `inner.total` was
  40 after it, where the state had made it 4. With the equation
  `inner_total = 100 * n` the text read 4 for its own value of 200.
  To change what `inner` holds, write `inner.total = ...`. Otherwise give the
  value of the text another name. Rerun a method that has such a name.
- The same holds for `z_position` beside a phase point or a named tuple `z`
  with the field `position`, for the fields of a copy (`y = copy(z)`), of a
  named tuple that an update makes and of the results of a kernel, for the
  parts of a `zip` and for the entries of an array of named tuples.
- A line that only repeats the value, as `z_position = z.position`, is refused
  too. It was right as long as nothing wrote either of them. Read
  `z.position`, or use another name.
- Two observers keep such names apart. Where one holds `held = copy(z)` and
  the next one assigns `held_position`, the second one's value started from
  the first one's copy and was wrong.
- These names stay as they are. `outputs` can ask for `inner_total`, and an
  input of that name carries the held value, as long as no update assigns it.
  A name of `constants` is the text's own. An input `n` that the line of the
  held state does not give is the text's `inner_n`, which the text may assign.
- A text that gives `z_position` its own value before it first reads
  `z.position` is built as before: the two were apart there.
- A name that no held value has is the text's own. Where `outer.inner` is a
  state, a phase point or a named tuple that the state's equations make, the
  method keeps `outer_inner_total` and nothing under `outer_inner`, so a text
  can assign `outer_inner`. Earlier versions were wrong in two such texts:
  - With `outer_inner = (; total=70)` in an update, `outer_inner.total` read 4,
    the value of `outer.inner.total`, and not 70.
  - With `outer_p = 7.0` in an update, where `outer` holds a phase point `p`,
    the output `outer_p` was that point and not 7.0.

  Rerun a method that has such a name.
- The kernel of a phase point can read one result of a kernel that gives
  several, as `half = sum(two(position).slope) / 2` does. Earlier versions
  stopped with "cannot infer sampler layout". `slope` is no field of the
  point `p` there, so a text can assign `p_slope`.
- The kernel of a phase point can call one such kernel twice, as
  `sum(two(position).slope) + sum(two(3 .* position).slope)` does. Earlier
  versions stopped with "duplicate recipe for p_slope".
- Some texts that gave right numbers are refused with the others: one whose
  `inner_total` is itself a state, a phase point or a named tuple, and one
  that assigns `inner_made` where an update of `inner` makes the named tuple
  `made`. Give such a name another spelling.

### Hold the NUTS tree in a state of your own

- `nuts_tree(; value_and_gradient, rule, metric)` returns the NUTS tree for a
  sampler of your own. Give it in `bindings` of `compile_state_transition` and
  hold it in a state, as in `tree = nuts(z; step_size, max_depth, key)`. A
  call of `step!(tree)` makes one transition, with the draws of
  `reactive_nuts_method` for the same key.
- Your state can change what the next transition uses, for example with
  `z.inverse_mass = scales .* scales` after a window of transitions. It can
  listen at each leaf with `observe_leaf! = see!`, where `see!` is an update of
  your state, and it reads the values named by `nuts_outputs` as `tree.n_states`.
- The tree brings its kernels, draws and array shapes. `divergence_threshold`
  is 1000 where it is left out. The manual page "Adding code to a sampler" says
  when to hold the tree and when to give an observer.

### Give a name `nothing` in an update

- **An update can give a name `nothing`, or a `Symbol` of `constants`.** This
  lifts the 0.1.94 refusal ("`nothing` in an update", and the refusal of four
  unloaded GPU SVI texts where an update gives a name `nothing`).
  `frame = nothing`, then `frame = (; shift=prior.shift)` under
  `if !isnothing(prior)`, then `isnothing(frame) ? a : a + frame.shift` builds
  and gives what Julia gives. The value can also be an argument of a call, a
  field of a named tuple that a line writes, or what an update returns.
  An argument that holds one can take a value of the run in the update, as in
  `how = 2p.y`. 0.1.103 refused that.
- The build follows such a name through the text, since the run has no value
  for it. It refuses the text where runs of the method can differ in what the
  name holds, and the words name the cause:
  - a line under a condition of the run, in a loop or after a `return` or a
    `continue` that the run can take gives the name the other kind of value;
  - a line after the loop reads a name that only the loop gives such a value;
  - one update leaves a field of the state with a value of the run and another
    leaves it with `nothing`. The words quote both calls.
- A literal `true` or `false` in a call, as in `add(x; whole=true)`, decides
  `if whole` when the method is built, if the update does not assign `whole`
  (lifting the 0.1.94 rule that took no knowledge from a literal flag in a
  call). The arm that is not taken is not in the printed program, and it can
  now read what that call has no value for.
- The refusal of `add!(x; by=a > 0 ? nothing : y)` names the argument `by`.

## 0.1.103

### Loops over `zip` gave wrong numbers

- **A loop over `zip` keeps what a part gives a name from around the loop.**
  0.1.102 could give a wrong number without an error. The next part and
  the lines after the loop went on with what the name was before the loop.
  This applied to a parameter with the default `nothing` that a part
  assigns, and to a name that takes a named tuple with other fields in a
  part. With `last=nothing`, a loop that adds
  `isnothing(last) ? 1.0 : last` and then sets `last = x * by` gave 2 for
  `xs = (2.0, 3.0)` and `steps = (10.0, 20.0)`, where Julia gives 21.
  Rerun a method that has such a loop. A loop was right where each part
  assigns the name before it reads it and nothing reads it after the loop,
  as with a scratch value `tmp = x .* by`.
- Each part of such a loop can give the name a value of another size.
- A loop over `zip` inside another one can use names of its own, and a name
  can take its first named tuple in a part. Both were refused.
- A question about the type of a value made from a part, as in
  `isnothing(y)` or `y isa Number`, no longer stops the build with
  "type Tuple has no field 1".

### Load the JAX printer explicitly

- **Breaking:** Add `ReactiveKernelsJAX` to the project that writes JAX code.
  Use the same ReactiveKernels repository revision as the core and the
  `packages/ReactiveKernelsJAX` subdirectory (see [Install](README.md#install)).
  Run `using ReactiveKernelsJAX` before calling `jax_source`, `jax_kernels`,
  `jax_nuts_source`, `write_pathfinder_starts`, `write_replica_exchange` or
  `export_brm_method` with its default `emit=true`. This includes the BRM
  panel export, `WarmupHMCGPU` and GPU SVI fits that generate JAX code.
  The two packages can load in either order. The export names are unchanged.
- Native Julia sampling, BRM checkpoints with `emit=false` and running a
  previously generated Python module need no printer. With
  `nuts_workload = true` the optional JAX extension precompiles diagonal
  and dense NUTS and warm-up code generation. The main package can
  precompile without either printer.

### Dual averaging counts completed updates

- **Breaking:** `m` in a dual-averaging record and `da_m` in a chain now
  start at 0 on restart and reach 1 after the first fit. Start a fresh
  history when upgrading. A saved state from the old convention counts
  one extra update. Changing the count alone cannot recover the average
  of proposals made with the new weights. Before the first fit, use
  `dual_averaging_averaged_step_size(state, actual_step)` to keep the
  exact current step, including any halving.
- The first proposed step now has weight one. With the same seed,
  an adapting chain in `warmuphmc_method` can change from its second
  transition onward, including later restarts and draws. The dense rule that
  averages the steps already taken keeps its numerical sequence.
- With `stepsize_adaptation_limit=2`, the chain fits once and freezes
  that first proposal. It can be too large and make every draw divergent.
  The default limit of 50 allows 49 fits. Limits of 0 and 1 skip fitting.
- **Breaking:** after an adapting restart, the first transition takes
  the exact step passed to a custom rule's `restart!`, as after a search.
  A rule that changes `step` in `restart!` can no longer override it.
  Supply the next proposal through `fit!`.

## 0.1.102

### Supported expressions in states and free updates

- **Breaking:** `@kernel` checks each expression where it occurs. For
  example, the builder accepts a `let` on the right of an assignment and
  refuses it in an index. Replace `y = w[let i = n; i end]` with
  `j = let i = n; i end` followed by `y = w[j]`, using a fresh name.
  Keep the assignment inside the same branch and preserve the order of
  reads, writes and draws.

### Printed methods and programs

- An update such as `visits[i] += 1` or `total[:, i] .+= delta` can now
  appear as one `replace_slice` with `add = true` in the printed program.
  The portable procedure sees the addition directly when the index selects
  one slice and the increment fits it. A vector of indices still reads
  all the old values before writing. At a repeated index the last write wins.
- Printed methods and programs for NUTS, L-BFGS and Pathfinder omit unused
  equations that assembled records. This can renumber later records.
  A caller that requests a record as an output still receives the whole
  record, even when a helper uses just one field.
- In `julia_expr`, one kernel call can now pass the same input twice.
  For instance, L-BFGS computes `dot(drop, scale .* drop)` with a call to
  `compute_a(drop, scale, drop)`. The builder checks whether the first
  argument of `dot` selects a state method. The multiplication reads
  `drop` directly. Each call computes one dot product.

### Conversions before a write

- The build checks input and result types at `sort!(oftype(w, k))` and
  `sort!(convert(Vector{Float64}, k))`. With a vector of whole numbers for
  `k` and one of double precision for `w`, Julia sorts a new vector and
  leaves `k` alone. If `k` already has that type, write
  `sort!(copy(convert(Vector{Float64}, k)))`. The build also refuses the
  write when it cannot tell the types apart. For `convert`, the check
  recognises a numeric `Vector` or `Matrix` written out with Julia's type
  names, including `Array{Float64, 1}` and `Array{Float64, 2}`.

### Macros inside expressions

- Updates, equations and state functions now accept `y = sum(@view w[2:end])`,
  `y = (@inbounds w[2]) + 1` and `y = sum(@. 2w + x)`. The builder also
  accepts `@fastmath` and `@evalpoly`. Previously these expressions could
  fail with "`input_1` not defined". Bounds checks remain in effect with
  `@inbounds`.
- The error for an unsupported macro in an expression now names the macro,
  for example `@views` or `@raw_str`.

### `w[end]` in an update

- Array indices now accept `begin` and `end` on either side of an assignment.
  For example, `y = w[end]` reads the last entry and `M[:, end] .= 0.0`
  clears the last column. The builder previously asked for the shape of
  a variable named `end`.
- A bank still needs the index of one entry. Use `row = rows[i]` or
  `row = rows[order[end]]` when an array supplies the index. The builder
  explains why `rows[end]`, `rows[begin]` and `rows[:]` are invalid for a bank.

### `$half(x)` and `r.$FIELD` in an update

- The builder resolves a spliced name in the defining module. `$half(x)`
  calls the module's function `half` even if the state has a quantity with
  that name. With `const FIELD = :low`, `r.$FIELD` reads `r.low`.
  `$(:x)` still names a quantity.

### A tuple of names passed to an update

- In `take!((x, y))`, the update can read its argument `p` in an expression
  such as `p[1] + p[2]` or save it with `made = p`. Assigning `a, b = p`
  still gives each name its own entry. If a later write to an array would
  leave a saved tuple with an old value, the build refuses the update.

### Slices, loops and comprehensions

- An update can loop over a row or column directly, as in
  `for x in rows[:, k]` or `for (i, x) in enumerate(rows[k, :])`.
  The loop takes the slice once, before the first iteration.
- One assignment can write several entries, as in
  `value[k], slope[:, k] = a, b`. The update takes the results first and
  writes entries from left to right. When two writes select the same entry,
  the last one stands.
- An update can take an entry or a slice directly from the result of an
  index or a call, as in `A[:, i][j]` and `copy(A)[j, :]`.
- An update can loop over tuples of parts with `for (x, y) in zip(xs, ys)`.
  The build checks that the tuples have equal lengths and builds the body
  for each pair. A write to `x[1]` or `x.value` changes the part. Assigning
  `x` itself changes only the local binding. Use `continue` to skip a part.
  The loop cannot contain a `break` or `return` that leaves it.
- A comprehension or a generator in `sum` or `stack` can call a method that
  changes nothing. For example, after `cells = [reading(v) for v in x]`,
  read `[c.value for c in cells]` and `stack(c.slope.point for c in cells)`.
  One call per entry supplies both results. The loop can be empty when
  the build knows the shape of an entry.
- A numerical comprehension can select a matrix entry, choose between
  expressions or call a kernel over several axes. For example, write
  `[id[k] > 0 ? A[id[k], k] : raw[k] for k in eachindex(id)]` or
  `[cost(A[i,j], rate[i]) for i in axes(A,1), j in axes(A,2)]`.
  A named scalar result can be read from each cell. To stack array
  results of a kernel, use slices along one last axis.

### Copying a field from the previous iteration

- In `for i in 1:n`, a `copy!(b, a)` under `if i > 1` can copy a field that
  `a` first receives later in the loop. Give the field a value in `b`
  before the loop and in `a` on every iteration. The first iteration
  leaves the field in `b` alone. This applies to individual values when
  the loop index is compared with an integer literal. The build still
  refuses a read of a missing field if the copy could run on the first
  iteration, an earlier iteration could skip the assignment, or another
  copy could already have changed the source in the current iteration.

### Calling a named state with a step or a draw in a later argument

- When two states share one record, the name in `step!(twice, free!())`
  identifies which state to update. This also works for a nested update,
  a draw, a state named through a field and a state passed to an argument.
  Earlier workarounds for 0.1.97 still work. If the receiver has no name
  and the build cannot distinguish the states, the call still fails.

### Named axes and reserve sizes

- Sampler programs can reserve arrays using entry shapes and integer sizes.
  The same generated JAX module can run at different dimensions. A reserve
  that still needs an example size warns which field and axis stays fixed.
  `STATIC_INPUTS` names integer size arguments and `STATIC_FIELDS` identifies
  integer fields to pass separately to a JIT wrapper.
- `method_text` and `program_text` accept `layouts=true` to show types and
  axis origins. `check_program` checks the field paths, axes, copies, loop
  counts, conditions and reserve layouts.
- `resolved_procedure` passes array sizes to ReactiveKernels. Its 0.2.461
  interpreter accepts a record without sizes. For a loop to carry a record
  with array fields, ReactiveKernelsJAX 0.1.31 needs an available record of
  the same layout. A Cholesky factor can be an input, but the procedure
  cannot reserve one.

## 0.1.101

### A name gets another value while a second name stands for the one before

- When checking which arguments keep their old values, the builder collects
  the routine's writes once for all arguments that need that check. The
  check no longer compiles a separate function for each routine.
- **Another value than before, now Julia's:** an argument keeps the named tuple
  that the call gave when the update gives the caller's own name another one. In
  an update that is called as `act!(d)` and has `d` as `p`,
  `d = (; low=5.0, high=4.0); seen = p.low` gave 5.0 and gives the value of
  `d.low` from before. The same where the new value comes in a loop, under an
  `if` or in another update, and where the update is called with a second name
  that an equation gives, as `act!(t)` with `t = d`. 0.1.100 refuses a new value
  for one of two arguments that stand for what the call made, as
  `a = (; low=5.0, high=4.0)` in `act!(p; a=p)`. It is built again, and `p`
  keeps what the call gave.
  - The caller's name can have a dot: after `act!(k.a)` the argument keeps its
    value when a line does `k.a = (; low=5.0, high=4.0)`. The same goes for
    `s.d = (; low=5.0, high=4.0)` in an update outside of the state that is told
    the state as `s`, as in `act!(__self__, d)`.
  - The new value can come from an update that is called within a `return`, in
    the head of a `for` or in a `copy!`, as in `return renew!() + p.low`.
  - An argument that was told a tuple of names keeps each entry. In an update
    that is called as `act!((w, y))` and has the tuple as `r`,
    `w = 2 .* w; a, b = r` gave `a` the new `w`. The same goes for an entry
    that an equation computes: with `total = sum(w)`, `act!((total, y))` and
    `w[1] = 9.0; seen = r[1]`, `seen` is the sum at the call.
- **Breaking:** such an update is refused where it also writes into one of the
  two, as in `p.low = 1.0; d = (; low=5.0, high=4.0); seen = p.low`. The build
  does not keep the written value under the second name, and gave the new one.
  Read what you need before the line, as in `before = p.low`, or give the new
  value a name of its own. The build does not ask which field is read, so this
  holds also where only a field is read that no line writes.
- **Still another value than in Julia:**
  - An argument that stands for a state. After `inner = other` in an update that
    is called as `act!(inner)` and has `inner` as `q`, `q.u` is that of `other`.
    Read `q.u` before the line.
  - An argument that stands for a named tuple with a field that an equation
    computes, as `e = (; a=total, x)` with `total = sum(w)`. After `w[1] = 9.0`
    in an update that is called as `act!(e)` and has `e` as `r`, `r.a` is the new
    sum. Read `r.a` before the line. For `act!((; a=total, x))` it is the sum at
    the call, as in Julia.
- **Breaking:** an array that a line takes out of a named tuple `z` in any way
  is the array of `z`, as in Julia: `first(z)`, `last(z)`, `values(z)[1]`,
  `get(z, :p, w)`. After `t = first(z)` with an earlier value of `t`, a write
  into `z.p` did not reach `t`, and nothing was said. Such an update is refused
  now where the other name is read after the write. Where the build cannot tell
  which array a call gives, as for `get(z, name, w)`, it takes any of them.
  Write `z.p`, or `copy(first(z))`. What a function of your own gives back is
  not asked, as before: `t = f(z)` and `t = f(values(z))` are built, also where
  `f` gives `z.p` itself.

### A write into one of two arrays

- **Another value than before, now Julia's:** `copy!(c ? w : v, y)` in an update
  writes into the array that the choice gives. It wrote into a value of its
  own, and `w` and `v` stayed as they were, without an error. The same goes for
  `copyto!` and `copy!!`, and for a choice among fields, as `c ? z.p : w` and
  `(c ? z : s).p`.
- **Built now:** `(c ? w : v) .= y`, `(c ? w : v)[1] = 9.0`,
  `(c ? w : v)[1] += 1.0` and `(c ? z : s).q = 2.0`. They stopped with
  "expected a reactive field or method argument".
- In `(c ? M[:, 1] : w) .= next!()`, selecting the column runs `next!()`
  once and fills a copy of the column. The same holds for
  a row and for `.+=`. Indexing after the choice, as in
  `(c ? M : N)[:, 1] .= next!()`, changes the selected matrix. A choice
  with a view or adjoint as a destination is refused.
- **Refused:** `(c ? w : v)[1] = step!()`, where the right side calls a method.
  Julia runs it before it takes the array, which `step!` can change. Give the
  result a name in a line before.

### A copy of a state is a state of its own

- **Another value than before, now Julia's:** after `e = copy(inner)`, or
  `e = inner` for a new name, each input of `e` has a value of its own. For a
  state with updates this held only for an input that is a quantity of the state
  around it. It holds now for one that an equation computes too: with
  `double = 2x` and `inner = state(x, double)`, `e.u = 5.0` for the first input
  used to change `e.t`, the second one, as well. A state inside of `e` follows
  the inputs of `e`: `e.u = 50.0` reaches `e.part.u`.
- **Another value than before, now Julia's:** `e = c ? one : other` between two
  states of one kind gives a state, as `if c; e = one; else; e = other; end`
  does. It gave one value, whose computed fields did not follow a write to an
  input.
- **Another value than before, now Julia's:** a state in a named tuple keeps its
  equations in `(; e, k) = (; e=inner, k=1.0)`, and in `r = c ? z : y` for two
  named tuples with states of one kind. After `e.u = 50.0`, `e.total` was the
  value from before.
- **Breaking:** where an expression makes the named tuple, as in
  `r = c ? (; in=one, k=1.0) : (; in=other, k=2.0)`, `r.in` has the values of the
  state and not its equations. A read of a field that they compute is refused
  after a write to an input, as `r.in.u = 50.0; out = r.in.total`. It gave the
  value from before the write. Write `if c; r = (; in=one, k=1.0); else; ...`.
- **Breaking:** a copy of a state that was given one quantity for two inputs, as
  `inner = state(x, x)`, is refused where a line gives one of the two another
  value and what the equations make of them is read after that. The equations do
  not know which input is which, and gave the value for the first one. Give the
  state a quantity for each: `again = copy(x)` and `inner = state(x, again)`.
- **Breaking:** in two places a name gets the values of a state and not its
  equations: from a function that gives the state back, as
  `e = identity(inner)`, and in `e = other` where `e` held a named tuple or a
  state of another kind. There a read of a field that the equations compute is
  refused after a write to an input. It gave the value from before the write.
  Write `e = copy(inner)`, or take the other state under a new name, as in
  `mine = copy(other)`.

### A batch of dense chains factors a metric only where one is new

- **Less work in a batch in JAX of dense chains that draw from a stream**
  (`fixed_dense_method` with `warmuphmc_randomness(:stream)`). Under `jax.vmap`
  the momentum's factor was computed for every chain at every evaluation of the
  model, although a chain has a new metric a few times in its life. The
  factorization now runs only at an evaluation where some chain of the batch has
  one, as with the other draws. The numbers are the same, and so is a single
  chain's work. An exported module has to be written again to have it.

### Skipping work in a closed kernel

- C, C++ and WebAssembly generated from `resolved_kernel` now test
  `only_saves_work` conditions. For example, NUTS skips two turn tests when
  joining two single states. Regenerate existing code to get
  the change. The separate `resolved_procedure` path used by
  `prepare_device` still unfolds eligible guards.

### Supplying gradients between device launches

- `prepare_device(program, prototypes; chains, gradient=:eval)` cuts a
  method at the named target. `transition!(device, results, supply!, inputs)`
  takes the gradient between launches for all waiting chains. This requires
  an explicit name and cannot use `keep`. The default still runs one kernel
  with the gradient inside, including `gradient=:eval => kernel`.

- "A target outside the kernel", under "Many chains on a device", shows how a
  method is cut at a call that stays outside the kernel, and how many chains then
  run with that call made for all of them at once. `design/transform-order.md` has
  the order of the transforms, from a method's text to the code of each target.

### BRM's minibatch SVI on a GPU

- **`brm_svi_fit(...; device=:gpu)` reads BRM's state by BRM's public names.**
  The extension read private types and fields of BayesianRegressionModels, so a
  change of one there could break a fit here. It now takes the state from
  `brm_svi_state` and gives it back to `brm_svi_set_state!`.
- **Breaking:** To use the optional integration, update BayesianRegressionModels
  to 0.3.196 or later in the 0.3 series. Earlier versions can copy every growing
  prefix when collecting reader sites for a sparse fit. From 0.3.196, the
  allocation grows linearly with the number of sites. The test and held-out
  panel projects use BRM 0.3.196 and ReactiveKernelsPPL 0.2.185.

### `examples/brm_export.jl` is gone

- **Breaking: the file `examples/brm_export.jl` is removed.** Since 0.1.96 it
  defined nothing and only loaded packages, for a script that still included it.
  Such a script now stops at the include with a `SystemError` that names the file.
  - **What to change:** delete the include and write `using` for the packages that
    the script calls. For `export_brm_method` alone that is
    `using ReactiveKernelMethods, BayesianRegressionModels, ReactiveKernelsPPL` and
    `using WarmupHMC, Enzyme`.
  - The include also loaded LogDensityProblems, ReactiveKernels, Random and JSON,
    `AutoEnzyme` of DifferentiationInterface, and `with_progress` and
    `snapshot_progress` of Treebars. A script that uses a name of these needs its
    own `using` line for it.
  - The function itself and what it writes are the same.

### Python says it when a fit's report does not read `ok`

- **New warning:** `rkm_fits.admitted_draws` gives a `UserWarning` for every
  status of the fit's report but `ok`, as Julia's `WarmupHMCGPU` does. It gives the
  reason and, where they were computed, the largest R-hat and the smallest bulk
  and tail ESS. A chain that was left out and lies elsewhere is named. Until now
  only the ledger said so, and the fit's status is `complete` in any case. The
  draws are the same as before. A program that turns warnings into errors stops
  there: `warn=False` leaves the check to the caller. A short trial run, whose
  R-hat could not be computed, warns too.
- **New key:** the result has the fit's stored report as `diagnostics`.
- A fit of `sample_fits` without a report is refused as before, and the message
  now names the call that makes the report, `finalize_fit_diagnostics(output)`.
- Julia's `WarmupHMCGPU` warns as before, once.

### A loop over several entries that writes into them

- **Breaking:** a loop or a comprehension inside of an expression that writes into
  the arrays of `v[1:2]` is refused where these are quantities of the state, as
  `t = sum(map(v -> (for u in v[1:2]; sort!(u); end; 0.0), ((x, w), (x, w))))`.
  `x` and `w` kept their values, and Julia sorts both. The message names the part
  to copy: `deepcopy(v[1:2])`. The same loop over `v` was refused already.
  - The same goes for a loop over a name for such entries, as after
    `r = v[1:2]`, for a loop over a choice between two ranges or over a name
    for a list `[x, w]`, and for a tuple on the left, as in
    `local (a, b) = v[1:2]; sort!(b)`.
  - In `local (a, b..., u) = r`, Julia takes `u` from the end of `r`. The
    check follows that entry even when the tuples in a loop differ in length.
    After a change to a list, such as `pop!(r)` or `push!(r, x)`, it allows
    for any of the arrays the list can hold. This can also refuse a write
    into a copy when the same list holds an array of the state.

### A write into what `float(x)` gives

- `sort!(float(k))` is built where `k` holds whole numbers: Julia makes a new
  array there. Up to now such a line was refused by the call, whatever `k` was.
  The build goes by the type now, for `float`, `real`, `conj` and
  `permutedims`. For an `x` that has the type already, `float(x)` is `x`
  itself, and the line is refused as before, when the method is built. So is
  one with `permutedims` of a matrix whose entries are arrays: the new matrix
  has the same ones. For `oftype(w, x)` and `convert(T, x)` the refusal still
  goes by the call.

### `w .= y` fills the array `w`

- **Another value than before, now Julia's:** `w .= y` was built as `w = y`. A
  `y` of one number or of fewer entries than `w` took the place of the array
  where the build could not tell, as in `w .= last(v)`, `w .= [x]` and
  `M .= [x, y]`. The line fills the array now, as in Julia, and each entry keeps
  its type: `w .= k` with whole numbers in `k` gives an array of `Float64` where
  `w` is one.
- **Built now:** `w .= 4.0`, `w .= x`, `w .= sum(w)`, `M[:, 1] .= x` and
  `r.p .= x`, which stopped with "inconsistent sampler layout", and each line
  that stopped with "has one number on the right", "cannot tell whether" or
  "which calls a method or draws on the right of `.=`".
- `M[:, k] .= next!()` and `M[k, :] .= next!()` now fill the selected column
  or row when the call returns a number or a vector of length one. They used
  to stop at the slice size check. The call runs once, after the selection.
  A plain `=` still takes a replacement of the required size. A step
  returning a 2×1 matrix for a length-two column still stops at the
  slice size check, even though Julia allows the trailing singleton axis.
- The refusal of `w[:] .= 4.0` now suggests `w .= 4.0` for a vector. A single
  colon on a matrix selects its entries in column order.
- **Still refused:** `u = let e = x; c && (e = v); e end; w .= u` for one number
  `x` and an array `v`. A name of its own needs a shape, and `u` can be either.
  Write the `let` on the right of `.=`, which is built.
- **Refused now, as in Julia:** `w .= v[1:2]` for an array `w` with three
  entries. It gave `w` two entries.
- A second name of `w` is asked as before: after `t = w`, a line `w .= y` and
  then a read of `t` is refused.

### Inferred results and kernel expressions

- **Built now, without an example in `hints`: one number that a pure function
  makes of a named tuple or a tuple of numbers,** as `b = mean_of(a)` after
  `a = moments_of(x)`, in an equation of a state and in an update. The build
  stopped with "cannot infer sampler layout for b" until the call gave
  `hints=(; b=0.0)`. A call that still gives the example is built as before.
- **A method marked `@traceable` can take arrays** and return a number or several
  numbers in a tuple or a named tuple, as in `near = all_near(before, after, 1e-9)`.
  To infer the layout from a recorded method, the build checks that Julia
  selects it, including when a call omits keywords. A copy or a hint can
  supply the layout independently.
  Supply positional arguments explicitly when a default would make Julia
  select a method a second time.
  The mark records source for translation. It does not establish purity or allow
  a function to write into a kernel input.
  - A state that holds `ess_rhat_point`, or calls `worst_ess_rhat`, needs no
    `hints` for it any more.
- The build still asks for an example where the function returns an array or a
  named tuple inside another one, where Julia cannot tell the type of the number
  before the call, as for `s.mu > 0 ? s.mu : 0`, where an argument is a transposed
  vector, and where a function without the mark is not pure, as one that reads a
  `Ref`.
- **The refusal of an assignment inside an expression explains how to keep
  the order of reads and writes.** For `(u > 0 ? x : y) .= 4.0` the example
  uses `x .= 4.0` and `y .= 4.0` in the two arms. Save earlier reads and keep
  the write under the same conditions. When an arm is an expression such as
  `x'`, check which array the expression writes into.
- **Built now: an expression that writes into an array which it makes itself, under a
  name of its own,** as `t = let a = copy(y); a[1] = 0.0; sum(a) end`, in an update
  and in an equation of a state. The name can be that of a `let`, of a loop, of a
  `local` in one of these, or the argument of a function that the expression defines.
  The build stopped with "writes into `input_1`, an input of the kernel".
  - A name for an array of the state is that array, as in `let a = y; sort!(a) end`.
    A write into it stays refused, also where a function can hand on what it is given.
- **`global` in a kernel is refused where the text is defined, with what to write in
  its place:** the module's value goes to the kernel as an input. A `let` with it in
  an equation or an update stopped at the build before, with Julia's "new globals
  cannot be created in a generated function". In a function or a generator, as in
  `sum(a -> (global k; k * a), x)`, the build found no shape for `k`, unless the
  state had a quantity of that name too. Only then it gave the module's value.
- An argument before a later step of the same call is kept only where it reads a
  quantity. A name that a `local`, a `let`, a loop or a function of the argument
  gives a value counted as one. No value changes.
- **`@kernel` writes less for a line with several choices by one condition,** as
  `y = (flag ? a : b) + (flag ? c : d)`. It writes such a line once for each answer
  that the build may know, and asked the condition anew each time it stood in the
  line: this one was written for nine cases, and is for three now. With four such
  choices the code of the line is about 30 times shorter. Different conditions still
  multiply: give each choice a name in a line of its own before. A named tuple with
  a choice in each field is written field by field, as before.

### JAX steps between rounds

- **JAX quorum rounds.** For a method without `data`, `jax_source(q)` now
  applies `between` where `between_when` holds after the round, before
  synchronization and admission. The step keeps the caches it writes and
  the width of scalar values it resets. A negative repeat count in a chain
  that skips the step does not stop the other chains. Earlier modules
  silently skipped the step and could omit a binding used only there.
  Regenerate those modules.
  `jax_source(q, carried)` already ran the step.

### Step-size searches

- **A stopped chain no longer prolongs the search of a batch.** Each warm-up
  search, including one after a restart, tries the initial step once, then
  makes up to `max_search_iterations` further trials (400 by default).
- **The `:prewarmuphmc` search works with the defaults in `Float32`.** Both
  `min_step_size` and `step_size_floor` default to `floatmin(Float32)` in
  that precision. If every trial from `0.1f0` fails, the search stops at
  the 123rd halving and returns that positive floor. Use `Float64` to keep
  PreWarmupHMC's bounds of `1e-250` and `1e-290`.
- **Breaking:** `nuts_step_size_search_prototypes` now refuses settings and
  starting steps for `:prewarmuphmc` that become invalid on conversion, as
  the portable entry already did. For example, an explicit `min_step_size=1e-250`
  rounds to zero in `Float32`. Omit it or give a representable positive minimum.

### Exporting methods with ReactiveKernels 0.2.461

- **Breaking:** use ReactiveKernels 0.2.461 or later in the 0.2 series,
  ReactiveKernelsJAX 0.1.31 or later in the 0.1 series and, for C++,
  ReactiveKernelsCpp 0.1.28 or later in the 0.1 series.
- Portable C++ export of a NUTS transition or segment with
  `nuts_randomness(:stream)` now keeps the check that transition numbers
  start at 1. Earlier printers could stop while looking for array fields
  in the result of a helper that always throws. Checks that return
  `nothing` no longer produce an empty C++ initializer.
- **Regenerate C++ and JAX exports** if a keyword argument or a reduction's
  `init` reassigns a name read by the same call. Earlier exports could use
  the wrong value. Recheck JAX modules that assign an array to a slice.
  A length mismatch could silently repeat a row or column and now raises
  `DimensionMismatch`.
- With released Enzyme, a gradient can now raise `EnzymeRuntimeActivityError`
  when a model joins columns, one constant and one differentiated, then
  picks a column at run time. See the ReactiveKernels 0.2.461 release notes.
- In prepared Julia transitions, ReactiveKernels can now write expressions
  such as `q + dt * p` and `(q + p - dt * p) / dt` straight into the result
  in one loop. For dense vectors of the prepared type, the driver borrows
  both inputs. A view can still need a conversion buffer.
- A prepared Julia kernel that copies a matrix and updates a column can
  now keep one working matrix after the first call. For a store of draws
  this costs one extra store per preparation and saves allocating it at
  each step. The sampler still alternates between two result buffers.
- When a method saves an array under a second name before a loop fills
  its columns, the compiled procedure can copy the saved value once and
  write each column in place. Earlier versions copied the entire array
  on every write.
- **Regenerate JAX modules** that use `end` in a `getindex` or `view` call
  inside another array's brackets. In `w[getindex(q, end - 1)]`, `end` now
  means the last index of `w`, as in Julia. Using the last index of `q` could
  silently select another entry. In `w[q[end - 1]]` it still belongs to `q`.
  This applies to exported helpers. If an ordered update refuses `end`
  on one-based vectors, write `w[getindex(q, length(w) - 1)]` for the first
  expression and `w[q[length(q) - 1]]` for the second.
- Recheck model results if a function returns a logical mask to a
  `plate_cell` that indexes an array the kernel makes. ReactiveKernels
  could read `true` as row 1 and give a wrong value or gradient. RKM's
  own samplers do not call `plate_cell`.
- **Regenerate JAX modules** that mix narrow or unsigned integers with other
  integer types. With `n = UInt8(200)`, `1 - n` gave 57 in place of `-199`.
  The descending loop `for i in n:-1:1` from the 0.1.98 warning now runs
  all 200 rounds. A traced function can count down from an unsigned integer
  of up to 32 bits. The JAX printer refuses a `UInt64` endpoint there.
- JAX now takes `maximum(abs, v; init=x)` and `minimum(abs, v; init=x)`
  over an array, and C++ takes `sum` and `prod` with `init`. This lifts the
  restriction in 0.1.98. An empty array gives `x`.
- JAX and C++ now take a dotted chain such as `sum(w .* (0.0 .< w .< 2.0))`.
  The two separate comparisons suggested in 0.1.99 are optional here.
- JAX now takes `div(7.0, 2)` and compares known types in
  `typeof(x) === typeof(y)`. Where the printer cannot tell whether an
  array is a view, it refuses a comparison that needs that information.
  Earlier modules could contain invalid Python.
- **Regenerate affected JAX modules.** If the module uses prepared
  data, rerun `prepare_data`. Check these cases for earlier silent errors.
  - From ReactiveKernelsJAX 0.1.24, a call without explicit keywords
    respects the more specific method Julia selects even when only a
    broader method has `@traceable`. This includes calls that use keyword
    defaults. The old module could also give a wrong gradient.
  - From 0.1.25, type tests follow the branch taken and the type of the
    loop index. For example, after `x = c > 0 ? 1 : 2.0`, `typeof(x) <: Integer`
    follows `c > 0`. If different user methods apply depending on the
    run-time type, export names the call and stops.
  - Version 0.1.26 fixes a refusal introduced in 0.1.25. For an array
    input without an annotation, the exporter again uses the concrete
    Julia type supplied in `types` to choose a method.
  - From 0.1.27, with `runtime_checks=:raise`, a compiled function and its
    gradient report the first failed check across a map. A bounds error in
    a comprehension could hide an earlier domain error.
- ReactiveKernelsJAX 0.1.29 can export the HSGP scale when an explicit
  conversion to `Float32` follows a choice between `Float64` and `Float32`.
  Earlier versions could refuse the conversion, including when a helper
  returned the choice.
- **Breaking:** `cpp_source(...; name=:gamma)` and `name=:round` now fail
  at export because the C library declares those names. Choose a distinct
  entry name such as `name=:warmup_round`.
- **Breaking:** a kernel that reads several results of another kernel now
  checks its declared input types. Passing a view to `y::Vector{Float64}`
  can raise a `MethodError`. Pass `collect(y)` or declare
  `y::AbstractVector{Float64}` if the kernel accepts views.
- **Printer timing on the intermediate revision `c7d229835`.** Writing
  the first JAX module for a 100-dimensional WarmupHMC warm-up took 194 s
  with ReactiveKernels 0.2.417 and ReactiveKernelsJAX 0.1.11, and 96 s
  with 0.2.453 and 0.1.23. Host load went from 7.1 to 8.6 and from 8.0
  to 7.0, respectively. Both runs used fresh Julia 1.10.12 processes on
  one CPU of the same host, the same RKM code and no optional
  NUTS precompilation. Allocations fell from 21.75 to 11.47 GB, also when
  run in reverse order. The generated modules were byte-identical.
  These times exclude building the method and running the sampler.

## 0.1.100

**Breaking:** `compile_state_transition` now compares two sizes at run time
by default, for both free updates and state methods. For example, an update
with `if length(x) == size(y, 1)` can take either branch on successive calls.
Both branches must build. If one branch reads a field the example lacks,
pass `size_comparisons=:static` to keep the previous behavior. The compiler
then builds only the selected branch and checks its assumptions at entry.

Comparisons with fixed integers still use the example. For prepared Julia
calls, declare variable-length inputs with `prepare_julia(s; data=(:x, :y))`.

## 0.1.99

**Breaking in this version.** Each of these says Breaking where it stands
below, with what to change.

- **A number that a method makes has the type of its prototype.** An `Int` in the
  place of a `Float64` is refused.
- **`local a = v` in a method with `!` is a variable of its own,** as in Julia. It
  used to set the state's `a`.
- **The variable of a loop belongs to the loop,** as in Julia. An update that the loop
  calls does not read it any more, and is handed it as an argument.
- **An update that gives an argument another named tuple or stream is refused,** and so
  is a write into an array argument that the caller's array would miss.
- **The low-rank metric holds another momentum,** so a saved leaf tree of an
  unfinished transition does not go on with this version.
- **Some updates that gave another value than Julia are refused:** a choice between
  a named tuple and one that a function made, a `let` that gives back an array
  under a second name, an array read from a named tuple as `z[1]`, `z[:p]` or
  `getfield(z, :p)` and written under one of its two names, a choice between two of
  a vector, a matrix and a transposed vector, and an argument whose default names a
  value that the call gives for another argument.
- **C++ is written only where ReactiveKernelsCpp is loaded.** The eleven functions that
  write it, and ReactiveKernels' own `cpp_source`, `cpp_entry` and `cpp_library`, stop
  after `using ReactiveKernelMethods` alone.
- **BRM models: `brm_centering_kernels(rk)` takes BRM's default,** `block_means=true`,
  where 0.1.98 asked for a choice.

### C++ is written only where ReactiveKernelsCpp is loaded

- **Breaking: `using ReactiveKernelMethods` no longer loads ReactiveKernels' C++
  printer.** Eleven functions need it: `cpp_source`, `cpp_header`,
  `nuts_cpp_source`, `nuts_cpp_header`, `nuts_segment_cpp_source`,
  `nuts_segment_cpp_header`, `nuts_step_size_search_cpp_source`,
  `nuts_step_size_search_cpp_header`, `nuts_variates_cpp_source`,
  `nuts_variates_cpp_header` and `wasm_sources`. Without it each stops before
  any work, with an error that names the function and the package.
  - ReactiveKernels' own functions for C++ stop too where only this package was
    loaded, with ReactiveKernels' error: `ReactiveKernels.cpp_source` of a kernel,
    `cpp_entry` and `cpp_library`. `wasm_sources` takes what `cpp_entry` gives, so
    its callers meet the error there first.
  - **What to change:** add ReactiveKernelsCpp to your project, and write
    `using ReactiveKernelsCpp` beside `using ReactiveKernelMethods`. The text is
    the same as before. Whoever writes no C++ changes nothing.
  - **Why:** a change to the C++ printer rebuilt this package's compiled code,
    also for those who only sample in Julia or in JAX.

### A model's log density as the target of every gradient method but one

- **New: eleven more builders take `logdensity` and `ad_backend`** in place of
  `value_and_gradient`, as `warmuphmc_method` and `fixed_dense_method` do:
  `reactive_nuts_method`, `nuts_advance_method`, `nuts_segment_method`,
  `nuts_step_size_search_method`, `hamiltonian_monte_carlo`, `lbfgs_method`,
  `finite_start_method`, `pathfinder_method`, `pathfinder_start_method`,
  `mclmc_method` and `mclmc_tuning_method`. The model is a kernel of the position,
  or of the position and its data, which the method takes as `control`. The
  method differentiates it in the position. `riemannian_hmc` still takes
  `value_and_gradient` alone, because it needs the derivative of its metric too.
- **New: `nuts_advance_kernel(method; ...)` takes a method that is already built,**
  and this is the way to give it a model:
  `nuts_advance_kernel(nuts_advance_method(; logdensity, ad_backend); ...)`. In
  the call of `nuts_advance_kernel` itself, `logdensity` is the value at the first
  position, a number, as before. A model given there is refused with this call.

### Updates that gave another value than Julia, without an error

- **Breaking: a choice between a named tuple and one that a function made is a
  second name.** After `t = f(x)` and `t = c ? z : t`, a write to a field of `z`
  left the old value in `t`, where Julia changes both. The build now refuses the
  update if the other name is used after the write. Write `copy(z)` in the
  choice.
- **Breaking: a `let` that gives back an array or a named tuple of the method
  gives it a second name.** After `t = let v = w; v end`, Julia has one array with
  the names `w` and `t`. The build gave `t` a copy, so that a write into `w` did
  not reach it, and said nothing. In 0.1.98 this took an earlier line or `hints`
  that gave `t` a shape, which a `let` no longer needs. The update is now refused
  if the other name is used after the write. Write
  `t = copy(let v = w; v end)`, or use one name for both.
- **Breaking: a named tuple that a choice or a `let` makes holds the arrays and
  the streams that its text names.** After `t = c ? (; p=w) : (; p=y)`, `t.p` is
  `w` itself in Julia. The build gave `t.p` a copy, so that `w[1] = 9.0` did not
  reach it, and said nothing. The same where a method draws from `t.from` and
  from the stream `made` after `t = let r = made; (; from=r) end`: both draws gave
  one number. In 0.1.98 this took `hints` that gave `t` a shape, which such a line
  no longer needs. The update is now refused if the other name is used after the
  write or the draw. Write `(; p=copy(w))`, or use one name for both. An equation
  of the state that makes such a named tuple is asked the same.
- **Breaking: `z[1]`, `z[:p]` and `getfield(z, :p)` of a named tuple `z` are the
  array `z.p`.** After `t = z[1]`, a write into `z.p` did not reach `t`, and
  `copy!(z[1], v)` did not reach `z.p`, and nothing was said. The update is now
  refused if the other name is used after the write, as it is for `t = z.p`.
  Write `z.p`, or take a copy. Not seen by the check yet: after `t = first(z)`,
  `t = last(z)` or `t = values(z)[1]` with an earlier value of `t`, such a write
  still does not reach the other name, as in 0.1.98. Write `copy(first(z))`
  there.
- **A layer in place of a step in a line that fills an array.** In
  `w .= v .* renew!()`, where the method's `renew!` gives `w` a new array, Julia
  writes into the array that `w` had before. A layer in place of `renew!` that
  leaves the new array out would have lost what the line writes. The build now
  refuses the line under such a layer. Give the result a name in a line before,
  `a = renew!()`, and then write `w .= v .* a`.
- **Breaking: an argument whose default names a value that the call gives for
  another argument is a second name for it.** With `act!(s; r=z)` called as
  `act!(z)`, the lines `s.b = 9.0; out = r.b` gave the old `b`, where Julia gives
  9.0. The same for an array of `z` and for the counter of a random stream. The
  build now refuses the update where one name is written and the other one is used
  after it, as it does for any other second name. Use one of the two names, or
  give `r` a copy: `act!(s; r=copy(z))`. A write under `r` and a read under `s` had
  Julia's value and stays.

### Second names of a random stream

- **Built now, where 0.1.98 refused it:** a method that gives a stream a second
  name on some line, but not where it draws. It is refused only if a draw meets a
  stream that has two names there and the method uses both. So a swap before the
  draws is built, `rng, mate = mate, rng`, and so is a name that gets another
  stream before the draw, as `t = rng; t = random_stream(n); x = randn(t)`.
- **Built now:** a read of the counter in the line of the draw, where Julia
  computes it before the draw: `t = rng; out = 2.0 * t.counter + randn(rng)`.
  `randn(rng) + t.counter` stays refused.
- **What stays refused although it is right:** a name that is given after the last
  draw from the other one, as `x = randn(made); other = made; y = randn(other)`.
  Draw from `made` throughout.
- The refusal names the stream, `t`, where it used to say the value of
  `t.counter`.

### Kernels in an update

- **A call of a kernel can leave out an array default whose numbers stand in the
  kernel's own line,** as `y = mine(x)` for
  `@kernel mine(x; slopes=[0.5, 2.0]) = ...`. Since 0.1.97 the build refused it,
  because it knew no size for the array. It now counts the numbers in the text
  and still runs no default. The call gives what `mine(x; slopes=[0.5, 2.0])`
  gives, and a length that does not fit is refused where the method is built, in
  both. Every other array default is refused as before, with the way out: one
  that is computed, as `fill(0.5, 3)`, one with a name or a call among its
  numbers, as `[0.5, -Inf]`, a matrix, and `Float64[0.5, 2.0]`.

### Words of refusals

- A refusal that quotes a `let`, a block or an `if` of several lines puts `;`
  between them, `let v = w; v end`, so that the text can be copied.
- When only some paths leave a result current, `resolve_method` now names
  the binding or equation that computed it alongside the place the paths split.
  For a source it explains which paths need an assignment.
  For a joint call it gives the result number. For a kernel with several
  equations it lists the results and counts the equations. When a call assigns
  the wrong number of results, `resolved_procedure` gives both counts and
  the binding name when known.

### The low-rank metric

**Breaking:** Low-rank NUTS now stores the standard momentum `w = Cᵀp`
for the inverse mass factor `C`. This avoids losing the velocity when a
small directional variance minus one rounds to −1. A saved low-rank leaf
tree has a new field `standard_momentum=true`. Finish an old transition
with the old version or start from the last completed draw with a fresh
`nuts_advance_state(q, L; rule, metric=:lowrank)`. A caller that takes the
names or the layout of the tree from `nuts_advance_state` has to give
`metric=:lowrank` there too. A fresh tree is no longer zero in every field,
so take it from that function. Both also work with 0.1.98. **Without them an
old tree can go unnoticed:** a caller that fills the inputs of
`nuts_advance_method` by name from its prototypes gets the new field from there,
and the old momenta are then read as the new ones, without an error. Rebuild
bound kernels and emitted programs. Observers see w as momentum and Cw as velocity.
An all-zero set of directions agrees with a diagonal run up to rounding.

For low-rank prototypes and the dedicated C++ segment and search, the
tolerance now applies to the active columns of `metric_directions`.
Each entry of `UᵀU` must be within 0.01 of the identity. This can refuse
a basis previously accepted, even when every variance is 1. Give finite
orthonormal columns and positive finite variances. Pad unused columns
with zeros and variance 1. Check later replacements yourself.

### Pathfinder's factor as a warm-up's metric until the first restart

- **New: with `metric=:pathfinder` a chain starts with the whole covariance that
  Pathfinder fitted,** where the default starts with its diagonal. Give the
  keyword to `warmuphmc_prototype` and to `pathfinder_start_method`, and the
  complete result of the start as `start=` to `warmuphmc_state`. An exported
  bundle takes the metric from its prototype and gives each chain the factor of
  its own start. A prototype, a method and a start that disagree are refused.
- **The factor is the metric until the chain's first restart,** and the diagonal
  that the restart refits is the metric after it. A chain that never restarts
  keeps the factor for its draws. `pf_active` in the chain's state says which of
  the two it uses.
- **A restart can replace a factor that was the better metric.** The test at a
  window's end compares the window with the diagonal, also while the factor is
  the metric, and a restart does not compare the two.
- **The first transitions after that restart may be poor.** Dual averaging goes
  on from the step size that it found under the factor.
- **A start can come without a usable factor.** Its `pf_active` is false then,
  and the chain starts with the diagonal: where the start fell back to one, and
  where the updates of the factor together could lose a direction in the working
  precision.
- **The factor is kept as six rank-one updates,** so the work and the memory of a
  leaf grow linearly in the number of coordinates.
- **While the factor is the metric, an observer reads `momentum` as `w = Cᵀp`,**
  as with the low-rank metric. `velocity` and `gradient` are in the coordinates
  of the position.
- The default is `metric=:diagonal`, as before.
- For a reader of the source: `src/leapfrog.jl` writes the kick, the drift and the
  second kick once and defines two steps from them. `leapfrog!` reads the gradient
  and the velocity, as before. `_factor_leapfrog!` reads both through the factor.

### Explicit locals in a state method

- **Breaking:** In a method with `!`, `local a = v` used to set the state's
  `a`, even inside a loop. To keep setting the field, remove `local` and
  write `a = v`. A method without `!` now accepts an explicit local with
  the name of an input or equation of the state.
- The declaration covers its whole scope, including the lines above it.
  An `if` shares that scope. A loop body has its own. Each path must give
  the local a value before reading it. The local may have a different shape
  from the field. Declare and assign each name separately. Typed declarations
  and a tuple after `local` are refused.

### What an update does to its arguments

- **Breaking:** an update of a state that gives an argument another named tuple,
  stream or state is refused, as in `r = (; r..., counter=0)` for `reset!(rng)`
  or `r = rows[1]` for a bank `rows` of named tuples. It wrote the caller's
  value, and in Julia the caller's value stays as it is. An update outside a
  state has refused this before. Write `copy!(r, (; r..., counter=0))` or
  `r.counter = 0` where the caller's is to change, and give the new value a name
  of its own where it is not. What the call itself makes, as in
  `act!((; low=x))` or `act!(copy(d))`, can be given another value as before,
  unless another argument stands for the same value, as `a` does in
  `act!(p; a=p)`: there the other one took the new value too. A swap of two such
  arguments, `a, b = b, a`, is refused too, also where nothing reads the
  caller's values after it: give the two other names, as in `c, d = b, a`.
- **Breaking:** an update that writes into an array argument, as `x[1] = 5.0`,
  `x .= y` or `copy!(x, y)`, is refused where a later line reads the caller's
  array or the caller gets it back. The update has a copy, so the write did not
  reach the caller's array, and in Julia it does. The same the other way round:
  a write into the caller's array by its own name, and a read of the argument
  after it. Use the caller's name in the update, return the new array, as in
  `w = act!(w)`, or hand over `copy(w)`. A `copy!` onto an argument that holds a
  factor is refused in the same way, as `copy!(r, cholesky(B))`.
- `x = 2 .* x` and `x += y` give the argument a new array, as in Julia, and are
  built as before.
- **Known, as in 0.1.98:** where an update gives the caller's own name another
  named tuple, its argument can get it too. In an update that is called as
  `act!(d)` and has `d` as `p`, `d = (; low=5.0, high=4.0); seen = p.low` gives
  5.0, where Julia has the value of `d.low` from before. Read what you need of
  `p` before that line.

### The variable of a loop is the loop's own

- **Another value than before, now Julia's:** in a method with `!`,
  `for k in 1:3` used to overwrite the state's `k`, and the loop of an update
  that it calls shared the variable where both count with one name. `x` was
  then wrong without an error: with `w = [1.0, 2.0, 4.0]` and
  `add!() = begin for i in w; y += i; end end`, the loop
  `for i in w; add!(); x += i; end` added 12.0 to `x`, and Julia adds 7.0. Every loop
  now has a variable of its own. The state's `k` stays as it is, and what the
  loop calls reads the state's `k`, as does an equation.
- **Breaking:** an update, a method or an equation that reads the variable of
  a loop which calls it is refused where the state has no value of that name.
  Julia has none there either. Hand the variable over: `bump!(i) = begin x += w[i] end` and
  `bump!(i)` for `bump!() = begin x += w[i] end` and `bump!()`. Where an equation
  needs it, as `row = w[i]`, give it to a name of the state first: `at = i` in
  the loop and `row = w[at]`.
- **Breaking:** a loop that calls its own variable is refused. Where a function has
  that name, as in `for scaled in w; x += scaled(2.0); end`, the build called the
  function, and Julia stops there, as the variable holds a number. Give the variable
  another name.
- **Clearer words:** the variable read after its loop, and as an output, was
  refused before. The refusal now says what to write: `last = i` in the loop,
  and then `last`.
- **Built now, where it was refused:** a loop that counts in integers with the
  name of a `Float64` of the state, two loops of one update with one name whose
  values have other types, and a named tuple that takes the variable,
  `q = (; k, b=1.0)`. An observer's loop can count with a name of the sampler, as
  `num_doublings`.
- The emitted programs name some of these variables `loop_k`. The draws of the
  package's samplers are as before.

### A `let` whose names a method reads, and the shape of a choice

- **Built now, where 0.1.97 refused it:** in an update, a method of the state or
  the field of an entry that reads a name of a `let`, as
  `x = let n = 2u; plus(n) end`, `x = let n = 2u, w = plus(n); n + w end`,
  `x = let n = n; plus(n) end` and `a = x + (let k = 2; rows[k].mu end)`. The
  build computes what the `let` binds in front of the line, in Julia's order and
  under names of its own, so the state's `n` stays as it is. The first value of
  the `let` can change the state or draw, as in `let n = tick!(); plus(n) end`.
- **What stays refused beside such a method,** with what to write instead: a step
  or a draw behind the first value of the `let`, so also a draw that reads a name
  of it; a body of several lines, or one with a `local`; a body that is a name of
  the state alone, as in `let m = n, k = plus(m); m end`; an assignment inside
  the body; a function in the `let` with an argument of the same name as a
  quantity that the `let` hands on, as in
  `let v = n; sum(n -> n + v, w) + plus(v) end`; and a left side that takes a
  value apart. Write what the `let` binds as lines before. A method inside a loop
  or a function of an expression is refused as before, and so is the field of an
  entry at a name of a `let` in an equation of a state.
- **Built now, where it was refused for want of a shape:** a value that only a
  `let`, a block of several lines, a choice `c ? x : y`, `a && b` or `a || b`
  gives, as `m = u > 0 ? w : 2 .* w` with a `u` that the run decides. So a choice
  can be the equation of a kernel that is called for each entry, as
  `value = a === b ? 1.0 : 2.0`. No earlier line has to start the name any more.
  For JAX, write `==`: ReactiveKernels writes no `===` of two values of the run.
  - **The arms of a choice must agree in type and array axes.** `u > 0 ? 1.0 : 2`
    and `u > 0 ? w : 1.0` are refused as before, and the refusal now names the
    two types. Write `2.0` for `2`, or `fill(1.0, size(w))` for `1.0`.
  - A choice that the build decides, as by a name in `constants`, is not one of
    these: it has the shape of the arm that is built, and the other arm can have
    any, as before.
  - `a && b` and `a || b` have a shape where every part is true or false.
  - A name to which a loop or an arm gives a value inside the `let` has no shape.
  - A choice with a matrix of one row or a transposed vector in an arm, as
    `r = u > 0 ? A : transpose(w)`, gets no shape from its arms. For `r * w`
    Julia gives a vector with `A` and a number with `transpose(w)`. Such a text
    is refused where nothing else, as an earlier line or `hints`, gives `r` a
    shape.
  - **Breaking:** a choice between a matrix and a transposed vector is refused
    where the build knows the shape of each arm. It is refused as `c ? a : b` and
    with `ifelse`, whatever reads it, and also where an earlier line or `hints`
    gives its result a shape. The build took the first arm of
    `ifelse(u > 0, A, transpose(w))` for both. With the other arm the run stopped,
    or compiled Julia calculated with a matrix where Julia has the transposed
    vector, and `r * w == 5.0` was false where Julia says true. Texts that were
    right are refused with them, as `sum(ifelse(u > 0, A, transpose(w)))`. Put
    what reads the choice into its arms: `u > 0 ? sum(A) : sum(w)`, and
    `u > 0 ? sum(A * w) : dot(w, w)` for the one number of a product. Two matrices
    of one shape are built as before.
  - **Breaking:** a choice between a vector and a transposed vector or a matrix is
    refused in the same way, as `w = u > 0 ? w' : v`. The JAX module gave a vector
    for both arms, where Julia has a matrix of one row for `w'`, and compiled Julia
    stopped with an error that did not name the line. Give both arms one shape, as
    `vec(w')` for `w'`, or put what reads the choice into its arms.
  - This check cannot distinguish the arms when one has no known shape, as
    `transpose(f(w))` with a function `f` that gives an array. If a hint or an
    earlier line supplies the shape of the result, compiled Julia can still give
    the wrong number.
  - **Breaking:** a name that has a matrix of one row from an earlier line or from
    `hints`, and that each arm of a choice gives a transposed vector, counts as
    one that holds a transposed vector, as after `r = transpose(w)`.
  - So the build can tell the right side of `w .= let; local e = v; e .+ 1 end`
    from one number and builds it. With a number for `v` the refusal says that
    the right side is one number, in place of "the build cannot tell".
- **Breaking:** a name that has a matrix of one row from an earlier line or from
  `hints`, and that a `let` or a block then gives a transposed vector, counts as
  one that holds a transposed vector, as it does after `r = transpose(w)`. So
  `r = zero(A); r = let v = w; transpose(v) end; p = r * w` is refused: Julia
  gives `p` another shape for the transposed vector than for a matrix. Write
  `p = dot(w, w)` in place of the three lines.

### A chained comparison

- **Built now, where 0.1.97 refused it:** `a < b < c` in an update or in an
  equation of a state with methods, as `x = 0.0 < a < b ? 1.0 : 2.0`, and
  `a .< b .< c` for arrays. The refusal was "cannot infer sampler layout for <".
  - As in Julia, `c` is computed only where `a < b` holds. In an update that also
    holds for a method of the state, the field of an entry and a choice that the
    build decides, as in `0.0 < a < limit()` and `0 < k < rows[k].mu`.
  - **In an equation of a state, the field of an entry is refused as such an
    operand,** as in `ok = 0 < k < rows[k].mu`. Write the comparison in an update,
    which reads the entry only where `0 < k` holds. The refusal says to give the
    entry a name first. Do that only where `k` is always the number of an entry:
    `m = rows[k].mu` is read for every `k`.
  - In an update with `given` from `bindings`, `x = 0.0 < a < given(b) ? 1.0 : 2.0`
    is refused. Write an `if` statement on `0.0 < a`, with `top = given(b)` as a
    line in it and then `x = a < top ? 1.0 : 2.0`, and `x = 2.0` after its `else`.
    For the following two comparisons the build writes the branch itself, with
    `limit()` a method of the state: `0.0 < a < given(limit())` and
    `0.0 < a < given(b) < limit()`.
  - A step or a draw in such a comparison is refused as before, with the advice to
    write `a < b && b < c`.
  - A chain with plain and dotted operators gives a name no shape. Where nothing
    else gives it one, the text is refused.
  - **For JAX and C++, write a dotted chain as two comparisons,**
    `(a .< b) .& (b .< c)`. ReactiveKernels writes no `a .< b .< c` there, and
    refuses it with "`.<` is not defined" or "unresolved name `.<`". In C++ such
    a mask has to stand in the expression that uses it. As a line of its own,
    `mask = (a .< b) .& (b .< c)`, it is refused there. A plain chain,
    `a < b < c`, is written for JAX.

### An update that is given a `Symbol` or `nothing` of `constants`

- **Built now, where 0.1.97 stopped:** a call that gives an update a name of
  `constants` that holds a `Symbol` or `nothing`, as `by_rule!(__self__, family)`
  with `constants=(; family=:normal)`. The update decides its branches by it, as in
  `if how == :normal`, `if how === :normal` or `if isnothing(part)`. The build
  stopped with a `MethodError` from `convert`.
- **Refused in words now:** such a name that is read as a value, in an update and in
  the text of the state, and a number of `constants` that the build has to set and
  that is no `Bool`, `Int` or `Float64`, as `1.5f0` or `Int32(2)`. An example that
  `hints` has under such a name gives it no value: a `Symbol` or `nothing` is
  refused all the same, and a number is set as without the example.

### A number has the type of its prototype

- **Breaking: a constant, a copy or a function's result of another number type
  than the prototype's is refused,** in every way of running a method. Until
  now each way did something else with an `Int` in the place of a `Float64`: the
  interpreter and compiled Julia went on with the `Int`, which can overflow and
  divides as integers do, and C++ and JAX converted some of them.
  - **What to change:** write `0.0` or `zero(x)` where a function returns `0`, as
    in `x > 0 ? x : 0`, or convert the result, `Float64(f(x))`. If the other
    type is the one that is meant, give it to the prototype. The refusal names
    the function, the value and both types, and says this.
  - The build refuses a function of `bindings` that Julia knows can return
    another number type. What Julia cannot know before the call is refused at
    the call that returned the number. A field of a tuple or a named tuple is
    held in the same way.
  - A method built by hand from `MethodSpec` has its constants and copies
    checked where it gets its prototypes: by `prepare_julia`, `jax_source`,
    `resolved_procedure`, `resolved_kernel` and the C++ functions.
  - Compiled Julia checks a result only where it cannot infer the type. The
    text of a compiled step is the same as before.
  - A JAX module checks what a bound function returns while JAX traces it, and
    raises a `TypeError`. A plain Python number and a weakly typed value of the
    same kind count as the prototype's type. A random key of JAX is no number,
    so a prototype such as `UInt64(0)` for it stays right. The numbers do not
    change.
- **Breaking: the interpreter refuses an input number of another type,** as
  compiled Julia does: `run!(sampler; step_size=1)` where the sampler was built
  with `0.125`. Until now it went on with the `Int`.
- `run_resolved` takes `prototypes`, and then holds a program's numbers to them.
  Without them it has nothing to compare with, and runs as before.
- A target that returns a value of another type is refused with these words too.
  That was a `TypeError` without a name.

### A change of centring in the warm-up

- **An accepted change evaluates the target once.** The step between rounds
  checks the target at the moved point. A compiled Julia step and the emitted
  JAX `between` then evaluated it there again for the next round. They now carry
  the log density and gradient of the check, as a rejected change keeps those it
  had.
- **A batch in JAX takes the step only when a chain asks for it.** Under
  `jax.vmap` the emitted `round_quorum` and `run_quorum` computed the step for
  every chain after every round and then selected. They now skip it after a
  round in which no chain changes its centring. This holds for every
  `QuorumMethod` with `between`; a method without one keeps its text.

  Emit a stored module again to get both. The values are the same.

### BRM models: the centring kernels take BRM's default

- **Breaking: `brm_centering_kernels(rk)` has `block_means=true` by default,**
  as BRM's `adaptive_centering_problem` has. Where the mean of a grouping's
  effects can be separated from the differences between its levels, that mean has
  a coordinate of its own. 0.1.98 raised an `ArgumentError` there and asked for
  the keyword.
  - **If you give `adaptive_centering_problem` the option `block_means=false`,
    as 0.1.97 advised, give it to the kernels too.** Nothing reports it when you
    come from 0.1.97 or older and leave it out: one position is then another
    point of the model in the two.
  - A call that names the keyword gives what it gave, and so does a call for a
    model without such a grouping. `export_brm_method` does not change.
  - `block_means=nothing`, the default of 0.1.98, is no longer a value of it.

## 0.1.98

**Breaking in this version.** Each of these says Breaking where it stands
below, with what to change.

- **The package needs ReactiveKernels 0.2.417 or later,** and an environment
  that pins it by its URL has to name its folder.
- **Some updates that gave another value than Julia are refused,** above all a
  write or a draw under one of two names of a value.
- **Other such updates are built and give Julia's value now,** so their results
  change.
- **Four more names belong to a NUTS method,** and an extension cannot use them
  for a function of its own.
- **BRM models:** `brm_centering_kernels(rk)` can ask for a choice, and a new
  WarmupHMC export has other sampler positions by default.

### ReactiveKernels 0.2.417

- **Breaking: the package needs ReactiveKernels 0.2.417 or later,** with
  ReactiveKernelsCpp 0.1.17 and ReactiveKernelsJAX 0.1.11. An environment that
  pins ReactiveKernels by its URL has to name the folder too, since the core
  has moved within its repository: `subdir = "packages/ReactiveKernels"`.
  - The versions 0.2.400 to 0.2.404, which can give a wrong gradient, stay
    excluded, and the special case for the commit of 0.2.399 is gone.
  - The stored sampler programs and the table of sampler forms are the same to
    the last line.
- **An installed 0.1.96 does not load beside ReactiveKernels 0.2.395 or later,**
  although its bounds admit them. It stops while it precompiles, with
  ``UndefVarError: `_jax_param_name` not defined``. Take 0.1.97 or later. The
  error was seen with ReactiveKernels 0.2.417, where 0.1.97 loads. That it
  begins with 0.2.395 is read from the source.

### Updates that gave another value than Julia, without an error

0.1.97 lists sixteen such forms. Eight of them now give Julia's value or are
refused when the method is built. The other eight are listed at the end of this
section, with three more limits.

**Breaking: refused now, with what to write instead**

- **A write under one of two names of a value, where the other name is used
  after it.** `z = y; z[1] = 9.0; out = sum(y)` gave the old sum, and Julia gives
  the new one. Write `z = copy(y)`, or write into `y` itself.
  - The same holds for `t = y'`, for a named tuple with two names, and for an
    argument whose default names the value.
  - A second name that is only read stays as it is.
  - The build does not ask which entry a line writes or whether a branch runs.
    So `z = y; z[1] = 9.0; out = y[2]` is refused too, although its value was
    right. The same goes for `t, e.at = e, z` before a line that reads `t.at.b`,
    where `e.at` held `z` already.
- **A draw from a random stream that has two names, where the method uses the
  other one too.** After `other = rng; x = randn(other)` the stream `rng` had not
  moved, so the next step drew the same number again. Draw from `rng`, or write
  `other = copy(rng)` for equal numbers on purpose.
  - Three kinds of right texts are refused with it. A line that reads
    `other.counter` and then calls a step that draws: read the counter in a line
    before. `other = rng` where `other` gets another stream before any draw: leave
    the first line out. And a swap of two streams before a draw, as in
    `rng, mate = mate, rng`: leave the names as they are, and draw from the other
    one.
- **`w .= v .* renew!()` where the step gives `w` a new array only in some runs,**
  or where the build cannot tell. Give the step's result a name in a line before.
- **A dotted expression with an array of a held state, before a step of which
  the build cannot tell whether it writes that array,** as
  `sum((g.u .+ 1) .* set!(g, s))`. `sum(g.u .* set!(g, s))` is refused since 0.1.97.
- **In `kernel_method`, which is not exported:** a line that gives a name a named
  tuple with other fields, after the method has read what that name held before
  the call. Give the named tuple a name of its own.

**Breaking: another value than in 0.1.97, the one that Julia gives**

- **An array inside a larger dotted expression sees the step beside it.** Julia
  computes `v = (w .+ 1) .* nw!()` as one loop after the step. With
  `w = [3.0, 1.0, 2.0]` and a step that sets `w[1] = 50.0` and returns 2.0, `v` is
  `[102.0, 4.0, 6.0]` now and was `[8.0, 4.0, 6.0]`. A part that is no dotted call,
  as `sum(w)`, is still computed before the step, as in Julia.
- **A place on the left is found before the step on the right, where Julia does
  so:** the computed index of `u[3 - k] += nk!()`, the column of
  `m[:, k] .= u .* nk!()`, and the entry of `table[k].b = nk!()`. Where the step
  changed `k`, the value went into another entry.
- **`w .= v .* renew!()` writes into the array that `w` had before the step,** also
  where the step gives `w` a new one.
- **A name on the left of several takes a name or a number at once.** In
  `x, out = y, more!()` the step reads and writes the new `x`. `x` got its value
  after the step before.
- **A method reads what its own line gave a name in the call before.** With
  `out = kept.mu` and then `kept = (; mu=0.0, n=x)`, the second call read the
  caller's value again.

**Built now**

- **An update whose state has an equation that the build knows no shape for, if
  the update does not need it.** `b = mean_of(a)` stopped every update of the
  state until the call gave `hints=(; b=value)`.
- **Every field of a stream that a free update has made,** as `made.seed` after
  `made = seeded_at(n)`.

**Still another value than in Julia, without an error**

- `w .= last(v)`, with one number on the right.
- `for k in 1:3` where the state has a value `k`, which the loop writes.
- Two updates whose loops have one name for their variable, where one calls the
  other inside its loop, and the inner loop runs over an array or ends with
  `break`: the outer loop goes on with the inner one's last value. The same goes
  for `for big in 1:3` around the call of an update that reads a constant `big`
  of the module. Give the variables names of their own. No sampler of the
  package has such a pair.
- A new value for an input that has a second name, and for an argument whose
  default is a named tuple with a written field.
- A copy of a state that holds another state with the same input, that was given
  one quantity twice, or of which one input is computed from another; and a state
  that comes out of an expression, as `identity(inner)`.
- `a, x = b, f!()`, where `f!` is handed in and reads or writes `a`.
- The build does not see a second name in five places, which the README names.
  Write `copy` there.

### Four more names belong to a NUTS method

- **Breaking: an extension of a NUTS method cannot use the names
  `seed_weights!`, `record_seed!`, `propose_first!` and `propose_next!`.** They
  are updates of the method now, which its rules share. An observer or a layer
  that calls a function of its own by one of these names was built before. It is
  refused now with "is a routine of the method": give the function another name.

### A `Float32` NUTS chain with a stream runs as a JAX module

- A NUTS method built with `nuts_randomness(:stream)` can now run as a
  `Float32` JAX module. 0.1.97 refused to emit one.
  - With JAX's 64-bit mode off, give the step of `bind_nuts` one typed Threefry
    key, for example `jax.random.key(17)`. With it on, keep giving one integer
    per chain. A split or folded key starts its own chain.
  - A step or a segment refuses a transition number that leaves no room for the
    next one. In 32 bits the last step takes 2,147,483,646.
  - Tested on the CPU against compiled Julia, for the rules of DynamicHMC, Stan
    and BlackJAX with a unit, a diagonal, a dense and a low-rank metric: keys,
    directions and uniform numbers are equal, and positions agree to 3.5e-4.

### The index of a loop is an `Int`, also in JAX

- **A loop counts in `Int` in every form of a method, whatever integer its count
  is.** Up to 0.1.97 two forms counted in the type of the count: the JAX module,
  and the method as one kernel (`resolved_kernel` prepared in Julia). So
  arithmetic on the index could overflow a narrow type without an error.
  `total += i * i` in `for i in 1:n`, with `n = Int32(50000)`, gave
  2.594833637164e13 there under `jit`, in place of 4.1667916675e13.
- **Which results were wrong:** only those with a count of another integer type
  than `Int`, where the arithmetic on the index leaves that type. The
  interpreter, `prepare_julia` and C++ were right. No sampler of this package
  has such a count, and no emitted text with an `Int` count changes.
- Where JAX runs with its 64-bit types off, the index has 32 bits, as every
  integer has there.
- **Still wrong in JAX:** a range that computes with a narrow count and a
  literal, as `n:-1:1` with `n = UInt8(200)`. ReactiveKernels computes `1 - n`
  in the narrow type; it is reported there.

### Three forms of a line are built that 0.1.97 refused

- **A reduction by a function with its keyword after a semicolon.**
  `sum(abs2, v; init=0.0)`, and the same with `prod`, `maximum`, `minimum`,
  `all` and `any`, is built like `sum(abs2, v, init=0.0)`. Before, the build
  took `abs2` for a quantity.
- **A reduction with a start, as an equation.** `squares = sum(abs2, v; init=x)`
  was refused with "the build knows no shape for the result", also with a comma
  before `init`, where the same line in an update was built. It is built now
  for `sum`, `prod`, `maximum` and `minimum`, by a function or not. The start
  has to have the type of the result: write `init=0.0` for a sum of `Float64`
  values, and not `init=0`.
  - `total = sum(abs2, r; init=0.0)` with `r = transpose(x)` is built too, as
    `total = sum(abs2, r)` was.
  - Over an array, JAX takes a start for `sum` and `prod` alone, and C++ for
    `maximum` and `minimum` alone. The others stop with ReactiveKernels' error
    when the JAX or C++ text is written, as "keyword arguments init to `maximum`
    have no JAX translation". The interpreter and compiled Julia take all four.
  - For a vector that is not empty, `max(x, maximum(abs, v))` is written for
    both, and so is `sum(abs(y) for y in v; init=x)`.
- **The product of a vector of flags with a transposed one.**
  `a * transpose(b)` for two `Vector{Bool}` has the shape and the flags of
  `a .* transpose(b)`. Where `row = transpose(b)` stands in a line before,
  `a * row` stays refused.

### BRM models: the mean of a grouping's effects in a coordinate of its own

- **Breaking: `brm_centering_kernels(rk)` asks for a choice** where the mean of
  a grouping's effects can be separated from the differences between its
  levels. Pass `block_means=true` to match the default of BRM's
  `adaptive_centering_problem`. If you followed the advice of 0.1.97 and gave
  that function `block_means=false`, give it to the kernels too. Where the
  choice changes nothing, the keyword stays optional.
  - With `block_means=true` a model point and a sampler position differ also at
    control zero. Convert the point with the kernel `from_model`.
  - With 0.1.97 and BRM 0.3.194 or later, give `block_means=false` to both
    functions: from that version on, BRM's `adaptive_centering_frame` separates
    the means by default.
- **Breaking: a new WarmupHMC export of `export_brm_method` separates the means
  by default.** This changes the sampler's positions, and not the model or its
  posterior. Pass `block_means=false` for the coordinates of 0.1.97.
  - Existing exports keep their own coordinates. Keep the original bundle to
    resume a run exactly.
  - Give the export's `start` in the model's coordinates, and Python's
    `FitJob.initial["position"]` in the sampler's coordinates of that bundle.
  - An export with `kind=:fixed_dense` still samples in the model's coordinates.
    Its native checkpoint and its list of cells follow the new setting.
- The tests run with BRM 0.3.173. No version from 0.3.194 on has been run.

### Several linked elementwise lines over vectors fill the result in one pass again

- Since 0.1.97 the Julia driver computed such a kernel into an array of its own
  and then copied it. It now lets ReactiveKernels write into the result where
  ReactiveKernels says that it does so directly. At 10,000 entries, two and
  three linked lines take about 1.7 times a plain loop, against 2.1 and 2.2
  times in 0.1.97. No call allocates.
- Kernels with `ifelse.`, with undotted `+` and `-` of arrays, or over matrices
  are still copied.
- **The first build takes longer,** because ReactiveKernels prepares such a
  kernel a second time to give the answer. In a new session that is about 1 s
  for the first kernel (0.7 to 1.3 s measured), and 0.3 to 0.6 s for each
  further one, also where the answer is no. To build the same kernel again takes
  1 to 2 ms longer.

### The first JAX text of a session takes less time, and building a method takes more

- **The JAX text of a warm-up takes about 11 % less time** to generate its code:
  151 s in place of 170 s on one CPU, where 0.1.96 took 134 s. Julia compiled
  parts of the JAX writer again for every kernel of a method, and now compiles
  them once: 4,134 functions in place of 5,208.
- **Building a method takes longer than in 0.1.97.** The build does more now, the
  check for two names of one value among it. In a checkout the first NUTS method
  of a session took about 10 % longer, 19.9 s in place of 18.1 s, and a further
  one 0.21 s in place of 0.15 s, on one CPU of a laptop. An installed package
  compiles its Julia samplers ahead of time and was not timed.
- One part of the NUTS builder generates about 15 % less code. It compared the
  states of its pieces in code that Julia compiled for the types of all their
  fields, and now compares them one by one.
- **The first write of a bundle's two Pathfinder start files in a session** takes
  about 12 % less CPU time: 202 s in place of 229 s, for 100 coordinates, the
  mean of two sessions each. That is for everything that is new since 0.1.97,
  ReactiveKernels 0.2.417 among it. Nearly all of it is Julia compiling.
- No emitted text changes. The first JAX text of a warm-up and the first NUTS
  builder still take longer than in 0.1.96. The start files were not compared
  with it.

### The JAX form of `ess_rhat_method` is much faster

- A later call takes 0.78 s in place of 28.1 s in `Float64`, and 0.73 s in
  place of 10.6 s in `Float32`, for 100 coordinates with four chains of 1,000
  draws, on one CPU. With 10 slowly mixing coordinates it takes 0.12 s in place
  of 24.7 s, and 0.14 s in place of 10.4 s. No loop of its Fourier transform
  writes an array that it also reads any more; XLA copied such an array in every
  round.
- The results are the same to the last bit, and compiled Julia is not slower.
- It needs more memory, 2.87 MB in place of 1.72 MB for a slowly mixing
  coordinate in compiled Julia, and JAX takes about 3 s longer to compile it.

### Refusals that say what to write

- **A text that takes a value from a point** stopped with a `MethodError`. A
  method without `!` whose last line opens a point returns the value of that
  line, and a point has none. The refusal names the point and says to write
  `return` after it.
- **A routine in place of another that loses the result of `next`,** as
  `step_size = next(z; ...)`: the refusal says to return what the call gives,
  where the routine that it replaces returns something. The old advice, to keep
  the call alone, gave a text that was refused too.
- **A state equation that takes a Julia function's named tuple by position,** as
  `left, right = f(x)`: the error shows the line and how to read the fields,
  first as `r = f(x)` with `r.low`, then as `(; low, high) = f(x)` for fields
  `low` and `high`.
- **A literal or an expression given to a phase point or to a held state:** the
  error names the equation and the value that needs a name.
- **An assignment to several entries that is not supported:** the error shows
  the line and says to write the entries separately. A swap such as
  `x[1], x[2] = x[2], x[1]` still works.
- **An update that loses two assignments to one argument** names the first one
  that is lost also where it is `flag = !flag`, as it did for
  `flag = flag + 1`.
- **The errors of `stored_outside`** name the written value and the index as
  the author wrote them, also names such as `μ` and `_w` and the locals of a
  free update. An expression without a name still appears as a computed value or
  index.

### The manual

- Its tables are aligned to the left, and its comparison window opens in the
  middle of the screen.
- **Corrected: how often a warm-up evaluates the target when a chain changes
  its centring.** The manual, the docstring of `warmuphmc_method` and the
  changelog of 0.1.97 said once. A rejected change takes one evaluation. An
  accepted one takes two in the compiled Julia step and in the emitted JAX
  `between`, and one in the interpreter. Nothing that is computed has changed.

### Tests and benchmarks

- The emitted NUTS is checked against eight transitions that DynamicHMC made,
  in the interpreter, as a resolved program and in compiled Julia
  (`test/dhmc_transitions.jl`). Until now no group of the suite ran them.
- When `RK_JAX_PYTHON` is set, the BRM tests check the emitted centring maps
  and the adaptive `cdar` restart in JAX against the native values as the Julia
  tests write them.
- The tests compile and run the C++ for six calls of a kernel with an
  expression or a name as its argument, and compare the values and the lengths
  of vectors with those of the Julia and JAX tests. How often the argument is
  computed is counted only in Julia.
- The Python drivers compare the shape of every result, so an array of one
  entry no longer passes for a number.
- The compiled checks of a gradient in C++ run where ReactiveKernels' names of
  the tools are set (`RK_CPP_ENZYME_PLUGIN`), and stop where the path names no
  file.
- **Fixed:** `benchmark/warmup_replay/gpu_time.py` timed rounds that did nothing
  after the first. It judges each round outside the timer, checks that every
  lane advances, and gives compilation and the first round apart. No number of
  this repository came from it.
- `benchmark/nuts/README.md` says how to get the environment of its published
  comparison.

### Small texts of updates run beside plain Julia

- **New in the tests:** `test/against_julia` builds small updates from tables,
  one or more for each form of a line. Each runs in the interpreter, in compiled
  Julia and as a JAX module, and its results are compared with those of the same
  text as a function of plain Julia.
- **All 5,364 texts ran once, by hand, and 3,302 of them were built.** 11 of
  these gave another value than plain Julia without an error. With the repairs in
  "Updates that gave another value than Julia" above they ran again, with 41 more
  texts, and each has the result that it had. The 11 stay:
  - Ten write one value over an array with `.=`, as `w .= Float64(n)` does. That
    fault is known since 0.1.97.
  - `w = b ? (w') : v`, with vectors `w` and `v`, gives a vector under JAX, where
    Julia has a matrix of one row. The interpreter is right, and compiled Julia
    stops with a `DimensionMismatch`. This one is new.
- Of the rest, 1,948 texts are refused, and 114 have no value in plain Julia.
  `test/against_julia/outcomes.toml` says what became of each.
- **The forms in use were run again with one more line beside each.** They gave
  what they give alone, but for one text with a second name for an array, which
  is refused now.
- **The sixteen forms that 0.1.97 lists with another value than in Julia** are
  confirmed for 0.1.97. That list came from reading the build, and each has now
  been run. Eight of them are settled in this version.
- **1,259 texts for what can happen to a name** ran on this version too. No text
  that was right in 0.1.97 gives another value now. Of the 197 that were wrong,
  166 give Julia's value or are refused, and 31 stay wrong, in forms that this
  changelog or the README names.
- 137 of the texts run in the test suite, as the group `against-julia`. The
  known wrong ones stand there as broken tests.

### What four Pathfinder paths cost

- 0.1.97 starts each chain from the best of four Pathfinder paths. For four
  chains on an easy target of 100 coordinates, on one CPU and once compiled,
  the start takes 3.15 ms, and 1.04 ms with one path. The one path of 0.1.96
  took 8.36 ms.

### Known: a wrong gradient on Julia 1.12 with a registered Enzyme

- **Which models:** the log density has a loop in which each pass reads the
  array of the pass before in another order, as `v = view(v, n:-1:1) .+ 1` does,
  and its gradient comes from Enzyme.
- **What happens:** from the second pass on, the log density and the gradient
  are wrong, without an error. The same loop in plain Julia is wrong too, so the
  fault is in Enzyme.
- **Where it was seen:** 0.1.97 on Julia 1.12.7, with the registered Enzyme
  0.13.234 and 0.13.238. 0.1.98 has not been run there, and nothing in it
  repairs this.
- **What to do:** run such a model on Julia 1.10. On 1.10.12, Enzyme 0.13.234
  and 0.13.238 both gave the right values for such a loop in plain Julia. The
  tests of this package run on Julia 1.10 with Enzyme's `dogfood` line. On Julia
  1.12.7 that line, with its repair `noinline_replaced_calls`, gave the right
  values too.

### Known: four more limits, as in 0.1.97

- **`ifelse` between a matrix of one row and a transposed vector, in compiled
  Julia.** After `r = ifelse(u > 0, A, transpose(w))` with a matrix `A` of one
  row, `r * w` is a vector where Julia has a number, if `u` chose `transpose(w)`.
  So `r * w == 5.0` is false where it is true in Julia, without an error. The
  interpreter is right, and JAX refuses the line. Choose between two numbers, as
  in `p = ifelse(u > 0, sum(A * w), sum(w .* w))`.
- **`local a = v` in a method with `!`.** In a state with an input `a`, it sets
  the state's `a`, even inside a `for` loop, and a method without `!` refuses
  the declaration. Give the temporary a distinct name.
- **A low-rank metric in `Float32`.** A NUTS segment loses a direction whose
  variance is below about 1e-5 of the diagonal's: it is 12 % off at 1e-6 and
  zero at 1e-7. Take `Float64` for such a metric.
- **Low-rank directions at a call.** A prepared NUTS transition or segment does
  not check that the directions given to a call are orthonormal. Others bias
  the draws without an error.

## 0.1.97

**Wrong on Julia 1.12 with a registered Enzyme, without an error:** the log
density and the gradient of a model whose loop reads the array of the pass
before in another order than it fills the new one, as
`v = view(v, length(v):-1:1) .+ 1`. The repair that this version brings for
such a loop does not reach that fault. "ReactiveKernels 0.2.399" below says
where it was seen.

**Breaking in this version.** Each of these says Breaking where it stands
below, with what it meets or what to change.

In the text of a kernel or of a state:

- **A name that a method of a state without `!` assigns is the method's
  own,** and no field of the state. Five refusals of such a method, or of a
  call of one, come with it: a read of such a name before its assignment;
  the assignment of a name that the state carries; a name that some path
  leaves unassigned; a call that stands alone and changes nothing; a write
  into a field or an entry.
- **`a, = f(x)` and `(a,) = f(x)` are refused,** also as a part of a larger
  left side.
- **A `begin ... end` among the statements of a body is read as its
  statements.** A method whose body ends in a block returns the block's
  last expression.
- **A function that a statement defines and nothing in it reads is
  refused,** where the statement is the one statement of a body, or a
  `@node(...)` that is the last of several.
- **A docstring before a method is allowed,** and a body whose one
  statement is a documented method is a state.
- **An input of a state whose name ends in `!` is an update,** and an input
  and an update of one state have two names.
- **A held state that is handed on runs its own update** in the text of
  another held state and of an extension too, and two states that one text
  gave the same field to write are refused wherever the two updates are
  called.
- **A held state that takes a value apart by names writes its own values,**
  and not those that its holder has under these names. An update owns the
  names of a tuple inside a tuple.
- **`r, c = pair` gives `r` a named tuple by the names of its fields,** and
  not by their order. The same for `a, (r, c) = p, (s, q)`.
- **`transpose(x) * y` of two vectors is a number.** `r * y` is refused
  where the name `r` was given a transposed vector, and an input that is a
  transposed vector is a matrix of one row.
- **A named tuple that someone else holds takes its own fields and no
  others,** where an update gives another one to the name of an argument, and
  a held state to the name of an input that it was given. A free update that
  gives another value to the name of an argument which holds a named tuple or
  a stream is refused, and so is an update that does so where the build does
  not know the fields of the caller's value. Nor does it take another value
  for a field that is fixed when the method is built.
- **An argument that a layer's routine adds to those of the routine it
  replaces, assigns and then does not read is refused.**
- **A field of a held state or of a phase point that is read above the line
  which makes it is refused.**
- **A named tuple that is given with a dot, to a value of the state by its
  name, or inside another one, has the fields of the value there.**
- **A name of a state that an equation makes or reads has one place.** A line
  that gives it a named tuple writes the fields of the value there, and is
  refused where that value has other fields or the build finds none for it.
  So has a name that several methods of one `kernel_method` give or read.
- **A field of a Cholesky factor that an update was given is the caller's.** An
  update that writes one gives its argument no other value and changes nothing
  that the factor comes from, and a method without `!` writes none.
- **A field of a Cholesky factor, or of another value with fields, is written
  only where that value has one name in the method.** Write it under the name
  that has the value, or take a copy in a line, `q = copy(F)`. **Make results
  again** of an update that wrote a field under one name and read it under
  another.
- **An entry of a bank goes into a name as any other named tuple does,** and
  is refused where that one is.
- **A copy between two named tuples of values takes the same fields,** and
  `to = from` between a state and a value with other fields is refused.
- **A copy between two held states leaves out a named tuple that only one of
  them has made,** and a method that reads the field after it is refused. So
  is one that reads a field which a second copy took on from there.
- **A named tuple that an update writes with `(; ...)` takes no equation
  with it.** A state that stands whole in it is a copy of that state, as in
  0.1.96.
- **A name that holds a named tuple takes one with other fields only where
  the update owns the name,** and a name that holds one value takes no named
  tuple under a condition or in a loop that the run decides.
- **A name that holds a named tuple takes no one value,** as what a function
  of the module returned, or a number.
- **A value whose fields no line says is not read whole after a write of one
  of them, nor spread,** where only an input that shares its name has fields.
- **A function of `bindings` that is called with a name which its line binds for
  itself is refused,** by a `let`, a loop or a function in an expression, and so
  is the field of an entry at such a name in an equation of a state. A loop of
  an expression whose variable is an entry or a field is refused.
- **A method, a draw or the field of an entry that an update gives a name which
  its line binds for itself is refused,** and so is a choice at such a name with
  one of them in an arm.
- **A call whose function is read out of a value of the method is refused,**
  as in `model.scale(x)` for an input `model`, and in `(y -> y * n)(2.0)` for
  a quantity `n`. A function of `bindings` is called in the index of an entry
  that is written and in an entry of a bank, where the module's was.
- **A quantity of another state that the module of the text also defines is
  refused where the build would read it after a step that changes it.**
- **A name that stands before a later step of one statement is read where Julia
  reads it,** also in the call of an update, in a named tuple, in a `return` and
  beside a keyword. A text in which no value of the name is Julia's is refused.
  So is the call of an update on one of two held states that the build cannot
  tell apart, where a later argument has a step or a draw.
- **The default of an argument sees the arguments declared before it,** and no
  later one.
- **A held state's method that draws or writes is a step,** also under the name
  of a method of the state, and a line that reads before it what it changes is
  refused.
- **A name that the block around a text binds goes before the module's.** A text
  is refused where the module's kernel or state, or a function of Julia that
  this package reads itself, was taken for it, and so is one of these functions
  under a name of `bindings`.
- **An assignment inside an expression is refused,** and so is `catch n` in one
  where `n` has a value outside the `try`.
- **A method that changes the state, or a draw, is refused inside a `let`, a loop
  or a function of an expression,** except as the first value of a `let`.
- **`===` and `!==` have Julia's meaning,** and are refused where neither the
  build nor a comparison of two numbers can decide them.
- **A call that a kernel cannot take is refused where the text is defined,**
  also in an arm, a loop or a function that no run comes to, and in an update
  that no method is built from.
- **`w .= y` onto an array is refused where `y` is one number in a `let`, a `do`
  block, a choice or a block of several lines,** also in a branch that is never
  taken, and where the build cannot tell such a `y` from an array.
- **A copy beside a step, `copy!(w, step!())`, goes into the array that `w` held
  before the step.** It is refused where only some paths of the step give `w`
  another value, and where the step can write the array under another name.
- **A `let` of an update that writes into an array under a name of the text is
  refused,** as `w = let v = copy(v); v .= 2 .* v; v end`.
- **A function that writes into its argument, as `sort!`, is refused where
  another call can hand it an array that the text names,** as in
  `sort!(ifelse(flag, x, w))`, and in `sort!(mine(x))` where the value of `mine`
  can hold an array. Write into a copy. An update that writes a field of a named
  tuple, or draws from a stream, is told it by its name.
- **A write to `F.U`, `F.L` or `F.UL` of a Cholesky factor is refused.** Write
  the field `factors`. **Make results again** of an update that had such a write.
  Refused as well is a write to what is no field of a value that a function gave
  to a name which an input has too, and one where the build knows no type for
  that value.
- **`copy!(r, other)` in an update writes the named tuple that the update was
  told, also where the build does not know its fields at the call. Make results
  again** where `hints` does not name that value. A method without `!` that
  writes or draws there is refused, as it is with `hints`.
- **An extension that draws from a stream of the method's is refused** also where
  the build does not know at the point that it is a stream.
- **A condition that the build decides, as `isnothing(made.extra)`, is refused
  where only an input that shares the name of `made` says what it is.**
- **A step or a draw in a chained comparison is refused,** as `a < step!() < b`.
  Write the comparisons with `&&`.

In what is made of a built method:

- **An instruction that is attached to a built method writes the length of
  an array only as the text writes it,** and `QuorumMethod` refuses a
  `between` that is a method of another graph than the round's.
- **The size of an observer's field in a NUTS state is read at two
  examples:** 5 entries are no longer the dimension, nor 7 the depth, and an
  axis with one entry in the example stays one entry.
- **`resolved_kernel_sites` names each black box of a counted loop's round once,**
  under `:repeat`, where only the loop's two exits differ. The list is shorter.
- **`prepare_data` of a JAX module refuses a value that the cast would
  change,** and a dictionary with an entry that the method does not have.
  `bind` refuses a name that the module does not take.

In centring kernels:

- **The optional integration needs BayesianRegressionModels 0.3.173 or
  later,** where it took 0.3.151, and its `adaptive_centering_problem` needs
  `block_means=false` beside these kernels.
- **`centering_kernels(rows)` on rows with an HSGP cell needs
  BayesianRegressionModels loaded,** also for rows written by hand.
- **A `:car` or `:cdar` cell whose hyperparameter has `kind=:log_predictor`
  is refused.** Only rows written by hand have one.

In the warm-up:

- **`warmuphmc_method` takes `ad_backend`** when the prototype adapts its
  centring.
- **`shifted_sums` takes `count`.** `store!` of `leaf_recorder` and
  `store_draw!` of the chain are gone, and a chain's state has seven fields
  fewer.
- **A quorum of `warmuphmc_method` refuses chains that were built with
  different `segment_evaluations`.**
- **`warmuphmc_carried` lists more names** for a method with an observer, a
  layer or a step-size rule of the caller's that notes a value which no round
  reads. The emitted JAX module and a chain's state in it grow with the list.
- **With a `stepsize_adaptation_limit` of 0 or 1, `warmuphmc_method` gives
  other draws:** such a chain samples with a step size that passed its
  search, and searches again after each restart.

In NUTS:

- **A depth limit of 0 is refused** among the prototypes with which a method is
  built, also where they only fix types, by the C++ and JAX entries, and where a
  call gives it or a state holds it.
- **Low-rank `metric_directions` that are not orthonormal are refused** among
  these prototypes too, and by the C++ entries of a segment and of a search. A
  column that is not used is zero, as before.

In the draws of a method:

- **A vector of draws as long as a `Float32` vector that the method computes
  is `Float32`.** Up to 0.1.96 it had 64-bit numbers, and `Float32` ones only
  where the vector was an input. `randn(rng, Float64, length(y))` gives the
  64-bit numbers for every `y`.

In Metropolis, Hamiltonian Monte Carlo, its Riemannian form and the exchange
between two chains:

- **A proposal whose log density is NaN or `Inf` is refused, and every other
  one is taken with probability min(1, exp(log ratio)).** Only a run that met a
  log density of NaN, `Inf` or `-Inf` gives other draws.
- **A start whose log density is NaN or `Inf` is refused,** and by the two
  Hamiltonian samplers a start whose gradient is not finite. A chain never left
  such a start.

In fits from Python:

- **A fit that an earlier version began is not resumed,** as in 0.1.96: six
  of the files whose digests a fit's restart identity holds change, and one is
  new; for a fit by replica exchange `python/rkm_replica.py` changes too.
- **A fit's `diagnostics.status` can read `disagree` or `unchecked` where it
  read `ok`,** when a chain was left out unfinished. Code that takes a fit only
  where the status is `ok` runs as before and refuses more fits, some of them
  right ones. `diagnostics.left_out` says which chain it was and why.
- **`WarmupHMCBundle(directory)` refuses a `kind=:warmuphmc` export of an
  earlier version,** which has no start from Pathfinder. Export the model
  again, or choose `init="start"`. A chain that starts from Pathfinder starts
  elsewhere for the same seed.
- **`pathfinder_start` of `python/rkm_warmuphmc.py` is removed.** The method
  `pathfinder_start_method`, emitted to JAX, is what takes its place.
- **`ExportBundle(..., kind="fixed_dense")` refuses six settings of the
  retired fixed-window centring,** which it took and did not use:
  `window_length`, `max_windows`, `min_completed`, `initial_control`,
  `variance_cond_target` and `thresholds`. Leave them out.

In the environment:

- **Precompilation now leaves JAX generation to first use.** A copy
  installed by `Pkg.add` still precompiles Julia sampling. An unpacked
  source tree now builds only the small driver, like a git checkout.
- **The package needs ReactiveKernels 0.2.399 at the pinned commit, or 0.2.405
  or later in the 0.2 series,** where it took every 0.2 from 0.2.267 on. A
  kernel of your own meets what ReactiveKernels changed between 0.2.267 and
  0.2.399; seven of its changes can reach a text written for this package.
- **The environment has two more packages, ReactiveKernelsCpp and
  ReactiveKernelsJAX.** An environment that names the sources by hand adds
  both, if the Pkg of Julia 1.12 or older resolves it.

Slower than 0.1.96, measured with one CPU and Julia 1.10.12:

- **A kernel of several linked dotted lines that share a vector takes 31 to
  47 % longer per call in prepared Julia,** as `z = y .* w` and then
  `g = z .+ y`: 2.76 µs in place of 2.03 µs with 10,000 entries.
  `total .+ zero(total)` takes 52 to 54 % longer, 2.47 µs in place of
  1.61 µs. The result is right, and a warm call allocates nothing. The cost
  is one more copy of the vector. No sampler of this package is known to
  have the form.
- **The first build in a checkout takes longer,** where no package image
  holds the Julia sampler. NUTS took 21.6 s from the builder to the first
  transition, in place of 16.1 s, and the builder of the warm-up 27.6 s in
  place of 19.7 s. An installed copy precompiles Julia sampling; it was not
  measured.

What each of the first five meets is counted on the tree of this version, by
Julia's parser over the texts under `@kernel` of this package, outside its
tests where an item does not say otherwise, and for a refusal where the
definition is read by this version's reading of each text. No method was
built for a count. No refusal of the first five meets a text of PreWarmupHMC.
What each of the last thirty of the same list meets is counted in its
section.

### What the package precompiles

**Breaking:** Generating JAX code can take minutes on first use in each
process. In a trial with 100 coordinates, loading the package and generating
the warm-up code took about four minutes altogether. Writing the text of a
warm-up also takes longer than in 0.1.96: 191 s in place of 149 s, in one
run of each. To include JAX generation and Julia sampling in the package
image in any copy, add these lines to the active project that names
ReactiveKernelMethods.

```toml
[preferences.ReactiveKernelMethods]
nuts_workload = true
```

With neither preference set, only an installed copy in Julia's package
store precompiles Julia sampling. A checkout or an unpacked path builds
the small driver alone. `nuts_workload = false` selects that smaller build
everywhere. `precompile_workload = false` still disables both workloads.

### A method without `!` owns the names that it assigns

- **Breaking: a name that a method of a state without `!` assigns is the
  method's own, and no field of the state.** Each call has a set of its own,
  for the whole body, as in a function of Julia. Up to 0.1.96 such a name was
  a field of the state: a
  call left its value there, two methods that assigned one name shared it,
  and one method called with a vector and with a matrix was refused
  ("inconsistent sampler layout"). Such a method is built now.
  - **Such names are no longer outputs or inputs of a transition.** A
    transition that is a method without `!`
    (`compile_state_transition(state, :method, inputs; outputs)`) gives what
    the method returns and what the state has. A name that the method assigns
    and does not return is refused as an output, in words that name both ways
    out. Among the sources of a method such a name has the form
    `#method_<number>_name` and is scratch. A field of the state with that
    name, which only methods with `!` give, is another value.
  - **An array that such a method declares is its own too, one for each
    call:** `rows = Vector{typeof(u)}(undef, 2)`. 0.1.96 had one `rows` for
    the state, so it refused two calls whose entries differ ("the bank rows
    is declared twice"). As with every declared array, a transition is given
    its storage at entry, and the caller can leave it out. The name there has
    the form above, as `#keeps_3_rows`, where 0.1.96 had `rows`.
  - **An update outside a state can declare an array as well.** 0.1.96 refused
    it: "source #keeps!_4_rows is read before it is assigned".
  - **What the refusals below meet.** Each is of a method of a state without
    `!`, or of a call of one. Outside its tests this package has 57 such
    methods in its source: 8 in `src/nuts.jl`, and 49 in the five files of the
    SVI source that the module does not include yet and that no version
    builds.
  - **Breaking, and refused where the definition is read:** a method without
    `!` that reads such a name before it assigns it. `a = a + 1` there read
    the state's `a` and wrote it up to 0.1.96.
    - **Met:** no text. This version reads 43 of the 57 methods: the 8 of
      `src/nuts.jl`, and 35 of the SVI source one at a time. The other 14 use
      forms that the macro does not take yet, and nothing is said of them.
  - **Breaking, and refused where the definition is read:** a method without
    `!` that assigns an input of its state, or a name that one of the state's
    equations gives, as `best` here:

    ```julia
    @kernel search(x, best) = begin
        reset() = begin
            best = x
        end
        step!() = begin
            x = x + best
        end
    end
    ```

    Up to 0.1.96 the assignment set the state's `best`. Under the rule above
    the name would be the method's own and the state's `best` would stay,
    which is what a forgotten `!` looks like. The refusal names the method,
    the name, the line, and both ways out: name the method with `!`, or give
    its own value another name.
    - **Not counted:** an argument of the method, the variable of a `for`, a
      name that an expression binds for itself, as by a `let`, and a name inside
      an anonymous function or a generator. These are the method's already,
      whatever the state has under the name.
    - **Refused too, in words of its own:** `local best = x` in such a
      method, and `local best` with an assignment below it. In Julia the
      declaration makes a `best` of the method's own, which hides the state's
      in this method. The build makes no name of a method's own that the
      state carries too, and the refusal says that, and not that the state's
      `best` would stay. Up to 0.1.96 the line set the state's `best`. Give
      the method's own value another name. A `local` in a function that the
      method defines is that function's, and is not asked. No text of this
      package or of PreWarmupHMC has the form.
    - **Not refused:** a name that only methods with `!` of the state assign.
      Two methods may use one working name, as `rows` or `d`. Of the 57
      methods without `!` in this package's source, none assigns an input or
      a name that an equation gives, and 12 share a working name with a method
      with `!`. For what to look for there, see "Not refused, and it can give
      other numbers" below.
  - **Breaking, and refused where the method is built:** a method without `!`
    that assigns such a name on some paths only and reads it on another, as in

    ```julia
    branched(x) = begin
        if x > 1
            scale = 2.0
        end
        return scale * x
    end
    ```

    The same holds for a name that only the body of a loop assigns, where the
    loop can run no pass. The refusal names the method, the name and the line
    of the read.
    - **Up to 0.1.96** the read got what the state held as `scale`. That was
      the value at entry only until a call took the arm: this call left 2.0
      in the state, and every later call read 2.0. So the result depended on
      the calls before, and nothing said so. Where the state had no value of
      that name, the build refused the read, in words about `valid`.
    - **What to change:** assign the name on every path before the read. Or
      give what the method assigns another name, and start it from the
      state's value: `own = scale` before the branch, and `own` from there on.
    - A branch that the build decides, as by the length of an array, is no
      such path. An argument that holds a number or an array has the caller's
      value on every path, and may be assigned on some.
    - **Met:** no text. Of the 43 methods that this version reads, the text
      of one has a read that a path could reach unassigned: `station_point`
      of the SVI source assigns `frame` in one arm of `if isnothing(plan)`
      and reads it under `!isnothing(plan)`. The build decides that test.
  - **Breaking, and refused where the call is built:** a call of such a method
    that stands alone as a statement and changes nothing, as `reset()` here,
    where only methods with `!` give the state's `best`:

    ```julia
    reset() = begin
        best = x
    end
    step!() = begin
        reset()
        x = x + best
    end
    ```

    Up to 0.1.96 the call set the state's `best`. Now `best` is the method's
    own, and the call would change nothing without a word. The same for a
    method of a state that another state holds, called as `reset(inner)`. Name
    the method with `!`, or use what it returns.
    - **Refused also:** such a call that only computes, whose value is lost, as
      `halved(x)` here. Up to 0.1.96 it was built and did nothing:

      ```julia
      halved(v) = begin
          for _ in 1:3
              v = v / 2
          end
          return v
      end
      step!() = begin
          halved(x)
          x = x + 1
      end
      ```

      Use the value, as in `x = halved(x)`, or take the line out.
    - **Refused also:** such a call where the method assigns a name that the
      state has, as `best` here, whatever else it does. It may draw, or call a
      function given in `bindings`: the state's `best` would still stay, and
      up to 0.1.96 the call set it. If the method is to set it, name it with
      `!`. If not, give the method's own value another name.
    - **Met:** no text. Of the 197 methods of the 47 states of this package
      outside its tests, none has a statement that is the call alone of a
      method without `!`.
    - **Built:** a call that draws, since it moves the stream; one that opens a
      point, where an observer may listen; one of `turns`, which a layer may
      replace; and one of an argument, as `f(x)` in an update that is handed
      `f`. A draw in a part that a constant turns off, as in
      `if noise ... end` with `noise=false` in `constants`, still counts: a
      text that draws for one value of the constant is refused for none. The
      call of a method in such a part counts too, whatever the method does,
      since the build does not read a part that it leaves out. Where the part
      is built, the call is asked like any other. The call of an update among
      the state's inputs counts too where the state is given none, as with
      `observe! = nothing`.
    - **Built too:** a call of a method that calls a function given in
      `bindings`. It is called each time the line runs, and it may do more than
      return a value. A kernel is pure, also one given in `bindings`, and a
      function of the module is taken for pure. If one prints, give the call a
      name, as in `shown = note(x)`: then it is built.
  - **Not refused, and it can give other numbers:** `y = both()`, where
    `both` returns a value and also assigns a name that only methods with `!`
    of the state give, as in `best = x`. The state's `best` was set by that
    call up to 0.1.96, and now it stays. **What to look for:** a method
    without `!` that assigns such a name, where a method with `!` reads the
    name after the call or a caller asks for it as an output. If the method
    is to set it, give the method a name with `!`.
  - **Breaking, and refused where the call is built:** a method without `!`
    that writes a field of the state, or an entry of a field or of an
    argument (`v[1] = x`). So is one that writes any of these, or a stream
    that it is given, through a routine that it calls, as in `restart!(r)`.
    Up to 0.1.96 the write was made, and one into an array that the method
    was given changed the call's copy. Such a method may hand a record that
    it made to a routine with `!`. What a call can write is asked before the
    body of the method is built, so these words come first, also for a text
    that another refusal of this version would meet in its body, as a
    method that ends in the call of an update without a result (see the
    section on a `begin ... end`).
    - **Met:** no text that a version builds. None of the 8 methods of
      `src/nuts.jl` writes or calls a routine with `!`. In the SVI source 14
      methods write into an entry, 29 times, each into a name that the method
      itself assigns, which is built. One, `point_term`, calls two routines
      with `!`: what those can write the build says, and no build reads that
      source yet.
  - **As in 0.1.96,** such a method does not assign the name of an argument
    which holds a stream or another named tuple, and writes no field of it.
    The two refusals have the words of that version. The name of an argument
    that holds a number or an array may be assigned, and is the method's
    own.
  - **A draw is no such write.** A method without `!` may assign names of its
    own, and it may draw: `noise(r) = randn(r)`, called as `x += noise(rng)`,
    is built as before, since `randn(rng)` has no `!` either.
  - **What to change:** give the method a name with `!` if it is to change
    the state. That is not enough where it writes into an argument that is a
    plain value in the call: return the new value, or hand the method the
    state and write through a dot, as in `s.v[1] = x`. Add a name to its
    `return` if a caller selects it. Give a name of its own to a value that it
    computes from the state's value of the same name (`b = a + 1`).
  - A call of a name that the method assigns calls the function or the kernel
    of that name, as before: `energy = energy(q)` gives the method an `energy`
    of its own.
  - A routine that a layer puts in place of another, `state.routine(...) =
    ...`, assigns fields of the layer's own state as before, whatever the
    name of the routine.
  - In this package `join` of `nuts` (`rho`, `turned`, `joined`) and `turns`
    of `blackjax_nuts` (`inner`, `v_a`) are the texts with such names. The
    names of these values change in every printed and emitted NUTS program,
    and what is computed does not. An extension may now have an input or a
    field named `rho` or `turned` in a method by DynamicHMC's or Stan's rule,
    and `inner` or `v_a` in one by BlackJAX's. Such a name was refused as
    one of the method's.
- **Fixed: an input or a field may be named `result` or `value`.** The
  lowering gives these names to values of its own: `result` to what a method
  returns, `value` to a call inside an expression. The example of an input
  with such a name was taken for the example of these values too. Where the
  two had other types or shapes, as an array beside a number, the build was
  refused ("inconsistent sampler layout"), and an extension with such a name
  was refused in words of its own. The same held for the names that it gives
  to parts of an expression, as `record` or `entry`, and for a name that a
  free update assigns itself: `part = x / 2` in `@kernel bump_half!(t, x)`,
  called by a state with an input `part`.
  - Where no equation gives such a value a layout, as the array that a
    function of `bindings` returns, the example of the input of that name
    still stands for it. It does not for the fields of a named tuple, which
    need `hints` (the section "A value has its own fields, and not those of an
    input that shares its name"). Two such inputs whose examples differ were
    refused
    there as an "inconsistent sampler layout", and are refused now in words
    that name both and say what to write: a name of its own for the value,
    with its example in `hints`. Where that input is a transposed vector, so
    is the value, and a product `r * y` of it is refused as that of a name is
    (the section "The build of a method").
  - **In C++ an input named `result` has the field `rk_v_result`** in the
    record of inputs, in `cpp_source` and in every NUTS entry. The record of
    the results stays `rk_result`. A kernel of the method (`resolved_kernel`,
    `nuts_transition_kernel`, `nuts_segment_kernel`) has the port `v_result`
    for it, and so has the browser's binding of a C++ entry. Up to 0.1.96
    `resolved_kernel` refused such an input. In Julia, as in
    `inputs=(; result=1)`, and in the arguments of the emitted JAX entry the
    input keeps its name.
- **Fixed: a state with an input named `count` or `index` may have a loop.**
  The lowering gives these names to the number of a loop's rounds and to their
  counter, and a loop such as `for k in eachindex(x)` was refused in such a
  state, whether it mentioned the input or not.
  - **The loop counts with the author's name** in `for k in eachindex(x)`, `for
    k in axes(X, d)` and `for (k, v) in enumerate(x)`, as it did in `for k in
    1:n`. The printed program reads `repeat ... times, k = 1, 2, ...`, and has
    no `copy k = ...` in each round. The results are the same. No program that
    the package stores changes.
  - **`_` drops a part of a round,** as in `for (_, v) in enumerate(x)`. That
    was refused, in words about a line `_ = ...` that the text does not have.
- **A NUTS transition no longer takes `half_weight` and `half_accept` at
  entry.** The text that seeds a tree assigns both now, under every rule.
  `nuts_inputs` of a transition by DynamicHMC's rule with a diagonal metric
  has 12 names where it had the 14 that the entry of 0.1.95 on NUTS names,
  and every list of `nuts_inputs` and `nuts_segment_inputs` is two shorter.
  - Nothing to change where the list is taken from `nuts_inputs` or
    `nuts_segment_inputs`. A caller who writes the list by hand and still
    names the two in `valid` has the method built: the two are sources of
    the method, and the program does not read what the caller gives. Taking
    them out of the list is right too.
  - The one-step form and the warm-up carry both from one call to the next
    as before, since a round can end inside a half.

### One name and a comma on the left of an assignment

- **Breaking, and refused where the definition is read:** `a, = f(x)` and
  `(a,) = f(x)`, in an update, in a method of a state and in an equation of
  a state. In Julia `a` is the first entry of what stands on the right. No
  text of this package or of PreWarmupHMC has the form.
  - **What it did up to 0.1.96, by reading the source; no build of such a
    line has run.** One name beside one value was taken as a plain
    assignment: in an update, and in an equation whose right side is no
    call, as `low, = both`, `a` took all of the value. Beside a call of an
    update with several results the build stopped with "returns 2 values,
    but the call assigns 1".
  - **A text that was right is refused too: `a, = x` where `x` is one
    number.** The first entry of a number is the number, so the line gave
    Julia's value. The same holds for `a, = f(x)` where `f` returns one
    number, and for `a, = step!(z)` where the update returns one. Write
    `a = ...` without the comma.
  - **What to write depends on the right side,** and the refusal names a form
    for each kind. A test builds each of them.
    - A call with several results: a name for each other one,
      `a, b = f(x)`. In an update a `_` drops one, `a, _ = f(x)`.
    - A tuple or an array under a name: read the entry, `a = r[1]`. Several
      names do not take a tuple under a name apart: `a, b = r` stops in a
      free update and is not known to build elsewhere.
    - An array that the right side computes: keep it under a name first,
      `r = ...` and `a = r[1]`. `a, _ = v` stops for an array.
    - Values under names: keep them under a name and read the first by its
      name, `r = f(x)` and `a = r.low`.
    - One number: `a = f(x)` without the comma. `a = r[1]` has no shape for
      a number.
  - **The same form as a part of a larger left side is refused too:**
    `a, (b,) = f(x)`, at any depth. In Julia `b` is the first entry of the
    second value. The build took the names of a left side one after the
    other, so by reading `b` took the second value whole, also beside a call
    of an update. The refusal names a form for a part that is an array, a
    name of its own in the place of `(b,)` and `b = r[1]`, and for one that
    is a number, `b` in the place of `(b,)`. For a part inside another
    part, as `(c,)` in `a, (b, (c,)) = f(x)`, it names the form of the next
    point alone.
  - **A part that itself holds several values is not taken apart by the
    build,** and the refusal says so: the right side returns its values side
    by side, and the left side has a name for each, `a, b, c = f(x)`.
    `a, r = f(x)` with `b, c = r` in a line of its own is not known to
    build. What a function of Julia returns together has a shape only where
    each of its parts is a number.
  - **An equation of a state with a call on the right** took each name's
    entry by its index, so `a` was the first. It gives the call's result the
    shape of the names on the left alone, and one name beside a call with
    two results is not known to build. It is refused with the others.
  - `(a,) = (x,)`, the one entry of a tuple that the line writes, and
    `(; a) = r`, a field by its name, are as they were.

### A line that takes a value apart by names, in a state that another state holds

- **Breaking, and a result differs from 0.1.96: `(; a, b) = pair` in an
  update of a held state writes the held state's own `a` and `b`.** A name
  that a text assigns is a field of its state. The names of this line were
  not among the fields, so the line wrote what the holder has under such a
  name, without a word:

  ```julia
  @kernel adds_product(total) = begin
      add!(pair) = begin
          (; a, b) = pair
          total = total + a * b
      end
  end
  @kernel holds_product(a, total) = begin
      product = adds_product(total)
      go!() = begin
          pair = (; a=2 * a, b=1.0)
          add!(product, pair)
      end
  end
  ```

  From `a = 3` and `total = 0`, `go!` gives `a = 3` and `total = 6`. 0.1.96
  gives `a = 6`: this text was run there, on the interpreter. By reading, the
  fault stood since 0.1.91, the first version in which a state can hold
  another one.
  - **Two more lines had it:** `a, (b, c) = p, (q, r)` for `b` and `c`, which
    a run of 0.1.96 shows for `b`, and the variable of `for (; a, b) in pairs`,
    by reading alone. A loop over a vector of named tuples is refused where
    the method is built, in 0.1.96 by a run and here by reading.
  - **Two held states of one text shared such a name,** also where their
    holder has none, and a run of 0.1.96 shows it. Each has its own now.
  - **What to look for:** one of the three lines in an update of a state that
    another one holds, with a name that is no input of the held state. A line
    for each field, `a = pair.a`, was right, and a state that nothing holds
    was right too.
  - **Met:** no text. Of the 207 texts under `@kernel` in the files that the
    package and its extensions load, one has such a line, `dual_averaging` in
    three updates, and the names there are its own inputs. PreWarmupHMC has
    no such line. In the five files of the SVI source that nothing loads yet,
    7 of 20 texts have one.
  - A held state has such a value under the name of its slot, as
    `product_a`. That name is taken in the method, as for any other field.
- **Breaking, and a result differs from 0.1.96: an update owns the names of a
  tuple inside a tuple.** A free update owns every name that it assigns. In
  `a, (b, c) = p, (q, r)` it owned `a` alone and wrote the `b` and the `c` of
  the method, as a run of 0.1.96 shows for `b`. A method of a state without
  `!` owns them too, so it is refused where the state carries one of these
  names.
  - An argument that such a line assigns and nothing reads is refused, as
    with one name on the left, and a field that it writes counts as written.
  - **Met:** no text of this package or of PreWarmupHMC. The five test texts
    with a tuple inside a tuple on the left are refused for `(b,)`.
- **An observer, a layer and a step-size rule of the caller's can take a
  record apart by the names of its fields,** which are then their own. It was
  refused with "that form is not taken in an extension's text yet". A name
  that the method has is refused as in any other assignment, `(; energy) = z`
  for one, and the words say what to write: `own_energy = record.energy`.
- **Tested:** two calls, the second from the results of the
  first, against plain Julia, on the interpreter and as compiled Julia, for
  each of the first two lines, for two held states of one text, for a free
  update and a method without `!`; the loop by the fields of its state alone;
  and by a build each for an observer, a
  state that it holds, a layer and a rule.

### A line that takes a value apart, with a named tuple among the values

- **Breaking, and a result differs from 0.1.96: `r, c = pair` and
  `a, (r, c) = p, (s, q)` in an update copy a named tuple by the names of its
  fields.** Where the state holds `r` by its fields, they copied it by the
  order of the fields, without a word. It does so where an update writes a
  field of `r`, as here, or gives `r` a named tuple in another line:

  ```julia
  swap_fields!() = begin
      r.x = 0.0
      r.y = 0.0
      s = (; y=1.0, x=2.0)
      pair = (; s, last=3.0)
      r, c = pair
  end
  ```

  Julia gives `r.x = 2`. Up to 0.1.96 it was 1, by reading; no build of this
  update has run. The fault stood since 0.1.85, the first version in which an
  update can hold a named tuple.
  - **Where the updates only read the fields of `r`, both lines stopped the
    build.** A run of 0.1.96 gave a `TypeError` for `r, c = pair` and a
    `DimensionMismatch` for `a, (r, c) = p, (s, q)`, and neither names the
    line. Both are built now.
  - **What was right:** `a, r = p, s`, where each name has its value beside
    it, and, with `r` held by its fields, every line where the fields stand in
    the same order on both sides.
  - **Newly refused:** a line in which a name does not find one value, as
    `r, c = three` where the name `three` has three numbers. They went into
    `r.x`, `r.y` and `c` in a row. The words say to write a line for each
    name. Two numbers there, `r, c = two`, were refused before, for their
    count; the words show the line now, and that `r` would get one value. For
    a call on the right, as in `r, c = f(x)`, see below.
  - **Met:** no text of this package, tests included, and none of
    PreWarmupHMC. A line of this kind stands in the tests with numbers and
    arrays alone, which go by their order as in Julia.
  - A line without a named tuple among its names and values is built as
    before. `src`, `ext` and `test` had 1373 texts before this change. The
    front end by itself takes 1302 of them, and three of these have another
    lowered text now, each with a tuple inside a tuple. It refuses the other
    71 in the same words as before; none of them is in a file that the
    package or an extension loads.
- **Fixed: a plain name beside a named tuple has the shape of its value.** In
  `lead, r = u, s`, where `s` is a named tuple and the update assigns `u` in
  another line, the build stopped with "cannot infer sampler layout for lead",
  unless another line gave `lead` a shape.
  - **`y = x[at]` after `at, r = rows, s` reads the entries at `rows`.**
    Where no line assigns `rows`, 0.1.96 built the line as a read at one
    index. By reading, compiled Julia and the interpreter then stop with a
    `MethodError` when the method runs.
  - **Breaking: a transposed vector that `lead` takes this way counts as
    one.** With `row = transpose(x)`, `lead, r = row, s` and
    `lead = zero(M)` above it, for an input `M` of one row, `y = lead * v` is
    refused as it is after `lead = row` (see "`r * y` is refused"). 0.1.96
    built it. By reading, the interpreter gives a number there and compiled
    Julia a vector of one entry. Met: no text of this package, tests
    included, and none of PreWarmupHMC.
  - Any other line that was built is built as before. `low, r = n, s` still
    takes a whole number for a `low` that is a `Float64`, which the line
    `low = n` by itself refuses.
- **Each `_` in a tuple inside a tuple has a name of its own,** as in
  `a, _ = f(x)`. In `a, (_, c) = p, (s, q)` the value was kept under the name
  `_`, one for all such lines of an update.
- **Fixed: a value that a line drops ties no two names.** A state holds an
  input by its fields where a line between names ties it to a named tuple, and
  `_` counted as such a name. With `_, b = s, u` and `_, c = p, v` in one
  state, where `s` is a named tuple, the input `p` was held by its fields too,
  so a line `p = f(x)` elsewhere in the state met the refusal of the next
  point. By reading, 0.1.96 held `p` so as well. One text of this package has
  such lines, in the tests, and `r` is its one input with a named tuple.
- **A call or an expression for a named tuple is refused,** by the rule that
  such a name takes no one value (see "A name that holds a named tuple takes
  no one value"): `r, c = f(x)`, `a, r = p + 1, s`, and `r = f(x)` of a
  function that does not name its results, where the state holds `r` with the
  fields `x` and `y`. A kernel with the results `x` and `y` still gives them
  to `r` by their names. What `r, c = f(x)` did in 0.1.96 is read in its
  source. `r = f(x)` has a run in that section, and `a, r = p + 1, s` one of
  25 December 2026.
  - **In a method that copies a named tuple, or has a loop that can end
    early, the build stopped,** with a `BoundsError` that names no line. The
    points below are of the other methods.
  - **`r, c = f(x)` could give wrong values without a word.** Where `f`, a
    function of Julia, returns three numbers, `r.x`, `r.y` and `c` took them
    in a row. In Julia `r` is the first number and `c` the second. So did
    `r = f(x)` where `f` returns two numbers.
  - `r = f(x)`, where `f` returns a named tuple, stopped in Julia when the
    update ran, in any order of the fields. Generated C++ took the fields by
    their order.
  - `a, r = p + 1, s` stopped the build, with a `TypeError` that names no
    line.
  - What to write: `made = f(x)`, and then `r = (; x=made.x, y=made.y)`, or
    a line for each field, as `r.x = made.x`.
  - **Met:** no text outside the tests, and none of the 74 of PreWarmupHMC.
    In `src`, `ext`, `docs`, `examples` and `benchmark` Julia's parser finds
    five lines that give a call or an entry to a name which the same text
    gives a named tuple. By reading, three call a method of the state itself,
    and two are in a method without `!`, which owns the name. It finds no such
    line for an input or an argument of which the text reads a field.
- **Tested:** two calls against plain Julia, on the
  interpreter and as compiled Julia, for each form, for a swap, for `_`, for
  a call whose value has a name of its own and for a kernel that names its
  results; and the refusals.

### An equation that takes a value apart by the names of its fields

- **`(; low, high) = ends` among the equations of a state** gives each name
  the field of that name, as the line does in an update and in a kernel
  without methods. The value can be a name, a field, or what a function, a
  kernel or another state gives, as in `(; hi, width) = span(low, x)`, which
  is taken once. Up to 0.1.96 the line was refused with "expected a quantity
  name or tuple" and an expression of the package's own.
  - It means the same as `low = ends.low` and `high = ends.high`, and is
    built as these two equations. Each name is a field of the state.
  - Between the `;` and the `)` stand plain names. An entry, as in
    `(; low, x[1]) = ends`, and a name with a type are refused, in words that
    show the line.
  - Refused as before: a named tuple written on the right, as in
    `(; a, b) = (; a=x, b=y)`.
  - `(; b, c)` as a part of a larger left side, as in `a, (; b, c) = p, q`,
    stays refused, in an equation and in an update. Up to 0.1.96 the words
    showed an expression of the package's own. Now they show the line and say
    what to write: `a = p` and `(; b, c) = q` among the equations, and in an
    update `a, part = p, q` and then `(; b, c) = part`. Where such a part of
    an equation is given a named tuple as it is written, they say an equation
    for each name of it, `b = v` and `c = u` for `(; b=v, c=u)`.
  - Where the value on the right is a held state that lacks an input, the
    refusal shows the names on the left, as in `(; wide) has no value for its
    input b`. To carry a value for that input, name the state in the text.
- **Two held states of one text can have an equation for two names,**
  `half, rest = divrem(k, 2)`. The build keeps the two results under a name
  that it makes, and made it once for each text. So the second of two such
  states in one method was refused with "duplicate recipe" and that name, in
  0.1.96 by reading. Each has a name of its own now. The same holds for a
  field of an entry that an equation reads inside a larger expression,
  `rows[i].moment` in `2 * rows[i].moment`, and for an index computed there.
- **Tested:** such a state beside the same one with an
  equation for each name and beside plain Julia, two calls each, on the
  interpreter and as compiled Julia; the state held once, by a state that has
  values of its own under two of the names, held twice, and held beside three
  of the same lines; the equation for two names held twice and beside the
  same line; an equation that reads two entries held twice; an observer with
  two such equations; and the refusals.

### Values under names that a line takes by their place

- **Fixed: `left, right = f(x)` in an update runs where `f` returns
  `(; low, high)`** and other lines give `left` and `right` their shapes.
  `left` is the first value and `right` the second, as in Julia. By its source,
  0.1.96 built such a method, which then stopped: with a `MethodError` of
  `assign!`, prepared for Julia with "Julia transition result arity", and in
  JAX code with "kernel must return a tuple of 2 outputs". C++ code reads each
  value by its place, as before. Where a name on the left has no shape, the
  build still stops.
  - A named tuple that a binding (`NativeBinding`) returns for several names is
    refused as before. Its fields can have another order than the names.
  - JAX code has one statement more for every line that takes the parts of one
    result so, a tuple's too.
  - **Tested** on the interpreter and as compiled Julia, with shapes from lines
    above and from lines below, and as one kernel. The C++ code is made and not
    compiled. The JAX code runs where the tests have a Python with JAX.
- **The words of a stop.** `left, right = f(x)`, where `f` returns its values
  under names and a name on the left has no shape, was stopped in 0.1.96 with
  "take them by name, as in `(; low, high) = f(x)`". In a state that has a
  field `low`, that line writes the field. The stop now names the way out
  that writes no field first: keep the values under one name and read each by
  its name, `r = f(x)` and `r.low`.
  - It lists the names on the left that have no shape, as the text has them,
    and `_` for a result that the text drops, in a method with `!` and in one
    without (see the next section). It listed every name of the left side,
    also one that has a shape.
  - It says "has its values under the names", also of a kernel of the module
    whose one result is a named tuple of arrays, where it said "returns its
    numbers".
  - Where several lines of one update take such a result by place, each is
    asked for the names without a shape. Only the last was asked.

### Several names take what one call of a function of Julia returns, in every method

- **Fixed: `half, rest = divrem(k, 2)` in an update stopped the build** with a
  `BoundsError` that named no line of the text, where the same method also
  copies a named tuple or a state, as in `r = (; half, rest)`, or has a loop
  that can end early, as one with a `break`. There the build follows the paths
  through the method, and it asked the call for a second result, where the
  call has one that both names share.
  - Met is a function that is no kernel, as `divrem`, `sincos` or one of the
    author's own that returns a tuple, and a function of `bindings` with one
    result that is a tuple, as `PureKernel(spec; have=(:k,), want=(:value,))`.
    A kernel with a result for each name is not met.
  - It was an error in the build and never a wrong value.
- **Fixed: `check_program` refused a right program,** in which one call gives
  several names the parts of its result, or one name all its results as a
  tuple. The `ProgramCheckError` said "passes 1 arguments for 2 results to a
  kernel of 1 arguments and 1 results", in any method. The two numbers may
  differ now where one of them is 1. Still refused are two results for three
  names, and several names for a named tuple of results or for a slice.
  - The scheduler asks the same check whether a field that it computes a
    second time is needed there. Beside such a call it had no answer, so a
    computation that no path needs could stay, and `program_notes` gave an
    empty list. The values were right.
- 0.1.96 has both, read in its source; no build and no check of such a line
  has run.
- **Tested:** both forms of the line, two calls against plain
  Julia, on the interpreter and as compiled Julia; a scheduled call with one
  result for two quantities and with two for one; and the checker on each.

### What a refusal shows for a value of a called method

- **Words: thirteen refusals show a value of a called method as the text
  has it.** Where the build expands a call of a method, it gives each value
  of the method a name of its own, `#method_<number>_name`. Nine refusals
  took the start of that name off for a method with `!` alone, and four for
  none. A method without `!` owns the names that it assigns in this version,
  so its author met `#spread_3_left` there, or "a value of this method", and
  a line that the four showed had no left side. The thirteen now show, for a
  method with `!` and for one without:
  - **a name that the author wrote** as it is, `left`, and the line with its
    left side;
  - **`_`** for a result that the text drops. A name `dropped` that the
    author wrote is shown as `dropped`; the stop of values taken by their
    place showed it as `_`;
  - **the value of an argument** that the build keeps across the call, or
    that a default gave where the call leaves the argument out: "the
    argument `k` of `gap`". It was shown as `arg_k`, or as `k`;
  - **a value that has no name in the text** by its expression, as Julia
    prints it: "the value of `a - k * b` in `spread`". A long expression of
    one line is shown whole. Where no one expression of one line stands
    for it, as for a result that two `return`s give, for a draw, and for a
    value with `if`: "a value that `spread` computes". So is the number of
    rounds of a loop, which this package computes from the range. These
    were shown by a name that this package made, as `value`, `result` or
    `argument`.
- **The thirteen** are the two stops of a name without a shape (values taken by
  their place; no equation gives a shape), and the refusals of: an entry of
  a bank that is fixed when the method is built; a copy that the build
  decides by, in two places; a field that a copy leaves out, and a whole
  value read after one of its results; a write of a field of a value that is
  no named tuple; a size that decided a branch; a name read in the
  assignment that gives it its first value; an equation that reads a name
  with a transposed vector; and, in two places, an equation that fits the
  sizes of the example of a NUTS method and no others.
- **Words: the ways out of the stop of a name without a shape are written
  with what the author can type.** For a value of a called method they were
  written with `name`.
  - For a name that the author wrote in a method which the built method
    calls: "In the text of `halved`, an earlier line can start the name from
    a value whose shape is known, as `half = zero(x)` does", and an example
    under that name, `hints=(; half=value)`, which reaches the method's own
    value. Where an input has that name, an example under it is the
    input's, and the first way stands alone.
  - For a value without a name in the text, no key of `hints` that its
    author could know reaches it. The words give the first way alone: a
    name for the value in that method's text, which an earlier line starts.
  - For a quantity of the state, as before.
- **Words: the stop of a name without a shape lists no name that the build
  made and that has no words.** It gave such names beside those of the text,
  up to 0.1.96 too. One of them had a number that changes from one session
  to the next.
  - Of `a, b = f(x)` among the equations of a state it said "cannot infer
    sampler layout for ##joint#225, a, b", and says "for a, b" now. Of
    `a = 2 .* f(x)` in an update it said "for #call_9_1, a", and says
    "for a". So for `a = g(x, f)`, where the kernel `g` is given the
    function `f` (`#passed12_value`), for a named tuple that a call takes
    whole (`#record11`), and for the second producer of a field
    (`#second_energy`).
  - Where only such a value lacks a shape, as in `v[1] = f(x)`, it says "for
    a value that has no name in the text".
  - A result that is read by its name is said with the dot: of the equation
    `r = f(x)` with an `f` that names its results it said "for #joint7,
    r_low, r_high, #record11, r", and says "for r.low, r.high, r". So for
    such a line in an update, where it said "for r_low, r_high".
  - For a function that names its results the line is shown as the text has
    it, `r = f(x)`: of an equation it showed `f(x)`, and in an update
    `r_low, r_high = f(x)`.
  - Every other equation that it shows is as before, and so are the two ways
    out for it.
- **Words: the stop of two shapes that do not agree** names a value as the
  stop of a name without a shape does. For a function among the equations of
  a state that names its results, with an example in `hints` that does not
  fit the shapes which the build finds itself, it names the result that
  differs: "inconsistent sampler layout for r.high: Vector{Int64} and
  Vector{Float64} must agree in type and array axes" for `r = f(x)`, where
  it said "for r_high", and "for the result `high` of `f`" for `(; low,
  high) = f(x)`. For `(; high) = f(x)` with an `f` that names one result it
  says the same.
- **The stop of a name without a shape names ways out that build for a
  function that names its results.** With `r = f(x)`, an example of each
  result does it, wherever the line stands: `hints=(; f=(; low=value,
  high=value))`. In an update an earlier line does it too, as `r = (;
  low=zero(x), high=zero(x))`. The words named `name = zero(x)` and
  `hints=(; name=value)` for an equation, and the same with `r_low` for an
  update. By reading, neither gives the call its results' shapes.
- **An example in `hints` for a function that names its results builds
  `r = f(x)` among the equations of a state too,** and `(; low, high) =
  f(x)`. It gave the shapes of `r.low` and `r.high`, and the value of all
  results together, which the build computes first, had its shape from the
  call alone. So by reading such a text could not be built up to 0.1.96
  where the build has no shape for what `f` returns; no build has shown it.
  In an update the example gave each result its shape before.
- **Words: the stop of values taken by their place** no longer says that
  `(; low, high) = f(x)` writes a field of the state where the names on the
  left are a called method's own. It says so where one of them is the
  state's. Where they are a called method's own and the state has a `low`
  or a `high`, the stop names `r = f(x)` with `r.low` alone: a method
  without `!` that assigns a name which the state carries is refused where
  the state is defined.
- **Shown as before:** a value that the build names from one of these, as a
  field of a record under a name of the method (`r_low`), except in the stop
  of a name without a shape where a line reads the field or a function that
  names its results gives it; and a name that this package made inside the
  right side of a line that a stop shows.
- **Words: more refusals say a quantity as the text has it.** They showed
  the build's name for a value of a called method, as `#gap_3_kept`, and say
  `kept`, or the words above for a value that has no name. An author's own
  name is shown as before. These are the refusals of: a write at a vector of
  indices whose sizes do not fit; an entry of an array where a whole
  quantity is named; a copy between two values that do not fit, or that
  writes one twice; a record that is given to a field with one value or to
  an input; the read of a field that a value does not have; a write to a
  name that is fixed when the method is built; a bank that is declared
  twice, or whose entry holds what it cannot; and a second equation for one
  name.
  - A bank that is declared twice with a power as its length showed
    `ReactiveKernelMethods._BankPower(2, :depth)`, and says `2^depth`.
  - A copy that does not fit listed the quantities of a named tuple, and
    says its fields.
  - One place is left as it is: the refusal of an instruction that a caller
    attaches to a built method and that gives the length of a declared array
    another value. Such an instruction is written with the names of the
    method's graph, and the refusal says them.
- **Words: a name that comes to stand for another value keeps its name.** An
  argument that was `nothing` when the method was built and is assigned, and
  a name that takes a named tuple with other fields, were shown as
  `#mine_15`. They are `mine`, and a field of the second is `mine_low`. A
  field of a value that has no name in the text is "the field `low` of the
  value of `f(x)` in `gap`", where it was `value_low`.
- **Words: a refusal says the author's statement where the build makes a
  line of a part of it.** Four forms were left:
  - with a field that `constants` names, `x = f(values[family.scale])` was
    shown as `x = f($(Expr(:kr_at, :values, :(family.scale))))`;
  - of an arm that is only a name, as `y` in `x = c ? f(x) : y`, it showed
    the line `x = y`, and says "the arm `y` of `x = c ? f(x) : y`";
  - `(; a, b) = f(x)` was shown as `(a, b) = (record.a, record.b)`. So were
    lines such as `value = y` for the `y` of `y += step!(x)`, and `result =
    r` for `return r`;
  - a draw in the refusal of a loop or of a comprehension was shown as
    `var"randn(rng)"(rng)`, and is `randn(rng)`.
- **Words: two `return`s of a method that do not fit.** Where one gives a
  named tuple and an earlier one a single value, or a named tuple with other
  fields, under a condition of the run, the words were about a name `result`
  that the text does not have, and advised a line that assigns it. They show
  the `return`, and say what to write there. So do they where the two differ
  inside a named tuple, and where one of them gives a value that is fixed when
  the method is built, by itself or in a field, such as a name that an
  equation of the state gives `nothing`.
- **No name of emitted code changes.** The Julia driver, the JAX module and
  the text of a program take their names as before, and none asks these
  words.
- **Tested** on the functions that make the words, with names made by hand,
  for each of the four kinds and both stops; and by builds: the whole
  message of the stop of a name without a shape for eleven texts whose value
  has a name of the build's own; each way out for the results of a function
  that names them, with the method's value beside Julia's on the interpreter
  and in compiled Julia; `left, right = f(x)` and `left, _ = f(x)` in a
  method without `!`; the stop of a name without a shape for an own name, a
  kept argument, a value of an expression and a result of two `return`s;
  both ways out for an own name of a method without `!`, the earlier line
  and the example in `hints`; the whole message of the stop of two shapes
  that do not agree, for four texts; and the form that the stop of values
  taken by their place names in a method without `!` of a state which has
  those names. For the last three: an own name of a method without `!` that
  is given a transposed vector, a result of two `return`s that is one, and
  the function that finds the equation which does not fit other sizes, asked
  by itself. The refusals that were added to these are tested by themselves,
  with names made by hand, and one of them by a build; each of the four forms
  of a statement and the two `return`s by the whole message of a refusal; and
  what the words advise for the `return`s is built. The two places of a bank
  that name a field of an entry have no test of their own.

### A function that names one result, and two results that an equation takes by their place

These are functions of `bindings` that name their results, as
`PureKernel(f; have=(:x,), want=(; value=:value))` does. What 0.1.96 gave is
read from its source and was not run.

- **Fixed: a wrong value.** Among the equations of a state, and in a kernel
  that is given the function, `r = f(x)` with an `f` that names one result
  took the first entry of that result for `r.value` where the result is an
  array. With `value = 2 .* x` and `x = [1.0, 10.0]`, `x .+ r.value` was
  `[3.0, 12.0]` on the interpreter, and is `[3.0, 30.0]` now, as in Julia.
  Nothing stopped the build, since the shape of `r.value` was the array's. A
  number as the one result was right on the interpreter. So was every
  function that names two results or more, and one that is given with
  `want=:value`.
- **Fixed: a line that could not be built.** In an update, the shape of the
  one result of `r = f(x)` was a tuple with one entry, while the method gave
  the result itself. So a line that reads `r.value` was refused, with
  "inconsistent sampler layout" or "cannot infer sampler layout", unless
  `hints` had an example of the result. It builds now, and so does a call of
  a function that is given with `want=(:value,)`: one result has the shape
  that it has under its name alone.
- **Fixed: a wrong shape under JAX.** The JAX module of a method took the one
  result of a function in a tuple with one entry, where the interpreter,
  compiled Julia, C++ and C take the result itself. So `x .+ r.value` with
  `r = f(x)` in an update, which 0.1.96 built with an example in `hints`, had
  the shape `(1, 2)` for two entries, `r.value` alone was that tuple, and a
  loop that carries the value stopped in JAX. The same holds for a function
  that is given with `want=(:value,)`, also in a method that is written as
  instructions. Now the module takes the result itself. The equation
  `r = f(x)` was right in the module of 0.1.96, and is now. `jax_kernels` is
  as it was: for `want=(:value,)` its function returns a tuple to Python.
- **`a, b = f(x)` among the equations of a state takes the results by their
  place,** in the order in which `f` names them, as the same line in an
  update does. It was always refused, with "inconsistent sampler layout for
  ##joint#225", a name that the text does not have. An example for the
  function builds it where the build has no shape for the results, by their
  names as elsewhere: `hints=(; f=(; low=value, high=value))`. With fewer
  names than results, or with more, it is refused in the words of an update,
  which name `r = f(x)` and `(; low, high) = f(x)`.
- **Tested** by builds, with the values beside Julia's: one result, an array
  and a number, in equations, in updates and in a kernel that is given the
  function, on the interpreter and in compiled Julia; the array in an
  equation and in an update, and two results by their place, as one kernel,
  as C++ text and under JAX too; two results in both orders; the whole
  message for fewer names than results and for more; and the stop of a name
  without a shape for `a, b = f(x)` with its way out. The JAX module of one
  result, an array and a number, in an equation, in an update and in a loop
  with a branch, is held to that of the function that is given with
  `want=:value`, as text. No test had a function with one named result in
  these places.

### A named tuple without a `;`, in two more places

- **The text of a call that ReactiveKernels recorded of a kernel passes the
  rewrite too.** A kernel that is given a function and calls it,
  `given((low=a, high=b), s)`, has the call's text from ReactiveKernels'
  record, and this package lowers it without `@kernel`. So the names of the
  fields were still looked up as names of the kernel, as everywhere up to
  0.1.95. Tested on the function that prepares that text. No kernel with
  such a call is built in the tests.
- **Words: two refusals show a named tuple as it is written.** They showed
  `(; low=a, high=b)` where the text has `(low=a, high=b)`: the refusal of a
  named tuple that the equations of a state give to something other than one
  name, as in `ends.both = (low=a, high=b)`, and that of a called name that
  nothing defines. Others still show the `;`: a call that stands alone among
  the equations, and the stop for want of a shape, which is thrown when the
  method is built.
- **Words: the default of a state's input that is a named tuple** was refused
  as an equation of the state. It is refused still, also where the named
  tuple is one of names, which an equation of a state now takes (the section
  "Authoring: an update among a state's inputs, a record of names, and what a
  holder gets of a state it holds"). The refusal says that it is a default, and
  what to write: leave the default out and give the input its value where the
  method is built, or declare the fields as inputs with defaults of their
  own. No text that was built up to 0.1.95 is refused by it.

### A `begin ... end` among the statements of a body

- **Breaking: a `begin ... end` among the statements of a body is read as
  its statements**, as in Julia, where a block opens no scope. It holds for
  the body of a definition under `@kernel`, of a method and of a free update,
  for an arm of an `if` and for the body of a loop, at any depth. A body that
  is filled with a quoted block arrives so: for Julia's parser
  `name(x) = $BLOCK` has the block inside the block of the body. Up to
  0.1.96 three things were looked for among the statements of a body alone.
  - **The methods of a state.** In `@eval @kernel name(n, x) = $BLOCK`, with
    a quoted block of methods, the macro found no method. It took the text
    for a kernel without methods and handed it to `ReactiveKernels.@kernel`
    as it was, with no word that a state was meant. The round of 0.1.96 met
    this in a test, as a syntax error about a header, which named neither
    the block nor this package. The text is a state now, the same one as
    with its methods in the body. Whether ReactiveKernels built any text of
    this form as a kernel is not known; one that it did build is a state
    now, and is written with `ReactiveKernels.@kernel` to stay a kernel.
  - **A method beside the methods of the body.** Where one method stood in
    the body and another in a block, the one in the block was read as an
    equation, and the definition stopped with "expected a quantity name or
    tuple, got" and its header. It is a method of the state now. Equations
    in a block were read as equations before, where the body had a method.
  - **The value of a method. This is what changes for a text that was
    built.** A method whose body ended in a block had no result. It now
    returns the block's last expression where a body without the block
    returns its last expression. What follows is by reading the source of
    0.1.96; no such text was run.
    - **Built before, and read as the method's value now:** the last
      expression of the block where it is a number, or, in a method without
      `!`, a name, a read with a dot or the call of an update that returns
      a value. It was read as a statement, without a word. An example is
      `moved() = $BLOCK` with a block of `step!(z)` and `z.position`, where
      `z` is a record that `moved` made: it returns `z.position` now. Where
      `step!` writes a value of the state, a method without `!` that calls
      it is refused in this version with any body, in the words of the
      section above on a method's own names ("the method `moved` writes
      ..."), and that item's count covers it. A call that read the value of
      such a method was refused, "returns no value", so no text that was
      built read one.
    - **Refused before, and built now:** a block that ends in arithmetic,
      as `a - k * b` in `gap(k) = $BLOCK`. Its last expression was read as
      the call of an update, and the build stopped with "is an ordinary
      Julia function, which cannot write a field".
    - **Built before, and refused now,** each as the text without the
      block is:
      - a method without `!` whose block ends in the call of an update that
        returns no value. Where that update writes a value of the state,
        the build says so first, "the method `moved` writes `a`", as it
        does of the text without the block: see the section above on a
        method's own names. Where it writes nothing that the method may not
        write, as an update that only draws, the call is read as the
        method's value, and the build stops with "returns no value; end it
        with `return value`". These words name the update that is called,
        and a `return` at its end builds; a method that is to return
        nothing ends as below;
      - a method without `!` whose block ends in an `if` with a value at
        the end of one arm and none at the end of another, "returns a
        value on some paths only".
    - **What to change:** a method that is to return nothing ends in an
      assignment, or in `return`.
    - No text of this package or of PreWarmupHMC has a method whose body
      ends in a block.
  - A method without `!` whose last `if` has an arm that ends in a block was
    refused with "returns a value on some paths only" where another arm
    ends in a value. Where no arm did, the method had no result. It is read
    as the text without the block.
  - `if c; return a; end` at the end of a block, with statements after the
    block, was read with a mark that the `return` sets. It is read as the
    text without the block is, with those statements as the other arm.
  - No text of this package or of PreWarmupHMC writes a `begin ... end` as
    a statement, or behind `&&` or `||`, where it is the arm of an `if` for
    the build. One test text of this package gets blocks there by
    interpolation, the free update `by_update!` in `test/random_draws.jl`;
    the macro gives the same code for it with this reading of a block and
    without it, and for each of the 1367 texts in `src`, `ext` and `test`
    that held no interpolation when the two were compared.
  - **Not looked for, as before:** a method under an `if`, in a `let`, in a
    loop or behind a macro. The next entry says what such a text meets.

### A method that does not stand among the statements of the body

- **Breaking: a body of one statement that defines a function which nothing
  in the statement reads is refused.** Without a method among its
  statements such a text was handed to `ReactiveKernels.@kernel` without a
  word, as a kernel whose value is that statement. This is how a method
  that was meant for a state went by:
  `@kernel counter(n, flag) = begin if flag; tick!() = ...; end end`. The
  refusal names the function and the place, and both ways out: the method
  among the statements of the body, for a method of a state; a call of the
  function in the statement, for a helper.
  - A statement that reads the name of its function stays a kernel of
    ReactiveKernels, as a helper that an arm of an `if` or a `let` defines
    and calls, also where the helper's name ends in `!`.
  - **What to change:** nothing in a text that was met. By Julia's parser no
    statement of a body under `@kernel` holds a method under an `if`, in a
    `let`, in a loop or behind a macro. No text of this package, of
    PreWarmupHMC or of ReactiveKernels has the form.
- **Words: a method under an `if`, in a `let`, in a loop or behind a macro
  is refused with the method and the place,** in a state and in a body of
  several statements, and the refusal says to write it among the statements
  of the body. These texts were refused before, in words that named no
  method: "expected a quantity name or tuple", "unsupported reactive method
  statement", "a `for` loop stands among the equations of a state", and, by
  reading its source, ReactiveKernels' "unsupported @kernel statement". One
  such text was not refused: a function behind `@node` in the last
  statement, which is the next point.
- **Breaking: a function behind `@node` in the last statement of a body of
  several statements is refused where nothing in that statement reads its
  name,** as in `@kernel k(n) = begin m = 2n; @node(tick!() = m + 1) end`.
  Up to 0.1.96 such a text was handed to `ReactiveKernels.@kernel`. By
  reading its source, ReactiveKernels takes it where the function is
  written in short form, as here: it lifts what stands behind `@node` out
  under a name of its own, a function's definition too, and gives that name
  as the kernel's value. So a method that was meant for a state went by
  here as well. It is refused in the words for a method, with `@node` as
  the place. A function in long form, `function tick!() ... end`, behind
  such a node was refused by ReactiveKernels, and only the words change.
  - **A helper that the node defines and calls goes to ReactiveKernels as
    before,** as in `@node(let; f(u) = 2u; f(m); end)`. This is the rule of
    a body of one statement, so the same node has one answer as the one
    statement of a body and as the last of several.
  - **A function behind a `@node(...)` that is another statement of such a
    body** was refused by ReactiveKernels, by reading its source, and only
    the words change. A `@node` inside an equation or a call is not asked.
  - **What to change:** nothing in a text that was met. No text of this
    package, of PreWarmupHMC or of ReactiveKernels has a statement that is
    `@node(...)`.
- **Breaking: a docstring before a method is allowed, and a body whose one
  statement is a documented method is a state.** A string in the line
  before a method makes the two one statement for Julia's parser. The
  method is now read without it, and its text is dropped: a method of a
  state is no name of a module, and nothing would show the text.
  - `@doc text method` is the same statement as an author writes it, and is
    read the same way whatever gives the text: a string, a string macro as
    `raw"..."`, or a name.
  - **What changes:** beside another method such a definition was refused,
    and is built. As the one statement of a body it was handed to
    `ReactiveKernels.@kernel` without a word, as a kernel whose value is
    that statement, and is a state now. No text of this package or of
    PreWarmupHMC has a docstring before a method.
  - `@doc` with a method and no text is a macro as any other, and the
    method is refused as one behind `@doc`.
  - **`@doc` before two definitions in one statement is refused,** as
    `@doc f() = 1 g() = 2`, in words that name both. Julia reads the first
    as the text of a docstring for the second, so it would be dropped
    without a word. The same holds for an assignment where the text stands.
    No text of this package or of PreWarmupHMC has a `@doc`.
- **Not looked for, as before:** a function on the right side of an
  equation, which is that equation's own; one in a cell of ReactiveKernels'
  `@plate`, `@scan` or `@recipe`, which ReactiveKernels reads itself; one
  behind `&&` or `||`, in a `try` or declared `local`; and one in a free
  update, a definition whose name ends in `!`, which is refused in older
  words.

### A warm-up takes a model's log density, with its data

- **`warmuphmc_method(; logdensity, ad_backend, prototype)` takes the model's
  log density in place of `value_and_gradient`:** a `KernelSpec` or a
  `PureKernel` of the position in the model's own coordinates, with one
  result. The method brings a chain's position into these coordinates where
  the prototype has centring cells, adds the log Jacobian, and has
  ReactiveKernels differentiate the whole: with `ad_backend` in Julia, with
  `jax.value_and_grad` in emitted JAX. Before, a caller wrote the chain's
  target and its gradient, or composed them from the model and the frame's
  map. `value_and_gradient` was a required keyword. Now the method asks for
  one of the two, with an `ArgumentError` for none and for both.
- **The answers of `warmuphmc_method` on the centring frame show the target
  that the caller gave:** `logdensity` with its `ad_backend` to a caller who
  passed a log density, and `value_and_gradient` to the other. The frame is
  checked before the target, so a call with neither keyword, or with both, is
  told of that in the same answer.
- **`warmuphmc_prototype(...; data)` gives a target the model's data,** a named
  tuple. The model is then `logdensity(position, data)`, and a
  `value_and_gradient` of either kind is called with
  `(position, control, data)`. The data are an input of the method, named in
  its new field `data`, and no part of what a chain carries. One method serves
  every dataset of the model: a chain's state takes the data of the prototype
  it is made from, without a copy, and a compiled round takes them as declared
  data (`prepare_julia(program, prototypes; data=method.data)`).
- **An emitted module takes the data once.** The module of
  `jax_source(method, carried)` for a method with data has `DATA` and
  `prepare_data`, as the module of a resolved program has, and
  `bind(data=module.prepare_data(data))` returns the module for these data.
  `prepare_data` computes on the host what depends on the data alone. A
  function of a module without its data raises. `jax_source(method)` refuses
  such a method, and so does `rkm_bundle`, which gives a fit's data to the
  bundle's model.
- **Data of another kind than the prototype's are refused by the name of
  their entry,** as in "`data.counts` holds Float64 values, and Int64 values
  in the data that the method was built with". The names, the types and the
  numbers of axes stay; lengths are free. In Julia `warmuphmc_state`,
  `quorum_state` and a compiled round refuse them, and in JAX `prepare_data`
  does, because NumPy would cast 1.5 to 1 without a word. All of them also
  refuse integers where the prototype has floating-point numbers, and say what
  converts them, as `Float64.(values)`.
  - `prepare_data` takes a number of another width, as `float32` for `float64`,
    if the module holds it. Without its 64-bit mode JAX has 32 bits for it, and
    an integer above 2147483647 is refused. A module of `float_type=Float32`
    has 32 bits for a floating-point number in either mode. What these round
    is taken: a number that is too small for them becomes zero, and one that
    is too large is refused. A dictionary's order says nothing there. In Julia
    the fields of a named tuple have the prototype's order.
  - Without the 64-bit mode `prepare_data` also refuses what it computed and
    JAX would hold as another integer or as infinite, such as a running sum of
    large counts.
  - `bind` refuses data that `prepare_data` did not return.
  - `jax_source(method, carried)` refuses data with a struct among its own
    fields, as a node of a tree is, because their entries have no end.
  - `prepare_julia(program, prototypes; data)` names the entry for every
    method, and says what the data of the method hold there. 0.1.96 names the
    input that holds the entry, as in "`table`: expected a data array with
    element type Int64 and 1 dimensions, got a value of type Vector{Float64}".
- **`QuorumMethod(...; data)` names the source quantities that stay the same
  for a run,** as a tuple or as one name. It refuses one that the method
  writes, and `quorum_state` refuses chains with different data.
- **`fixed_dense_method` takes `logdensity` and `ad_backend` in the same way,**
  and `fixed_dense_prototype` the model's `data`. `fixed_dense_state` gives a
  chain the data of the prototype, without a copy, and refuses data of another
  kind. `value_and_gradient` was a required keyword here, too. The method has no
  centring cells, so a chain moves in the model's own coordinates.
- The NUTS methods take no `logdensity`.
- `test/warmuphmc_log_density.jl` holds the chain to that of a black box with
  a gradient written by hand: on the interpreter, as compiled Julia and, where
  `RK_JAX_PYTHON` is set, in JAX, for datasets of two lengths, and in a fixed
  and a changing centring frame. The move into a new frame runs on the
  interpreter and in JAX.

### The JAX module of a method refuses data that a cast would change

- **Breaking: `prepare_data` of `jax_source(program; data)` refuses a value
  that would become another number,** with a `ValueError` that names the entry:
  "`table.counts` holds 1.5, which int64 does not hold". The data are cast to
  the types that the method reads, and nothing said where that changes them.
  Up to 0.1.96 a module went on with other data than it was given:
  - 1.5 in an array of integers became 1, also in an array of Python objects.
    NaN became the lowest integer. In an array of Booleans 2 and every text
    became `True`, and `None` became `False`;
  - 1.5 for an integer scalar became 1 where the scalar sets a size or a
    branch, and where the transition is handed it. Where `prepare_data`
    computes with it, and mostly in a record, it was read as 1.5. That is
    refused too, as in compiled Julia, because this package cannot tell the
    two apart;
  - an integer that the type does not hold, such as 2^63 for `Int64`, became
    another integer;
  - an integer of more than 32 bits that the transition is handed became
    another integer in JAX without its 64-bit mode, as a module of
    `float_type=Float32` usually runs;
  - 1e300 became infinite in a module of `float_type=Float32`, and in JAX
    without its 64-bit mode where the transition is handed it;
  - a Python named tuple with the method's fields in another order had its
    entries taken for one another.
- What to change: give an integer for an entry that is declared as one, or
  declare the entry as a floating-point number, in the kernel or in the inputs
  that the method is built with. For numbers out of the range of single
  precision build the module with `float_type=Float64`, or scale the data.
  Turn JAX's 64-bit mode on for large integers, and give a record as a
  dictionary.
- Every other call is taken as before: whole floating-point numbers for
  integers, integers for floating-point numbers, another width, a tuple in the
  order of the fields, and rows that can be read only once, such as a
  generator. A floating-point number is rounded to
  the method's type, as in Julia. One that is too small for that type becomes
  zero, as the tail of a table does in single precision, and one that is too
  large is refused.
- **Breaking: a dictionary with an entry that the method does not have is
  refused** with a `ValueError` that lists the method's fields, and so are one
  that lacks an entry and a tuple of another length. Up to 0.1.96
  `prepare_data` ignored an entry that it did not know. The refusal is that of
  ReactiveKernels since its 0.2.296. Give the entries of the method alone, as
  in `{name: table[name] for name in ("counts", "weights")}`.
- The text of every module with declared data has this check. A module without
  is unchanged.
- This check covers the methods of this package only. The casts are those of
  ReactiveKernels, whose own `prepare_data` still makes them: the module of a
  model reads 1.5 as the count 1.

### A kernel as a warm-up's target: the model's data, a pair under one name, and one value in place of two

- A kernel given as `value_and_gradient` reads the prototype's `data` as a
  third input, `(position, control, data)` (the entry "A warm-up takes a
  model's log density, with its data", above). Its names are its own, as in
  0.1.96: `have=(:q, :control)` and `have=(:control, :q)` both take the
  position first. Two or more of the chain's own names in another order are
  refused, as `have=(:control, :position)` is in 0.1.96.
- A kernel may return the two as one tuple under a name, as in
  `pair = (a, b)` and `return pair`. 0.1.96 refuses that as one result, and
  `fixed_dense_method` of 0.1.95 took it. Names and expressions
  (`return -dot(q, q) / 2, -q`) are taken as in 0.1.96. A list, `[a, b]`,
  is taken in Julia only. For JAX return a tuple: JAX has no array of a
  number and a vector.
- **A kernel that returns one number is refused when the method is built,** in
  words that say that its gradient is missing and what to return. So is one
  that returns one array of numbers. The build knows what a kernel returns from
  its text, which it does not run, or from a type that the text declares. Where
  neither says it, as for the value of a function, the first evaluation refuses
  the two. 0.1.96 takes a kernel whose text ends in an expression for one
  number, and its first evaluation fails. Of one array of numbers it takes the
  first two entries as the log density and the gradient.

### `bind` of a JAX module refuses a name that the module does not take

- **Breaking: `module.bind(name=...)` raises a `TypeError` for a name that
  the module does not ask for.** Every module that this package writes for a
  method or a program has `bind`, and up to 0.1.96 it left such a name out
  without a word. A target under a misspelt name, as in
  `bind(value_and_gradent=f)`, gave a module that still lacked its target,
  and only the first call of the target said so. A module with its target
  inside, as a warm-up has whose target is a kernel, took any function and
  sampled its own target. The error names what `bind` got and what the
  module takes: `bind() got 'value_and_gradent', which this module does not
  take. It takes 'data', 'value_and_gradient'`. For a module that calls
  nothing from outside it ends in `It takes nothing: what it calls is inside
  it`. `bind` asks before it builds anything.
- **New: `module.BINDINGS`,** a tuple of strings beside `TARGET_BINDING` and
  `DATA`: the names that the module's `bind` takes, sorted, and `()` for a
  module that calls nothing from outside. A caller that was refused for a
  name can ask the module which names it takes.
- **The names that a module takes** are those of the black boxes that its
  text calls, also of one that brings a JAX function of its own, which `bind`
  replaces, and `data` where the method has data. A black box that the method
  declares and that no program of the module calls is not among them.
- **What to change:** bind the names that the module calls. A caller that
  hands one set of functions to several modules gives each module its own,
  as in `module.bind(**{name: functions[name] for name in module.BINDINGS})`.
  `rkm_bundle` and `bind_nuts` bind a target under the name that the module
  says (`TARGET_BINDING`), as before.
- A module that an earlier version wrote keeps its `bind` until it is
  exported again, so `rkm_bundle` goes on refusing a `method.py` that does
  not ask for the bundle's model.
- Compiled Julia answers the same question since 0.1.96: `transition!`
  refuses a target where the workspace calls none.

### The warm-up and the states it holds: what a text of 0.1.96 meets

The four entries after this one are the warm-up's. This one names in one
place what 0.1.96 takes and this version refuses or answers differently,
each with what to write. No default of a keyword changes.

- **Breaking: a warm-up that adapts its centring names its backend.**
  `warmuphmc_method` on a prototype built with `centering=:adapt` is refused
  without `ad_backend`: "the prototype adapts its centring: name the backend
  that differentiates the frame's maps, as in `ad_backend=AutoEnzyme()`
  after `using DifferentiationInterface, Enzyme`". Write
  `warmuphmc_method(; value_and_gradient, prototype, centering=k,
  ad_backend=AutoEnzyme())`. A prototype with fixed controls builds as
  before. The two answers of `warmuphmc_method` that advise `centering=k`,
  for a keyword that the frame replaced and for a missing frame, name
  `ad_backend` too, and the `using` that it needs: in 0.1.96 they show a call
  that this version refuses.
- **The answer for a keyword that the frame replaced shows each prototype the
  call that builds for it.** In 0.1.96 every prototype is shown
  `centering=k`, which the method refuses for one with fixed controls. Now a
  prototype with fixed controls is shown `to_model=k.map`, and one without
  centring cells a call without a frame. A caller who passed `to_model` for a
  prototype that adapts is told that the frame takes its place, in this
  answer and in the one for a missing frame: in 0.1.96 the caller who added
  `centering=k` met "leave `to_model` out" next. The answer to `centering`
  for a prototype that does not adapt makes the same difference: one without
  centring cells is told that the method takes neither `centering` nor
  `to_model`, where 0.1.96 tells it `to_model=k.map`.
- **Breaking: `shifted_sums` takes `count`.** 0.1.96 names the state among
  the package's accumulators, and its manual shows an observer that holds it
  as `shifted_sums(sum_from, sum_total, sum_squares)`. That is refused where
  the state is held: "sums has no value for its input count; pass it, or
  give it a default". The words that follow say where the holder keeps such
  a value: in a field of its own, which is 0 where it starts the sums, one
  more with each value it adds, and given as `count=`. In an observer of
  NUTS:

  ```julia
  @kernel leaf_sums() = begin
      sums = shifted_sums(sum_from, sum_total, sum_squares; count=sum_count)
      observe_initial!(; z) = begin
          sum_count = 0
          sum_from = zero(z.position)
          sum_total = zero(z.position)
          sum_squares = zero(z.position)
          start!(sums, z.position)
      end
      observe_leaf!(; z) = begin
          add!(sums, z.position)
          sum_count += 1
      end
  end
  ```

  A state of a method gives a count that it keeps, as `count=n`. An input
  `sums_count` that the method carries instead would stay what it was at
  entry while the sums add values. The sums have two more names of their
  own, `mean` and `sd`, which their holder has as `sums_mean` and `sums_sd`
  and reads as `sums.mean` and `sums.sd`.
- **Breaking: a chain's state has seven fields fewer,** the pending row and
  the pending draw (`halo_pending`, `halo_pending_slot`, `halo_pending_q`,
  `halo_pending_g`, `draw_pending`, `draw_pending_slot`,
  `draw_pending_column`). Build a chain's state from this version's
  prototype or state specification. The values of a chain that 0.1.96 saved
  are refused with the seven among them: `MethodState` says "unknown input
  halo_pending", and `initialize` of an emitted module, which also takes the
  values of a specification, "requires exactly the carried quantities". A
  prototype of 0.1.96 is taken: `warmuphmc_method` keeps the seven as fields
  that nothing reads or writes, and `warmuphmc_state` leaves out those that
  its method does not have.
- **Breaking: two updates of the warm-up's text are gone,** `store!` of
  `leaf_recorder` and `store_draw!` of the chain, which stored the pending
  row and the pending draw after every evaluation. `leaf_recorder` is not
  exported and no page of the manual shows it. A text that imports and holds
  it calls no `store!` (the call is refused: "has no update `store!`"),
  carries no `pending`, `pending_slot`, `pending_q` and `pending_g` for it,
  and names the arrays that it gives as `rows` in `stored_outside` where its
  method is built. Without that the rows are still right, and a batch under
  JAX `vmap` selects the whole ring where the recorder keeps a row.
- **Breaking: one count of evaluations for a batch.** A quorum of
  `warmuphmc_method` refuses chains that were built with different
  `segment_evaluations`: "the chains of a batch must hold the same
  segment_evaluations". Build the chains of a batch from one prototype.
- **Breaking: an input of a state whose name ends in `!` is an update.** A
  state that took a value under such a name is given an update there now
  (the entry "Authoring: an update among a state's inputs", below). A value
  given for it is refused ("is an update; give it one by its name"), a state
  that is compiled alone asks `bindings` for the update, and a default other
  than `nothing` is refused where the state is defined. Give the value a
  name without `!`. No state of the package or of its tests has such an
  input, and none of PreWarmupHMC.
- **Breaking: an input and an update of a state have two names.** A state
  with an input `rate` and an update `rate(v)` is refused where it is
  defined: "`rate` is an input of `...` and one of its updates; give one of
  the two another name". 0.1.96 took it, with the value where the name was
  read and the update where it was called. Handed on to another update, the
  name was the update in a state compiled alone and the value in a state
  that another holds. And an input whose name ends in `!` is an update now,
  so a call of such a name would have two answers. Rename the input or the
  update. No state of the package or of its tests has an input and an update
  of one name, and none of PreWarmupHMC.
- **Not refused, and the draws differ: a warm-up that changes its
  centring.** The retained gradients come into the new frame by
  differentiation and no longer by an evaluation of the target at every
  row. They agree within rounding, so the distribution of outcomes is the
  same, and the draws for a given key are not those of 0.1.96. That holds
  for a target that is the model's log density through the frame's map with
  the map's log Jacobian added. A `value_and_gradient` of the caller's own
  that is another function of the position and the controls gets moved
  gradients that are not its own, and nothing says so (the entry "a change
  of centring moves the retained rows by differentiation", below).
- **Not refused, and the emitted text differs: a JAX module of the
  warm-up.** It gives a batch one count of evaluations and stores a row and
  a draw after their branches. Its numbers are the same. A module that
  0.1.96 exported runs as it did until it is exported again.
- **Names that the warm-up's text has now,** and that an extension can
  therefore not keep a field or take an input under: `draw_slot`, and the
  mean and the spread of each of the sums that the chain and its recorder
  hold (`halo_q_mean`, `halo_q_sd`, `halo_g_mean`, `halo_g_sd`,
  `moved_q_mean`, `moved_q_sd`, `moved_g_mean`, `moved_g_sd`). The build
  names the one it meets. The seven fields above are free.

### The warm-up: a change of centring moves the retained rows by differentiation

- **Breaking:** `warmuphmc_method` takes `ad_backend` when the prototype
  adapts its centring, and does not build such a warm-up without it. It is the
  DifferentiationInterface backend that differentiates the centring frame's two
  maps, as in `ad_backend=AutoEnzyme()` after `using DifferentiationInterface,
  Enzyme`. To change: add the keyword where `centering=k` is passed. The
  backend's package must be loaded when the method is built, also where only
  JAX is emitted. With fixed controls only `logdensity` reads `ad_backend`.
  What is given for it is a backend wherever it is given: a name or a module,
  as `ad_backend=:enzyme` or `ad_backend=Enzyme`, is refused by
  `warmuphmc_method` and by `fixed_dense_method` with what was given.
- When a chain changes its centring controls, each retained halo row's
  gradient is taken into the new frame through the derivative of the frame's
  two maps, as WarmupHMC does, and no longer by an evaluation of the target.
  At the chain's current point the target is evaluated once for a rejected
  change. For an accepted one it is evaluated twice in the compiled Julia step
  and in the emitted JAX `between`, and once in the interpreter (corrected in
  0.1.98). Before, the target was evaluated at every moved row
  as well: up to 1,000 times per change with the default `recording_target`,
  and up to 2,000 times per group of walks in the whole-chain comparisons of
  level walks. Those evaluations were not counted in `evaluations`. The moved
  gradients agree with the re-evaluated ones within rounding, so a warm-up
  that changes its centring has the same distribution of outcomes and not the
  same draws as in 0.1.96. They agree where the target is the model's log
  density at the first result of `k.map(position, control)` plus the log
  Jacobian that `k.map` returns second. A target given as `logdensity` is
  built so, and a `value_and_gradient` of the caller's own has to be that
  function of the position and the controls: nothing checks it, and 0.1.96,
  which evaluated the target at every moved row, did not need it. Emitted
  JAX differentiates the maps with
  `jax.value_and_grad`; an exported module has the new transport after a new
  export.

### The warm-up's text: a row and a draw are stored where the rule says, and the diagonal scale rule is written once

- **Breaking:** the state of a chain of `warmuphmc_method` loses seven
  fields: `halo_pending`, `halo_pending_slot`, `halo_pending_q`,
  `halo_pending_g`, `draw_pending`, `draw_pending_slot` and
  `draw_pending_column`. `warmuphmc_prototype`, `warmuphmc_carried` and
  `warmuphmc_state_spec` no longer name them. To change: build a chain's
  state from this version's prototype or state specification, and do not hand
  a state that an earlier version built or saved to a method of this version.
  The warm-up's draws and counts do not change.
- `compile_state_transition` takes `stored_outside=(:rows,)`. It names arrays
  that an update writes one entry at a time inside a branch, as in
  `if picked; rows[slot] = point; end`. Under JAX `vmap` a branch selects
  each array it writes whole, for every chain. For a named array the branch
  notes the index and the entry, and one store follows the outermost branch,
  so the branch selects an index and an entry. The array must hold at least
  one entry. A branch in which a path writes the array twice, reads it after
  the write, writes it in a loop or assigns it as a whole is refused, with
  the write named. So is a write whose index is no `Int`, or whose entry has
  another type or size than the one it replaces: a store in its branch
  converts what it is given, and the store after the branch takes the index
  and the entry as the branch noted them. Without the keyword no method
  changes.
- The text of `warmuphmc_method` writes a row of the halo where a leaf is
  kept and a draw where a transition retains one, and names the ring and the
  draws in `stored_outside`. Before, it kept a pending row and a pending draw
  in the seven fields above and stored both by hand after every evaluation.
- `diagonal_scale(position_sd, gradient_sd, previous)` is the scale rule of a
  diagonal metric, `sqrt(sd(position) / sd(gradient))` coordinate by
  coordinate, as a rule that a state holds: `fit = diagonal_scale(q.sd, g.sd,
  scales)`, with `using ReactiveKernelMethods: diagonal_scale`. `fit.scale` is
  the new scale and `fit.skipped` says which coordinates the window did not
  determine: fewer than two points, a spread that is zero or not finite, or an
  estimate that is not a finite positive number. A skipped coordinate keeps
  `previous`. The rule gives no zero and no NaN and raises nothing.
  `position_scale(position_sd, previous)` is the same from positions alone.
- **Breaking:** `shifted_sums` takes `count`, the number of values its sums
  hold, and gives `q.sd` and `q.mean`, the corrected standard deviation and
  the mean of each coordinate. `sd` is NaN below two values. To change: a
  state that holds the sums says how many values they hold, as in
  `q = shifted_sums(; count=n)`. Without it the state is refused ("has no
  value for its input count"). An observer that holds the sums as the
  manual of 0.1.96 shows them is refused so too; the first entry of the
  warm-up above ("what a text of 0.1.96 meets") says what it writes.
- The restart test and the refit of `warmuphmc_method` use the same rule.
  Their results do not change.

### The warm-up's JAX round: one count of evaluations for a batch, and a benchmark arm for the round a fit runs

- **Breaking:** a quorum of `warmuphmc_method` refuses a batch whose chains
  were built with different `segment_evaluations`. `quorum_state` and `run!`
  throw an `ArgumentError`, and `begin_quorum` and `run_quorum` of an emitted
  JAX module raise "the chains of a batch must hold the same
  segment_evaluations". Before, each chain ran its own count. To change: build
  the chains of a batch from one prototype, and run chains with another count
  as a batch of their own. One chain's `run` and the fit drivers (`run_fits`)
  are unchanged: the drivers already passed one count.
- `QuorumMethod` takes `common`: the names of source quantities that every
  chain of a batch holds with the same value, as a tuple or as one name. `warmuphmc_method` names
  `segment_evaluations`. A method that names none is built, run and emitted
  as before, and its emitted text is the same text.
- No text of a method writes a quantity that the method names in `common`,
  because the chains are asked once, where a quorum begins, whether they
  agree. A method whose round, step between rounds or synchronization writes
  one is refused where it is made, by that text: "the round writes clock, and
  a common quantity is one that no text of the method writes". A quantity
  named in `data` is refused the same way, as in "the step between rounds
  writes rows, and data stays the same for a whole run".
- `fixed_dense_method` names no common quantity. The emitted rounds of its
  module keep a count for each chain, as they did, and a batch of its chains
  that were built with different `segment_evaluations` is not refused.
- The emitted `round_quorum`, `advance_quorum` and `run_quorum` read each
  common quantity from the first chain and give it to every chain as one
  value. The warm-up's evaluation loop then has one test for the batch. With
  a count per chain, `jax.vmap` selected every value that loop carries, about
  100 of them and the halo among them, at every evaluation, by whether the
  chain still ran. The results are the same numbers. On a standard normal
  target with 512 chains a round takes 6.1 to 6.5 s where it took 7.7 to
  11.5 s (CPU, 100 dimensions, five calls of each in turn on a loaded host),
  and 0.16 s where it took 0.18 s (RTX 5060 Ti, 20 dimensions). The compile
  time does not change. An exported module runs a count per chain until it is
  exported again.
- `benchmark/nuts`: `emit_jax.jl` also writes `warmup_checkify.py`, the
  warm-up with `runtime_checks = :checkify`, and `warmup_round_jax.py --arm
  rkm-lanes` times the round as a fit pays for it: the chain's `run` of that
  module, mapped and compiled as `python/rkm_lanes.py` does. The arm `rkm`
  times `round_quorum` of the default-mode module, which no fit driver runs.
  On the GPU the fit's round compiles in 6.3 s and takes 0.07 s, where
  `round_quorum` compiles in 15 s and takes 0.19 s, and BlackJAX's window
  adaptation compiles in 2.3 s (one run of each, 512 chains, 20 dimensions).
  The difference between the two RKM arms is the runtime checks of a
  default-mode module in a batch, which is ReactiveKernels' text.
  ReactiveKernels 0.2.284 changes that text; the times here are of modules
  emitted by 0.2.267. `warmup_round_variants.py` compares the two texts in
  either direction (`checkbarrier`, `checkfused`).
  `warmup_round_jax.py` gave the judge three thresholds where the judge reads
  six, and its second call of the RKM arm did nothing; both are corrected.
  Five scripts beside it say where the round's trace and compile time is
  (`warmup_round_branches.py`, `warmup_round_parts.py`,
  `warmup_round_variants.py`, `warmup_round_table.py`, `hlo_kernels.py`).

### A chain whose step size nothing adapts samples with one that passed its search

- **Breaking: with a `stepsize_adaptation_limit` of 0 or 1, `warmuphmc_method`
  gives other draws.** Neither limit adapts a step size. Up to 0.1.96 such a
  chain sampled at a step size of 1, with 1 from its second transition on and
  with 0 from its first restart on, which the entry of 0.1.96 names as a
  fault. It now samples with a step size that passed the test of its search:
  the search's result where it halved, and half of it where it doubled, since
  a doubling search ends at the first step size to fail. This is WarmupHMC's
  rule from 0.3.61. Nothing is to change in a call.
- **A limit of 2 or more runs as before.** Every changed line takes its former
  value there.
- **Such a chain searches again after each restart,** at the point where it is
  and under the metric of the restart. The search runs at the start of the
  chain's next round. Until then the chain evaluates nothing, and its `phase`
  is 2 (`"initializing"`), which only a new chain had: a caller that read
  `phase == 2` as a chain without a transition reads `transitions == 0`.
- **What a result says at these limits.** `initial_step`, the runner's
  `initial_step_size`, is the step size that the latest search gave. The
  trials of a search are no evaluations of the chain's count, after a restart
  as for a new chain. A search that does not cross the threshold after the
  initial trial and `max_search_iterations` further trials ends the chain as
  `"exhausted"`.
- **The random numbers at these limits.** Each search draws one momentum under
  a number of its own, between those of the transitions: a transition or a
  search takes the number `transitions + restarts`. So a chain draws other
  numbers than in 0.1.96 from its first restart on. The tapes of
  `warmuphmc_randomness(:replay)` need a row for every search:
  `warmuphmc_replay_tapes` takes the number of transitions plus the number of
  restarts.
- **The step sizes that the judgment of collapsed step sizes compares** are
  those of the chain's last two window ends, as before. The step size of a
  window end with a restart is the one of the search after it, as WarmupHMC
  publishes it, so at these limits the two move up when that search has run.
  In the judgment between the round of the restart and the round of the search
  the chain shows the two of before. A chain that is left out there does not
  search and stays at `phase` 2.
- **The point at a chain's start comes once at these limits too.** The warm-up
  calls `observe_chain_start!` after the chain's first search, and not after
  the search that follows a restart: there `restarts` is above zero.
- Differences from WarmupHMC: its restart searches before the window's end is
  reported, and here the search waits for the next round. WarmupHMC also
  divides the step size of such a search by two for each halving that its
  health gates recorded, and this package has no such halvings.
- `test/warmuphmc_inputs.jl` holds, for both limits and for a search that
  doubles and one that halves, that the step size after each of three
  restarts passes the test of one leapfrog step and that twice it fails,
  what the chain shows of its last two window ends before and after each
  search, and that an observer at the chain's start is called once, with the
  position that the chain started from.

### Authoring: an update among a state's inputs, a record of names, and what a holder gets of a state it holds

- A state can take an update among its inputs. An input whose name ends in
  `!` is an update that the state's holder gives where it holds the state, as
  in `path = walk(x; observe! = see!)`. The held state calls it by the
  input's name, `observe!(leaf)`, and it runs on the holder's fields. A held
  state that hands itself whole, `observe!(__self__)`, is that state in the
  update's text: `whole.n` there is the held state's `n`, as a holder that
  hands itself to a state it holds is the holder there (0.1.96, "A state that
  another state holds"). The
  holder gives one of its own updates, an update it was given itself, or a
  free update. With `observe! = nothing` in the state's inputs a state that is
  given none calls nothing; without that default the update is required. A
  holder gives none by leaving the input out: `observe! = nothing` where the
  state is held is refused, and the refusal says so. A call that takes a value
  from an update has none to take there, and is refused in words that say
  where to give one: "the state was given no update `measure!` here, so the
  call returns no value; bind one where the state is compiled, as in
  `bindings=(; measure! = ...)`", and for a state that another state holds,
  "give it one where the state is held".
  Write `observe! = see!` with spaces: Julia reads `observe!=see!` as a
  comparison, and that spelling is refused with the way to write it. A state
  that is compiled alone takes the update from `bindings`. The samplers of
  the package do not call an observer this way: NUTS and the warm-up call
  the states that a builder adds at their points, `observe_initial!` and
  `observe_leaf!` (0.1.95, "Another package adds code to a sampler"), and
  no state of the package takes an update among its inputs.
- In a state's equations `leaf = (; position = z.position, error)` puts
  quantities under one name. `leaf.error` reads one of them, and an update
  that is handed `leaf` reads the fields it needs. Nothing is copied. Each
  entry is a name; an expression needs a name of its own first. Such a record
  is a way to read the quantities and no value of the state: a transition
  returns the quantities, and `outputs` cannot name the record.
  0.1.96 refuses such an equation where the kernel's definition is read ("a
  state cannot declare a named tuple as an equation"; its entry "An update
  can write a named tuple in the argument of a call" names
  `ends = (; low, high)`). It is built now, with the `;` and without it. An
  entry that is no name is refused there: "the record `ends` in a state's
  equations names quantities, as in `(; position = z.position, error)`; give
  `high + 1.0` a name of its own first".
  A named tuple that is given to something other than one name is refused
  as before, in new words: for `ends.both = (; low, high)`, "among a state's
  equations a named tuple of names is given to one name, as in
  `ends = (; low, high)`, and not to `ends.both`".
- **Breaking: such a name takes no other value in an update, and neither does a
  field of it.** After `ends = (; low, high)` the line
  `ends = (; low=2.0, high=20.0)` gives the name a new named tuple in Julia,
  and `low` and `high` stay as they are. Here it would write them, so it is
  refused when the method is built: "`go!` gives `ends` another value. An
  equation of the state makes `ends` a name for reading `low` and `high`, and
  the line would write `low` and `high`, which Julia leaves alone".
  - Refused are `ends = other`, `ends = merge(ends, (; high=2.0))`,
    `copy!(ends, other)`, `ends .= other` and `ends.high = 2.0`, also under a
    condition, through an update that is told `ends`, through a second name
    `again = ends`, and in a state that another one holds, at any depth. So is
    `ends = rows[1]`, an entry of an array that the update made, also where
    nothing was written to it.
  - **What to change:** to write the quantities, assign them by their own
    names, `high = 2.0`. For another named tuple take a new name,
    `mine = (; ends..., high=2.0)`.
  - Built is every read, a write to a name of the update's own that starts as
    this one, `mine = ends` and `mine.high = 2.0`, and a write into an array
    that the name reads, `parts.v[1] = 9.0` and `parts.v .= 2 .* v` with
    `parts = (; v, high)`. That writes `v`, as in Julia. An input whose fields
    the name reads, `again = (; low=r.low, high=r.high)`, takes `r.high = 2.0`.
  - A state with such a name can be copied, or kept in an array, and taken
    back: `states[1] = inner`, `states[1].high = 2.0`, `inner = states[1]`.
    The name in the copy reads the copy's own `high`, so `inner.ends.high` is
    2.0 after that. The copy's name is for reading too, and
    `saved.ends.high = 2.0` is refused as above. A plain named tuple that has
    a value for `high` and another for `ends.high` is no such state, and an
    array of these states does not take it. A named tuple does take the state,
    as `t = (; part=inner)`, and it is a copy with one `high` there too.
  - Not copied, and not kept in an array, is a state whose two inputs were
    given one quantity, as `inner = two(low, low)`, where such a name in the
    state reads it. The copy would have a value for each input, and nothing
    says which one the name reads. The refusal names the inputs and the way
    out: `mine = (; low=inner.low, high=inner.high)`, a copy of the values. A
    name for reading in the holder of `inner` changes nothing there.
  - A copy of such a name is of values, one for each field, also where the name
    holds another one: with `both = (; low, inner=ends)`, `mine = both` and
    `mine.low = 5.0`, `mine.inner.low` stays as it was, as in Julia.
  - No text that 0.1.96 built is lost: it refuses the equation. The package's
    own source has no such equation.
  - **Tested:** each refused form with its words, at three
    depths of held states, and each form that is built, on the interpreter and
    as compiled Julia, with Julia's values.
- A state reads a record that an update of a state it holds has made, and a
  transition returns a record of a held state. When an update of the held
  state assigns `right = (; x, v)`, its holder reads `path.right.x` after
  that update, and `outputs=(:path_right,)` returns the record as one named
  tuple. 0.1.96 reads a record that the equations of the held state make,
  and says of one that only an update makes that it "is not reached so" ("A
  state that another state holds"): there the read named a quantity that did
  not exist ("cannot infer sampler layout for path_right"), and the output
  was unknown. A copy of the whole state after such an update, as in
  `snap = path`, has the record with the rest. By reading its source, 0.1.96
  left a record that an update makes with `(; ...)` out of every copy between
  two held states when no `hints` gave its fields, also where both had it. So
  `copy!(path, saved)` did not take `right` back, and an update of `path` that
  read it went on with the value to be replaced, without a word. **Make such
  results again.** Where the state gave itself
  whole to a state that it holds, the holder of `snap.inner` is `snap`, as it
  is in 0.1.96 for a state that has made no such record.
- A held state carries a named tuple that its updates write. Where
  `stats = moments(; x)` holds a state with the input `a` and `a` is not
  given, the entry `stats_a=(; n, mu, var)` is that named tuple, the held
  state's updates assign it, and `outputs=(:stats_a,)` returns it. 0.1.95
  refused this ("cannot assign a record to the input stats_a here"), while a
  state compiled alone could carry one. 0.1.96 names as built the whole
  value for a named tuple that a held state was given, and returns a named
  tuple that the holder gives, as in `stats = moments(; x, a=summary)`, as
  the held state left it ("A named tuple or a random stream that a method
  writes comes back as written"). The carried one is tested here. It is one
  value where the state is held, as one that the holder has as one value. An
  update that is told it whole there keeps the value of the call, as in
  0.1.96. Where the state is compiled alone, the method holds it by its
  fields, and a change shows under both names.
- A bank of a held state is part of the storage of its holder's transition.
  Before, a held state that reads an entry of its bank on a path that has not
  written it was refused ("local ... is read before assignment"), while the
  same state compiled alone was not.
- `flags = .!flags` and `done = !done` are negations in an update. Before,
  `.!flags` was refused with "no update `.!` is defined here", because a call
  whose name ends in `!` was read as a call of an update.

### A held state that is handed on runs its own update

- **The texts that 0.1.96 refuses for two states of one record are built.**
  0.1.96 refuses the call of an update on a held state that was handed on
  where two held states were given the same values under the same input
  names and keep nothing of their own: "the build cannot tell which of these
  it is" (0.1.96, "A state that another state holds"). In the text of that
  entry, with `up = adds(t)`, `twice = doubles(t)` and
  `run_it!(p) = begin step!(p) end`, the call `run_it!(twice)` runs `step!`
  of `twice` now, and `run_it!(up)` runs `step!` of `up`. A text that was
  changed as that entry says is built as it is. One call on such a state is
  refused that 0.1.96 built: one with a step or a draw in a later argument, as
  in `step!(twice, free!())` ("A name beside a later step is read where Julia
  reads it").
- **A call hands a state on as itself where its text names the state.** The
  name is one under which the text's own state holds it, `run_it!(twice)`;
  an argument that was handed the state, `run_it!(p)` in an update that took
  `p`; or the names with dots through the states that hold one another,
  `step!(runner.mine)`, and `step!(m.twice)` in a free update that was
  handed the state whole. The build keeps the state beside the argument that
  takes it, and the call of an update on that argument is that state's.
  Built with it, where the tests of 0.1.96 hold a refusal for two such
  states:
  - the state handed to an update of the text that holds it, and to an
    update of another held state, `run_given!(runner, up)`;
  - the state named with a dot, `step!(runner.mine)`;
  - the call where only one of the two states has the update;
  - the call in the default of an argument,
    `run_first!(p; y=step_and_tell!(p))`.

  Built too, where 0.1.96 refuses by reading its source, with no run of it
  on record: the state handed on under a keyword, `run_named!(; p=twice)`,
  and through two updates.

  A compiled method is as before: the state is known where the method is
  built, and nothing is added to what runs.
- **Breaking, for one form: the update of the state that was handed comes
  first in the text of another held state too.** Where a state is handed on
  within the text that holds it, a call `step!(p)` runs the state's own
  `step!` and looks for another `step!` only if the state has none. That was
  so before. What 0.1.96 does elsewhere is said here by reading its source,
  and no run of it is on record for these texts. There the call knows the
  state by its record: it looks among the states that the text's own state
  holds for one with the record that the argument has. A state that was
  handed to an update of another held state is none of those, and neither is
  a state that is named with a dot and handed on, `run_it!(runner.mine)`.
  Where none of them has the same record, 0.1.96 takes `step!` for an update
  of the text's own state, for a routine that was passed as an argument or
  is given in `bindings`, or for a free update, with the values of the state
  as an argument. Now the state's own `step!` runs there too. A text has
  another value by this only where both have an update of the name:

  ```julia
  @kernel steps_its_own(t) = begin
      step!(p) = begin
          t += 100p.t
      end
      run_given!(p) = begin
          step!(p)            # `step!` of the state that `p` was handed
      end
  end
  @kernel holder(t) = begin
      up = adds(t)
      other = steps_its_own(t)
      go!() = begin
          run_given!(other, up)
      end
  end
  ```

  No text of this package or of PreWarmupHMC has the form. Julia's parser
  finds 29 calls of an update on an argument under a name that is found both
  ways. Ten of them stand in the tests of a state that is handed on, those
  of 0.1.96 and of this section. Of the other 19, 9 stand outside the tests.
  By reading, 18 of the 19 are handed no held state: they are handed the
  phase point, a number, a generator, a named tuple, the state that a free
  update is compiled over, or the text's own state. One is handed a held state,
  `draw!(readers; ...)` in the free update `draw_readers!` of
  `src/svi_fields.jl`. The second `draw!` that the parser found for it is a
  free update in a test file, which the text in `src` does not reach, so
  that call does not have the form either. Where the update of the other
  state is meant, give it a name that the state which is handed on does not
  have. A call that 0.1.96 refuses there with "no update `step!` is defined
  here" is built.

  The same holds in a third place, the text of an extension. A listener at a
  point, a routine that a layer puts in place of another and a routine that
  a builder binds in place of one take their arguments as every update does.
  Where the method passes a state that it holds at a point, as in
  `after_walk!(; walker=up)`, or calls a routine that it opens with one, a
  call of an update on that argument runs the update of the state that was
  handed. By reading its source, 0.1.96 looks for a state with the
  argument's record among the states that the texts at the top of the method
  hold, those of the method and of its extensions alike:
  - a state held there whose record no other state has is found in 0.1.96
    too, and nothing changes for it;
  - where a second state that the method holds anywhere has the same
    record, at the top, as one that an extension holds itself, or inside
    another state, and one of the two has the update, 0.1.96 refuses the
    call, "the build cannot tell which of these it is", and now the state
    that was handed runs its update;
  - a state that is named with a dot where it is passed,
    `after_walk!(; walker=keeper.inner)`, is none of those. Where one of
    them has the same record, 0.1.96 finds that one, and the case before
    this one holds. Where none has, 0.1.96 takes the update for a routine of
    the extension's module that has the name, with the values of the state
    as its argument, and refuses the text where there is none. Now the
    state's own update runs. This is the breaking form there: a routine of
    the module with the name of the state's update.

  What an extension may write is as before: at a point its own fields, and
  in a routine that it replaces also what that routine writes. An update of
  the method's state that writes a value of the method is refused there as
  before, "writes `...`, which is not its own". No text outside
  the tests has this form either. By reading, the calls there under the name of
  a point or of an open routine pass the phase point, numbers and arrays, and
  no held state. The two listeners there, `observe_initial!` and
  `observe_leaf!` of the warm-up, call updates on a state that their own state
  holds by name. PreWarmupHMC has no listener and no layer.
- **Breaking, for one form: two states that one text gave the same field to
  write are refused wherever the two updates are called.** The text of an
  extension does not give two states that it holds the same field to write:
  where an update of each writes it, the call of the second is refused,
  "gives `...` to two states that it holds", with the names of the two. The
  same for the text of a state that is held in place of another, and of a
  state that one of these holds. A state that is handed on writes in the
  text that took it what it writes where it is held, so the refusal is the
  same there:

  ```julia
  @kernel hands_on() = begin
      add_to!(p, x) = begin
          add!(p, x)          # `add!` of the state that `p` was handed
      end
  end
  @kernel counts_twice() = begin
      counts = sign_counts(above, below)
      again = sign_counts(above, below)
      third = hands_on()
      observe_initial!(; z) = begin
          above = zero(z.position)
          below = zero(z.position)
      end
      observe_leaf!(; z) = begin
          add!(counts, z.position)
          add_to!(third, again, z.position)
      end
  end
  ```

  This is refused as `add!(again, z.position)` in the observer's own text
  is, in the same words, and the refusal names `counts` and `again`: every
  leaf would be counted twice. What to change is what the refusal says: hold
  one state and call its update twice, or give each state a value of its own
  to keep. One state whose update is called by its name and again where the
  state was handed on is built: it is one state, and its update runs twice.

  The breaking form is the call of an update on a state that is named with a
  dot, `add!(held.again)`, in a text of the method itself, where `held` is a
  state that is held in place of another and gave `again` and a second state
  that it holds the same field, and where an update of that second state
  which writes the field is called as well. By reading its source, with no
  run of it on record, 0.1.96 builds the text: it knows the state by its
  record at the call with the dot, and asks what the record holds and not
  what a second state was given. Now the text is refused in the words above,
  at the second of the two calls. With the call with the dot alone it is
  built as it was. No text has the form. Outside the tests Julia's parser
  finds one call of an update on a name with a dot, in this package or in
  PreWarmupHMC: `refresh_momentum!!(state.init; rng)` in
  `docs/examples/archived_nuts_kernel.jl`, a NUTS text that was written for
  the archived compiler, which the page on HMC shows a part of and which
  nothing builds. It is a free update on a phase point that the state was
  given, and no state that another holds. The tests have no such call on a
  state that is held so.
  Through what the package exports, a state comes to be held in place of
  another by the warm-up's `step_size_rule` alone, in a text of the package:
  the `bindings` of a compiled transition take no state. `kernel_method`,
  which is not exported and which no page names, takes one.
- **Still refused, in the words of 0.1.96: values of a held state that reach
  a call with no name of a state.** A state that is given another state as an
  input where it is held, and hands that input on:

  ```julia
  @kernel hands_its_input(t, other) = begin
      mine = doubles(t)
      run_it!(p) = begin
          step!(p)
      end
      hand_on!() = begin
          run_it!(other)      # `other` is an input here, no name of a state
      end
  end
  @kernel gives_a_state(t) = begin
      up = adds(t)
      taker = hands_its_input(t, up)
      go!() = begin
          hand_on!(taker)
      end
  end
  ```

  In the text of `hands_its_input` the name `other` stands for the values
  that the input was given, and by those `up` is the same as `mine`. The
  build refuses `step!(p)` and names both states, as 0.1.96 does by reading
  its source. Where one state alone has the values, the call is built as
  before. What to change is what 0.1.96 says: call the update in the text
  that holds the state, by its name there, or give one of the two
  definitions another input name or a field of its own.

### The size of an observer's field in a NUTS state

- **A NUTS state gives a field the size of the array that it is given.** An
  observer's field that starts as `zero(edges)`, with `edges` an array of
  `inputs`, has as many entries as the `edges` of the state, on every target.
  The state refused it before, or took a number of the example for a size of
  its own. So a NUTS method can hold `welford`, whose matrix has the shape of
  its input `eye`.
  - **Breaking:** an axis with one entry in the example stays one entry, since
    Julia repeats such an axis beside any other, and a state that gives more
    entries there is refused by the field's name. A name that a helper of the
    observer has to itself keeps a size as a field does, and is told with the
    helper's, as "`gap` of `sum_gaps!`". Before, the interpreter ran such a
    state with right numbers and compiled Julia stopped. Build the method
    with `axes=(; edges=(:own,))`, or with an example of more entries.
    By a search of `inputs=` in the tests of 0.1.96, no call of the three
    builders there gave an array with one entry on an axis for an example,
    and PreWarmupHMC 0.1.76 gives them no `inputs`.
- **A fixed number of entries is that number in every state,** as the 10 of
  `Vector{typeof(x)}(undef, 10)`, which was refused.
- **Breaking: 5 entries are no longer the dimension, nor 7 the depth.** A
  method with an extension was built at one example, of 5 coordinates and a
  depth of 7, and its state read a field of 5 entries as one of the position's
  size, 128 as the states of the longest trajectory and, on a segment, 3 as
  the transitions. Its shapes are worked out at two examples now, and each
  axis is read by both numbers.
  - A fixed length of 5 stays 5. Where the field was meant to follow the
    position, start it from the position, as `zero(z.position)`.
  - A field from an added array of 5 has the size of the array that the state
    is given. Give the state an array of the size that the field should have.
  - A text that fits the first example alone is refused when the method is
    built. That is every text which compares an axis of an added array of 5
    with the position: entry by entry, as `weights .* z.position`, in a sum of
    arrays, in a matrix times the position, in `dot` and in a solve. The same
    holds for 7 and the depth. Say what the axis follows, as
    `axes=(; weights=(:dimension,))`; the refusal shows the equation and this
    way out.
  - By Julia's parser, two Julia files of this repository call
    `reactive_nuts_method`, `nuts_advance_method` or `nuts_segment_method`
    with `inputs=`, `test/extensions.jl` and `test/resolver_methods.jl`.
    PreWarmupHMC 0.1.76 calls them at 3 places, none with a text of an
    extension.
- **Two added arrays with one number of entries in the example count as one
  size.** Where a field has that size and the values given later do not agree,
  the state and the entries refuse them by name, and show the `axes` that gives
  each array a size of its own.
- **A text that ties sizes other than by one number keeps the sizes of the
  examples,** as `vec(table) .+ offsets` does for a table of 2 by 3 and 6
  offsets. The method is built at the caller's sizes for every added array
  that `axes` does not name, also for one that this text does not read. A
  number that the text makes of them is right for every size that fits. A
  field keeps the size of the examples, and a state that gives another is
  refused by the field's name. The way out is examples of the sizes that the
  states have. For an array that no text combines with another,
  `axes=(; edges=(:own,))` gives its fields the array's size, unless a text
  ties an axis of that word (below).
- **New: `axes` says what an axis of an added array follows.** The three
  builders take it beside `inputs`, by name and with one word for each axis,
  as in `axes=(; table=(:own, :dimension))`. An array that it does not name
  is read by the numbers of its example, as above.
  - `:dimension` and `:max_depth`: the axis has the length of the position or
    the depth limit in every state, whatever its example has there. A value
    with another number is refused by name, by the state and by the entries.
  - `:own`: the axis has the size of the value that a state is given, also
    where its example has one entry, unless a text ties an axis of that word
    (next point).
  - A text that combines an `:own` axis with another ties the two, as
    `observed .- table * z.position` does for `table` given as
    `(:own, :dimension)`: they have to agree in the examples and in every
    state. Such a method is built by the numbers of the examples on every
    `:own` axis, so two of them with one number there are one size, also
    where no text combines them, and one with one entry there is one entry
    in every state. Where a field has that size and a state gives them
    different sizes, the refusal names the arrays and says the way out: an
    example in which the axis has another number of entries.
  - A word that `axes` does not know, a name that `inputs` does not have and
    a tuple of another length than the array has axes are refused where the
    method is built.
- The build of a method with an extension takes a little longer, since it
  works out every shape a second time. A method without one does not.

### A chain carries every field of an observer, also one that is only noted

- **`warmuphmc_carried` lists every field of the caller's texts** that is a
  real number or an array of them: the fields of an observer and of a layer,
  those of a state that one of them holds, and those of a step-size rule given
  in place of the standard one, as `da_<name>`. Up to 0.1.96 it listed a field
  only if a round reads the value that the round before left, as a count does.
  By reading, the module of `jax_source(method, warmuphmc_carried(method))`
  therefore had no value for a field that is only noted, as in
  `last_error = energy_error`. A chain's state in Julia kept it, and the manual
  said of both that a field keeps its value from one round to the next.
  - **Breaking for a method that has such a field: the list is longer.** The
    names that were there keep their order, and a new one stands among them.
    So a name after it has another place.
    - In the emitted module `QUANTITIES`, `READERS`, `WRITERS` and the tuple
      of a chain's values are longer by the same names. `initialize` refuses
      values that lack one of them. `warmuphmc_state_spec` has an entry for
      each, and it is zero in a new state.
    - **What to change:** nothing where the module and the list of
      `warmuphmc_state_spec` are written by one version, and a value is found
      by its name, as in `QUANTITIES.index("position")`. A place written as a
      number is to be looked up again. A state or a list that 0.1.96 made for
      such a method does not fit a module of this version. An export stored
      whole keeps its own module and list.
    - **Met:** no text. In this package and in PreWarmupHMC no text writes a
      length of this list, or the place of a name in it, as a number. 16 files
      of this package use its order: 2 of the source, 1 page, 3 benchmarks and
      10 tests. Each writes the list, compares it with the list of a second
      method, or pairs it with values that it makes from that same list.
  - A method without an observer, a layer and a rule of the caller's has the
    list that it had, in its order.
  - A field of another kind, such as a named tuple that a function returns as
    one value, is listed as before, where a round reads what the round before
    left. The values of a named tuple that the text writes with `(; ...)` are
    fields of their own, as `last_pair_position`.

### The build of a method

- **Breaking: `transpose(x) * y` of two vectors is a number, as in Julia.**
  The same holds for `adjoint(x) * y`, and for a row that the same equation
  scales, adds to another or multiplies by a matrix first. The build counted
  the product as a vector of one entry. So `transpose(x) * y + c` and
  `transpose(x) * y > c` were refused. Where the product had a name, compiled
  Julia stopped at the first run with a `MethodError`, and C++ was refused
  for a name that an update assigns. A branch `if e isa Number` on such a
  value took the other arm, on every target and without a word.
  - What is refused now, with `inconsistent sampler layout for`: a name of
    such a product that starts as an array of one entry, as in
    `e = zeros(1)`, or has one for its example in `hints`. Give it a number
    there, as `zero(c)` is.
  - A kernel that is given to a warm-up as its target can write its log
    density so, as in `-transpose(q) * q / 2`. The build refused it beside
    the number that a chain has for its log density.
- **Breaking: `r * y` is refused where the name `r` was given a transposed
  vector**, as `r = transpose(x)` gives it one, and so is every other equation
  for which Julia's transposed vector and a matrix of one row differ in
  shape, as `transpose(r)`. The targets of one text did not agree there. For
  `r * y` the interpreter gave a number. Compiled Julia and JAX gave a vector
  of one entry, since they keep `r` as a matrix. C++ was refused where an
  update assigns `r`, and gave the number where an equation of the state
  does. A branch `if e isa Number` on the product took the other arm in the
  interpreter.
  - Write `dot(x, y)`, or the product in one equation, `transpose(x) * y`.
  - The same holds where `r` has an example already: from an earlier line, as
    `r = zero(M)` for an input `M` of one row, or from `hints`, also for a
    function that returns a transposed vector. And it holds for an input whose
    example is one.
  - And it holds for a value that the build keeps in a name of its own, where
    a later step of the line gives the vector another value. With a
    `renew!` that assigns `w`, `x = total_with(adjoint(w), renew!())` is
    refused: the build does not know what `total_with` makes of a matrix.
    By reading its source, 0.1.96 built it. Write `before = copy(w)`,
    `c = renew!()` and `x = total_with(adjoint(before), c)`.
  - What has one shape for both is built as before: `r .* c`, `r * A`,
    `sum(r)`.
  - An equation that reads `r` is refused too where the build knows no shape
    for it and its result has an example, since nothing tells whether the
    targets agree there. After `total = zero(c)`, the interpreter, compiled
    Julia and JAX gave one number for `total = sum(abs2, r; init=0.0)`. For
    the condition `if r * y isa Number` the interpreter took one arm, and
    compiled Julia and JAX the other. C++ was refused for both where an
    update assigns `r`. Write `transpose(x)` in the equation itself.
  - The same for a function of `bindings` that is given `r`, also with an
    example of its result in `hints`. It is built where the function's own
    equations, or the type that Julia knows for its result, give one shape
    for both, as for a function that returns a number. Otherwise give the
    function `x`, and transpose it there.
  - An example in `hints` for a function of Julia that returns a transposed
    vector can be one, or a matrix of one row: both are read as the
    transposed vector that the function returns. The same where the function
    returns it beside other values, in a tuple or under a name, and where it
    is the transpose of a view or of a range. Where Julia does not know
    the type of the result before the call, the example has to be right: a
    transposed vector for a matrix stops the first call, in the interpreter
    and in compiled Julia, with the name of the function.
- **Breaking: an input that is a transposed vector is a matrix of one row on
  every target**, with its entries, as a name in the text is. The interpreter
  kept the transposed vector, and the method had it in `inputs`; both have
  the matrix now. JAX gave the input a third axis, so `r .* 2` had the size
  `(1, 1, n)`, and C++ was refused.
- **Breaking: an instruction that is attached to a built method writes the
  length of an array only as the text writes it.** For
  `rows = Vector{typeof(x)}(undef, n)` the build follows `n` through the
  instructions of the methods that it is given, to an integer or to an
  input that no instruction writes, and the array has that many entries in
  every run. `MethodSpec(graph, body)` over the graph of such a method now
  refuses a `body` that writes `n`, or a name that `n` gets its value from,
  in another way than the build saw: `MethodSpec(graph, SetValue(:n, 2))`
  was taken, and the array kept the entries of the example while `n`
  counted another number, without a word. The refusal names the
  instruction, the name and the array's declaration, and says to write the
  step as a method of the same text, built together with the method. The
  method's own body and a write that the text has are taken, and so is
  every instruction over a graph that is made by hand, which declares no
  array. `QuorumMethod` holds its `between` and its `synchronize` to the
  same rule.
  **`QuorumMethod` also checks a `between` that is given as an
  instruction, when the method is made, as `MethodSpec` checks its body.**
  It refuses an unknown name; a `Transition` without an output or with one
  output twice; and a `Publish` without an output, with one output twice,
  or with another number of sources than of outputs. A method with one of
  these could be made before, and one with an unknown name stopped only
  when the step ran.
- **Breaking: `QuorumMethod` refuses a `between` that is a method of another
  graph than the round's.** It was taken without a word and run on the
  round's state. The step between rounds is a method of the same text as
  the round, built in the same call; the refusal says how the two graphs
  differ, or that they are two builds of one text.
- **No text was met that the two refuse.** Searched, for a file outside
  this package that makes a `QuorumMethod` or a `MethodSpec`, or that names
  `between_when` or `synchronize_when`: the default branch of the 146 other
  repositories of which the maintainers' server keeps a mirror, and every
  branch, 1607 in all, of the 6 among them whose default branch names this
  package in a `Project.toml`. Two packages have a type `MethodSpec` of
  their own, made with keywords alone, in files that name nothing of this
  package; no other line was found. The other branches of the other 140
  repositories, work that is not pushed, and a repository that has no
  mirror there are not covered. The package's own step between rounds is a
  method of the round's text, and the synchronization of the fixed-metric
  chain writes no name that a length comes from: both are taken, and tests
  hold them.
- **New: `x'` and a product of more than two factors have a shape**, as in
  `x' * A * y` and `2 * x * transpose(x)`. A name of one was refused with
  `cannot infer sampler layout for`, unless another equation or an example in
  `hints` gave its shape. The build asks for them only where a value would be
  left without one, as for the three forms of 0.1.96. `map` over several
  transposed vectors of one kind is a transposed vector, as in Julia.
- **Fixed: a choice that the build knows is decided wherever it stands
  behind one that the run decides.** In `y = (up ? x : -x) + (a ? 1.0 :
  f(x)) + (b ? 2.0 : g(x)) + (c ? 4.0 : h(x))`, with `up` an input and `a`,
  `b` and `c` in `constants`, the last choice was built with both its arms,
  so the text was refused where nothing defines `h`. With `up ? x : -x`
  written last, the same sum was built. Behind three choices of a statement
  that the run decides, a further one is still built with both its arms.
- **Held by tests: a kernel of the module takes an expression for an
  argument,** as in `y = mine(2 .* x)`, alone and inside an expression.
  0.1.96 builds this, and no test held it. The pinned ReactiveKernels gives
  every argument that is no name a recipe of its own before it puts the
  kernel's equations in the place of the call. Nothing of the source
  changed.
  - **What a run has shown,** at the stack of 0.1.96 and on the interpreter
    alone: both forms are built and give the value of plain Julia, and
    where the kernel reads its argument twice, a function in the argument
    that counts its calls is called once in the run and not in the build.
  - **What the tests ask:** the same on the interpreter and as compiled
    Julia, for an update and for a layer on `nuts.turns`, which can assign
    no name and so had no line for the argument. No test asks a written
    target (JAX, C++, C) for such a call.
  - The kernel's equations give the shape for the argument as it is written.
    For `mine(transpose(x), y)` they are asked with a transposed vector, as
    an equation that has `transpose(x)` in it is, and where they have no
    shape for it the call is refused with `cannot infer sampler layout for`.
- **New: a call of a kernel takes a keyword, leaves out an argument that has a
  default, and takes a splat,** as a call of a Julia function does:
  `y = mine(x; rate=0.25)`, `y = mine(x)` and `y = mine(both...)`, for
  `@kernel mine(x; rate=0.5) = ...` above the text. 0.1.96 refused all three,
  as a statement and inside a larger right side: the keyword and the splat
  where the text is defined, and the default that is left out where the
  method is built. ReactiveKernels takes them since 0.2.338, and a text of
  this package hands them on.
  - **For a kernel with several results too.** After
    `r = parted(x; rate=0.25)`, `r.low` and `r.high` are quantities of the
    method, as they are for a call that gives every argument by position.
    `low, high = parted(x; rate=0.25)` takes them by their place, and
    `y = parted(x; rate=0.25).high` takes one of them. In an update
    `(; low, high) = parted(x; rate=0.25)` takes them by their names. A
    kernel of another module is called through its module, as in
    `low, high = M.parted(x)` or `y = Outer.Inner.mine(x)`. By its source,
    0.1.96 stopped at a call through two modules with a `MethodError`.
  - **Among the equations of a state** such a call can stand inside a larger
    right side, and `low, high = parted(x; rate=0.25)` takes the results by
    their place. By its source, 0.1.96 took that line for a phase point and
    refused it, also with every argument by position. `p = parted(x, rate)`
    alone makes a phase point there, as before, and so does
    `(; low, high) = parted(x, rate)`: a phase point takes the name of a
    quantity for every input, and no other argument.
  - **Also in an arm of `c ? a : b`, in a loop and in a function of the
    statement.** There a keyword stopped the run that came to the call.
  - **A keyword that is given twice** has its later value, as in Julia, where
    a splat gives one of the two: `mine(x; rate=0.5, more...)` takes the
    `rate` of `more`. `mine(x; :rate => 0.25)` is `mine(x; rate=0.25)`.
  - **The build finds the shape of the result itself,** also where the
    default that is left out is a number, as `rate=0.5` and `last=length(x)`.
    It runs no default, and the type that Julia infers for one says nothing
    of the size of an array. For a default like `slopes=[0.5, 2.0]` the
    refusal names the argument and the way out: "Hand the argument over, as
    in `mine(x; slopes = value)`".
  - **A kernel that is defined below the text** is called when the method
    runs. Its keywords and its splats are taken there too, and a default can
    be left out where it gives one result. The names of several results are
    found only where the call gives every argument by position and stands
    alone. The refusal of any other call of such a kernel says to define it
    above the text.
  - **So is a kernel of a module that is defined below the text,** as in
    `y = Below.mine(x)`. By its source, 0.1.96 stopped at that line with a
    `MethodError` where the method is built. The build finds no names for
    several results of such a kernel: `low, high = Below.parted(x)` needs a
    shape for each name, from an earlier line or from `hints`.
  - **`a, b = M.f(x)` among the equations of a state** takes several results
    of a function of Julia through its module, as `a, b = f(x)` does. By its
    source, 0.1.96 stopped there with an error of Julia's own.
  - **What is still refused,** in words of this package, is a keyword or a
    splat in a call of a function of `bindings`, and in a call of a kernel
    that is given one. Such a kernel takes every argument too: for
    `@kernel g(x, f, n=3)`, a call `g(x, f)` that hands it a function is
    refused with "g takes the arguments (:x, :f, :n); the call gives 2".
- **Fixed: `y = f(both...)` for a function `f` of Julia, and the same with
  other arguments before the splat.** The build of 0.1.96 made a line of its
  own from each argument that is no name, and `both...` alone is no line of
  Julia, so the text stopped where it is defined, also with the call inside a
  larger right side. That is read from the source of 0.1.96; no run of it is
  on record.
- **Breaking: a call that the kernel cannot take is refused where the text is
  defined, wherever the call stands.** That is a keyword that the kernel
  takes by position or does not have, and another number of arguments than
  it takes. In a statement of its own, 0.1.96 refused the keyword there too,
  and the wrong number where the method is built, so an update that no method
  was built from could have one. In an arm, a loop or a function, such a call
  stopped only a run that came to it. With `@kernel mine(v) = ...` above it,
  the smallest text that ran is `y = sum(x) > 0 ? mine(v=x) : x`, for an `x`
  whose sum is not positive. That is read from the sources, and not run.
  - Write `mine(x)`. The refusal is ReactiveKernels' own and shows the call
    as you wrote it: "`mine(v = x)` gives the keyword `v`, but the kernel
    `mine` takes `v` by position: write `mine(x)`".
  - The text is read before a method is built from it, so a call has to fit
    the kernel of the module also where its name stands for another function.
    With `@kernel mine(v) = ...` above it, `y = mine(x, k)` for two numbers
    was built with `bindings=(; mine=(x, k) -> k * x)`. So was the same line
    in an update `relax!(mine, x)` that is handed a function of `bindings` in
    the place of its argument `mine`. Give one of the two another name.
  - A call of a kernel that is defined below the text is asked where the
    method is built, in every place of a statement that the build takes. So
    is, as before, a kernel that a comprehension calls for each slice and
    whose results the text reads by name.
  - It meets one text of this package, its tests included: an update of a
    test that calls a kernel with too few arguments and is refused where the
    method is built. The kernel stands below that text now.
- **Corrected words: a refusal names the statement that the author wrote,
  where the build made an assignment of its own from a part of it.** For
  `y = fast ? nowhere(x) : x` with `fast` in `constants`, the refusal of the
  undefined `nowhere` named `y = nowhere(x)`, an assignment that the text
  does not have. It now names the arm `nowhere(x)` of
  `y = fast ? nowhere(x) : x`. A choice in a statement is said `c ? a : b`;
  it was printed as an `if`, its lines joined into one.
  - **For every choice of an update and of the equations of a state,**
    whatever its condition, also for one that holds a step and for one
    inside a larger right side. The last two were said under a name that the
    build gave the choice: `value = nowhere(x)` and `choice = nowhere(x)`.
    Where an arm has several statements, its value stands on a line of its
    own and is said by itself.
  - **For a statement that a step is taken out of.** For
    `y = nowhere(x) + step!()` the words had `y = nowhere(x) + value`, for
    `step!(nowhere(x))` they had `argument = nowhere(x)`, and in a condition
    they had such a name too. They have the statement, or the condition, as
    it is written. The refusal of a call that a kernel cannot take has the
    call as it is written too, as `mine(v = step!())`.
  - **For what a method returns,** which was said as `result = nowhere(x)`,
    for `y += nowhere(x)`, which was said as `y = y + nowhere(x)`, and for
    `y .= nowhere.(x)`, which was said with `=`.
  - **The words have a statement as Julia prints it,** which is not
    always as it is written: `2 * x` is printed `2x`.
  - Only words change: no text is refused that was built, and none is built
    that was refused.
- **New words: the name of a type that an equation reads, as `Float64` in
  `zero(Float64)`.** An equation reads every name in it as a value of the
  run, beside those of the functions that it calls, and nothing gives a
  value to the name of a type. So
  `total = sum(v[k] * k for k in eachindex(v); init=zero(Float64))` is
  refused when the method is built, as in 0.1.96. That version took the type
  for a name without a shape and advised the line `Float64 = zero(x)`. The
  words now call it the name of a type, show the equation, and say what to
  write: the number itself, as `0.0`, `zero(x)` for a number `x`, or a
  function of your own that names the type, as `whole(x) = round(Int, x)`.
  - **Another refusal advised that very form.** A sum over a generator that
    starts from an `init` of another type than its own is refused, and was
    told `init=zero(Float64)`. The words now name two forms that are built:
    "give `init` that type, as `init=0.0` does, and `init=zero(x)` for a
    number `x` of that type". For a type other than `Float64`, `Float32` and
    `Int64` they name the second alone.
  - **It does not reach** a type that a line hands on, as `T = Float64`
    does, which is refused in the words of 0.1.96, nor a name that a text of
    the state assigns, as a field `T` beside a type `T`, nor a text of an
    extension, which is refused before this for a name that it does not
    take.
  - The same texts are refused as before.

### An assignment to the name of someone else's named tuple is refused where that value would stay as it was

The section "A named tuple or a random stream that a method writes comes
back as written" of 0.1.96 names four kinds of text in which a line such as
`r = (; mu=0.0)` leaves the value of a caller, or of a state that holds this
one, as it was without a word, and says of three that a later version
refuses them. This version refuses all four when the method is built, in
the same words however the build holds the value.

Julia's parser finds 2035 texts under `@kernel` in this repository, with
3503 methods of states and 355 free updates. Outside the tests there are
306 texts with 197 methods of states and 55 free updates. None of those
texts is refused by this rule.
Counted is each definition under `@kernel` in a `.jl` file and in
a Julia block of a `.md` file, also one that a test quotes or that names
the package first, as `RKM.@kernel` in a test, and none under
`ReactiveKernels.@kernel` or in this changelog, whose blocks show the texts
that it speaks of. A method of a state is a definition in the body of such
a text, and a free update is a text without one whose name ends in `!`,
also where the code around the text makes that name. A computed name counts
when the call itself is written out. The count leaves out four cases in the
tests where interpolation supplies the whole header or the whole definition.
Of the texts outside the tests:

- No method of a state there assigns the name of one of its arguments.
- One assigns a named tuple to an input of its state, `_field_sweep` of the
  SVI source, and it gives all the fields of the section that its test
  gives it.
- Five free updates assign the name of an argument, all in the MCLMC
  source. What they assign is `step_size` and `decoherence_length`, which
  are numbers. A number is handed over in a copy, as before.

The points, each with the point of 0.1.96 that it answers:

- **Breaking: an update that gives the name of an argument a named tuple
  with other fields is refused where the build holds the caller's as a
  record.** 0.1.96 refused it where the build holds the caller's as one
  value ("Breaking: such an assignment has to have the fields of the named
  tuple that was told") and called the rest "a fault of 0.1.96". The build
  holds an input and its copies as records where a method of the state
  hands the input to an update by its name, writes a field of it or assigns
  it a named tuple, and where `constants` fixes a field of it. With
  `clear!(r)` and `r = (; mu=0.0)` in it, told a named tuple with `mu` and
  `n`: "`r = ...` in `clear!` gives a named tuple with the fields (:mu,) to
  `r`, an argument that was told a named tuple with the fields (:mu, :n).
  The caller's value would stay as it is." The same for a field more, as in
  `r = (; r..., extra=1.0)`.
  - What 0.1.96 gave. With fewer fields it wrote the fields that the new
    value has into the caller's and left the others: after `clear!(stats)`,
    `stats` was `(mu = 0.0, n = 3)`. With a field more it stopped where the
    text read that field, in the words "no reactive field extra declared by
    the state kernel", and where nothing read the field the text was built
    and the field was left out.
  - What to change: assign the fields that change, as in `r.mu = 0.0`, or
    give the new value a name of its own. A named tuple with the fields that
    were told is taken as before, as in `r = (; r..., mu=r.mu + 1.0)`.
- **Breaking: such an update gives no other value to a field that is fixed
  when the method is built.** This is the first of the "two more such
  texts" of 0.1.96. Told a named tuple whose `n` is fixed by `constants`,
  `r = (; mu=0.0, n=4)` is refused, and so is a value of the run in `n`:
  "`r = ...` in `fix_again!` gives `r` a named tuple that differs in `n` in
  what is fixed when the method is built. `r` is an argument that was told
  a named tuple with the fields (:mu, :n), and the caller's value would
  stay as it is."
  - What 0.1.96 gave: `r` was a named tuple of the update's own from the
    assignment on, and the caller's stayed as it was.
  - What to change: keep the field that is fixed, as in
    `r = (; r..., mu=0.0)`, or give the new value a name of its own.
- **Breaking: a state that another state holds gives no other fields to the
  name of an input that it was given.** This is the second of the "two more
  such texts" of 0.1.96. With `m = shrinks_mean(stats)` and `a = (; mu=0.0)`
  in an update of `shrinks_mean(a)`: "`a = ...` in `shrink!` gives a named
  tuple with the fields (:mu,) to `a`, an input that the state was given as
  a named tuple with the fields (:mu, :n). The value that it was given
  would stay as it is." The words are the same where the holder's is one
  value and where it is a record.
  - What 0.1.96 gave. Where the holder's is an input of the method that the
    build holds as one value, the text was refused in the words "cannot
    assign a record to the input stats here". Where the holder's is a
    record, the fields that the new value has were written and the others
    left; this is by reading the source, and no run of 0.1.96 is recorded
    for it.
  - The same fields with another value in one that is fixed when the method
    is built are refused in the words of the point above, with "an input
    that the state was given as" in them. By reading the source, 0.1.96
    refused this text too, in the words "holds a record with fields fixed
    when the method is built".
  - **Where an equation of the holder makes the named tuple and `hints`
    does not say its fields, the assignment is refused whatever fields the
    new value has:** "The build does not know that the value there is a
    named tuple with these fields", and the words name the holder's
    quantity to give `hints` for. 0.1.96 built such a text, and the name
    was a named tuple of the held state's own from the assignment on: the
    holder's stayed as it was, also with the same fields. With `hints` for
    the holder's name, as in `hints=(; stats=(; mu=0.0, n=0.0))`, the same
    fields are written into the holder's, as in 0.1.96, and other fields
    are refused.
  - What to change: assign the fields that change, as in `a.mu = 0.0`, or
    give the new value a name of its own.
- **Breaking: a free update that assigns the name of an argument which
  holds a named tuple or a stream is refused.** 0.1.96 says under
  "Breaking: an update of a state, with `!`, that assigns the name of its
  argument changes the named tuple that it was told" that a free update is
  not hit, and under "Breaking: a default that names a named tuple is that
  named tuple" that a free update which assigns the name has it to itself.
  A free update has every name that it assigns to itself, so the same line
  that writes the caller's in an update of a state left it as it was. With
  `name_another!(state, to, from)` and `to = from` in it: "`to = ...` in
  `name_another!` gives another value to `to`, an argument that was told a
  named tuple or a stream. A free update has every name that it assigns to
  itself, so the caller's value would stay as it is." The same where the
  call leaves the argument out and its default names a named tuple or a
  stream, as in `start_anew!(z; r=z.rng)` with `r = (; r..., counter=0)`.
  - What 0.1.95 and 0.1.96 gave, told a record in the call: the refusal,
    in other words, "`to = ...` in name_another! would name another record
    and leave the caller's as it is; write `copy!(to, ...)` to overwrite
    its fields". The source of 0.1.95 has that line. A state that another
    state holds is such a record; the words call it a state now.
  - What they gave, told a named tuple that the build holds as one value:
    the name was the update's own, with a copy of the caller's to start
    from, and the caller's stayed as it was. The source of both versions
    has it so; no test of either held such a text that reads the name
    after the assignment. A text that does not read the name after it, as
    `name_another!` itself, was refused in 0.1.96 by the rule for an
    argument that is assigned and not read after that; this is by reading
    the source.
  - What 0.1.96 gave where the default names the stream: the text was
    built, the draw after the assignment took its number from the new
    stream, and the state's stream stayed where it was.
  - What to change: write `copy!(to, from)` where the caller's is to take
    the fields of another value, assign the fields that change, as in
    `r.counter = 0`, or give the new value a name of its own, as in
    `mine = (; r..., counter=0)`. A free update that assigns the name of an
    argument which holds a number, a `Bool` or an array is as it was.
  - Not decided: whether a free update should write the caller's with such
    a line, as an update of a state does. No text needs it, and the refusal
    can be widened to that without breaking a text.
- What stays as it was. A named tuple that a function returned in the call
  itself, as in `widen!(moments(x))`, is held by nobody else, and an update
  of a state may give its name other fields. If the value can be a named
  tuple that the function was given, the call is refused now; the section "A
  function `f!` can be given what its own line makes" has the rule. The
  section on the name of an argument below says the same of every named
  tuple that the call itself made, for both kinds of update. An argument of
  such an update that the call leaves out is the update's own, unless its
  default names a named tuple. The copy `t = (; t..., r=spare)` after which a result of a
  kernel is still the old one is built as in 0.1.96.

### A field of a held state that is read above the line which makes the state is refused

A state that holds two states can give the second a value of the first with
a dot, as in `lent = shrinks_mean(kept.a)` below `kept = shrinks_mean()`.
The dot reads the quantity that the name `kept_a` names, so the text means
what `lent = shrinks_mean(kept_a)` means, and an update of `lent` that gives
`a` other fields is refused in the same words for both.

- **Breaking: with the dot above the line that makes `kept` a state, the
  text is refused.** By the name, the order of the two lines does not
  matter. With the dot it did: above its line `kept` is no state yet, and
  the dot read a field of another value under the name `kept`. The words:
  "`kept.a` is read above the line `kept = ...` that makes `kept` a state
  held here. There `kept` is no state yet, so the dot would read a field of
  another value under the name `kept`, and not the state's. Write
  `kept = ...` above the first line that reads a field of it, or name the
  state's value itself, as in `kept_a`". The same for a field that an
  equation of the holder reads above that line. The words give the name
  of the value only for an input of the state that the line does not
  give. Where the line gives the state its `a`, as in
  `kept = shrinks_mean(stats)`, and for a value that is no input of the
  state, they end with the order of the lines.
  - What 0.1.96 gave, by reading its source; no run of it is recorded for
    such a text. `lent` was given a field of a value `kept` of the method,
    and not the first state's value. Where the call that builds the method
    gave no value under the name `kept`, a build from example inputs knew
    no shape for it and stopped for that, in words that name `kept` and a
    quantity of the build's own as values without a shape. Where the call
    gave a named tuple under that name, the text was built, and `lent` had
    the field of that named tuple.
  - What to change: write the line that makes the state above the lines
    that read its fields, or name the state's value itself.
- **Breaking: the same for a phase point.** With `level = init.logdensity`
  above `init = point(q, p, target)`: "`init.logdensity` is read above the
  line `init = ...` that makes `init` a phase point here. There `init` is
  no phase point yet, so the dot would read a field of another value under
  the name `init`, and not the phase point's. Write `init = ...` above the
  first line that reads a field of it".
  - What 0.1.96 gave, by reading its source: the dot read a field of a
    value `init` of the method, and the phase point's own field of that
    name took another name in the build. What the build made of such a
    text after that is not traced, and no run of it is recorded.
  - What to change: write the line that makes the phase point above the
    lines that read its fields.
- **Two texts have words of their own.** A field that is read in the line
  itself, as in `kept = shrinks_mean(kept.a)`: "`kept.a` is read in the
  line `kept = ...` that makes `kept` a state held here. In that line
  `kept` is no state yet, so the dot would read a field of another value
  under the name `kept`, and not the state's. Give that value or the state
  another name". And a text for which the call that builds the method
  gives a value under the state's name, as it does for an input `kept` of
  the text itself: "`kept` names two things here: a value that the method
  is given, of which `kept.a` is read above the line `kept = ...`, and the
  state that this line makes. Give one of the two another name". By
  reading its source, 0.1.96 built the second where it held the value as
  one value. Where the text carries no value under the name `kept_a`, the
  state's own `a` was the field of the given value there, one value under
  both spellings. Where it carries one, as an input `kept_a`, the dot
  above the line read the given value's field and the dot below it the
  state's own.
- Julia's parser finds no text under `@kernel` in this repository that
  reads a field of a name above the equation which gives that name a call,
  or in that equation, beside the six of the tests that ask for these
  words. A call there is a state, a phase point or any function.

### A named tuple that a line makes for a field with a dot, or for a value of the state, has the fields of that value

A state that holds another one can give the value which that state was given
a named tuple with a dot, as in `m.a = (; mu=0.0)` below
`m = shrinks_mean(stats)`. 0.1.96 gave such a line two meanings where `stats`
has the fields `mu` and `n`. Where the build held `stats` as a record, a run
of it wrote `mu` and left `n` as it was, without a word. Where it held
`stats` as one value, by reading its source, it refused the text in the words
"cannot store a record in the field stats, which holds one value". How the build
holds a value follows from the other methods of the state, and no text says
it. This version gives the line one meaning in both forms.

- **Breaking: a named tuple that is given with a dot has the fields of the
  value there, and no others.** The same fields are written, as before.
  Fewer fields, more fields and fields that overlap in part are refused
  when the method is built: "`m.a = ...` in `fewer!` gives a named tuple
  with the fields (:mu,) to `m.a`, which holds a named tuple with the fields
  (:mu, :n). The value would be written in part: `n` would stay as it is.
  Give `m.a` the fields that it has and no others, or assign the fields
  that change, as in `m.a.field = value`". For a field more the words say
  "`extra` would be left out". The same in a free update, and in an update
  of another held state, that was handed the state and writes `p.a = ...`.
  - What to change: give every field, as in
    `m.a = (; mu=0.0, n=stats.n)`, or assign the field that changes, as in
    `m.a.mu = 0.0`.
- **Where an equation of the holder makes the value, as in
  `stats = moments_of(x)`, the build asks the equation for the fields.** The
  same fields are written, and other fields are refused in the words above.
  By reading its source, 0.1.96 refused the same fields too without `hints`
  for `stats`, in the words "cannot store a record in the field".
  - The build does not ask a function of `bindings`, as in
    `stats = opaque(x)`. There it cannot write the fields one by one, also
    where they are the same, and the words say so: "`m.a = ...` in `dotted!`
    gives a named tuple with the fields (:mu, :n) to `m.a`. The build does
    not know that the value there is a named tuple with these fields, so it
    cannot write them there. Say which fields `stats` has with `hints`, as in
    `hints=(; stats=(; field=0.0))`". With `hints` it writes them.
- **Breaking: the same for a value of the state itself, assigned by its
  name in an update of the state.** That is an input of the state, as `a`
  in `a = (; mu=0.0)` of a state `shrinks_mean(a)` that is built by itself,
  and a value that a held state has to itself, as the `a` of
  `kept = shrinks_mean()`, which the holder reads as `kept.a`. Where the
  name holds a named tuple with other fields, the text is refused in the
  words of the first point, with `a` for `m.a`. What runs of 0.1.96 gave:
  - For an input of a state that is built by itself it wrote the fields in
    common. `stats = (; mu=0.0)` left `n` as it was, and the field `extra`
    of `stats = (; stats..., extra=1.0)` was left out.
  - For a value that a held state has to itself and that the method is given
    as an input, as `kept_a`, it refused the text: "cannot assign a record to
    the input kept_a here; assign its fields, or a named tuple `(; ...)`".
  - Where an equation of the held state makes the value, the name came to
    stand for another named tuple in the state's update, and the holder read
    the old one.
- **Breaking: a value that a held state has to itself takes the same fields,
  and no named tuple whose fields the build cannot write there.** An equation
  of the held state makes such a value, as in `a = moments_of(x)`. In a state
  held as `m`, an update that writes `a = (; mu=0.0, n=a.n)` came to hold
  another named tuple under the name `a`, and the holder read the old one by
  `m.a`, without a word. A run of 0.1.96 did that for `a = (; mu=0.0)`, and by
  reading its source it does so for the same fields. Now the same fields are
  written, and the holder reads them.
  - The build asks the equation for the fields, or the update of the held
    state that gave the value, as in `t = moments_of(x)`. The line can give
    the named tuple by a name too, as in `a = part`.
  - Other fields are refused, in the words of the first point or, for
    `a = part`, in those of the section on copies below.
  - Where nothing says the fields, as for a function of `bindings`, the line
    is refused in the words of the point above, with `m_a` in `hints`.
  - Two more values were left as they were in the same way, and are refused
    in words of their own. One is a named tuple with the same fields of
    which one is fixed when the method is built, as `table.rounds` of a
    table of `constants` in `a = (; mu=0.0, n=table.rounds)`: "gives `a` a
    named tuple in which `n` is fixed when the method is built". The other
    is a value that is no named tuple, as a number: "to `twice`, which holds
    no named tuple".
  - **One form that was right is refused too:** a line that is refused here
    after which the holder does not read the value. By reading its source,
    0.1.96 builds that text as it is meant. The build does not know at the
    line what comes after it.
  - What to change: give every field that the value has, or say the fields
    with `hints`, as the words do. Where only the update reads the new value,
    give it a name of its own.
  - Not refused: a first value, as in `fresh = (; mu=x + 2.0)` for a name
    that has none yet, unless an equation of the state reads the name, as
    `double = 2 * fresh.mu` does. That equation has the name's value from
    the start, and the build knows no fields of it. A method without `!` owns
    the names that it assigns, and none of them is met. For a state that no
    other holds, the section after this one has the rule.
  - No text has the form. Outside the tests Julia's parser finds four names
    that a method with `!` gives a named tuple written as `(; ...)`, also as
    an arm of a condition, and that another line or arm of the state gives
    something else. By reading, that is a named tuple as well for two of
    them, `nothing` for the third, and the other arm of a condition that the
    build decides for the fourth. Three more names are of methods without
    `!`: `joined` in `nuts`, and `coupling` and `slope` in the state
    `_stations` of the SVI source. In the tests of 0.1.96 it finds six names
    of methods with `!`, and none of them is in a state that another state
    holds.
- **Breaking: a named tuple inside the one that is given has the fields of
  the one inside the value there.** With `box.inner` of the fields `x` and
  `y`, the line `box = (; inner=(; x=0.0), n=box.n)` is refused, and the
  words name the place: "gives a named tuple with the fields (:x,) to
  `box.inner`, which holds a named tuple with the fields (:x, :y)". This
  is asked of the two kinds of line above, and of the names that the
  section on someone else's named tuple speaks of: an argument that was
  told a named tuple, and an input that the state was given. A run of
  0.1.96 copied the fields in common for the line above: `box.inner.y` stayed
  as it was.
- **Breaking: the section of a field sweep has a `plan` with the fields of
  the plan that the sweep is handed.** This is the one text of the package
  that the point above asks. `prepare!` of `_field_sweep` in the SVI source
  gives its section a named tuple with the `plan` that it is handed inside,
  and the section is an input that the sweep was given. A build whose
  example of the section has a `plan` with other fields than the plan that
  is handed in is refused, with `section.plan` as the place. By reading its
  source, 0.1.96 copied the fields in common there.
  - Counted by reading: no function of this package builds a method that
    reaches `prepare!`. Its one caller is `prepare_field_sweeps!`, which
    `iteration!` of the state `_svi_fit` calls, and nothing builds that
    state yet. One test builds `prepare!`, through a state of its own, and
    makes the example of the section from the plan that it hands in. So no
    text of this repository gives a section whose `plan` has other fields.
  - What to change: make the example of the section from the plan that the
    update is handed, with every field that `prepare!` assigns.
- What stays as it was.
  - A name of the update's own takes any named tuple.
  - In a state that no other holds, a name that only methods give and read
    comes to stand for the new named tuple, where it holds none yet or the
    build knows no fields of it.
  - A line whose right side is a name, as in `m.a = other`, is a copy
    between two named tuples, and the section on copies below says what it
    takes. Where the build holds the value as one value and cannot write the
    fields there, it is refused in the words "cannot store a record in the
    field", as in 0.1.96.
  - A named tuple with the same fields that is given with a dot and in which
    a field is fixed when the method is built, as in
    `m.a = (; mu=0.0, n=table.rounds)`, is answered as in 0.1.96.
  - A named tuple that gives another value to a field which is fixed
    there when the method is built keeps the refusal of that field, also
    where it has other fields. For a table of `constants` with
    `rounds=3`, the line `bucket = (; rounds=n)` is refused as "`bucket`
    holds a record with fields fixed when the method is built", and with
    a dot, as in `t.bucket = (; rounds=t.n)`, as "a record with 3, fixed
    when the method is built, cannot take a value of the run in the same
    field". To assign the field alone would be refused as well, so the
    words of a value written in part, which advise that, are not said
    here.
- Julia's parser finds 98 assignments with a dotted target in the texts
  under `@kernel` outside the tests, three of them to a tuple of targets,
  and none of them has a named tuple written in the line on its right
  side. The one text there that assigns such a named tuple to an input of
  its state is `_field_sweep` of the SVI source, which has its own point
  above. No state outside the tests gives one name two named tuples with
  different fields, but for `slope` in a method without `!` of the SVI
  source, which has one of two by a condition that the build decides. In the
  tests of 0.1.96 no dotted line has a named tuple on the right.

### A name of a state that an equation makes or reads has one place

- **Breaking: a line that gives such a name a named tuple writes the fields of
  the value that is there. Where that value has other fields, or the build
  finds none for it, the line is refused when the method is built.** With the
  equations `a = moments_of(x)` and `b = mean_of(a)`, the line
  `a = (; mu=0.0, n=a.n)` of an update writes `a`, and `b` follows, as it does
  after `a.mu = 0.0`. It is the rule that a value of a held state has in the
  section above, so one text has one answer in both places.
- **Fixed: nobody reads the old value after the line.** Up to 0.1.96 the name
  stood for a named tuple of the method's own from the line on, and whoever
  reads the state's `a` went on with the value before, without a word. By
  reading its source, 0.1.96 gives 2.0 for `b` after the line above, with
  `x = 1.0`, where the text means 0.0, with `hints` for `a` and without. The
  same held for
  - a caller that asks for `b`, and a read of `b` or of `a.mu` in the next
    round of a loop;
  - `a.mu` after `x += 1.0`, which was the 0.0 of the line where the equation
    has made `a` again;
  - an update that writes `a.mu` in another arm of a condition than the one
    with the line;
  - another method that `kernel_method` builds with this one, and the same
    method in its next call on one `MethodState`;
  - a state that this one holds and was given the value, as in
    `m = sees_mean(kept)`, where an update has the line for `kept`.
- The build asks the equations for the fields, so no `hints` are needed for a
  function that it can ask. The line can give the named tuple by a name, as in
  `a = new`, as the result of a method, as an entry of a bank, in
  `a = rows[1]`, and with another named tuple inside. It can stand under a
  condition and in a loop that the run decides, where a value of which the
  build knew no fields was refused.
- **Five forms that were right are refused,** where nothing reads the old value
  after the line. The build does not know at the line what comes after it.
  - Other fields than the value has: `a = (; mu=0.0)`, and then `out = a.mu`.
    Write `made = (; mu=0.0)` and `out = made.mu`. The words are those of the
    first point of the section above.
  - A named tuple in the place of a number or an array: `tripled = (; mu=0.0)`,
    with the equation `tripled = 3 * x`. Write `made = (; mu=0.0)`. The words:
    "to `tripled`, which holds no named tuple. An equation of the state makes
    or reads `tripled`, or a state that it holds reads it, so `tripled` cannot
    come to stand for one. Give the named tuple a name of its own".
    The same holds for a field of the named tuple, in both directions:
    `a = (; mu=(; lo=1.0), n=a.n)`, and `nest = (; part=1.0, n=1.0)` where
    `nest.part` has fields. The words name the field: "gives one value to
    `nest.part`, which holds a named tuple with the fields (:mu, :n)". A name
    that has its fields from an earlier line, or from the caller, was refused
    there before, in the build's own names ("incompatible reactive copy
    fields"), and has these words now. In `nest = (; part=opaque(x), n=1.0)`,
    where `opaque` is a function of `bindings`, they ask for a name and its
    `hints`: write `drawn = opaque(x)` and `nest = (; part=drawn, n=1.0)`, with
    `hints=(; drawn=(; mu=0.0, n=0.0))`.
  - A field that is fixed when the method is built, as `table.rounds` of a
    table of `constants` in `a = (; mu=0.0, n=table.rounds)`. Write
    `made = (; mu=0.0, n=table.rounds)`. The words: "gives `a` a named tuple in
    which `n` is fixed when the method is built".
  - A value of which nothing says the fields, without `hints`:
    `a = (; mu=0.0, n=x)` with the equation `a = opaque(x)`, where `opaque` is a
    function of `bindings`; and the first value of a name that an equation or a
    held state only reads, as `fresh = (; mu=x + 1.0, n=x)` with the equation
    `double = 2 * fresh.mu`. Give `hints=(; a=(; mu=0.0, n=0.0))`, as the words
    say: "Say which fields `a` has with `hints`, as in
    `hints=(; a=(; field=0.0))`".
  - A tuple with a named tuple inside: `pair = p` in `take!(p)`, which the
    method calls as `take!((left, right))`, with the equation
    `pair = two_of(x)`. Write `made = p`. The words: "`pair = p` in `take!`
    gives `pair` a tuple with a named tuple inside".
- **Such a line takes a number of another type,** with `run!`:
  `a = (; mu=0, n=a.n)` gives `b` the value 0. Compiled Julia keeps the 0 an
  integer, and stops at the first run where a kernel or a function that was
  prepared for a `Float64` reads it ("is typed for exactly those"). Write
  `mu=0.0`. An array of another length, as `a = (; mu=three_of(x),
  n=a.n)` where `a.mu` has two entries before, is built too, and `run!` gives
  Julia's value. Compiled Julia keeps an array of the length of before for
  `a.mu`, and stops at the first run with "Julia transition result axes".
- What stays as it was: a name of a method without `!`, and a name that only
  methods with `!` give and read. Such a name comes to stand for the new named
  tuple in the method that has the line.
- **Breaking: the methods that `kernel_method` builds together have one value
  under such a name.** With `kept = moments_of(x)` in `first!`,
  `kept = (; mu=0.0, n=x)` in `clear!` and `out = kept.mu` in `see!`, a method
  that was built before `clear!` read the value of `first!`, without a word. A
  method that is built after another one now writes the fields of the value
  that the other one has.
  - Such a line is refused where the value of the other method is a number or
    an array: "Another method of this build gives or reads `kept` as one value,
    so `kept` cannot come to stand for one". Give the named tuple a name of its
    own. The same for other fields, and for a value of which nothing says the
    fields, where `hints=(; kept=(; mu=0.0, n=0.0))` says them. By reading its
    source, 0.1.96 built these, with two values under the one name.
  - The order in which the methods are named counts. `(:first!, :clear!, :see!)`
    is built. `(:clear!, :first!, :see!)` is refused at `kept = moments_of(x)`,
    since `kept` holds a named tuple from its first line on (see "A name that
    holds a named tuple takes no one value"). Name the method first that gives
    the result of the function.
  - **Not repaired:** `see_and_clear!`, with `out = kept.mu` and
    `kept = (; mu=0.0, n=x)` after it, reads the old value in its next call
    where the caller gives `kept` its first value by `assign!` and no method
    before it in the list has the name. By reading its source, 0.1.96 does the
    same. Name a method first that gives `kept` or reads it.
  - `compile_state_transition` builds one update, so nothing changes there. The
    warmup chain is the one build of several methods in this repository, and
    none of its lines gives such a name a named tuple.
- Julia's parser finds 1090 states in this repository. Outside the tests no line
  gives a named tuple to a name that an equation of the state makes or reads:
  the names that a method with `!` assigns there hold numbers and arrays. The
  archived NUTS text in `docs/examples`, which no method is built from, has two
  lines that give such a name an entry of an array.

### A copy inside a named tuple is a new one each time

`t = (; inner=copy(m))` gives `t` a copy of the named tuple `m`, and a line
such as `t.inner.mu += i` writes into that copy. The next time the line is
reached it copies `m` again.

- **Fixed: a wrong value.** By its source, 0.1.96 made the copy only once
  where no line of the state writes a field of `m`. In

  ```julia
  for i in 1:3
      t = (; inner=copy(m))
      t.inner.mu += i
      out += t.inner.mu
  end
  ```

  the second round went on from what the first one wrote, without a word. With
  `m.mu = 1.0` and `out = 0.0` that is 13.0, and Julia gives 9.0. The same for
  two such lines one below the other in an update, for an array of the copy, as
  in `t.inner.w .+= i`, for a copy that stands deeper, as in
  `(; a=(; inner=copy(m)))`, and for one in the argument of a call, as in
  `raise!((; inner=copy(m)), i)`. **Make the results of such an update again.**
- **Not affected:** `t = copy(m)`, a copy of an array, as in
  `(; w=copy(w))`, and a copy that no line writes into.
- **Built now:** the same lines in an update or a method that the loop calls.
  There 0.1.96 stopped with "cannot infer sampler layout for t".
- The build keeps one quantity for a copy that nothing writes and for what it
  was made of. It now asks for the fields of a copied named tuple too.
- With Julia's parser, no kernel of this package outside its tests has the
  form, and none of BayesianRegressionModels, ReactiveKernelsPPL,
  PreWarmupHMC and WarmupHMC.

### A copy that a line has written goes into a named tuple with what was written

- **Fixed: a wrong value.** By its source, 0.1.96 put the values from before
  the write into the named tuple, without a word, where no line of the state
  writes a field of `m`. In

  ```julia
  c = copy(m)
  c.mu += 1
  t = (; inner=c)
  out = t.inner.mu
  ```

  `out` had the value of `m.mu`. With `m.mu = 1.0` that is 1.0, and Julia gives
  2.0. The same in a loop, for an array of the copy, as in `c.w .+= 1`, for a
  copy that goes in deeper, as in `(; a=(; inner=c))`, for a copy of the copy,
  and for a named tuple in the argument of a call, as in `f((; inner=c))`.
  **Make the results of such an update again.**
- **Not affected:** a read of the copy itself, `out = c.mu`, a second name for
  it, `t = c`, a field of it, `t = (; mu=c.mu)`, and a `c` that is written out,
  `c = (; m.mu, m.n)`.
- With Julia's parser, no kernel of this package outside its tests has the
  form, and none of BayesianRegressionModels, ReactiveKernelsPPL,
  PreWarmupHMC and WarmupHMC.

### An argument whose default names another argument is written with it

- **Fixed: a wrong value.** With

  ```julia
  raise!(q; r=q) = begin
      r.mu = 5.0
      out = q.mu
  end
  ```

  `r` is `q`, so `raise!(made)` gives 5.0. By reading its source, 0.1.96 gave
  `out` the `mu` from before the write, without a word, where the method holds
  `made` as one value: the update read a copy of `q`. Now it reads what was
  written. **Make the results of such an update again.**
  - Which updates: one that a call leaves an argument out of, whose default
    names another argument (`r=q`), a field of it (`r=q.part`), or a third
    one that names it (`t=r`). It writes a field of the argument that was
    left out, or copies onto it as in `copy!(r, other)`, and reads the other.
  - Which named tuples: the result of a function of `bindings` with an
    example in `hints`, and a copy that the method holds as one value, as it
    can hold `copy(stats)` in `raise!(copy(stats))` for an input `stats`. A
    named tuple whose fields the method holds one by one was right.
  - With a line `r = (; mu=5.0, n=4.0)` in such an update, `q.mu` after it is
    the `mu` from before where the method holds `made` as one value, as in
    Julia and in 0.1.96. Where it holds `made` by its fields, `q.mu` is 5.0, as
    in 0.1.96. An update that has such a line and writes a field of `r` as well
    has the values of 0.1.96.
  - What stays as it was: an argument that the update only reads has the
    value of the call. So with `q.mu = 5.0` and `out = r.mu` in this update,
    `out` is the `mu` from before the write, and Julia would give 5.0. Read
    the name that is written.
  - A Cholesky factor is written so too. With `q.factors .= 3 .* q.factors` and
    `out = sum(diag(r.factors))` in `triple!(r; q=r)`, `out` is the trace of what
    was written, for `triple!(F)` and for `triple!(copy(F))`. By reading its
    source, 0.1.96 stopped with "cannot infer sampler layout".
  - With Julia's parser, no kernel of this package outside its tests has such
    a default, and none of BayesianRegressionModels, ReactiveKernelsPPL,
    PreWarmupHMC and WarmupHMC.

### An entry of a bank goes into a name as any other named tuple does

`rows = Vector{typeof(part)}(undef, n)` holds a named tuple in each entry,
and `r = rows[i]` gives one to a name. It means what `r = (; ...)` with the
same fields means. By reading its source, 0.1.96 did not ask that line what
it asks every other one that gives a name a named tuple: a name that held one
value stood for the entry alone from the line on.

- **Fixed: `r = rows[1]` in `take!(r)` writes the caller's value,** as
  `r = (; mu=0.0, n=r.n)` does there. The caller's `stats` stayed as it was,
  without a word, also where `hints` says its fields.
- **Fixed: in a loop the name takes the entry of each round.** With
  `out += r.mu` and then `r = rows[i]` in `for i in 1:n`, every round read
  the value of before the loop, without a word.
- **Fixed: every field of an entry comes from one place, also where the line
  changes the index.** With the equation `place = node.next + 1` and
  `node = (; next=1, mu=0.0)`, the line `node = rows[place]` means the second
  entry. By reading its source, 0.1.96 read the index again for each field: the
  first field that it wrote was `next`, and `mu` came from the entry that
  `place` meant after that, without a word. The entry is read whole now before
  the name takes it.
- **An input of the state takes an entry with its fields,** as in
  `stats = rows[1]`. It was refused where the build holds the input as one
  value ("cannot assign an entry of rows to the input stats").
- **The entry is taken by the names of its fields.** A name that holds a named
  tuple took one with the same fields in the same order only, and was
  refused in other words ("every entry of the bank rows must have the fields
  it was declared with"). A name that the update owns takes an entry with any
  fields now, outside the conditions and loops of the run.
- **Breaking: the line is refused where `r = (; ...)` is.** The words are
  those of the sections that say it, with `rows[...]` for the entry where they
  show the right side.
  - For the name of an argument: an entry with other fields than the caller's
    value has, and any entry where the build does not know the fields of that
    value. Say them with `hints`, or give the entry a name of its own.
  - For a name that holds one value, under a condition or in a loop that the
    run decides. With `kept = moments_of(x)` before the loop, write
    `kept_made = moments_of(x)` and
    `kept = (; mu=kept_made.mu, n=kept_made.n)` in its place. One form that
    was right is refused with it: the name is read under the condition alone.
    The one value can be an entry too, a number: `kept = ones[1]`, and then
    `kept = (; mu=2 * u)` in an `if`.
- No text of the package has the form. Outside the tests there are 22 lines
  that read an entry of a bank into a name, and one of these entries is a
  number. By reading, none of the names is an argument or an input, and each
  line gives the name its first value or a named tuple with the fields that
  it has there. They are built as before.

### An assignment to the name of an argument is refused where the build does not know the fields of the caller's value

An update of a state that gives the name of its argument a named tuple
writes the caller's value, as `reset!(stats)` does with the line
`r = (; mu=0.0, n=r.n)` in `reset!(r)`. For that the build has to know the
fields of the caller's value. It knows them of an input from its example,
and of any other value from `hints`. It knows none of a named tuple that an
equation of the state gets from a function, as in `stats = moments_of(x)`.
A run of 0.1.96 built the line there too, with another meaning: the name of
the argument stood for a named tuple of the update's own from the assignment
on, and `stats` stayed as it was, without a word.
With `hints=(; stats=(; mu=0.0, n=0.0))` the same text wrote `stats`. So one
text had two results, by whether `hints` named the caller's quantity.

- **Breaking: the assignment is refused when the method is built, where
  the update reads the name after it.** The words name the caller's
  quantity: "`r = ...` in `reset!` gives a named tuple with the fields
  (:mu, :n) to `r`, an argument that was told `stats`. The build does not
  know that the value there is a named tuple with these fields, so `r`
  would stand for a named tuple of the update's own, and the caller's
  value would stay as it is. Say which fields `stats` has with `hints`, as
  in `hints=(; stats=(; field=0.0))`, or give the new value a name of its
  own".
  - With `hints` for the caller's quantity the text is built and writes
    the caller's value, as before.
  - The example of an input that has only the name in common with the value
    is not taken for it, also where it is a named tuple with these fields:
    the caller's value may have one more, which would be gone without a word.
    An example is a state with an input `result`, and the value that a method
    returns, which the build calls `result` too.
  - **The same where the call leaves the argument out and its default names
    the value,** as `reset!()` does for `reset!(; r=stats)`. With `hints` for
    `stats` the line writes it. Without them, by reading its source, 0.1.96
    gave the argument a copy, and `stats` stayed as it was without a word. No
    text has the form: outside the tests Julia's parser finds no update with
    an argument whose default is a name. An update that gives such an argument
    a number has a copy of its own, as before.
  - The default can name another argument that the call leaves out as well,
    as in `reset!(; q=stats, r=q)`. Then `r` was told `stats` too, and the
    line is refused in the same words.
  - What to change: give `hints` for the quantity that the words name, or
    give the new value a name of its own, as in `mine = (; mu=0.0, n=r.n)`.
- **Fixed: a line that writes one field of an argument which the call
  leaves out writes the value that the default names.** With

  ```julia
  reset!(r=made) = begin
      r.mu = 0.0
      out = r.mu
  end
  ```

  and `made = moments_of(x)`, `reset!()` sets `made.mu` to 0.0, as
  `reset!(made)` does and as in plain Julia. By reading its source, 0.1.96
  gave the argument a copy where the build knows no fields of `made`: the
  line wrote the copy, and `made` stayed as it was without a word. With
  `hints` for `made` the same text wrote `made`.
  - The same where the update hands the argument to another one, which
    writes the field.
  - A line that writes the whole of the argument is no such line. A named
    tuple is refused there as above, also after a line that writes a field,
    and `r = 2 * r` for a number changes the copy, as before.
  - The same with the argument written out, where the update also changes
    what the value is made of. With `x += 1.0` and `q.mu = 0.0` in `move!(q)`,
    and `kept = moments_of(x)` among the equations, `move!(kept)` sets
    `kept.mu` to 0.0. By reading its source, 0.1.96 held the argument in a
    copy there where the build knows no fields of `kept`, and the line wrote
    the copy.
  - **Breaking: a method without `!` that calls such an update is refused,**
    as it is with `hints`: "the method `peeks` writes `made`".
  - **What to make again:** results of a method that leaves out such an
    argument, where `hints` does not name the value.
  - No text has the form. Outside the tests Julia's parser finds no update
    with an argument whose default is a name.
- **Fixed: an update keeps what it was told where it writes the value by
  another name.** With `made.mu = 0.0` and `out = a.mu` in `keeps!(a)`, and
  `made = moments_of(x)`, the call `keeps!(made)` gives `out` the `mu` that
  `made` had at the call, as it does with `hints` for `made`. By reading its
  source, 0.1.96 gave 0.0 where the build knows no fields of `made`.
  - The other name can be that of a second argument, as in `both!(a, r)` with
    `r.mu = 0.0` and the call `both!(made, made)`, or the argument of an
    update that is called there, as in `clear!(made)` and `clear!(made.part)`.
  - The same for a value with fields that is no named tuple, as a Cholesky
    factor, with `hints` and without. A line that writes a field of it under
    the argument's own name writes the caller's, as before.
  - **Breaking: a method without `!` that hands a part of such a value to an
    update which writes it is refused,** as it is with `hints`: "the method
    `clears_part` writes `nest`".
  - **What to make again:** results of an update that is told a value and
    writes a field of it by another name, where `hints` does not name the
    value.
  - No text has the form. Outside the tests Julia's parser finds 7 updates
    with an argument that write a field of a name which is none of their
    arguments. By reading, none of them is told the value that it writes.
- **Fixed: a draw from an argument moves the caller's stream, and no copy of
  it, where the build does not know the fields at the call.** With
  `x += randn(r)` in `kick!(r)` and `made = stream_at(n)`, `kick!(made)` moves
  `made`, and so does `kick!()` where the default of `r` names `made`. The
  build asks the equation of `made` at the call, as for `copy!` below.
  - An update that is told `made` and draws from it by another name keeps the
    stream that it was told: `a.counter` is the counter before the draw. By
    reading its source, 0.1.96 gave the counter after it, once a line of the
    update had found that `made` is a stream, as `copy!(kept, a)` does.
  - The build cannot ask a function of `bindings`. Then the update has a copy.
    Where a line of the update says after the call that this is a stream, as
    `noted = r` does for a stream `noted`, the draw is refused: "`randn(rng)` in
    `kick!` draws from an argument that holds a copy of `made`. The build did
    not know the fields of `made` where the update was called, so the caller's
    stream would stay where it is. Say which fields `made` has with `hints`".
    With `hints=(; made=random_stream(0))` it is built.
  - The same for a field of a named tuple that a default names. With
    `x += randn(p.rng)` in `kick!(; p=pair)` and `pair = (; rng=made, n)` the
    draw moves `pair.rng` where the equation of `made` says its fields. Where
    only a later line of the text says them, the draw is refused, with
    `pair_rng` for the field, the name by which `hints` takes it. By reading
    its source, 0.1.96 refused the first text as it stands ("this step was
    given none"). With a line as `noted = p.rng` before the draw, in both, it
    moved a copy, and `pair.rng` stayed where it was without a word.
  - A default can name another argument, as in `kick!(q; r=q)`. `r` and `q` are
    two names of one value then, also where the call made the value, as in
    `kick!(copy(made))`. So a draw from a copy is refused there too, and
    `copy!(r, other)` as in the next entry.
  - The call can leave out that other argument as well, as `kick!()` does for
    `kick!(; q=made, r=q)` and for `kick!(; p=pair, r=p.rng)`. Then `r` is
    told `made` or `pair.rng` too, and a draw from a copy is refused.
  - A default that stands before another one can say what a value is, as that
    of `u` in `kick!(; u=learn(made), p=pair)` does. The copy of `p` is one all
    the same, and a draw from it is refused.
  - **Breaking: a method without `!` that draws from an argument and assigns
    its name is refused,** as it is with `hints`: "`r = ...` in `noise` gives
    another value to the name of an argument that holds a named tuple or a
    stream". Such a method has the name to itself and starts it with a copy.
    By reading its source, 0.1.96 moved that copy where a line before the draw
    had found that `made` is a stream. A draw after a line as `r = other` is
    from the method's own stream, and is built. What to change: give the new
    value a name of its own, as in `mine = (; r..., field=value)`. No text has
    the form: outside the tests Julia's parser finds no method of a state that
    assigns the name of an argument.
  - An arm that the build leaves out can draw from an argument that holds a
    number. The update has a copy of the number, as before.
  - No text has the form. Outside the tests Julia's parser finds 12 draws from
    a stream, and each is from an input or from an argument that the caller of
    the method gives.
- **Breaking: `copy!(r, other)` writes the named tuple that the update was
  told, also where the build does not know its fields at the call.** With

  ```julia
  onto!(r, other) = begin
      copy!(r, other)
      out = r.mu
  end
  ```

  and `made = moments_of(x)`, `onto!(made, spare)` gives `made` the fields of
  `spare`. With `hints` for `made` it did so before. Without them, by reading
  its source, 0.1.96 held the argument in a copy: the line wrote the copy, and
  `made` stayed as it was without a word. The same where the call leaves the
  argument out and its default names `made`.
  - The build asks the equation of `made` for its fields at the call. It
    cannot ask a function of `bindings`. Then the update has a copy, and the
    text is refused at the end of the build if the value is a named tuple:
    "`onto!` copies another value onto its argument `r`, which was told
    `made`. The build finds only at its end that this is a named tuple, with
    the fields (:mu, :n), so `r` would be a copy, and the caller's value
    would stay as it is. Say which fields `made` has with `hints`, as in
    `hints=(; made=(; field=0.0))`". With these `hints` it is built.
  - Where no later line reads the name `r`, 0.1.96 refused the copy already:
    "an argument that is a plain value in this call". Of the result of a
    function of `bindings` the build does not know that. The words now say so,
    and how `hints` give its fields.
  - An array or a number that an update is told is a copy of its own, as
    before, with `hints` and without. No text is refused for one.
  - `copy!` between a value of unknown fields and a named tuple of which the
    build holds each field, as `copy!(r, (; mu=5.0, n=6.0))`, was refused with
    names of the build ("incompatible reactive copy fields"). It is built
    where the equation says the fields. Where it does not, the words name the
    line and the way out, which is `hints` for the value.
  - An update that is told `made` keeps what it was told where a line of it
    finds the fields, as `copy!(stats, a)` does, and a later line calls an
    update that writes `made` by the default of an argument. Without `hints`
    it has a copy of `made` then.
  - **After such a line `a = (; mu=0.0, n=1.0)` is refused** for an argument
    `a`, since it would write the copy. The words are "an argument that holds
    a copy of `made`. The build did not know the fields of `made` where the
    update was called", with `hints` as the way out. With `hints` for `made`
    the line writes `made`.
  - **A method without `!` that writes a field of an argument which the call
    leaves out is refused,** as it is with `hints`: "the method `peeks` writes
    `made`, which its argument `r` names by default". Without `hints` it wrote
    a copy. So a text that is right is refused now, where the method means a
    value of its own. What to change: give that value a name, as in
    `mine = (; mu=0.0, n=r.n)`.
  - **What to make again:** results of an update that copies onto a named
    tuple which it is told, where `hints` does not name the caller's value.
  - No text outside the tests has one of these forms. Julia's parser finds 16
    methods that call `copy!` on the whole of an argument, beside those of this
    section, four of them in `src`. By reading, the package tells these four a
    point whose fields the build knows. It finds no method without `!` that
    writes a field of an argument with a default, and no text outside the tests
    of this point with the line that is refused after a copy.
- **Breaking: a method without `!` that writes a field of an argument and
  assigns its name later is refused, also where the build does not know the
  fields at the call.** With

  ```julia
  halved(r) = begin
      r.mu = 0.0
      low = r.mu
      r = (; mu=1.0, n=1.0)
      return low + r.mu
  end
  ```

  and `made = moments_of(x)`, `halved(made)` is refused as it is with `hints`
  for `made`: "`r = ...` in `halved` gives another value to the name of an
  argument that holds a named tuple or a stream". Such a method has the name to
  itself and starts it with a copy. By reading its source, 0.1.96 wrote the
  copy, and `made.mu` stayed as it was without a word.
  - The same for `copy!(r, other)` and `r .= other`, for an update that writes
    a field of what it is told and that the method hands `r` to, and where the
    call leaves `r` out and its default names `made`. Whether the whole of `r`
    is a named tuple can come out at the end of the build alone, and then the
    text is refused there.
  - The same for an update that gives its argument another value, as
    `a = (; mu=0.0, n=a.n)` in `empty_it!(a)` does. After a line by which the
    build knows the fields of `r`, as `copy!(kept, r)`, the method hands its
    copy itself to `empty_it!(r)`.
  - The same for a value with fields that is no named tuple, as a Cholesky
    factor, with `hints` and without: `r.factors = 2 * r.factors` and then
    `r = cholesky(B)`. The build knows what the value is there, and says "gives
    another value to the name of an argument of which the method writes a
    field". By reading its source, 0.1.96 left the caller's factor as it was
    without a word. What to change: give the new value a name of its own, and
    name the method with `!` if it is to change what it is given.
  - A write after a line that gives the name another value is to the method's
    own, and is built as before: `r = moments_of(r.n)` and then `r.mu = 0.0`.
    After an `if` that the run decides both arms have to give it one, and after
    a loop the name counts as the copy again.
  - An array that such a method is told is a copy of its own, as before:
    `r[1] = 0.0` writes the copy, and so does `copy!(r, other)`.
  - What to change: give the new value a name of its own, as in
    `mine = (; r..., mu=0.0)`. No text has the form, as in the point above on
    the draw.
- **Breaking: `r = step(r)` is refused where the build did not know at the
  call that the argument `r` is a named tuple.** With

  ```julia
  moved!(r) = begin
      r = moments_of(r.mu)
      out = r.mu
  end
  ```

  and `made = moments_of(x)`, `moved!(made)` writes `made` where `hints` says
  its fields. Without `hints`, by reading its source, 0.1.96 held the argument
  in a copy: the line wrote the copy, and `made` stayed as it was without a
  word. The build cannot tell at the call whether `made` is a number, for
  which the copy is right. It knows at its end, and refuses the text then:
  "`moved!` gives another value to its argument `r`, which was told `made`.
  That is a named tuple with the fields (:mu, :n), and the build did not know
  them where the update was called, so `r` would be a copy, and the caller's
  value would stay as it is. Say which fields `made` has with `hints`, as in
  `hints=(; made=(; field=0.0))`, or give the new value a name of its own".
  - The same for each line that gives the name another value and writes no
    named tuple itself: `r = other`, a line under a condition, and one behind
    a line that has found the fields, as in `copy!(stats, a)` and `a = b`. The
    same where the call leaves the argument out and its default names the
    value.
  - In a free update such a line is refused with `hints` too, since the update
    has the name to itself. Without `hints` it was built. Now it is refused in
    both, and the words name `copy!(r, ...)` and `r.field = value` besides.
  - `r = 2 * r` for a number or an array changes a copy, as before, with
    `hints` and without. A line in an arm that the build leaves out is not
    asked. Nor is a method without `!`, which changes nothing that it is given.
  - No text has the form. The assignments to the name of an argument outside
    the tests are the 14 that are counted at the end of this section, and all
    assign numbers.
- **Breaking: a free update that writes a field of an argument, or draws from
  it, and assigns its name as well is refused, also where the build does not
  know the fields at the call.** With

  ```julia
  @kernel moves_free!(t, a) = begin
      a.mu = 0.0
      low = a.mu
      a = moments_of(5.0)
      t.out = low + a.mu
  end
  ```

  and `made = moments_of(x)`, `moves_free!(__self__, made)` is refused as it is
  with `hints` for `made`: "`a = ...` in `moves_free!` gives another value to
  `a`, an argument that was told a named tuple or a stream. A free update has
  every name that it assigns to itself, so the caller's value would stay as it
  is". By reading its source, 0.1.96 wrote the update's copy, and `made.mu`
  stayed as it was without a word.
  - The same for `a = t.stats` after the write, for another update that writes a
    field of what it is told and that is handed `a`, for a draw from `a` before
    the line or after it, and where the call leaves `a` out and its default
    names the value.
  - The same for a value with fields that is no named tuple, as a Cholesky
    factor, with `hints` and without: `r.factors = 2 * r.factors` and then
    `r = cholesky(B)`. The words are "an argument of which the update writes a
    field" there. By reading its source, 0.1.96 left the caller's factor as it
    was without a word.
  - What to change: give the new value a name of its own, as `mine`, or write
    `copy!(a, ...)`.
  - No text has the form. Outside the tests Julia's parser finds five updates
    that assign the name of an argument and also write a field of it, draw from
    it or hand it to a call that ends in `!`, all in `src/mclmc.jl`. Each hands
    it on and does neither of the other two. What it hands on is a number, a
    step size or a length, and no update there writes a field of it.
- **Breaking: `r = (; mu=0.0, n=r.n)` in a free update is refused too.** A free
  update has every name that it assigns to itself, so there the caller's
  value stays as it is in any case, and the section on someone else's
  named tuple refuses the line for one whose fields the build knows. Where it knows none, the
  words are those above up to "these fields", and go on: "A free update
  has every name that it assigns to itself, so the caller's value would
  stay as it is. Say which fields `stats` has with `hints`, as in
  `hints=(; stats=(; field=0.0))`, and write `copy!(r, ...)` or assign the
  fields that change, as in `r.field = value`; or give the new value a
  name of its own". The same where a line of the free update has found the
  fields before, as `copy!(t.stats, r)` does, and where the call leaves the
  argument out and its default names the value. Without the refusal both
  were built, where `hints` for the value had the line refused.
- **A named tuple that the call itself made takes any fields, whether or
  not the build knows them.** The call makes the value where its argument
  is no name: a named tuple that is written in the call, a copy, or what a
  function returns, as in `widen!((; mu=5.0, n=3.0))`, `widen!(copy(stats))`
  and `widen!(moved_mean(stats))`. Nobody else holds a named tuple that is
  written in the call or a copy, so no caller's value stays as it was. What
  a function returned can be the caller's own, and is refused then where the
  update writes it. By reading its source, 0.1.96 built an
  update that gives the name of its argument other fields where the build
  knew no fields of the value, as for what a function returns. Where the
  build knew them, 0.1.96 did not build the text. For one value, as the
  copy of a named tuple that stands as one value, it refused in the words
  of an argument that was told a named tuple. For a record, as the literal,
  it stopped where the text read the new field ("no reactive field extra
  declared by the state kernel"). The section on someone else's named tuple
  asks the same of a record as of one value, and would refuse both. Now the
  first two calls are built, and the third in a free update. In an update of
  a state the third is refused: what `moved_mean` returns has the type of
  `stats`, so it can be `stats` itself. The section "A function `f!` can be
  given what its own line makes" has the rule, and `widen!(moments(x))` for a
  number `x` is built. The name of the argument stands for a named tuple
  of the update's own from the assignment on, as in plain Julia: with
  `r = (; mu=r.mu + 1.0, n=r.n, extra=1.0)` and `out = r.mu + r.extra` in
  `widen!(r)`, the first call above gives 7.0.
  - The same in a free update. The section on someone else's named tuple
    refuses a free update that assigns the name of an argument which holds
    a named tuple, since the caller's value would stay as it is, and 0.1.96 refused it for a
    record in other words. A named tuple that the call made has no caller,
    and the free update is built.
  - The build is told which arguments a call made itself, so it knows
    such a value for what it is, and not by having no fields for it. A
    named tuple with a value of the run in it is the caller's under a name
    of the text: after `named = (; mu=5.0, n=3.0)` the call
    `widen!(named)` is refused as before.
  - The build knows this for one call. An update that hands the value on
    by the name of its argument holds it, and the update that it calls is
    asked as for any caller's value. So is the routine under a layer that
    hands its argument on to `next`.
  - **Breaking:** which named tuple the name stands for is decided when
    the method is built. Under a condition or in a loop that the run
    decides, a line that gives the name other fields is refused where the
    build knows the fields of the value: "`r = ...` in `widen_if!` gives
    `r` a named tuple with other fields under a condition or in a loop
    that the run decides, and which fields `r` has is decided when the
    method is built; assign it before the condition or the loop, or give
    the new value a name of its own". By reading its source, 0.1.96
    refused that text for one value, as the copy, in the words of an
    argument that was told a named tuple. For a record, as the literal in
    `widen_if!((; mu=5.0, n=3.0))`, it built the text where the update
    reads no new field after the line, as `out = r.mu` in `widen_if!`: it
    wrote the fields that both have where the run took the line, which is
    the `out` of plain Julia there. So that one is a text which 0.1.96
    built and this version refuses. Under a condition the update is
    refused whoever calls it: handed a name, the same text would leave the
    named tuple that the caller holds as it was, and handed a value that
    the call made, the name would stand for another named tuple from the
    line on, whichever way the run goes. The next point is of a value
    whose fields the build does not know.
  - With the same fields the line is no other named tuple for the name,
    and it is not refused under a condition: the fields of the value that
    the call made are written where the run takes the line. The same in an
    update of a state and in a free update, for the literal and for the
    copy.
  - Where nothing in the update reads the name after the line, the older
    refusal speaks for the literal and the copy as it does for what a
    function returns: "`clear!` assigns `r`, the name of one of its
    arguments", "and nothing else in it reads `r` after that". The same
    where the new named tuple differs from the one that the call made in
    what is fixed when the method is built, as `on=false` for the
    `on=table.on` of a table of `constants`. With the fields that the value
    has, the line writes the value that the call made, as before.
  - No text has the form. Outside the tests Julia's parser finds no call
    of an update with a named tuple written in the call or a copy made in
    it, and no update there gives the name of an argument a named tuple.
- **Breaking: under a condition or in a loop that the run decides, the
  name of an argument that the call itself made takes no named tuple
  where the build knows no fields of the value.** With

  ```julia
  reset_if!(r) = begin
      if x > 0
          r = (; mu=0.0, n=r.n)
      end
      out = r.mu
  end
  ```

  and the call `reset_if!(moved_mean(stats))`, the name `r` comes to stand
  for a named tuple of the update's own when the method is built,
  whichever way the run goes. After the `if`, `r.mu` is a field of that
  named tuple, which has no value where the run did not make the
  assignment. Plain Julia gives the `mu` of what `moved_mean` returned
  there. By reading its source, 0.1.96 refuses the text too, in the words
  that a run of it gave for a text of this form in the next section and that
  name no line. It builds the line
  in a loop, and under a condition where nothing outside reads the name;
  the next section says what these two give, and that the second is right
  and refused as a stopgap. No run of 0.1.96 is on record
  for this section's texts. Now the line is refused in all of
  them when the method is built, in an update of a state and in a free
  update: "`r = ...` in `reset_if!` gives `r` a named tuple under
  a condition or in a loop that the run decides. The build knows no fields
  of the value that `r` has there, so `r` stands for a named tuple of the
  update's own from that line on, and which fields `r` has is decided when
  the method is built; assign it before the condition or the loop, or give
  the new value a name of its own".
  - What to change: assign the name before the condition or the loop, or
    give the new value a name of its own and read that.
  - No text has the form. Outside the tests no update gives the name of an
    argument a named tuple, and Julia's parser finds six lines there that
    give any name a named tuple under a condition or in a loop, with two in
    an arm of `c ? a : b`, none of them the name of an argument. In the tests it finds no such line for
    an argument that a call made, beside the tests of this point and of
    the one before.
- What stays as it was.
  - A line after which nothing in the update reads the name keeps the
    refusal that it had: "assigns `r`, the name of one of its arguments",
    "and nothing else in it reads `r` after that".
  - A method of a state without `!` changes nothing that it is given, and
    is not asked.
  - A caller's value that the build knows to be no named tuple, as a
    number with an example, is handed over in a copy as before.
- Julia's parser finds 14 assignments to the name of an argument in the
  methods of states and the free updates outside the tests. All are in
  five free updates of `src/mclmc.jl`, and all assign numbers, so no text
  outside the tests is refused. In the tests it finds 172 beside seven of the
  form `r += 1.0`, of which 67 give the name a named tuple that is written
  in the line. By reading, those among them that give a named tuple to an
  argument that is told a caller's value whose fields the build does not know
  are in tests that this version adds: for this section, for the entries of a
  bank, and for a step in which the build finds the fields.

### A text draws from a stream that it has made itself

With `stream_at(n) = (; key=n + 4, counter=n)` a text can make a stream of its
own, as in `made = stream_at(n)`.

- **Fixed: `x = randn(made)` is built without `hints`.** By reading its source,
  0.1.96 refused it: "`randn(rng)` draws from a stream, and this step was given
  none". The build now asks once more what `stream_at` gives. The same for every
  other draw, for a second name of the stream, and for a draw under a condition
  or in a loop.
  - A method without `!` can make such a stream and draw from it, and so can the
    text of an extension. Such a draw leaves every other stream where it is.
  - A free update can too. There 0.1.96 refused the draw with `hints` as well.
    Not repaired: where such a stream has more fields than `key` and `counter`,
    a free update that reads one of them after the draw is refused with "has no
    field". Read it before the draw.
- **The words are new where the build cannot know what the value is,** as for a
  function of `bindings`. They name the value and what `hints` takes: "the build
  does not know what `made` holds. Say that it is one with `hints`, as in
  `hints=(; made=random_stream(0))`".
- What stays as it was: a draw from a number is refused in the words of 0.1.96.

### A named tuple that only an update of a held state makes

Where the text of a state has `a = seeds(x)` and `b = seeds(x)`, and
`seed!(x) = begin pair = (; low=x, high=2 * x) end` is an update of `seeds`,
`a.pair` is a name without a value until `seed!(a, x)` stands in the text.

- **Breaking: a method that reads `b.pair` after `copy!(b, a)` is refused where
  only `a` had the named tuple by then.** The same for `b = a`, for `b.pair` as
  an output, and for a copy in a loop that stands above the first `seed!(a, x)`.
  The words are "a copy leaves out the field `b_pair`, which is read or returned
  after it", as for a field that holds one value.
  - By reading its source, 0.1.96 built these where `hints` gave the fields of
    `a_pair` and `b_pair` and `b.pair` had a value above the copy: it left the
    field out, and `b.pair` kept that value without a word. **Make such results
    again.** Where `b.pair` had no value on one way to the read, it said "source
    b_pair is read before it is assigned". Without `hints` it stopped with
    "cannot infer sampler layout for b_pair". Where a function gives `b` its
    named tuple, as in `pair = moments_of(x)`, it built the method without
    `hints` too, and `b.pair` kept its value in the same way.
  - What to change: give both states the named tuple above the first copy, as
    with `seed!(b, x)`, and leave out the `hints` for it. The copy then takes
    the field. With the `hints`, a copy in an arm can still be refused as
    before, in the words "validity of a_pair depends on the incoming path".
  - A method that does not read the field after the copy, or gives it another
    value first, is built as before. `b.pair.high = 7.0` gives one field a value
    and not `b.pair`: with `low` as it was, a read of `b.pair` whole is refused.
- **Breaking: a method is refused where such a field goes on through a second
  copy and is read there,** also a field that holds one value. With an update
  `note!(x) = begin seen = x end` of the held states these are:
  - a try that is taken back, with `saved = a`, `note!(a, x + i)` and
    `copy!(a, saved)` in a loop, and `a.seen` read in the round after it;
  - `copy!(b, a)` and `copy!(c, b)`, and `c.seen` read after them.
  - By reading its source, 0.1.96 built both. With a named tuple from
    `(; ...)` it needed `hints` for that. `a.seen` was the value of the last
    try, and `c.seen` the one from before the copies, without a word. **Make
    such results again.** Where `a.seen` is read behind the loop alone, it was
    refused as "read before it is assigned".
  - What to change: give the field a value above the first copy, as with
    `note!(a, x)` above the loop, and with `note!(b, x)`.
- **Breaking: such a copy is refused where the two named tuples have other
  fields, or one of the two is a number or a value whose fields the build does
  not know.** 0.1.96 left the field out where nothing read it. The words are
  "incompatible reactive fields" and "incompatible reactive copy fields". Copy
  the other fields one by one, or say with `hints` which fields the value has.
- **New: a holder reads the named tuple one state further in too.** With
  `m = holder(x)`, where that state holds `inner = seeds(x)`, `m.inner.pair.high`
  can be read and written after the update, `copy!` and `snap = m` take it, and
  an update that is told `m` reads it. 0.1.96 needed `hints` for `m_inner_pair`.
- The package copies phase points and named tuples inside the text of one state,
  and no held state onto another.

### A write to a field of a Cholesky factor is one to the factor that the update was given

A value with fields that is no named tuple, as `F = cholesky(Symmetric(A))`, is
written by its fields as in Julia: `r.factors .= v` writes the matrix that the
caller's factor holds.

- **Fixed: an argument whose default names a factor writes that factor.** With
  `rescale!(; r=F) = begin r.factors .= 2 .* A end` the call `rescale!()` writes
  `F.factors`, as `rescale!(F)` does. By reading its source, 0.1.96 wrote a copy
  without a word. It needed `hints` for `F_factors` only where a line reads
  `F.factors`. Where the line of the update reads the field too, as
  `2 .* r.factors`, 0.1.96 stopped with "cannot infer sampler layout".
  - The same for a free update with `r=s.F`, and for an update that hands `r`
    on to another one.
  - What to make again: results of an update that is called without such an
    argument and only writes the field.
- **Breaking: a field of a factor is written only where the factor has one name
  in the method.** In Julia the `q` of `q = F` and the `a` of `(; a=F)` are the
  factor `F`. In the build a second name holds a copy, as for arrays, so the
  write reached one of the two. With `q = F` and `rescale!(q)`, a read of
  `F.factors` had the old matrix without a word. The words are "the method
  writes `.factors` of `q`, a Cholesky{Float64, Matrix{Float64}}, and another
  name can have the same value".
  - A second name is what a line, an argument or another equation computes from
    the factor, by whatever function, and that can hold a factor: `q = F`,
    `q, y = F, x`, `r = (; a=F)`, `rescale_in!((; a=F))`, `ifelse(c, F, G)`,
    `G = same(F)`, `held = Box(F)` and `list = [F, G]`, also as
    `copy([F, G])`, which holds the same factors. So is the field of a named
    tuple that a line gives another field's value, as in `r = (; r..., b=r.a)`,
    and a name for the matrix of the factor or for a view of it, as
    `M = F.factors` and `U = F.U`. The same where a held state has the factor
    and an update that is told `F` reads it.
  - By reading its source, 0.1.96 built these texts where `hints` gave the
    fields, as `F_factors` and `q_factors`. What it read under the other name
    was the value from before the write. **Make results of such an update
    again.** Without `hints` it stopped: with "cannot infer sampler layout"
    where the factor comes from an equation, and with "no reactive fields
    declared for F (accessed .factors)" where `F` is an input.
  - The same for `q = F` that is written and read by `q` alone. The read had
    Julia's value there, but the `F` of the state kept the old matrix, so the
    next update was wrong. **Make results of such an update again.** `F = G`,
    written and read by `F` alone, does this to `G`, and `r = (; a=F)`, written
    and read by `r.a` alone, to `F`.
  - The order of the lines is not asked. So a text is refused too where nobody
    reads the other name after the write, and there 0.1.96 had Julia's value:
    `q = F`, `n = (; F, b=1.0)` or `M = F.factors` with a write to `F.factors`,
    where `q`, `n.F` and `M` are read before it or not at all, and
    `both!(F, F)` with `r.factors .= 3 .* s.factors`.
  - What to change: write the field under the name that has the value itself, as
    in `F.factors .= 2 .* F.factors`, and give an update that value, as in
    `rescale!(F)`. For a factor of its own, take a copy in a line, as in
    `q = copy(F)`, and then write `q.factors` or call `rescale!(q)`. A copy
    inside a named tuple is refused, as in `rescale_in!((; a=copy(F)))`,
    `r = (; a=copy(F))` and `r = (; r..., b=copy(r.a))`.
  - A function that is given `F` or a matrix can hand on what it is given, so
    `G = fresh(F)` and `F = made(A)` are refused beside a write to a field, also
    where the function makes a new factor. Known to make one are `cholesky(...)`
    and the copies. The copy goes on a line of its own here too: `q = copy(G)`.
    The same for a function of your own that is given `F` and returns a plain
    array, as in `v = solve_with(F, v)`, since the build cannot know that it
    does not hand on the matrix. The way out is `q = copy(F)`, and the write to
    `q`.
  - `copy` is a way out for a factorization and for an array of numbers. For any
    other value take `q = deepcopy(F)`: the `copy` of a list, a `Dict` or a
    `struct` of your own can hold what the value held. Take it too for an SVD,
    of which Julia has no `copy`, and for a write to `q.piv` of a pivoted
    Cholesky factor, which Julia's `copy` shares with `F`. The words of the
    refusal name the one that fits. They name none for a factorization that is
    no type of `LinearAlgebra`: the `copy` of a sparse LU factor keeps its
    arrays, and `deepcopy` does not copy what it holds in C. Let a function of
    your own make the new value there, as in `F = changed(F)`.
  - Built as before: `rescale!(F)`, an argument left out whose default is `F`,
    `both!(F, G)`, a write to `n.F.factors` of an input `n`, and beside a write
    what holds no factor, as `2 .* F.factors` and `logdet(F)`.
  - The same for any other value with fields that is no named tuple, as an SVD
    that a function returns, or `V = Symmetric(v)` with `V.data .= ...`. There
    `v` is the other name, and a read of `v` had the old matrix in 0.1.96.
  - Not refused, by the source: two forms that lose a write as in 0.1.96. The
    matrix alone, written under a name of its own, as `M = F.factors` and
    `M .= 2 .* M`. And two updates of which one has `q = F` and the other writes
    `q.factors`: `F` keeps the old matrix, since a second name holds a copy, as
    for arrays.
  - No text has the form. Julia's parser finds no line outside the tests that
    writes a field of a factor.
- **Breaking: a method without `!` that writes a field of a factor is refused,**
  as it is for a field of a named tuple. With `r.factors = 2 * r.factors` in
  `rescaled(r)` and `out = rescaled(F)` the words are "the method `rescaled`
  writes `F_factors`, which this call gives it as `r`".
  - By reading its source, 0.1.96 built the text where `hints` gave
    `F_factors`, and the call changed `F`. Without them it stopped with "cannot
    infer sampler layout".
  - What to change: name the method with `!`, or give the new matrix a name of
    its own, as in `scaled = 2 * r.factors`.
  - No text has the form. Julia's parser finds no line outside the tests that
    writes a field of a factor.
- **Breaking: an update that writes a field of a factor gives the name of that
  argument no other value.** With `r.factors .= 2 .* A` and
  `r = cholesky(Symmetric(2 * A))` in `renew!(r)`, Julia writes the matrix of
  the caller's `F`, and only the name `r` has the new factor. The words are
  "`r = ...` in `renew!` gives another value to `r`, an argument of which the
  update writes a field".
  - By reading its source, 0.1.96 built the text, and the write to the field was
    lost without a word. It needed `hints` for `F_factors` where the call gives
    the argument, and where a line reads `F.factors`.
  - What to change: give the new factor a name of its own, as in
    `mine = cholesky(Symmetric(2 * A))`.
  - An update that writes no field of `r` can give the name another factor, as
    before. No text has the form.
- **Breaking: nor does such an update change what the argument stands for in
  another way.** In `renew!(r)`, called as `renew!(F)`, the argument `r` stands
  for `F` in the whole update. In Julia it is the factor of the call, whatever
  happens to `F`. So these are refused beside `r.factors .= 2 .* A`:
  - A line `F = cholesky(Symmetric(2 * A))`. The words are "`renew!` writes a
    field of its argument `r` and gives `F` another value".
  - A line `A = 3 * A` where the state has `F = cholesky(Symmetric(A))`: "`renew!`
    writes a field of its argument `r` and changes `A`, from which `F` follows".
  - The same in either order, under a condition, with `s.F = ...` in an update
    that is handed the state, in another update that `renew!` calls, and in a
    call that is the default of an argument after `r`. An argument whose default
    names `r`, as in `renew!(r; t=anew!(), q=r)`, is the factor of the call too.
  - By reading its source, 0.1.96 built these texts and had Julia's value for
    `r.factors`, since `r` was a copy. It needed the same `hints`. Under a
    condition that does not hold, the write to the field was lost.
  - What to change: do it after the call, as in `renew!(F)` and then
    `F = cholesky(Symmetric(2 * A))`.
  - An update that writes no field of `r` can do all of this, as before. No text
    has the form. Julia's parser finds no line outside the tests that writes a
    field of a factor.
- **Breaking: a write to `F.U`, `F.L` or `F.UL` of a Cholesky factor is
  refused.** They are no fields: the factor computes them from `factors`. In
  Julia `F.U .= 2 .* F.U` writes the matrix of `F = cholesky(Symmetric(A))`,
  since `F.U` is a view of it. The build has a value of its own for `F.U`, so the
  matrix stayed as it was, and a later read of `F.factors` had the old one
  without a word. The words are "the method writes `.U` of `F`, which is no
  field".
  - 0.1.96 built the text where `hints` gave `F_factors`, and `F_U` for a line
    that reads it, and it lost the write. Without them it stopped with "cannot
    infer sampler layout". **Make results of such an update again.**
  - What to change: write the field, as in `F.factors .= 2 .* F.factors`, and
    read the field after it, as in `UpperTriangular(F.factors)`. A read of `F.U`
    after a write to a field is refused as before. `factors` is the whole
    matrix, and the factor reads one triangle of it, here the upper one: the
    line above changes the other one too.
  - Refused as well: an update that writes `F.U` and reads nothing but `F.U`
    after it, and a write into a part of it, as `F.U.data .= v`.
  - No text has the form. Julia's parser finds no line outside the tests that
    writes `.U`, `.L` or `.UL`.
- **Breaking: the same holds for a value of which only the name is that of an
  input.** This is a value that a function `f` gives, one of `bindings` or of
  your own, without an example in `hints`. In an update that is written outside
  the state that is `r = f(s.A)`, where the caller has an input `r`. What a
  method without `!` returns, as `gives(A) = f(A)` does, has the name `result`.
  The example of the input says nothing of the value, so the build asks Julia for
  the type that `f` returns. A write is built to a field that this type has, for
  a named tuple directly and for any other value in a copy, `q = copy(r)`, or
  `q = deepcopy(r)` for an SVD, as above. It is refused:
  - to a property that is no field, as `r.U` of a Cholesky factor, `r.V` of an
    SVD or `r.p` of a pivoted Cholesky factor, or into a part of one, as
    `r.U.data`;
  - to one of two fields of which one has a type that holds the array type of the
    other, where the update uses both, as `H` and `factors` of a Hessenberg
    factor ("whose two fields can share memory"). Any other two fields are taken
    for separate arrays, as all fields of a named tuple are;
  - to any property, where the build finds no type for `r` ("the build does not
    know what `r` is"). It finds none where Julia infers none, and where two lines
    or the arms of a choice give `r` two types. There are also calls that Julia
    could answer and the build does not ask about, as those of a function that is
    written or computed in the call: `r = (x -> f(x))(s.A)` and
    `r = makers[1](s.A)`.
  - 0.1.96 built these where the example of the input is a named tuple with such
    fields, and refused them else. For a factor it lost the write, and so it did
    where a field is written and the property is read after it. **Make such
    results again.** For a named tuple of separate arrays its result was right, so
    the last of the three refuses texts that worked.
  - What to change: for a factor, take a copy in a line, as in `q = copy(r)`,
    or `q = deepcopy(r)` where Julia has no `copy` for it, write the fields of
    `q` and read them. Call the function by its name, as in
    `r = f(s.A)`. Where Julia infers no type for that, write `f` so that it
    does, as with `const Factor = typeof(svd(zeros(2, 2)))` and
    `f(A) = g(A)::Factor`. For a named tuple an example does as well: give the
    value a name that no input has, and `hints` an example by that name, as in
    `hints=(; drawn=(; U=zeros(2, 2), factors=zeros(2, 2)))`, or give an example of
    what the function returns, `hints=(; f=...)`.
  - `prepare_julia` holds the whole value against the example, by its source, as
    in 0.1.96. So the example needs the layout of what the function returns, and
    one that compiled Julia supports: named tuples, arrays, numbers and Cholesky
    factors of a dense matrix, but no SVD.
  - Not refused: three forms that, by the source, lose a write as in 0.1.96. A
    function can return another type for an input of another type in a later
    `run!`, since the build asks for the type at the examples. In a
    `deepcopy`, two fields of a `struct` of your own can be views of one matrix,
    as an `UpperTriangular` and a `LowerTriangular` of it. And there a
    `getproperty` of your own can compute a name that is a field as well.
  - No text has the form. Julia's parser finds one kernel outside the tests that
    writes a field of what a call gave, `y = copy(x)` in `src/metropolis.jl`,
    where `x` is a state.
- **New: the build knows the shape of a field of a factor.** `F.factors` needs
  no `hints` any more, and neither does the field of a copy that an update has
  of a factor, which no hint could name.
- **Fixed: `hints` can name the factor itself.** With `hints=(; F=cholesky(B))`
  every line with `F.factors` was refused: "no reactive fields declared for F".
  The text now gets the answer that it gets without that hint. The fields of an
  input that is a factor were refused in the same words, and are read and
  written now.
- What stays as it was: a factor of which a field was written is not read whole
  after that, as in `F \ v`. The build refuses it: "only a named tuple is made of
  its fields again".
- **What stays as it was, and was not said before: in an update, `=` gives a name
  an array of its own.** After `z = y`, or `r = (; a=y, b=y)`, a write into one of
  them, as `z .= 2 .* z`, `z[1] = 0.0` or `r.a .= 2 .* r.a`, does not reach the
  others, as it would in Julia, and no message says so. Write `z = copy(y)` where
  `z` is to have its own array, and write into `y` itself where both are to
  change. A `z = y` that is only read is right as it stands.

### What an extension writes is asked again once the build knows the fields, and a stream of its own is its own

With `lane = lane_at(n)` in a method, `lane_at(n) = (; key=n + 4, counter=n)`
and the point `after_lane!(; lane)`, the build does not know at the point that
`lane` is a stream, unless `hints` names it.

- **Breaking: an extension that draws from a stream of the method's is refused
  there too,** in the words that it has with `hints`. With
  `seen = randn(lane)` in `after_lane!(; lane)` they are "at the point
  `after_lane!` the observer `draws_from_lent` writes `lane_counter`, which is
  not its own".
  - The same for a layer in place of a routine that draws nothing, and for an
    update of a state that the extension holds, told `lane` or a stream that
    another state of the same extension keeps. Those words name the state that
    keeps it, as `keeper.inside.counter`.
  - What an extension writes is asked before its text is built, and once more
    after it where a line of the text can find the fields.
  - By reading its source, 0.1.96 refused such a draw with other words, "this
    step was given none", as long as no line before it had found the fields.
    After such a line the draw moved the method's stream without a word.
  - What to change: give the extension a stream of its own, as in
    `mine = lane_at(lane.counter)`, and draw from `mine`, in the text itself or
    in an update that is told it.
  - No text has the form. Julia's parser finds 2 texts outside the tests that
    listen at a point or replace a routine. Neither draws, and neither holds a
    state that does. The same holds for those of the tests, besides the ones
    written for this.
- **Fixed: an extension writes a field of its own named tuple or stream, also
  where the build holds that as one value.** With `mine = lane_at(lane.counter)`
  a draw from `mine` and `mine.counter += 1` are built. By reading its source,
  0.1.96 refused the line, and with `hints` the draw: "writes `mine_counter`,
  which is not its own". The same for a stream that a state of the extension
  keeps, and for one that the extension gives to one such state.
  - Two states that are both given `mine`, and an update of each draws from it
    or writes the same field, are refused as they are for any other value: "gives
    `mine` to two states that it holds, `one` and `two`".
  - Such a write under `only_saves_work` is refused as every assignment to a
    field of an extension is there.
- **Fixed: an update of a held state that gives a field of the state a named
  tuple can be called twice in an extension.** With
  `pair = (; low=v, high=2 * v)` in `note!(v)`, by reading its source, 0.1.96
  refused the second call: "writes `noting_pair_high` in its update `note!`,
  which is not its own".

### An argument that a layer's routine adds, assigns and does not read is refused

A layer puts a routine of its own in place of one that the method leaves
open, as `nuts.turns(u, v, rho) = ...` does. Its signature may add an
argument with a default, which the method's call leaves out. An update,
whose name ends in `!`, is refused where it assigns the name of an argument
and reads it nowhere after that. The name `turns` has no `!`, so by reading
its source 0.1.96 did not ask this text and built it, and the assignment
was lost without a word:

```julia
@kernel stricter() = begin
    nuts.turns(u, v, rho, factor=1.0) = begin
        factor = 2.0
        return next(u, v, rho)
    end
end
```

- **Breaking: such a routine is refused when the method is built.** The
  words are those for an update up to "and not the caller's value", and go
  on: "The method takes the result of a routine that stands in place of
  another, and no argument back. Read `factor` after that line, in the call
  of `next` or in what the routine returns, or leave the assignment out".
  - The same for `x[i] = v` and `copy!(x, v)` where `x` is such an argument.
  - What to change: read the name in the call of `next`, as in
    `next(u, v, factor .* rho)`, or in the result, or leave the assignment
    out. A right side that is a call of `next` or of an update stays as a
    call of its own, and the words show it. Where more would go with the
    assignment, as in `half, factor = rho / 2, 2.0`, they do not say to
    leave it out.
- **An argument that the method's call gives was refused before.** With
  `rho = 2 .* rho` the layer "writes `...` in `turns`, which is not its own
  and which the routine it replaces does not write", also where the routine
  reads `rho` afterwards. A changed value goes to `next` as an expression in
  its call, as in `next(u, v, 2 .* rho)`.
- **New words for a routine that `bindings` puts in place of another,** as
  one for `generalized_leapfrog!` of `riemannian_hmc`. Its name ends in `!`,
  so it was refused before, with the advice to return the value and let the
  caller take it. Its caller is the method's own text, so the words are now
  those above.
  - A line that computes the value with `next`, as
    `step_size = next(z; step_size, max_iterations, tolerance)`, is now the
    line that the words name. They named an assignment above it, which
    `next` reads.
  - The same line in a loop is no longer refused there: the next round hands
    `next` the value, and the routine that is replaced may keep it. In every
    other text `next` is a function as any other, and a sum that a loop
    makes with `total = next(total, xs[i])` and nothing reads is refused as
    before.
- Julia's parser finds no text that is newly refused, in this repository
  outside the tests of this section and in PreWarmupHMC. Of the 20 routines
  of layers and the 5 free routines that call `next` which stood here
  before, none adds an argument with a default, and none assigns the name
  of an argument.

### A copy between two named tuples of values takes the same fields, and a name that holds one takes another as in Julia or not at all

`copy!(to, from)`, `copy!!(to, from)` and `copyto!(to, from)` copy a named
tuple field by field, and so does `to = from` where `to` holds a named tuple
already. By reading its source, 0.1.96 copied the fields that both have
wherever one of the two has every field of the other. With fewer fields in
`from`, a field of `to` kept its value without a word, as a run of it did for
`copy!(stats, part)` below, and with more, a field of `from` was left out.
The samplers of this package copy so between
a phase point and a named tuple of some of its fields, as in
`copy!(z, left)`, and there the rest follows by the equations of the phase
point. Between two named tuples of values nothing follows, and a value was
written in part. This version tells the two apart. Where a line gives a
name another named tuple, the name stands for the new one where the update
owns the name, and the line is refused where it does not.

- **Breaking: between two named tuples of which neither is a state, a copy
  takes the same fields, in both directions.** The same for `copy!`,
  `copy!!` and `copyto!`, and whether the build holds a named tuple as one
  value or field by field. With `part = (; mu=0.0)` and `stats` with the
  fields `mu` and `n`, the copy is refused when the method is built:
  "`copy!(stats, part)` in `fewer!` copies between two named tuples that do
  not have the same fields: `stats` has the fields (:mu, :n) and `part` has
  (:mu,). The copy would leave (:n,) of `stats` as it is. Assign the fields
  that are meant one by one, as in `stats.mu = part.mu`". For
  `copy!(part, stats)` the words say "The copy would not take (:n,) of
  `stats`". A named tuple inside one is asked in the same way, as far down
  as the build knows the fields.
  - What to change: assign the fields that are meant, as in
    `stats.mu = part.mu`.
  - No text has the form. Outside the tests Julia's parser finds 34 copies
    by one of the three names in the texts of states and free updates. By
    reading, 13 are between two values with the same fields, and each of
    the other 21 has a phase point, or a group that names its results, on
    one side. In the tests it finds 69 beside the 18 in the three texts of
    this section's tests, the 31 in the tests of the section on an argument
    of which the build knows no fields, and the 47 in the tests of the section
    on a named tuple that only an update of a held state makes. Five of the 69
    are between two with other fields, and each of the five copies into a
    state that another state holds.
- **Where one of the two is a state, a copy takes the fields that both
  have, as before.** What an equation of `to` gives follows the copy. The
  other inputs of `to` stay as they are. A field that `to` lacks is not
  copied. A test holds each of the three in a small text of its own.
  - A state is here one of four: a state that the text holds, as in
    `gate = switched(...)`; a phase point, for which the method is given a
    kernel; a group that names results of such a kernel; and a named tuple
    of which the equations of the state give a field.
  - Every other named tuple is one of values: an input or an argument that
    is given as a named tuple of numbers and arrays, one value that holds a
    named tuple, and a named tuple that an update makes with `(; ...)`.
    The last is one of values also where its fields are read from a state,
    as in `left = (; z.position, z.momentum)`, and so is a copy of it under
    another name, as in `right = copy(left)`.
  - A copy of which neither side has every field of the other stays
    refused, in the words "incompatible reactive fields".
- **Breaking: a named tuple that an update writes with `(; ...)` takes no
  equation with it.** With

  ```julia
  full = (; d.x, d.scale, d.twice)
  full.x = 5.0
  out = full.twice
  ```

  where the state `d` has the equation `twice = 2 * scale * x`, `full`
  holds everything that the equation reads. By reading its source, 0.1.96
  gave `full` that equation over the fields of `full`, so `full.twice`
  followed the write. Whether a field followed turned on whether the named
  tuple held every input of its equation: with `(; d.x, d.twice)` it did
  not. No run of 0.1.96 is on record for the text. Now such a named tuple
  is of values in every field, and `full.twice` is what `d.twice` was where
  the line stands.
  - A copy of a state keeps every equation, as before. After `y = copy(d)`
    and `y.x = 5.0`, `y.twice` is what the equation gives for the inputs of
    `y`, and `d` stays as it is. `metropolis!` reads the log density at its
    proposal so. A test holds it in a small text, which no test did.
  - A state that stands whole in such a named tuple is a copy of that state,
    as in 0.1.96 by its source. After `t = (; part=d, was=d.twice)` and
    `t.part.x = 5.0`, `t.part.twice` is what the equation gives for
    `t.part.x`, `t.was` is what `d.twice` was, and `d` stays as it is until
    `d = t.part` takes the copy back. So it is for a phase point, for a copy
    of a state, in a named tuple inside another one, and under a second name
    `s = t`. An array takes no such named tuple, as it takes no state with a
    computed field: an entry holds values alone.
  - **Tested:** each of these forms, on the interpreter and as
    compiled Julia.
  - No text has the form beside tests of this version. Julia's parser
    finds 80 named tuples that are written in a method of a state or in a
    free update outside the tests. 25 of them take a field of another value,
    with a dot or with `...`. By reading, seven of the 25 take fields of a
    phase point, and none of the seven holds `control` or `inverse_mass`,
    which the equations of those fields read. The other 18 take fields of an
    argument or of what a call returned. In the tests of 0.1.96 it finds 75,
    and 38 of them take such a field. By reading, none of these holds every
    input of an equation. The tests of this version that do are those of this
    point, and the one whose copy the point above refuses.
- **Breaking: an assignment between a state and a value with other fields
  is refused.** In Julia `to = from` makes the name stand for the other
  value, whole. By reading its source, 0.1.96 built the line as the copy of
  the fields that both have. A run of it did so for a phase point that is
  given a named tuple of four of its fields: the point's `energy`, which the
  named tuple lacks, was read after the line, where Julia stops. It is
  refused when the method is built:
  "`gate = ruled` in `fewer!` is between a state and a value with other
  fields: `gate` has the fields (:a, :enabled) and `ruled` has (:a, :cfg,
  :enabled). An assignment gives a name the whole of the other value. To
  copy the fields that both have, write `copy!(gate, ruled)`".
  - What to change: write the copy, as in `copy!(gate, ruled)`.
  - No text has the form. Outside the tests Julia's parser finds 64
    assignments of one plain name to another where the left name has a
    value from another line too, or is an argument or an input. The same
    two names count once in each text. By reading,
    one of them is between two named tuples, `tree = waiting` in
    `src/nuts.jl`, and the two have the same fields. In the tests it finds
    151. Beside those of this section, none of them is between a state and a
    value with other fields.
- **Breaking: a name that holds a named tuple takes another one as in Julia
  where the update owns the name, and with the same fields only everywhere
  else.** After `kept = (; a=1.0, b=2.0)` the line `kept = (; a=x)` makes
  the name stand for the new named tuple in Julia, which has no `b`. A run
  of 0.1.96 wrote `a` and left `b` as it was, so `kept.b` read 2.0 after the
  line.
  - A free update has every name that it assigns to itself. There the name
    stands for the new named tuple from the line on, as in Julia. The same
    for a named tuple with more fields, and for `wide = other` between two
    such names. A read of a field that the name no longer has is refused
    when the method is built: "`kept.b` is read after `kept = ...` in
    `dropped_own!`, which gave `kept` a named tuple with the fields (:a,).
    `kept` has no field `b` from that line on. Give the new named tuple a
    name of its own to keep both".
  - The same in a method of a state without `!`, which owns the names that it
    assigns as a free update does.
  - Under a condition or in a loop that the run decides, such a name takes
    the same fields only: "`kept = ...` in `under_own!` gives `kept` a
    named tuple with the fields (:a,) under a condition or in a loop that
    the run decides, and `kept` holds a named tuple with the fields
    (:a, :b). Which fields `kept` has is decided when the method is built,
    so it takes the same fields there. Give the new named tuple a name of
    its own".
  - A name that a method of a state with `!` assigns is the state's, and
    there the line is refused. This is a text that Julia accepts and this package
    refuses: "`kept = ...` in `fewer_again!` gives `kept` a named tuple
    with the fields (:a,), and `kept` holds a named tuple with the fields
    (:a, :b). Other methods of the state may read `kept` with those fields,
    so it takes a named tuple with the same fields only. Give the new named
    tuple a name of its own". The same for a named tuple with more fields,
    for `wide = other` between two such names, and for a field that is
    given a named tuple by a name, as in `m.a = other`.
  - What to change where the line is refused: give the new named tuple a
    name of its own, as in `fresh = (; a=x)`, and read that.
  - No text has the form. With Julia's parser, one name outside the tests
    is given two named tuples with different fields in the texts of one
    state or in one free update: `slope` in the method `station_term` of the
    SVI source, in the two arms of `isnothing(mapped) ? a : b`, of which the
    build takes one. In the tests six names are, beside those
    of this section and the names of arguments. Two are inputs of a state,
    and their lines are refused before this in the words that they had. Each
    of the other four gets the two in different methods of a state, of which
    a test builds one. One of the four is in the tests of the next section.
- **Breaking: under a condition or in a loop that the run decides, a name
  that holds one value takes no named tuple.** With

  ```julia
  again_if!() = begin
      t = moments_of(x)
      if x > 0
          t = (; mu=0.0, n=t.n)
      end
      out = t.mu
  end
  ```

  the name `t` holds what `moments_of` returned as one value, and comes to
  stand for a named tuple of the update's own when the method is built,
  whichever way the run goes. After the `if`, `t.mu` is a field of that
  named tuple, which has no value where the run did not take the line. Plain
  Julia gives the `mu` of what `moments_of` returned there. Now the line is
  refused when the method is built: "`t = ...` in `again_if!` gives `t` a
  named tuple under a condition or in a loop that the run decides, where `t`
  holds one value. `t` would stand for the named tuple from that line on,
  whichever way the run goes: which of the two a name stands for is decided
  when the method is built. Let `t` hold named tuples alone: give the one
  value another name, as `t_made`, and write `t = (; mu=t_made.mu,
  n=t_made.n)`. Or give the new value a name of its own". The same where the
  other arm of the condition gave the name its one value: what counts is
  that the name has a value before the line in the text. The section above
  refuses this for the name of an argument that the call itself made, in
  words of its own.
  - **One form that was right is refused too:** the name is read under the
    condition alone, as with `out = t.mu` moved into the `if` above. By
    reading its source, 0.1.96 builds that text as Julia means it. The
    build does not know at the line what comes after it. So this refusal
    is a stopgap: it goes when the build can carry the name as Julia does,
    with the value of before where the run does not take the line.
  - The same for a tuple with a named tuple inside, as `made = p` in
    `take!(p)`, which the method calls as `take!((left, right))`. Give the
    new value a name of its own.
  - What runs of 0.1.96 gave for the other two:
    - Where the name is read after the condition, as here, it refuses the
      text too, in words that name no line of it: "source t_mu is read
      before it is assigned: it has no entry value, and a path to this read
      does not assign it".
    - In a loop it builds the text with another value than Julia's. With
      `t = (; mu=0.0, n=t.n + 1.0)` and `out = t.n` in `for _ in 1:3`, the
      right side reads the `t` of before the loop in every round, so `out`
      is one more than at the start and not three: 2.0 for Julia's 4.0.
  - What to change: write `t_made = moments_of(x)` and
    `t = (; mu=t_made.mu, n=t_made.n)` in the place of
    `t = moments_of(x)`, or give the new value a name of its own and read
    that. Where the build knows that the value has other fields, the words
    advise the second alone.
  - A first value under a condition is not refused. Neither is a name
    that holds a named tuple already: its fields are written where the
    run takes the line.
  - No text has the form. Outside the tests Julia's parser finds four
    lines that give a plain name a named tuple written as `(; ...)` under
    a condition or in a loop. By reading, three give the name its only
    value, and the fourth is the first value in each arm of a condition
    that the build decides. Two more lines have one in an arm of
    `c ? a : b`, both in methods without `!` of `src/svi_station_terms.jl`:
    the method owns the name, the line gives it its first value, and the
    build decides the condition. None of the other assignments there gives a
    named tuple by a name, a copy or a call to a name that holds one
    value. In the tests of 0.1.96 the parser finds five such lines for a
    name with a value from another line. Four give a named tuple
    with the same fields to a name that holds one, and the fifth stands
    under a condition that the build decides.
- What stays as it was.
  - A name takes its first named tuple with any fields, and a named tuple
    with the same fields after that, as in `both = (; a=x, b=both.b)`.
  - The name of an argument for which the call itself made the value takes
    any named tuple, as the section above says.
  - A named tuple that someone else holds is refused in the words of the
    sections above, which come first.
  - A copy between two values that are no named tuples, as two arrays, is
    not asked.

### A name that holds a named tuple takes no one value

Where a name holds a named tuple whose fields the build knows, it holds each
field as a value of its own. A line that gives the name one value then gave
that value to the fields, by position:

```julia
t = (; mu=0.0)
t = one_mean(x)      # a function of the module, which returns (; mu=...)
out = t.mu
```

In a run of 0.1.96 `out` is the whole named tuple `(mu = 2.0,)`, without a
word, where Julia gives 2.0. With two fields the same run stops while the
method is built, with a `BoundsError` that names no line of the text.

- **Breaking: the line is refused when the method is built.** "`t =
  one_mean(x)` in `one_field!` gives one value to `t`, which holds a named
  tuple with the fields (:mu,). The build does not know the fields of that
  value, so it cannot write them there. Give the value a name of its own, as
  `t_made`, and where it is a named tuple with these fields, write
  `t = (; mu=t_made.mu)`".
  - One value is what a function of the module returned, an expression, a
    number, an entry of an array, what a function of `bindings` returned that
    names no results, or a name of whose value the build knows no fields.
  - The same for a target with a dot, as `pair.low = one_mean(x)`, for one of
    several targets, for an input that is held by its fields, and for a state
    that another state holds.
  - The same where one `return` of a method gives a named tuple and another
    one gives such a value. The words then show the value, since the text has
    no name for what the method returns.
  - **A text that Julia runs is refused with it.** `t = one_mean(x)` is right
    in Julia, and so is an update that begins with that line, gives `t` a
    named tuple after it, and is called twice in one method: `t` keeps the
    named tuple between the two calls. What to change is in the words: one
    more name, and the fields written out.
  - **So are two updates of one state that use one name,** one for a named
    tuple and the other for one value, as `frame = (; shift=a)` in the first
    and `frame = x[1]` in the second. The name is the state's, so a method that
    calls both in this order is refused, where Julia runs it. Each alone is
    built, and so is a state whose methods never meet in one method. What to
    change: give the value of one of the two another name.
  - What to change where the value is no named tuple, as a number: give it
    another name. Julia stops at the next read of `t.mu`, and by reading its
    source 0.1.96 gave the number to the field.
- What stays as it was.
  - A value of which the build knows that it is a named tuple with these
    fields is written, as what an update returned, or a name with `hints`.
  - `r = f(x)`, where `f` is a function of `bindings` that names its results,
    writes these results.
  - A name that holds one value takes another one.
- No method that a text of this repository builds has the form. Julia's
  parser finds no line outside the tests that gives one value to a name which
  the same text gives a named tuple, or which an equation of the state makes a
  state. In the tests of 0.1.96 one state, `parts`, has such a pair of
  updates: `names!` gives `frame` a named tuple, and `late!` and `changed!`
  give it an entry of a vector. No method there calls one after the other.
  Four more lines read an entry of a bank into such a name, and one calls a
  function that names its results, and both are as before.

### A value has its own fields, and not those of an input that shares its name

The build calls what a method of a state returns `result`, and a free update
can give a value of its own the name of an input of the state that calls it.
Where such an input is a named tuple, its example was taken for the fields of
that value too. With an input `result = (; mu=2.0, n=3.0)` and a method
`summed` that returns a named tuple with `mu`, `n` and `var`:

```julia
made = summed(x)
made.mu = 0.0
out = sum_of_spread(made)      # a function of the module, which reads `var`
```

By reading its source, 0.1.96 makes `made` whole again from `mu` and `n` after
the write, and `var` is gone without a word. The same for a spread, as in
`full = (; made..., extra=1.0)`, with no write before it.

- **Fixed: the equations and `hints` say which fields a value has, and no
  input that shares its name.** The text above is built with the three
  fields. So is `out = result.var` in a free update that has a `result` of its
  own, which was refused in the words "has no field var".
  - An example that `hints` give for a name says the fields of each value of
    that name, as before. That holds for one that a free update or a method
    without `!` has to itself, also where the state assigns the name too. Two
    values of one name can have different fields. The hint is right for one
    of them then, and a field that it lacks is gone from the other after a
    write, without a word, as in 0.1.96 by reading its source: give the two
    different names. A value that a method returned under the name of an input,
    as `result`, has that example too. Where the two differ the text is
    refused, with the advice to give the value a name that no input has.
  - A draw does not give a stream that a function of `bindings` returned the
    fields of an input that shares its name. By reading its source, 0.1.96
    did, and a field that the stream had beside `key` and `counter` was gone
    after the draw. A draw writes `counter`, so the next point holds for a
    read of the whole stream after it.
- **Breaking: where no line of the text says the fields, such a value is not
  read whole after a write of one of them.** That is what a function of
  `bindings` returned, and what a function of the module returned that takes
  or gives an array. "the method writes a field of `made`, and `made` is read
  whole after that or returned. The build does not know which fields `made`
  has: no line of the text says them, and the example of the input `result` is
  that of another value with the same name. Say which fields `made` has with
  `hints`, as in `hints=(; made=(; field=0.0))`".
- **Breaking: nor is it spread.** "`made` is not a named tuple whose fields
  are known here. Say which fields `made` has with `hints`, as in ...". This is
  said of every value whose fields the build does not know at that line, as it
  was where no input has the name. A function of the module that returns a
  named tuple, as in `made = summed(x)` above, is among them: the build asks
  it for the fields after that line. For a value that a free update or a method
  without `!` has to itself, the advice is: "Give the value a name that no
  input has, as in `drawn = f(x)`, also where a method returns it, and give
  its example by that name, `hints=(; drawn=...)`".
  - **A text that is right is refused with these two:** where the value has
    the same fields as the input, 0.1.96 builds both, by reading its source.
    The build cannot know that they are the same. For such a value it builds
    two more, where `t` holds a named tuple. `t = made` is refused now, as it
    is where no input has the name. `copy!(t, made)` is refused where the
    build cannot ask the equation of `made` for its fields.
  - What to change: give `hints` for the value. Where the value has the name
    of the input itself, give it a name that no input has first.
- **Breaking: no condition is decided by the example of such an input.**
  `isnothing(x)`, `x isa T` and a comparison of `size(x, i)` or `length(x)`
  are asked when the method is built, of a name and of a field, and the other
  arm is left out. With an input `result = (; mu=1.0, extra=nothing)`, a
  function `opaque` of `bindings` that returns `(; mu=u, extra=5.0)`, and a
  method `opened` that returns what `opaque` gives:

  ```julia
  made = opened(x)
  if isnothing(made.extra)
      out = -1.0
  else
      out = made.extra
  end
  ```

  By reading its source, 0.1.96 gives -1.0 without a word, where the text means
  5.0. Now the condition is refused when the method is built: "A condition asks
  whether `made.extra` is `nothing`, and the build decides that. It does not
  know what `made` is: no line of the text says it, and the example of the
  input `result` is that of another value with the same name. Say which fields
  `made` has with `hints`, as in `hints=(; made=(; field=0.0))`".
  - **A text that is right is refused with it:** where the value is of the kind
    that the input's example is, 0.1.96 takes the right arm. The build cannot
    know that.
  - What to change: give `hints` for the value, as the words say. Where the
    value has the name of the input itself, give it a name that no input has
    first.
  - Built as before: a condition, or a part of one, that is decided without
    the question, as `fast && isnothing(made.extra)` with `fast=false` in
    `constants`; one for which an equation says what the value is; and one that
    compares values of the run, as `made.mu > 1.0`.
  - No text has the form. Outside the tests Julia's parser finds twelve
    conditions that ask this of a name which the text itself assigns, two of
    them in the archived NUTS text. By reading, no such name is that of an
    input of a state that runs the text. One more compares such a size with a
    count that the run changes, so the run decides it.
- What stays as it was: a read of single fields after the write, as
  `made.mu + made.n`, where the write itself is accepted (see "the same holds for
  a value of which only the name is that of an input" above). The example of an
  input is also still used for a number or an array that no equation gives a
  shape.
- No text has the form. Julia's parser finds two states outside the tests with
  an input of a name that the build gives too, `count` of `shifted_sums` and
  `index` of `stan_windows`, and both are numbers. No free update outside the
  tests assigns a name that is an input of a state which calls it. In the tests
  of 0.1.96 nine states have such an input, and none of them is a named tuple.

### A name that a line binds for itself is the line's own

The build looked up every name in an expression among the values of the method
and of its state. It did so with a name that the expression itself binds, by a
`let`, a loop or a function. Here `n` is an input of the state too:

```julia
a = x + (let n = 2x; n + 1 end)
```

- **Fixed: a wrong value.** The equation that 0.1.96 makes of this line adds
  the state's `n` and 1, without a word. That equation was evaluated by itself,
  and no method of 0.1.96 was run. What an operator or a call was given was read
  from the state, and so was a field, as in `let pair = other; pair.mu end`.
  Only a bare `n`, as in `let n = 2x; n end`, was the `let`'s. Each of them is
  the `let`'s now, as in Julia, in an update and in an equation of a state.
  - **The same is fixed for each other name that an expression binds:** the
    variable of a loop, as `n` in
    `let s = 0.0; for n in 1:4; s += n * x; end; s end`; an argument of a
    function that the expression defines, as `n` in `let f(n) = n + 1; f(x) end`,
    of the long form `function f(n) ... end` and of `function (n) ... end`, which
    is not built as an argument (see "Known: three forms of Julia that stop"); the
    names of a left side, as the `b` of `(n, b...) = w` and those of
    `(; mu, n) = pair`; what a `local` declares in the body of a `let` or of a
    loop, also inside a block or an arm there, in an anonymous function and in
    the term of a generator; the parameter of a type, as the `T` of
    `f(v::T) where T`; and the name behind a `catch`. Where such a name has a
    value outside the `try`, Julia writes into that one, and the text is refused
    (see "An assignment inside an expression" below).
  - **A setting of the state says nothing of such a name.** With `flag=false` in
    `constants`, `let flag = true; flag ? a : b end` is `a` now, as in Julia, and
    0.1.96 built `b`, without a word. The same for the variable of a loop. An
    index, as in `let r = (; b=:m); sum(q[r.b]) end`, and a question such as
    `isnothing(r.b)` or `length(r.b) == 1` are read with the line's own `r` too,
    also in a function that the line defines. Of ten such texts with an index or
    a condition 0.1.96 followed the setting in two, stopped with an error at six
    and refused two. That was read off the programs that it makes, each built in
    plain Julia with two settings. No method of it was run.
  - A method without `!` counts none of these names among its own, so the state's
    `n` can be read beside them, as in `x + n + (begin; for n in 1:2; f(n); end; x end)`.
    The variable of a loop among its statements is the method's own.
  - A range, the default of an argument and a value in the head of a `let` are
    read before the name is bound, so they still have the state's: `1:n` in
    `for n in 1:n`, and `x` in `f(u; x=x)`.
- **Built now, where it was refused:** a name of a `let` that the state does not
  have, as in `let k = 2x; k end`. It was refused in the words "cannot infer
  sampler layout for k". In an update, a `let` that binds the name of an
  argument which holds a named tuple was refused as an assignment to that
  argument.
- **Breaking: a function of `bindings` that is called with a name of the `let`
  is refused,** as `scale` in `let n = 2x; scale(n) end`, and in an equation of
  a state so is the field of an entry at such a name, as in
  `let k = 2; rows[k].mu end`. The build takes both in front of the line, where
  the `let` has bound nothing, so 0.1.96 gave them the state's `n` and `k`,
  without a word. Write `m = 2x` and `s = scale(m)` as lines before. One such
  text is right in 0.1.96: a `let` that gives a name its own value, as
  `let n = n; scale(n) end`. Write `scale(n)`. The same holds for the variable
  of a loop and the argument of a function. Read the entries in a loop of a
  method there, as in `entry = rows[i]`.
- **Breaking: in an update, a method of the state, a draw or the field of an
  entry that reads a name of the `let` is refused** where the update is defined,
  as `twice(n)` in `let n = 2x; twice(n) end`, `randn(rng, length(v))` below
  `let v = ...` and `rows[k].mu` below `let k = 2`. So is a choice that holds
  one of them, where its condition or an arm reads such a name, as
  `let n = 2x; n > 1 ? twice(x) : 0.0 end`. An update takes these in front of
  the line, so 0.1.96 gave them the state's values where the state has such a
  name, without a word. The refusal quotes what to write before the line, under
  a name that the state does not have: `m = 2x`, and then the line with
  `twice(m)` and without the `let`. A method that changes nothing and reads no
  name of the `let` is built as before, as `twice(x)` in
  `let n = 2x; twice(x) * n end`.
- **Breaking: one text of this kind is right in 0.1.96,** a `let` that gives a
  name its own value, as `let n = n; twice(n) end`. Write `twice(n)`.
- **Breaking: the same is refused in a loop and in a function of an expression,**
  as `twice(n)` in `for n in 1:2` and in `f(n) = twice(n)`. Write the loop as a
  statement before the line, and the function as a method of the state.
- **Breaking: a loop of an expression whose variable is an entry or a field is
  refused,** as `for w[1] in 1:3`, which Julia takes as a write. The build cannot
  say what such a line binds. Write a plain name there.
- **Breaking: `w .= y` onto an array is refused where `y` is one number in a
  form that the build has no shape for:** a `let`, a `do` block, a choice and
  a block of several lines, as `w .= let e = x; e + 1 end`,
  `w .= sum(v) do e; e + x end`, `w .= flag ? 1.0 : x` and `w .= (x; x + 1)`.
  So is `w .= u`, where every line that gives `u` its value is one of these.
  - Julia fills the array with the number. The build takes the line as `w = y`
    and would give the name the number, without a word. 0.1.96 does so for a
    choice and for a block, and stops at a `do` block and at a `let` that
    binds a new name: its syntax pass and its interpreter were run alone, in
    plain Julia.
  - It is refused also where the line stands in a branch that is never taken,
    and 0.1.96 gave Julia's value there.
  - Write `w = fill(y, size(w))`, with the expression that computes the number
    in the place of `y`.
  - Unchanged: a number that the build knows, as in `w .= x`, is refused in
    the words "must agree in type and array axes", and an array on the right
    is built, as `w .= flag ? v : 2 .* v`.
- **`w .= y` is refused also where the build cannot tell one number from an
  array,** if `y` has a form at which 0.1.96 stopped: a `let` that binds a
  name that the text does not have outside of it, or a name with a type; a
  `do` block; and a `local` or a function that is defined in an expression.
  - So `w .= let e = 0.0; for t in v; e += t; end; e end` is refused, which
    would get another value than in Julia, and so is
    `w .= let e = v; sort(e) end`, which would get Julia's. The message gives
    both ways out: `w = fill(y, size(w))` for a number and `w = y` for an
    array.
  - Neither builds where a `let` in `y` writes into a name that a call or a
    dotted expression gave it, as `let e = copy(v); e .= 2 .* v; e end`:
    ReactiveKernels refuses that write. 0.1.96 stops at this line too, since
    its `let` binds a new name. Write the lines as statements of the update,
    as `made = copy(v)`, `made .= 2 .* v` and `w .= made`.
  - The build does not follow a name that a part of a line gives another value,
    as in `w .= let e = v; flag && (e = x); e end`, so such a line is refused,
    also where the value is an array on every path.
  - An array that the build knows for one is built, as
    `w .= let e = x; e .+ v end` and `w .= map(e -> 2e, v)`. So is a `let`
    of names that the text has, as `w .= let v = v; sort(v) end`, which 0.1.96
    built.
  - A line with one of these forms that calls a method or draws on the right,
    as `w .= let e = step!(); e end` or `w .= randn(rng) .* let e = v; e end`,
    is refused where the update is defined, and so is `w .= f(x)` with such a
    form in the text of the method `f`. Give the result of the call a name in a
    statement before the line, as in `before = step!()`.
- **Known fault of `w .= y`, as in 0.1.96: ordinary lines still give the name
  the number,** without a word, as `w .= last(v)`, `w .= first(v)`,
  `w .= sum(sort(v))` and `w .= sort(v)[1]`, also by a name, as
  `u = sum(sort(v))` before `w .= u`. Write `w = fill(last(v), size(w))`.
  - It is every number that the build cannot tell and that has none of the
    forms above. So it is also `w .= something(nothing, x)`,
    `w .= flag ? 1.0 : v`, `w .= (step!(); x)`, `w .= f(v)` with an `f` of your
    own that gives a number, and an array of one entry, `w .= [x]`. So is a
    `let` that binds only names that the text has and gives one of them a
    number in a part of a line, as `w .= let x = x; flag && (x = 2.0); x end`.
  - `w .= sum(v)`, `w .= maximum(v)`, `w .= length(v)` and `w .= v[1]` are
    refused, as in 0.1.96.
- **Tested,** for `w .= y`: each form against plain Julia, in
  the line and by a name, with the way out; the same forms with an array; the
  lines with a call; and a `let` of names that the text has in an update that
  is called, also one of a held state.
- What stays as it was: the build finds no shape for the value of a `let`.
  Where no other line of an update says it, start the result from a value whose
  shape is known, as in `b = zero(x)` before `b = x + (let k = 2x; k end)`.
- What stays as it was: a line that writes into an array which its own `let`
  makes, as `let a = copy(y); a[1] = 0.0; sum(a) end`, is refused. Define a
  function of `y` that does it, and call that.
- **Breaking: in an update the same is refused where the `let` binds only names
  that the text has,** as `w = let v = copy(v); v .= 2 .* v; v end`, also with
  `w .=`, with a write to an entry and with `fill!(v, x)`. 0.1.96 built these
  lines. Some got Julia's value, as this one, and some another without a word:
  `x = let v = copy(v); v[1] = 0.0; sum(v) end` gave the sum of the `v` outside.
  - ReactiveKernels refuses a write into what a kernel is given (see
    "ReactiveKernels 0.2.399"), and the build gives it the value of `copy(v)`.
    The message names that value `input_1`.
  - What to write: the lines as statements of the update, as `made = copy(v)`,
    `made .= 2 .* v` and `w = made`.
  - Known from the syntax pass, the build and the interpreter alone, in plain
    Julia, for this version with ReactiveKernels' check of writes.
- None of these refusals meets a text. No text of a state or of an update has a
  `let`, or a loop, a named function or a `try` inside an expression, but for
  tests that this version adds, by Julia's parser over the source, the manual,
  the examples, the benchmarks and the tests of this package and over
  PreWarmupHMC. Five kernels without a method have a loop there, four of the
  benchmarks and one of the tests. ReactiveKernels reads such a text, and this
  change does not touch it.

### The manual page on code added to a sampler: what four texts of an observer meet

The round of 0.1.96 ran texts of which no page said what they meet. The
package builds and refuses what it did; the page now says it, and tests hold
it.

- **A field that the text only updates,** as `visited += 1` with no
  `visited = 0`, is refused by `reactive_nuts_method`, `nuts_segment_method`
  and `nuts_advance_method`, with `cannot infer sampler layout for visited`.
- **`held = copy(z)` at a leaf gives the observer a phase point of its own.**
  Its fields are named `held_position` and so on, and an entry can be asked
  for one by its name.
- **A copy of the `inverse_mass` of a low-rank metric is refused.** It is one
  value with the metric's three parts, for which the build knows no shape.
- **A function of Julia with two results, in a JAX module:** `divrem` is
  written. For `sincos`, `jax_source` stops with ReactiveKernels 0.2.267, at
  a call in the function's own code that has no translation. The error shows
  the call of `sincos`. No test holds the second.

### NUTS refuses a depth limit of 0

- **Breaking: `max_depth = 0` is refused** by `reactive_nuts_state`,
  `reactive_nuts_prototypes`, `nuts_segment_prototypes`, the entries of a
  transition and of a segment as a kernel (`nuts_transition_kernel`,
  `nuts_segment_kernel`) and in C++ (status 1), `pack_inputs` of an emitted
  JAX module and `bind_nuts` of `rkm_nuts`. All of these took it up to 0.1.96.
  The transition then took no step: it stayed where it was and returned `NaN`
  as its acceptance rate, which a segment that adapts gave on to its step size.
  The warm-ups and the entry of one leaf refused it already, and DynamicHMC
  does.
  - The refusal names the range, `max_depth must be in 1:62`, also for a limit
    that is too large. `bind_nuts` had no upper limit of its own.
  - The examples from which a kernel or a C++ source is built only fix types,
    and a limit of 0 among them is refused too. This is the one class of texts
    that ran right and is refused.
  - **Each call asks the limit too,** of a method of `reactive_nuts_method`,
    `nuts_segment_method` or `nuts_advance_method`: `run!` on a state, also
    after `assign!(state, :max_depth, 0)`, `run_resolved`, `transition!` of a
    prepared program, the emitted JAX module and `resolved_kernel`. They refuse
    it with the same words before the first step. `program_text` prints
    `holds at entry: max_depth in 1:62`. A resolve of such a method needs an
    entry value of `max_depth`, also for outputs that do not depend on it.
  - JAX asks a limit that it knows while it traces, also a `jnp` array that the
    traced function holds. The transition took such an array before, and
    `pack_inputs`, which stopped with a `TracerBoolConversionError`, takes it
    now too. A limit among the arguments of `jax.jit(module.transition)` is not
    asked, and 0 gives `NaN` there as before. `pack_inputs` takes no such
    limit, as before: the sizes of its arrays follow it.
  - Not asked: a `max_depth` that `assign!` puts into the state of one of the
    two warm-ups. Their constructors ask it.
  - **Met at a call:** one text, a test of this package that ran a transition
    with a limit of 0. No text of its examples or benchmarks gives such a limit,
    and PreWarmupHMC gives none.
  - What to change: a depth limit of at least 1. A chain that is not to move
    needs no transition.
  - `nuts_variates(seed, 0, 1, d, 0)` is as before: it draws the momentum of a
    step-size search, which has no tree. Its refusal says so: "max_depth must be
    in 0:62, and 0 draws the momentum of a step-size search alone".
  - Tests: `test/nuts_reference.jl`, "a depth limit of 0 is refused, and 1 is
    not" and "a depth limit out of range is refused at a call",
    `test/reactive_nuts.jl`, and `test/resolve_method.jl`, "a number out of the
    range that its method has is refused at entry".

### Low-rank directions have to be orthonormal

- **Breaking: `metric_directions` that are not orthonormal are refused** by
  `nuts_segment_prototypes`, `nuts_advance_prototypes` and
  `nuts_step_size_search_prototypes`, and so by everything that builds with
  them. The documentation asked for orthonormal columns and nothing checked
  it. With other columns the momentum has not the covariance that the kinetic
  energy has, so the chain has another distribution than the target, without
  an error: one column `(1, 1)` is enough.
  - A column that is not used is zero, as before.
  - Rounding is allowed for: the variance of the momentum may be 1 % from the
    metric's along any of the columns. How much an error of the columns matters
    depends on `metric_variances`, about that error times the larger of `S`
    and `1 / S`. With the `Q` of a QR in single precision and variances
    between 1e-4 and 1e4 the variance is up to about 0.2 % off, for 3000 ×
    100, by a calculation in plain Julia.
  - The C++ entries of a segment and of a search ask the same of each call and
    return status 1. The kernels that another method binds
    (`nuts_segment_kernel`, `nuts_step_size_search_kernel`,
    `nuts_advance_kernel`) check the shapes alone, as before. So does a call
    of a prepared segment, which can be given new directions each time.
  - The examples from which a kernel or a C++ source is built only fix types,
    and random directions among them are refused too, unless every variance is
    1: the metric is then the diagonal one. This is the one class of texts that
    ran right and is refused.
  - What to change: give `Matrix(qr(U).Q)[:, 1:k]`, with the variances along
    these directions. In an example that only fixes types, columns of zeros
    will do.

### Three docstrings lose figures that no test holds

- The docstrings of `mclmc_tuning_method`, of `nuts_segment_method`
  (`keep_velocities`) and of `warmuphmc_prototype`
  (`stepsize_adaptation_limit`) gave counts and factors that no test and no
  receipt of this repository holds. The first now names the test and the bound
  that it holds, the second says on which target the form is faster, and the
  third names the commit of WarmupHMC that changed what WarmupHMC does there.
  This entry is about words alone.

### A point at the start of a chain

- **New: an observer on a chain can listen at `observe_chain_start!(; position)`.**
  `warmuphmc_method` and `fixed_dense_method` call it once in a chain, in its
  first round and before its first transition, with the position that the chain
  starts from. A statistic over a whole run starts there. Before, an observer
  had `observe_initial!` and `observe_leaf!` alone, which both come again in
  every transition, so such a start stood behind a flag of the observer's own.
  An observer that is written so keeps working.
  - **It is not called** for a chain that goes on from the values another one
    carries, nor when the warm-up restarts. An observer that begins again
    there names `restarts` in its header, which the warm-up offers.
  - **A builder that takes examples,** as `reactive_nuts_method`, refuses an
    observer that defines the point: there the loop over transitions is the
    caller's.
  - A chain without a listener there calls nothing at the point. On the
    warm-up the comparison that finds the first search, `restarts == 0`, stays
    in the program.
- **The manual page on code added to a sampler** lists `epoch_transitions` and
  `restarts` among the names that a header may take on the warm-up. They were
  offered since observers came, and only the part on step-size rules said so.

### The names that an extension may give its own fields

- **A field of an observer or a layer under the name of a phase point of the
  method is refused where the method is built,** also where no state of the
  method takes that phase point in its header. The entry of 0.1.95 named this
  as open. No method of the package's builders changes: each gives its method
  one phase point, `z`, which its texts take in their headers, so a field `z`
  was refused before, as belonging to one of them.

### The manual page on code added to a sampler: two sentences corrected

- **What the warm-up tells a step-size rule.** The page said that
  `epoch_transitions` counts the transitions of the current window, and
  `restarts` the windows closed. Both count from restart to restart, and a
  window that closes without one changes neither. The first `fit!` after a
  restart is told 1, and `restart!` itself is still told the count before
  it. The package computes what it computed.
- **A field of the C record that is left unset.** The page said that it is 0.
  That is so for a field that an initialiser of the record leaves out, or in a
  zeroed record, as the comment in the emitted header has it. A record that is
  declared without an initialiser holds whatever its memory held.

### A state after a call that throws, the arrays of a bound function, and a recipe marked `effectful`

- **Fixed: a recipe marked `effectful = true` is no second producer of a
  method.** ReactiveKernels' planner never chooses a recipe that carries the
  mark, and its documentation says that such an operation cannot enter a
  prepared kernel. A method built by `compile_state_transition` ran one all
  the same, as the second producer of a field: where an update read one of
  two fields that a joint producer makes and then wrote what both read, the
  marked recipe computed the field that was read alone. The value was
  right, and the function ran although its mark asks that no plan runs it.
  A method leaves the marked recipe out now, under `run!` and under
  `transition!`, and the joint producer computes the field. A second
  producer without the mark runs as before.
- **Fixed: a call that throws leaves a held state as it was.**
  `run!(state, method)` on a `MethodState` and `advance!` on a `QuorumState`
  stopped where a target threw and kept what the call had written by then:
  a NUTS state part of the way through its tree, a warm-up round in which
  some chains had moved and others had not. A later call went on from there
  without a word, with draws that an undisturbed chain does not make. Both
  put the state back now before the error leaves them. Every name holds
  what it held before the call, `advance!` returns its carry and every
  chain to the last complete round, and the same call again gives what a
  state that met no error gives. One thing is not put back: a Julia random
  generator among the values of a state has still drawn what the failed
  call drew. A state is put back by a copy of its table of values, of one
  reference for each name, made at the start of every `run!` and of every
  round of `advance!`. `quorum_state`, which judges the chains once, leaves
  them as they were given if that judging throws. `advance_streaming!`
  returns the draws it streamed only at its end, so a call of it that
  throws puts the carry and every chain back to where the call began, the
  rounds it completed with the round that threw: nothing has moved past a
  draw that the caller did not get, and the same call again streams every
  draw again. Before, the chains ahead of the one that threw kept their
  step of the broken round, and a second call either refused the trace or,
  before the first draw of an epoch, went on with the chains out of step.
  `run!` on a sampler and `transition!` kept the previous result before,
  and do so now.
- **Fixed: a target that fills and returns the same array at every call
  gives the right result under `run!` and `run_resolved`.** `run!` kept
  the array that a bound function returned, and no copy of it. A function
  that reuses its result
  array, as a kernel made by `prepare_nonallocating` does, changed with its
  next call what a state had kept from an earlier one.
  `hamiltonian_monte_carlo` returned, after a rejected step, the position
  of the start with the gradient of a later trial point, and the result of
  one `run!` changed with the next `run!`. `transition!` was right. `run!`
  keeps its own copy now of each array that such a function returns, as
  `transition!` does, at the cost of that copy for every call of the
  function. The copy is made of a result that is an array, of the arrays in
  a tuple or a named tuple, and of the factors of a `Cholesky`. An array
  inside another struct or inside an array is kept as the function returned
  it. An array that the function was given and hands back is one the state
  holds already, and is kept without a copy: the refresh of a dense
  warm-up's factor, which hands the factor back while the metric has not
  changed, copies nothing. `run_resolved`, the interpreter of a scheduled
  program, kept the function's array as `run!` did, returned the same
  wrong gradient after a rejected step, and keeps its own copy now as
  well. One more call kept the function's array under both interpreters:
  `y = f(x, g)` in an update, where `f` and `g` are functions of
  `bindings`. The package makes that call a kernel of ReactiveKernels
  around `f`, and such a kernel hands back what `f` returns. Both
  interpreters keep their own copy of that kernel's arrays now.
  `transition!` was right in each of these cases. That a bound function
  may reuse its result arrays, and that it writes none of its arguments,
  stood nowhere a user of `hamiltonian_monte_carlo` reads; its docstring
  and the one of `BlackBoxKernel` say it now.
- **Fixed: a known gradient that is the target's own array.** A step built
  with `cached` takes the target's value and gradient at a new position
  from the call, as in `lp, g = target(q, ())` and then
  `run!(step; position=q, logdensity=lp, gradient=g)`. `run!` kept the
  array `g`, and no copy of it. Where the target fills and returns one
  array at every call, its next call inside the step changed the gradient
  that the step had saved for a rejection: a rejected step returned the
  position of the start with the gradient of a later trial point, and
  raised no error. `reactive_nuts_state(method; ..., logdensity, gradient)`
  kept the array in the same way, as the gradient of the start, and the
  target's next call changed it, the first leaf of the tree at the latest.
  Both keep their own copy of the given gradient now. The cost is that
  copy, for a call of `run!` that gives a gradient and for each
  `reactive_nuts_state` that is given one: 8 bytes for each entry of a
  `Float64` position, 4 for `Float32`, and the header of one array. A call
  that gives no gradient costs what it did. `transition!` and `cached=`
  are not touched, and were right: a compiled step writes its results into
  storage of its own, and a constructor copies what it is given. Under
  `run!` the copy goes by the name of the input, so a transition of one's
  own that has an input `gradient` gets it too. Every other value that a
  caller gives is held as it is given, as before:
  `MethodState(graph; x=value)`, `assign!`,
  `run_resolved(program, inputs...)` and the other inputs of a transition
  take an array as it is, and the prototypes of a NUTS method
  (`reactive_nuts_prototypes`, `nuts_segment_prototypes`,
  `nuts_step_size_search_prototypes`) hand a known gradient on as it was
  given. So a caller who interprets a NUTS segment with `run_resolved` and
  knows the gradient of the start gives a copy of it. The docstring of
  `BlackBoxKernel` says that now, and that an array which a bound function
  returned to the caller is given to them as a copy.
- **Changed text of a refusal: the statement of an ordinary function in an
  update.** A statement such as `sort!(s.x)` is refused, since `sort!` is
  no update of a state. The refusal ended "assign the value it returns",
  which leads to `s.x = sort!(s.x)`. With ReactiveKernels 0.2.298 that
  form sorts the array that the caller gave; ReactiveKernels 0.2.307
  refuses it where the update is defined. The text names two forms that
  leave the caller's array as it is: a function of one's own that calls
  the function on a copy, as in `g(x) = sort!(copy(x))` with `x = g(x)`,
  and a function of Julia that does the same work on a copy, as `sort`
  does for `sort!`. It says that the name without `!` is not always that
  function: `fill(x)` and `rand(x)` do other work than `fill!` and
  `rand!`. A function of one's own that writes its argument and has no `!`
  in its name is still taken as it is written, and writes the caller's
  array: nothing in a method can tell it from a function that does not.

### A quantity with the name of a function, or one that only an anonymous function reads, is read before a later step

**Fixed: two forms for which 0.1.96 computes the operands of an expression
in another order than Julia.** A step is a call that writes, as `move!()`,
or a draw.

- **A quantity that has the name of a function or of a type.** With
  `position = [1.0, 2.0]` and a `move!()` that adds one to it and returns 1,
  `x = sum(position) + move!()` is 4 in Julia. 0.1.96 puts the step before
  the sum, which makes it 6. Base has a function `position`, and the build
  took the name for that function. The same holds for `position[1]` and for
  `2count`, and for every name that the module or a package it uses has as a
  function: `count`, `first`, `last`, `step`, `values`, `mean`.
  - An input of a state, an argument of an update, and a name that an
    equation or a method with `!` gives a value are quantities now, whatever
    the module has under that name. A name that a method without `!` assigns
    is one in that method, and in no other.
  - 0.1.95 had these in Julia's order. The name alone, as in
    `total_with(position, move!())`, was read after the step in 0.1.95 too.
- **A quantity that only an anonymous function reads,** as `n` in
  `x = sum(y -> y * n, 1:3) + tick!()`. 0.1.96 takes the sum after the step.
  0.1.95 took it before the step.
- **The sum of a function over a range has a shape,** as the sum of a
  generator over it had. So have `prod`, `maximum` and `minimum`, over
  `a:b`, `eachindex(x)` and `axes(X, d)`. `map` over a range has none.
- **Breaking: a call whose function is read out of a value of the method is
  refused where the method is built,** as in `y = model.scale(x)` for an input
  `model`, `y = steps[n](x)` and `y = (u -> u * n)(x)` for a quantity `n`,
  alone or inside a larger right side. The value can also be an argument or a
  name of the update, or come from `bindings` or `constants`. So is a call
  whose function is computed with a function of `bindings`, as `maker` in
  `y = maker(2.0)(x)` and `pick` in `y = steps[pick(2)](x)`.
  - **What 0.1.96 did,** by its source and not by a run: it left the function
    of a call as it is written, and so read `model`, `n` and `maker` from the
    module. Where the module has them, `y = 2 .* model.scale(x)`,
    `y = (u -> u * n)(x)` and `y = maker(2.0)(x)` used the module's without a
    word, in the place of the method's own. Elsewhere the call stopped with
    an `UndefVarError`.
    `y = model.scale(x)` alone stopped in both cases, for a function.
  - **Some of these texts had Julia's value in 0.1.96, and are refused too.**
    By its source it is so where one equation reads the quantity itself outside
    the called function as well, as `u` in `x = head_times(u)(v) + u` and `k` in
    `x = table[k](v, k)`: the function then found the quantity's value under
    its name. Close to them stand texts with another value than Julia's, and
    nothing in 0.1.96 told the two apart: in `x = head_times(u)(v) + p.u` the
    function got the field `p.u` for `u`.
  - **What to change:** give the function itself, as in
    `bindings=(; scale=...)` or `bindings=(; twice=maker(2.0))`, and call
    `scale(x)` or `twice(x)`. For a function that is
    computed in the call, write its text in its place, as `x = 2.0 * n`, or
    call a function of the module that takes `n` as an argument, as
    `x = scaled_by(2.0, n)` with `scaled_by(y, n) = y * n`. So
    `x = head_times(u)(v) + u` is `x = times_and_more(u, v)` with
    `times_and_more(a, b) = head_times(a)(b) + a`, and `x = table[k](v, k)` is
    `x = from_table(k, v, k)` with `from_table(i, a, b) = table[i](a, b)`.
  - No text of the package has the form. A function that a value of the
    module holds is called as before.
- **Breaking: a function of `bindings` is called in two places where an update
  called the module's function of that name.** One is the index of an entry,
  a row or a slice that the update writes, where the call is a part of the
  index, as `pick` in `x[pick(k) + 1] = 5.0`. The other is a bank: the value
  that an entry takes, where the call is a part of it, as `scale` in
  `rows[i] = v .+ scale(v)`, and the index of an entry, as in
  `y = rows[pick(k) + 1]`.
  - By the source of 0.1.96 and not by a run, such an update used the
    module's function without a word, and wrote or read another entry or
    another value. Where the module has no function of that name, it stopped
    with an `UndefVarError`. `x[pick(k)] = 5.0` was right.
  - What to change: nothing, unless the module's function is meant. Then give
    the one in `bindings` another name.
  - Three forms are refused in these places, as in any other expression: a
    call under a condition, as in `rows[i] = c ? scale(v) : v`, where the
    build does not make two branches of the line; a dotted call, as in
    `rows[i] = scale.(v)`; and a function that a reduction takes, as in
    `rows[i] = sum(scale, v)`.
  - No text of the package calls a function in such an index, or inside the
    value of a bank's entry.
- **Breaking: a quantity of another state that the module of the text also
  defines is refused where the build would read it after a step that changes
  it.** It is so where a method is built from several states, and a text
  hands such a quantity on by its name alone, as in
  `total_with(position, move!())`, and itself neither declares nor assigns
  it. What to change: `before = position` in a statement before it, and then
  `total_with(before, move!())`. No text of the package has the form. In an
  expression, as `sum(position) + move!()`, the quantity is read before the
  step.
  - It is refused too where the build finds only in the step that the value is
    a named tuple or a stream which the step writes, as for a draw from
    `position` and `position = lane_at(n)`. A number and an array of which the
    step has a copy are read as they are.

How this is known: the part of 0.1.95 and of 0.1.96 that orders the
statements was run alone, on these texts. No method of either version was
built for this entry. The same part, before and after the change, gives the
same statements for the 2,345 methods and free updates that the package, its
tests, its examples and its pages had before it.

### One rule for the acceptance of a proposal

- **Breaking: `metropolis_hastings`, `hamiltonian_monte_carlo`,
  `riemannian_hmc` and `replica_exchange_pair` take a proposal by one rule.** A
  proposal whose log density is NaN or `Inf` is refused. Every other one is
  taken with probability min(1, exp(log ratio)). Up to 0.1.96 there were three
  rules, one of them for both Hamiltonian samplers. Only a run that met such a
  point gives other draws: where every log density of a run and the kinetic
  energy at each start are finite, the new rule gives the same
  `log_acceptance` and the same decision. What the sources of 0.1.96 asked, as
  read and not run:
  - `metropolis_hastings` asked only whether the log ratio is NaN. A proposal
    at `Inf` has the ratio `Inf` and was taken, and from there no ratio is
    above `-Inf`.
  - `replica_exchange_pair` asked nothing but the ratio. A left chain at
    temperature 0 samples the prior and can stand at a log likelihood of
    `Inf`. The ratio is `Inf` there, so the right chain was given the
    position.
  - `hamiltonian_monte_carlo` and `riemannian_hmc` asked for a finite change of
    the energy, which no proposal has from a start at `-Inf`.
    `hamiltonian_monte_carlo` leaves such a start now with the first trajectory
    that ends at a finite log density, as `metropolis_hastings` does. The
    `energy_error` of that step is `-Inf`, so the runner of
    `ReplicaExchangeBundle` counts it as a divergence, as it counted every step
    from such a start.
  - `riemannian_hmc` leaves a start at `-Inf` with the first trajectory whose
    solves all converge and whose positions all have a finite log density. The
    reversal check is not asked there: the way back stops where it meets `-Inf`
    again, and leaves `reverse_converged` and `reversible` at `false`.
- **Breaking: a start whose log density is NaN or `Inf` is refused.** By its
  source, 0.1.96 took such a start in all four and said nothing, and the first
  three could take no proposal from it. A start at `-Inf` is taken.
  - A given log density is refused where the sampler is built and at a call,
    under the name of the argument and with its value: "`cached_logdensity` is
    NaN, and a chain never leaves a start whose log density is NaN or Inf; give
    another `position`". A `cached` pair and the `logdensity` of a call are
    asked in the same way.
  - A build never evaluates the target, so without a given value the start is
    refused where the method runs, before its first step: "the log density at
    `position` is NaN or Inf, and a chain never leaves such a start; give
    another `position`". It is an `ArgumentError` in Julia, and the JAX module
    raises it as its runtime checks do. The C++ function of
    `metropolis_hastings`, `hamiltonian_monte_carlo` or `replica_exchange_pair`
    returns the status 1 and no message. In a batch of chains in JAX one such
    start ends the call for every chain.
  - `metropolis_hastings` reads the log density of its start for a proposal
    inside the support alone, and refuses the start at the first such proposal.
  - `replica_exchange_pair` names `left` or `right`. It does not ask `left` at
    `beta_left = 0`.
  - **Met:** no text of this package, of its examples or of its benchmarks
    starts one of the four at such a point, and PreWarmupHMC uses none of the
    four.
  - What to change: give a start at which the target is finite or `-Inf`.
- **Breaking: `hamiltonian_monte_carlo` and `riemannian_hmc` refuse a start
  whose gradient is not finite,** also where its log density is. One entry at
  NaN or infinite makes the momentum so with the first half kick, and it is
  never finite again. By its source, 0.1.96 refused every proposal from such a
  start and said nothing. Only a run that met such a start is touched. A
  trajectory that ends at such a point is refused, as before, so a chain that
  one of the two moves alone does not get there.
  - A given gradient is refused where the sampler is built and at a call, under
    its name and with the entry: "`gradient` is not finite: its entry 2 is NaN,
    and a chain never leaves such a start; give another `position`". Without
    one the start is refused where the method runs: "the gradient at `position`
    is not finite, ...". In C++ that is the status 1, as above.
  - An exchange can put a chain at such a point: it asks the log likelihood and
    not its gradient, and the chain at temperature 0 goes where the prior does.
    `ReplicaExchangeBundle` goes on there: the chain sits out its local step,
    which counts as a divergence, as it did, until an exchange takes the point
    away. No draw of a run whose gradients are all finite is touched. An
    exchange that refused such a point would keep the colder chains out of a
    region that has probability. With `replica_exchange_pair` in a loop of your
    own, do the same.
  - The quorum's limit on divergences is as before: a cold chain with
    divergences at more than a tenth of its draws is not admitted, and a fit
    with too few admitted chains is `quorum_failed`, while the other fits of
    the batch go on. A step that would take the chain to such a point counts
    too, so their share is larger than the share of the posterior there. If
    your posterior has such a region, raise the limit;
    `thresholds=dict(max_admitted_divergent_fraction=1)` switches it off.
  - **Met:** by reading, no start that this package, its examples or its
    benchmarks give, and PreWarmupHMC uses neither of the two.
  - What to change: give a start at which the gradient is finite too.
- **`ReplicaExchangeBundle` reads a log likelihood of NaN or `Inf` as `-Inf` in
  an exchange.** An exchange gives no chain such a point, but a centring map
  can round the point that it gave across the edge of the likelihood's support.
  The refusal of `replica_exchange_pair` would then end the batch. Now the
  chain hands the point on towards temperature 0 with the next exchange.
- Tests: `test/standard_mh_hmc.jl`, "one rule for the acceptance of a proposal"
  and "a proposal at NaN or Inf is refused, and a start at -Inf is left", the
  same table on JAX in `test/standard_mh_hmc.py`, "a start with a gradient that
  is not finite is refused", `test/standard_rmhmc.jl`, `check_unusable_points`
  in `test/replica_exchange.py`, "the example's step and
  the package's treat a start alike, also one that a chain cannot leave" in
  `test/random_draws.jl`, whose example has the shared rule now, and
  `test/replica_exchange.jl`, "an exchange gives no chain a log likelihood of
  NaN or Inf".

### Equal inputs passed once: what one timing on a card showed

- **Passing prepared data that is equal in every fit once has shown no gain
  in time.** `benchmark/shared_inputs/round_seconds.py` ran once, with 0.1.96
  as it landed: 8 fits of a four-term panel on 4 lanes of a card, 56
  coordinates, 256 evaluations a round, 4 runs of 60 rounds. The fits shared
  one prepared array of 8,640 bytes beside 25,952 bytes a fit. The least round
  took 0.65 s with the array passed once and 0.65 s with a row for each fit.
  The medians were 0.85 s and 0.73 s, on a host under load; the two runs with
  the array passed once differ by more than that, 0.93 s and 0.79 s. A model
  whose shared arrays are large is not measured.
  `benchmark/shared_inputs/receipts` has the script's lines and the
  conditions. The rule of 0.1.96 stays as it is.
- **Two sentences say so now.** The README said of an array that is stacked
  after all that "only the saving is lost"; it says now that the array has a
  row for each fit on the device, and what the timing showed. The docstring
  of `shared_leaves` in `python/rkm_lanes.py` said that what the rule saves
  in a round was not measured yet.
- **Breaking: a fit that an earlier version began is not resumed.**
  `python/rkm_bundle.py`, `python/rkm_diagnostics.py`, `python/rkm_lanes.py`,
  `python/rkm_trace.py` and `python/rkm_warmuphmc.py` change in this version,
  the third also by this docstring.
  `python/rkm_fits.py` changes by its list of these files, in which
  `python/rkm_stream.py` is new. A fit's restart identity holds a digest of
  each of them (`_environment()` in
  `python/rkm_fits.py`): `run_fits(..., resume=True)` on an output that an
  earlier version began is refused with "restart identity mismatch (sources,
  data, starts, settings, environment or batching)", as 0.1.96 refuses an
  output of 0.1.95. Finish a running fit before the pin moves, or start it
  anew. A finished output is refused in the same words; `fit_ledger` and
  `admitted_draws` still read it. A replica batch holds
  `python/rkm_replica.py` as well, and it changes too.

### ReactiveKernels 0.2.399

- **Breaking: the package needs ReactiveKernels 0.2.399 at the pinned commit,
  or 0.2.405 or later in the 0.2 series.** It took every 0.2 from 0.2.267 on.
  The pin is commit `a30eee29`, and the recipe in the README names it. 0.2.400
  to 0.2.404 are left out for a wrong gradient (next item). At 0.2.371
  `jax_source` ended in a `StackOverflowError` on the metric of a warm-up
  window, and so did the package's own installation; the lines that 0.2.373
  repairs are the same from 0.2.316 to 0.2.372. The versions up to 0.2.376
  also give wrong values without a word, which 0.2.374 and 0.2.377 repair
  (below). From 0.2.395 on the code that writes JAX stands in the package
  ReactiveKernelsJAX, whose public names this package uses. A package that
  depends on this one and has a `[compat]` bound of its own for
  ReactiveKernels changes that bound if it takes none of these versions. A
  kernel of your own meets what ReactiveKernels changed from 0.2.267 to
  0.2.399; its changelog marks each such change **Breaking** and says what to
  write. Seven of them can reach a text written for this package:
  - **A call of a function whose name ends in `!` counts as a write into its
    first argument** (ReactiveKernels 0.2.305), and a write into an input, or
    into an array that another statement made, is refused where the text is
    defined. After `return`, such a call is still the Julia function's value
    and no update, but `return doubled!(scale)` with an input `scale` is
    refused now. Write the argument as a value that the statement makes
    itself, `return doubled!(1 * scale)`, or give the function a name
    without `!`. Since 0.2.363 the write is also seen where the argument picks
    one of your arrays, as in `sort!(ifelse(flag, x, w))` or
    `append!(rows[k], z)`; copy the array in that line,
    `append!(copy(rows[k]), z)`. Since 0.2.378 it is seen in the expression
    that gives the function to call too, as in `scale_by(first(sort!(x)))(v)`.
    Since 0.2.396 it is seen in the default value of an argument and in the
    definition of an `inv` too.
  - **A statement that draws from one of Julia's own generators is refused**
    (0.2.396), as `e = randn()` or `rand(rng)` in a kernel without methods, and
    `rand()` or `randn(2)` in an equation, a method or an update of a state: such
    a value is computed once and shared, so all cells of a `@plate` could get
    one number. Take a key as an input and write `random_normal(key, i)`, or
    make the generator in the statement from a seed, `randn(Xoshiro(seed), n)`.
    A draw in an update of a state from a generator that the update is given,
    as `randn(rng, length(x))`, is this package's own form and stays.
  - **A function that a kernel calls gives no result back through an input of
    the kernel** (0.2.366). A function that writes into its argument works on
    a copy now, and the caller's array stays as it was, where ReactiveKernels
    sees the write: in a `@traceable` function, and by a name that ends in
    `!`. Return the new array, or fill one of your own with ReactiveKernels'
    `prepare_into`.
  - **A call that a kernel cannot take is refused where the text is defined,
    wherever the call stands** (0.2.338): see "The build of a method" for the
    smallest text that ran.
  - **In a function that a kernel defines, `g(p = 2a; q = 5.0) = ...` has an
    optional argument `p`,** as in Julia (0.2.330). A call `g(p = b)` that
    meant the keyword is now written `g(b)`.
  - **`merge` and `compose` of two kernels refuse two different computations
    of one name** (0.2.276), where one of the two was kept without a
    message; `replace = (:y,)` takes the second kernel's `y`.
  - **A JAX module is refused for a function or a kernel that stores into
    an array and then reads that array under another name** (0.2.281,
    0.2.316, 0.2.357), where the store cannot be followed to that name. Store
    into a `copy`, or read the name that was written. Since 0.2.396 the
    preparation of the data, `prepare_data`, has many more such refusals,
    where up to then it could give wrong values: among them a vector that
    grows after it was put into a list or a record, and a function that writes
    into an array of a record that it is given.
- **The pinned commit repairs a wrong log density and gradient, which came
  without an error.** It met a model whose loop reads the array of the pass
  before in another order than it fills the new one, as
  `v = view(v, length(v):-1:1) .+ 1` or `m = transpose(m) .+ 1`. With
  ReactiveKernels 0.2.396, compiled NUTS and a compiled warm-up gave such a
  model wrong numbers from the second pass of the loop on, with `logdensity` and
  `ad_backend` and with a gradient of `ad_value_and_gradient_kernel`. 0.1.96
  with the ReactiveKernels that it pins, 0.2.267, gave the right ones.
  - **0.1.96 has the fault with later ReactiveKernels, which it admits.** With
    0.2.394 and 0.2.403, compiled NUTS and a compiled warm-up gave wrong numbers
    from the second pass on; by reading, every version from 0.2.281 to 0.2.404
    has it. If your environment has one of these and your model has such a loop,
    move to 0.1.97, or keep 0.1.96 with ReactiveKernels 0.2.267, and sample the
    model again.
  - The repair is in the pinned commit and in ReactiveKernels 0.2.405 and later.
  - **On Julia 1.12 a registered Enzyme still gets such a loop wrong,** from its
    second pass on and without an error. The same loop in plain Julia is wrong
    too, so this fault is Enzyme's, and the repair in ReactiveKernels does not
    reach it. It was seen with this version on Julia 1.12.7, with Enzyme
    0.13.234 and 0.13.238. ReactiveKernels' changelog names 0.13.233 too, and
    says that Julia 1.10 gives the right numbers. Enzyme's `dogfood` line with
    its repair `noinline_replaced_calls` gave them on Julia 1.12.7. The tests of
    this version ran on Julia 1.10, with an Enzyme of that line.
  - Another commit of ReactiveKernels is numbered 0.2.399 too and lacks the
    repair. The bound cannot tell the two apart, so name the source by the
    commit that the README gives.
- **Breaking: the environment has two more packages, ReactiveKernelsCpp and
  ReactiveKernelsJAX.** ReactiveKernels moved its C++ back end into the first
  (0.2.346) and its JAX back end into the second (0.2.395); both live in its
  repository. This package depends on both and loads them, so the C++ and the
  JAX of a method need nothing new in your text. ReactiveKernelsPPL writes the
  JAX of a model only where ReactiveKernelsJAX is loaded. Whoever names the
  sources of the unregistered dependencies by hand, as the recipe in the
  README does, and resolves with the Pkg of Julia 1.12 or older, adds
  them: the repository of ReactiveKernels at the pinned commit, with
  `subdir = "packages/ReactiveKernelsCpp"` and with
  `subdir = "packages/ReactiveKernelsJAX"`. The same holds for the
  environment of a package that depends on this one. A tool that reads
  this package's own `[sources]` finds them there, as the Pkg of Julia
  1.13 and later does for a package added by its URL. That this package loads
  ReactiveKernelsCpp is a stopgap: a later version will load the C++ of a
  method only together with it, so that a caller writes
  `using ReactiveKernelsCpp`, and that change will stand under **Breaking**.
- **The bound for ReactiveKernelsPPL is 0.2.150.** It was 0.2. An earlier
  version does not load beside ReactiveKernels 0.2.346 or later, by
  ReactiveKernels' changelog. The tests run with 0.2.162.
- **ReactiveKernels warns about a name that nothing defines** (0.2.348).
  Where the code of a kernel uses a name that its module does not define,
  such as a misspelled function, `prepare` prints a warning once in a
  process for each name and place. Until then nothing was said before the
  first call threw `UndefVarError`. What a kernel computes does not change.
- **A value can change in its last digits, and a wrong value can become a
  right one.** ReactiveKernels' repairs of wrong results stand under
  **Fixed** in its changelog. Emit a JAX module again that an earlier version
  wrote: from 0.2.281 to 0.2.396 ReactiveKernels repaired many values that
  such a module gave wrong without a message. A sum can be added in another
  order, so it can end in other last digits: in a C++ text since
  ReactiveKernels 0.2.303 (`sum` of 16 or more numbers, and matrix products),
  and in compiled Julia since 0.2.343, for matrices since 0.2.387
  (neighbouring elementwise steps and the sums over them run as one loop). So a
  chain that compiled Julia runs from the same seed can leave the path that it
  took in 0.1.96. Since 0.2.387 a regression in `Float32` whose data are bound
  gives a `Float32`, where it gave a `Float64`.
- **Two repairs change values of a kernel with a `@plate`.** Since 0.2.374 a sum
  over the cells keeps whole numbers in their cells, as Julia does. Before, such
  a sum could wrap around in another place, and one over times in nanoseconds
  could lose its value. The cells run a loop of their own now, which takes
  longer. Since 0.2.377 a selection by an index that the cell computes, such as
  `effect[groups[c]]`, uses that index where `effect` comes from an earlier
  dotted step. This package's own methods have no `@plate`; a model of yours, or
  one of BayesianRegressionModels, can.
- A call of a Julia function with a keyword before the `;` and one after it,
  as in `f(k=randn(rng), randn(rng); scale=2)`, builds. 0.1.96 stopped there
  with Julia's "invalid syntax", because ReactiveKernels 0.2.267 wrote that
  call with two parts after a `;`.
- **`only_saves_work` is ReactiveKernels' name alone.** Up to 0.1.96 this
  package defined it where ReactiveKernels had none, with a docstring of its
  own. `?only_saves_work` now shows ReactiveKernels' docstring, which speaks
  of the text of a kernel. What the mark means in a method of a state is in
  the docstring of `check_only_saves_work` and in the README: which targets
  run the guarded statements always, the exception around a call of the
  model, and the fixed form. Nothing changes in what a method does.
- **The package pins MutatingFunctions at `9a8d312f` (0.1.15), its published
  head.** It pinned `ec7c2c24` (0.1.13). Its `apply!!` with `copy` fills the
  cache for a matrix too, where it made a new array. With a vector as the cache,
  `broadcast` returns a number or a tuple as it is, where it made a vector of it;
  no method of this package has such a call. The lowest version stays 0.1.10.
- **The package pins Treebars at `d0d1b392` (0.1.22), its published head.**
  It pinned `36a24268` (0.1.14), while its tests on our own hosts ran with a
  later commit. The tests' environment now names the pinned commit, so every
  host builds with what the recipe installs.
- The tests run against BayesianRegressionModels 0.3.173 (`44d37a04`) and
  ReactiveKernelsPPL 0.2.162 (`d9d939fd`). The tests' environment names four
  more packages at their published heads, where the hosted tests ran with older
  commits than our own hosts: MutatingFunctions 0.1.15, WarmupHMC 0.3.63
  (`7037e752`), PowerScaling 0.1.4 (`a026bac6`) and
  ReparametrizableDistributions 0.4.0 (`d035c4fe`).
  Distributions, Pathfinder and SpecialFunctions are at the commits that
  BayesianRegressionModels 0.3.173 or WarmupHMC 0.3.63 name.
- `zero.(x)` stands for `zero(x)` beside a dotted operation at four places of
  the warm-up's sums and of L-BFGS. The values are the same. ReactiveKernels
  0.2.289 gives `zero(x)` of an array a step of its own there, which the
  compiled Julia form does not write out.

### The manual is built on GitHub and is online

- **New: the manual of `master` is online at
  <https://nsiccha.github.io/ReactiveKernelMethods.jl/>.**
  `.github/workflows/Docs.yml` builds it at every push to `master` and puts it
  online, and "Run workflow" does so on demand. Nothing runs on a pull
  request, on a tag or on a push to another branch: the site has one version,
  under `dev/`, and its root leads there.
- **New: `docs/environment.jl <directory>` builds the manual's environment.**
  Julia 1.10 reads no `[sources]` table. The script hands Pkg this checkout by
  path and every pinned package at the commit that the nearest table names, by
  the rule of `test/environment.jl` with `docs/Project.toml` in the place of
  `test/Project.toml`; `julia --project=<directory> docs/make.jl` then builds
  the manual. `docs/environment.jl --pins` prints each pin and the table it
  comes from and builds nothing. The recipe in the README stands as it was.
- **New: `docs/deploy.jl` writes the built pages to the branch `gh-pages`.**
  The workflow runs it in a step of its own, the one step with the token that
  can write the repository. The build before it, which installs the site's
  npm packages and runs them, has no token in its environment. In a local
  build `docs/deploy.jl` says that it found nothing to deploy and writes
  nothing. `docs/make.jl` builds the pages and writes to no branch; on
  GitHub's runner, for `master`, it builds them for the address under `dev/`.
- `test/environment.jl` reads the tables for both: `collect_pins` takes the
  nearest tables as an argument, and the file's command line is read only
  where the file is the script that Julia was started with. For the tests,
  `--pins` prints what it printed, and the build is unchanged.
- **What to make of a red run of `Docs`,** by the step that failed. "Build the
  manual's environment": a table names a commit that cannot be fetched, Pkg
  refuses the pins together, or a package does not compile, this one
  included: that step compiles every package, so a push to `master` that does
  not compile fails there. For the first two, `docs/environment.jl --pins`
  shows the pins and any conflict. "Build the manual": a page's program is
  stale or a page gives a warning, which a local build shows too, or the
  download of the site's npm packages failed. "Write the pages to gh-pages":
  the write was refused. A later step: GitHub did not take the site; the
  pages are on `gh-pages`, and a second run puts them online.

### NUTS draws its random numbers from a chain's stream: `nuts_randomness(:stream)`

- `nuts_randomness(:stream)` gives a NUTS method its random draws as kernels
  of the package, as `warmuphmc_randomness(:stream)` gives them to the
  warm-ups. The method takes one integer for each chain, `chain_key`, and the
  number of the transition, and calls no function of the host for its draws.
  - `reactive_nuts_method` takes `chain_key` and `transition` in place of
    `key`, and returns `transition` one higher. `transition` is 1 where the
    caller gives none.
  - `nuts_segment_method`, `nuts_advance_method`, `nuts_advance_kernel` and
    `nuts_step_size_search_method` have the new keyword `randomness`. Its
    default, `nothing`, is the numbers that the caller supplies, as before.
    With a stream a segment takes `chain_key` and `first_transition` and
    returns `first_transition` moved on by its `n_transitions`. The one-step
    entry takes `chain_key` and `transition`. The search takes `chain_key` in
    place of `normals`.
  - One integer belongs to one chain. Its transitions count from 1, and its
    step-size search draws under number 0. A chain is the same transition by
    transition, in segments and one leapfrog step at a time. A number below 1
    is refused on every target, by compiled code too.
  - It takes every metric and every rule that the method takes with supplied
    numbers, for `Float64` and `Float32`. A `Float32` module for JAX is refused
    where it is emitted, because no run has shown yet that it draws Julia's
    numbers.
- `jax_nuts_source`, `nuts_cpp_source` and `nuts_transition_kernel` take such
  a method. `rkm_nuts.bind_nuts` then gives
  `step(chain_key, transition, position, ...)`. The JAX module needs JAX's
  64-bit mode and refuses to run without it.
  - The C++ of a dense metric that draws from a stream needs the headers of
    Eigen (`-isystem /path/to/eigen3`), because it factors the metric in every
    transition. With supplied numbers a dense metric needs them for its matrix
    products alone, as before, and `-DRK_CPP_MATVEC_LOOP` runs those without
    Eigen. The README has a table for each metric, under "Portable C++ and C".
- `stream_key` and `stream_fold` have a Python module of their own,
  `rkm_stream`. `rkm_warmuphmc` has both names as before. A caller who copies
  the package's Python files one by one takes `rkm_stream.py` too;
  `python/rkm_fits.py` lists it.
- The numbers of `:native`, `:injected` and `:injected_graph` are unchanged,
  and so are the programs of the methods that read supplied numbers.

### A `Float32` warm-up with a stream runs as a JAX module from the builder's state

- **Repaired: a `Float32` warm-up with a stream as a JAX module, from the
  state that Python's builder gives.** 0.1.96 lists it under "Broken in this
  version". `rkm_warmuphmc.warmuphmc_state` gave every key of the state as a
  64-bit integer, and JAX refused the module: "TypeError: cond branches must
  have equal output types but they differ". For a `float32` export the
  builder now gives the keys that a round computes as JAX's typed keys, of
  the same bits. A `Float32` module computes them in that form. The chain's
  own key stays the integer, and the chain needs JAX's 64-bit mode as before.
  - A caller of the builder changes nothing. A state that a caller wrote by
    hand for such a module needs the same form: the chain's key as the
    integer, every other key of the stream as a typed JAX key.
  - `test/warmup_draws.jl` asks that the module agrees with the interpreter
    from the builder's state, and no longer counts the form as broken. In
    the hosted run of 0.1.96 the module agreed from a state in which the test
    had written the typed keys itself.
  - A `float64` export gets the state it got before.

### A vector of draws as long as a computed `Float32` vector is `Float32`

- **Breaking: a vector of draws as long as a `Float32` vector that the
  method computes is `Float32`.** 0.1.96 lists the form under "Broken in
  this version": `rand(rng, length(y))` and `randn(rng, length(y))` gave
  64-bit numbers where `y` was computed, as in `y = 2f0 .* x`, and `Float32`
  ones only where `y` was an input of the method. Now the draws have the
  vector's type in both places: the stream's normal numbers rounded, and its
  uniform numbers rounded toward zero.
  - What to change: nothing where the `Float32` numbers are wanted. A method
    that relied on the 64-bit numbers writes the type,
    `randn(rng, Float64, length(y))`, which gives them for every `y`.
  - The build chooses a draw's type where it builds the draw. It has the type
    of an input by then, and for a computed vector it now asks the lines
    before the draw. So a draw as long as a computed vector has the float
    type of that vector: `Float32` for a `Float32` vector, and 64-bit numbers
    for a `Float64` vector and for a vector of integers.
  - Where the lines before the draw do not give the type, the draw converts
    its numbers when the method runs, to the float type of the vector's
    elements, which is the same rule. No test has a method whose own draw
    gets there. The test calls the two updates of that draw by name, for a
    `Float32`, a `Float64` and an `Int` vector.
  - A draw as long as an input vector, or as long as a `Float64` vector, is
    built as before, with the same numbers. Every vector of draws in the
    package's own samplers is as long as `position`, an input of its method.
  - `test/random_draws.jl` asks for the vector's type without `broken=`, for
    uniform and normal numbers, from the interpreter and from compiled Julia,
    and runs the same lines for a `Float64` vector and for a vector of
    integers. It also asks the build which draw it took for the computed
    vector, so that a build which did not find the vector's type fails the
    test. For that it reads how the build names its quantities.
- **Fixed: a vector of draws as long as a `Float32` matrix is a vector of
  64-bit numbers,** as it is for a `Float64` matrix, whether the matrix is an
  input of the method or computed in it. The `Float32` numbers are for a draw
  as long as a `Float32` vector, as `docs/src/draws.md` says throughout:
  only a vector can stand where the vector of draws stands.
  - What 0.1.96 gave for an input matrix, by reading; no run: a draw that
    gives no vector. For a matrix of several rows and several columns it
    stops, in the build or in the run. For a matrix of one row it gives a
    square matrix of numbers, and for a matrix of several rows and one
    column a matrix of one column.
  - One place differs. Where the build has no type for the matrix as it
    builds the draw, the draw converts when the method runs, and a `Float32`
    matrix gets `Float32` numbers. No test has a method whose own draw gets
    there.
  - `test/random_draws.jl` draws as long as a `Float32` matrix of one row and
    of several rows, given and computed, from the interpreter and from
    compiled Julia.

### A 32-bit JAX module takes the stream of a transition, its key as a typed JAX key

- **Repaired: the key of `random_stream(seed, t, 0)` in a 32-bit JAX module,
  as one of JAX's typed keys.** 0.1.96 lists the form under "Broken in this
  version": the `hmc` module of a `Float32` position, run without JAX's
  64-bit mode, refused such a key with "ValueError: Cannot
  convert_element_type from key<fry> to int32". The repair is in
  ReactiveKernels 0.2.345, and this version's floor for ReactiveKernels is at
  or above it. No code of this package changes.
  - What was wrong: a `Float32` module converted every 64-bit integer that a
    step returns to JAX's 32-bit integer, unless the step itself draws. The
    step that reads the key out of the stream draws nothing, and so does the
    one that joins the stream of its key and its counter. From 0.2.345 such
    a step hands a typed key on.
  - A caller changes nothing. The typed key is made as `docs/src/draws.md`
    shows: of the key's two 32-bit words, the high word first.
  - `test/random_draws.jl` gives the `hmc` module two such streams and asks,
    without `broken=`, that each step agrees with compiled Julia: the
    decision exactly, the position and the logarithm of the acceptance
    probability to `Float32` rounding. The stream that the step returns has
    to be the one it was given, its key as a typed key of the same two
    words, moved on to compiled Julia's counter.
  - By ReactiveKernels' account of 0.2.345, not run here: a `Float32` module
    no longer refuses a typed key where it enters as an argument that a
    kernel declares `Int64`. A key given by mistake in the place of a count
    is then refused by JAX, at the first arithmetic on it.
- **`rkm_stream.stream_key` gives another reason where JAX's 64-bit mode is
  off.** It said that a chain's key is a 64-bit integer "and a 32-bit module
  holds a typed JAX key instead". No test runs a chain with a stream without
  that mode, and no builder makes its state. It now says that JAX has no
  64-bit integer without that mode. The docstring says the same.

### A resolved method for many chains at once on a device

- **New: `prepare_device(program, prototypes; chains, ...)`** compiles a method
  from `resolve_method` into one kernel of ReactiveKernels' device form
  (`ReactiveKernels.ProceduresDevice`) and sets aside the storage of every
  chain. `transition!(device, results, inputs)` runs it once for all chains, on
  a graphics card or on the CPU, with named tuples under the method's own names
  and the chains on the last axis of every array. It is a method of
  ReactiveKernels' function of that name, which this package exports.
  - `shared` names the inputs that all chains read from one value. `keep` names
    values that stay on the device between calls: this package adds methods to
    `ReactiveKernels.ProceduresDevice.keep!` and `kept`, which set and read
    them, and exports neither. A kept input that the program does not return is
    refused, because every call would start from the same value.
  - A chain draws from its own stream inside the kernel. One stream for all
    chains is refused, in `shared`, inside a shared record and in `keep!`,
    because they would draw the same numbers. A NUTS method with a stream
    (`nuts_randomness(:stream)`) takes each chain's key, and one that makes
    transitions the number of the chain's next one, which counts from 1. A
    number below 1 is an error that its kernel throws.
  - `gradient = :eval => kernel` and `bindings` answer the method's black boxes
    inside the kernel, by a `PureKernel` that is inlined or by a function. A
    black box without an answer is refused where the method is prepared.
  - A gradient that ReactiveKernels derives, by `ad_value_and_gradient_kernel`
    with `AutoEnzyme()`, is taken inside the kernel too, in the storage of the
    chain. It can answer a black box or stand in a kernel of the method, as in
    a warm-up that is built with `logdensity`.
  - `backend`, `to` and `storage` choose where the kernel runs and how much
    storage a chain gets. The package depends on no back end: load
    KernelAbstractions for one.
- **New: `device_failure(device, number)`** says what the number means that
  `transition!` returns for a chain that failed. Look at the numbers after every
  call.
  - An error that a target throws ends its chain alone on a back end. The chain
    has the number -9, which can also stand for storage that ran out before the
    error, and the other chains have their results.
  - With ordinary arrays and no back end the error has no number and ends the
    call for all chains. Return `NaN` or `-Inf` where a target has no value:
    that is a result wherever the chain runs.
  - With ordinary arrays and no back end, a function in `bindings` that is only
    for a `Vector` gets copies, which every call allocates. A method that
    updates in place, slice by slice, an array that the chains keep ends its
    first such call with ReactiveKernels' `KeptChanged`: set what they keep
    again with `keep!`.

### Two refusals advise what their reader can do

- **Fixed: the refusal of a copy between two fields that do not have the same
  `PureKernel`.** `resolve_method` takes two fields for one equation only where
  both have the same `PureKernel`, and each call of `PureKernel` makes another,
  also from one specification. The refusal said "the two have different
  equations" and advised "Give the two fields one equation". An author who
  then wrote the one specification for each field met the same refusal.
  - It now says that the two fields do not have the same `PureKernel` and that
    two made from one specification count as two equations. It advises to give
    both fields the same `PureKernel` if they have one equation.
  - What is refused is as before, and so is the other advice,
    `cache_mode=:auto`.
- **Fixed: the refusal of a fit with `device=:gpu` whose Python cannot import
  `treebars`** no longer advises to add Treebars.jl to the Julia environment.
  Treebars is a dependency of this package, so the environment has it.
  - Where Julia found Treebars.jl's `python` directory and put it on Python's
    path, the refusal names the directory and gives no advice: the import
    failed for another reason, which Python's words say.
  - Where Julia found no such directory, the refusal says so and advises to
    put it on PYTHONPATH.

### A function `f!` can be given what its own line makes

- **A function whose name ends in `!` can write into an array that the same
  line makes, in an update and in an equation of a state:**
  `x = sort!(copy(x))`, `t = sum(sort!(copy(x)))` and
  `x = mul!(similar(x), A, x)`. So can it where the array is a draw, as in
  `p = mul!(similar(p), L, randn(rng, length(p)))`, the value of a method, or
  a choice that the build decides. The package gives the parts of such a line
  names of their own, and ReactiveKernels refuses a write into a name since
  0.2.305. The function now gets a copy there. 0.1.96 is pinned to
  ReactiveKernels 0.2.267, which has no such check.
- **The same holds**
  - for a view of such an array, as in
    `Y = lmul!(2.0, reshape(randn(rng, length(Y)), 2, 3))` and
    `sort!(vec(copy(x)))`;
  - for `x[order]` with a vector of indices, which Julia makes anew, also
    where the index is a field, as in `sort!(x[place.order])`;
  - for a function that writes and is handed to another one, as in
    `sum(c -> maximum(sort!(c)), eachcol(copy(A)))`, in the `do` block of
    such a call and in `foldl((u, v) -> (u .+= v; u), (x, w); init=zero(x))`;
    and
  - for one that is called where it is written, as in
    `(v -> sum(sort!(v)))(copy(x))`.
- **What it costs: one copy of each array that such a call is given under such
  a name,** also of one that it only reads. A line with a draw, a call of a
  method or a choice of the build has such names always. Another line has
  them only where it also calls a function given in `bindings`, or gives one
  to a call. A call that writes nothing gets no copy, as in
  `p = L * randn(rng, length(p))`.
- **A tuple, a named tuple or an array of arrays is given with a copy of each
  array in it.** In an equation of a state, so is any other value that can
  hold an array, as the factor in
  `F = lowrankupdate!(cholesky(A), total_of(w) .* v)`. By its source,
  ReactiveKernels translates no copy of such a value to JAX, and stops with an
  error. In an update the value is given as it is, since the line computes it
  anew each time.
- **An equation of a state has the right value each time.** With `total_of`
  given in `bindings`, `scaled = lmul!(total_of(w), copy(x))` keeps `copy(x)`
  for the next value of `scaled`. By its source, 0.1.96 lets `lmul!` write
  into the kept array, so that the second value starts from the first.
- **What the text names is not written.** `sort!(x)`, `sort!(vec(x))`,
  `sort!(identity(x))`, `sort!(flag ? x : w)` and
  `append!(x, randn(rng, length(x)))` would write into the quantity `x`, and
  ReactiveKernels refuses them where the text is defined. Give the function a
  copy, as in `sort!(vec(copy(x)))`.
- **Breaking: a call of Julia's own that can hand on what the text names is
  refused there too,** as in `sort!(ifelse(flag, x, w))`. In Julia the line
  sorts `x` or `w` itself. The other calls are
  - `oftype(w, x)`, `convert(T, x)`, `float(x)`, `real(x)`, `conj(x)`,
    `values(x)`, `something(w, x)`, `coalesce(w, x)` and `x |> identity`;
  - an entry of what the line writes out, as `(x, w)[1]`, `(x, w)[1:2][1]` or
    `first((x, w))`, and one of `promote(w, x)`, `minmax(x, w)` or `reim(x)`;
  - `permutedims(x)`, `dropdims(A; dims=1)`, and `Bidiagonal`,
    `Tridiagonal`, `SymTridiagonal` and `UpperHessenberg` of the text's
    arrays; and
  - where the function that writes is Julia's own, `first(x)`, `last(x)`,
    `only(x)`, `maximum(x)`, `minimum(x)`, `max(x, w)`, `min(x, w)` and
    `clamp(x, w, v)`.

  Write into a copy, as in `sort!(copy(float(x)))`. The package sees the call
  in the text, and not the type of `x`. For an `x` of floating-point numbers,
  `float(x)` is `x` itself, and the line would sort your array. That is the
  case the refusal is for. For whole numbers `float` makes a new array, and
  the line is refused all the same. So it is with `convert` and `oftype` to
  another type, and with `permutedims` of a matrix. 0.1.96 has no such
  refusal. A `@kernel` without a state is checked by ReactiveKernels alone.
- **Breaking: a call of a function of your own is refused there if its value
  can hold an array that it was given,** as in `y = sort!(mine(x))`. Write
  into a copy, `y = sort!(copy(mine(x)))`. The build answers this when it
  knows the types:
  - A method of a state, an update and a kernel are read by their text. The
    line is built where the text returns a new array, as `2 .* v`.
  - Any other function, of the module or of `bindings`, is asked for the type
    of its value alone. The line is built where that holds no array: a number
    or a tuple of numbers, as in `scale!(total(x), copy(y))`. **So a line is
    refused that is right in Julia, where the function returns a new array.**
  - A line in which the function is given no array of the text is built, as
    `y = sort!(mine(copy(x)))`.
  - A line that writes into the call itself is asked the same, as
    `y = begin mine(x)[1] = 0.0; sum(x) end`.
  - A function of Julia's own is asked the same where it can hand on an entry
    of a tuple, of a named tuple or of an array of arrays, or the value of a
    function that it calls: `y = sort!(sum((x,)))`,
    `y = sort!(collect((x, w))[1])`, `y = sort!(map(v -> v, (x, w))[1])`. By
    its source, 0.1.96 builds the lines and hands them to the run. The sum of
    two arrays is new, and `sort!(sum((x, w)))` is built. Where the build does
    not know a type, as after a loop, it builds the line if the function makes
    a new value of whatever it is given, as in `sort!(s .+ 1)`. A range is no
    such value, since `s` could be a tuple of arrays: `sort!(vec(s)[1:2])` is
    refused there, and `sort!(copy(vec(s)[1:2]))` is built.
  - A function that the line writes out is refused where it writes into its own
    argument and a function of Julia's own gives it one of your arrays, as in
    `t = sum(v -> sum(sort!(v)), (x, w))`. By its source, 0.1.96 builds this
    line, which writes into `x` and `w`. Refused in the same way are
    `y = sum(sort!, (x, w))`, `y = (sort! ∘ vec)(x)`,
    `y = sort!.((x, w))[1]` and
    `y = foldl((u, v) -> (u .+= v; u), (x, w)[1:2])`. Write into a copy, as in
    `sort!(copy(v))`. Where the function is given the entries of a value, as
    in `y = map(sort!, mine(x, w))[1]`, a `copy` of that value has the same
    arrays, and the refusal says `deepcopy(mine(x, w))`. It says so too where
    a line writes into such an entry, as `[f][1][1] .= 0.0` does with
    `f = [x, w]`. A function that you hand to one of your own, as in
    `solve(v -> sort!(v), x)`, is not asked: `solve` can call it with an array
    that it made.
  - A condition says that the value is new only where the build decides it:
    that of a statement, and that of `c ? a : b`. An `if` without `else`, `&&`
    and `||` inside a right side are decided by the run, and so is a condition
    on a name, as on `n` after `n = length(x)`. There the line is refused if
    any case hands on such an array.

  An assignment is no such line: `y = mine(x)` gives `y` a value of its own.
- **Repaired: a function of the module let `sort!` write into `x` itself.** By
  its source, 0.1.96 hands `y = sort!(mine(x))` to the run as one equation.
  Where `mine` returns its argument, the quantity `x` is sorted without a
  word, and in the prepared Julia run the caller's own array, if no write has
  reached the input `x` before. With `mine` in `bindings` the value was
  copied, and `x` stayed as it was where Julia sorts it.
- **Breaking: an update that writes a field of a named tuple, or draws from a
  stream, has to be told it by its name.** Where `put_field!` writes a field
  of its argument, `put_field!(isnothing(part) ? m : q, 2.0)`,
  `put_field!(ifelse(flag, m, q), 2.0)` and `put_field!(identity(m), 2.0)`
  are refused when the method is built. The update gets a named tuple of its
  own there. By its source, 0.1.96 builds the first, the second for two named
  tuples of one shape and the third for one of numbers, writes into that
  named tuple, and leaves `m` as it was, without a word. Call the update with
  `m`, or in an `if` with a call for each; or with `copy(m)`, if `m` is to
  stay as it is. Refused in the same way are
  - an entry, as in `put_field!(rows[i], 2.0)`. Write `row = rows[i]`,
    `put_field!(row, 2.0)` and `rows[i] = row`; and
  - what a function of your own returns, as in `put_field!(mine(m), 2.0)`, or
    what one of Julia's own makes of it, as in
    `put_field!(ntuple(i -> m, 2)[1], 2.0)`, if it can be `m` or a named tuple
    inside of `m`. The value has no name, so nothing reads the write after the
    call. By its source, 0.1.96 builds the first line, and where `mine`
    returns its argument, `m` stays as it was. Call the update with `m`, or
    give the value a name first, `r = mine(m)`, and call it with `r`.

  The same holds for a named tuple inside a new one. Where `raise_inner!`
  writes `r.inner.first`, `raise_inner!((; inner=m))` and
  `raise_inner!(wrapped(m))` are refused, if `wrapped(m)` can have `m` as its
  field `inner`; and so is a draw from `r.stream` in an update that is told
  `(; stream=rng)`. By its source, 0.1.96 builds these lines, and `m` stays as
  it was. Give the value a name first, or a copy, as in
  `raise_inner!((; inner=copy(m)))`.

  An update that gives the field itself a new value,
  `r.inner = (; first=2.0)`, is built. **Where it also writes a field of that
  new value, it is refused, although it is right:**

  ```julia
  renew!(r) = begin
      r.inner = (; first=2.0)
      r.inner.first = r.inner.first + 1.0
      out = r.inner.first
  end
  go!() = begin
      renew!((; inner=m))
  end
  ```

  By its source, 0.1.96 builds this and gives the right value: `out` is 3.0,
  and `m` stays as it is. The build does not follow the order of the two
  lines, and the second one alone would write into `m`. Give the new value a
  name of its own there:

  ```julia
  renew!(r) = begin
      inner = (; first=2.0)
      inner.first = inner.first + 1.0
      out = inner.first
  end
  ```

  An update that makes a named tuple under a name of its own and writes a
  field of it, as this one, is now also built where it is told what a call or
  a choice gives, as in `renew!(identity(m))`. By its source, 0.1.96 stops
  there with "cannot infer sampler layout for inner, inner_first".

  A method of a state writes its argument also where it assigns the name:

  ```julia
  widen!(r) = begin
      r = (; mu=r.mu, extra=1.0)
      out = r.mu + r.extra
  end
  go!() = begin
      widen!(mine(m))
  end
  ```

  0.1.96 builds `go!`. It is refused now if `mine(m)` can be `m`. Here `widen!`
  alone needs the new value, so give that a name of its own there, as in
  `wider = (; mu=r.mu, extra=1.0)`.

  A method and a kernel are read by their text, and the line is built where
  that writes out a new named tuple. Any other function is asked for the type
  of its value alone. **So a line is refused also where the function returns a
  new named tuple, if that has the fields and types of the one it was given,**
  and where the build does not know the type.

  Built as before are an update that only reads its argument, one that is told
  a number or an array, as in `move!(ifelse(forward, h, -h))`, and one that is
  told what a function makes of other things: `draw!(random_stream(seed, t, 0))`,
  or a named tuple with other fields.
- **Repaired: a named tuple that is a part of a larger value,** as in
  `(flag ? p : q).shift`, `f((p, q))`, `f(p...)` and `r = flag ? p : q`. By
  its source, 0.1.96 stops there with a `TypeError` if a method of the state
  writes a field of `p`. The last form needs an example of `r` in `hints`,
  like every choice that the run makes.
- **Breaking: a field of a name that the same right side assigns is refused,**
  as `r.b` in `t = sum(map(v -> (r = (; b=v); sum(r.b)), (x, y)))`. The build
  knows the fields of the state's quantities alone, and would read the field
  of a state's `r`. Such a line is refused where it is defined, for its
  assignment (see "An assignment inside an expression" below).
  - By its source, 0.1.96 stops where the method is built, with a `TypeError`
    or with a shape that it does not know.
  - **What to change:** give `r` its value by a `let`, as in
    `v -> let r = (; b=v); sum(r.b) end`, or by `local r = (; b=v)`, or write
    the work as a function of the module. A name that a `let`, a loop or a
    function binds is read as in Julia ("A name that a line binds for itself is
    the line's own").
- **Repaired: a write into `values[family.scale]`, if `constants` fixes
  `family.scale` as the name of a field.** The entry is then the field of
  `values` itself, and the line is refused where the method is built. By its
  source, 0.1.96 takes it: `y = sort!(values[family.scale])` sorts the field
  too, and with a draw in the line the write goes into a copy.
- No text of the package gives a function that writes what another call can hand
  on. Outside the tests Julia's parser finds 18 calls of a name that ends in `!`
  in which an argument is more than a name, a field or an entry of one. By
  reading, one of them names an entry at a computed index, and the others give
  numbers, new arrays or what the update only reads. PreWarmupHMC has no such
  call.

### The scale of an HSGP cell is BayesianRegressionModels' function

- **Fixed: `brm_centering_kernels` centred two kinds of HSGP term on a scale
  that was not the model's, without a message.** The draws were of the right
  posterior, because the map and its Jacobian used the same scale; the
  warm-up adapted the centring of these cells on a wrong one.
  - A term over space and a period,
    `hsgp(east, north, month; periodic=:month)`: the frame read the spatial
    length scale as the period's and left out the spatial spectrum.
  - A grouped term whose level predictor has a covariate,
    `log(sd(hsgp(x))) ~ 1 + z + (1 | g)` with `hsgp_levels=true`: the frame
    left out the covariate's slope.

  The rows of BayesianRegressionModels up to 0.3.165 did not say either, and
  this package had formulas of its own for the squared-exponential and the
  periodic spectrum only. From BayesianRegressionModels 0.3.166 the rows name
  both (`spectrum = :space_periodic`, `kind = :log_linear_predictor`), and the
  scale of every HSGP cell is that package's function of the cell's scale
  record, `adaptive_centering_log_scale`, which a frame calls. This package
  has no formulas for the spectra any more.
- **New: a Matérn HSGP term is centred** (`cov=:matern32` and the other
  orders). Up to 0.1.96 `brm_centering_kernels` refused such a model with
  `unsupported HSGP spectrum matern`. A spectrum or a hyperparameter kind that
  BayesianRegressionModels adds later is covered once its function has it; a
  record the function has no formula for is refused there, with an
  `ArgumentError` that names it.
- **Breaking: the optional integration requires BayesianRegressionModels
  0.3.173 or later.** Versions 0.3.151 to 0.3.172 are no longer accepted:
  0.3.166 is the first with `adaptive_centering_scale_table` and
  `adaptive_centering_log_scale`, and 0.3.173 the first in which
  `adaptive_centering_problem` and `adaptive_centering_frame` take `block_means`.
  The test and held-out panel projects name a commit of 0.3.173.
- **Breaking: give BayesianRegressionModels' `adaptive_centering_problem` the
  option `block_means=false` where you use it beside `brm_centering_kernels`.**
  From 0.3.173 that wrapper samples the mean of a grouping's effects in a
  coordinate of its own by default, as for `mu ~ 1 + (1 | g)`. Its
  `adaptive_centering_frame`, from which the kernels are built, does not. Without
  the option the two have other coordinates, so one position is another point of
  the model in each. `export_brm_method` sets the option itself, for the kernels
  and for its native check. Its results and coordinates stay as they were, and
  `centering_options` in `native-check.json` names the option.
  - Not built: the kernels of a frame with `block_means=true` of a model that has
    such means. `brm_centering_kernels(rk; block_means=true)` stops there with
    Julia's error that the description has no field `paths`.
- **Breaking: `centering_kernels(rows)` on rows with an HSGP cell needs
  BayesianRegressionModels loaded.** Up to 0.1.96 rows written by hand built a
  frame with the package alone. Without BayesianRegressionModels the call now
  raises an `ArgumentError`: "an HSGP centering cell takes its scale from
  BayesianRegressionModels' `adaptive_centering_log_scale`: load that package
  (`using BayesianRegressionModels`)". `brm_centering_kernels` is a method of
  the extension and has the package loaded. Rows without an HSGP cell build as
  before.
- **Breaking, for rows written by hand only: a `:car` or `:cdar` cell whose
  hyperparameter has `kind=:log_predictor` is refused** (`unsupported
  centering hyperparameter kind log_predictor`). Up to 0.1.96 such a row
  built, because the field cells read their hyperparameters as the HSGP cells
  did. BayesianRegressionModels gives these cells bounded records only.
- To emit a frame with HSGP cells (`jax_kernels`, `cpp_source`),
  ReactiveKernels reads the source of that function from
  BayesianRegressionModels' ReactiveKernels extension, which loads once
  ReactiveKernelsPPL is loaded too. A session that built an `RKBRMI` model
  has both.
- The numbers of a frame that built before can differ in their last bits:
  the scale is summed in BayesianRegressionModels' order. That package
  computes it with double-precision constants, and a frame with
  `float_type=Float32` converts the result, so a single-precision frame
  decides whether a cell is on its floor (a spectral log scale at or below
  -110) on the single-precision number, natively as in an emitted program.
- The package calls no function of SpecialFunctions any more (it called
  `besselix` for the periodic spectrum). Its entries in `[deps]`, `[sources]`
  and `[compat]` stay in this version. The package's own code needs none of
  them any more, and ReactiveKernels has SpecialFunctions as a weak dependency
  only; taking a dependency out is a change of its own.
- Tests: `test/brm_centering.jl` holds the map, its inverse, the Jacobian and
  the geometry of a Matérn term, of a term over space and a period and of a
  grouped term with a covariate slope to BayesianRegressionModels' own map,
  in double precision to 1e-12 and in single precision to 1e-4.
  `test/centering_floor.jl` loads BayesianRegressionModels for its frames and
  runs in the group `brm`; `test/centering.jl` holds the refusal without the
  package; `test/logexp/runtests.jl` has no HSGP cell any more.
  `test/warmuphmc_hsgp_frame.jl` is new, in the group `brm` too: it emits a
  warm-up that adapts HSGP cells as a JAX module, and holds the module's values
  after its first change of centring, and after one more round, to the
  interpreter's.

### A chain's start from Pathfinder is a method of this package

- **Added: `pathfinder_start_method`.** It gives a chain its first point and
  its first diagonal metric, by the rules of WarmupHMC's default start: four
  paths of Pathfinder from uniform points, of which the one with the largest
  ELBO is taken, and up to ten batches of them where none gives a start. The
  point is the draw that the ELBO was taken from, and the metric is the
  diagonal of that Gaussian's covariance. One text runs in Julia, JAX and C++,
  for `Float64` and `Float32` positions.
- **Every outcome is a result, and none is a raise.** `usable` is false where no
  path gave a start. The method computes no importance weights, whose refusal
  ends a call of `pathfinder_method`.
- **Two checks refuse a Gaussian that is far too wide.** The log density at the
  draw may lie at most `10 * (length(position) + 10)` below the one at the
  path's iterate, and the Gaussian's variance along a change of the gradient
  may be at most `1e8` times the one that a step of the path measured there.
- **Where a Gaussian is refused, a second path runs** from the same point in the
  units that the first one measured, as in WarmupHMC. A target with the scales
  1e-12 and 0.5 gets a start with both scales in its metric that way.
- **From a given point** (`init_radius = nothing`) one path runs. A maximum gives
  no path, so the next ones start from the point moved by 0.05 and then by 1 in
  each coordinate, times a standard normal number; the last resort is the point
  itself with a unit metric.
- Differences from WarmupHMC: a first point is drawn again up to 100 times until
  the density is finite there (`max_tries`), where WarmupHMC gives the path up
  after one. Of the pairs that a path dropped for their curvature, the check
  asks one: the one with the largest `yᵀdiag(α)y / sᵀy`. And the units of the
  second path come from the last seven iterates of the first one, where
  WarmupHMC goes back to its sixth pair from the end that was not dropped. A
  path ends where the norm of the gradient is at most `sqrt(eps)` times
  `max(1, norm(position))`, or where a step raises the log density `l` by at
  most `100eps * max(1, abs(l))`; WarmupHMC's path asks for a gradient whose
  largest entry is at most 1e-8.

### The JAX runner starts its chains with this package's Pathfinder

- **Breaking: a `kind=:warmuphmc` export of an earlier version starts with
  `init="start"` alone.** An export now holds the chains' starts from
  Pathfinder, as `start.py` and `start_at_point.py`, and `WarmupHMCBundle`
  refuses the default `init="pathfinder"` and `"pathfinder_from_start"` without
  them. Export the model again. Who writes a bundle by hand calls the new
  `write_pathfinder_starts(directory, prototype)` and puts its result into
  `export.json` as `pathfinder`.
- **Every such start is another one for the same seed.** The runner took one
  path of BlackJAX's Pathfinder for each chain. It now takes the best of four,
  as WarmupHMC does, with the two checks and the second path above.
- **Added: `WarmupHMCBundle(...; pathfinder_paths)`,** the number of paths for
  each chain with `init="pathfinder"`. The default is the export's, four.
- The checks of a point near a maximum are now in `test/pathfinder_start.jl` and
  `test/warmuphmc_lanes.py`, in place of `test/warmuphmc_pathfinder.py`.
  `test/warmuphmc_pathfinder.jl` compares the starts with WarmupHMC's own.
- **Breaking: `pathfinder_start` of `python/rkm_warmuphmc.py` is removed.** For
  `position, metric, usable = pathfinder_start(key, f, d, dtype)`, write
  `jax_source(pathfinder_start_method(; value_and_gradient, position, control, rng))`
  to a file in Julia, bind the target there with
  `module.bind(value_and_gradient=...)`, and call `transition` with the inputs
  that `module.INPUTS` names. `rkm_warmuphmc.key_stream(key, dtype)` makes the
  input `rng` of a typed JAX key (`jax.random.key`), and not of a raw one, as
  `jax.random.PRNGKey` gives and the removed function took too. The results have
  the names `position`, `inverse_mass` and `usable`.
- Nothing in `python/` imports BlackJAX any more, and a fit's record of its
  environment does not name its version. The tests still compare with BlackJAX.

### The L-BFGS methods take no root and no logarithm of a negative number

- **Fixed: rounding could make an entry of the diagonal first inverse Hessian
  negative,** and `pathfinder_method` then raised a `DomainError` from its
  logarithm. In a search over eleven million pairs of badly scaled quadratics it
  happened in 2693. The rule is now written so that no term is negative, and so
  is the number under the root in the factors of Pathfinder's Gaussians.
- The last digits of `lbfgs_method` and `pathfinder_method` change with it.

### The Pareto smoothing runs once in a call of `pathfinder_method` and of `importance_resampling_method`

- **It ran twice in 0.1.95 and 0.1.96,** once for the weights and once for
  their Pareto shape. The results are the same.

### A counted loop of which only the two exits differ holds its round once

- Where what follows a counted loop reads something that a call without a
  round has and a call with rounds lacks, `resolve_method` gives the loop two
  exits. Up to 0.1.96 such a loop also had its first round apart, as a second
  copy of the round, also where that copy was the same code. Now the printed
  form, the counts of `program_text`, `resolved_kernel_sites` and compiled
  Julia have the round once. `program_text` prints the loop as `repeat n times`
  with `body`, `finish` and `empty`, and `resolved_kernel_sites` names the
  round's region `:repeat`. A first round that is other code is printed as
  before, under `the first one apart`.
- **Breaking: `resolved_kernel_sites` gives another list for such a loop.**
  In 0.1.96 it named each black box of the round at two places, under
  `:first` and under `:body` of the loop's count. It now names one place,
  under `:repeat`, so the list is shorter. A caller that finds a loop's
  rounds by the names of their regions looks for `:repeat` too, and one that
  compares a number of places takes the new number. `program_text` shows the
  same change. The package's own programs, with a target that is a Julia
  function:
  - A step of MCLMC built with `cached` has one place, under `:repeat` of its
    row. It had two, under `:first` and `:body`.
  - The tuning of MCLMC has four: one outside every loop, and in each stage
    one under `:repeat` of the row. It had seven in 0.1.96.
  - A step of MCLMC built without `cached` keeps its two, and the NUTS
    segment without cached values keeps its two under BlackJAX's rule and
    its four under DynamicHMC's and Stan's rule. Under these two rules the
    first transition is other code than the later ones: it calls the target
    where it starts.
- The rounds that run are the same, so every value and every number of calls
  is too. The compiled driver holds the round's code once, and names that only
  a round uses can share an array.
- Emitted JAX makes every round in one `fori_loop` if everything the loop
  carries has a value before it. Where a round makes a value that the code
  after the loop reads and that has none before, JAX has the first round
  ahead of the loop as before. The documented HMC sampler is such a program:
  a round makes the pair of log density and gradient, and the log density is
  taken from it after the loop. Emitted C++, C and WebAssembly have both
  copies as before: the loop that ReactiveKernels offers for two exits takes a
  first round.
- The documented HMC sampler has 21 instructions where it had 25 and calls the
  target at one place where it had two
  (`generated/samplers/programs/hmc.txt`, `generated/samplers/julia/hmc.jl`).
- The checker still follows the first round by itself, since a fault can be
  one of that round alone. It names such a place under `first`, also where the
  text has one `body`.

### The default of an argument sees the arguments declared before it

- **Breaking: a default no longer reads an argument that is declared after
  it and that the call gives.** As in Julia, the default of an argument sees
  the arguments declared before it: the positional ones from left to right,
  then those after the `;`. One declared after it is what the name means
  outside the call: a field of the state, or a name of `constants` or of
  `bindings`. That is so whether the call gives the later argument or leaves
  it out. In 0.1.96 it was so only where the call left it out, and not in a
  free update whose body assigns the later argument.
  - `f!(z, n=2k; k=3)`, called with `k=7`: `n` is twice the `k` of the state.
    In 0.1.95 and in 0.1.96 it was 14, twice the 7 that the call gives.
  - `f!(z; n=2k, k=3)`, called with `k=7`, is the same.
  - `f!(z; r=rng, rng)`, called with `rng=other`: `r` is the state's stream,
    and a draw from `r` moves that stream on. In 0.1.96 `r` was `other`.
  - A name that the default calls is looked up the same way. In
    `f!(z; a=g!(z), g!)` the default calls the state's update `g!`, also
    where the call gives another update under that name. In 0.1.96 it called
    the given one. A function of Julia is Julia's whatever an argument is
    called, as before: `f!(x; n=length(x), length=2.0)` is built, and `n` is
    the length of `x`.
  - A free update whose body assigns the later argument, as
    `f!(z, a=2n; n=5.0)` with `n += 1` in its body: `a` is twice the `n` of
    the state. In 0.1.96 the default read the update's own `n`: the 7 of a
    call that gives it, and where the call leaves it out a name that has no
    value yet. Read in the source of 0.1.96, and not run.
  - To keep the old value, declare `k` before `n`, or compute `n` in the
    body.
- **Breaking: where such a name is nothing outside the call, the text is
  refused where the method is built.** Julia stops there with
  `UndefVarError`. In 0.1.96 the call that gives the later argument was
  built.
  - A name that the default reads: the refusal names both arguments and says
    that a default sees only the arguments declared before it.
  - An update that the default calls, as `g!` in `f!(z; a=g!(z), g!)` where
    neither the state nor the module has a `g!`: the refusal says the same,
    and that no update of that name is defined outside the call. In 0.1.96
    the default called the update that the call gives.
- No update of this package has a default that reads or calls an argument
  declared after it, and none of PreWarmupHMC: outside the tests of this
  entry Julia's parser finds one in both repositories, in the test of 0.1.96
  for the call that leaves both out.
- The defaults in the header of a state are equations, as in 0.1.96, and are
  not changed.

### A name beside a later step is read where Julia reads it

- **Breaking: at three places a name is now read before a step that stands
  after it.** Julia reads a name when it comes to it. Up to 0.1.96 these three
  places read it after the step, which the changelog of 0.1.96 names as not
  repaired. `step!()` below adds one to `n`, which is 1.
  - The call of an update: `update!(n, step!())` gives the update 1, and
    `update!(; a=n, k=step!())` too. Both gave 2.
  - A named tuple: `(; a=n, b=step!())` has `a` as 1. It had 2.
  - A `return` of several values: `return n, step!()` returns 1 first, where
    it returned 2. This holds for a computed value as well, which 0.1.96 did
    not say: `return 2n, step!()` returns 2 first, where it returned 4.
  - Unchanged: in a call with a keyword, a name alone before the `;`, or a
    field one dot deep, is read when the call is made, after the step. That
    is what Julia 1.10 to 1.13 do, for an update as for a function.
  - To keep the old value, write the step as a statement of its own before
    the line.
- **Breaking: a name given to a keyword written with a comma is read where
  Julia gathers the keywords,** in a call that has something after the `;`:
  after the arguments before the `;`, and before those after it. Up to 0.1.96
  the call of an update read such a name when it made the call, after every
  step.
  - `update!(a=n, step!(); k=step!())` gives `a` the 2 from between the two
    steps. It gave 3.
  - `update!(a=n, 1; k=step!())` gives `a` 1. It gave 2.
  - Unchanged: `update!(a=n, step!(); k=1)` gives `a` 2, and so does
    `update!(a=n, step!(), k=1)`, where nothing stands after the `;`.
  - A field one dot deep, `a=m.n`, is read as the name is. Julia 1.10 to 1.13
    do so. Julia 1.14.0-beta2 reads the field where it stands, before the
    step, and means to: its new lowering counts a field as a call.
  - A call of a Julia function, `f(a=n, step!(); k=1)`, gives `a` 2 as well
    with ReactiveKernels 0.2.330 or later, which takes a call with a keyword
    on each side of the `;`. With 0.2.267, which 0.1.95 and 0.1.96 pin, the
    text is refused where it is defined.
  - Julia's parser finds a call that has a keyword on each side of the `;`
    once outside the tests of this entry, in the package and in PreWarmupHMC:
    in a test of 0.1.96 in which every argument is a draw, whose order is as
    it was.
- **Breaking: in a dotted call every keyword is computed after the arguments
  that are none,** as in Julia: those written with a comma first, then those
  after the `;`. 0.1.96 computed a keyword written with a comma where it
  stood, which changes the value of a call with a keyword on each side of the
  `;`. 0.1.95 refused such a call beside a step where the text is defined.
  - `f.(a=n, step!(); k=1)` gives `a` 2, the value after the step. 0.1.96
    gave 1.
  - `f.(a=2n, step!(); k=1)` gives `a` 4. A field, `a=m.n`, is read after the
    step too.
  - `f.(a=step!(), step!(); k=1)` runs the step of `a` last.
  - Unchanged: `f.(1, a=n; k=step!())` gives `a` 1, since a dotted call
    computes its keywords from left to right.
  - No text of the package or of PreWarmupHMC has a dotted call with a keyword
    before the `;`: Julia's parser finds the form only in the tests of this
    entry.
- A dotted call with a keyword and no `;`, as `f.(x, a=1)`, has Julia's value,
  which is that of `f.(x; a=1)`. ReactiveKernels takes the form since 0.2.341.
  With 0.2.267, which 0.1.96 pins, the text was built and its run stopped at a
  `MethodError`.
- **What the call gets for such a name is what Julia's call gets,** at every
  place where Julia reads the name before the step: in the call of a Julia
  function and of an update, in a named tuple and in a `return`. Julia hands
  on what the name held there. A later step that writes into that array or
  record is seen through it, and one that gives the name another value is
  not. The steps are read from the texts of the state's methods.
  - The steps write into it and do not give the name another value: the call
    gets it with what they wrote. In `x = total(w, poke!())`, where `poke!`
    does `w[1] = 5.0`, the total has the 5. 0.1.96 held the name before the
    step. Read in its source, and not run. In `update!(rng, randn(rng))` the
    update gets the stream after the draw, as before.
  - They give the name another value and do not write into the old one: the
    call gets the value of before, a number, an array or a named tuple. In
    `x = total(w, renew!())`, where `renew!` does `w = 0 .* w`, it is the
    total of the old `w`. What a step does after it gave the name another
    value is done to the new one.
  - An expression that hands on the array itself is computed after such a
    step as well: `flag ? w : v`, `ifelse(flag, w, v)`, `something(w, v)`,
    `coalesce(w, v)`, `(w, 2.0)`, `vec(w)`, `w'`, `transpose(w)`,
    `reshape(w, 2, 1)`, `view(w, 1:2)`, `selectdim(w, 1, 2)`,
    `dropdims(w; dims=1)`, `identity(w)`, and the matrix in `Symmetric`,
    `Hermitian` and the four triangular types. What is computed from the
    array, as `sum(w)`, `w[1]` or `w .+ 1`, is computed where it stands. So
    is `w` itself as an entry of a tuple that the line writes, `(w, v)[1]`.
    Julia does the same but for a part of a larger dotted expression, as
    `w .+ 1` in `(w .+ 1) .* poke!()`, which it computes last. See "Known:
    sixteen forms that give another value than in Julia" below.
  - `oftype(v, w)` hands on `w` itself where `w` has the type of `v`, and a
    new array otherwise. Before a step that writes into `w` it is refused.
  - The build holds the result of any other function in a name of its own.
    It stops there where it knows no shape for the result, as for
    `Diagonal(w)`, `eachrow(w)` and a function of your own that returns the
    array that it was given. Where a later step can write into what such a
    function was given, see the refusals below.
  - **What a call returns can be what it was given.** With `same(p) = p`,
    `same(m)` is `m` itself in Julia, so in
    `x = count_with(same(m), nudge!(m))`, where `nudge!` adds one to `m.n`,
    the call sees the new `n`. In 0.1.96 it got the one of before the step,
    without a word. The pass of 0.1.96 that reads the updates was run alone:
    it makes `value = same(m)` a statement in front of the step. That the
    build stores there what `m` holds then was read, and no method was built.
    The line is refused now where the call can return what the step writes
    into, and built where a text shows that the value is a new one, as
    `fresh(p) = 2 .* p` does. See the refusals below.
  - Two draws in one line are built as before, as in
    `randn(rng, length(w)) .+ randn(rng, length(w))`: what a draw returns is
    a value of its own. So is what a method of the state returns that only
    reads `rng` and draws.
  - Two names of one value are followed: `__self__.w` is `w`, and with the
    equation `near = m` a step that writes `m.w[1]` writes into `near.w`.
  - A step that the state has no text of, such as an update defined outside
    it or one of a state that it holds: the build asks what the step can
    write. The call is built where that cannot change what the name holds and
    where the name is a number. It is built too where the call and the step
    are given the same record, as in `update!(m, poke!(m))`, and where the
    call is given a record of which the step leaves a field alone.
  - A step that is given an update, as `call_it!(poke!)`, is read with the
    text of `poke!`. Where the step is an argument of the method itself, as
    `f!()` in `with_step!(; f!)`, the build asks what it can write.
  - A value with fields that is no named tuple, as a Cholesky factor, is
    handed on as itself. In `rescale!(F, step!())` the update writes into the
    field of `F`, as in `rescale!(F, 2.0)`.
  - An array that an update is given is still a copy of its own, unlike in
    Julia. With `c = poke!()` and then `read!(v, c)` in `go!(v)`, the call
    `go!(w)` reads the `w` of before `poke!`. In one line,
    `go!(v) = read!(v, poke!())`, it is refused, see below.
- **The target of a copy is no such name:** in `copy!(w, step!())` Julia
  writes into the array that `w` holds before the step. The same for
  `copyto!`, `copy!!`, and a field such as `copy!(m.w, step!())`.
  - Where the step leaves `w` alone, or writes into its array under this
    name, `w` has the copied values after the line, as in 0.1.96. What the
    second argument reads of `w` is from before the copy, as in
    `copy!(w, w .+ randn(rng, length(w)))`.
  - **Breaking: where the step gives `w` another value,** as `w = 0 .* w`
    does, that value stays, and the copy goes into the old array. 0.1.96
    copied into the new one: its syntax pass and its interpreter were run
    alone, in plain Julia.
  - **Breaking: where only some paths of the step do so,** or where it also
    writes into the old array, the text is refused where it is defined. So
    it is where such a path is never taken, and 0.1.96 gave Julia's value
    there.
  - **Breaking: where the step can write the array under another name,** or
    is an argument of the method and writes the array, the text is refused
    where the method is built, also where 0.1.96 gave Julia's value. So it
    is for `onto!(p) = copy!(p.w, poke!())`, called with `m`, where `poke!`
    writes into `m.w`, for `by!(f!) = copy!(w, f!())`, called with an update
    that writes into `w`, and for `copy!(inner.w, poke!(inner))`, where
    `poke!` is an update of the held state `inner` that writes its `w`. The
    build does not tell a write into an array from a new array there.
  - **Breaking: so is a copy onto a whole named tuple that the step gives
    another value,** as `m = (; n=0.0)` does.
  - The way out of each refusal: give the step's result a name in a
    statement before the copy, as in `made = poke!()` and then
    `copy!(p.w, made)`. The copy writes into what the name holds after the
    step.
  - **Tested:** each of these against plain Julia, also in a
    loop, in a branch, through the argument of an update, with a draw as the
    step, and beside an update of a held state.
- **Breaking: where no value of the name is Julia's, the text is refused.**
  Give the value a name in a statement before the call, as in `before = w`,
  or write the step in a statement before it.
  - Where it is defined, if the steps of one statement can write into the
    array or the record and also give the name another value, on one path or
    on two: `total(w, poke!(), renew!())`, or one step with `w[1] = 5.0` in
    one arm of an `if` and `w = 0 .* w` in the other. Julia's call has the
    old array with the write in it, which no name of the state holds any
    more.
  - Where it is defined, if a choice has a step in one arm, and a later step
    writes into the array of the other: `total(flag ? w : renewed!(), poke!())`.
    Write the choice as an `if` around the statement.
  - Where it is defined, if the name stands before a step of an inner
    expression, and a step after that expression writes into the array:
    `total((w, look!()), poke!())`. Write the inner step as a statement
    before the line, `a = look!()` and then `total((w, a), poke!())`.
  - Where the method is built, if a call stands before a step that can write
    into what the call was given, and the call can return that:

    | The call | Built | Refused |
    | :-- | :-- | :-- |
    | a method of the state, an update | its text makes a new value, as `fresh(p) = 2 .* p`, itself or by another one that it calls | its text can return an argument or a quantity of the state, as `same(p) = p` and `own() = w` |
    | a function that the line itself names | none before such a step: the build knows no shape for the call | every one that reads a quantity, as `pick` in `let pick(i) = w; pick(1) end`. Write the function's text in its place, or call a function of the module |
    | a function that the line writes out where it calls it, as `(i -> r)(1)` | none that reads a quantity, before a step or not: the build computes no function from a value | every one that reads a quantity. The ways out are the same |
    | a kernel, of the module or of `bindings` | its equations make a new value, as `doubled = 2 .* v` | an equation can hand on the input, as `out = v` |
    | any other function of Julia or of `bindings` | the build knows the result as a number or as several in a tuple. It is given an array, and the build knows the result as several numbers in a named tuple | everything else |

    Of the functions of Base and LinearAlgebra, those that make a new value
    are known by name, as `sum`, `copy`, `exp`, `sort` and the operators.
    Of a function of your own the build knows its result as a number where it
    is given numbers, or named tuples and tuples of numbers.
    A call runs the function that `bindings` has under its name, also where
    Julia or the module has another one, and it is read by that one here.
  - **So a function of Julia is refused there also where it returns a new
    value, and the text is right.** With `moved(p) = (; n=p.n + 1)` and a
    quantity `r = (; n=1.0)`, the smallest text is
    `x = count_with(moved(r), nudge!(r))`. The build has no text of the
    function, and with `keep(p) = p` in its place Julia's call sees the
    write. Which way out has the value of the line as Julia runs it follows
    from the function. For `moved`, whose result is a new value, write
    `copy(moved(r))`, or give the result a name on the line before. For
    `keep`, write the step on the line before, `c = nudge!(r)` and then
    `x = count_with(keep(r), c)`. In front of `moved(r)` that step changes
    what `moved` reads. The pass of 0.1.96 was run alone: it makes
    `value = moved(r)` a statement in front of the step. That the text was
    built there with this value was read, and no method was built.
  - **So is one that is given a record and returns other fields.** With
    `summed_up(p) = (; total=p.n + p.k)` and `r = (; n=1.0, k=2.0)`, the text
    is `x = count_all(summed_up(r), nudge!(r))`. Its result can never be `r`,
    but the build does not see that where it is given a record. 0.1.96 built
    the text and computed `summed_up(r)` in front of the step, which gives
    Julia's value, 4.0. Read in its source, and not run. Two texts have that
    value here: `s = summed_up(r)` on the line before and then
    `x = count_all(s, nudge!(r))`, or
    `x = count_all(copy(summed_up(r)), nudge!(r))`. With the step on the line
    before, `summed_up` reads the new `n`, and `x` is 5.0. No text of this
    package outside its tests has the form, and none of PreWarmupHMC,
    WarmupHMC, BayesianRegressionModels or ReactiveKernelsPPL, by Julia's
    parser.
  - With a function of the module that is given an array nothing is refused
    that was built before. The build knows no shape for its result, so 0.1.96
    stopped at `x = total(twice_as_much(w), poke!())` for that. Read in its
    source, and not run. The refusal says now to write the step on the line
    before, and that the call then reads what the step wrote:
    `x = total(twice_as_much(w), c)` is built, since the result needs no name
    there. For the value of before the step write `2 .* w` in place of the
    call, or make the function a kernel or a method of the state.
  - **With a function of `bindings` and a hint for it, a text is refused that
    was built before.** `hints=(; mine=zeros(2))` gives the build the shape of
    what `mine` returns, so 0.1.96 built `x = total(mine(w), poke!())` with
    the value of before the step, also for `mine(v) = v`, where Julia's call
    sees the write. Read in its source, and not run. The ways out are the two
    above, `c = poke!()` on the line before or `copy(mine(w))`.
  - Where the method is built, if an update that writes into a record is
    given its name before a step that gives the name another value:
    `put!(m, renew!())`. Julia's call writes into the record of before the
    step, which no name of the state holds after it. By reading its source,
    0.1.96 wrote into the new one. Write `put!(copy(m), renew!())`, which has
    Julia's value. The same where the step gives another value under a
    condition, `put!(m, renew_if!())`: the write is the caller's on one path
    and on the other it is not.
  - Where the method is built, if an update names an array that it was given
    before a step that writes into the caller's: `go!(v) = read!(v, poke!())`
    called as `go!(w)`, where `poke!` writes `w[1]`. Julia's call sees the
    write, and the update has a copy. By reading its source, 0.1.96 read the
    array of before the step, without a word. For that value write
    `before = v` and then `read!(before, poke!())`. For Julia's, give the call
    the array by its name in the state, `read!(w, poke!())`.
  - Where the method is built, if an equation computes the record or the
    factor from what the step writes: `read!(stats, move!())`, where
    `stats = moments(x)` and `move!` gives `x` another value. Julia's call has
    the `stats` of before the step.
  - Where the method is built, if an update can write a field of a value of
    which the build does not know what it is, and a step stands after it:
    `rescale!(F, step!())`, where `F` comes from a function that the build
    cannot read. With an example of `F` in `hints` the text is built.
  - Where the method is built, if one step is given the record and assigns
    its argument, and a later one gives the name another value, as in
    `f(m, reset!(m), renew!())`.
  - Where the method is built, if a step that the state has no text of can
    write the array: `total(m.w, poke!(m))` with a `poke!` that is defined
    outside the state and writes `m.w[1]`, and `total(w, poke!(inner))` with
    a held state `inner` that writes the `w` it was given. The build knows
    that the array is written, and not whether the step wrote into it or gave
    the name another one.
  - Where the method is built, if a step can give every field of a record
    another value under a second name of it: in `go!(p) = put!(p, renew!())`
    called with `m`, where `renew!` gives `m` another value. The build cannot
    tell this from a write into the record.
- **Breaking: the call of an update on a held state is refused where a later
  argument has a step or a draw and another held state cannot be told from this
  one.** The statement keeps the value of each name before a step, and the build
  then knows the state by its values alone. It cannot tell two states of
  different texts apart which were given the same values under the same input
  names and keep nothing of their own:

  ```julia
  @kernel plus_one(t) = begin
      step!(by=1.0) = begin t = t + by; return t end
  end
  @kernel doubles(t) = begin
      step!(by=1.0) = begin t = 2t * by; return t end
  end
  @kernel holds(n, t) = begin
      up = plus_one(t)
      twice = doubles(t)
      free!() = begin n = n + 1; return n end
      go!() = begin
          step!(twice, free!())
      end
  end
  ```

  With `n = 2.0` and `t = 3.0` Julia gives `t` 18.0. 0.1.96 built the text and
  gave 18.0 too. Read in its source, and not run. Now the build "cannot tell
  which of these it is". `step!(up, step!(up))`, `step!(twice, step!(up))` and
  `step!(twice, randn(rng))` are refused as well. Write the step or the draw in
  a line before the call: `v = free!()` and then `step!(twice, v)` gives 18.0.
  Or give one of the two definitions another input name or a field of its own.
  The other advice of the refusal, to call the update by the state's name, does
  not help here, since the text does that. No update of this package has such a
  text, and none of its examples, of PreWarmupHMC, WarmupHMC,
  BayesianRegressionModels or ReactiveKernelsPPL.
- **Breaking: a named tuple before a step that gives its name another value**
  is the one of before the step also in the call of an update. In 0.1.96 the
  update got the new one. Read in the source of 0.1.96, and not run.
- No update of this package has one of these texts, and none of PreWarmupHMC:
  the pass that reads the updates makes the same statements of each of them
  with this rule and without it, and refuses none by it. In none of them, and
  in none of the examples, does a call before such a step stand where the
  build has to ask what it returns. The tests of this entry have the texts.
- **Breaking: a method that changes the state, or a draw, in a chained
  comparison is refused** where the text is read, as in `a < step!() < b`.
  So is an assignment there, in an arm of a choice that the build decides.
  The refusal says to write the comparisons with `&&`. Julia gives the
  operands of a chained comparison no order, and runs a later one only where
  the comparison before it holds. In 0.1.96 the step ran always, in front of
  the statement, and the operand before it had its value from before the
  step.
- No text of this package has one of these forms, and none of PreWarmupHMC,
  by Julia's parser. A test asks it of every text of the package when its
  texts are read.

### A held state's method that draws, called under the name of a method of this state

- A state can hold another one, and both can have a method `peek`. On a state
  `gate` that this one holds, `peek(gate)` runs that state's. Where this
  state's own `peek` changes nothing, up to 0.1.96 the call counted as one that
  changes nothing, also if the held state's `peek` draws. In
  `x = total(counter_of(rng), peek(gate))` the count was then read after the
  draw, and Julia reads it before. Read in the source of 0.1.96, and not run.
- **Breaking: such a line is refused where the method is built**, if the method
  that the call runs draws or writes, and changes what the same expression reads
  before the call. The words name the call and what is read. Compute what reads
  it in a statement before the line. The same for a call of a method of this
  state whose text has such a call.
- What a method hands on before the call, as `same(rng)` in
  `counted(same(rng), peek(gate))`, is refused as it is before any other step.
- In a function that an expression defines, in a loop of an expression and in a
  chained comparison, such a call would be made once, before the line. It is
  refused there wherever the method that it runs draws or writes.
- The order of the statements is as before, and so is every line in which the
  call changes nothing that the line has read. Of the texts of the package, its
  examples and documentation and PreWarmupHMC none is refused.

### A name that the block around a text binds goes before the module's

- A text can stand in a `let` or in a function, and the block can give a name
  that the module has too to something else. Julia then takes the one of the
  block. Up to 0.1.96 the build took the module's at these places, without a
  word: an update that is called or handed to another update, a kernel that an
  update calls, the kernel in the cell of a comprehension, a state or a phase
  point that an equation makes, a function that is given to a phase point, and
  the shape of what a function returns. Read in the source of 0.1.96, and not run.
  Each of them now takes the one of the block, also where the block gives the
  name its value below the text. An update that is an argument of the function
  around the text can be called by its name.
- An equation can also make a state that only the block has.
- **Breaking: an equation of a state is refused where the method is built**, if
  the module has a state or a kernel under the name that it calls and the block
  has something else there, as a function. The equation was read for that of
  the module. Give the one of the block another name.
- **Breaking: the same for a kernel of the module that a larger expression
  calls**, as in `x = 2 * mean_of(w)`, if the block has another value under its
  name, also another kernel. Two more calls are refused so: each one in an
  equation of a state, as `m = mean_of(w)` and `a, b = several(w)`, and in an
  update one with keywords, as `m = mean_of(; w)`. ReactiveKernels puts in the
  equations of the module's kernel there, and did so up to 0.1.96 without a
  word. Read in the source, and not run. Write `m = mean_of(w)` before the line
  in an update: such a call runs the kernel of the block. Where the block's
  kernel takes another number of arguments than the module's, give it another
  name. The call is counted against the module's where the text is read.
- **Breaking: a text is refused where the method is built if it calls a
  function of Julia that this package reads itself, and `bindings` or the block
  around the text gives the name another value.** When such a call runs, what
  it hands on and which arm of a choice is built follow from what Julia's
  function does. The names are
  - `copy`, `deepcopy`, `copy!` and `copyto!`;
  - `identity`, `ifelse`, `something`, `coalesce`, `oftype`, `convert`, and
    those that give a view of an array or a factor, as `vec`, `view`, `reshape`,
    `reinterpret`, `parent` and `Symmetric`;
  - `isnothing`, `isa`, `!`, `length`, `size` and the comparisons, which a
    condition of the build asks;
  - `:`, `axes`, `eachindex`, `eachcol`, `eachrow`, `enumerate`, `zip` and
    `pairs`, the ranges of a loop, `map` and `stack`;
  - `rand`, `randn` and `randexp`.

  Up to 0.1.96 `bindings=(; copy=twice)` was passed over in `y = copy(w)`
  without a word, and a `vec` of `bindings` was called in `row = vec(w)`, which
  is Julia's value where no step stands beside that line. Both are refused now,
  since a line further down can depend on what `row` shares with `w`. Give the
  function another name, as in `row = my_vec(w)`. Read in the source of 0.1.96,
  and not run.
- **Fixed: `y = copy(w)` calls a `copy` that the module of the text defines
  itself.** Up to 0.1.96 `y` was `w`, also for a field, as in `(; a=copy(w))`.
  Read in the source of 0.1.96, and not run.
- `f(x; opts...)` and `f(xs...)` in an equation that makes a state or a phase
  point are refused in words, and `f(x; s.scale)` gives the input `scale`.
- Of the texts of the package, its examples and documentation and PreWarmupHMC
  none is refused by one of these. No `bindings` and no block among them gives
  one of the names above.

### An assignment inside an expression of an update or of an equation is refused

- **Breaking: an update or an equation of a state is refused where it is
  defined if an assignment stands inside an expression,** as in
  `x = flag ? (n += 1.0; 2.0) : 3.0` or `x = 1.0 + (n = 5.0)`. In Julia both
  give `n` a value too. In 0.1.96 the first gave `x` its value and left `n`
  as it was, without a word.
  - Write the assignment as a statement before the line that uses the value,
    and one in an arm of `c ? a : b` in an arm of `if c ... else ... end`.
    One in the condition of a `while` goes before the loop and to the end of
    its body.
  - A write whose left side is a choice, as in
    `t = begin (u > 0 ? x : y)[1] = 0.0; sum(x) end`, is refused as a statement
    too, as in 0.1.96. Write `if u > 0; x[1] = 0.0; else; y[1] = 0.0; end`
    before the line.
  - It is so in every expression: a right side, a condition, an argument, a
    value of a `return`, the default of an argument and an anonymous
    function. It holds for `n += 1.0`, `w[1] = 4.0` and `w .= 2.0` as for
    `n = 5.0`.
  - A name that only the expression uses is refused as well, as `t` in
    `x = (t = 2u; t + 1.0)`. Write `t = 2u` as a statement and then
    `x = t + 1.0`.
  - **So is the name behind a `catch`, if it has a value outside the `try`:**
    `x = try sqrt(-n) catch n; n.val end`, where `n` is an input of the state.
    Julia gives that `n` the exception. The equation gives `x` alone a value, so
    `n` would keep its own, without a word. Write a name that has no value there,
    as in `x = try sqrt(-n) catch err; err.val end`. A `catch n` inside a `let`
    or a function that binds `n` itself is built. Where nothing throws, or
    nothing reads the name after the line, 0.1.96 has Julia's value, and the
    text is refused all the same.
  - What Julia runs as a statement is built: `flag && (n += 1.0)`,
    `a = b = 1.0`, and the arms of a choice that the build decides, as in
    `x = isnothing(p) ? (n += 1.0; 2.0) : 3.0`. So is a name that a `let`, a
    function or a generator in the expression binds itself.
  - So is a write through a call into an array that a function of the
    expression is given, as `view(a, 1:1) .= 0.0` in
    `x = sum(map(a -> (view(a, 1:1) .= 0.0; sum(a)), (2w, 3w)))`. Other left
    sides are refused there too, though they write nothing of the state:
    `a'[1]`, `identity.(a)[1]`, `[a, 2a][1][1]` and a choice. Write such a
    function in the module, and call it.
  - **Fixed: what stands before such a choice in the line is read before its
    assignment,** as in Julia. With `n = 3.0` and a `p` that is not there,
    `x = n + (isnothing(p) ? (n += 1.0; 2.0) : 3.0)` is 5.0. With 0.1.96 it
    is 6.0, and `return n, (isnothing(p) ? (n = 7.0; 1.0) : 1.0)` gives 7.0
    for `n` where Julia gives 3.0. It is so for an argument, a field of a
    named tuple and a whole array too. The values are those of the
    statements that the pass which reads the updates makes of these lines:
    the pass of 0.1.96 was run alone, and no method was built. No text of
    this package or of PreWarmupHMC has an assignment in such an arm.
  - **Fixed: a choice that the build decides, inside a `let`, reads the names
    of the `let`.** It read the state's where both have the name. With
    `n = 3.0`, `u = 1.0`, a `w` of two entries and a `p` that is not there,
    `x = let n = 2u; isnothing(p) ? n + 1.0 : 0.0 end` is 3.0, and
    `x = let w = 2u; length(w) == 2 ? 1.0 : w end` is 2.0. 0.1.96 gives 4.0
    and 1.0, by its pass run alone as above. The same holds for the equations
    of a state, as in `total = let w = 2u; length(w) == 2 ? 1.0 : w end`. For
    such an equation the search for the choice was read in the source of
    0.1.96, and not run.
  - A name that a loop or a named function inside the expression has is read
    in the same way, as `n` in
    `x = begin g(n) = isnothing(p) ? 2n : n; g(u) end`. The build of 0.1.96
    stops at such a function, because it looks for a `g` in the module: "nothing
    in its reach defines `g`". Read in its source, and not run. That question
    now leaves out the functions that the line defines itself.
  - **Breaking: an assignment in such an arm inside a `let` is refused if its
    name is outside the `let`,** as in
    `x = let w = 2u; w + (isnothing(p) ? (n += 1.0; 2.0) : 3.0) end`. 0.1.96
    has Julia's value for this one, and with `w = n` in the head it gives 6.0
    where Julia gives 5.0. Write the lines of the `let` as statements under
    names that the state does not have, and the line without the `let`:
    `m = 2u` and then `x = m + (isnothing(p) ? (n += 1.0; 2.0) : 3.0)`. The
    refusal names the line and says so. By Julia's parser, no text of a state
    or of an update that was looked through has a `let`, of 1,248.
  - The last line of an update is such a statement too, also with a block or
    `.=` after the `&&`, as in `flag && (w .= 2 .* w)`. 0.1.96 read such a line
    as the value of the update, and refused it where the method is built, in
    words that name a result which the text does not have.
  - By Julia's parser no kernel text of this package, its tests, its examples
    and PreWarmupHMC has a `try`, but for two that this version adds to the
    tests.
  - A kernel without methods is as before: there such a name is the
    expression's own.

### A step inside a `let`, a loop or a function of an expression is refused

- **Breaking: a method that changes the state, or a draw, is refused inside a
  `let`, a loop or a function of an expression,** where the text is defined, as
  `tick!()` in `x = let u = n; tick!() + u end`. An update makes such a call once
  and in front of the line, and Julia makes it inside, in every round and after
  what stands before it. The call that gives the first value of a `let` is built:
  it runs once in Julia too, and before what the `let` reads. A method that
  changes nothing is refused only where it reads a name that is bound there (see
  "A name that a line binds for itself is the line's own" above).
  - **0.1.96 gave a wrong value without a word.** With `n = 3.0`, `u = 1.0`,
    `plus(a) = a + 1.0` and a `tick!()` that adds one to `n` and returns `2n`:

    | Text | Julia: `x`, `n` | 0.1.96 |
    | :-- | :-- | :-- |
    | `x = let n = 2u; plus(n) end` | 3.0, 3.0 | 4.0, 3.0 |
    | `x = let n = 2u; tick!() + n end` | 10.0, 4.0 | 9.0, 3.0 |
    | `x = let n = tick!(); n + u end` | 9.0, 4.0 | 5.0, 4.0 |

    The pass of 0.1.96 that reads the updates was run alone, and its
    statements were run as plain Julia. How its build takes a `let` was read,
    and no method was built. Of an update in a `while` inside an expression
    that pass makes one call in front of the line, and the loop does not end.
    Of `x = begin g(n) = plus(n); g(u) end` it makes a call of `plus` on the
    state's `n` too, and the build then stops at `g`, which it looks for in the
    module.
  - **The last text of the table is built now,** and has Julia's value.
  - **What to write.** The refusal says it with the names of the line: `n = 2u`
    on a line before, under a name that the state does not have, as in
    `m = 2u` and then `x = tick!() + m`; a loop as a statement; and a function as
    a method of the state.
  - Of the texts looked through, in this package, its tests, its examples and
    PreWarmupHMC, none has a `let`, by Julia's parser, and none is refused or
    lowered in another way.
- **Fixed: the fields of `(a=x, b=step!())` in an argument are no
  assignments.** `x = sum((n=u, u=tick!()))` is 9.0. The pass of 0.1.96 made
  an assignment to the state's `n` of the first field and gave 5.0. With a `;`
  in front, as in `(; a=x, b=step!())`, it was right.
- A name that the `let` itself binds can be given another value beside a
  method. The pass that reads the updates takes such a text, as
  `x = let v = 0.0; for i in 1:2 v += plus(n) end; v end`. This entry does not
  change for which `let` the build knows a shape.
- The name of a keyword is no read of a name: in
  `x = let n = 2u; n + raised(u; n=u) end` the method `raised` is given `u`.

### Known: three forms of Julia that stop

None gives a wrong value, and 0.1.97 repairs none. The same is in the source of
0.1.96: its functions write the same equations for the first two forms, and stop
at the third with the same words. No method of 0.1.96 was run for this.

- **A macro inside an expression,** as `@.` in `x = sum((@. 2 * w))` or `@view`
  in `x = sum(@view w[1:2])`. The equation has a quantity in the place of the
  macro's name, and the definition stops with an `UndefVarError` on a name that
  the text does not have, as `input_1`. It is the same where the macro is the
  whole right side, as in `x = @. 2 * w`.
  **What to write:** what the macro stands for, as `x = sum(2 .* w)` or
  `x = sum(view(w, 1:2))`. `@. x = 2 * w`, with the assignment behind the macro,
  is built.
- **A function in its long form as an argument,** as in
  `x = sum(map(function (v) 2 * v end, w))`. The definition stops with
  "unsupported @kernel statement".
  **What to write:** the short form, `x = sum(map(v -> 2 * v, w))`.
- **Entries of a computed value at indices that have a name,** as in
  `x = sum((2w)[order])` or `z = vec(w)[order]`. The definition stops with
  "expected a quantity name or tuple". `w[order]` and `vec(w)[1:2]` are built.
  **What to write:** the value under a name first, as `y = 2w` and then
  `x = sum(y[order])`.

### Known: sixteen forms that give another value than in Julia, without a word

0.1.97 repairs none of them, and 0.1.96 has all sixteen, but for the texts of which
it is said here that 0.1.96 stops at them. They are known from the steps of the
build in plain Julia; no method was run with the package for them.

- **A new value for a second name of an input writes the input.** It takes an
  equation `b = r` of an input `r`, and an update of the state that writes a
  field of `r`. Then the line `b = (; low=n, high=10n)` in an update writes `r`
  as well. With `r = (; low=7.0, high=8.0)`, `n = 2.0` and `r.low = 0.0` on the
  line before, `r` is `(low = 2.0, high = 20.0)`, where Julia leaves
  `(low = 0.0, high = 8.0)`. `b` has the right value. The write to the field can
  also stand behind that line, or in an update that is never called.
  **What to write:** a new name, `made = (; low=n, high=10n)`.
  No text of this package outside its tests gets a wrong value from it, and none
  of BayesianRegressionModels, ReactiveKernelsPPL, PreWarmupHMC or WarmupHMC, by
  Julia's parser.
- **A write into the matrix of a Cholesky factor under a name of its own does not
  reach the factor.** After `M = F.factors` and `M .= 3 .* M`, `F.factors` has
  the old matrix. For `A = [4.0 2.0; 2.0 5.0]` and `F = cholesky(Symmetric(A))`
  the sum of its diagonal is 4.0, where Julia gives 12.0. It is the same where an
  update is told the matrix in a named tuple, `scale_in!((; m=F.factors))`.
  0.1.96 builds these texts only where `hints` gives `F_factors`.
  **What to write:** `F.factors .= 3 .* F.factors`.
- **A loop among the statements of an update writes the value that has the name of
  its variable.** After `for k in 1:3 ... end` an input, a field or an equation
  `k` of the state is 3, and so is an argument `k` of the update or a name that
  it gave a value before the loop. What is computed from `k` follows it. In Julia
  the loop has a `k` of its own, and a `k = 5` stays 5.
  **What to write:** a name for the loop's variable that nothing else in the state
  has. No text of this package outside its tests has the form, and none of the
  four packages above, by Julia's parser.
- **A stream with two names gives the same draws twice.** After `other = rng`, or
  `t = (; inner=rng)`, the new name holds a copy of the stream. A draw from
  `other` and one from `rng` then give the same number. And a draw from `other`
  does not move the stream that the method gives back, also where nothing draws
  from `rng`: the next call with that stream gives the same numbers again. In
  Julia both names are one stream. It is the same in an update that gives its own
  argument a second name, and in `draw!(t.inner)`. For a stream that the text
  makes itself, as in `made = stream_at(n)` and `other = made`, 0.1.96 stops.
  **What to write:** draw from `rng` itself throughout, and give an update the
  stream itself, `draw!(rng)`: the caller's stream then moves on with each draw.
  No text of this package outside its tests has the form, none of the manual, and
  none of the four packages above, by Julia's parser.
- **A name for an array, or for a view of it, does not see a later write.** After
  `t = transpose(w)`, a later `w[1] = 9.0` does not change `t`: the name holds the
  values that `w` had on its line. The same for `t = w'`, at which 0.1.96 stops,
  for `t = vec(w)`, `t = w` and `t = (; v=w)`. In Julia `t` sees the write. A
  write under the second name is the same fault the other way round, see "in an
  update, `=` gives a name an array of its own" above.
  **What to write:** the line of `t` below the write, or a read of `w` itself.
  No text of this package outside its tests has the form, and none of the four
  packages above, by Julia's parser.
- **`w .= y` puts one value in the place of an array, where the build cannot tell
  that `y` is one value,** as in `w .= last(v)`. The entries on `w .= y` in "A
  name that a line binds for itself is the line's own" above have the forms that
  are refused now, those that stay, and what to write. Compiled Julia stops with an
  error at those that stay, by its source. JAX and C++ were not looked at.
  No text under `@kernel` of this package outside its tests has a `.=`, and none
  of the four packages above, by Julia's parser.
- **`w .= y` with a step on the right that gives `w` another value.** Where
  `renew!` does `w = 0 .* w` and returns `2 .* v`, `w .= renew!()` leaves the
  copied values in `w`. In Julia `w` has the zeros of the step, since the line
  takes the array of `w` before it calls the step and writes into that one. The
  same for `w .+= renew!()` and for a field, `m.w .= renew!()`. A step that leaves
  `w` alone or writes into its array is right. So is `copy!(w, renew!())` now, see
  "The target of a copy is no such name" above.
  **What to write:** `made = renew!()` and then `w .= made`, which writes into the
  new `w`, in Julia too.
- **An array inside a larger dotted expression, before a step that writes into it.**
  Julia computes the whole dotted expression last, so it sees the write. Here the
  inner part is computed before the step. With `w = [3.0, 1.0, 2.0]` and a step
  `nw!` that does `w[1] = 50.0` and returns 2.0, `v = (w .+ 1) .* nw!()` is
  `[8.0, 4.0, 6.0]`, where Julia gives `[102.0, 4.0, 6.0]`. The same for
  `w .= 2 .* w .* nw!()`, `sqrt.(w) .* nw!()` and `sum(2 .* w .* nw!())`. The array
  directly beside the step, as in `w .* nw!()`, is right now and was wrong in
  0.1.96.
  **What to write:** the step in a statement before the line, `s = nw!()` and then
  `v = (w .+ 1) .* s`.
- **A place on the left whose index the step on the right changes.** Julia finds
  the place in `u[3 - k] += nk!()` before it calls `nk!`, which gives `k` another
  value. Here the place is found after the step, so another entry is written. The
  same for a column or a row with `.=` or `.+=`, as `m[:, k] .= u .* nk!()`, and
  for a field of an entry of a table that the update makes,
  `table[k].b = nk!() + 10 * z.b`. `u[k] += nk!()`, `u[3 - k] = nk!()` and
  `m[:, k] = u .* nk!()` are right.
  **What to write:** the index in a statement before the line, `at = 3 - k` and
  then `u[at] += nk!()`.
- **Names on the left from a tuple with a step that writes one of them,** as
  `(w, a) = (v, add!())`, where `add!` writes into `w`. Julia 1.10 gives `w` the
  array of `v` before it calls the step, so the step writes into that one. Here the
  step writes into the old `w`.
  **What to write:** two statements in the order that is meant, `w = copy(v)` and
  then `a = add!()`, or the other way round.
- **A copy onto a choice,** `copy!(flag ? w : v, x)`, writes into neither `w` nor
  `v`.
  **What to write:** an `if` with a copy in each branch.
  No text of this package outside its tests has one of these last five forms, and
  none of the four packages above, by Julia's parser.
- **An update that gives the name of a default a new value and writes a field of it
  too.** With `u!(q; r=q)`, a call `u!(made)` and `mu` 2.0 before,
  `r = (; mu=5.0, n=4.0)`, then `r.mu = 3.0` and `out = q.mu` give Julia's 2.0.
  But `r.mu = 3.0` first gives 2.0 too, where Julia gives 3.0, and so do most other
  orders, as `r = q`, `r.mu = 5.0` and `out = q.mu`, where Julia gives 5.0. This is
  for a named tuple that the method holds as one value.
  **What to write:** a name of its own for the new value,
  `mine = (; mu=5.0, n=4.0)`.
  No text of this package outside its tests has such a default, and none of the
  four packages above, by Julia's parser.
- **A copy of a state that holds another one with the same input keeps the old
  value in the inner one.** Where `inner` has an input `u` and holds
  `part = flat(u, q)`, `c = inner` and `c.u = 50.0` leave `c.part.u` as it was.
  In Julia it is 50.0, and so it is here for `inner.u = 50.0` without a copy.
  After `c.part.u = 50.0` an equation of `part` still reads the old value. By way
  of an array the write is lost: after `states[1] = inner`, `states[1].u = 50.0`
  and `inner = states[1]`, `inner.u` has the old value.
  **What to write:** in a copy both, `c.u = 50.0` and `c.part.u = 50.0`, before
  anything reads them. Write a copy so before an array takes it, or take the
  state out of the array and write it after that.
- **A copy of a state whose two inputs were given one quantity.** For
  `inner = bare(u, u)` with `total = u + 10q`, `c = inner` and `c.q = 5.0` leave
  `c.total` as it was: it still reads the first input. A phase point is right.
  **What to write:** a copy of the values, `mine = (; u=inner.u, q=inner.q)`, and
  what is computed from them.
- **A copy of a state of which one input is computed from another.** With
  `v = 2u` and `inner = flat(u, v)`, `c = inner` and `c.u = 5.0` make `c.q` 10.0,
  though nobody wrote it. In Julia it stays 2.0 for a `u` of 1.0. A phase point
  is right.
  **What to write:** a copy of the values, `mine = (; u=inner.u, q=inner.q)`. In
  0.1.96 such a named tuple has the same fault.
- **A state that comes out of an expression has no equations.** For a state
  `inner` with `total = u + 10q`, `a = identity(inner)` and `a.u = 50.0` leave
  `a.total` as it was. The same for `a = (; a=inner).a`, for
  `(; a, b) = (; a=inner, b=1.0)` and for `a = (inner,)[1]`, at which 0.1.96
  stops with a `TypeError`.
  **What to write:** `a = inner` or `a = copy(inner)`, whose equations follow its
  inputs.
  By Julia's parser no line of an update outside our tests has one of these last
  four forms of a state, in this package or in the four packages above: none
  copies, stores or wraps a held state that has an update.

### `===` and `!==` have Julia's meaning, and the build decides them where it knows both sides

- Between two values that the build knows, `===` and `!==` are decided where
  the method is built, and only the chosen arm is built, as for `==`. Such a
  value is a `Bool`, an integer or a `Symbol` that `constants` gives by name,
  a literal of these, and `nothing`. `≡` and `≢` are the same two operators.
  Each has Julia's meaning: `flag === 1` is false where `flag` is `true`, and
  `flag == 1` is true.
- `x === nothing` and `x !== nothing` are `isnothing(x)` and `!isnothing(x)`,
  with `nothing` on either side: for a part that is not there, for an
  argument that the call leaves out, and for a quantity of the run, which is
  none. `program_text` prints the decision as `isnothing(x)`.
- A size is an `Int`, so `length(x) === 0` is `length(x) == 0`, and the
  method tests that comparison at entry. `length(x) === 0x02` is false
  whatever the length is, as in Julia.
- Up to 0.1.96 the build decided none of these. A `Bool` or an integer of
  `constants` was compared when the method ran, with both arms built. A
  `Symbol` of `constants` and a part that is `nothing` are no values of a
  run, so a text that compared one with `===` was not built.
- **`===` and `!==` are built between two numbers.** Where the build does not
  decide them, the run compares the two by equal bits, as before:
  `-0.0 === 0.0` is false and `NaN === NaN` is true. A side can be any
  expression of which an example or Julia's inference says that it is a
  number, as in `abs(v) === u` or `count(a -> a > u, w) === 1`, and the
  comparison can stand in an anonymous function or in a generator, as in
  `any(a -> a === u, w)`. The JAX target refuses `===` of values that depend
  on data, in its own words. Write `==` there.
- Two forms are built whatever the sides are. One name compared with itself,
  `w === w`, is true. And `===` with a `nothing`, `missing` or `Symbol` that
  the text writes asks nothing of the other side: it is false for a number,
  an array or a record, and true for an input that is given as `nothing` and
  for a call that gives it, as `findfirst` does.
- **Breaking: every other `===` and `!==` is refused where the method is
  built.** Julia asks of two arrays or two records whether they are one
  object, and a kernel text has no answer to that, since every value is a
  copy there: after `v = w`, `v === w` holds in Julia, and here `v` is an
  array of its own. In 0.1.96 such a text went to the run as it was written,
  and what it gave there depended on whether a copy was made.
  - Where a side is an array or a record, the refusal says so. For two
    arrays it advises the comparison of what they hold, `v == w`, and for two
    records that of a field which both have, `m.n == q.n`. An array is equal
    to no number, so for `w === u` it advises nothing.
  - It does not turn on the caller. `a === b` between two array arguments of
    an update is refused also where a call hands one array twice, as
    `same!(w, w)` does.
  - Two numbers are refused too where the build does not know them to be
    numbers. That is so for a side whose type Julia's inference does not
    find, as `f(u)` with such an `f`, or `findfirst(...)`, which can give
    `nothing`. Write `t = f(u)` in a line before, and compare `t`.
  - It is so as well for the argument of an anonymous function that is given
    to another function than `map`, `filter`, `sum`, `prod`, `maximum`,
    `minimum`, `any`, `all`, `count`, `findfirst`, `findlast` or `findall`,
    and for a name that a generator takes from a pair, as `i` in
    `for (i, a) in enumerate(w)`. What goes over a tuple can hold any of its
    parts, so over `(u, w)` with an array `w` it is refused as an array.
  - The equations of a kernel without methods are asked too, where a method
    reads them as its own. A name to which such an equation gives a value in
    two places is not known to be a number there.
  - The equations of a kernel that a method calls are asked as well, with
    what the call hands over: after `v = w`, `k(v, w)` hands Julia's `k` one
    array twice, and here two. That is so for a kernel called by its name,
    for one of `bindings` and for the cell of a comprehension, and also
    where the call stands in an arm, in a function or in another kernel. The
    refusal names the kernel that the method calls. The build has no example
    of a cell of a `plate` in such a kernel, so a comparison there is refused.
    A name that the block around the text binds, as `same` in
    `let same = k; @kernel ...; end` or an argument of the function that holds
    the text, goes before one of the module, as in Julia.
  - `a .=== b` compares entries, and so does `map(===, a, b)` in a kernel
    without methods. They are built where both have numbers for entries.
    `(v,) .=== (w,)` with arrays is refused.
  - Where a text hands `===` or a kernel that compares on by its name, as in
    `mapreduce(k, +, (v,), (w,))`, `Base.Fix2(===, w)` or `f = k`, the build
    does not know what it is given there, and refuses the text for numbers
    too. So it does for a kernel that compares and is taken out of an array, a
    dictionary, a `Ref` or a tuple by its place, as in `kernels[1](v, w)`.
    Write the comparison with its two sides, or call `k` by its name, with its
    arguments. `map` and the other functions named above are asked with the
    entries that they hand on.
  - What a macro stands for in a kernel without methods is asked like the text
    around it.
  - The check does not reach into a Julia function, of which the build has no
    text, nor into a kernel that a Julia function returns, as in
    `pick(1)(v, w)`. The arrays that it is given are the method's copies, so
    where it asks whether two of them are one object, its answer can be
    another than in Julia.
  - The check needs an example of both sides. The first of the two builds of
    an update that is defined outside a state has types alone and is silent:
    it only finds the fields that the update reads and is never run, and the
    second build asks.
  - No text of this package, a kernel without methods among them, compares
    with `===`, `!==`, `≡` or `≢` outside the tests of this entry, and none
    of PreWarmupHMC, by Julia's parser.

### Dense Python fits reject unused settings

- **Breaking for callers that pass settings from fixed-window centring.**
  Remove `window_length`, `max_windows`, `min_completed`, `initial_control`,
  `variance_cond_target` and `thresholds` from calls to
  `ExportBundle(..., kind="fixed_dense")`. These settings used to have no
  effect and now raise `TypeError`. Dense fits keep every chain.
  For adaptive centring, call `export_brm_method` with `kind=:warmuphmc`
  and `warmuphmc=(; centering=:adapt)`, then use `WarmupHMCBundle`.

### Resuming a fit leaves the supplied checkpoint intact

- The Python lane and replica exchange runners now rebuild their trace
  indices together with fresh lists of block references and copies of the
  chain reports. Continuing a run used to change those lists and reports
  in the caller's in-memory checkpoint. The stored format is unchanged.
  Exact resume still checks the runner's source hashes. Finish an existing
  run with the version that started it.

### Views in declared data reach nested Julia kernels

- `prepare_julia(...; data=(:data,))` now passes a view of the prototype's
  type through records and field reads. Previously the driver copied the
  view into a dense array, so a nested `resolved_kernel` rejected a record
  even when the caller supplied the prototype itself. The kernel still
  checks the types of its arguments.
- Declared data are read-only, as the docstring of `prepare_julia` says, and
  the copy had hidden a function that breaks this rule. A function that
  writes into its argument, and that is neither `@traceable` nor named with a
  `!` at the end, now changes the caller's array through such a view, as it
  already did for a dense declared array. Let such a function copy its
  argument first.

### The device SVI iteration takes no coupling baseline while the coupling's rate is zero

- A station's linear coupling to the global draw is updated from the gradient
  of the station's density, less a baseline: the same gradient at the
  station's variational mean. Only that update reads the baseline, and the
  update does nothing unless its rate is positive. BayesianRegressionModels
  holds the rate at zero while a fit explores with `coupling_warmup`, and
  the JAX program of the iteration (`python/rkm_svi.py`) took the baseline
  in those iterations too: one gradient of the density for each slot of the
  batch, which nothing read. An iteration now takes the baseline only at a
  positive rate. A dense station of dimension d with orthogonal curvature
  costs 2d evaluations of its density for each slot while the fit explores,
  where it cost 2d + 1; from the first settling iteration on it costs
  2d + 1 as before.
- No public name changes and no call changes. `test/brm_svi_iteration.jl`
  counts the evaluations that the program runs ("no baseline while the
  coupling is held at zero"), and its comparisons of the program with
  BayesianRegressionModels' own iteration are as they were.
- `src/svi_iteration.jl`, the text of the iteration that the package does
  not load yet, takes the same condition.

### A fit's diagnostics judge the chain that the quorum left out

- **Breaking: a fit's `diagnostics.status` can read `disagree` or `unchecked`
  where it read `ok`.** A fit with `min_completed` below its number of chains
  (3 of 4 by default) ends while a chain still runs. If that chain was in
  another mode, the kept chains agreed and the status read `ok`. Now the draws
  of an `unfinished` chain are compared with the kept ones. The status reads
  `disagree` if they clearly differ and `unchecked` if they neither clearly
  agree nor clearly disagree, mostly for want of draws. A fit without R-hat,
  which read `unavailable`, can read `disagree` in the same way. A fit that
  keeps every chain reads as before.
  - **Code that takes a fit only where the status is `ok`** runs as before and
    refuses more fits. A chain that was left out is the reason where the status
    reads `unchecked`, or `disagree` with a `max_rhat` that is `None` or at most
    `rhat_threshold`. `diagnostics.left_out` names that chain. An infinite
    `max_rhat` is the text `"Infinity"`. With `disagree` the chain found
    another mode, or it has not arrived yet, or, rarely, it is slow and samples
    the same distribution. The kept draws do not say which. Fit again with
    `min_completed=chains`: that waits for every chain, so R-hat judges them
    all, and a single chain that fails then fails the fit. With `unchecked` the
    chain could not be judged. Up to 0.1.96 the status said nothing of it, so
    either take the fit as before or fit again in the same way. A right fit can
    read `unchecked`: 3 of 60 simulated ones with 100 coordinates did.
  - **Code that refuses a fit only where the status is `disagree`** refuses
    those that now read so, and takes one that reads `unchecked` as before.
  - New: `diagnostics.left_out` lists every chain that was not kept, with its
    status, its draws, its own `divergent_percent` and the result of the
    comparison. The fit's `divergent_percent` counts the kept chains alone, as
    before.
  - The README says what each status rests on and what it does not say. A
    chain that spent only the first tenth of its draws in another mode still
    counts as agreeing.
- **New: `WarmupHMCGPU` warns when a fit's diagnostics do not read `ok`.**
  Until now the GPU sampler called from Julia returned the draws and said
  nothing of the diagnostics. The warning names the reason: the kept chains
  disagree, the chain that was left out disagrees with them or could not be
  judged, or there is no R-hat. The whole report is in
  `fit.execution.diagnostics`, with chains counted from 1. The new keyword
  `rhat_threshold` sets the R-hat above which the kept chains disagree. Its
  default is the runner's, 1.02, and short chains can need a looser one.
- If PythonCall's Python lacks a package that a fit runs with, the GPU sampler
  says so before it writes the export, and names the command that installs the
  packages of `python/requirements-fits.txt`.

## 0.1.96

### The bulk and tail ESS follow MCMCDiagnosticTools

- **Breaking: every bulk and tail ESS changes.** `coordinate_ess_rhat`,
  `worst_ess_rhat`, the kernel `ess_rhat_point` and `ess_rhat_method` took
  the ESS as numpyro 0.22 does, on the chains as they are. They now take it
  by the rule of MCMCDiagnosticTools 0.3.20, written out in this package and
  held to that library's recorded numbers: each chain is cut in two, a pair
  of lags counts for no more than the pair before it, the autocorrelation at
  the even lag after the last pair is added where it is above zero, and the
  sum ends four lags below the length of a half at the latest. The R-hat is
  as it was.
  - What moves, on the nine cases recorded for both rules: by a few percent
    for chains that agree (399 to 407 for four chains of 100 independent
    draws); from 18 to 14 for four chains with long memory; from 5.6 to 14
    for four chains of 60 draws that disagree; from 17 to 4.9 for one
    drifting chain of 50 draws.
  - A coordinate of fewer than ten draws a chain has no ESS, and the result
    is NaN: a half needs more than four draws. Before, eight draws a chain
    gave a number.
  - The upper tail's indicator is of a draw at or below the 95% quantile,
    where it was of a draw at or above it.
  - Two answers are not the library's. The first: a coordinate that never
    changes has no ESS and no R-hat (NaN), which is asked of the values
    before any arithmetic. For four chains of sixty copies of 0.3 the
    library's ESS of the values came out as 8.66 with each chain cut in two
    and as 4.15 without, from the rounding of the mean, on the processor
    that recorded them.
  - The second: where the 95% quantile of all draws is itself a draw, that
    draw counts for the upper tail, and the library can leave it out. This
    is where the number of all draws less one is a multiple of 20, which
    takes an odd number of chains with an odd number of draws each. The
    library marks a draw with Julia's `quantile`. In Julia 1.10 its position
    comes out a last place below the whole number at 55 of the 100 such
    totals up to 2001, 41 and 61 among them, and its value is then mostly
    just below the draw. The lower tail is the same in both.
    The tail ESS is then that of another indicator. Recorded with the
    library under Julia 1.10.12: 51 here and 27 there for one chain of 41
    draws, 558 and 540 for three chains of 187.
    The emitted JAX and C++ programs mark that draw too. A compiled JAX
    program takes the product of the quantile's position and the subtraction
    of its whole number in one step, so `linear_quantile` takes the rest of
    a position as zero where the position is a whole number.
  - What to change: a number that an ESS of this package is compared with,
    if it was chosen for the earlier rule. Vehtari, Gelman, Simpson,
    Carpenter and Bürkner (2021) recommend an ESS above 400 for four chains,
    for the estimator of chains cut in two, which is the rule these
    functions now follow. The paper states that number for the bulk ESS by
    name, and uses it for the tail ESS in an example and a figure.
- **Breaking: `effective_sample_size(Z, m, n)` is that library's sum** on the
  chains as they are given (its `kind = :basic` without a cut). It gives NaN
  for fewer than five draws a chain and for values that never change, and it
  is no longer numpyro's estimator. MCLMC's tuning takes the decoherence
  length from it, so a tuned length moves with it, and a third stage of
  fewer than five steps leaves the length as it is.
- **Breaking: the variance within one chain.** `chain_variances`, which is
  documented and not exported, returns the corrected variance of a single
  chain as the variance within, where it returned the estimator for both.
- **New: `maxlag`.** `coordinate_ess_rhat`, `worst_ess_rhat` and
  `effective_sample_size` take the last lag of the sum as a keyword. By
  default every lag is summed. The library's own default is
  `maxlag = 250`. That gives another number only for chains of more than
  509 draws in the two functions that cut each chain in two, and of more
  than 254 draws in `effective_sample_size`, which takes the chains as they
  are given. The kernel and the method sum every lag.
- **New, documented and not exported:** `chain_halves`, which cuts each chain
  in two, and `values_change`.
- **What the test holds.** `test/diagnostics_reference_values.jl` has the
  library's numbers for seventeen cases of synthetic draws, and those of
  arviz-stats 1.3.3 beside them. The scripts that recorded them are in
  `test/diagnostics_reference/`. The package is held to the library's within
  1e-9 of the larger of the value and 1. A second record,
  `test/diagnostics_reference_values_more.jl`, has one long chain and three
  cases of the upper tail at a draw: there the package is held to the
  library's ESS of the indicator with the draw in it, and the library's own
  tail ESS stands beside it as the other answer. Where ArviZ gives another
  number is a table of six causes in `test/diagnostics.jl`. numpyro's
  recorded numbers
  stay in `test/diagnostics_reference.jl`, and the library's R-hat is held
  to them on the nine cases they cover.

### Fits from Python: where an export with centring cells starts, a batch that stops before its first commit, and one lane on a GPU

- **Breaking: a fit that an earlier version began is not resumed.**
  `python/rkm_bundle.py`, `python/rkm_fits.py`, `python/rkm_lanes.py` and
  `python/rkm_warmuphmc.py` change, and a fit's restart identity holds a
  digest of each of them:
  `run_fits(..., resume=True)` on an output that an earlier version began is
  refused with "restart identity mismatch (sources, data, starts, settings,
  environment or batching)". Finish a running fit before the pin moves, or
  start it anew. A finished output is refused in the same words, since the
  identity is compared before any fit's status is read; `fit_ledger` and
  `admitted_draws` still read it. It is a refusal: no fit goes on with other
  code than it began with. **`python/rkm_warmuphmc.py` changed in 0.1.95 as
  well, and the entry of 0.1.95 did not say it:** it is one of the files whose
  digests the identity holds
  (`_environment()` in `python/rkm_fits.py`). There are twelve. Up to 0.1.95
  they were eleven: every compiled program of a fit is built through
  `python/rkm_checks.py`, and its digest is new in this version.
  - For a model that solves an ODE the identity also holds the versions of
    diffrax, equinox, lineax and optimistix and the choice of solver
    (`RK_JAX_ODE_KERNEL`): such a fit is refused on resume after one of them
    changed. A fit without an ODE is not refused for the choice of solver. If
    its model imports equinox for its loops, the version of equinox is held as
    well.
  - The identity's entry `prepared` follows the values that `prepare_data`
    returned. The raw inputs are in the identity too, as they were.
- **Fixed: an unfinished fit whose prepared data hold an array of strings, such
  as the names of its groups, finds its batch again on `resume=True`.** The
  name of a batch's folder was made from the text that JAX prints for the
  structure of the prepared data and the starts, and from the shapes and types
  of their arrays. The strings themselves are in the
  name now. Fits with equal strings share a batch,
  and fits that differ in a string stay in two. A fit with a NaN among its
  strings stays in a batch of its own. The folders of all fits have other names
  than before; the run's ledger records them, and finished outputs are read as
  before.
- A resume that would look for a batch under another folder name than the run
  recorded is refused with an error that names the fits, before any batch
  starts.
- **Fixed: an export of a model with centring cells and no walk states records
  its controls, and its bundle starts there.** `export_brm_method` wrote
  `initial_control` for a model with walk states alone, and `WarmupHMCBundle`
  starts every chain of an export that records none at control zero. This
  concerns an export of a model with centring cells and no walk states that
  is given a control (`warmuphmc = (; control)`). The export records the
  control for
  every model with centring cells: the one its method was given, zero without
  one. `n_states` stays with the walk states.
- **Fixed: the exported start is a point of the model, and a bundle maps it
  into the sampler's frame at the controls the chains start with,** wherever
  the export has centring cells. 0.1.95 mapped it for an export with walk
  states alone.
- **This moves the start of an export that 0.1.95 or an earlier version
  wrote** for a model with centring cells and no walk states. Such an export
  records no controls: its chains start at control zero, at its exported
  point of the model. Before, they started at that vector read in the
  sampler's frame, which is another point of the model wherever a cell's map
  at zero is not the identity. No control and `initial_control=0.0` give such
  an export one start. A `FitJob.initial["position"]` is in the sampler's
  frame and is taken as given, as before.
- **Fixed: a `ReplicaExchangeBundle` batch that stops before its first lane
  checkpoint is started again by `resume=True`.** `run_fits` committed the
  batch's manifest when the batch began and again when its lanes were sized,
  both times without a lane state, and a resume refuses a manifest without a
  lane state ("this lane batch committed no
  lane checkpoint to resume from; rerun it into a new output"). The sizing is
  itself a stop before the first lane checkpoint: it raises when the card has
  no room for one ladder. The batch's
  first commit is now its first lane checkpoint, which follows the sizing
  and carries the plan of the lanes. A stop before it leaves no manifest,
  and `resume=True` starts the batch again in the same folder and goes on to
  the batches after it, as for the other bundles. A manifest without a lane
  state that an earlier version left keeps its refusal.
- **On a GPU no round is compiled at one row.** `run_lanes` compiled its
  round at as many rows as it had lanes, so a batch of one chain, or any
  batch given `lanes=1`, compiled the round at one row with the
  command-buffer options. The replica scheduler does not narrow its
  rounds below two rows, with the words "at width one the CUDA
  command-buffer round can corrupt an otherwise valid phase". The rule
  holds in both places, and it stands once, in `python/rkm_lanes.py`:
  `COMMAND_BUFFER_ROWS = 2`; `command_buffered()`, whether a round compiled
  in this process takes the options, which is on a GPU; and
  `round_rows(lanes)`, the rows that a round of that many lanes is compiled
  and run at. A single lane on a GPU has an idle row beside it, to which no
  chain is assigned. `lanes` in the result of `run_lanes` counts the lanes,
  as before, and the dense method's condition `lanes >= chains` counts lanes
  too. On a CPU `round_rows(lanes)` is `lanes`, and nothing changes there.
  The replica scheduler keeps its two rows on every backend, as it did.
- Tested without a sampler (`test/bundle_contract.py`): an export with two
  cells and no walk states, whose map is not the identity at zero, with and
  without recorded controls, fixed and adaptive, loaded with no control and
  with three. With a sampler, where `RK_JAX_PYTHON` is set
  (`test/brm_export.jl` runs `test/brm_cells.py`): a bundle of an export
  that was given a control of 0.5 starts at that control and at the point of
  its native checkpoint, the emitted density and gradient there are the
  checkpoint's, and with a control of 0.25 chosen in Python the chains still
  start at the exported point of the model. The stop before a checkpoint
  (`check_stop_before_checkpoint` in `test/replica_exchange.py`) is made
  twice, while the lanes are sized and at the first write of the batch's
  arrays: the folder holds no manifest after either, and the resume gives
  the attempts, the fits and the rounds of a run that never stopped. One
  lane (`check_one_lane` in `test/warmuphmc_lanes.py`): with the backend
  reported as a GPU, the round of one lane is compiled at two rows and one
  row is given a chain; on a CPU, with the rule of a card put in the place
  of `round_rows`, a fit of one chain beside an idle row is admitted with
  all its draws, and a stop and a resume of it give the uninterrupted run.
  **On a card alone:** the same fit compiled with `command_buffers=False`
  ends in the phase of the fit compiled with them; whether the bits of the
  two are equal is printed and not held.

### Declared data in a JAX module

- **Breaking: `jax_source(...; data)` refuses a method that assigns a
  declared input.** Declared data stays the same for every call of a run,
  and `prepare_julia(...; data)` has refused a method that assigns a
  declared input since 0.1.55. `jax_source` took the declaration and wrote a
  module, in which a kernel with a specification that reads a declared input
  is given the value that the run was prepared with. It refuses now, with
  the words of `prepare_julia`, which for an input `x` are "data input x is
  assigned by the method; data stays the same for every call of a run". The
  two ask one check, which looks at every instruction of the method, in
  whichever arm of a branch or pass of a loop it stands. What to change:
  declare only inputs that the method does not assign.
- **One form is built by `prepare_julia` and refused by `jax_source`:** a
  method that assigns a declared input `d` only by copies that nothing
  needs. `prepare_julia` drops such copies first and asks afterwards. It
  drops a copy `d = o` where `d` is no output of the method and every later
  read of `d` can read `o` in its place: `o` is not declared, its example
  has the type and the axes of `d`'s, neither is assigned between the copy
  and the read, and the copy has run on every way to the read. A copy in one
  arm of a branch does not count after the branch, and a copy in the body of
  a loop counts only later in the same pass: both routes refuse
  `if c; d = o; end; y = f(d)`. Where a copy is dropped, the driver reads the
  caller's `d` before it and `o` after it, which is what the method
  computes. `jax_source` asks the method with its copies and refuses it.
- **Fixed: a JAX module took an entry input for declared data that the
  method sets it to, also where it was read before that.** Where a method
  copies a declared input under another name (`kk = s.k`), a module takes
  the name for the input: a kernel that reads it is given the prepared data,
  and a size that it sets is known while JAX traces. Up to 0.1.95 a module
  did the same where the name is itself an entry input, such as a field of a
  state that the method sets to its start again (`y = f(s.x); s.x = start`,
  with `start` declared): a name whose every write copies a declared input
  was read as the prepared data by every call of a kernel, wherever the call
  stands.
  An entry input is now read as the method reads it, whatever is copied into
  it.
- **Breaking: an entry input that the method sets to declared data is not
  taken for the data, also where the method sets it before every read of
  it.** Up to 0.1.95 a module took such an entry input for the data: a
  kernel with a specification that read the entry input was given the
  prepared data, in which a size is known while JAX traces. The entry input
  is now traced as any other. A kernel that reads it takes it as an argument
  of every call, and a module in which it sets the length of an array is
  refused ("an array whose length depends on data"). What to change: copy
  the declared input under a name that is no entry input, or read the
  declared input itself.

### A target handed to `transition!`: the type of its scalars, and a workspace that calls none

- **Breaking, in a small way: a target handed to `transition!` as itself gets
  each scalar argument in the type of its prototype.** A method can give a
  scalar another type than its prototype has: the constant `2` for a quantity
  prototyped as `0.`, or a binding that returns an `Int`. Up to 0.1.95 the
  function was then called with the `Int`. It is now called with `2.0`, also
  for a scalar inside a tuple control, as the C and C++ entries hand a target
  one. The value is converted as `convert` converts it, so for a prototype of
  a float it is rounded to that type: a `Float64` to the nearest `Float32`, a
  large integer to the nearest float. No number is refused there for its size:
  a `Float64` beyond the range of `Float32` reaches the target as `Inf32`. A
  value that `convert` refuses, 0.5 for a prototype of `Int`, is refused
  before the target is called, with the quantity's name, the value and both
  types. **What to change:** nothing where the target takes a number of either
  type. Where it tells them apart, give the prototype the type the method
  makes, or write the constant in the prototype's type.
- **Fixed: a bound target ran into a `TypeError` in such a method.** The
  handle of `bind_julia_oracle` was refused, by a `TypeError` that named
  neither the argument nor the quantity, where the same function handed over
  as itself ran. Both forms now run and get the same value.
- **Fixed, and a call can meet the refusal: a target handed to a workspace
  that calls none.** `transition!` did not ask whether the workspace calls a
  target, and one prepared without `gradient=` took a function. It is now
  refused, in the words `bind_julia_oracle` always had: `no reachable gradient
  call in this workspace`. `prepare_julia(program, prototypes; gradient=:name)`
  refuses a name that no call of the method has, by the name. It refuses the
  right name too, for an entry that never calls the target: a package that
  prepares several entries of one method with one `gradient=` meets this at
  such an entry. **What to change:** name the kernel in `gradient=`. For an
  entry that calls no target, leave `gradient=` out and pass `nothing`, which
  stays the call for a workspace without a gradient call.
- **Fixed: a handle bound a second time.**
  `bind_julia_oracle(workspace, bind_julia_oracle(workspace, f))` returned a
  handle around a handle. The bind now returns the handle it is handed.

### `importance_resampling_method` and `pathfinder_method` refuse log ratios of which no weights can be made

- **Breaking: a call with a `NaN` or `+Inf` among `log_ratios`, or with ratios
  that are all `-Inf`, is refused.** In 0.1.95 the method asked of its ratios
  only that there is one. It is now an `ArgumentError` that names
  `log_ratios`, on the interpreter and in compiled Julia. The JAX module reports
  the same words as its runtime checks do (`runtime_checks`), and the C++
  function returns the status 1 and no message. A caller whose ratios can be
  such tests them before the call,
  `all(<(Inf), log_ratios) && any(isfinite, log_ratios)`, or catches the
  refusal.
- **A `-Inf` among finite ratios is a weight of zero,** and its draw
  is never taken.
- **`pathfinder_method` comes to ratios that are all `-Inf` by itself** where
  no draw of the kept Gaussian has a finite log density: with a single draw
  outside the support, or from a start at which the gradient is not finite.
  That call is refused after the path and the draws, with the `ArgumentError`
  "no draw of the kept Gaussian has a finite log density". With few draws,
  give more; or catch the refusal and take another start. In the JAX module
  with the default `runtime_checks = :raise`, a raise in one lane of
  `jax.vmap` ends the call for every lane.
- `psis_log_weights` checks nothing, as before. Its docstring now says that it
  returns weights that are all `NaN` for such ratios.
- Test: `test/pathfinder_method.jl`, "ratios that are no numbers, or that are
  all -Inf, have no weights".

### A call of `lbfgs_method`, `finite_start_method` and `pathfinder_method` refuses the settings that the constructor refuses

- **Breaking: a setting that the constructor refuses is refused at a call
  too,** by `run!` and by `transition!`, in the same words. In 0.1.95 the
  conditions stood in the constructors alone, and a call did not ask them.
  What to look for: a call that gives `n_draws_elbo`, `max_trials`,
  `first_step`, `curvature`, a tolerance, `init_radius` or `max_iterations`
  a value of its own.
  Give a value that the constructor takes.
- The conditions stand in one function, which the three constructors call on
  their keywords and every call on its entry. The check of a call runs before a
  key is taken from a Julia generator, so a refused call leaves the generator
  as it was.
- The JAX module and the C++ source take the numbers they are given, as before:
  their caller holds the settings to these conditions.
- `SamplerTransition` has a seventh type parameter, the type of that check, and
  a field for it. Code that writes `SamplerTransition{Names}` or reads the
  documented fields is not affected.
- Tests: `test/lbfgs_method.jl`, "a path from a start that is drawn", and
  `test/pathfinder_method.jl`, "a start that is drawn, and what the constructor
  refuses".

### `run!` refuses an array of another length than `lbfgs_method`, `finite_start_method`, `pathfinder_method` or `importance_resampling_method` was built with

- **Breaking: in 0.1.95 the interpreter took an array of another length.**
  `run!` of the four methods did not ask the axes of an array at its entry.
  The resampling ran over the ratios it was given and wrote into the
  `resampled` of the build. What to look for: a call of `run!` that gives one
  of the four methods an array of another length than the method was built
  with.
- **Now** `run!` and `transition!` of the four methods refuse, at the entry of
  the call, an array that the method sizes its results by and whose axes are
  not those of the build: `position`, for `pathfinder_method` also `draws`,
  `log_ratios` and `resampled`, and for `importance_resampling_method`
  `log_ratios` and `resampled`. The refusal is a `DimensionMismatch` that
  names the input and both axes:
  "`log_ratios` has the axes (Base.OneTo(2),), and the method is built for the
  axes (Base.OneTo(4),); build a method for each size". Build one method for
  each number of draws and each number of coordinates.
- **`control` is not held to the build.** The method only hands it to
  `value_and_gradient`: the interpreter takes a control of any size, and
  `prepare_julia(method; data = (:control,))` lets each compiled call give one
  of another length, as before.
- **Compiled Julia refused such a call before,** with
  `DimensionMismatch("Julia transition array axes")`. For these four methods
  the words are now the ones above; the type of the error is the same.
- The docstring of `importance_resampling_method` says that the number of draws
  is fixed when the method is built, and those of the three others say it of
  the number of coordinates.
- The interpreter of the other methods of the package is unchanged.
- Tests: `test/pathfinder_method.jl`, "ratios that are no numbers, or that are
  all -Inf, have no weights" and "a start that is drawn, and what the
  constructor refuses"; `test/lbfgs_method.jl`, "the search doubles and bisects
  to a step that meets both conditions" and "a control declared as data runs
  at another length".

### `history_length` is fixed where `lbfgs_method` and `pathfinder_method` are built, and is no input of a call

- **Breaking: `history_length` is no input of `run!` and `transition!`, of the
  JAX module or of the C++ entry.** The documents of 0.1.95 said that it is
  fixed when the method is built, and the method took it at a call all the
  same. Build the method with the number of pairs you want:
  `lbfgs_method(; history_length = 20, ...)`.
- **What a caller sees who still passes it:**
  - `run!` and `transition!` refuse the call with an `ArgumentError` that
    names it: "no input of this method: `history_length`. Its inputs are ...".
  - The JAX module's `INPUTS` no longer holds the name, and `transition` takes
    its inputs by position in the order of `INPUTS`. A caller who builds the
    arguments from `INPUTS` is not affected. A caller who wrote the positions
    out passes one argument too many, which Python refuses with a `TypeError`.
  - The C++ entry has one parameter less.
- **Where a call gave a smaller value than the build's,** build the method
  with the smaller number instead.
- **Why: the pairs are stored in arrays that have the rows of the build.** In
  0.1.95 a larger `history_length` at a call was taken, since the number was
  an input of the call, and the arrays had the rows of the build.
- The method takes the number as a value of its build (`constants`), so the
  texts of the JAX module and of the C++ source hold it as a number.
- **The refusal of a name that is no input names it, for every method.**
  `resolved_inputs` said "unknown resolved input override"; it now says which
  name, and which names the method takes. It is an `ArgumentError` as before.
- Tests: `test/lbfgs_method.jl`, "the search doubles and bisects to a step
  that meets both conditions" and "the forms of the two methods, and a
  compiled iteration that allocates nothing"; `test/pathfinder_method.jl`, "a
  start that is drawn, and what the constructor refuses".

### A call with a Julia generator and the stream it would replace is refused

- **Breaking: `transition!(prepared, generator; rng = random_stream(key))` and
  the same call of `run!` are refused** for every transition of `draws_from`:
  `lbfgs_method` and `pathfinder_method` with a start that is drawn,
  `finite_start_method`, `importance_resampling_method`, `mclmc_method`,
  `mclmc_tuning_method`, and a transition that a caller gave to `draws_from`.
  Until now such a transition did not ask for the pair, and the stream that
  it made from the generator's key took the place of the keyword's. Give one
  of the two.
- The refusal is an `ArgumentError` that names the input: "a Julia generator
  and `rng = random_stream(key)` were both given, and the generator's key
  would replace the stream; give one of the two". It comes before a key is
  taken, so the generator is as it was.
- The built-in samplers that draw from variates or from a stream refused the
  pair already, with "supply either an RNG or its random variates".
- Test: `test/lbfgs_method.jl`, "a path from a start that is drawn".

### Prepared data that is equal in every fit of a batch enters the compiled round once

- **Prepared data that is equal in every fit of a batch is passed to the
  compiled round once,** without a row for each fit, in `run_lanes` and in the
  replica scheduler. **Breaking: for the same seeds the draws can differ from
  0.1.95,** on a CPU as on a card, also for a batch of one fit, which shares
  everything: a round that takes an array once is another program than one
  with a row for each fit, and an array of floats that enters a matrix product
  can be summed in another order. They are draws of the same posterior. For a
  replica batch on a card there is a second cause. The sizing of its lanes
  counted every prepared
  array for every lane and now counts a shared one once, so a batch whose
  lanes did not all fit can be given more of them. The number of lanes decides
  which temperatures warm up together and in which order chains reach their
  quorum, so other chains can be admitted.
  - **What counts as equal:** the type, shape and bytes of each array that
    `prepare_data` returns, after the cast to the export's precision. There is
    no tolerance, and the arrays need not be one object. `0.0` beside `-0.0`,
    or a NaN with other bits, is stacked as before. A `model.py` that
    ReactiveKernels wrote, as in every export of `export_brm_method`, keeps
    its prepared numbers in one array for each type, which is shared or
    stacked whole: with an outcome of counts that differs between the fits,
    the index arrays are stacked too.
  - **Compilations:** a kept round is kept for the arrays it shares. A study
    whose batches differ in which arrays happen to be equal compiles one round
    for each case, where it compiled one. No setting turns the rule off.
  - **New in a batch's manifest:** `shared_inputs`, the names of the inputs
    that were passed once. In a replica batch's `lane_plan`,
    `shared_prepared_bytes` is new, and `prepared_bytes_per_lane` counts a
    lane's own arrays alone.
  - A changed runner file stops a resume of outputs that an older release
    wrote; see "Fits from Python" above.

### `export_brm_method` is a function of the package

- **New: `export_brm_method` is exported.** Up to 0.1.95 a caller got it by
  `include("examples/brm_export.jl")`, which defined sixteen functions and a
  constant in the caller's module. `using ReactiveKernelMethods` gives it
  now, with its docstring. Its methods are in an extension that Julia loads
  once BayesianRegressionModels, ReactiveKernelsPPL, WarmupHMC, Enzyme and
  LogDensityProblems are loaded. A session that holds an `RKBRMI` model has
  three of them loaded and adds `using WarmupHMC, Enzyme`.
- **New: a call before the extension is loaded says which packages to
  load.** Julia's `MethodError` then ends with one sentence: the packages the
  function is defined with, which of them are not loaded, and the `using`
  line to add. `brm_centering_kernels` says the same while
  BayesianRegressionModels is not loaded.
- **Breaking: the keyword `streaming` of `export_brm_method` is gone.** It
  was accepted and never read. A call that passes it is refused with a
  `MethodError`: delete the keyword. `export.json` keeps its field
  `streaming`.
- **Breaking: the include no longer defines the other functions.**
  `json_rows`, `prepare_brm_method`, thirteen more functions and the constant
  `BRM_CHECKPOINT_REPORT_STEPS` are the extension's own and no names of the
  package. A script that called one of them has no public replacement.
- **`examples/brm_export.jl` stays for now and defines nothing.** It loads
  the packages that its `using` lines named, so a script that includes it and
  calls `export_brm_method` runs unchanged. A later version removes the
  file. Replace the include by `using` lines for the packages the script
  calls.
- **Dependencies.** JSON, DifferentiationInterface and the standard library
  TOML become dependencies. All three are loaded with the package already,
  through Treebars, ReactiveKernels and Preferences, so no environment gains
  a package. Enzyme, LogDensityProblems, ReactiveKernelsPPL and WarmupHMC
  become weak dependencies. Their bounds are JSON 1, DifferentiationInterface
  0.7, LogDensityProblems 2, Enzyme 0.13, ReactiveKernelsPPL 0.2 and WarmupHMC
  0.3.1. An environment reaches fewer of them, because
  BayesianRegressionModels 0.3.151 asks Enzyme 0.13.222, ReactiveKernelsPPL
  0.2.130 and WarmupHMC 0.3.47.

### `lbfgs_method` and `pathfinder_method` say whether their start was finite

- **`finite` is a result of every path.** It was one only of a path whose
  start is drawn. A start given as `position` at which the log density or its
  gradient is not finite ends the path with `converged = false` and
  `iterations = 0`, as a first search without a step does and as
  `max_iterations = 0` does. Without `finite`, only the count
  `evaluations = 1` tells it from the first, and nothing from the second.
- **Breaking, for a caller who takes the results by position** (the tuple of a
  JAX module's `transition`, or the C++ entry): a path from a given start has
  one result more. In `lbfgs_method` `finite` is the last; in
  `pathfinder_method` it stands before `rng`, which was the last. Take the
  results by the names in `OUTPUTS`. A path whose start is drawn has the
  results it had, in the same order.
- **The docstrings say what they did not:** that a prepared call lends its
  result arrays, and how to keep several paths; the four ways in which
  `best_iteration` is 0, of which a start at the maximum is one; that a
  start that is not finite ends the path; and when `pareto_shape` is no
  shape: `Inf` with fewer than 25 draws, and otherwise `NaN` with 25 to 29, as
  in arviz-stats. No shape was estimated then, and the weights are the plain
  normalized ratios. Hold it to a threshold as `pareto_shape <= 0.7`:
  `pareto_shape > 0.7` is false for a `NaN` too. The package itself holds no
  shape to a threshold.
- Tests: `test/lbfgs_method.jl`, "a poor first trial still brackets a Gaussian
  with a large offset"; `test/pathfinder_method.jl`, "a path that cannot leave
  its first point" and "ratios that are no numbers, or that are all -Inf, have
  no weights".

### A call converts a setting as the constructor does, and compiled Julia names the input that it refuses

- **`run!` and `transition!` of `lbfgs_method`, `finite_start_method` and
  `pathfinder_method` give a setting the type that the constructor gives it:**
  any real number where the method has a floating-point number, any integer
  where it has an integer. `transition!(prepared; first_step = 1)`, as the
  docstring writes the default, was refused with "expected a scalar of type
  Float64", and a method for `Float32` refused a tolerance written as `1e-3`.
- **Breaking, for `run!` alone:** it took a setting as the call gave it, and
  the constructor alone converted one. `max_trials = 2.5` is refused now, by
  name, and a method for `Float32` that a call gives a `Float64` setting runs
  in `Float32` as compiled Julia does. Write an integer where the constructor
  asks for one.
- **For every method, what compiled Julia refuses at a call names the input,**
  or the destination, and says what it got: "`control`: an array has the axes
  (Base.OneTo(5),), and the method is built for the axes (Base.OneTo(3),);
  build a method for each size, or name the input in `data` of
  `prepare_julia` where the method only hands it on". It said "Julia
  transition array axes". The types of the exceptions are as they were; a
  test that matches the old words needs the new ones.
- Tests: `test/lbfgs_method.jl`, "a poor first trial still brackets a Gaussian
  with a large offset", "a density that is no Gaussian, and single precision",
  "a uniform start, drawn again until the density is finite" and the forms'
  set; `test/pathfinder_method.jl`, "a start that is drawn, and what the
  constructor refuses".

### A call of `mclmc_method` and `mclmc_tuning_method` refuses what the constructor refuses

- **Breaking: a step built with `cached` refuses a new position without its
  target.** In 0.1.95 its entry held the value and the gradient of the build,
  and the check that the other samplers ask of a call with `position` or
  `control` and no `logdensity` and `gradient` was left out for a transition
  of `draws_from`. `run!` and `transition!` now refuse that call in the
  words of the other samplers, "supply the cached target for the updated
  position or control", and a call that gives one of `logdensity` and
  `gradient` without the other. Give both with the position: they are what the
  last step or the tuning returned.
- **Breaking: a call refuses a step size that is not finite and positive,**
  whatever the decoherence length: "step_size must be finite and positive".
  In 0.1.95 the constructor asked that, and a call did not.
- **Breaking: every number that the constructor refuses is refused at a call
  too,** by `run!` and by `transition!`, in the constructor's words, but for
  an `n_length` above the `capacity` of the build, which runs `capacity` steps
  as before. In 0.1.95
  a call took them: the conditions stood in the constructors alone. What to
  look for: a call that gives a step size, `trust`, `energy_error_target`,
  `n_averaged`, `n_length`, a scale or a direction of its own. Give a value
  that the constructor takes.
- **Breaking: `kicks` and `drifts` of a call are held to what a row is held
  to.** In 0.1.95 the constructors alone asked the row's check. Weights of a
  call that are not finite, do not sum to 1 or do not read the same from both
  ends are refused in the words of the row's
  check, and so is an `order` of the tuning that is no even number.
- **Breaking: a `position` of another length than the build's is refused on
  the interpreter too,** with a `DimensionMismatch` that names it and both
  axes, as for `lbfgs_method`. A `direction`, a `scale` and a cached
  `gradient` that do not match the position are refused by name as well.
  Compiled Julia refused such a call before, in the words "Julia transition
  array axes". Build one method for each number of coordinates.
- **What a row with another number of stages meets at a call is as it was,**
  and the docstrings say it: the interpreter walks the row it is given, and
  compiled Julia refuses one whose number of stages is not the build's, with
  a `DimensionMismatch` that names `kicks`. Name the scheme where the method
  is built, with `splitting`. A step that is prepared with
  `prepare_julia(method; data=(:kicks, :drifts))` takes a row of any number of
  stages. The same holds for a `control` of another size, which compiled Julia
  takes where `prepare_julia(method; data=(:control,))` names it.
- **A number of a call is converted as the constructor converts it,** as for
  `lbfgs_method`: `transition!(prepared; step_size = 1)` is the step of the
  size one. Compiled Julia refused it with "expected a scalar of type
  Float64".
- The conditions stand in one function, which the two constructors call on
  their keywords and every call on its entry, and the weights' conditions in
  one that the row's check calls too. The check runs before a key is taken
  from a Julia generator, so a refused call leaves the generator as it was.
- **The JAX module and the C++ function do not ask any of this,** as before:
  each computes with the numbers it is given, and its caller holds them to
  these conditions.
- A Julia generator together with `rng = random_stream(key)` in one call is
  refused, as for every method of `draws_from` (its own entry, above).
- Tests: `test/mclmc.jl`, "a call is refused what the constructor refuses, in
  the same words", "a call with a row of another number of stages", "a step
  with a cached target is given the target with the position" and, for a row
  that `data` names, "a step whose energy error is not finite is not taken".

### MCLMC refuses a start that is not finite, and its tuning tries the step size at the new scale, counts the steps not taken and sets no scale from a few positions

- **Breaking: `mclmc_method` and `mclmc_tuning_method` refuse a start at which
  the position, the log density or its gradient is not finite.** 0.1.95 did
  not ask this of a start, where the method is built or at a call. Give a
  start at which the target and its
  gradient are finite; `finite_start_method` draws one.
  - A `position` with a NaN or an infinity is refused where the method is
    built and at a call of `run!` or `transition!`: "position must be finite,
    as the chain starts there; position[2] is NaN". So is a `cached` target
    that is not finite, with its value.
  - A build never evaluates the target, so the target's value at a finite
    position is refused where the method runs, before its first step: "the log
    density at the start is not finite, ..." or "the gradient at the start is
    not finite, ...". This holds in every form. It is an `ArgumentError` in
    Julia; the JAX module raises it as its runtime checks do; the C++ function
    returns the status 1 and no message.
  - In a batch of chains in JAX one such start ends the call for every chain,
    with `runtime_checks = :raise` and with `:checkify`, and the words do not
    say which chain it was. Evaluate the target at every start before the
    call, or draw the starts with `finite_start_method`.
- **The tuning returns three more outputs,** `n_step_size_failed`,
  `n_scale_failed` and `n_length_failed`: the numbers of steps of its three
  stages that were not taken, because their energy error was not finite.
  Before, a tuning in which a third of the steps failed looked like any
  other. They stand after `rng`. **Breaking for Python callers of the JAX
  module that unpack its results into eight names:** there are eleven now;
  take them by name from `OUTPUTS`.
- **Fixed: the step size that the tuning returns after a short third
  stage.** Where the
  second stage set the scale, 0.1.95 divided the step size by the root mean
  square of new scale over old, and forgot the rule's estimates. The widest
  coordinate sets that number, and the narrowest one the step size.
  - The step size and the rule's estimates are now converted to the new scale
    by the rule's own law, and the last fifth of the second stage's steps, at
    least five, runs at the new scale with the rule going on. No call of the
    target is added, and the scale comes from the first four fifths.
  - The returned size was so tried at the returned scale. A test holds it
    between a quarter of the size that the rule settles at and three times
    it, on a Gaussian with one narrow coordinate, after a second stage of 100
    or 300 steps and no third one.
  - Every tuning whose second stage sets a scale returns other digits. The
    inputs, the outputs and what a call refuses are the same.
  - To sample with the length `sqrt(d)`, pass `n_length = 0`: the returned
    length is `sqrt(d)`, and the third stage is not needed for the step size.
- **Breaking: a second stage of fewer than fifteen steps leaves the scale**
  that the tuning was given, as a stage of one step did, and so does a longer
  one whose first part has fewer than ten positions. In 0.1.95 two positions
  set it: each coordinate got half of its move from the one to the other.
  A step that was not taken gives no position. The
  docstring says how long the stage should be; fifteen is where it begins to
  estimate.
- **Fixed: a kick straight against the direction can no longer end the call.**
  Where a step of about `8 sqrt(d - 1)` or longer in the unit of the scale
  starts exactly at the mode of a round target, rounding can put the
  argument of a `log1p` below -1. Such a step is now not taken, in every form.
- **Corrected in the entry of 0.1.95 below:** it said that a test holds the
  tuned step size's energy error variance per dimension "at its target". The
  test holds it between a quarter of the target and four times it, which is
  within 26% in the step size, after stages of 2000, 20,000 and 5000 steps.
- Tests: `test/mclmc.jl`, "a start that is not finite is refused", "the tuning
  counts the steps it did not take, for each stage", "the second stage tries
  the step size at the scale it sets", "a second stage of fewer than fifteen
  steps leaves the scale", "a step of the third stage that is not taken adds no
  distance" and the sets of the JAX modules and of the compiled C++. "a step
  evaluates the target once for each drift" now holds the places at which a
  step's program calls the target, by the regions around them: two, with
  `cached` and without.
- **Tests alone: steps that are not taken, in every form.** Until now only the
  interpreter ran one. Compiled Julia is held to the interpreter on a target
  with a wall, for the step and for a tuning whose later stages have steps of
  both kinds; the JAX modules and the tuning's C++ are held to compiled Julia
  on such calls. "a step has one half of its refresh before the splitting's
  step and the other after it" fails for a step that loses either half, which
  no test did.

### A warm-up takes a target that is a kernel

- **`warmuphmc_method` takes a kernel as `value_and_gradient`,** a
  `PureKernel` or what `@kernel` defines, beside the `BlackBoxKernel` that
  was all it took. The kernel has the inputs
  `(position, control)` and the results `(logdensity, gradient)`, as for the
  NUTS methods, and every form of the method has it inside: compiled Julia
  needs no `gradient`, `resolved_kernel` needs no `bindings`, and an emitted
  JAX module has no target to bind. `control` holds the chain's centring
  controls, so a kernel has no input for a model's data. The manual says what
  follows from that ("Warm-up schedules").
- **Breaking for `fixed_dense_method`: both warm-ups check such a kernel when
  they are built.** The builder declares the kernel's inputs as vectors of the
  prototype's element type, which `jax_source` needs. It refuses a kernel with
  another number of inputs or results, one that names them in the other order,
  and one whose declared types do not hold a chain's vectors.
  `fixed_dense_method` took a kernel before and checked none of this, and Julia
  does not read the declared types when it runs a round. What to change: give
  the kernel `have=(:position, :control)` and `want=(:logdensity, :gradient)`,
  and leave `types` out. A kernel whose text ends in two results, as names or
  as expressions (`return -dot(q, q) / 2, -q`), is taken.
- **A quorum module says in `TARGET_BINDING` how it takes its target,** as a
  NUTS module does, where that is not under the name `value_and_gradient`:
  `None` for a kernel, and for a black box of another name that name. `bind`
  ignores a name that the module does not ask for, and says nothing.
  `rkm_bundle` binds the model under the name that the module says, and refuses
  a module with `None`. A module that takes `value_and_gradient`,
  or has no target, has no such line.
- **Breaking: `rkm_bundle` refuses an export of an earlier version that does
  not ask for the bundle's model.** That is a `fixed_dense_method` whose target
  was a kernel, or either warm-up with a black box of another name than
  `value_and_gradient`. In 0.1.95 `rkm_bundle` bound its model under the name
  `value_and_gradient` and did not ask which name the module takes.
  What to change: export the method again with a
  `BlackBoxKernel` as `value_and_gradient`.

### A call of a name that nothing defines is refused where the method is built

- **Breaking: a method that calls a name nothing defines is no longer
  built.** The build refuses `at = place(rank - 1)` where nothing
  defines `place`. The first line names the update, the called name and the
  statement;
  below it stand the file and the line, and what to do. This holds in an
  update, among the equations of a state, and for a call inside an
  expression, a dotted call and the condition of a branch.
- What to look for, and what to change. Three kinds of text are refused: a
  method that never runs the call; a method of a state with such a call
  in an equation that the method does not read, since every equation of a
  state is built; and one whose function is defined after the method is
  built and before its first run. Define the function or the kernel in the
  module before the method is built, or give it in `bindings`.
- What is built as before: a function that the module defines below the text
  and before the build, a function of the block around the text, a function
  of `bindings`, and a call in an arm that the build cuts. Only a statement
  that is built is asked.
- The refusal knows two cases by name. A function without `!` that the text
  of another state defines is a name of that text alone: make it a function
  of the module. A call that hands such a function the state that holds it,
  as in `field_values(sweep)`, is not built in this version, and the refusal
  says what to write. Otherwise it names the nearest name in reach, if one
  is near.
- Tested in `test/states_together.jl`.

### An argument that an update assigns and does not read again is refused

- **Breaking: such an update is no longer built.** A plain value that an
  update is told is held in a copy where its text assigns the name, so

  ```julia
  add!(total, xs) = begin
      for i in eachindex(xs)
          total += xs[i]
      end
  end
  ```

  was built up to 0.1.95, and left the caller's `total` as it was. The build
  now refuses an update that assigns the name of an argument and reads it
  nowhere after that, where the call gives the argument as a plain value: a
  number, an array or `nothing`. A read that only gives the name its next
  value, as here, does not count. The refusal names the update, the argument
  and the statement, with the file and the line below. It holds for a method
  of a state, for a free update, and for the rules and the observers of
  another package.
- **Breaking: the same for `x[i] = v` and `copy!(x, v)`** where `x` is an
  argument that the call gives as a plain value, and nothing in the update
  reads `x` afterwards.
- **What the refusals pass over:** an argument that holds a record, as a
  phase point is, a named tuple or a random stream. A method of a state that
  is handed `z` whole writes the caller's fields with `z = z0` and with
  `copy!(z, z0)`, and `r = (; r..., counter=0)` sets the caller's stream. (In
  a method whose name has no `!` such a line is refused, see the next
  section.) So
  one text can be built for one call and refused for another. In a free
  update an assignment to the name of a record is refused as before, in the
  words that it "would name another record".
- What to change. Return the value and let the caller take it, as in
  `total = add!(total, xs)`; or assign a field of the state's own, under
  another name than the argument's; or hand the update the state and write
  through a dot, as in `s.total += xs[i]` and `s.x[i] = v`.
- What is built as before: an update that reads the name after the
  assignment, wherever its text can come to the read, also in the next round
  of a loop and in an arm that a build cuts; one that returns the name; and
  every write through a state or a record that is handed whole.
- Tested in `test/update_syntax.jl` and, for a rule and an observer, in
  `test/extensions.jl`.

### A method without `!` does not assign the name of a stream that it was given

- **Breaking: such a method of a state is no longer built.** A method
  without `!` changes nothing. One that assigns the name of an argument
  which holds a stream or another named tuple is refused where its call is
  built, whether the build holds the argument as a record or as one value:

  ```julia
  restarted(r) = begin
      r = (; r..., counter=0)
      coin = rand(r)
      return coin
  end
  ```

  The same for `r = other` and `r = f(r)`. A draw before such a line would
  move the caller's stream, and one after it the new one.
- **What to change:** give the new value a name of its own,
  `mine = (; r..., counter=0)`. `rand(mine)` leaves the caller's stream as
  it is.
- An argument that holds a number or an array is handed over in a copy, and
  a method without `!` may assign its name, as before. So may a routine that
  a layer puts in place of another.
- **Fixed: a draw from a stream that the update makes itself.** With `mine`
  as above, a method that is given a stream which the build holds as one
  value is built, and so
  is a free update that is given a number or an array beside the stream.
- Tested in `test/update_syntax.jl`.

### A method without `!` does not write into a stream that it was given

- **Breaking: such a method of a state is no longer built.** A method
  without `!` that writes a field of an argument which holds a stream or
  another named tuple, as in `r.counter = 0` and `r.counter += 1`, or copies
  into it with `copy!(r, q)` or `r .= q`, is refused where its call is
  built, whether the build holds the argument as a record or as one value. A
  phase point and a state that the caller holds count as named tuples, here
  and in the section above.
- **What to change:** give the new value a name of its own,
  `mine = (; r..., counter=0)`, and draw from that. Or name the method with
  `!` if it is to change what it is given: an update that hands a stream to
  such a method has it changed.
- Not asked: what a method without `!` writes through an update that it
  calls, as in `f!(r)`; a write into an array that it is given, which
  changes the call's copy as before; and a routine that a layer puts in
  place of another.
- Tested in `test/update_syntax.jl`.

### A named tuple or a random stream that a method writes comes back as written

- **Fixed: a named tuple that a method holds as one value comes back as the
  method wrote it.** A method can
  hold a named tuple of the caller, as a stream is one, as one value. A draw
  from it, or a write into a field of it, moves the named tuple that the
  method returns, and a function that reads it whole after the write gets
  the written values.
  - **A wrong result in 0.1.95, shown by a run of it: the caller got a
    stream back that had not moved.** With `noise(r) = randn(r)`, called as
    `x += noise(rng)`, each step gave the stream back as it was given,
    `(key = 7, counter = 0)`. A caller that carried the stream from step to
    step had the same number in each of three steps, and nothing said so.
  - Within one step the draws were different ones:
    `x = noise(rng) - 2 * noise(rng)` was number 0 of the stream minus twice
    number 1, and the stream came back with `counter = 0` all the same.
  - A state that names the stream in a draw of its own, `x += randn(rng)`,
    gave it back moved, with numbers 0, 1 and 2 in three steps. A caller that
    made a stream for each step had the first number of each.
  - The run is of the interpreter and of compiled Julia, with ReactiveKernels
    0.2.267, and both gave the same.
- **Look at a method that draws and whose state names the stream in no draw
  of its own.** It is one of these:
  - a method without `!` draws from what it is told: `noise(r) = randn(r)`,
    called as `x += noise(rng)`. No held state is needed for it;
  - a state that another state holds draws from the stream that it was
    given, from a part of it as `pack.rng`, or from that of a holder which it
    was given whole;
  - the draw is from the field of a held state, `randn(inner.rng)`, or in a
    free update that is told the held state;
  - the caller has the stream under the name that the held state gives it,
    as `inner_rng`;
  - the draw is the default of an argument, as in `kick!(; u=randn(rng))`;
  - a free update that is the method itself draws from a field of its phase
    point.

  The same holds for a named tuple that only a held state writes, by a field
  or by an entry of an array in it. **What to make again:** results of
  several steps of such a method, where the stream or the named tuple was
  carried from one step to the next.
- **Built in this version:**
  - a draw below what is handed whole, `rand(state.pack.rng)`, and one from
    an argument that the call leaves out and whose default is the stream, as
    in `noisy(; r=rng) = randn(r)`. Both move the caller's stream;
  - in a held state, a whole value for a named tuple that it was given, as in
    `a = (; mu=0.0, n=a.n)`, and `copy!(a, b)` between two named tuples of
    which the method holds one as a record.
- **Breaking: an update of a state, with `!`, that assigns the name of its
  argument changes the named tuple that it was told.** In

  ```julia
  settle!(p) = begin
      p = (; p..., mu=p.mu + 1.0)
      out = mean_of(p)
  end
  ```

  `settle!(stats)` gives `stats` the new `mu`. The same for `p = q`, for
  `copy!(p, q)` and for a stream.
  - **What to look for:** a text that reads `stats` after the call and
    counts on it being as it was. The manual of 0.1.95 said of every
    argument that such an assignment "changes the update's copy of what it
    was told, and not the caller's value". A text that relied on that for a
    named tuple or a stream has to change.
  - An update that a method without `!` calls does the same: `restart!(r)`
    there changes the caller's stream.
  - A free update is not hit. A name that it assigns is its own, and the
    caller's named tuple stays as it was; told a record in the call, it is
    refused, as before, in the words that it "would name another record".
  - **What to change:** where the caller's value is to stay, give the new one
    a name of its own, as in `moved = (; p..., mu=p.mu + 1.0)`. A number is
    handed over in a copy, as before. An array is handed over in a copy.
- **Breaking: such an assignment has to have the fields of the named tuple
  that was told, where the build holds the caller's as one value.**
  `r = (; mu=0.0)` in an update that was told one with `mu` and `n` is
  refused there, and so is one with a field more. Assign the field,
  `r.mu = 0.0`, or give the new value a name of its own.
  - **Which case a text is.** The build holds an input as one value where no
    method of the state hands it to an update by its name, writes a field of
    it or assigns it a named tuple, and `constants` fixes no field of it. A
    copy of such an input is one value too: in `best = stats; clear!(best)`
    the call is refused. Where one method of the state does one of the
    three, the input and its copies are records in every method of the
    state. Handing over the input itself, `clear!(stats)`, is such a method,
    so that call is not refused in any state.
  - **A fault of 0.1.96: where the build holds the caller's as a record, or
    `constants` fixes a field of it, the text is not refused,** and nothing
    says that the caller's value, or a part of it, stays as it was. A later
    version refuses these texts too. Write them now as the refusal asks.
    - With fewer fields, the fields that the new value has are written into
      the caller's and the others stay: after `clear!(stats)`, `stats` is
      `(mu = 0.0, n = 3)`.
    - With more fields, the text stops where it reads the field that the
      caller's lacks, in words that name the field and not the cause ("no
      reactive field extra declared by the state kernel"). Where nothing
      reads that field, as with `r = (; r..., extra=1.0)`, the text is built
      and the caller's is as it was.
  - A named tuple that a function returned in the call itself, as in
    `clear!(moments(x))`, is held by nobody else. An update that assigns `r`
    and does not read it again is refused there by the rule for an argument
    that was told as a value, in that rule's words ("nothing else in it reads
    `r` after that"). One that reads `r` after the assignment is built, also
    with other fields.
  - An argument that the call leaves out is the update's own, and takes any
    fields, unless its default names a named tuple (see the next entry).
  - **Two more such texts are built, and nothing says that the caller's value
    stays as it was.** A later version will refuse them.
    - Where the caller's is a named tuple with a field that `constants`
      fixes, and the new value has that field too, `r` is a record of the
      update's own from the assignment on: with another fixed value there,
      with a value of the run, and with the same value. The caller's stays
      as it was.
    - Where a state that another state holds assigns the name of an input,
      and was given there a named tuple that an equation of its holder
      makes, the new named tuple is the state's own from the assignment on,
      with the same fields or with others. The holder's stays as it was.
- **Breaking: a default that names a named tuple is that named tuple** where
  the update writes it, as if the call had been told it. A stream and a phase
  point count as named tuples. What to look for: an update that writes into
  an argument which the call leaves out and whose default names one.
  - With `restart!(; r=rng)`, a write to `r` is one to `rng`. With
    `probe!(; z=point)`, a write to `z.position` moves `point`. A free
    update that assigns the name `r` itself has it to itself.
  - A method without `!` that assigns such an argument or writes into it is
    refused, as it is where the call gives the argument (see the two sections
    above): `restarted(; r=rng)` with `r = (; r..., counter=0)`. Give the new
    value a name of its own.
  - An update that only reads the argument has the value of the call.
- **Breaking: a method that writes a field of another value, and reads that
  value whole after it or returns it, is refused.** A Cholesky factor is such
  a value. Only a named tuple is made of its fields again. The same for a
  property that is no field:
  `F.L` of a Cholesky factor is computed from `F.factors`. Built: a
  method that reads the whole only before the write, and one that reads the
  fields alone.
  - A copy of a whole state after such a write counts as a read of the whole,
    also where nothing reads the value from the copy: a text with such a copy
    is refused, and has to change. The copy would hold the value of before
    the write, and the build cannot tell a later read of one of its fields.
    Copy what is needed by its name, as in `x = m.x`, or give the new value a
    name of its own. No `@kernel` text of this repository has such a copy.
- **Breaking: a result of a kernel is not read after its named tuple took a
  whole value.** With `r = f(x)` in the state's equations, for a function `f`
  of `bindings` that names its results, `r = spare` in an update and a read
  of `r.value` after it is refused. Give the whole value a name of its own.
  An update that reads
  only the whole after that is built, also from a copy of the
  state.
  - **One such text is still built in 0.1.96, and nothing says
    that the result is the old one:** `r` gets the whole value by a copy that
    does not give the arguments of `f`, as in `t = (; t..., r=spare)` for a
    state `t`, and `t.r.value` is read after it. A later version will refuse
    it.
- `mine = rng` is a stream of its own, and `rand(mine)` leaves `rng` where it
  is, also where the build holds `rng` as one value; `(; mine..., counter=0)`
  is built there too. In a free update that is the method itself,
  this is for a stream among the inputs.
- A part of an input can be asked for as an output by the build's name for
  it, as `pack_rng` for `pack.rng`.
- What stays as it was: an update that is told a named tuple and changes it
  only by another name keeps what it was told, as the value of the call. This
  is for a named tuple that the method holds as one value; a record shows
  the change under both names.
- This needs the type of the named tuple. A method that is built from example
  inputs has it. A builder that gives types alone has it for its inputs and
  for a copy of one, and not for a named tuple that the method computes.
- Tested in `test/random_draws.jl` and `test/update_syntax.jl`.

### A copy that leaves out a field which has a value by then is refused

- **Breaking: such a method is no longer built.** A state that another state
  holds can have a field which only its updates give a value, as `seen` of

  ```julia
  @kernel noted(total) = begin
      note!(x) = begin
          total += x
          seen = x
      end
  end
  ```

  A copy between two such states, `copy!(b, a)` or `b = a`, takes the fields
  that have a value where it stands in the text. In

  ```julia
  note!(b, x)
  for i in 1:n
      if i > 1
          copy!(b, a)
      end
      note!(a, x + i)
  end
  out = b.seen
  ```

  the first value of `a.seen` stands below the copy, so the copy would leave
  `seen` out in every round. The build now refuses the method where `b.seen`
  is read
  after such a copy, or asked for as an output, before it takes another
  value.
- The same without a loop: `snap = a` above the first `note!(a, x)`, then
  `copy!(snap, a)` below it, and a read of `snap.seen`.
- **What to change:** give the field of both states a value above the first
  copy, here with `note!(a, x)` or an update that sets it. The copy then
  takes it in every round.
- The build asks which statements can run before the copy, and not whether
  they do. Where a condition of the run keeps the copy from every round in
  which the field has a value, the text is refused too.
- What is built as before: a method that does not read the field after the
  copy, or gives it another value first. No method of the package has such a
  copy.
- Tested in `test/update_syntax.jl`.

### A state that another state holds

- **Fixed, and a result differs from 0.1.95: a state that hands itself whole
  to a state it holds.** `__self__` names the state in whose text it is
  written. A state hands itself to an update of a state that it holds, as in
  `absorb!(inner, __self__)`, or gives itself as an input where it holds the
  state, as in `inner = part(__self__)`. The held state's text has the
  holder under the name of its parameter or input, `whole` say, and
  `whole.n` is the holder's value of `n`, by a read and by a write.
  - With `absorb!(whole) = begin total += whole.n end` in the held state,
    `whole.n` is the holder's `n`, and not the held state's own, the
    quantity `inner_n`. Where the holder is itself held, as `outer` say, it
    is the holder's own, `outer_n`.
  - **What to look for:** a held state's text that reads or writes a
    field of a parameter or of an input for which its holder gives
    `__self__`, by position or by keyword.
    A free update that is given the state whole is not hit: it is built in
    the text of the state that calls it, and `t.n` there was and is that
    state's `n`.
  - **A text can meet a refusal:** where the holder has no `n` and the held
    state has one, `whole.n` names a value that nothing has, and the build
    says so.
  - A write through such a parameter is asked what the build knows as the
    holder's own text is: a field that an equation of the holder fixed, or
    one that stands for a name of `constants`, takes no value of the run.
  - Whole, the holder is no value. Read as one, as in `total += whole`, it
    is refused where the method is built: "a state that was handed whole to
    a state it holds stands where one value is read or written; it has
    fields, as in `whole.field`, and is no value by itself. Name the field,
    or hand the value over". An assignment to the name, `whole = ...`, is
    refused too. A copy of one held state into another leaves each with the
    holder it was given, and a function that takes the held state whole is
    given its values without the holder.
  - **In a text that is read as an extension's,** an update of a state that
    the extension holds can write a field of the extension's own through
    `whole.field`. An input of the extension's header is refused, and so is
    a value that another state of the extension keeps, as they are by every
    other way. A name that the extension does not take is refused in words
    that name the extension.

  No text of the package had the form, and none of its tests.
- **Fixed, and a text can meet the refusal: a copy of a whole state into a
  state that another state holds.** `copy!(gate, spare)`, `gate = spare` in
  an update, and `copy!(t, other)` in a free update that is given the two,
  write each field of `gate` that `spare` has too. The copy was not asked
  what the build knows of those fields. Where `gate` was given a name of
  `constants` for a field, as in `gate = switched(; a, enabled=fast)`, and
  `spare` a value of the run for it, the field was left out of the copy
  without a word: no quantity of the run stands for it.
  - **It is refused now where the method is built,** in the words of the
    write of that one field, `gate.enabled = v`, and with what to write:
    "`gate.enabled` takes a value of the run here, and `constants` gives
    `fast`, which it stands for here, as true, fixed when the method is
    built: the build decides by that value, so no update assigns the name.
    Give the value of the run another name. The copy writes every field of
    `gate`: assign the fields that the run gives one by one, as in
    `gate.field = value`". A field that an equation of the held state
    fixed is refused in the same way.
  - **Breaking:** the second form, `copy!!(gate, spare)`, is refused in the
    same words.
  - **What is copied as before:** a field that is the same quantity in
    both; a field that the build knows to have one value in both, by a name
    of `constants`, by two names of it, or by an equation of either state;
    and every field that the build does not know.
  - **A save and a restore are built as before:** `saved = gate`, and later
    `copy!(gate, saved)` or `gate = saved`, also from a copy of `saved`.
    What `saved` has for `enabled` is the value of `fast`, so the restore
    leaves the field alone.
    - **Breaking:** where a statement that can run before the restore gives
      `saved.enabled` another value, as `saved.enabled = v` or `saved =
      spare` do, the restore is refused: "a copy gives `gate.enabled` the
      value of `saved_enabled`, and the build decides by `gate.enabled`,
      which is true, fixed when the method is built. `saved_enabled` was
      made as a copy of that value, and a statement that can run before this
      copy gives it another one". In a loop that is also a statement further
      down. A value that is given after the restore is built.
  - **The same for an entry of a bank,** `rows = Vector{typeof(gate)}(undef,
    n)`, `rows[1] = gate` and `gate = rows[1]`.
    - **Breaking:** an entry with another value of a field that is fixed when
      the method is built, as from another table of `constants`, is refused
      by a bank that was declared with the first: "every entry of the bank
      rows must have the fields it was declared with". 0.1.95 asked an entry
      for the names and the number of its fields alone.
  - The advice of the refusal of `t = other` in a free update, "write
    `copy!(t, ...)` to overwrite its fields", holds: the copy is built
    unless it meets a field that the build knows, and then it says which.

  No text of the package had the form, and none of its tests.
- **Fixed, and a result changes: a copy from a state that was given a name
  of `constants` sets that value.** A copy gives the target the value of
  every field. Where `spare` was given a name of `constants` for a field,
  as in `spare = switched(; a=b, enabled=fast)`, and `gate` a value of the
  run for it, `copy!(gate, spare)` left that field out without a word: a
  copy takes a quantity from a quantity, and no quantity of the run stands
  for `fast` where the build alone reads it.
  - **The copy sets the value now.** With `constants=(; fast=true)`,
    `gate.enabled` is `true` after the copy, whatever it was. The same for
    `gate = spare` in an update, for `copy!(t, other)` in a free update
    that is given the two, and for a copy into any other record whose
    field is a quantity of the run.
  - **The same through a copy under a new name:** `snap = spare` and then
    `copy!(gate, snap)`, also through `(; spare..., a=b)`, through a copy of
    `snap`, and through an entry of a bank.
    `snap.enabled` is a value of the run, so a text can read it, and can
    assign it before the copy: `gate` then takes the assigned value.
  - **The same for a field that an equation of `spare` fixed,** such as
    `enabled = cfg.on` with a table `cfg` of `constants`.
  - **The second form, `copy!!(gate, spare)`,** sets the value too.
  - **A function that takes the state whole has the field.** The same for a
    number that an equation of the state fixed. In `y = f(spare)`, 0.1.95
    left out of what `f` is given a field whose name no quantity of the run
    stands for. So the function gets one field more, and
    one that goes over all of them, as `sum(values(x))` does, gives another
    number.
  - **The texts that are hit:** a copy of a whole record whose source has a
    name of `constants` for a field, with a `Bool` or an integer for its
    value, where the target's field is a quantity of the run and no
    equation of the method reads that name as a value.
  - **Breaking:** where `constants` gives the name a `Symbol`, or
    `nothing`, the copy is refused where the method is built. No quantity of
    the run can hold that value: "a copy gives `level` the value of
    `family`, and `constants` gives `family` as :normal, fixed when the
    method is built, which is no value of the run. Copy the fields that the
    run gives one by one, as in `gate.field = spare.field`". Up to 0.1.95
    the field was left out of the copy without a word. A text that does not
    need the field is refused too. The same for a field
    that an equation of `spare` fixed as `nothing`, and for a copy that was
    made of `spare`. `snap = spare` itself is built, and so is
    `copy!(spare, snap)`.

  No text of the package had the form, and none of its tests.
- **Fixed, and a result changes: what a held state computes is its own,
  whatever name `constants` has.** A state holds the field `steps` of a state
  held as `warm` as `warm_steps`. Up to 0.1.95 that was also the name under
  which `constants=(; warm_steps=100)` gives the 100.
  Now `warm.steps` is the state's own value, and `warm_steps` in the holder's
  text is the 100. The same for the fields of a phase point, of a named tuple
  and of a copy.
  - **As before, and as the docstring says:** an *input* of the held state
    that the holder does not pass takes the holder's value of that name, and
    one of `constants` too. `gate = switched(; a)` with
    `constants=(; gate_enabled=true)` is on.

  - **For the caller** the state's own value has a name of its own among the
    `outputs`, `warm_steps_`. Up to 0.1.95 the two shared the name
    `warm_steps`. An input that is called `warm_steps_` is not the state's
    value, which then has another name.

  No name that the package gives in `constants` is spelled like a value of a
  state it holds.
- **Fixed: a method is built that tells a call a number of `constants` by
  its name and reads that name elsewhere.** In
  `if b > 100; lower_by!(gate, fast); end; a += fast`, the number is
  set once, before the first step, and the method is built. The same for
  a function that takes a state whole which was given `fast`.
  - **The texts that are hit:** a method that tells an update a name of
    `constants` with a `Bool` or an integer for its value, in a branch or a
    loop that a run can leave out, and reads that name as a value in another
    place.
- **Fixed, and one result changes: a field two dots deep is the inner
  state's.** Where a state that is held as `m` holds a state `inner` in
  turn, the text that holds `m` names that state as `m.inner`. The
  docstring of a state inside a state says so of `name.field`, and it held
  one dot deep only. In 0.1.95, `m.inner` was the bare
  name `m_inner`: the stem of the inner state's quantities, such as
  `m_inner_total`, and no quantity itself.
  - **A read, `m.inner.total`,** was a field of a quantity `m_inner` that
    the method does not have. It reads `m_inner_total` now.
  - **A write, `m.inner.field = v`,** went the same way and was not asked
    what the build knows. It writes the inner state's field now, and is
    asked as the write one dot deep is, in the same words, with the field
    named as the state that holds it does: "`centre.centring` is nothing,
    fixed when the method is built, and takes a value of the run here;
    give the value of the run another name".
  - **A call, `add!(m.inner, x)`,** calls the inner
    state's update. A text that is read as an extension's calls an
    update on a state by the name under which that text holds it, as
    before. Where it finds no update for a call with a dot, the refusal says
    this now, and what works: an update of the state that holds `inner`
    which makes the call. It said how to define an update of that name.
  - **A result can change without a word: a call with a dot, one dot deep,
    where two updates have the name.** With `add!` an update of the state
    held as `inner` and also a free update, or an update of the holder,

    ```julia
    @kernel add_inside!(t, x) = begin
        add!(t.inner, x)
    end
    ```

    called as `add_inside!(__self__, x)` calls the held state's own `add!`,
    as `add!(inner, x)` in the holder's text always did. The same for
    `add!(self.inner, x)`. Where the held state has no update of that name,
    the other one is called as before.
  - **The result that changes: a copy of the whole of a state that holds a
    state.** `copy!(m, other)` and `m = other` paired the two bare names,
    which no quantity stands for, so the inner states' values were left out
    of the copy without a word. They are copied now with the rest, and
    asked as the copy in the point above is.
  - **The same for a record that the equations of a held state make,** such
    as a phase point `init = point(q)` in the text of the state held as `m`.
    `m.init.q` was a field of a quantity `m_init` that the method does not
    have, and it is the record's `q` now, by a read and by a write. The
    result that changes is again the copy of the whole state, `copy!(m,
    other)` or `m = other`: the values of the record were left out without a
    word. They are copied now.
    - A function that takes the held state whole has the record as a field
      now. Every value of the record is computed for such a call, also a
      gradient.
    - **Breaking:** a copy between two states that hold records of different
      fields under one name is refused now: "incompatible reactive fields".
      A text that does not need the records is refused too. Copy the other
      fields one by one.
    - A record that only an update of the held state makes, as in
      `run = (; first, last)`, is not reached so: a copy still leaves it out.

  The package has one state inside a held state: the chain of a warm-up
  holds the recorder of its leaves, `halo`, which holds three states. Its
  tests had two, `holder_of_holder` and `leaf_pacing`. Each calls the updates
  of a state by its name, and none reads two dots deep or copies such a state
  whole; the test of `holder_of_holder` asks the value that it asked in
  0.1.95. No state that the package holds makes a record by an equation.
- **Breaking: the call of an update on a held state that was handed on is
  refused where two states answer to it.** A state that is handed to an
  update, as `twice` in `run_it!(twice)`, is known there by what its names
  stand for. Two held states that were given the same values under the same
  input names, and that keep nothing of their own, are the same by that.

  ```julia
  @kernel adds(t) = begin
      step!() = begin
          t += 1
      end
  end
  @kernel doubles(t) = begin
      step!() = begin
          t *= 2
      end
  end
  @kernel two_rules(t) = begin
      up = adds(t)
      twice = doubles(t)
      run_it!(p) = begin
          step!(p)
      end
      go!() = begin
          run_it!(twice)
      end
  end
  ```

  - **Up to 0.1.95** the build took the first held state that answered,
    without a word. **A wrong result, shown by a run of 0.1.95:** `go!` of
    this text gave 4.0 from `t = 3.0`, the update of `up`, where 6.0 is
    right. With `twice` held before `up`, `run_it!(up)` gave 6.0, where 4.0
    is right. Called by its name, `step!(twice)` gave 6.0 and `step!(up)`
    gave 4.0. The interpreter and compiled Julia gave the same.
  - **The build refuses the call now,** and names both states in the order
    in which they are held. The same for a state that is handed to the
    update of another held state, and for one named with a dot,
    `step!(runner.mine)`.
  - **Refused too where only one of the two states has the update.** The
    text could as well have handed on the other.
  - **What to change:** call the update in the text that holds the state, by
    its name there, as in `step!(twice)`; or give one of the two definitions
    another input name or a field of its own.
  - **What is built:** a text that only reads, writes or copies
    the fields of the state that it is handed, two held states of one
    definition, and two states of which one has a field of its own.
- **Fixed, in the words of a refusal: `a += 1` among the equations of a
  state.** Among the equations nothing runs, and `a += 1` there is
  `a = a + 1`: an equation that gives the name its value from the name
  itself.
  The statement is refused now where the text is read, also inside a
  branch, beside the call and the loop that 0.1.95 refuses there, and with
  the same form to write: "`a += 1` stands among the equations of a state,
  where nothing runs: an equation gives a name its value, and this would
  give `a` its value from `a` itself. Write the statement inside an update
  of the state". The same for `-=`, `*=`, `/=`, `&=`, `|=` and their
  dotted forms. No state of the package or of its tests has the form among
  its equations.

### An update can call the function whose name it assigns

- A free update such as

  ```julia
  doubled!(state) = begin
      double = double(state.a)
      state.y = double + 1
  end
  ```

  calls the function that `bindings` gives as `double`, or the kernel of the
  module with that name, and `double` is the result after the call, as in an
  update of a state.
- **Breaking: a free update that assigns a name which both its module and
  `bindings` define can give another number, without an error.** Its call of
  that name calls the one
  of `bindings`, which is asked first, as in an update of a state.
- **Breaking: such a call is refused in a dotted call, and under `if`, `&&` or
  `->` inside an expression,** as any call of a function of `bindings` is
  there.
- What to change: give the function in `bindings` another name if the module's
  is meant. No text of the package has this form.
- An argument of the update is no such name. A call of it calls what the
  update was given.
- Tested in `test/update_syntax.jl`.

### The arguments of a call are computed in Julia's order

- **Breaking: a call with a draw or a step in one argument computes the
  others in another order than in 0.1.95.** The build computed
  what stands after the `;` before the positional arguments, and nothing said
  so. Julia computes the arguments from left to right and those after a `;`
  last, and so does the build now. No sampler of the package draws other
  numbers: Julia's parser finds these forms in the repository only in the tests
  of this change. With `step!`, an update that writes `n`:
  - `update!(z, randn(rng); scale=randn(rng))`: the first draw went to `scale`,
    and is the positional argument's now. A run of 0.1.95 shows it: with
    `z.x = a + 10scale` in the update, `x` was the second draw plus 10 times
    the first, in the interpreter and in compiled Julia.
  - `update!(z, step!(a); scale=2n)` computed `2n` before the step, and does so
    after it now. `update!(z, 2n; scale=step!(a))` is the other way round.
  - In a call of a Julia function, `f(2n; k=step!(a))`,
    `f(m.inner.n; k=step!(a))`, `f.(z.n; k=step!(a))` and
    `f(x; by=n, k=step!(a))` read `n` after the step, and do so before it now.
  - `f(n, k=step!(a))`, `f(n, step!(a), k=1)` and
    `f(rng.counter, noise=randn(rng))`, with the keyword after a comma, gave `f`
    the value from before the step, and give it the one from after it now. In a
    call with a keyword, Julia reads a name that stands alone, or
    a field one dot deep, when it makes the call. With a `;`, as in
    `f(n; k=step!(a))`, 0.1.95 did so already.
  - `f!(z, u=randn(rng); v=randn(rng))`, called without both: the default of
    `v` drew first, and that of `u` does now. The same run shows it, for an
    update that is told the stream before `u`.
  - To keep the old numbers, write the old order out:
    `scale = randn(rng); update!(z, randn(rng); scale)`.
- **Breaking: the default of an argument before the `;` does not read the
  default of one after it.** In `f!(z, n=2k; k=3)`, called without both, the
  default of `n` took the 3. As in Julia, `k` is there what the name means
  outside the call. The other way round is repaired: in `f!(z, n=2; k=2n)` the
  default of `k` took `n` from outside.
  - Not repaired: where the call gives `k` and leaves `n` out, the default of
    `n` reads the `k` that was given. Julia reads the one from outside there
    too.
  - The defaults in the header of a state are declared in this order too. They
    are equations and draw nothing, so a number or an array is what it was. A
    default that names another one which is a named tuple or `nothing` has to
    come after it.
- **Not repaired: a name that stands alone is read after a step beside it, where
  Julia reads it before.** This holds in `update!(z, rng.counter, randn(rng))`,
  in `update!(z; before=rng.counter, noise=randn(rng))`, in a named tuple and in
  a `return` of several values. The draws are right.
- A call of a Julia function with a draw or a step in a positional argument and
  anything after a `;`, as in `f(randn(rng); scale=2)`, builds.
  - Not where a keyword also stands before the `;`, as in
    `f(k=randn(rng), randn(rng); scale=2)`. That call still stops with Julia's
    "invalid syntax" where the text is defined, with a draw or without one, in
    an update and in an equation of a state: ReactiveKernels 0.2.267, which
    this package pins, writes a call that has a keyword before the `;` and one
    after it with two parts after a `;`. The call of an update with both
    builds, because this package writes that call itself.
- A value that `constants` fixes can stand before a step in one expression, as
  in `bucket.rounds * step!(a)`.

### Adding code to a sampler: what a reading of 0.1.95 found

- **Fixed, and a result changes: the pieces of `:stan` give Stan's method.**
  `nuts_pieces(:stan, metric)` returned the texts of DynamicHMC's rule.
  What to look for, in three places: a
  builder that was given them as `pieces=` with `rule` left out;
  `warmuphmc_method`, which has no `rule`; and a rule type of another
  package whose method of `nuts_pieces` builds on them. The pieces now say
  which rule they are of, and a method takes its test of a turn from them.
  In the three places the method is Stan's, as it was with
  `nuts_pieces(StanRule(), metric)`. A draw changes only where a dot product
  is exactly zero.
- **Breaking: a `rule` of the package beside pieces of another rule is
  refused.** `reactive_nuts_method`, `nuts_segment_method` and
  `nuts_advance_method` refuse `pieces=nuts_pieces(DynamicHMCRule(), metric)`
  together with `rule=:stan` or with `rule=StanRule()`, in words
  that name the two rules, and so is `rule=:dynamichmc` beside the pieces of
  Stan's rule. What to write: leave `rule` out, and the method is of the
  rule of its pieces; or build the pieces with `nuts_pieces` on the rule
  that is meant. A rule type of another package names no rule of the
  package, so nothing of it is refused here: its method takes what its
  pieces say.
- **The refusal of pieces of BlackJAX's rule names the word that is
  missing.** The kernels of a method are those of the builder's `rule`, so
  pieces of BlackJAX's rule are given together with `rule=:blackjax`.
  Without it they were refused with the advice to build the pieces on
  DynamicHMC's rule. The refusal now adds "or give the builder
  `rule=:blackjax`, which is the rule of these pieces", and the docstring of
  `nuts_pieces` says when `rule` is given beside `pieces`.
- **`nuts_advance_state(position, max_depth; rule)` takes the rule types of
  the package.** It refused `rule=DynamicHMCRule()`, `StanRule()` and
  `BlackJAXRule()` as "unknown stopping rule", although the builders beside
  it take them. It now gives the tree of the type's Symbol. A rule type of
  another package is refused there in words that name the form for every
  method, `nuts_advance_state(method, position, max_depth)`, with the method
  that `nuts_advance_method` builds for the rule.
- **The type of an input that an extension adds is that of its example,
  whatever reads it.** A value given later for such an input is taken at the
  type of the example that the builder was given, and refused if it is of
  another kind. The type was looked up through the kernels of the method. A
  method now keeps the type of every entry's example itself, so an input
  that no kernel takes, as a flag that an observer reads as `if enabled`, is
  checked as every other: `true` or `false` is taken and a number is
  refused, by the Julia entries and by the emitted JAX entry. `MethodGraph`
  has a field for it, `entry_types`, and `MethodGraph(quantities; ...)` a
  keyword of that name; a call without the keyword is as it was.
- **The same extension given twice is refused as that.** An observer that
  a rule type brings and that is given again as `observers=`, one that is
  in `pieces=` and in `observers=`, and one that stands twice in
  `observers=` are refused in words that say that the observer is in the
  method twice and
  where the first one came from, and `merge` refuses to add to pieces an
  extension that they hold. **Breaking** for one call: an extension that
  assigns no field of its own, as a layer that calls `next`, met no refusal
  when it was given twice, and is refused now. Give the extension once.
- **`nuts_segment_method` refuses a rule state in words.** Its
  `step_size_rule` is a `PureKernel`, as `dual_averaging_rule(float_type)`
  is, and the keyword of the same name on `warmuphmc_method` takes a state.
  A state given to the segment was stopped by the type on the keyword, with
  Julia's error and the type of the state in it. The segment now refuses it
  in words that name `dual_averaging_rule` and say where a rule state is
  taken, and the manual says which builders take one.
- **The refusal of an observer's field by its size says the size it met and
  the sizes that a state follows.** A NUTS state reads an axis of a kept
  value by its number of entries at the example the method was built at: 5
  as the dimension, 7 as the depth, 128 as `2^depth`. A field with another
  number of entries on an axis was refused in words about "an array given
  in `inputs`". The
  refusal now names the number of entries and the three sizes, and the
  manual says exactly that in place of "by the position or the depth". The
  manual also names as a limit of this version what is taken without a
  word: a size that happens to be 5, 7 or 128 is taken for the dimension,
  the depth or `2^depth`.
- **Breaking: an array is refused unless the build knows its length.** In
  `rows = Vector{typeof(x)}(undef, levels)`, and with `2^levels`, the name
  `levels` has to be an integer, an input that the text does not assign, a
  field of such an input, or a copy of one of these. If the text gives the
  name a value at several places, each has to be the same one. Every other
  length is refused where the method is built, in words that show the
  declaration. What to look for: a length that the text computes or
  assigns, as `levels = max_depth + 1`, the index of a loop,
  `levels = ifelse(c, a, b)`, and `levels = max_depth`
  followed by `levels += 1`. This holds for the text of a state that a caller
  transitions
  as well as for an observer's. An example in `hints` does not make a name a
  length. Before, the array had as many entries as the example said, whatever
  number the run then computed. What to write: a state of one's own and a
  chain take the computed length as an input; a NUTS state follows the depth
  and `2^depth` alone.
- **The refusal of a name without a shape shows the equation.** It said
  `supply exemplars in hints=(name=value, ...)`, also from a builder that
  has no `hints`. It still begins with `cannot infer sampler layout for`
  and the names, and then shows an equation whose result the build has no
  shape for, as in `half = sorted_of(x)`. It names two ways out: in an
  update, an earlier line that starts the name from a value whose shape is
  known, as `half = zero(x)` does; or an example in `hints`, where the
  function that builds the method takes them.
- **Fixed: a kernel of the module with the name of a function of Base.** Its
  result was given the shape and the type that Base's function has. With
  `cld` a kernel of the module that divides, `cld(k, n)` counted as an
  integer. It now has those that the kernel's own equations give.
  **Breaking** where Base's shape happened to fit and the kernel's equations
  give none, as for a kernel `vec` whose text is `sort(x)`: the method
  is refused now with `cannot infer sampler layout for`. Start
  the result from a value of its shape on an earlier line of the update, as
  in `y = zero(x)` before `y = vec(x)`, or give an example of it in `hints`,
  where the function that builds the method takes them.
- **New: three more forms of an equation have a shape.** A method with one of
  them was refused with `cannot infer sampler layout for`, unless another
  equation or an example in `hints` gave the shape. The build asks for them
  only where a value would be left without one, so a method that was built
  before keeps its shapes. One read changes: an index `i` that is such a
  product, as in `x[i]`, is a vector of indices.
  - A vector times a matrix of one row, as in `zero(x * transpose(x))`.
    `x * x'` and a product of three factors with an array among them still
    have none: write `2 * (x * transpose(x))`.
  - Several numbers that a function of Julia returns together, as in
    `half, rest = divrem(k, 2)`. The function has to be pure: `divrem`,
    `minmax` and `sincos` are.
  - A kernel of the module with one result, as in `y = mine(x)`. An
    argument of the call may be an expression, as in `y = mine(2 .* x)`,
    and the call may stand inside one, as in `y = z .+ mine(2 .* x) ./ 2`.
    So a layer can hand `next` a value that takes several steps to compute,
    as in `nuts.turns(u, v, rho) = next(u, v, mine(rho))`. An argument
    given by keyword, and one that is splatted, is refused where the text
    is defined.
- **New: `outputs=` on `nuts_inputs`, `nuts_segment_inputs` and
  `nuts_advance_inputs`.** The three lists were for the method's own
  outputs, and no public function gave the entry for a resolve that also
  returns a field of an observer. `nuts_inputs(method; outputs)` is that
  entry, and so are the other two with the keyword:
  `resolve_method(method; valid=nuts_advance_inputs(method; outputs), outputs)`
  with `outputs = (nuts_advance_outputs(method)..., :visited)`. Without the
  keyword each list is what it was. The manual has a paragraph on this
  route, with what the caller of the leaf step carries from call to call.
- **`outputs=` is public on the six emitted entries of NUTS.**
  `jax_nuts_source`, `nuts_transition_kernel`, `nuts_cpp_source`,
  `nuts_cpp_header`, `nuts_segment_kernel` and `nuts_segment_cpp_source`
  (with `nuts_segment_cpp_header`) take `outputs`, which names what the
  result carries: the method's own outputs, or those and fields of its
  observers, as in `outputs=(nuts_outputs(method)..., :worst)`. The manual
  said so for `jax_nuts_source`; the docstrings now say it for each, with
  where an input that an extension added goes: a further argument behind
  the entry's own, a field `rk_<name>` of the C record, and
  `inputs=(; name=value)` among the prototypes, which the signatures of
  `reactive_nuts_prototypes`, `nuts_advance_prototypes` and
  `nuts_segment_prototypes` now show. No entry's behaviour changes.
- **The manual on `energy_error`, by rule.** It said `-Inf` "for a state
  that the target cannot evaluate". That is so under `:dynamichmc` and
  `:stan`, for every log density that is not finite. Under `:blackjax`, and
  so on `fixed_dense_method`, an observer gets `-Inf` where the difference
  of the energies is NaN and `+Inf` for a state whose log density is `+Inf`.
  The package computes what it computed.
- **Where a helper of an observer goes.** An observer defines routines
  under the names of points alone. A routine under another name was refused
  as "no point of this method", which are the words for a misspelt point.
  The refusal now adds that a helper is a routine of the module or an
  update of a state that the extension holds, and the manual says the same.
- **A rule type without its parentheses gets a word about them.**
  `rule=StanRule` is refused as before, by every builder with a `rule`, and
  the refusal now ends "a rule type is given as a value of it,
  `StanRule()`".

### The warm-ups' random draws as kernels: what a reading of 0.1.95 found

- **Breaking, and fixed: Python's state of a dense chain that draws from a
  stream has two keys.** `rkm_warmuphmc.warmuphmc_state` gave a chain of
  `fixed_dense_method` built with `warmuphmc_randomness(:stream)` its one
  `key` for both of the chain's keys. Sampling transition `t` then drew the
  random numbers of warm-up transition `t`, the same momentum, directions and
  choices, and nothing said so. The builder now takes `sampling_key`, as
  Julia's `fixed_dense_state` does, and refuses such a chain without it.
  Write

  ```python
  state = warmuphmc_state(module, spec, key=17, sampling_key=rkm_warmuphmc.stream_fold(17, 0), ...)
  ```

  - `rkm_warmuphmc.stream_fold(key, data)` is new: ReactiveKernels'
    `random_fold` in Python, so that `stream_fold(key, 0)` is the second key
    that Julia's `random_fold(key, 0)` is. No transition of the warm-up draws
    under it.
  - **What to make anew:** every draw of a dense chain in `:stream` whose
    state came from Python's builder since 0.1.95. Such a chain's warm-up is
    as it was. A state built in Julia was never wrong: `fixed_dense_state`
    requires both keys.
  - **What carried the fault:** nothing that the package exports or runs. No
    exporter of the package builds a dense method with `:stream`, and the fit
    runner and the bundles pass JAX keys, which such a method does not take.
    Only a state that a caller built by hand with Python's builder carried it.
  - A method whose chain has one key refuses `sampling_key`.
  - `test/warmup_draws.py` builds the dense chain through the builder and
    holds its two keys to those of Julia's state, `stream_fold` to
    `random_fold` at 18 keys and counters, and the refusal of a chain from
    one key.
- **Breaking, and fixed: a dense chain with JAX keys needs its second key
  too.** The default mode had the same fault, and is older: since 0.1.78
  `rkm_warmuphmc.warmuphmc_state` gave a dense chain without `sampling_key`
  its one JAX key for both of the chain's keys. Sampling transition `t` then
  drew under `jax.random.fold_in(key, t)`, which is the key of warm-up
  transition `t`: the same normal numbers for the momentum, the same
  directions and the same choices. The builder now refuses such a chain, in
  the words it has for a stream. Write

  ```python
  state = warmuphmc_state(module, spec, key=key, sampling_key=jax.random.fold_in(key, 0), ...)
  ```

  No transition of the warm-up draws under that key. A caller who writes the
  chain's `sampling_key` into the state afterwards now gives the builder one
  as well.
  - **What to make anew:** the draws of a dense chain in the default mode
    whose state came from Python's builder since 0.1.78, where nobody wrote
    another `sampling_key` into the state. Its warm-up is as it was. A state
    built in Julia was never wrong.
  - **What is not affected:** the fits of `rkm_fits`, which write the two
    keys of every chain into its state, and every chain of
    `warmuphmc_method`, which has one key. `ExportBundle.template` gives the
    builder a second key now; the runner overwrites both, so no fit draws
    other numbers.
- **Breaking, and fixed: Python's builder is given the target's value and
  gradient at the start of a dense chain.** The first transition of a chain
  of `fixed_dense_method` takes both from the state.
  `rkm_warmuphmc.warmuphmc_state` does not hold the target, left both at
  zero, and said nothing: a dense chain that the builder built from a start
  and two keys took its first step from a density of 0 and a gradient of
  zeros. In this version's test, before the repair, 52 of its 97 carried
  values differed after one round from those of the chain that Julia's
  `fixed_dense_state` starts with the same keys. The builder now takes
  `logdensity` and `gradient` and refuses a dense chain without them, with
  either kind of key. Write

  ```python
  logdensity, gradient = value_and_gradient(position, control)
  state = warmuphmc_state(module, spec, key=17, sampling_key=rkm_warmuphmc.stream_fold(17, 0),
      logdensity=logdensity, gradient=gradient, ...)
  ```

  where `value_and_gradient` is the function that the module was bound with.
  A caller who wrote both into the state afterwards now gives the builder
  both as well.
  - **What is not affected:** the fits of `rkm_fits`, whose runner writes
    the target's value and gradient at every chain's own start into its
    state. `ExportBundle.template` gives the builder zeros for both, which
    the runner overwrites. A chain of `warmuphmc_method` evaluates the target
    before its first transition, and the builder refuses the two for it.
  - `test/warmup_draws.py` gives the builder both for the dense chain, whose
    six rounds in JAX then agree with the interpreter's, and holds the
    refusals.
- **Fixed: Python takes a stream's key by its bits, as Julia does.**
  `rkm_warmuphmc.stream_key`, and with it `warmuphmc_state` and
  `stream_fold`, takes any integer by its low 64 bits: `2**64 - 1` is the
  key -1, as `typemax(UInt64)` is in `warmuphmc_state` and
  `fixed_dense_state`. One integer now gives one chain on both
  sides.
- **A key of the other kind is refused by name where the state is built.**
  `rkm_warmuphmc.warmuphmc_state` refuses a JAX key for a method that draws
  from a stream, and an integer for a method that reads a JAX key, in words
  that say what to pass. Julia refused
  both mixtures where the method is built and still does;
  `warmuphmc_state` and `fixed_dense_state` now also refuse a key of a
  stream's chain that is no integer.
- **Breaking, and fixed: a vector of draws written with `Float64` is 64-bit
  numbers again.** In 0.1.95 `rand(rng, Float64, length(x))` and
  `randn(rng, Float64, length(x))` with a `Float32` vector `x` gave `Float32`
  draws: the written type was accepted and dropped, and the vector's type
  decided. They give the 64-bit numbers of 0.1.94 again, for every `x`.
  - **What to make anew:** what a method of your own drew with 0.1.95 from a
    vector draw written with `Float64` as long as a `Float32` vector. No text
    of the package writes that form, so no sampler of the package and no
    stored program of it changes.
  - A draw without a written type is as it was.
  - The refusal of a draw that an update cannot use, such as `rand(rng, 3)`,
    lists the calls to write instead. It left these two out, and now takes its
    list from the calls that the package knows. A test compares it with the
    table of `docs/src/draws.md`.
- **A vector of draws is `Float32` where the vector is a `Float32` input of
  the method.** 0.1.95 said "as long as a `Float32` vector". The build chooses
  the draw's type where it builds the draw, and there it knows the type of an
  input and not yet that of a vector which the method computes.
  `docs/src/draws.md` now names the limit and says what to write: the length
  of an input of that length.
  - **Broken in this version: a vector of draws as long as a `Float32` vector
    that the method computes is `Float64`.** `test/random_draws.jl` draws as
    long as a computed vector, which no test did, and prints
    `(T = Float64, same = true)`: the numbers are the stream's, as 64-bit
    numbers. The test counts the form as broken.
- **The page's advice for a single uniform number was wrong.**
  `docs/src/draws.md` advised `oftype(x, randn(rng))` for a single draw in a
  `Float32` method. The same conversion of `rand(rng)` gives 1 once in 2^25
  draws, because every number from `1 - 2^-25` rounds to `1f0`. The page now
  says so: compare the 64-bit number, or take the number from a vector,
  `rand(rng, length(x))`, which is rounded toward zero. A test finds such a
  place in a stream and holds the vector's number there to the `Float32`
  below 1. No code changes.
- **A stream for each transition in a 32-bit JAX module.** The page advises
  `random_stream(seed, t, 0)` for a chain and says that a key beyond 32 bits
  enters a 32-bit JAX module as a typed JAX key. The key of such a stream is
  always beyond 32 bits, and no test passed one. The page now says how the
  typed key is made from the key's two words, and
  `test/random_draws_float32.py` gives the `hmc` module two such streams
  against compiled Julia. **Broken in this version:** the module does not
  take the key. The test prints "refused. ValueError: Cannot
  convert_element_type from key<fry> to int32" and counts the form as broken.
  The page says that a 32-bit module does not take such a key in this
  version, with JAX's words, and that the tests hold a stream whose key fits
  in 32 bits, given as a 32-bit integer.
- **The halo of a `Float32` chain compares a rounded number.** The page and
  the docstring of `warmuphmc_randomness` said that a `Float32` chain in
  Julia "compares the 64-bit uniform numbers". The choices of a leaf and of
  a doubling do. The halo's choice of a leaf compares the number rounded to
  the nearest `Float32`, and a 32-bit JAX module compares it cut to
  `Float32`, so the two can take another leaf for the halo, at most once in
  2^25 leaves. Both texts now say so. No code changes, and no draw.
- **Broken in this version: a `Float32` warm-up with a stream as a JAX
  module, from the state that Python's builder gives.** `test/warmup_draws.jl`
  writes the case, which no test has run before, and Python runs it from the
  builder's state with the keys that a round computes as 64-bit integers, as
  the builder gives them, and as typed JAX keys.
  - With the keys as integers JAX refuses the module: "TypeError: cond
    branches must have equal output types but they differ". One branch gives
    a typed key where the other gives an `int64`. The test counts the form as
    broken.
  - With the keys as typed JAX keys the module agrees with the interpreter.
    The test prints "0 of 145 carried values differ after 3 rounds; largest
    scaled deviation 2.7e-06".

  The case is not among those that must agree.
  `docs/src/samplers/warmup.md` says that the form does not run from the
  builder's state in this version, with JAX's words, that it agrees with
  typed JAX keys, and that the builder does not make them.

### `transition!` binds a function that it is handed

- **What a caller gets.** Hand the target over as it is:
  `transition!(workspace, destinations, oracle!; inputs=args)`. Julia compiles
  the transition once for a workspace's types, and for a new function only the
  call of that function. Up to 0.1.95 that took the handle of
  `bind_julia_oracle`, and a function handed over as itself had the whole
  transition compiled for it: 1.12 to 1.22 s for NUTS at 0.1.94.
- **A warm transition allocates nothing, whatever callable is handed over,**
  where its array arguments are of the prepared types. After a change of
  target it allocates once, where Julia holds the callable without a box: at
  most 16 bytes for a closure over one value and 32 for an immutable struct
  of two numbers. `test/julia.jl` holds the 0 of a warm call for a closure
  that captures an array and for an immutable callable struct, in both forms
  of the call, and the 16 and 32 as upper bounds.
- **The workspace keeps the function it was last handed alive,** with what
  that function captures, until it is handed another. A caller who alternates
  between targets keeps a handle of `bind_julia_oracle` for each; a handle is
  taken as it is, and a change of target then allocates nothing. Two tasks
  never share a workspace.
- **What a function meets that it did not, handed over as itself.** The
  values a caller gets are equal.
  - An array argument of another type than the prepared one, a view for one,
    reaches it as a dense copy, in storage that the workspace allocates at
    the first such call. Every such call copies. A function that keeps its
    argument, or compares it by identity, sees the copy.
  - Julia does not inline it into the transition: one call for each gradient
    is dispatched at run time, about 65 ns for each gradient of an
    8-coordinate Gaussian as measured for 0.1.7.
- **`specialize_julia_oracle(oracle!)`** (new, exported; the name may still
  change) gives the form of before: a handle that carries the function's
  type, for which Julia compiles the transition and can inline the target.
  The function is then called with the arrays the method has.
- **`prepare_julia(sampler; oracle! = f)` binds once, at preparation.** A
  prepared sampler is of one type for every target.
  `oracle! = specialize_julia_oracle(f)` gives the form of before.
- **The image of an installed package** holds the call a user now makes: the
  NUTS workload's first transition hands its function over as itself, and its
  second goes through a handle that the caller keeps.
  `examples/samplers/nuts.jl` hands its target over as it is.
- **Not covered: a sampler that has its target in the method**
  (`hamiltonian_monte_carlo(f; ...)`, `metropolis_hastings`, a NUTS method run
  without `gradient=`). Its workspace holds the function among its kernels, so
  its transition is compiled for each target as before.
- **Open, and not repaired here: what type a scalar has that a method makes in
  another type than its prototype's.** The Julia driver holds it to the
  prototype's type at the target's call alone and keeps it as made everywhere
  else; the C and C++ entries hold it everywhere; the JAX entry holds it
  within floats or within integers; the reference run keeps the value as
  written.

### A build for a new target: Riemannian HMC, and a state with its own methods

- **`riemannian_hmc` is built for a new target by the code Julia already
  has.** 0.1.95 did that for `hamiltonian_monte_carlo` and
  `metropolis_hastings` ("A build for a new target", below) and said that
  this builder still held the types of its functions. It takes its two
  functions, and `metric_only`, as values whose type Julia does not compile
  for (`@nospecialize`), and gathers its kernels as lists, where it joined
  named tuples by a `merge` that Julia compiled for the types of both sides.
  `metric_only` comes by keyword, so Julia still makes the method that sorts
  the keywords of a call for its type.
- **So is a state with its own methods,**
  `compile_state_transition(states, :method!, inputs; bindings)`. Its
  functions come by keyword, so Julia makes the public method for each new
  target. That method only makes a named tuple of the bindings and hands it
  on; the text that builds the method takes it as `@nospecialize`.
- **Nothing in what is built changes.** The named tuple of bindings that
  `riemannian_hmc` hands on has the names, the order and the types it had.
- **One wrong call ends in another error.** `compile_state_transition` of a
  state with methods still takes a dictionary of bindings. One whose keys
  are not names, `bindings=Dict("abs" => f)` for a state that reads `abs`,
  ended in `ArgumentError: missing state input abs` and ends in a
  `TypeError` on the key now: the keys are read before the inputs are
  checked. Every other error from this builder has `_state_transition` in
  its trace.
- **Tested** in `test/builder_new_target.jl`, a fourth part: Riemannian HMC
  for two pairs of functions, one with `metric_only`, and a state's method
  for a function given as a named tuple and for another given as a
  dictionary. No signature that Julia has made of `riemannian_hmc`, or of the
  functions that `riemannian_hmc` and `_state_transition` build with, holds
  one of their types, the method that sorts the keywords for `metric_only`
  apart. The public method of a state holds them, as said above.

### Compiled Julia: a method keeps the arrays of an input that it only reads

- **`prepare_julia` no longer copies an entry input that the method reads and
  never writes.** A quantity that copies such an input, reads a field of it or
  builds a record from it holds the caller's array during the call. Up to
  0.1.95 each of these stores copied the array into the workspace at every
  call, whatever its size. A caller who declared the variates of a NUTS
  segment as `data` had the
  saving already and keeps it.
- **The rule.** An input is lent where no instruction of the method writes it.
  An input that some instruction writes is copied into the workspace as
  before, and every result is written into its destination, so no result
  holds an array of an input. An input that is not declared `data` keeps the
  axes of its prototype: an array of other axes is refused at entry
  (`DimensionMismatch`), as before. Declared `data` is what it was.
- **Only a store whose value may be an input's array asks for one.** To keep
  the caller's array, a store asks at each call whether its value is one of
  the lent arrays. The driver writes that question only where the input, or a
  quantity that may hold its array, stands in what is stored: a record of the
  input, a field of that record, a copy, what a kernel returned that was given
  one, followed by name through the branches and loops of the method. Every
  other store does not ask and is the store of 0.1.95: it copies its value
  into the quantity's own storage, or, for a quantity that holds declared
  `data`, gives the data's own array. So for a store, not asking is always
  right, and the reading by name can only lose a saving: a kernel that
  returns the caller's array without an argument that holds it (a binding
  that has the array from elsewhere) has it copied. With a question at every
  store, a warm call of a NUTS transition asked 122 times and kept nothing.
- **A kernel that the package does not answer for is given such a quantity in
  the quantity's own storage, as before.** The model, a `BlackBoxKernel` or a
  `PureKernel` of the caller's and a `MappedKernel` may call a function that
  writes its argument, which nothing checks (the next point). Before the
  driver calls one of them, a quantity among its arguments that holds an
  input's array is copied into the quantity's own storage. That is the copy
  the store made up to 0.1.95, made now at the first such call and only where
  there is one. The saving is where the readers of the quantity are kernels
  of this package that were read in full: the randomness of a segment, and of
  one transition that replays supplied variates (`nuts_randomness(:injected)`
  and `(:injected_graph)`). A test calls each of them and compares every
  argument with its copy afterwards. None of the kernels that the step of
  `minibatch_svi_method` is composed of is among them, this package's own
  included: where the driver hands one of those such a quantity, the copy is
  made once, as up to 0.1.95.
- **What a function that writes its argument reaches.** A binding must write
  none of its arguments (`NativeBinding`: "Other inputs are read-only").
  Neither this package nor ReactiveKernels checks that: ReactiveKernels'
  `prepare`, `prepare_nonallocating` of a kernel and `interpret` hand a
  function that a kernel's text calls the array itself, where
  `prepare_nonallocating` of a procedure and `prepare_device` copy an input
  in. A function that breaks the rule writes the caller's array where its
  argument is an entry input itself, also under the name of a plain copy
  (`y = copy(x)`), which `prepare_julia` forwards to the input, or where it
  is an array of declared `data` under any name. It did so up to 0.1.95. One
  thing is new for such a function: another quantity of the method that
  holds the same input's array (a copy that is not forwarded, a field or a
  record of it) now shows what was written, where it held an earlier copy. A
  method whose bindings keep the rule computes what it computed.

### Dual averaging is written once, as three plain functions that a package can take

- **Added: `dual_averaging_restart`, `dual_averaging_update` and
  `dual_averaging_update_used`,** exported. They are dual averaging's
  arithmetic over the record of its state,
  `(; mu, m, hbar, log_step, log_step_bar)`: the state that starts at a step
  size, one update as DynamicHMC and WarmupHMC run it, and one as BlackJAX
  runs it. (The first differs from Stan's in its count alone: Stan's first
  update is iteration one, as the paper's.) The next transition takes
  `exp(state.log_step)`, and the step size to keep is
  `exp(state.log_step_bar)`.
- **The text is one file in plain Julia, `src/dual_averaging.jl`:** function
  definitions with their docstrings, which name `Base` and nothing else. It
  has no module, no `using` and no macro of this package. This package
  includes the file with `@traceable` on each definition (`_traceable_text`
  in `src/adaptation.jl`), so a kernel calls the functions and every form of
  a method is printed from them. A package that wants the rule without this
  package takes the file as it is.
- **Changed inside, and no number of a warm-up changes.** The updates
  `restart!`, `fit!` and `fit_used!` of the state `dual_averaging` call the
  functions and take the fields of what they return. The step-size rule of
  the NUTS segment and the start of its state call them too. Before, the
  arithmetic stood twice, in the state and in two functions of the segment,
  and a test held the two equal; `fit_used!` had no function. The state keeps
  every quantity it kept: its fields, its settings, `step`, `average` and
  `t`, the iteration as a float, which a method that holds the state as `da`
  has as `da_t`.
  `test/fixed_dense.jl` holds the functions and the state's updates against
  the arithmetic written out, bit for bit, in `Float32` and `Float64`.
- **Two things at the edges,** for a package that calls
  the functions where it called DynamicHMC's `adapt_stepsize`:
  - **The functions check nothing.** DynamicHMC's dual averaging refuses an
    acceptance rate above 1. A
    package that wants such a check keeps it at its call.
  - **With a `Float32` step size the functions stay in `Float32`.**

  For `Float64`, `test/warmuphmc_rules.jl` holds the step size of every
  transition of a warm-up to the one of WarmupHMC's own code within `1e-12`.
- **The state of the functions has no averaged step size before the first
  update:** `log_step_bar` is zero until one has run. `dual_averaging_state`
  and `dual_averaging_start` give the record that `warmuphmc_method` runs on,
  as before: dual averaging's fields, and beside them
  `averaged_step_size = step_size`, `adapting = true` and the settings.
- **Documented: what `warmuphmc_method` does with a `stepsize_adaptation_limit`
  of 0 or 1,** which is not changed and is a fault of this version. Neither
  adapts a step size, and the chain samples at a step size of 1: with 1 from
  its second transition on, with 0 from its first restart on. With 0 a chain
  that never restarts returns all its draws at the step size of the search,
  which is a start for adaptation and no calibrated step size. WarmupHMC did
  the same up to 0.3.60. From 0.3.61 it
  samples at these limits with a step size that passed the test of its
  search, and searches again after each restart. Give 2 or more to adapt. The
  docstring also says what few updates keep.
  `test/warmuphmc_inputs.jl` and `test/fixed_dense.jl` hold it.

### An update can write a named tuple in the argument of a call

- `scale = gap_of((; low=low, high=high), scale)` in an update builds, for a
  function of the module and for one given in `bindings`.
- `(; low, high) = widened(ends, by)` builds too where `widened` is a
  function of Julia that returns a named tuple of numbers. Up to 0.1.95 the
  build knew the shape of one number alone. Several numbers that a function
  returns together, plain or
  under names, now have a shape also where it takes a named tuple of numbers.
  As before, the function is not run for it and has to be pure.
- One number that a function makes of a named tuple still has no shape of its
  own. The build says so where the name is new, as in
  `gap = gap_of((; low, high), scale)`: an earlier line starts the name,
  `gap = zero(scale)`, or `hints=(; gap=0.0)` gives an example.
- `a, b = widened(ends, by)`, which takes such a result by position, is not
  built where `a` or `b` is a new name, as before. The build now says to take
  the numbers by name. Where both names have a shape already, the text is
  built as in 0.1.95.
- An equation of a state can have such an argument too,
  `width = gap_of((; low, high), scale)`. It needs such an example,
  `hints=(; width=0.0)`, unless a plain copy in the update, `scale = width`,
  gives it the shape of `scale`.
- **Refused in words,** where the kernel's definition is read:
  `ends = (; low, high)` as an equation of a state. Declare the fields, and
  write the named tuple where it is used.
- **Fixed: a named tuple without a `;` assigns nothing.**
  `gap_of((low=low, high=high), scale)` is read as
  `gap_of((; low=low, high=high), scale)`, which is the same in Julia,
  wherever it stands in a definition. Up to 0.1.95 the front end took `low`
  and `high` for names that the text assigns. A state counted them among its
  fields. An equation read them as quantities of the method too, so such a
  text was built only where the method has quantities of these names.

### More than eight results of a kernel under one name

- **Fixed: a method that keeps more than eight results of a kernel under one
  name and reads that name as one value is built again.** 0.1.93 to 0.1.95
  refused it ("keeps at most 8 results of a kernel under one name that is
  read as a whole"), where 0.1.92 built it. The converter to the method form
  has no number of its own any more past which it refuses. Tested with nine
  and with 24 results: `resolved_procedure` and `resolved_kernel` build the
  method and give its values, and the C++ that `cpp_source` prints for it is
  compiled and run. This takes back the entry of 0.1.93 "**Breaking:** more
  than eight results of a kernel under one name that is read as one value
  are refused".
- **Which texts this is for.** An update that keeps the results of a
  function of `bindings` with more than eight results under one name and
  reads them by position, `r = f(x)` and then `y = r[1] + r[2]`. Such a
  statement is one kernel that takes `r` as one value. Two such texts with
  nine
  results are tested, one call and the name assigned in both arms of a
  branch: `prepare_julia` and the method form give their values. The C++ of
  the first is compiled and run, that of the second, which has two results,
  is compiled.
- **Texts that it is not for.** `a1, a2, ..., a9 = f(x)` is one call with
  nine results and builds no tuple, which is tested from a text, its C++
  run. A function with one result that is a tuple, as `nuts_segment_kernel`
  is, gives a name that is one value of one result, and its text reads it by
  position as before.
- No stored program's text changes. The tuple of two to eight values is
  built by the kernels the package had; the kernel for more values is made
  where the first method of a session needs it.

### At a counted loop a quantity that every path reads first is computed before the loop and at the end of a round

- A counted loop can leave a quantity current on some ways into a round only:
  current on the way into the loop and stale after a round that wrote what it
  is computed from, or the other way round. Where every round reads the
  quantity before it writes, and what follows the loop in the same block reads
  it on every path, `resolve_method` now computes it before the loop and at
  the end of a round, at one place each, and the loop is one loop. The block
  is the arm of a branch, the body of a loop or the whole method, and the
  outputs count as read at the method's end. Up to 0.1.95 the first round
  stood apart from the later ones as a second copy of the round, and with
  `cache_mode=:auto` a method that no copy could schedule kept a run-time
  flag for the quantity.
- **Breaking: `resolved_kernel_sites` gives another list for such a method.**
  In 0.1.95 it named each black box of the round at two places, under
  `:first` and under `:body` of the loop's count. Where the loop is one loop
  now, it names one place, under `:repeat`. The quantity that moved is listed
  where it is computed now. A caller that finds a loop's rounds by the names
  of their regions looks for `:repeat` too, and one that compares a number of
  places takes the new number. `program_text` shows the same change. The
  package's own programs, with a target that is a Julia function:
  - A step of MCLMC built with `cached` has two, under `:first` and `:body`
    of its row.
  - A step of MCLMC built without `cached` has two: one outside every loop
    and one under `:repeat`.
  - The tuning of MCLMC has seven, as many as in 0.1.95: one outside every
    loop, and in each stage one under `:first` and one under `:body` of the
    row.
  - The NUTS segment without cached values has two under BlackJAX's rule: one
    outside every loop and one under `:repeat`. Under DynamicHMC's and Stan's
    rule it has four: two under `:first`, one under `:body` and one under
    `:empty`. The point on it below says why.
- On every path that returns, each kernel is called with the same arguments
  and as often as `run!` calls it: the computation at the end of a round is
  the one the method makes at the next read, which every path has. The
  equation of a black box moves like any other. On a path that ends in an
  error it can have been called where `run!` had not reached it: a count
  below zero is refused where the loop is reached, and a quantity that was
  not current on the way in has been computed before the loop by then.
- Scheduled as before:
  - a quantity computed from the loop's index, which the next round writes
    first;
  - a round that on some path writes what the quantity is computed from
    before it has read the quantity;
  - a round that on some path, before it has read the quantity, copies it, or
    a field with an equation that it is computed from, into another field with
    an equation: what the copy leaves depends on whether its source is
    current;
  - a loop that ends the arm of a branch where the read stands after the
    branch;
  - a method that the scheduler's pass that avoids copies cannot schedule.
    Only that pass computes a quantity before a loop and at the end of a
    round. Where it is refused, the method is scheduled with copies alone,
    and there the first round of such a loop stands apart.
- Three of the package's own programs have such a loop.
  - **The NUTS segment without cached values under BlackJAX's rule**
    (`nuts_segment_inputs(method; cached=false)`, and `nuts_segment_kernel`
    and the C++ source with `cached=false`, of a method built with
    `rule=:blackjax`). A transition reads the log density and the gradient
    before it writes the position, and the outputs read both after the loop.
    Both are computed once before the loop of transitions, and the
    transitions are one loop. That holds for a segment of no transitions
    too. The target is called once more than in the segment with cached
    values, and the outputs are the same.
  - **A step of MCLMC** (`mclmc_method`). The gradient that the next kick
    reads is computed after the drift before it, at the end of a round of the
    step's row of kicks and drifts. Built with `cached`, the step has the
    first round of its row set apart, for the log density, which is read
    after the row and in no round. Built without it, the row is one loop: the
    log density is read off the target's last result after the row.
  - **The tuning of MCLMC** (`mclmc_tuning_method`), whose three stages each
    hold a step with the first round of its row set apart. The target stands
    at seven places as in 0.1.95, one of them before the first stage, and is
    called as often.
- **The NUTS segment without cached values under DynamicHMC's and Stan's
  rule** has no such loop. DynamicHMC's rule is the one a segment has where
  `rule` is left out. Its first transition stands apart, and the target is
  called where that transition starts, in its tree, in the tree of the later
  transitions, and after a loop of no transition. Its transitions and its
  outputs read the log density and the gradient as they do under BlackJAX's
  rule. The first transition stands apart all the same, because the pass that
  avoids copies does not make this program: under these two rules the method
  is scheduled, its loop of transitions included, with copies alone.
- Unchanged are the NUTS segment with cached values, which is the default,
  every stored program of `generated/samplers/programs`, and the rounds of the
  two warm-ups (`fixed_dense_method` and `warmuphmc_method`). A round of a
  warm-up takes the log density and the gradient as values and has both
  current at its end on every path: a leaf computes them at its new position,
  and the start of a half and the end of a transition copy them together with
  the position. So the ways into a round do not differ in them, and nothing
  else that has an equation is read after that loop. The loops of the
  centring transport read no quantity with an equation.
- A program with `cache_mode=:auto` whose loop is now scheduled without a
  flag has an empty `cache_flags` where it named the quantity.
- `mclmc_tune!` reads the log density and the gradient before its first stage
  as before, and now to refuse a start that is not finite. The schedule no
  longer asks for the two reads: without them the scheduler computes both
  there.

### A rule type of another package: the refusal says what its pieces are built on

- **The words of a refusal change.** A NUTS builder that is given a `rule`
  and `pieces` of two families refuses, as in 0.1.95. There the refusal
  ended, for every rule, "so the two are of one rule: build the pieces with
  `nuts_pieces` on that rule, or on a rule type whose `nuts_family` it is",
  which names a function that is not public. For a rule type of another
  package it now ends "so the two are of one rule. A rule type of another
  package takes DynamicHMC's kernels in this version: build its pieces with
  `nuts_pieces` on `DynamicHMCRule()` or `StanRule()`". For the package's
  own three rules it says "so the two are of one rule: build the pieces with
  `nuts_pieces` on that rule", and a builder with a `rule` names a second way
  out after it ("Adding code to a sampler: what a reading of 0.1.95 found",
  above). What is refused here is what 0.1.95 refused; a caller that compares
  the text of this error meets other words.
- `docs/src/extending.md` and the docstring of `NUTSRule` say what the
  refusal says: a rule type of another package takes DynamicHMC's kernels,
  so its pieces are built on `DynamicHMCRule()` or on `StanRule()`, and
  pieces built on `BlackJAXRule()` are refused under it.
- Tested in `test/extensions.jl`: both endings, and that neither names
  `nuts_family`.

### A draw whose log ratio is `-Inf` has the weight zero also where the smoothed tail would reach it

- **Fixed: `psis_log_weights` gave a draw with the ratio `-Inf` a weight above
  zero** where fewer ratios were finite than the smoothed tail is long
  (`psis_tail_length(n)`, a fifth of the draws up to 225). The tail then held
  such draws, and the smoothing gave each of them a quantile of the fit. Of 30
  ratios with 5 finite, one draw with `-Inf` got a weight; of 100 with 16
  finite, four did. `importance_resampling_method` and `pathfinder_method`
  could so resample a draw outside the support of the target, which
  Pathfinder meets where fewer of its draws fall in the support than the tail
  is long.
- **Now a tail that holds a ratio of `-Inf` is not smoothed.** The weights are
  the finite ratios normalized, and the Pareto shape is `Inf`, as where the
  tail has fewer than 5 draws. A tail of finite ratios is smoothed as before,
  with the same numbers.
- **What changes for a caller:** for such a sample `pareto_shape` is `Inf`
  where it was a number, and no entry of `resampled` is a draw with the ratio
  `-Inf`.
- Tests: `test/pathfinder_method.jl`, "ratios that are no numbers, or that are
  all -Inf, have no weights".

### A generator given to a method that draws nothing is refused in words that say so

- `transition!(prepare_julia(lbfgs_method(; value_and_gradient, position)), generator)`
  and the same `run!` were refused with "supply random variates explicitly for
  this sampler", and the method has no variates. The refusal now says that
  the method was built without `init_radius`, so it draws no start and takes
  no generator, and that `init_radius` with `rng = random_stream(key)` builds
  one that does. It is an `ArgumentError` as before, and takes no key.
- Every other transition with no random inputs and no draw says "a Julia
  generator was given to a method that draws nothing; call it without one",
  and names `draws_from` for a method of `compile_state_transition` whose
  update draws from a stream.
- Test: `test/lbfgs_method.jl`, "the forms of the two methods, and a compiled
  iteration that allocates nothing".

### A JAX warm-up that is given a point near a maximum starts at the target's scale

- **Fixed: such a chain started far from the point, with a unit metric.** A
  `WarmupHMCBundle` with `init="pathfinder_from_start"`, or with a position
  given for each chain, runs Pathfinder from that point. Near a maximum the
  optimizer stops after one step, and the one Gaussian that BlackJAX has scored
  then is that of the point itself, with the unit covariance. The chain started
  at a draw from it: for a target with the scale 0.01, some 100 standard
  deviations away. `usable` was true for it.
- Such a point now counts as one that gives no fit, as a point with a gradient
  of exactly zero did: Pathfinder runs again from the point moved by 0.05 and
  then by 1 in each coordinate, times a standard normal number, and if neither
  gives a fit the chain starts at the point itself with a unit metric.
- Starts from uniform points, `init="pathfinder"` without a position, are
  unchanged. So are given points for which an iterate after the first has a
  finite score. A longer path without one counts as one without a fit too.
- Test: `test/warmuphmc_pathfinder.py`, `given_points_near_a_maximum`.

### Documents and tests of 0.1.95 corrected

- The README's and the 0.1.95 entry's "the handle allocates nothing" now says
  for which arguments, and the README's 65 ns says that it was measured for
  0.1.7.
- The three sentences of the 0.1.95 entry on `test/builder_new_target.jl` now
  say that the file holds what it holds on Julia 1.10. On a later Julia its
  sets, and the one of `test/image_invalidation.jl`, passed without a check;
  they are now marked skipped there.
- Two sentences of 0.1.95 are corrected in place, in "A copy of fields reads a
  field that has no equation" and in "`resolve_method` does not make the same
  schedule twice": which copy of a source is refused (one on a path that has
  not assigned the source and has no entry value for it, not every copy of a
  source left out of `valid`), and on which commits the counts of blocks were
  taken.
- The two stored bundles of the dense fixed-metric method under
  `test/generated/orchestration` were not written again for 0.1.95. They still
  made two halved products with the dense metric for the drift of a leapfrog
  step, where 0.1.95 makes one, so the Python fit checks of 0.1.95 ran on that
  method as it was written before the change. They are written again, and
  `test/orchestration_stored.jl` now compares them with what the package
  writes.
- The join of NUTS by DynamicHMC's and by Stan's rule names the result of its
  turn tests `turned`, where 0.1.94 named it `uturn` (commit `0f55b05`, which
  is in 0.1.95; its entry does not say so). Neither name is an input or an
  output of the stored leaf step `nuts_advance`: it is a value that the method
  computes on its way. Code meets the change only where it reads that value by
  its name.

## 0.1.95

### What changes for a text that built before

- **Fixed, and a text can meet the refusal: a call or a loop among the
  equations of a state.** Among the equations of a state nothing runs: each
  equation gives a name its value. A call that no name takes, such as
  `clear!(inner)`, and a `for` or `while` loop were built there and never
  ran, up to 0.1.94, with no word from the build. Both are refused now where
  the text is read, also inside a branch. Write the call or the loop inside
  an update of the state.
- **Fixed, and a text can meet the refusal: a write through a state that
  another state holds, to a field that the build knows.** The entry of
  0.1.94 says of it "One such write is still taken in this version". A free
  update that is given a state which another state holds assigned a field
  that an equation of the held state fixed, or a field that stands for a
  name of `constants` which the held state was given. The write was taken,
  and the updates of the held state kept the arm that the build had chosen,
  whatever was written. It is refused now where the method is built, as the
  same write to the state itself is: the held state is asked what the build
  knows of the field. The refusal names the field as its holder does, as in
  `inner.centering`. Two held states that were given the same quantity for
  each of their names cannot be told apart by the build, and the refusal
  names the first of the two. No text of the package or of its tests had
  the form.
  The other point that 0.1.94 leaves open is still open: a field that a
  table of `constants` fixes holds for every call, and a call that gives
  another value there is not refused.
- **Still open, as in 0.1.94: a read from outside of a field that an
  equation of a held state fixed.** This is the read beside the write above.
  Where the equation of a state that is held as `inner` fixed `centering`,
  as in `centering = isnothing(prior) ? nothing : prior.shift` where `prior`
  is `nothing`, the held state's own text has `nothing` for the name. Its
  holder, and a free update that is given the state, read `inner.centering`
  as the quantity `inner_centering`, and the held state is not asked.
  - **The held state's `nothing` does not decide the test.** With no value
    for that quantity, `isnothing(inner.centering)` is left for the run,
    which reads the quantity.
  - **Where nothing gives the quantity a value, the method is refused,** in
    words that name the quantity and not the cause: "cannot infer sampler
    layout for inner_centering; supply exemplars in hints=(name=value, ...)
    for opaque results or unresolved shapes".
  - **Where the call gives the quantity a number, the build decides the
    test by that number,** as false. With the number in `hints`, an arm
    that reads the field is refused again, "source inner_centering is read
    before it is assigned: it has no entry value, and a path to this read
    does not assign it. Give it an entry value in `valid`, or assign it on
    every path before the read", and an arm that does not read it is built.
    With the number as an input, the method is built. Where it is built,
    the holder takes the arm for a value and the updates of the held state
    take the arm for `nothing`, without a word.

  With `nothing` given there, the holder has `nothing` too. The repair comes
  after this version, with the rule that a name has one writer. No text of
  the package or of its tests has the form.
- **Not a change, and stated here for the first time: an equation of a state
  under a name that `constants` gives too.** The entry of 0.1.94 says what an
  update meets that assigns a name of `constants`. It does not say what an
  equation of a state meets. This is what 0.1.94 does, and this version does
  the same. The state is one that the method is built from. A state that
  another state holds is the third point below.
  - **A value of the run on its right: refused.** `fast = a > 0` among the
    equations of a state that is built with `constants=(; fast=true)` is
    refused where the method is built, in the words for an update: "`fast`
    takes a value of the run here, and `constants` gives it as true, fixed
    when the method is built: the build decides by that value, so no update
    assigns the name. Give the value of the run another name".
  - **A value that the build fixes on its right: built, and the equation
    holds.** `fast = nothing` is built, and so is `fast = other` where an
    equation of the state fixed `other`, or where `other` is a field of a
    table of `constants`. The build says nothing of `constants`. With a
    plain name of `constants` on its right, the equation is refused as
    above. Where the equation is built, the name is what it says from there
    on: in the equations after it, and in every update of the state and of
    the other states that the method is built from. With `fast = nothing`,
    `isnothing(fast)` is decided as true, and `if fast` is refused, since
    `nothing` is no `Bool`. The value that `constants` gives for the name
    decides only a branch of an equation that stands before this one.
  - **A state that another state holds has names of its own.** An equation
    for `fast` in the text of a state that is held as `inner` is that
    state's own `fast`, whose quantity is `inner_fast`. It is built with a
    value of the run on its right too, and `constants` is not asked. An
    equation of the holder does not reach the held state's text either: a
    `fast` that the held state neither takes nor assigns is there what
    `constants` gives.
  - 0.1.93 refused neither. It read the equation as any other, with a
    quantity for the name, and a branch on the name was decided by
    `constants`, so the name had two meanings in one text.

  No text of the package has either form. Its tests have them in the two
  texts that hold this point, `constant_named_by_run` and
  `constant_named_by_build` in `test/update_syntax.jl`.
- **Fixed: a field named through the receiver is what the name alone is.**
  `self.field` in a method of a state, and `t.field` in a free update that
  is given the state whole (`__self__`), name the state's own value of
  `field`, past the arguments of the update. Up to 0.1.94 they named a
  quantity by the bare spelling of the field. Two things follow.
  - In a state that another state holds, `self.seen += 1` read and wrote
    the holder's `seen`, or a quantity that nothing else read, where
    `seen += 1` wrote the held state's own. Both write the held state's own
    now.
  - `isnothing(self.mode)` was not decided where an equation of the state
    had fixed `mode`, as in `mode = isnothing(prior) ? nothing : prior.shift`
    where `prior` is `nothing`, though the build decides `isnothing(mode)`.
    It is decided now, and a record or a held state of that name is read
    through the receiver as by its name.

  No text of the package had either form, and none of its tests outside
  those of extensions.
- **Fixed: a state that another state holds is not refused a write for the
  spelling of a quantity.** A held state that fixed a name by its equation,
  `mode` say, and was given its holder's quantity `mode` as another of its
  inputs, was refused where its update assigned that input, in the words
  for a write to what the build fixed. What an equation fixed is now asked
  by the state's name, and no longer by the spelling of the quantity.

### The random draws of the warm-ups as kernels, `warmuphmc_randomness(:stream)`, and a stream with a `Float32` position in two steps

- `warmuphmc_randomness(:stream)` gives `warmuphmc_method` and
  `fixed_dense_method` their random draws as kernels of the package: the key
  of a transition, the momentum, the direction of each doubling, the choices
  of the tree and the halo's leaves are equations over ReactiveKernels'
  counter-based draws, each named by its transition, its purpose and its
  position under the chain's key. The dense warm-up's factor of its metric is
  then a kernel too. The target is the only function of the host that a round
  calls (`resolved_kernel_sites` lists it alone), so the round of
  `warmuphmc_method` builds as one kernel (`generated/sampler_forms.md`).
  Build the prototype with an `Int64` key,
  `warmuphmc_prototype(T, d; key=0)` or `fixed_dense_prototype(T, d; key=0)`,
  and give each chain its own key. A draw has one definition for the
  interpreter, compiled Julia and an emitted JAX module, so one key gives the
  same chain on each, up to the rounding of each target's arithmetic. The
  dense warm-up takes a second key for a chain's draws: give it
  `sampling_key = random_fold(key, 0)`, under which the warm-up never draws.
  The modes `:native` and `:replay` and their numbers are unchanged. The draws
  of `:stream` are other numbers.
- `warmuphmc_state_spec` names the keys of such a method `stream_key`, and
  `rkm_warmuphmc.warmuphmc_state` takes an integer `key` for them. The JAX
  state needs JAX's 64-bit mode.
- Limits of `:stream`, stated with their measurements in
  `docs/src/samplers/warmup.md`. Under `jax.vmap` a batch of
  `fixed_dense_method` factors every chain's metric at every evaluation, where
  a chain needs a new factor seven times in a fit with 1,000 warm-up
  transitions: with four chains on a CPU, 1.15 times the time of `:native` at
  dimension 20 and 3.9 times at 100; one chain alone takes about the time of
  `:native`. In compiled Julia a round of either warm-up takes the time of
  `:native`. Neither round is emitted as C++ source with ReactiveKernels
  0.2.267: it has no C++ translation of a minimum over one dimension of a
  matrix, which `warmuphmc_method` takes of each block of draws, nor of the
  identity matrix in `fixed_dense_method`'s factor, which 0.2.268 adds.
- `hamiltonian_monte_carlo` and `metropolis_hastings` take a stream,
  `rng = random_stream(key)`, with a `Float32` position. A vector of draws as
  long as a `Float32` vector is `Float32`: `randn(rng, length(x))` gives the
  64-bit normal numbers rounded, and `rand(rng, length(x))` the 64-bit uniform
  numbers rounded toward zero. A single draw stays a 64-bit number. An emitted
  JAX module of such a step runs without JAX's 64-bit mode and agrees with
  compiled Julia to `Float32` rounding. `Float64` steps are unchanged.
- A step of `hamiltonian_monte_carlo` with a stream and a matrix as inverse
  mass allocates nothing in compiled Julia.

### The Julia driver writes the `length` of an array and an entry at a place written as an integer

- The Julia driver of a prepared method writes two more texts as their author
  wrote them: the `length` of an array, and an entry of an array at a place
  written as an integer (`verdict[1]`). A kernel that has one of them was
  handed to ReactiveKernels whole. In a round of the warm-up these were the
  rise of the log density and the test of the quorum's verdict. An entry at
  a place that is a value of the run (`x[i]`) is handed on as before.

### A copy of fields reads a field that has no equation

- `resolve_method` refuses a method that copies a source without a value into
  a field that has an equation, by the name of the source and in the words of
  any other such read (`source x is read before it is assigned`). Before, the
  scheduler left the field out of the copy, and the program computed the
  destination from its equation where the method copies a value. Since 0.1.94
  a caller no longer lists a method's scratch, so a source forgotten in `valid`
  could pass that way unseen.
- A record copy in the text of an update asks for a field before it copies it
  where the field's equation is not its destination's, a field without an
  equation among them, so such a copy was refused already. A `CopyFields`
  built by hand, which is not exported, was not. A method that copies a source
  into a field with an equation, on a path where the source has neither an
  entry value in `valid` nor an assignment before the copy, resolved before
  and is refused now. With an entry value for the source, or where every path
  to the copy assigns it, the method copies as before.

### `resolve_method` does not make the same schedule twice

- The scheduler first schedules a method with the rules that avoid copies, and
  where that pass is refused it schedules with copies alone, as 0.1.91 does.
  A first pass that had answered no read without a copy when it was refused
  had made, step for step, the first schedule of the second pass. The second
  pass now goes on from the read that ended the first: it marks the field
  there and schedules once more, or is refused at once. Before, it made that
  schedule again. The program and the refusal are the ones of before; what
  changes is the time `resolve_method` takes.
- A first pass that had avoided a copy before it was refused is followed by a
  second pass from the start, as before.
- Counted in the blocks that one resolve schedules, on `0ff361e`, the stack of
  0.1.94, and on `73be690`, which adds this change and the one of the entry
  above: the Riemannian sampler of `examples/samplers/riemannian.jl` takes
  6394 where it took 6604. NUTS takes what it took, 52 under BlackJAX's rule
  and 778 under DynamicHMC's: under DynamicHMC's rule its first pass has
  avoided a copy when it is refused. These are not the counts of 0.1.95: the
  texts of NUTS changed after `73be690`. On the commit of 0.1.95 the timing
  job of the version counted 6394 for the Riemannian sampler, and 55 and 1145
  for NUTS; on 0.1.94 it counted 6604, 52 and 778.

### A build for a new target

- **A sampler for a new target function is built by the code Julia already
  has.** Every target function is a type of its own.
  `hamiltonian_monte_carlo` and `metropolis_hastings` held that type in the
  signatures of the functions that build the method, and Julia compiled those
  again for each new target. The builders now take the target, and the
  bindings made of it, as values whose type Julia does not compile for
  (`@nospecialize`, the rule at the head of `src/bindings.jl`).
  - **Measured** in one job on one CPU under Julia 1.10, this change against
    the commit it stands on, the least and the median of 15 builds in one
    process of each.
    The HMC example for a new target: 33 and 44 ms, where it took 496 and
    566 ms. The Metropolis example: 32 and 36 ms, where it took 515 and
    547 ms. A further build for the same target: HMC 10 and 13 ms, where it
    took 11 and 13 ms; Metropolis 7.4 and 8.4 ms, where it took 6.5 and
    7.5 ms, a difference one process of each cannot tell from the host's.
    At 0.1.93 an earlier job had measured 0.39 to 0.45 s for a new target
    and 10 to 13 ms for the same one.
  - About 25 ms of what is left for a new target is compilation. The compile
    trace names, for each new target, the target function for its first call
    and four constructors that hold its type: `NativeBinding`,
    `BlackBoxKernel`, `Quantity` and `ResolvedCall`. A trace can miss what
    Julia infers into a caller, so this is what was measured, not a full
    list.
  - A `proposal` or an `in_support` given to `metropolis_hastings` is a
    keyword, and Julia compiles the method that sorts a call's keywords for
    their types. That one method is still made for a new proposal.
  - `riemannian_hmc` and `compile_state_transition` still hold the types of
    the functions they are given in their own signatures. The builders that
    `compile_state_transition` calls for a phase point and an update are the
    ones above, and `riemannian_hmc` calls them too: the build of the
    Riemannian example for a new target took 0.40 and 0.48 s, where it took
    0.97 and 1.15 s (one build in each of two processes, not the least of
    15 as above).
  - `test/builder_new_target.jl` holds it on Julia 1.10: after builds for
    targets of its own, no signature Julia has made of the six builders holds
    a target's type. On a later Julia the set is skipped and holds nothing.
- **What `bindings` takes is as before.** `compile_state_transition` with a
  phase point and an update takes a named tuple, and whatever else gives names
  and functions by `pairs`: a `Dict` with `Symbol` keys built before, though
  nothing said so, and it still does. `kernel_method(ctx, update; bindings)`
  takes a named tuple, as it always did: another value was refused where the
  build's scope was made, and is now refused at the call.

### One compiled copy of a builder for every kernel of a method

- **The builders take a kernel, a routine and a tuple of names without its
  type, in the places a compile trace named.** A method has a kernel for nearly
  every equation and a routine for every update, and each is of a type of its
  own. Where a builder function held such a type in its signature or in a
  closure, Julia compiled it once for each. A trace of a first NUTS build at
  0.1.94 counted 687 methods compiled in `reactive_nuts_method`,
  `reactive_nuts_prototypes` and `resolve_method`, of 212 functions. These
  places made 136 of them, and 82 of the 250 that the other stopping rule then
  compiled for the same target. The traced process had no NUTS workload in its
  image, as a git checkout has none: the counts are a checkout's, not those of
  an installed package, whose image has compiled these builders when it was
  built (0.1.93). The places:
  - The scheduler asked each pure kernel whether an output is a literal `true`
    or `false` in a function compiled for that kernel, with a closure over its
    specification.
  - Where a routine is inlined, two closures held the routine and a third
    asked which arguments a caller can omit. `getproperty` was compiled for
    each routine.
  - `Quantity`, `ResolvedCall` and the sets of names that a call reads and
    writes were constructed by code compiled for each kernel and each count
    of names.
  - Four walks over a record went through `any`, `foreach` or `filter` with a
    closure over the record.
- **Its seconds are not measured yet, and they are not a session's with an
  installed package.** A trace counts methods and has no seconds for one. What
  the 136 methods take is taken from a first NUTS build where the image holds
  no workload (a checkout, and so the test suite), from the build of the image
  that holds it, and from the first build of a method a user writes, whose
  kernels and routines no workload holds. With the workload in the image, a
  session's first NUTS build is not expected to change:
  `test/precompile_consumer/runtests.jl` counted, when it was written, 18
  lines of a compile trace that name this package in a first NUTS build with
  the workload, and 1022 with a checkout's image. Of the 687 methods, 345
  remain a function compiled again for another type, most of them functions
  of Base for a tuple or a record of one count of names. All but one of the
  345 hold only types of the packages and of Base and none of the target. No
  process with the workload in its image has been traced by this count yet,
  so which of them that image holds is not shown.
- **Nothing a builder returns changes.** Each place computes what it computed:
  with `getfield`, with a loop, or in a function that takes the value as
  `@nospecialize`.
- `test/builder_new_target.jl` holds it on Julia 1.10: after a NUTS build
  under each stopping rule, no signature Julia has made of the functions named
  there holds the type of one kernel, of one routine, or of names of one
  count. On a later Julia the set is skipped and holds nothing.

### A NUTS method for a new target

- **`reactive_nuts_method` builds for a new target function by the code Julia
  already has, in the places a compile trace named.** The target comes by
  keyword, so Julia still makes two methods for each target: the one that
  sorts the keywords and the one that holds the function's text. That text is
  now one call. What it calls takes the target, and the bindings made of it,
  as values whose type Julia does not compile for (`@nospecialize`, the rule
  at the head of `src/bindings.jl`), as the samplers of the entry on a build
  for a new target do.
  - A trace of a NUTS build for a new target at 0.1.94 named six methods in
    `reactive_nuts_method`. Four are no longer made for the target: the method
    that sorts the keywords of `kernel_method`, which took the bindings by
    keyword; a `merge` that put the target among the bindings; the
    constructor of the scope a method is built in; and the constructor of
    `Quantity`, by the entry above. The two lines that stay are the named
    tuple of the caller's keywords and the method that sorts them. The method
    that holds the function's text, the second of the two above, has no line
    of its own in a trace: the method that sorts calls it, and Julia compiles
    it with that one.
  - **Its seconds are not measured yet.** Under that trace the build for a new
    target took 0.25 s, where a further build for the same target took 0.05 s
    (one build of each, beside another job on the host).
  - `nuts_segment_method` and `nuts_advance_method` take their target
    through a builder of their own (`_replay_method`), which is as it was.
- **The method that is built is the same.** The bindings have the names, the
  order and the values they had, also where `randomness` names one of them.
  `kernel_method` with pieces takes what it took and hands it on.
- `test/builder_new_target.jl` holds it on Julia 1.10: after NUTS builds for
  two targets of its own, no signature Julia has made of the five builders
  named there holds a target's type. On a later Julia the set is skipped and
  holds nothing.

### The image holds the NUTS transition of the shipped example

- **The image of an installed package holds the transition that a bound
  target runs.** `bind_julia_oracle(workspace, oracle!)` (0.1.7) gives a handle
  of one type for every target. `transition!` handed the handle is compiled
  once for a workspace's types, and for a new target Julia compiles only the
  call of the target itself. The NUTS workload (0.1.93) handed its transition
  a function of this package in the target's place, so the image held a
  transition compiled for that function's type, which no call of a user's can
  have. The workload now hands it the handle, under both stopping rules.
- **To get it, bind the target:**
  `bound = bind_julia_oracle(workspace, oracle!)`, then
  `transition!(workspace, destinations, bound; inputs=args)`.
  `examples/samplers/nuts.jl` and the README's first use of a workspace are
  now written so. `transition!` handed `oracle!` itself computes the same and
  is compiled for each new function, as before: 1.12 to 1.22 s for NUTS at
  0.1.94 (one job on one CPU: the first transition of the NUTS example as
  0.1.94 ships it, which hands the function, in its second pass, where the
  target is a function Julia has not seen; four processes of two commits of
  that version).
- **The image holds it for the call of `examples/samplers/nuts.jl`.** An
  image serves a call of exactly its types, and the list of outputs and the
  control's type are among a transition's. The workload had a `Float64`
  control and five outputs, which no document and no dependant has; the
  example has no control (`control=()`) and every output of
  `nuts_outputs(method)`. The workload now makes the example's call,
  statement for statement: a `Vector{Float64}` position, a `UInt64` key, no
  control, the diagonal metric, `gradient=:eval`, every output, either
  stopping rule. The number of coordinates and `max_depth` are values of a
  workspace and not types, so the image's transition serves any. A workspace
  of other types has its transition compiled at the first call, once for
  every bound target.
- **A first build with a `Float64` control and the five outputs** (as
  `benchmark/nuts/startup_native.jl` makes it) no longer has the workload's
  own shape. What Julia compiles for it beyond 0.1.94 is not measured.
- **What the handle costs was measured for 0.1.7**
  (`benchmark/precompile/heldout/README.md`, an image a downstream package had
  trained). The handle holds the target as `Any`, so each call of the target
  is dispatched at run time: about 65 ns for each gradient of an 8-coordinate
  Gaussian (2,046 against 2,363 thousand gradients a second), and nothing
  that showed beside the host's spread for a 56-coordinate panel model
  differentiated by Enzyme (51.2 against 49.5). The handle allocates nothing
  for arguments of the prepared array types: both forms allocated the same,
  none for the Gaussian. An array of another type, a view for one, is copied
  on each call of a bound target, and the target is handed the copy. There the binding and
  a first transition for a new target took 7.6 ms together, and a first
  transition handed the function 703 ms.
- **Its seconds with this package's own image are not measured yet.** The
  same benchmark saw the transition compiled again where a model's packages
  were loaded after the image had been built, so a session that loads other
  packages can still compile it once.
- **A prepared sampler is as it was.** `prepare_julia(sampler; oracle! = f)`
  keeps the type of `f` in the prepared sampler's type, and its transition is
  compiled for each new `f`.
- `test/precompile_consumer/runtests.jl` holds it, in fresh processes with the
  workload in the image: the shipped example, run as it stands, compiles no
  `transition!`; a workspace of 50 coordinates and a depth of 10 under the
  other stopping rule compiles none for a bound target, and one where it is
  handed the function itself. The file builds the image with the workload and
  runs in no hosted job (`[local]` in `test/groups.toml`).

### L-BFGS, a finite start, Pathfinder and importance resampling as methods

Four methods, each one text of this package's `@kernel` and a
`SamplerTransition` like the samplers. The model is the keyword
`value_and_gradient`, as for `reactive_nuts_method`, and it is called as
`hamiltonian_monte_carlo` calls it, `value_and_gradient(position, control)`.
None builds a matrix of the size of the model squared, and none asks the
model for more than its value and gradient.

- `lbfgs_method(; value_and_gradient, position, ...)` finds the maximum of a
  log density: the two-loop recursion over `history_length` stored pairs, a
  diagonal or a scalar first inverse Hessian (`first_inverse_hessian`), and a
  step length that meets the sufficient-increase and the curvature condition
  by doubling and bisection. A search starts at the quasi-Newton step itself;
  before the first pair it starts at the step that moves the position by the
  distance `first_step`. It returns `position`, `logdensity`, `gradient`,
  `direction`, `converged`, `iterations` and `evaluations`.
- `finite_start_method(; value_and_gradient, position, rng, init_radius = 2,
  max_tries = 100)` draws a start uniformly from `[-init_radius, init_radius]`
  in every coordinate, again until value and gradient are finite. The two
  methods with a path take the same start with `init_radius` and `rng`.
- `pathfinder_method(; value_and_gradient, position, rng, n_draws = 100,
  n_draws_elbo = 5, ...)` is one path of Pathfinder (Zhang, Carpenter, Gelman
  and Vehtari 2022): a Gaussian at every iterate of the L-BFGS path, its ELBO
  from `n_draws_elbo` draws, and `n_draws` draws from the Gaussian of the best
  iterate with their log ratios, smoothed weights and resampled columns. The
  covariance is held as a diagonal and one rank-one factor per stored pair.
  By default the path takes the scalar first inverse Hessian and the Gaussians
  the diagonal one, as in the paper; `scalar_path = false` gives the path the
  Gaussians', and `first_inverse_hessian = :scalar` gives both the scalar.
- `importance_resampling_method(; log_ratios, rng)` returns the weights of
  `psis_log_weights`, their Pareto shape, `kish_effective_size`, and the draws
  that systematic resampling with one uniform number takes.

The Pareto smoothing runs twice in a call of `pathfinder_method` and of
`importance_resampling_method`, once for the weights and once for their
Pareto shape, and each time gives what one run gives: ReactiveKernels 0.2.267
prepares no kernel for compiled Julia that takes two results from one call,
so each of the two comes from a function of its own.

A count is spelled as the package spells it, `n_draws` and `n_draws_elbo`
(the bundle's Pathfinder start writes `ndraws_elbo`); `history_length` and
`init_radius` are the bundle's names. A keyword that is an input of a call has
the input's name. The draws of a method come from a stream,
`rng = random_stream(key)`, and need a `Float64` position; a call takes its
stream by that keyword or one key from a Julia generator,
`transition!(prepared, generator)`. `lbfgs_method` without a drawn start also
takes `Float32`.

`test/lbfgs_method.jl` and `test/pathfinder_method.jl` (group `optimization`
of `test/groups.toml`) hold properties and closed forms, and no agreement with
another implementation: what one pair of a spherical Gaussian gives; where
doubling and bisection stop, with the number of calls; what the end of a path
promises; a Gaussian that is the target, with its ELBO the log of the
integral; the integral, the mean and the covariance from the ratios of the
draws; what systematic resampling takes; a uniform start. Each holds on the
interpreter and as compiled Julia. The files also hold that a compiled call
on a target written as a kernel allocates nothing; that the static schedule,
the JAX front end and the C++ front end take each method as it is written;
and, where `RK_JAX_PYTHON` names a Python with JAX, that the JAX modules of
`lbfgs_method` and `pathfinder_method` return for one call what Julia
returns. No test compiles the C++ source.

### An entry among the methods of several states

`compile_state_transition((state, more...), :method!, inputs; ...)` takes a
tuple of states with their own methods in place of the one. The states are one
scope: a name is the same field in each, a bank that one declares is the
other's too, and a method of one calls a method of another by its name where
the name ends in `!`. A text that several methods use is then written once, as
a state of its own, and each method gives it with the state that holds its
entry. A function without `!` that a state's text defines is a name of that
text alone: a function that several states share is a function of their
module, marked `@traceable` for JAX and C++. Every state needs its inputs, and
two methods of one name are refused. The call with one state is unchanged.
`test/states_together.jl` holds it on the interpreter and as compiled Julia.

### NUTS: a guard that only saves work, kept velocities, and input lists that name what is read at entry

- `if only_saves_work(condition) ... end` in a method of a state is the
  author's word that the statements change no result where the condition is
  false. Compiled Julia tests the condition and skips them. Emitted JAX runs
  them always and has no branch for the guard; so do the kernels for C, C++
  and WebAssembly, which ReactiveKernels prints from one text. The scheduled
  program marks the branch (`program_text`, `method_text`), and
  `check_program` holds that nothing but that `if` reads its condition
  (fault `guard_read`). `check_only_saves_work(program, entry values...)`
  runs a program both ways in the interpreter and returns the outputs that
  are not the same bits and how often a guard was false. The form is fixed:
  no `else`, no `return`, `break` or `continue` under it, no reader of the
  `if`'s value, no routine of that name, and no other use of the name in a
  method; each refusal names the form and the check. Results that agree only
  to rounding are not this construct, and the statements must be able to run
  where the condition is false.
  - Guarded statements that call a kernel no target sees into (a
    `BlackBoxKernel`, as a rule the model), or that write what its value
    depends on, are not run always: they would cost a call of that kernel at
    every pass. Every target tests such a guard as an ordinary `if`, and the
    printed program says so on the line of the branch.
  - ReactiveKernels is to have the same mark, under the same name, for the
    text of a kernel. This package defines `only_saves_work` only where the
    loaded ReactiveKernels has none, and exports that package's binding where
    it has one, so that both can be loaded with `using`. A method's text is
    read by name, with or without a module before it.
- A join of NUTS by DynamicHMC's and by Stan's rule makes its two further
  turn tests under `only_saves_work(height > 0)`. For two single states they
  repeat the first test on the same numbers. Every value is unchanged. In
  compiled Julia a transition takes 0.92 to 0.97 of the time with a diagonal
  or a dense metric at 20 and 100 dimensions (4,000 windows of 30 calls, both
  texts in turn in one process, one BLAS thread; in every case the ratios
  from the 10th to the 90th percentile lie below 1). The gain is in the
  tree's own work, so it is smaller beside a model that costs more. The JAX
  module differs from the one before only in
  the names of temporaries: its lowered program is the same text. The
  shipped builders that take this text (`reactive_nuts_method`, the segment,
  the one-step form and the warm-up) have their guards checked in
  `test/claims_samplers.jl`, and a sampler that gains a guard fails there
  until it is listed. Among the sources of these methods, three scratch
  names are gone (`#join_…_value_3`) and two have another number
  (`#turns_…_result`): a list that named every source had 194 names where
  there were 197 for a diagonal metric. That 194 is in the first column of
  the table of the lists of inputs, below; the lists name what a program
  reads at entry now, and no scratch name. The fields of a one-step tree, the
  outputs and the names a warm-up carries are unchanged. State made with the
  package's builders, and `bind_nuts`, need no change; code that lists a
  method's inputs by hand has to take them from `nuts_inputs` or from the
  module's `INPUTS`.
- NUTS by DynamicHMC's and by Stan's rule keeps the velocities at the two ends
  of a run that waits when the metric is dense. A join then makes no product
  with the metric, where it made up to four. The draws, the counts and every
  reported value are those of 0.1.91. On a target that costs almost nothing
  a transition in compiled Julia takes 0.83 times as long at 20 dimensions
  and 0.70 times at 100 (4,000 windows of 30 calls, both texts in turn in one
  process, one BLAS thread), and a call of the JAX module for 512 chains on a
  GPU takes 0.88 times as long at 20 dimensions and 0.42 times at 100. A
  chain carries two more vectors for every height of the tree. The text of
  `nuts` holds both forms of a waiting run in four small functions, and a
  function of the metric chooses one when a method is built
  (`_nuts_keeps_velocities`, one method per metric that keeps them).
  BlackJAX's rule is unchanged.
  - With a diagonal or a low-rank metric a waiting run keeps its momenta
    only, as in 0.1.91. A velocity of a diagonal metric is one multiplication
    per coordinate, and keeping it made a call on a GPU slower.
  - A low-rank metric was measured both ways. With kept velocities a
    transition in compiled Julia took 0.65 to 0.68 times as long at 20
    dimensions and 0.63 to 0.64 times at 100 (rank 2 and 8, 300 windows, both
    forms in turn). A call for 512 chains took 1.00 and 1.12 times as long
    in JAX on a CPU, and on a GPU 1.5 to 1.7 times as long in the segment and
    1.4 to 1.6 times in the one-step form at 100 dimensions (rank 2 and 8).
    The tree of the one-step form is a state that its callers keep and save,
    so its fields cannot differ by target: the one-step form keeps momenta
    only, and so does the segment unless its caller asks.
  - `nuts_segment_method(; metric=:lowrank, keep_velocities=true)` is new: the
    segment whose waiting runs keep their velocities, for a caller that runs
    it as compiled Julia. The tree of a segment lives inside one call, so
    nothing a caller keeps differs: the entry, the outputs and the state to
    continue from are the same in both forms, and the results agree to
    rounding. The method has eight arrays more (the velocities
    at the two ends of the runs `path`, `pending`, `half` and `waiting`),
    which `nuts_segment_prototypes` makes. The default is the program as it was.
    The keyword is refused with a diagonal metric and under BlackJAX's rule,
    each with the reason.
  **Breaking:** under `rule=:dynamichmc` and `rule=:stan` a dense method of
  `reactive_nuts_method` has two new quantities among its inputs:
  `pending_v_first` and `pending_v_last`, the velocities at the two ends of
  the runs that wait, arrays that the method fills one height at a time. So
  has `INPUTS` of its JAX module. The velocities at the two ends of the runs
  `path`, `half` and `waiting` are workspace that the method writes before
  it reads it. No call lists them, and `reactive_nuts_prototypes` makes
  them. The outputs are unchanged. State made with the package's builders,
  and `bind_nuts`, need no change. The tree of the one-step form has the
  fields of 0.1.91 under both of its metrics.
- `nuts_advance_state(method, position, max_depth)` is new: the first tree of
  a method from `nuts_advance_method`, with its layout read off the method, so
  that the two cannot disagree. `nuts_advance_state(position, max_depth;
  rule=:dynamichmc, metric=:diagonal)` also takes the metric of the kernel or
  method now. The tree has the same fields under both metrics, so the call of
  0.1.91 gives the tree it gave. The kernel of `nuts_advance_kernel` refuses
  a tree of another rule by the type of its argument `tree`, with a
  `MethodError`.
- NUTS by BlackJAX's rule with a dense metric makes one product with the
  metric for the drift of a leapfrog step, where it made two: BlackJAX
  differentiates `dot(M⁻¹ p, p) / 2` in both occurrences of `p` and sums two
  halved products, which for a symmetric `M⁻¹` is the velocity `M⁻¹ p`. This
  affects `reactive_nuts_method(; rule=:blackjax, metric=:dense)` and the
  dense warm-up of `fixed_dense_method`. The counts and flags are unchanged.
  The floats agree with BlackJAX's to rounding, no longer by construction in
  every bit: in compiled Julia they moved by at most 1.2e-15 of the larger of
  1 and their size in one transition at 20 and at 100 dimensions, and in JAX
  on the CPU the oracle's 72 dense transitions (36 in each precision) still
  equal BlackJAX's in every bit. `test/blackjax_oracle.py` compares a dense metric
  with exact counts and flags and floats within 1e-3 (single precision) and
  1e-9 (double precision) of the larger of 1 and the value; a diagonal metric
  stays bit for bit. In compiled Julia on a target that costs almost nothing
  a transition takes 0.83 times as long at 20 dimensions and 0.87 times at
  100 (one process, the two forms timed in turn). Two benchmarks compare
  versions value for value and will report these cases as different from an
  earlier version's, in the last digits: the lines of `benchmark/nuts/bits.jl`
  for BlackJAX's rule with a dense metric, and the cases `dense`, `dense_d5`
  and `dense_d2_f32` of `benchmark/warmup_replay`, whose `compare.py` needs
  both outputs frozen with this version or later.
- **Breaking:** `nuts_inputs`, `nuts_advance_inputs` and `nuts_segment_inputs`
  list what a program reads at entry, where they listed every source of the
  method. Every other source is workspace that the method writes before it
  reads it. It has no entry value, and no call lists it: `resolve_method`
  works it out (0.1.94, the section on a method's scratch). The draws and every
  result are unchanged: the scheduled program is line for line the one it
  was, without the inputs it never read.

  | Form | Rule | Metric | Listed before the change | Listed now |
  | :-- | :-- | :-- | --: | --: |
  | `reactive_nuts_method` | DynamicHMC's, Stan's | diagonal | 194 | 14 |
  | | | dense | 196 | 16 |
  | | BlackJAX's | diagonal, dense | 72 | 13 |
  | `nuts_advance_method` | DynamicHMC's, Stan's | diagonal | 194 | 49 |
  | | | low-rank | 196 | 51 |
  | | BlackJAX's | diagonal | 72 | 46 |
  | | | low-rank | 74 | 48 |
  | `nuts_segment_method` | DynamicHMC's, Stan's | diagonal | 205 | 23 |
  | | | low-rank | 207 | 25 |
  | | | low-rank, `keep_velocities=true` | 209 | 27 |
  | | BlackJAX's | diagonal | 83 | 22 |
  | | | low-rank | 85 | 24 |

  The first column is the length of a list just before this change. It is not
  that of 0.1.94 in every row: there the one-step form by DynamicHMC's rule
  with a diagonal metric listed 197 names, three more than the table's 194
  (the entry on a join's turn tests, above, says which went), and a
  transition by BlackJAX's rule with a diagonal metric the 72 of the table.

  A transition by DynamicHMC's rule with a diagonal metric had 73 inputs in
  0.1.89 and 197 in 0.1.91. Its 14 are `key`, `position`, `inverse_mass`,
  `control`, `step_size`, `max_depth`, `divergence_threshold`, `logdensity`
  and `gradient`, and five values of the tree that the schedule cannot show
  to be written first: `pending_first`, `pending_last` and `pending_rho`,
  arrays that the method fills one height at a time, and `half_weight` and
  `half_accept`, which it writes in a loop and reads after it. The one-step
  form takes its arguments, the fields of its tree, and `turning`, `depth`
  and `acceptance_rate` from the prototypes; the segment takes its arguments
  and the arrays of its trace beside those five.

  What to change: nothing in a resolve. `resolve_method(method;
  valid=nuts_inputs(method), outputs=nuts_outputs(method))` resolves as it
  did, and likewise with the lists of the other two forms. Take the values of
  the inputs from the prototypes by name, as before, and pass the prototypes
  whole to `prepare_julia` and `resolved_kernel`: they give the layout of
  every value, an input or not. Code that reads a value of the workspace out
  of the tuple of inputs, by its name or by its place, no longer finds it
  there; the prototypes have it. Each list is for the outputs of its form or
  any part of them. A resolve for another output that reads more at entry is
  refused with the name of the source it reads; `valid` takes that name too.
  - A caller that still lists every source as `valid` gets the same program
    with the same results. An entry value that the method does not read is
    checked against its example at each call and not used, which is what
    `compile_state_transition` does with an input that no update reads.
  - `reactive_nuts_state` holds a value for every source, as the interpreter
    needs, and `resolve_method(method, state; outputs)` resolves for all of
    them as before. `resolved_inputs(program, state)` refuses a program that
    was resolved with `nuts_inputs`, since the state has more values than the
    program takes; take them by name, `map(name -> read!(state, name),
    program.inputs)`.
  - The module of `jax_nuts_source` has the same names in `INPUTS`, and its
    `pack_inputs` makes the five values of the tree. `bind_nuts` needs no
    change. A kernel from `resolved_kernel` and the input record of
    `cpp_source` for such a program have these inputs only. The portable
    entries (`nuts_transition_kernel`, `nuts_segment_kernel`,
    `nuts_advance_kernel` and the C++ sources) keep their arguments.
  - A prepared call in compiled Julia allocates nothing with either list
    where the caller knows the types of its inputs. From untyped code a warm
    transition by DynamicHMC's rule allocates 368 bytes where it allocated
    1,872, a low-rank segment 608 where it allocated 2,080, and a call of the
    one-step form 992 where it allocated 2,176 (20 dimensions; the tuple of
    inputs is 112, 304 and 432 bytes where it was 1,488, 1,776 and 1,608).
    No time was measured.
  - The first call of a list for a method schedules it once, 0.02 to 0.6
    seconds in a warm session. The 32 lists asked last are kept, under
    references that keep neither a method nor its target alive, and a call
    after the first takes microseconds.

### Another package adds code to a sampler

A package that uses a sampler of this one adds code to it without copying its
text. The manual page "Adding code to a sampler" shows each way with a text
that `test/extensions.jl` builds. A method built without any of this is the
program it was.

- **New: observers.** Every builder of a NUTS method (`reactive_nuts_method`,
  `nuts_advance_method`, `nuts_segment_method`, `warmuphmc_method`,
  `fixed_dense_method`) takes `observers`: states that listen at the points
  `observe_initial!(; z)` and `observe_leaf!(; z, energy_error, index)`. An
  observer reads what the point passes, its own fields and the names in its
  header, and writes its own fields only. What it may not read or write is
  refused when the method is built. The draws with an observer are the draws
  without.
  - A second name for a record that the header names, as `mine = pair` gives
    one, is no record of the observer's own: the observer reads through it,
    and a write through it is refused as a write through `pair` is. A copy,
    `mine = copy(pair)`, is the observer's own: a field of it that is written
    at a point holds what was written, and a field that nothing writes reads
    as the value that was copied.
  - Still open: a field of a copy that nothing writes is no quantity of the
    method, so an entry that is asked for it by name stops with
    `method names unknown quantity`, which does not say why. An observer that
    wants such a value reads it into a field of its own.
  - Still open: a field of an observer under the name of a phase point that
    no state of the method takes in its header is not refused. No method of
    the five builders has such a phase point. Each gives its method one
    phase point, `z`, and the three texts of every rule take `z` in their
    headers (`nuts_trajectory`, `nuts` or `blackjax_nuts`, and
    `euclidean_refresh`), so an observer's field `z` is refused there. The
    point is open for a method built from pieces without those texts, which
    no public name makes.
- **New: `inputs`.** The same builders take an example of every input that an
  observer adds, as `inputs=(; limit=0.5)`. The example gives the input its
  type, at the method's precision. A value of another kind is refused by the
  Julia entries and by the emitted JAX entry, and a `2.0` is no integer. An
  example under a name that the method has, and one that no text reads, is
  refused.
- **New: an observer holds an accumulator.** `welford`, `dual_averaging` and
  `shifted_sums` keep their values in fields that the observer's own text
  assigns. The three are not exported: `using ReactiveKernelMethods: welford`.
  Their inputs, updates and values are documented behaviour from this version
  on.
  - An observer of a method built by `reactive_nuts_method`,
    `nuts_advance_method` or `nuts_segment_method` does not size a field by an
    added array in this version, and so does not hold `welford`, which needs
    its input `eye` in the shape of its matrix: the state refuses such a field
    where it is built, unless the array's example happens to have a size of
    the method's own example; a chain, built at its prototype, holds it.
  - Still open: where the array's example has a size of the method's own
    example, the state's example gives the field that size of the state
    without a word. Where the observer's text starts the field from the
    array, a run then gives the field back with the array's own size and with
    the numbers of the text: through the interpreter, through
    `nuts_transition_kernel`, `jax_nuts_source` and `nuts_segment_kernel`,
    and through the C++ entries `nuts_cpp_source` and
    `nuts_segment_cpp_source` where the caller's buffer has room for it.
    `prepare_julia` at the state's examples stops with a `DimensionMismatch`.
  - Still open: a field whose start no run takes, and to which the leaves add
    the array, stops every target that was run where the two sizes differ.
    The interpreter, compiled Julia and the native entries stop with a
    `DimensionMismatch`, the C++ entries return a status without words, and
    the JAX entry of one transition stops at tracing with an error whose
    first line does not name the array.
  - An update of an accumulator writes the accumulator's own values and the
    fields that the observer gave it where it is held. What the update is
    told where it is called, it reads: an assignment to the name of an
    argument changes the update's copy and not the caller's value.
  - What an update is handed whole, a record or another accumulator, is no
    copy. An assignment to a field of it is refused where the field is the
    method's or one that another accumulator of the observer keeps as its
    own. Where the field is the observer's own, the text is built and the
    write arrives. A second name for a record, as `again = kept` gives one,
    is the same record.
- **New: what a chain keeps for an observer.** On `warmuphmc_method` and
  `fixed_dense_method` an observer's fields are part of the chain's state:
  zero in a new state, and kept from one transition and one round to the
  next.
- **New: `riemannian_hmc(...; bindings=(; generalized_leapfrog! = my_step!))`**
  puts a routine in place of the implicit step, which it calls as `next`.
- **New: `warmuphmc_method(...; step_size_rule)`** and
  `warmuphmc_prototype(...; step_size_rule, step_size_start)` have another
  step-size rule held in place of dual averaging. A rule may hold the
  package's `dual_averaging` in its own text.
- **New exports:** `NUTSRule`, `DynamicHMCRule`, `StanRule`, `BlackJAXRule`
  and `nuts_pieces`. `rule` takes a value of such a type beside the Symbols,
  and `merge(pieces, observer)` adds an observer to the texts of a rule.
- **Not part of this:** replacing the test of a turn (`layers`, `replace`) is
  in the package and is not documented or promised yet.

### MCLMC and its tuning, and the step of a splitting as a row of a table

Three names are new: `mclmc_method`, `mclmc_tuning_method` and
`SYMMETRIC_SPLITTINGS`. Nothing that existed changes: NUTS, the warm-up and
every other method are as they were.

- **`mclmc_method`** builds one step of microcanonical Langevin Monte Carlo
  (Robnik and Seljak, arXiv:2303.18221; Robnik, De Luca, Silverstein and
  Seljak, arXiv:2212.08549) for a log density with its gradient, the model
  that `hamiltonian_monte_carlo` and NUTS bind. The chain is a position and a
  unit direction. A step refreshes the direction for half the step, takes one
  step of a splitting (kicks turn the direction towards the gradient on the
  sphere, drifts move the position along it) and refreshes again. **No accept
  step follows, so the chain is biased by its step size.** A step whose energy
  error is not finite is not taken. The step draws its two normal vectors from
  a stream, `rng = random_stream(key)`, inside its method. It returns
  `position`, `direction`, `logdensity`, `gradient`, `energy_error` and `rng`.
  It evaluates the target once for each drift of its splitting, and once more
  at its start unless the last step's value and gradient come back in as
  `cached`.
- **`mclmc_tuning_method`** builds the tuning as one call with three counted
  loops (arXiv:2412.08876, appendix E; arXiv:2212.08549, section 2.6): the
  step size at which the variance of a step's energy error per dimension is
  `energy_error_target`; a diagonal `scale` from the positions' moments
  weighted by the step size, with the decoherence length `sqrt(d)`; and the
  decoherence length from the mean over the coordinates of the steps for one
  effective draw, `n / n_eff`, so that the coordinates that are slow to forget
  set it. That is the mean of the authors' code; eq. 33 of arXiv:2212.08549 as
  printed has `n` over the mean of `n_eff`, which the fastest coordinate sets.
  A coordinate that did not move in the stage is left out.
  It returns `step_size`, `decoherence_length`, `scale` (standard deviations)
  and the chain's `position` and `direction`, which are inputs of
  `mclmc_method`. The lengths of the stages are the keywords `n_step_size`,
  `n_scale` and `n_length`, and inputs of a call under the same names, so one
  built tuning serves other lengths; the third stage stores its positions and
  runs at most `capacity` steps, a size of the build. It stores them in a
  matrix of that size which it makes at each call; the input `trace` gives the
  size and is not written. It is not known whether compiled Julia fills
  storage that it holds there or makes a new array, once for a tuning: no test
  measures it. `n_averaged = 50` is the
  number of steps the rule of the step size averages over (BlackJAX's
  `num_effective_samples`), and `trust = 1.5` the width of the weight the rule
  gives an estimate; both are inputs of a call under their keywords' names, as
  `energy_error_target` is. The target's log density and its gradient are read
  once before the first stage, so that the scheduled program holds a step once
  for each stage and not nine steps for the three. The docstring says what
  `energy_error_target` buys, and lists where the papers and the authors' code
  (BlackJAX 1.7.1) differ and which side the text takes.
- **`SYMMETRIC_SPLITTINGS`** holds the step of a splitting as data: the
  weights of its kicks, the weights of its drifts and its order. It has five
  rows: `leapfrog`, `minimal_norm` (Omelyan, Mryglod and Folk,
  arXiv:cond-mat/0110438, two gradients a step), `yoshida` (three leapfrog
  steps, fourth order), and `omelyan` and `extended_forest_ruth`
  (arXiv:cond-mat/0110585, eq. 9, four gradients, fourth order). The last two
  are one form with the paper's two sets of numbers: `omelyan` (eq. 19) for a
  kick that depends on the position alone, `extended_forest_ruth` (eq. 17) for
  any kick and drift. MCLMC's kick depends on the direction, which is outside
  the first case; the test of the order prints both rows' errors on MCLMC's
  flow. One text runs every row with the kick and the drift it is given, so a
  further scheme is a further row. `splitting=` of the two methods takes a
  row's name or a row of your own, `(; kicks, drifts, order)`, and its default
  is `:minimal_norm`. NUTS does not read the table.

Each method is one text in the syntax of an update: the step, the two rules
of the tuning and its three stages are updates of their own that call one
another, with counted loops and draws inside, and without recursion.

`test/splitting.jl` and `test/mclmc.jl` (group `mclmc` of `test/groups.toml`)
hold properties and closed forms, and no agreement with another
implementation: each row's sums, symmetry and order, and the two conditions
of order four to the paper's last digit; the kick and the refresh against the
papers' printed equations; a unit direction after every step; a step as its
row's kicks and drifts called one by one; the energy conserved to the order
of the row with the refresh off, and a step that goes back the way it came; a
correlated Gaussian's mean and covariance, with tolerances stated in standard
errors; a variance bias that falls with the energy error target; the tuned
step size's energy error variance per dimension between a quarter of its
target and four times it, after stages of 2000, 20,000 and 5000 steps; the
step size that one estimate of the rule proposes, at the exponent of order
two and of order four; the step size carried into the scale's unit at the end of the
second stage; the decoherence length of the third stage as 0.4 of the distance
of the mean of `n / n_eff`, from that stage's own positions and step sizes and
the package's estimator, with coordinates of unequal sizes and one that does
not move; a step that is not taken where the energy error is not finite,
and the rule's half step size after it; a third stage whose first four steps
are not taken, which add no distance to its length, with the step size after
two that failed; a compiled step that allocates
nothing; and the number of times a step and a tuning call a target that is a
Julia function, with the number of places that the tuning's scheduled program
calls it from.

The forms: both methods resolve to a static schedule. The interpreter and
compiled Julia give equal results. With `RK_JAX_PYTHON` set, `test/mclmc.py`
runs the two JAX modules, a chain alone and chains as lanes of one batched
call, against compiled Julia (one Python process): the stream after a call
must be the same and every other output agree to nine digits. The tuning's
C++ source is compiled and run against compiled Julia, the stream the same
and every other output within 1e-9, with the helper of the package's other
compiled checks; the step's C++ source is emitted and not compiled by itself.
A test holds that the form which the C++ is printed from keeps no copy for a
write of a column of the third stage's positions (`Procedures.slice_copies`
names no array). It would name an array that an update is told and fills, so
the stage fills one that it makes.
Both run the tuning twice:
with stages of 2, 1 and 1 steps, which holds the stream and the step size,
and with second and third stages long enough that the scale and the
decoherence length are estimated, which holds those two.

### The effective sample size is never negative, and at most `m n log10(m n)`

- Fixed: `effective_sample_size(Z, m, n)` could return a negative number, an
  infinity or a number far above `m n`. It returned `m n / tau` for any `tau`,
  twice the sum of the autocorrelation pairs less 1, and that is 0 or below 0
  for draws that go back and forth around their mean, as a chain of NUTS can
  make them. `tau` is now at least `1 / log10(m n)`, the lower bound of Stan's
  estimator, so the result is never negative and at most `m n log10(m n)`.
  Three series by hand: one chain `(1, -2, 1, -1, 2, -1)` has `tau = -1/2` and
  gave `-12`, and gives `6 log10(6)`, about `4.67`; one chain of eight draws
  that alternate between `1` and `-1` has `tau = 0` and gave an infinity or a
  very large number of either sign, and gives `8 log10(8)`, about `7.22`; two
  such chains have `tau = -29/28` and gave about `-15.4`, and give
  `16 log10(16)`, about `19.27`.
- Which results change: a result that was negative, infinite or above
  `m n log10(m n)`, and no other. `coordinate_ess_rhat`, `worst_ess_rhat`,
  `ess_rhat_point` and `ess_rhat_method` take their bulk and tail ESS from
  this function and change with it. In `worst_ess_rhat` one coordinate with a
  negative result was the smallest ESS of all; it now counts with the largest
  value a coordinate can have. With fewer than ten draws the bound is below
  the number of draws.
- A NaN stays a NaN, natively and on each target: a constant coordinate and a
  value that is not finite give what they gave.
- Unchanged: the chains are not split, and inside the bound the numbers are
  numpyro 0.22's. The term that Stan, ArviZ and MCMCDiagnosticTools add for
  such draws before the bound is not added.
- Of numpyro's recorded values in `test/diagnostics_reference.jl` two lie
  above the bound: the tail ESS of the case `shortest`, 3 chains of 8 draws,
  `42.35` and `34.29`, which are now `24 log10(24) = 33.125`. The file keeps
  numpyro's numbers as recorded. `test/diagnostics.jl` holds each recorded
  ESS under the bound in one place, natively and on each target, and a new
  set holds the three series above.

### `LogDensityProblems` and `ADTypes` are no longer dependencies, and two floors go down

- `LogDensityProblems` is out of `[deps]` and `[compat]` of the package. No
  file of `src/` or `ext/` names it, in this version or in 0.1.93. Its floor,
  2.2.1, held an environment with this package at that version for nothing.
- `ADTypes` is out of both too. 0.1.92 made it a dependency for the SVI
  port, and no file of `src/` or `ext/` has named it since. The three texts
  of the port that give their derivative backend as `AutoEnzyme()` are not
  loaded by the package, and until one is, it needs no `ADTypes` of its own.
- An environment with this package still gets `ADTypes`: ReactiveKernels
  depends on DifferentiationInterface, which depends on it. The floor of
  1.25.1 was this package's alone. Such an environment may now hold an older
  `ADTypes`, as far as its DifferentiationInterface admits one:
  DifferentiationInterface 0.7.21 and 0.7.22 admit 1.23.0 and later.
- A project that loads `LogDensityProblems` or `ADTypes` itself names it in
  its own `[deps]`, as `test/Project.toml`, `test/dhmc_replay/Project.toml`
  and the held-out panel's project of this repository do for
  `LogDensityProblems`. An environment that had `LogDensityProblems` through
  this package alone no longer gets it.
- Two floors of `[compat]` go down: `Preferences` from 1.4 to 1 and
  `SpecialFunctions` from 2.9.2 to 2. Both are now the floors of
  ReactiveKernels, and every name the package's code uses of the two is in
  the lowest version.
- `RuntimeGeneratedFunctions` stays at 0.5.27, for two repairs of that
  version.
  - From 0.5.19 to 0.5.26 two generated functions whose texts differ only in
    leaves that print alike (`Int32(1)` and `1`, `0.5f0` and `0.5`) got the
    same id, and the second ran the first one's body without an error (its
    pull request 157). The Julia driver of a prepared method writes a
    schedule's constants into its text as values. Which of the package's
    methods give two such drivers in one session is not traced.
  - Up to 0.5.26 a local named `id`, `argnames` or `cache_tag` did not
    compile (its pull request 158). The driver's locals are the quantities'
    own names, so a method with a quantity of such a name did not build its
    Julia form.
- An environment that holds `Preferences` 1.0.0 to 1.3.0 may now hold this
  package, as far as the rest of it admits that version: JLLWrappers 1.3.0
  and later, which the library of `SpecialFunctions` brings in, ask 1.2.1.
- For `SpecialFunctions` the bound admits 2.0.0, and the versions that are
  newly open are 2.8.0 to 2.9.1. This package asks `LogExpFunctions` 1.0.6,
  and by the General registry `SpecialFunctions` admits `LogExpFunctions` 1
  from 2.8.0 on.
- The lower versions are held by reading and not by a run. Each name the
  package uses was read in the public tag of the lowest version: in
  Preferences 1.0.0 `@load_preference` and that it records the key for the
  image, in SpecialFunctions 2.0.0 `besselix`. A round resolves the newest
  version that the bounds admit: the round of 0.1.93 ran with Preferences
  1.6.1 and SpecialFunctions 2.9.2.

### A spliced name where an update assigns says what to write

- An update that assigns to a name spliced into its text, `$(:name) = value`,
  is refused when the text is read, as before. The refusal said "expected a
  reactive field or method argument" and now says what stands there and what
  to write: the name itself, which is looked up as every name of the text is.

## 0.1.94

The text of an update takes more of ordinary Julia, a method is built for the
example it is given and says so at entry, and three parts of the GPU SVI are
generated from source of this package. A row of implicit solves no longer
doubles the scheduler's work, and `check_program` follows a round of the
warm-up and of the dense chain to its end. `resolve_method` works out which
sources are a method's scratch, so a call no longer lists them. A warm-up
round allocates less where it joins draws to a chain's blocks and where it
adapts its centring. A method as ReactiveKernels' method form holds a source
that is no input to the type of its example value. Each has a section below.

### An update takes more of ordinary Julia

All of this is for the text of a method of a state or of a free update
(`name!(...) = begin ... end` under this package's `@kernel`). Each form runs
on the reference interpreter and as compiled Julia; the JAX printer and the
route to one kernel take the forms they held before, and
`test/resolved_front_end.jl` holds each new one on the route to one kernel,
with the two exceptions named under "A function given to a kernel" and "A sum
over a generator".

- **Read and write at a vector of indices.** `x[rows]`, `A[rows, :]`,
  `A[:, columns]` and `record.field[rows]` with a vector of integers read
  those entries, rows or columns. `x[rows] = v`, `x[rows] -= v`,
  `A[rows, :] = V` and `A[:, columns] = V` write them one after another, so
  the last of two writes to one place stands, as in Julia. Such a read or
  write failed when it ran before. A write of rows or columns of a matrix
  copies the array once for each statement and is not yet a write in place:
  the copy is correct, and it allocates. A warm compiled call of
  `A[rows, :] = V` or `A[:, columns] = V` with two indices allocates 8 bytes
  for each entry of `A` and 208 more (2,400,208 bytes for 100,000 by 3). A
  write to entries of a vector, `x[rows] = v` and `x[rows] -= v`, allocates
  nothing.
- **A slice where it is used.** A slice can stand inside an expression or
  as an argument of a call (`total[k] = dot(gradient[:, k], mean[:, i])`,
  `mean[:, i] = mean[:, i] .+ rate .* gradient[:, k]`); in 0.1.91 it had to
  be named first. A slice that a line reads and replaces is read as it was
  before that line.
- **Several results of one call.** A function of `bindings` that names its
  results (a kernel bound with `want=(; value=:value, slope=:slope)`), and a
  kernel of the module with several results, give a record. `r = f(x)` reads
  `r.value`, `(; value, slope) = f(x)` reads by name, and `value, slope = f(x)`
  by position, in the order the kernel returns them. No named tuple exists
  when the method runs: each result is a quantity of its own.
- **A function given to a kernel.** `y = g(x, f)` with `g` a kernel and `f` a
  function of `bindings` builds the equations of `g` into the method, with
  the call of `f` as the bound call. `g` is a kernel of the module or one
  given in `bindings`, and it can hand `f` on to a second kernel. A function
  of `bindings` without equations of its own that is given functions of
  `bindings` (a derivative kernel of ReactiveKernels with the kernels it
  differentiates) becomes a kernel of one equation.
  - JAX and C++ read the code of the function that is called. A host
    callable that the printers do not translate is refused when the text is
    printed, with its name; mark it `@traceable` or write it as a kernel.
  - A method cannot be cut inside the function that such a call names
    (`Procedures.cut_at` stops at a call the method leaves open).
  - At ReactiveKernels 0.2.267 the C++ text of the last form is not printed
    where the function is given a kernel that names its results: the printer
    refuses the bound kernel inside the called function ("has no C++
    translation or captured source yet"). The form of such a method on the
    route to one kernel, the form's interpreter and the kernel itself are
    built and give the expected value.
  - A value of the method that has the name of a function of `bindings` is
    the value among the arguments of a call, as it was in 0.1.93: a name that
    the text of a state assigns, and a quantity of that name in a builder's
    own source (`compile_state_transition` refuses an input that is also
    given in `bindings`, as before). So `energy = energy(q, p)` calls the
    function, and `energy - before` after it reads the result. A name that
    only `bindings` knows is the function.
    - The names that the texts assign are one set for the method that is
      built: where any of its states assigns a name, the name is the value
      in every method, also where `bindings` has a function of it. To hand
      that function to a kernel, give it another name in `bindings`.
    - The call of an update is such a call, and here the result differs from
      0.1.93's. `step!(rate)`, with `rate` a value that also has the name of
      a function of `bindings`, gives the update the value of `rate` at the
      call, as for every other argument. 0.1.93 kept no copy of it, so an
      update that wrote `rate` before it read its argument read the new
      value.
- **A kernel at every slice of an axis.** `terms = [cell(A[:, j], b) for j in
  axes(A, 2)]` runs the kernel `cell` at every slice of the last axis of `A`.
  `[t.value for t in terms]` reads one result over all slices where a cell
  gives one number, and `stack(t.slope for t in terms)` where it gives an
  array. Only the results that are read are computed.
- **A sum over a generator.** `total = sum(v[k] * k for k in eachindex(v);
  init=0.5)` adds the terms to `init` and gives `init` over an empty range.
  The generator can have a condition (`for k in eachindex(v) if k > 1`) and
  several ranges (`for a in axes(A, 1), k in eachindex(v)`). Its variables are
  its own: in the term and the condition they are no quantities of the method,
  also where one has the name of an input. The form runs under JAX too.
  - The term is evaluated for every element of the range, so it holds no step.
    A method of the state, a draw or the field of an entry (`rows[k].weight`)
    there is refused, with the loop to write instead.
  - Where the sum makes a new value, the build has its type from the term at
    one element of every range and from `init`. It knows the element of
    `eachindex(x)` and `axes(x, d)` where the example of `x` is an `Array`, of
    `a:b`, and of an array of numbers, and an `init` written as
    `zero(eltype(x))`. For another range (the indices of a view or of an
    adjoint), and for another reduction over a generator
    (`maximum(... for ...)`), the new value takes its example from `hints`.
  - Where the build knows the sum's type, an `init` of another type is refused
    when the method is built: over an empty range the sum would be `init`
    itself. Where it does not know the type, it does not make this refusal.
  - A function of `bindings` is not called in the term; the build refuses it
    with the sentence it has for such a call inside an anonymous function.
  - The C++ text of such a method on the route to one kernel is not printed
    yet, and that is ReactiveKernels' to change. The form hands the kernel of
    the equation over whole, with the source of the sum in it. ReactiveKernels'
    C++ printer prints an operation that Julia owns from that source in the
    kernel it is printing. Where the operation stands inside a statement of
    another kernel, as it does in the kernel of the form, the printer refuses
    it before it reads the source ("has no generated body, and no recipe
    source reached it"; ReactiveKernels 0.2.267). Its JAX printer has the
    same shape there. The form on that route, the form's interpreter and the
    kernel in native Julia are built and give the expected value.
  - A comprehension over the values of an array, `w = [x^2 for x in v]`, is
    read the same way: its variable is its own, and it is one equation of the
    method. It gives its value on the interpreter, as compiled Julia and under
    JAX where `w` has an example (an input, or `hints`). This is not the
    comprehension over the slices of an axis, which runs a kernel at each.
- **A branch that the build decides.** A condition is decided when the method
  is built where the build knows it: `isnothing(x)`, `x isa T`, a comparison
  of `size(x, d)` or `length(x)`, a `Bool`, an integer or a `Symbol` of
  `constants` (also a field of a table, `constants=(; bucket=(;
  structured=true))`), and `&&`, `||` and `!` of these. Only the chosen arm is
  built, so the other arm may read a part that is not there. A part that is
  not there is `nothing`: an input, a name that an equation of the state gives
  `nothing` (`centering = isnothing(prior) ? nothing : prior.shift`), or a
  parameter with the default `nothing` that the call leaves out.
  `values[family.scale]` reads the field that a `Symbol` of `constants` names.
  - **The build takes no knowledge from an assignment.** A name that an update
    assigns is a value of the run, also where it is assigned from a size or
    from one of these conditions (`n = length(x)` and later `if n == 3`), and
    so is a literal `true` or `false` given to a method. A branch on such a
    name has both arms and is the run's, as in 0.1.93. A name can be written
    again before the branch reads it, by another update, under a condition or
    in a loop, and the build does not follow that yet.
  - **What the build knows, no update writes.** An update that assigns a name
    of `constants`, or a name that an equation of the state fixed, is refused
    where the method is built.
  - **One such write is still taken in this version.** A free update that is
    given a state which another state holds can assign a field of it that
    the build knows: a field that an equation of the held state fixed, as in
    `centering = isnothing(prior) ? nothing : prior.shift` where `prior` is
    `nothing`, or a field that stands for a name of `constants` which the
    held state was given. With `recenter!(inner, v)` and `t.centering = v`
    in its text, the write is taken, and the updates of `inner` keep the arm
    that the build chose for `isnothing(centering)`, whatever was written.
    The same write to the state itself, given whole as `__self__`, is
    refused. No text of the package or of its tests has the form.
  - **A field that a table of `constants` fixes holds for every call.** Where
    the input has a field of that name, the two agree when the method is
    built. The input's field is not read when the method runs, and a call
    that gives another value there is not refused.
- `continue` in `for i in a, j in b` goes to the next round of the last
  range, as in Julia. `x &= y` and `x |= y` are `x = x & y` and `x = x | y`,
  and `x .&= y` and `x .|= y` the same for each element.
- `value, _ = f(x)` drops the result that `_` stands for. A line that keeps
  none (`_ = f(x)`) is refused.
- A state can have only methods that change nothing. Such a method returns
  its value, can hold a loop, and is an entry of `compile_state_transition`.

### What changes for a text that built before

- **Breaking: a method is built for the sizes and types of its example.** A
  comparison of sizes that stands in the condition itself (`if length(x) ==
  0`, `size(x, 1) > 0 ? a : b`) was a test of the run and is decided when the
  method is built. A size that is assigned to a name first (`n = length(x)`
  and later `if n > 0`) stays a test of the run. The method then holds for the
  sizes that decide it the same way and refuses the others at entry with a
  `DimensionMismatch` ("built for size(x, 1) > 0, which decided a branch when
  it was built (size(x, 1) was 2 at its example); build the method with an
  example of the sizes it runs at"). The same holds for `isnothing(x)` and
  `x isa T` of an input, refused with an `ArgumentError`. `program_text`
  prints each as `holds at entry: ...`. Every way of running the method
  tests them: `run!`, `transition!` of a prepared method, `run_resolved`,
  each round of a quorum, the JAX modules of the method and of its resolved
  program where they are traced, and the route to one kernel. On that route
  a type is refused in ReactiveKernels' words, and as portable C++ a failed
  test of a size sets the status 1 without a message. A branch on the size
  of a value that no array among the inputs gives, as `length(zeros(n))`
  for an input `n`, is refused where the method is built, because no test at
  entry can hold a value on every target. **What to change:** build one
  method for each case, or test a number that the method is given as an
  input in place of the size.
- **Breaking: a definition with methods is a state.** Under this package's
  `@kernel`, a definition whose body has methods was a state only if one of
  them was named with a final `!`; otherwise it was handed to ReactiveKernels'
  `@kernel` and became its kernel object with inner methods. It is now a
  state in both cases, also where a method has a return type. A method with a
  return type or a `where` is refused where the state is defined, with the
  reason. **What to change:** write a kernel object of ReactiveKernels with
  `ReactiveKernels.@kernel`. Where a state is called as a function, given to
  `PureKernel`, `invoke_kernel` or `bindings`, or named in the cell of a
  comprehension, the error says this; a `MethodError` of another package's
  function that is given a state, such as `ReactiveKernels.prepare`, says it
  too. No kernel of PreWarmupHMC, WarmupHMC, BayesianRegressionModels or
  ReactiveKernelsPPL goes through this package's macro with methods of which
  none ends in `!`.
- **Breaking: a comprehension in an update.** `name = [... for j in axes(A,
  d)]` and `name = [... for j in eachindex(v)]` are the kernel at every slice
  described above. Refused, each with the form to write: a cell that is not
  one call of a kernel with its inputs by position, more than one axis, a
  method of the state in the cell, the index outside a slice, a counted axis
  that no input slices, a comprehension none of whose results is read, one
  that is read as one value, and two with one name. **What to change:** give
  the cell a kernel of its own, or write the loop.
- **Breaking: results by position.** `a, b = f(x)` for a kernel with three
  results is refused ("f returns the record (; a, b, c); give it a name of
  its own"). Name every result, or read by name with `(; a, b) = f(x)`.
- **Fixed, and a text can meet the refusal: `nothing` in an update.** 0.1.93
  took `nothing` in an update for the name of a quantity: `x = nothing`, a
  literal `nothing` given to a method and `nothing` as a field of a named
  tuple were built as a copy from a quantity called `nothing`. Where `x` had
  its layout from elsewhere (a field of the state, or another assignment of
  `x`), the method was built, and `x` took an example value of that layout,
  never `nothing`. Elsewhere the build failed ("cannot infer sampler layout
  for nothing"). An update gives no name `nothing` now. The three are refused
  where the method is built: "`x` takes nothing in an update, as a name, as
  an argument of a call or as a field of a named tuple, and nothing is fixed
  when the method is built: that is not taken yet". The words go on to say
  where a name does hold `nothing`: where an equation of the state gives it,
  or as a parameter with the default `nothing` that the call leaves out.
- **Breaking: a name that an equation of the state gives `nothing` is no
  value of the run.** In 0.1.93 an equation `x = nothing` of a state was an
  equation like any other, with the value `nothing`: another equation could
  read `x`, as an argument of a function that takes `nothing`, and
  `isnothing(x)` was a test of the run with both arms built. Now the build
  knows the name: `isnothing(x)` is decided when the method is built, only
  the chosen arm is built, and no quantity stands for `x`. A read of `x` as
  a value is refused ("a part that is `nothing` here is read as a value;
  read it under `if !isnothing(...)`, which the build decides"). What a text
  of 0.1.93 loses is a `nothing` that an equation hands on as a value.
- An argument whose default is `nothing` and that the caller leaves out is
  `nothing` in the method, in the same way. In 0.1.93 it had no value there,
  and an equation that read it did not build.
- **Fixed, and a text can meet the refusal: an update that assigns a name of
  `constants`.** `constants=(; fast=true)` decides `if fast` when the method
  is built. A text that also assigned `fast` was built with the arm that
  `constants` chooses, whatever the text had assigned. That was so in 0.1.93
  too, for an assignment and for an update of the state that assigns a
  parameter which was handed the name. Such a text is now refused where the
  method is built, at every place that writes the name: an assignment, a
  result of a call, the index of a loop, `copy!`, a parameter that was handed
  the name, and a field of the state that a free update is given whole. The
  words say what to write: "`fast` takes a value of the run here, and
  `constants` gives it as true, fixed when the method is built: the build
  decides by that value, so no update assigns the name. Give the value of the
  run another name". A free update that assigns its own parameter has a
  quantity of its own for it and builds as before.
- Not breaking, but the program differs: `if flag && u < v` with `flag` a
  `Bool` of `constants` builds without the arm, or tests `u < v` alone; and a
  call that passes a name of `bindings` to a kernel is built by this package
  (it did not compile before).
- New refusals for texts that did not run before: a function of `bindings`
  given to something that is no kernel (`y = exp(x, f)`), such a call with a
  keyword, a condition of `c ? a : b` that is an integer of `constants`,
  `break` or `return` in a loop over several ranges (write the loops one
  inside the other), and an assignment that keeps no result (`_ = f(x)`).

### GPU SVI: three parts generated from source, and two repairs

- The visit of a batch to its reader sites, the coupling update of a station
  and the re-optimization of a batch's station copies are written once, as
  states of this package over BRM's equations (`src/svi_sites.jl`,
  `src/svi_coupling.jl`, `src/svi_newton_copies.jl`). `brm_svi_fit(...;
  device=:gpu)` prints each as a JAX module for the shapes of the problem.
  The three hand-written JAX functions are deleted from `python/rkm_svi.py`.
  A fit agrees with the functions they replace within rounding, not bit for
  bit: `test/brm_svi_iteration.jl` states the tolerance of each comparison.
- `python/rkm_svi.py` calls every generated module by the names of its
  inputs and results (`by_name`), so the order in which a module lists them
  no longer matters. A name that is missing or that the module does not have
  is refused with both lists.
- **Repair: the slope of a station's term through a shared mean or scale.**
  An authored Gaussian vector whose mean or scale is one number shares it
  between its elements. The device centering read that number at each
  element's index. JAX clamps such a read, so values were right, and drops
  its derivative in reverse mode, so the slope in the globals lost what the
  later elements contribute. The number is read at index 0. A fit of such a
  model changes.
- **Repair: on CPU JAX the device state no longer shares memory with the
  host's.** `jax.device_put` keeps an aligned host buffer on the CPU, so a
  device value changed when the host later wrote into its array, which it
  does when it synchronizes a block. The arrays that the host keeps are
  uploaded as copies. A GPU copies on transfer, so nothing changes there.
- Five more texts of the same port are in `src/` and are not loaded:
  `svi_centering.jl`, `svi_fields.jl`, `svi_iteration.jl`,
  `svi_station_terms.jl` and `svi_sweep.jl`. They are the source of the rest
  of the SVI iteration while it is being written, and they need forms of an
  update that the package does not take yet (the end of `svi_iteration.jl`
  lists them). Nothing includes or exports them. Their test files
  (`test/svi_station_terms.jl`, `test/svi_field_source.jl`,
  `test/svi_iteration_cases.jl`) are not in `test/runtests.jl` and have not
  run as a whole. `design/svi-source.md` says how the texts are written.
  Under the rule above on what the build knows, four of the five are refused
  where an update gives a name `nothing`: `svi_fields.jl` in every build, and
  `svi_iteration.jl`, `svi_station_terms.jl` and `svi_sweep.jl` in the builds
  that take that arm. Some of their branches on a name that an update assigns
  (`dense = isnothing(prior.log_scale)`) have an arm that reads a part which
  is not there, so only the build could choose between the two. These texts
  wait for the build to follow an assignment.

### The scheduler: a row of implicit solves no longer doubles its work

- `resolve_method` follows at most 16 groups of paths at a place where
  branches meet. Past that it now first takes together the paths that agree
  on every Boolean that what follows can still test, and joins their fields.
  Before, it forgot at once which path had which value, and then scheduled
  everything after a branch once for each arm. A method that calls the
  implicit Riemannian step twice is scheduled in 14,007 blocks of
  instructions where 0.1.93 takes 71,844, and one with four momentum solves
  in a row in 10,998 where 0.1.93 takes 57,916. Each further solve adds 2,580
  blocks where it doubled the count. The forgetting of 0.1.93 stays behind
  the new step, for a place that more than 16 such groups reach.
  What follows can still test a Boolean in three places: in the rest of the
  blocks that are being scheduled, in every loop around the place, whose next
  round tests it, and in what a block that is scheduled again reads.
  On every case small enough to schedule with no limit, the program is the
  program that no limit gives (`test/path_groups.jl`).
- **Changed:** the scheduled program of a method that passes 16 groups can be
  smaller than in 0.1.93, with the same values and the same calls. Of the
  shipped samplers this is `riemannian_hmc`: 463 instructions where it had 470
  (476 for 487 without a cached density) and 83 branches for 86, with the
  same 11 loops and the same 9 black-box call sites (10 without the cache).
  0.1.93 copied what follows three branches into both of their arms. The
  stored program has 1,118 lines for 1,154, and its stored Julia and JAX
  forms in `generated/samplers` follow. No other stored program changes. What
  to change: nothing in a method; a test that pins the text or the size of a
  Riemannian program takes the new one.

### `check_program` follows a round of the warm-up and of the dense chain to its end

- `check_program` follows as one the paths that differ only in what nothing
  can observe any more: a fixed value of a Boolean that is written again
  before a branch or a loop tests it, and whether a quantity is current where
  a write or a computation settles that before an instruction asks. Before,
  it kept paths apart by every Boolean they fix and every quantity that is
  current, and stopped at its limit of 4,096 combinations on a round of
  `warmuphmc_method`, with and without centring, and of `fixed_dense_method`.
  It follows all three to the end now. The plain check passes each in a
  second or less. The strict check finishes in four seconds or less and
  raises a `ProgramCheckError` with what it reports, which the next two
  entries count. The reports are those of the old rule wherever that
  finishes: every fault it found is found, at the same instruction, and
  nothing new is reported. `limit` and its message stay, for a program in
  which more than that many groups can be told apart.
- **Breaking:** a call of `check_program` that stopped at its `limit` can
  finish now, and then it does not raise the `ArgumentError` of the limit.
  On the three rounds `check_program(program)` returns the program, and
  `check_program(program; strict=true)` raises a `ProgramCheckError` with 8,
  9 and 10 faults. The same holds with any `limit`, also a small one given
  on purpose: the limit counts the groups of paths that something can still
  tell apart, and no longer every combination of flags and current values.
  What to change: code that catches the `ArgumentError` to learn that a
  program is too large to check gets the check's answer now, which under
  `strict=true` can be a `ProgramCheckError`; a test that wants the stop
  takes a program in which more groups of paths than its `limit` can be told
  apart at one place.
- **Breaking:** `program_notes` on such a round no longer gives the single
  note `:not_followed`. It lists what the strict check reports, each as
  `:reported_by_strict` with its place: 8 computations in a round of the
  warm-up, 9 with adaptive centring, 10 in a round of the dense chain. All
  are pure, and none is a call of the model. What to change: code that reads
  `:not_followed` to learn that a round is unchecked reads the notes it now
  gets; a test that pins the one note takes the list.
- **Breaking:** `resolve_method` can return another program for a method
  whose program both holds a computation made on purpose and stopped the
  strict check. The scheduler takes such a computation back where the strict
  check reports it; where the check stopped, it kept the program as it was.
  The values and the calls of black boxes stay the same; the program holds a
  copy where it computed a pure field again. No stored program is one of
  these, and none of the three rounds, of the methods the test suite
  schedules or of 2,500 random methods. What to change: a test that pins the
  text of such a program takes the new one.

### `resolve_method` works a method's scratch out itself

- A source that has no entry value in `valid` is the method's scratch, and a
  call no longer lists it. `resolve_method(method; valid, outputs)` resolves
  where the method assigns each such source before every read, on every path,
  and the program takes the values of `valid` and nothing else. Before, each
  such source had to stand in `locals`.
- `locals` is still accepted. Each name is checked as before to be a source
  without an entry value, and a call that passes the list gets the program it
  got: the list was never handed to the scheduler.
- A source without an entry value that some path reads before that path has
  assigned it is refused with an `ArgumentError` that names it and says what
  to do: ``source scratch is read before it is assigned: it has no entry
  value, and a path to this read does not assign it. Give it an entry value
  in `valid`, or assign it on every path before the read``. Where the
  scheduler refuses at the place where paths meet, the message begins with
  `validity of scratch depends on the incoming path at`, as before, and goes
  on to say the same. An output counts as read at the end of every path. A
  loop whose number of rounds the scheduler does not know counts as one that
  can make none, so a source that only such a loop assigns and that is read
  after it needs an entry value.
- **Breaking:** a resolve that leaves a source out of `valid` and of `locals`
  no longer raises `missing source quantity`. That refusal came for every
  such source, whether or not the method reads it. Now the resolve refuses
  only where some path reads the source before assigning it, with the message
  above; a source that the method writes first on every path, or does not
  touch, is not asked for. The refusal `local x is read before assignment`
  has the words above now. What to change: a test that expects one of the two
  old messages from `resolve_method` expects the new one, or a program where
  the method writes the source first. Nothing else: `MethodState` asks for
  every source as before, and so does `resolve_method(method, state)`.
- One kind of source still needs an entry value where the method writes it
  first: an entry whose size or type decided a branch when the method was
  built (see "What changes for a text that built before"). The program tests
  that on the value it is given. For such an entry that is neither in `valid`
  nor in `locals`, `resolve_method` raises `missing source quantity` as
  before, and says why.
- `nuts_step_size_search_locals` stays. A resolve of the search no longer
  needs it.

### The warm-up allocates less where it joins draws and where it adapts its centring

- A warm-up round that joins draws to a chain's blocks allocates 592 bytes
  where it allocated 15 kB with six draws. The update of the blocks
  (`_stream_block_update`) is written over whole arrays, without a loop over
  the blocks, so ReactiveKernels runs every statement on a buffer it keeps.
  The 592 bytes are 12 small objects, all made by the six `permutedims` of a
  held vector in that text: five make an array header and a small object for
  its shape, and the one of a `BitVector` makes a `BitMatrix`. ReactiveKernels
  is asked to keep them from one call to the next. In JAX the update is
  straight-line text in place of a `jax.lax.fori_loop` over the blocks with a
  `jax.lax.cond` in its body. The blocks' numbers can differ from before in
  their last digits (at most 4e-14 relative in double precision in this
  package's test shapes), because a block's sums are now one matrix product.
- The leaf score of a warm-up that adapts its centring allocates 336 bytes
  where it allocated 5,248 (2 cells, 11 candidates, the kernel prepared
  alone). A prepared warm-up window of 7 rounds with adaptive centring
  allocates 43,872 bytes where it allocated 274,736 at `d=2`, and 50,848 where
  306,272 at `d=5` (`test/claims_samplers.jl`). The moments' matrix is set
  side by side from its eight fields with `hcat`, where it was a copy of the
  old matrix with eight columns written into it, and a point is seen from
  every candidate's frame as a column of cells against a row of candidates,
  where six `repeat`s made the long vectors. In native Julia the moments have
  the same bits as before. The 336 bytes are the vector of unit weights
  (`ones` with an element type, for which ReactiveKernels keeps no buffer) and
  one `permutedims`. In JAX eight `.at[].set` writes become one
  `jnp.concatenate`, and the six repeated vectors go; the JAX text agrees with
  the native program within the tests' tolerances. A frame of cells still
  makes the result arrays of its own maps at every call.
- **Breaking:** `moment_update` and `moment_merge` return a matrix whose
  element type is that of its fields and no longer that of `acc` (of `left`).
  Every caller in this package passes one type and gets the matrix it got. A
  caller who passes `acc` in single precision and the observations or
  `new_group` in double got a `Matrix{Float32}` and now gets a
  `Matrix{Float64}`, or a `Matrix{AbstractFloat}` when a row of zero weight
  keeps its old numbers beside updated ones. What to change: pass every
  argument in one element type.
- The score of a chain's states over the grid of scales (`_cdar_scores`) sets
  the states as a column against the candidates as a row, where four `repeat`s
  made the long vectors. In native Julia it hands the moments the same bits
  as before.

### `resolved_procedure`: a source that is no input is held to the type of its example value

- **Breaking:** `resolved_procedure`, `resolved_kernel`, `cpp_source` and
  `cpp_header` refuse an example value of another type for a source that is
  no input of the program. Such a source is one the program assigns before it
  reads it (a name in `locals` when the method is resolved), and the form
  computes it. Until now a source that a call or an assignment gives its
  value had the type of that value whatever its example was, so its example
  was not looked at. The example was already read in three places: for the
  name of a literal, where its type is another than the literal's as written;
  for a reserved slot that takes its layout from no other name; and where a
  store converts what it stores. Now the example's type is declared for every
  such source, and ReactiveKernels refuses the form where a step
  assigns the name a value of another type: a `ProcedureError` that says the
  name "is declared" the example's type, and which step assigns it which
  other. An input was held to its example before and still is, in
  ReactiveKernels' sentence "a name has one type".
  What to change: give the example the type the method computes, or leave the
  example out. A source that is no input needs none.
  A caller meets this in two places:
  - **A hint for a value that an update computes.** `compile_state_transition(...;
    hints=(; name=example))` gives the example of a value whose layout the
    build cannot work out, such as an array that a helper makes from numbers
    alone. Emitting that transition (`resolved_procedure`, `resolved_kernel`,
    `cpp_source`, `cpp_header`) now refuses a hint of another type than the
    update computes.
  - **A step-size search with a start rule of the caller's own.** The search
    computes `adaptation`, and its example is the state of dual averaging
    unless the caller gives one. With `step_size_start=` of another state,
    pass `adaptation=` with a value of that state's type to
    `nuts_step_size_search_kernel`, `nuts_step_size_search_cpp_source`,
    `nuts_step_size_search_cpp_header` and
    `nuts_step_size_search_prototypes`. Without it the emitted search is
    refused: "`adaptation` is declared".
- Not held to an example value: a quantity with a recipe, the index of a loop
  (it has the type of its count), a source that no step assigns, and the
  several results of a kernel under one name where the form keeps them as
  their fields.
- Why: a form takes the inputs of its program and no other. What a method
  keeps as workspace outside its inputs was therefore not checked against the
  caller's examples.

### The Julia driver: a part of a tuple or record at a place that is an input

- Fixed: where a kernel reads a part of a tuple or record at a place that is
  one of its inputs, the Julia driver of a prepared method could write the
  wrong part, without an error. For `pair[i]` it took the place from the
  example the method was prepared with and wrote it for every call. For
  `sides[left]`, where the record has a field with the name of the number
  that gives the place, it wrote that field. This held up to 0.1.93. Such a
  kernel is now handed to ReactiveKernels whole. No kernel of this package
  has either text.

## 0.1.93

Several changes land together. Each has a section of its own below.

### The pinned packages: ReactiveKernels 0.2.267, MutatingFunctions 0.1.13, BayesianRegressionModels 0.3.153, ReactiveKernelsPPL 0.2.138

- Every project and the README install recipe pin ReactiveKernels 0.2.267 in
  place of 0.2.261, and ReactiveKernelMethods requires 0.2.267 or later. Four
  of its repairs reach a user of this package:
  - **Export every bundle again.** A generated `model.py` carries the class
    `PreparedData`. With the class of 0.2.265 and earlier, a fit whose
    prepared data was first read inside a branch or a loop of the compiled
    program stopped with `UnexpectedTracerError`, or, compiled ahead of time,
    with `Computation compiled for 136 inputs but called with 134`. A bundle
    exported before keeps the old class.
  - A `Float32` JAX module that divides integers by a run-time number or
    converts between integer types runs without JAX's 64-bit mode. JAX
    raised an `OverflowError` while tracing it. The ESS and R-hat method below
    needs this.
  - ReactiveKernels 0.2.261 to 0.2.264 evaluated one kind of sum row by row: a
    sum of `normal(m, s).logpdf(y)` cells whose scale varies by row and whose
    cell calls the distribution in a branch. Values were right. It uses its
    statistics again.
  - ReactiveKernels keeps its compiled code when other packages load.
- The root project, `test/logexp` and the README install recipe pin
  MutatingFunctions 0.1.13 in place of 0.1.12. The floor stays at 0.1.10. A
  compiled `sortperm` of floats sorts in its cache and allocates nothing after
  the first call. Long random vectors take up to 1.5 times as long to sort and
  sorted ones up to 4 times, by MutatingFunctions' changelog.
- The test and held-out panel projects pin BayesianRegressionModels 0.3.153 in
  place of 0.3.152 and ReactiveKernelsPPL 0.2.138 in place of 0.2.135. The
  floors stay at 0.3.151 and 0.2.135.

### NUTS: the acceptance rate of a transition is at most 1

- The acceptance rate of a NUTS transition by DynamicHMC's and by Stan's
  rule is at most 1: `acceptance_rate`, and the `acceptance_rates` of a
  segment or a warm-up. It is a mean of probabilities that are summed as
  logarithms, and came out as `1.0000000000000004` where every state of a
  tree of 1,023 was accepted. DynamicHMC limits it at the same place, and its
  dual averaging refuses a rate above 1. No other value changes. Under
  `rule=:blackjax` the rate stays as BlackJAX returns it, without the limit;
  the docstring of `reactive_nuts_method` says so.

### The scheduler: branches after one another without copying what follows them

- `resolve_method` schedules a method with branches after one another without
  copying everything that follows each branch into both of its arms. It still
  copies in three cases, as 0.1.91 does: for a black box, for a field that an
  instruction assigns, and for a read inside a loop. There what follows a
  branch stands in both of its arms, and the first round of a loop stands
  apart from the rounds after it. A method with a loop that no such copy sets
  apart is scheduled entirely as 0.1.91 schedules it.
  Where every path reads a quantity anyway, it is computed earlier: once
  before the branch or loop if that leaves its inputs alone, else at the end
  of the arm or loop body that lacks it. `k` branches that each compute one
  term of a sum read after them give `k + 1` instructions (0.1.91: 5, 14, 34,
  78, 174, 382 for `k` from 1 to 6). `hamiltonian_monte_carlo` without a
  cached density has 21 instructions and 2 call sites of its target where it
  had 28 and 3. The stored programs of the documented samplers in
  `generated/samplers` are unchanged, byte for byte: the Riemannian sampler
  keeps its 470 instructions and 9 black-box call sites, because it has a loop
  that no copy sets apart.
  On every path that returns, the values are those of `run!`, and each
  black-box kernel is called with the same arguments and as often.
- **Breaking:** the order of kernel calls in a scheduled program can differ
  from the order in which `run!` makes them. A quantity with an equation can
  now be computed before an update that does not touch what it is computed
  from, and on a path that ends in an error a kernel can have been called
  that `run!` had not reached. A binding with side effects, such as one that
  logs its calls or draws from a shared generator, can notice. What to
  change: statements stay in the order of the method, so call such a binding
  in a statement (a `Transition`) and not in a quantity's equation, together
  with every kernel it must be ordered against, or pass it what its effect
  depends on as an argument, as the samplers pass their randomness. A test
  that compares the calls of a program with those of `run!` compares them as
  a collection.
- **Breaking:** `resolve_method` refuses, under `cache_mode=:static`, a method
  that 0.1.91 scheduled with a wrong value: one in which a copy of fields
  gives a field the value of another field and leaves behind what the field's
  equation reads, or overwrites something that one of its inputs is computed
  from, and in which no copy of the program can tell the paths apart. 0.1.91
  computed such a field again from its own equation, which gives another
  value. The message names the copy and two ways out: what to change in the
  method (copy the input in the same instruction, or write the overwritten
  quantity in an instruction of its own), or `cache_mode=:auto`, which
  carries a run-time flag. Where a copy of the
  program can tell the paths apart, the method is scheduled and keeps the
  copied value. A copy of a whole phase point (`z0 = copy(z)`) brings those
  inputs and is scheduled as before.
- A pure field whose value always comes from its equation can be computed
  again where some paths arrive with it current, at a read that stands in no
  loop and that only some of the later paths perform. This replaces a copy of
  the program for those paths. After the branch that leaves the field current
  on some paths only, it costs one evaluation more at most for each branch
  that reads the field in one arm, each time the program runs: three branches
  that each read the field in one arm evaluate it three times at most where
  the method evaluates it once. Reading the field before the first of them
  avoids that. A `BlackBoxKernel` is never called an additional time, and this
  rule computes nothing again inside a loop or where every path arrives with
  the field.
- New exported name: `program_notes(program; method=nothing, factor=4)` lists
  what a scheduled program does that its author may want to know: each
  computation made on purpose as above, with its place (`:computed_again`);
  each computation that the strict check reports (`:reported_by_strict`);
  with `method`, that the program has more than `factor` times the
  instructions of its method (`:larger_than_method`); and that the strict
  check could not follow the program to the end (`:not_followed`). A sampler
  transition passes its own method.
- **Changed:** `check_program(program; strict=true)` reports less than in
  0.1.90 and 0.1.91 for the same program, and never something new. It lets
  the computation made on purpose pass and reports every other repeated one:
  in a loop, of a black box, where every path arrives with the quantity, or
  where a path arrives with an assigned value. It decides this for the paths
  that arrive at the instruction and not for the program as a whole. Example:
  the HMC step computes `energy` after its leapfrog loop, where the path with
  no leapfrog step arrives with `energy` current. That instruction was
  reported and now passes, although the program restores `energy` by a copy
  after a rejected proposal: the copy stands later, on no path that arrives.
  The check now keeps paths apart that differ in whether a field holds an
  assigned value, so with `strict=true` it can stop at `limit` on a program
  that it followed to the end before. Without `strict` nothing changes.
- `resolve_method` asks its strict check about every computation it made on
  purpose and schedules the method without those the check reports, for the
  field in the whole method. Three kinds of instruction that the strict check
  reports remain in scheduled programs. Two are rules kept from 0.1.91, known
  defects that compute a pure field again inside a loop: after a loop on a
  Boolean that may make no round, a field that only a round computes is
  computed at the next read, also where a round ran (NUTS computes `velocity`
  so at 2 places in a loop); and a method with a loop that no copy sets apart
  computes a pure field at every read that finds it current on some paths
  only (the Riemannian sampler, at 10 places in loops and 2 outside). None of
  these is a black box, and the numbers are those of 0.1.91. The third is
  rare: if the method cannot be scheduled without a computation that the
  check reports, the program keeps that one evaluation in place of a refusal.
- The strict check has two known false reports. It cannot see what a method
  makes stale with no instruction: an assignment of a quantity to itself
  (`Assign(:x, :x)`), and a copy of fields that reaches a field whose source
  is not current, which leaves the destination stale. The computation that
  follows is needed, and the strict check reports it as repeated. 0.1.90 and
  0.1.91 report the same. The plain check is not affected.
- What both arms of a branch compute last is computed once, after the branch.
  What the instructions before a loop and its body both compute last is
  computed once, at the start of the loop's test, where that test computes
  something already. A test that computes nothing stays empty.
- A loop that a local Boolean runs is left out of the program where that
  Boolean is known to be `false` when the loop is reached, as it is after
  another loop that the same Boolean ran.
- `run_resolved` runs a program with cache flags in which a copy takes a field
  that was never computed: the copy holds nothing, and the flag that travels
  with it says so. `cache_mode=:auto` makes such programs: with a flag, a
  field is copied whether or not it is current. A program without flags
  stops at such a copy with an `UndefRefError`, as before.
- Known limits. Inside a loop a read is never answered by computing a field
  again on purpose, so two shapes of a round with a row of `k` branches are
  still scheduled by copies: a pure equation of what the round writes at its
  end, read only inside the arms (`2(k+1)^2` instructions), and an equation
  over what each arm writes, read before the row and after it (20, 35, 58,
  97, 168, 303 instructions for `k` from 1 to 6). Write such a quantity as a
  stored field that a statement updates.

### The warm-up: four later rules of WarmupHMC, the scale floor of an HSGP cell, and which chains a fit keeps

Three changes land together: four later rules of WarmupHMC in the warm-up, the
scale floor of an HSGP cell in the centring score, and new rules for which
chains a fit keeps. Export every method once for all three and start fits
anew (**Breaking**, at the end). What can differ from 0.1.92 in a seeded fit:
the draws of a warm-up where one of its new rules acts, the step size on a
target that returns a log density of `+Inf`, the control chosen for an HSGP
cell on its floor, and in every fit the set of chains that is kept.

- `warmuphmc_method` has more of the rules that WarmupHMC added after
  0.3.14, each written from WarmupHMC 0.3.54. Each changes the draws of a
  warm-up only where it acts. An exported module has the rules after a new
  export. The line numbers that the comments name are those of WarmupHMC
  0.3.54. The tests need WarmupHMC 0.3.53 or later, now the floor of the test
  environment; for the frames they use, the two versions run the same code.
  - **One-sided limit of the diagonal scale** (WarmupHMC 0.3.20). Where the
    gradients that the halo recorded for a coordinate all have one sign, the
    refit takes `sqrt(2)` over the size of their mean, the standard deviation
    of a Laplace tail with that slope, when that is smaller than
    `sqrt(sd(q) / sd(g))`. Before, such a coordinate always got
    `sqrt(sd(q) / sd(g))`, from a spread of gradients that came from roundoff or
    slight curvature. A coordinate whose positions did not move, and one whose
    estimate is not usable, are refitted as before. The halo keeps two counts
    per coordinate for the limit, `halo_above_g` and `halo_below_g`.
  - **Rising log-density gate** (0.3.31). `warmuphmc_prototype` takes
    `max_log_density_rise`, 50 by default and `Inf` for off. The gate is read
    when a chain has its `n_draws` draws, if these are four or more and the
    divergence gate does not restart the chain. The chain then restarts its
    warm-up where it is when the log density of the draws rises by more than
    this from the mean of their first half to the mean of their second, in
    units of `sqrt(dimension / 2)`. It does so at most twice. After that it
    returns its draws and its state says `still_rising`, where WarmupHMC
    warns. `rising_restarts` counts the restarts. `run_fits` reports both for
    each chain of a module that carries them. A chain that did not finish its
    warm-up reports `still_rising` as false without having been judged.
  - **Round-trip check of a centring update** (0.3.19). A centring update moves
    the halo's rows and the current point into the new frame. It is now refused
    when the model coordinates of a row or of the point do not come back from
    that frame within `sqrt(eps)`, absolutely or relative to the coordinate.
    Before, only a moved value that was not finite refused it. A refused update
    counts in `centering_rejections`, and the chain keeps its controls.
  - **Centring part of the restart test** (0.3.44, as 0.3.54 runs it).
    `warmuphmc_prototype` takes `centering_restart_gap`, 0.1 by default and
    `Inf` for off. Under `centering=:adapt` a window whose scales fit restarts
    anyway when the control of a pair cell scores worse than the cell's best
    candidate by more than this, so that the restart can move the control.
    The window that returns the draws is not tested. A cell is tested only
    while its control is one of the eleven candidates `0:0.1:1` and that
    candidate has a finite score: a cell that starts at `control=[0.55]` is
    not tested until a restart has selected a candidate for it.
    `centering_restarts` counts these restarts, and `run_fits` reports the
    count for each chain of a module that carries it. WarmupHMC leaves the
    test out for a model with a window selection plan. This package has no
    such plan, so every frame with pair cells is tested, and the states of a
    level walk are not.
- The step-size search of `warmuphmc_method` and the `:dynamichmc` search of
  `nuts_step_size_search_method` read a trial step that ends at a log density
  of `+Inf` as failed. DynamicHMC does: its `evaluate_ℓ` replaces every log
  density that is not finite by `-Inf`. Before, such a trial counted as a
  perfect step, and the search doubled where DynamicHMC halves. A target that
  never returns `+Inf` gets the step size it got before. The tree has read
  `+Inf` this way since 0.1.91. The `:prewarmuphmc` search is unchanged,
  because PreWarmupHMC's `first_step_size` passes such a trial too.
- Stated and tested, and not changed: a window of `warmuphmc_method` whose
  halo holds fewer than two leaves restarts. WarmupHMC does not restart there,
  because OnlineStats reports a variance of 1 below two observations. The
  smallest case is `recording_target=1`. The documentation of
  `warmuphmc_method` now lists the known differences from WarmupHMC 0.3.14 in
  the rules the method has: this one, the statistics of the online halo, and
  the end of a chain at `max_windows` or at the end of its step-size search.
- An exported warm-up records `max_log_density_rise` in the settings of its
  `export.json`, and `centering_restart_gap` where it adapts its centring. A
  threshold of `Inf` is written as `"inf"`.
- An HSGP cell on its scale floor is scored as BayesianRegressionModels scores
  it. Where the cell's spectral log scale is at or below -110, the leaf score
  gives every candidate the non-centred frame, with scale 1 and location 0:
  the cell's innovation, the gradient with respect to it and no change in
  log-Jacobian. A cell that stays on the floor for a window then has equal
  losses for all candidates, bit for bit, and once more than two trajectories
  have scored it in the window the selection keeps the first one, `c = 0`.
  Before, the losses of a cell near -150 tied only up to rounding and rounding
  chose the control; a control above 0 chosen that way is a funnel once the
  length scale shortens. The rule holds for basis weights and for the levels
  of a grouped term, in a plain frame and in a level frame. The tests check
  basis weights in both frames and grouped levels in a plain frame, natively
  and in emitted JAX. No other emitted target is tested.
- The rule has a limit in single precision. The innovation `x / s^c` needs
  `c * |log scale|` below 88.7, the log of the largest `Float32`. A cell at
  -150 with a control of 0.6 or more, or at -110 with a control of 0.9 or
  more, gets an infinite innovation: none of its losses is finite, and it
  keeps its control instead of going to 0. Its sampler coordinate and the
  gradient there leave the `Float32` range at the same point, so no score can
  do better. Double precision has no such limit.
- What changes for a user: the control an adaptive warm-up selects for an HSGP
  cell with a collapsed scale, in fits exported with
  `warmuphmc=(; centering=:adapt)` and in any warm-up given
  `warmuphmc_method(; centering=k)`. The sampled distribution is the same. The
  map, its Jacobian and the geometry keep the floored scale, and a cell above
  -110 is scored with the same numbers as before.
- `centering_kernels` and `brm_centering_kernels` now return a leaf score as
  `score` for every frame with HSGP cells, also where every block has one
  cell; it was `nothing` there. A frame written by hand for HSGP cells needs
  that score: with `score=nothing` its cells are scored without the rule.
- **The set of chains a seeded fit keeps can change.** The rules for leaving a
  chain out are those of WarmupHMC 0.3.53's completion quorum
  (`_judge_masses!`, `_low_mass`, `_judge_warming!`). These rules change no
  draw of a chain that finishes; the warm-up's rules above do, where they act.
  - The error of a chain's score is WarmupHMC's block jackknife
    (`_mass_jackknife`) on 16 equal blocks of the chain's `n_draws` draws and on
    the 8 pairs of neighbouring blocks. It replaces the batch-means error of
    the mean log density, which left the log volume's error out. A level counts
    where at least 8 of its blocks hold draws and the blocks are at least the
    square root of the number of draws wide, both as in WarmupHMC, and at least
    two correlation times of the log density. So in a finished chain the pairs
    count from 64 draws and the single blocks from 256. The error is the larger
    of the levels that count, and a chain has none while no level counts.
  - The width is the average of the blocks that hold draws. In a finished
    chain every block has it; WarmupHMC scores no other. The last block of a
    chain that still samples can be far narrower: with `n_draws = 1000` and 440
    draws the eighth block holds 3 draws, and the chain has an error.
  - **A chain can have an error here and none in WarmupHMC.** WarmupHMC sizes
    its blocks from the largest of three correlation times: the log density's,
    that of the volume's fluctuation at each draw, and that of their sum. Here
    the width is tested against the log density's alone, because the blocks do
    not hold the variance of the other two over the draws. A chain whose log
    density mixes quickly while its coordinates mix slowly has an error here,
    from blocks that are too narrow, where WarmupHMC reads it at its ceiling.
    Where both have an error, the tests find them within a factor of three.
  - A chain without an error is read at its ceiling (`_log_mass_estimate`'s),
    the highest score any weighting of its draws can reach. It is left out when
    the reference, 4 of the reference's errors low, is still more than 25 nats
    above that. Before, a chain without an error could not be left out for its
    score.
  - Scores are judged again at every pass until the fit settles. The reference
    is the highest score that has an error. A chain left out for its score can
    come back, and an admitted chain can be left out. Before, a chain's first
    comparison was final.
  - A chain that still runs is left out when its step size at each of its
    last two window ends is below the median of its siblings by
    `stuck_stepsize_ratio * warmup_stepsize_margin` (100). Its state and its
    counters stay as they are from then on. The fit no longer waits for it:
    `run_fits` gives its lane to the next chain at the same pass. Natively
    such a chain evaluates nothing more. In a batched JAX round that keeps its
    lane, the lane still computes and the result is dropped.
  - A chain left out for its score still counts as a step-size reference.
  - **A chain that was just left out for its step size is no reference of the
    others.** Chains that come up for a step-size verdict in the same pass are
    judged together, and then again without the ones just left out, until
    nobody more is left out. Until 0.1.92 they were all judged against the same
    siblings, so two collapsed chains that ended in one pass could shield a
    third: with step sizes of 1e-6, 0.06, 1, 1 and 1e-6 the 0.06 chain was
    kept, against a median of 0.5, and is now left out against a median of 1.
    The verdict does not depend on the order of the chains. It is WarmupHMC's
    when its slots come in ascending order of the step size that is judged.
    WarmupHMC judges in the order of its slots and can keep such a chain when
    its slot comes first. A running chain whose window steps collapsed while
    its own step size did not still counts as a sibling in the pass that
    leaves it out; there the two can differ.
  - The median step size of a chain's siblings is read from one sort of the
    step sizes, no longer found by bisection of their logarithms. A verdict
    can differ only where a step size lies within the bisection's last digit
    of its threshold. The emitted JAX admission needs ReactiveKernels 0.2.261
    or later, which translates the sort.
  - A chain that still runs can be the reference of a score once it has an
    error. WarmupHMC compares finished chains only; `running_reference=false`
    does the same.
- `CHAIN_VERDICT_DEFAULTS` and `CHAIN_SCORE_DEFAULTS` name every constant of
  the verdict and of the score. `run!`, `quorum_state` and Python's
  `quorum_thresholds` take `log_mass_gap_standard_errors`,
  `warmup_stepsize_margin` and `running_reference` beside the three thresholds
  they had. `WarmupHMCBundle(thresholds=...)` takes them by name in a dict, or
  in `quorum_thresholds`' order.
- A chain sums its draws up in blocks once per round, on the device, and the
  score, its error and its ceiling follow from the blocks. The host keeps no
  running sums. A replica-exchange ladder's cold chain is scored by the same
  emitted kernels (`replica_kernels.py`: `blocks`, `mass`, `summary`, and the
  constants as `SCORE`).
- `run_fits` reports the quorum's time apart from the rounds'. In a batch's
  `timing`, `judge` is the reading of the chains' summary rows and `admission`
  the verdicts; `device` held both and now holds the rounds alone.
  `ADMISSION_DEVICE` in `python/rkm_lanes.py` names the device the admission
  is compiled for and runs on. It is `"cpu"`, also where the rounds run on a
  GPU: `benchmark/admission/admit_time.jl` times the admission on the default
  device and on the CPU, and with one fit per batch in `Float64` a call on the
  CPU was 5 to 29 times faster than on an RTX 5060 Ti at 4, 64 and 1,024
  chains, in the median of 20 calls (`benchmark/admission/receipts`). A batch
  of many fits and `Float32` were not measured. `None` gives JAX's default
  device, and a card can be named `"gpu"` or `"cuda"`: a dense bundle's
  admission is compiled with the options of the device's platform under
  either name. A process whose `JAX_PLATFORMS` names no `cpu` has no CPU
  device: it is refused before its first round, with a message that names
  both remedies, `cpu` in `JAX_PLATFORMS` or `ADMISSION_DEVICE = None`.
- For an odd `n_draws` the middle draw counts in the second half of the
  correction for slow mixing. WarmupHMC leaves it out of both halves, so the
  two scores differ there. At 1,000 coordinates and 1,001 draws that is about
  0.02 nats for independent draws. A chain that mixes slowly scores lower
  here, by 0.14 nats on average at a correlation time of 125 draws and by 0.2
  at 400; a random walk's average is `d / (2n)`, 0.5 nats at these sizes. None
  of these is a bound. One coordinate differs by about `(z^2 - 1) / (2n)`,
  where `z` is the middle draw's distance from the mean of the second half in
  its standard deviations: `4 / n` for a middle draw three standard deviations
  out. The blocks do not hold the middle draw apart, so the halves cannot
  leave it out. An even `n_draws` has no such difference.
- **Breaking:** export every method again, and start fits anew. A module
  exported by 0.1.92 or earlier must not run with this runtime: its summaries
  read host sums that nothing writes any more. An export does not record the
  version that wrote it, so such a module is not refused by name. Its first
  fit fails on a name or a shape that does not fit: its summary rows have six
  columns where the runner keeps nine. A checkpoint written by 0.1.92 or
  earlier cannot be resumed: `run_fits(..., resume=True)` refuses it with
  "restart identity mismatch".
  - A chain's state has `block_means`, `block_squares`, `block_range`,
    `density_means`, `density_squares`, `density_max`, `mass_min_blocks`,
    `mass_block_ratio`, `mass_growth_cap`, `window_step` and
    `previous_window_step` in place of `sample_moments`, `density_sum`,
    `mass_prefix`, `mass_prefix_count` and `trace_prefix`. That is 28 more
    numbers per coordinate.
  - A summary row has nine columns: after the six it had, the ceiling of the
    log mass and the step sizes at the chain's last two window ends. The
    threshold vector has six entries, in `CHAIN_VERDICT_DEFAULTS`' order.
- A warm-up carries 145 quantities from round to round, and 164 where it
  adapts its centring; in 0.1.92 it carried 130 and 142. Twenty are new: the
  six blocks of a chain's draws and the three constants of its score, the
  seven of the rising gate, the two counts of the recorded gradients above and
  below zero, and the step sizes at the last two window ends. Five are gone:
  `sample_moments`, `density_sum`, `mass_prefix`, `mass_prefix_count` and
  `trace_prefix`. A warm-up that adapts its centring has seven more new ones:
  the same two counts for the halo it moves into a new frame, the round trip's
  tolerance, the threshold and the tolerance of its restart test, the gap that
  test reads and its count of restarts. The dense method carries 97 where it
  carried 102: the same five are gone.
- The prepared Julia form of a warm-up window (`prepare_julia`) allocates what
  it did in 0.1.92 where the centring is fixed: 320 bytes in 2 dimensions and
  384 in 5, in a window of 7 rounds on Julia 1.10.12. These are four arrays of
  the dimension's size, made where the window's running sums are emptied. With
  adaptive centring the window allocates 296,704 and 332,336 bytes, where the
  table of 0.1.92 held 296,864 and 332,640. The counts of the gradients above
  and below zero are emptied and replaced without a new array. The Julia
  driver passes three more of a warm-up's quantities on whole, and four where
  the centring adapts: `block_means` (its kernel has six results), `stopped`
  (it reads one entry of the verdict), `log_density_rise` (it reads the length
  of the position) and `centering_gap` (it loops over the candidates). The JAX
  emitter passes on the same ones, and `row_returns` where the centring
  adapts. `test/claims_samplers.jl` records them with the reason for each. Its
  six rows of Riemannian HMC are lowered to what is measured, 448 to 17,824
  bytes where they held 624 to 28,736; 0.1.92 measures the same six numbers.
  - A chain's `mass` has three entries, the score, its error and its ceiling,
    where it had the first two.
  - A stored trace block has no `prefix` field. `rkm_trace.PrefixIndex` is
    `TraceIndex`, which checks that a chain's stored blocks continue each
    other and has no `endpoints`. Its `check` keeps the refusal that
    `endpoints` made at every round, before a chain is judged: a chain whose
    state holds another number of draws of its current epoch than its stored
    blocks stops the fit with "trace does not match the carry's current
    epoch". `rkm_jax.STREAM_MOMENTS` is gone.
  - `replica_kernels.py` has no `record_counts`.

### Diagnostics: the ESS and R-hat method, a stable order, and `Float32` values

It needs ReactiveKernels 0.2.267: a stable `sortperm` is translated to JAX
from 0.2.258, and the method's JAX module for `Float32` runs without JAX's
64-bit mode from 0.2.267.

- New public API: `ess_rhat_method(; draws, counted, n)` is the look at saved
  draws as a method. It returns a `SamplerTransition` with the inputs `draws`,
  `counted` and `n` and the outputs `ess_bulk`, `ess_tail`, `rhat` and
  `finite`, the four results of `worst_ess_rhat`. `draws` and `counted` are
  examples: the method is for their sizes and for the element type of `draws`.
  `run!` interprets it, `prepare_julia` and `transition!` run it as compiled
  Julia, and `jax_source`, `cpp_source` and `cpp_header` emit it. Its update is
  empty: every output is a field of the state, computed from the values of the
  call.
- The kernel `ess_rhat_point` is public: documented, not exported, reached as
  `ReactiveKernelMethods.ess_rhat_point`. It is the state of that method. A
  state of your own can hold it under a name in its equations,
  `look = ess_rhat_point(draws, counted, n)`, and read `look.rhat`; the fields
  are computed again only after `draws`, `counted` or `n` changed.
  `compile_state_transition` of such a state needs the hint
  `hints = (; look = (; got = (0.0, 0.0, 0.0, true)))`: `got` is the kernel's
  field with the four results, and a call of a function that takes arrays
  gives a state no layout. A state that calls `worst_ess_rhat` in an equation
  of its own gives the hint under its own name,
  `hints = (; look = (0.0, 0.0, 0.0, true))`. In 0.1.90 the kernel was defined
  without a docstring.
- `benchmark/diagnostics/time.jl` times the method as compiled Julia beside
  MCMCDiagnosticTools on the same draws (4 chains of 1,000 draws in 100
  coordinates), and `benchmark/diagnostics/time_jax.py` times its JAX modules
  for `Float64` and `Float32`.
- For PreWarmupHMC: `online_ess_method(d, C, capacity)` is
  `ess_rhat_method(; draws=zeros(d, capacity * C), counted=fill(true, C))`, and
  `ESS_OUTPUTS` are the method's outputs in the same order.
- `test/diagnostics.jl` holds the method to the recorded values of numpyro:
  interpreted, as compiled Julia, and as the JAX, C++ and wasm32 programs of
  the method, on the cases the kernel is held to.
- **Breaking** for a documented name that is not exported:
  `ReactiveKernelMethods.heap_sortperm` is removed, and
  `ReactiveKernelMethods.prefix_sortperm(v, n)` takes its place with the same
  arguments. It is the stable order of `v[1:n]`: `sortperm` of a copy in which
  every entry after `n` is NaN. Equal values keep the order they have in `v`,
  and `-0.0` and `0.0` count as equal. The entries of the result after `n` are
  the remaining indices, where the heap sort left zeros.
- What changes with it: values without ties give the same order as before, so
  every result is the same. ESS, R-hat, ranks and quantiles do not depend on
  the order of equal values. `psis_log_weights` does: of several draws with
  equal ratios the earlier draw now receives the smaller smoothed weight, and
  of a tie across the start of the tail the later draws are smoothed. Before,
  that followed the heap sort and was not defined. The Pareto shape and the
  weights as a set are unchanged.
- `psis_log_weights` is held to a recorded case with tied ratios
  (`test/psis_ties_reference.jl`: 60 ratios with 24 different values, ties at
  the start of the tail, inside it and at the largest ratio), draw by draw,
  natively and on each target. The Pareto shape and the weights are
  arviz-stats 1.3.3's. Which of several draws with equal ratios receives which
  smoothed weight is not defined there, because numpy's `argsort` is not
  stable. The file records the rule of a stable sort, which is the rule above.
  `test/psis_ties_reference.py` wrote the file and checks the rule in two ways.
- `Float32` values: the draws, the normal scores and the log ratios may be
  `Float32`. In Julia every function computes in `Float64` and gives the
  result of the same values as `Float64`. For that, `linear_quantile` and
  `coordinate_ess_rhat` now make the two values they mix a `Float64` first
  (`1.0 * v[o[i]]`, four reads in all); before, a `Float32` vector given to
  either was mixed in single precision.
- `ess_rhat_method` takes `Float32` example draws. Its Julia forms compute in
  `Float64`. Its `jax_source` is then a module for `Float32`, in which every
  float is single precision; `float_type = Float64` gives the other module.
  The module for `Float32` runs without JAX's 64-bit mode, as the PSIS
  kernel's does. With that mode on its floats stay single precision, and `n`
  has to be a 64-bit integer.
- `test/diagnostics.jl` holds `Float32` values to this package's `Float64`
  result for the same values, at the tolerances of the recorded cases (1e-9
  and 1e-12): the functions, their parts, the kernels and the method in
  Julia, the kernels as C++, and the kernels as JAX modules for `Float64`.
  The JAX modules for `Float32` are held within 1e-3, and the test logs their
  largest distance: the PSIS kernel's (`float_type = Float32`) and the
  method's in a process without JAX's 64-bit mode, where no module may raise,
  and the method's with that mode on too. Not covered for `Float32`: wasm32,
  and the method as C++.

### `export_brm_method` exports a model without centring cells as a fixed dense method

- `export_brm_method(dir, rk; kind=:fixed_dense)` (`examples/brm_export.jl`)
  exports a BRM model without centring cells, as `kind=:warmuphmc` already
  did. It stopped with `ArgumentError: the centering plan has no cells`. The
  dense method samples the model's own coordinates, so for such a model the
  export builds no centring kernels: `indices` and `cells` are empty, and the
  native checkpoint compares the gradient with central differences in the
  model's own coordinates. Its `check` has an empty `control`, equal `point`
  and `model_point`, and no `log_jacobian`, `map_max_error` or
  `jacobian_error`. A model with cells exports as before.

### `benchmark/nuts`: the comparison with DynamicHMC and AdvancedHMC no longer charges RKM for its adapter

Only `benchmark/nuts` changes. The package and its public API do not.

- `benchmark/nuts/candidate.jl` hands the target to the emitted kernel in the
  comparison with DynamicHMC and AdvancedHMC. Its closure assigned the target's
  value and gradient to two variables that the enclosing function assigns as
  well. Julia boxed both, so every gradient evaluation put one number on the
  heap and the kernel received a result of unknown type. The two reference
  samplers do not pass through this adapter and did not pay for it. The closure
  now has names of its own.
- The comparison's rows that were measured through the old adapter move by
  these factors; `benchmark/nuts/receipts/speed-0.1.91/README.md` says which
  of its tables those are. With the
  corrected adapter RKM 0.1.91 evaluates 1.28 [1.11, 1.43] times as many
  gradients per second on the 8-dimensional Gaussian, 1.48 [1.17, 1.60] times
  on the AR(1) target and 1.10 [1.03, 1.22] times on the 50-dimensional
  Gaussian. That is 90 to 150 ns per gradient evaluation, and it is outside the
  run's interval on all three targets. Measured on strato2 on one core, both
  adapters in one process, 9 seeds of 20,000 transitions, paired by seed, with
  95 % intervals.
- In that run 0.1.91 stood at 2.51 [2.35, 2.74], 2.17 [1.95, 2.39] and
  2.50 [2.31, 2.59] against DynamicHMC and at 1.87 [1.71, 2.01],
  1.55 [1.33, 1.66] and 2.17 [2.11, 2.28] against AdvancedHMC. Through the old
  adapter it stood at 2.03, 1.60 and 2.20, and at 1.40, 1.10 and 1.99. The
  ratio to the reference samplers also rises with the load of the machine: an
  earlier run on the same host at a lower load gave 1.53, 1.57 and 1.61 against
  DynamicHMC through the old adapter. Time both adapters in one process to
  compare them.
- RKM's allocations per transition in the comparison fall from 29.3, 23.3 and
  30.0 to 14.6, 11.6 and 15.0, one per gradient evaluation. That one remains
  and is the target's: the comparison's targets return a new gradient vector at
  every call, and all three samplers pay for it. The emitted kernel itself
  allocates nothing.
- Receipts and tables: `benchmark/nuts/receipts/speed-0.1.91`. The drivers
  that measured them are described in `benchmark/nuts/README.md`
  (`speed_native.jl` takes `Name=<tree>=<adapter.jl>` to time a second adapter
  in the same process).

### An installed package holds the builders of a first NUTS compiled

No function changes what it returns. The package image of an installed package
is larger and takes longer to build, and a first NUTS in a fresh process no
longer compiles the builders.

- `src/precompile.jl` has a second precompile workload. On a small closed
  target with a fixed key it builds the NUTS method, resolves it, prepares its
  compiled driver and runs one transition under both stopping rules, emits the
  JAX text of NUTS with a diagonal and a dense metric, prepares and runs one
  adapting segment, and builds the warm-up method with its JAX text. It needs
  no Python, writes no file and empties the one table it fills.
  `nuts_segment_kernel` is not in it: a kernel made from a method evaluates
  into a module of its own, which Julia refuses while it builds an image.
- **Times in a fresh process, before and after** (strato2, one core of an
  8-core AMD EPYC-Milan, Julia 1.10.12, ReactiveKernels at `540f2f5`; the load
  average was 9 to 13 for "before" and 5 to 10 for "after"):

  | First use | Before | After |
  | :-- | --: | --: |
  | `using`, then a NUTS method, its program, its driver and one transition | 20.3 s | 5.7 s |
  | An adapting segment: method, program, driver and the first segment, after `using` | 24.6 s | 2.0 s |
  | The JAX text of NUTS, after `using` | 68.8 s | 1.9 s |
  | The warm-up method and its JAX text, after `using` | 108.0 s | 3.0 s |
  | `using ReactiveKernelMethods` alone | 1.7 s | 2.6 s |

  In the job that measured "after", the image without the workload took
  17.4 s for the first row. Loading the package takes 0.8 s longer in every
  session, also in one that never samples.
- **The build of the package image** takes 428 CPU seconds with the workload
  and 97 without it, on the same core. The image file grows from 66 MB to
  209 MB. The workload without the segment and the warm-up method took 257
  CPU seconds and 140 MB, and left the first segment at 14.6 s and the
  warm-up method with its text at 116 s.
- **Where it runs.** The package's preference `nuts_workload` decides: `true`
  runs the workload, `false` leaves it out. Where no environment sets it, an
  installed package runs it and a git checkout does not, so that editing the
  source does not cost the long build after every change. `Pkg.develop` of the
  package counts as a checkout. The root, test and documentation projects of
  the repository set `nuts_workload = false`. Julia keeps one image for each
  value. `test/precompile_consumer/runtests.jl` builds the image with the
  workload on and checks the rule, and is the only test that does. A first use
  timed in a checkout is not a user's: time it with `nuts_workload = true`. The
  README says the same under "Install" and "Development".
- The small workload of 0.1.68, which holds the builder of a first compiled
  driver, runs as before in every build, a checkout's included.
  PrecompileTools' preference `precompile_workload` still switches every
  workload of the package off when it is `false`; this package gives it no
  other meaning.
- Preferences is a new direct dependency, for reading `nuts_workload`. It was
  an indirect one through PrecompileTools.
- **A package that adds methods can undo part of it.** With JSON 1.14 loaded
  before the first text, that text took 14.7 s where the image alone needed
  1.9 s: JSON defines `foreach` for its own types, and Julia then drops the
  compiled functions that called `foreach` on a value of unknown type, with
  their callers. Most of them are in ReactiveKernels' JAX printer.
- `benchmark/nuts/trace_first_use.jl` says how much of a first use is type
  inference and how much is code generation, for this package, for
  ReactiveKernels and for other code, and what loading a named package drops
  from the image. `benchmark/nuts/emit_jax.jl` loads JSON after its last
  stage, where it loaded it before the first text and so timed JSON's effect
  on the image as well. The runs are in
  `benchmark/nuts/receipts/precompile-workload`.

### Other packages' methods drop none of this package's own compiled code

No function changes what it returns: the tracked sampler programs match on
this version's tree, and on 0.1.91, where the repair was made, the JAX texts
of NUTS and of the warm-up module were the same bytes before and after.

- **What was wrong.** A package that defines a method of a Base function for
  its own type makes Julia drop, from this package's image, every compiled
  function that called that function on a value of unknown type, and every
  function that calls one of those. The session compiles them again. JSON
  does this with `foreach`, SparseArrays with `eltype`, StaticArrays, LLVM
  and CategoricalArrays with `convert`, CategoricalArrays with `similar`,
  DataStructures with `zip`.
- **What changed.** Functions of the `@kernel` lowering, of the program
  builders, of the scheduler and of the Julia and JAX emitters made such a
  call themselves or reached one through Base alone. 26 places now state the
  type they work on: 10 typed comprehensions, 7 times `eltype(typeof(x))`
  for `eltype(x)`, 4 type assertions, a typed literal and the argument
  types of 4 functions. 8 are a loop into a typed vector, 6 of them where a
  `do` block was mapped. The constructors of `JAXBinding` and `Sequence`
  take whatever their caller has and convert it at run time (`_field` in
  `src/bindings.jl`, 3 fields).
- **The test.** `test/image_invalidation.jl` loads the image alone in a fresh
  process, reads the compiled callers of every function before anything is
  dropped, defines 15 such methods for types of its own and follows the
  callers from each call a method matches. It fails for a call of this
  package's own making. A function that is dropped through another package
  is printed and counted, and the repair is that package's. The compiler's
  record of each definition checks the reading: it must name no function of
  this package that the callers did not lead to. A first version read that
  record alone; it names each dropped function once, under the first call
  that reached it, and so hid calls behind others.
  `test/precompile_consumer/runtests.jl` runs the test once more on the image
  with the precompile workload.
- **What is measured on this version's tree** (`1c984a0`: the stack of 0.1.93
  at `e638001` with ReactiveKernels 0.2.267, and this repair; a checkout's
  image, strato2, one core). The 15 methods drop 6 functions from the image,
  none of them through a call of this package's own making; 8 calls of this
  package go into functions that are dropped through ReactiveKernels
  (`KernelSpec`, `update_in_place`). `test/sampler_programs.jl` passes there
  against the stored programs that the stack recorded without this repair.
  When the repair first met this tree (`a447980`), one call of this
  package's own was left, in `_uncopied_inputs` of the scheduler, which the
  checker reached with a graph of unknown type: 39 functions dropped, 1 call
  of its own, 8 through ReactiveKernels. Six test files ran on that tree
  with their JAX modules run under Python (`julia.jl`, `resolve_method.jl`,
  `resolved_jax.jl`, `update_syntax.jl`, `kernel_methods.jl`,
  `sampler_programs.jl`): 10,653 assertions pass, and one fails for the two
  stored texts of the one-step NUTS, which the stack had not recorded again
  then. The image with the NUTS workload was not built on this tree; the
  consumer check builds it and runs the test on it. The runs are run 7 in
  `benchmark/nuts/receipts/precompile-workload`.
- **What was measured on 0.1.91 with ReactiveKernels `540f2f5`,** where the
  repair was made (strato2, one core, both images built from each source).
  Calls of this package's own making that the 15 methods match: 66 in 25
  functions before and 3 in 2 functions after, in the image with the
  workload; 45 in 17 and the same 3 in 2 in a checkout's image. Those 3 were
  a third call in `_src_math`, and one in `_lower_return!` that the repair
  itself made visible, because a call with one typed argument matches few
  enough methods for the compiler to record it. They were repaired without
  a build there, and the test on this version's tree no longer lists them.
  Loading JSON after the package dropped 7 functions of this package before
  and none after. The image with the workload was 202 MB, 7 MB less. A first
  JAX text with JSON loaded before it took 15 to 17 s there, where the image
  alone needed 2 s, because the functions JSON dropped were in
  ReactiveKernels' JAX printer, and 809 compiled calls of this package went
  into functions dropped through ReactiveKernels. Neither is measured again
  on this version's tree.
- **Building a method** took as long as before within what the host let
  measure, on 0.1.91: the least of five in a warm session went from 0.051 to
  0.054 s for a NUTS method and from 0.100 to 0.117 s for a warm-up method,
  with a spread of a factor of two inside each run and more jobs beside the
  second. The two JAX texts went from 0.019 to 0.031 s and from 0.28 to 0.38 s
  there; a second text in the session that emits the modules went from 0.105
  to 0.108 s and from 0.37 to 0.32 s. `benchmark/nuts/time_builders.jl` times
  them and prints a hash of each text.

### A method as ReactiveKernels' structured form, and the one kernel built from it

`resolved_procedure` is new. `resolved_kernel` and what is built on it
(`cpp_source`, `cpp_header`, the NUTS kernels, the C++ and wasm sources) now
come from that form. `prepare_julia` and the JAX emitter are unchanged. Five
refusals are new; they are the lines marked **Breaking** below.

- `resolved_procedure(program, prototypes; bindings, outputs, output_names)`
  is new and exported, also for a compiled transition. It returns a resolved
  method as ReactiveKernels' structured method form
  (`ReactiveKernels.Procedures.Procedure`) with the map from the method's
  names to the names in it: one step for each instruction, the method's
  kernels as callees, indexed storage as slice steps, and every black box
  without a kernel binding as an open call. ReactiveKernels cuts such a
  method at its open calls, runs it for many chains and prints it for each
  target.
- `resolved_kernel` is built from that form: it is
  `ReactiveKernels.KernelSpec` of the procedure after
  `Procedures.update_in_place`. `cpp_source`, `cpp_header`, the NUTS kernels
  and the C++ and wasm sources follow. Arguments, ports, record fields and
  results are unchanged by position, and by name where the name is a plain
  identifier; a **Breaking** entry below says what another name becomes. The
  package no longer prints a kernel text and evaluates it, and
  ReactiveKernels decides which arrays are written in place.
- A kernel is prepared as a callee of the form once, at its first use, and
  keeps it (`PureKernel` has a field for it). Until ReactiveKernels takes a
  kernel that is prepared already, that is one preparation and one inference
  more for each kernel object than before, and a kernel holds two prepared
  kernels while it lives.
- The precompile workload builds one small closed method as a kernel. The
  call is in the workload that was there before this version, so it runs
  where that one runs: in an installed package, and in a checkout whose
  environment does not set `precompile_workload` to `false`. It added about
  6 s of CPU time to a build of 108 s (strato2, one CPU, a load of 9 to 12,
  ReactiveKernels 0.2.261, one measurement each). With it in the image, the
  first `resolved_kernel` of NUTS in a fresh process took 6.4 s; the time
  without it was not measured.
- **`resolved_procedure` is not an allocation-free route.** One warm
  transition at 10 dimensions, measured with ReactiveKernels 0.2.261 and not
  at this version's pin of 0.2.267: through
  `ReactiveKernels.prepare_nonallocating` of the procedure, HMC with 16 steps
  allocates nothing, and NUTS at depth 6 allocates 1,394 times (740,112
  bytes). That is more than the kernel of `resolved_kernel` allocates for the
  same NUTS, prepared by `prepare` or by `prepare_nonallocating` with example
  values: 252 allocations (37,488 bytes); HMC has 114 (16,416 bytes) there.
  The zero-byte claims of this package are those of `prepare_julia`, which
  this change does not touch.
- Several results that a method keeps under one name and reads only through
  their fields, such as a target's value and gradient, are separate values in
  the kernel. A tuple is built only where the method reads the joint as one
  value, or reads a field into an array that it then updates by slices.
- `resolved_kernel` lowers a `MappedKernel`, which it refused: the kernel
  runs it as a loop over the slices on every target. A mapped kernel that
  keeps several results as one tuple is lowered for native Julia only.
- The emitted C++ names its locals as the method does, where they were
  `value_<k>`. Record fields are unchanged by position, and by name where
  the name is a plain identifier.
- **Breaking:** `resolved_kernel` refuses an input named `callee_<k>`; rename
  it. Inputs named `value_<k>`, `temporary_<k>` and `child_<k>` are accepted
  now. An input whose name is no plain identifier has the port name that
  `resolved_procedure` returns for it under `names`; by position nothing
  changes.
- **Breaking:** a name has one type in the kernel. `total = 0` followed by a
  `Float64` value for `total` is refused ("a name has one type"): write
  `0.0`, or give `total` an example value.
- **Breaking:** a store writes a value of the type of the array's entries.
  Real numbers that go into floating-point entries of another type are
  converted first, a number stored in a vector and a row, a column or any
  other slice (`bank[i, :] = row` with `Float64` entries and a `Float32`
  row), where the example values of the array and of what is stored are
  given, as a compiled transition gives them. Still refused, where 0.1.91
  let Julia convert at run time: a store of another type into integer or
  Boolean entries (`counts[i] = 2.0` with `Int` entries), and any store of
  another type in a hand-built program that gives no example value for one
  of the two names ("in an entry of", "in a slice of"). Convert the value in
  a kernel, or give both example values.
- **Breaking:** the result of a kernel needs one concrete type for the types
  of its arguments ("is not one concrete type"). Make the kernel type-stable.
- **Breaking:** more than eight results of a kernel under one name that is
  read as one value are refused. Read them through their fields, or give
  each its own name.

## 0.1.92

- Every project and the README install recipe pin ReactiveKernels 0.2.261 in
  place of 0.2.242, and ReactiveKernelMethods requires 0.2.261 or later in
  place of 0.2.238. With an older ReactiveKernels, `resolved_kernel`,
  `cpp_source` and the wasm sources can give a wrong result without an error
  for a target kernel that declares a type (the last entry below). The floor
  lets Pkg refuse that pair. The samplers and warm-ups of this package needed
  no change, and no stored sampler program differs.
- **Breaking, in a kernel of your own, from ReactiveKernels 0.2.261:** a
  kernel with several results that another kernel calls gives a named tuple.
  `p[2]` and `(a, b) = pair(x)` work as before. A comparison with a plain
  tuple is false, and the result takes no broadcast and no range; declare
  `p::Tuple{Float64,Float64} = pair(x)` where a tuple is needed. `jax_source`
  now refuses three kinds of store that it lost without an error before: a
  write to a local from inside a comprehension, a store into a view, a reshape
  or a field of an array, and a helper that writes such an argument.
  ReactiveKernels' changelog for 0.2.243 to 0.2.261 lists the rest.
- In JAX, ReactiveKernels 0.2.261 emits a loop whose passes each write an
  entry of their own as a map over the entries (`jax.vmap`, or `jax.lax.map`
  where a check must keep the order) in place of a `fori_loop`. The JAX text
  of a kernel with such a loop changes; the tests that run such kernels pass
  as before. The JAX module of a warm-up is one of them: two loops of its
  admission over the chains are emitted so, and nothing else in the module
  differs. The JAX modules of NUTS have the same text as with ReactiveKernels
  0.2.242.
  `test/generated/synchronized.py`, which `test/fixed.jl` writes, holds the
  admission and is recorded again.
- The test and held-out panel projects accept ReparametrizableDistributions
  0.4. They pin BayesianRegressionModels 0.3.152, which accepts it, and
  ReactiveKernelsPPL 0.2.135, which that BayesianRegressionModels requires.
  The temporary ReparametrizableDistributions 0.3.4 entries of 0.1.87 are
  removed.
- The optional BayesianRegressionModels integration requires
  BayesianRegressionModels 0.3.151 or later. Versions 0.3.124 to 0.3.150 are
  no longer accepted: they require ReparametrizableDistributions 0.3, and the
  tests no longer run on them. The floor is 0.3.151 and not the pinned 0.3.152
  because the two do not differ in `src` or `ext`.
- The root project, `test/logexp` and the README install recipe pin
  MutatingFunctions 0.1.12 in place of 0.1.11. It solves `\` and `/` as Julia
  does. The floor is 0.1.10 in place of 0.1.6: ReactiveKernels has refused
  0.1.6 to 0.1.9 since its 0.2.185, so the old floor admitted versions that
  could not resolve.
- ADTypes is a dependency, with the floor 1.25.1. No source file uses it yet.
  The coming port of the SVI numerics names its derivative backend with it
  (`AutoEnzyme()`), and then needs no resolve of its own. ReactiveKernels
  already brought ADTypes in through DifferentiationInterface, so no version
  moves.
- `test/resolved_kernel.jl` tests an entry port that has the name of a value
  of a called kernel, in a kernel made by `resolved_kernel`. At ReactiveKernels
  0.2.242 the called kernel's value replaced the port when the call sat in a
  loop or a branch and the called kernel declared a type. Where the two had
  other types, preparing the kernel and `cpp_source` stopped with an error.
  Where both were vectors, compiled Julia and the emitted C++ gave a wrong
  number without an error: 36 in place of 180 in the test. The interpreter was
  not affected. ReactiveKernels 0.2.261 repairs it.

## 0.1.91

- NUTS is written once, as a loop over leapfrog steps (`src/nuts.jl`), and
  every entry is composed from that text: `reactive_nuts_method`,
  `nuts_segment_method`, the one-leaf entry (`nuts_advance_kernel`,
  `nuts_advance_method`), `warmuphmc_method` and `fixed_dense_method`. The
  constructors, keywords, outputs and their order are unchanged. So are the
  draws for a key and the number of target calls, on the interpreter, compiled
  Julia, C++ and JAX. Reported values differ in three cases, all below: a
  module that records every leaf, the last bit of two values under BlackJAX's
  rule, and a log density of `+Inf`, which also changes the draw.
- The text for the DynamicHMC rule reads of its phase point only the position,
  momentum, velocity, gradient, energy, log density and metric. The metric is
  constant during a transition. The draw of a new momentum stands beside the phase point
  as `refresh!`. The states `nuts_trajectory`, `nuts`, `blackjax_nuts` and
  `euclidean_refresh` are not exported.
- A JAX module that records every leaf (`record_leaves=true`) can differ from
  0.1.90 when it runs under `jax.jit`: by one unit in the last place of a log
  density at an end of the trajectory, and in the energy error computed from
  it (up to 256 units in the last place, because that error is a small
  difference of two energies). Without `jit` the module computes what it
  computed before.
- On a CPU with fused multiply-add, the energy and the acceptance rate that a
  JAX module of BlackJAX's rule with a dense metric reports under `jax.vmap`
  can differ from 0.1.90 in the last bit. The draws do not. Without fused
  multiply-add the module equals BlackJAX 1.7.1 bit for bit, which
  `test/blackjax_oracle.py` checks.
- **Breaking:** the tree that `nuts_advance_state` returns has new field
  names. Its fields follow the names of the sampler's text and change with
  it. Read them from `keys(nuts_advance_state(position, max_depth; rule))`,
  which gives them in the order of the tree, and write down only the public
  ones. `nuts_advance_state` itself and the arguments of the one-leaf entry,
  with their order, are unchanged.
  - Kept, and public from now on under every rule: `in_transition`,
    `n_states`, `num_doublings`, `energy0`, `weight`, `sum_log_accept`,
    `momentum`, the ends `left_position`, `left_momentum`, `left_logdensity`,
    `left_gradient` and `right_...` likewise, and the draw
    `proposal_position`, `proposal_momentum`, `proposal_logdensity`,
    `proposal_gradient`, `proposal_energy`. A test holds these names and
    their kinds.
  - Renamed: `subtree_size` is `half_size`, `leaf_index` is `leaf`,
    `sub_weight` and `sub_accept` are `half_weight` and `half_accept`, and
    the five `sub_...` fields of the new half's draw are `candidate_...`.
  - Under `:dynamichmc`: `valid_depth` is `num_joined`. `momentum_sum`,
    `old_far`, `old_near`, `first_momentum`, `span_sum` and the rows
    `checkpoint_first`, `checkpoint_sum`, `checkpoint_last` are gone. In
    their place stand the trajectory as a run, `path_first`, `path_last`,
    `path_rho`, and one waiting run per height, `pending_first`,
    `pending_last`, `pending_rho`. The tree has 36 fields, before 38.
  - Under `:blackjax`: `total` and `half_sum` stand in place of
    `momentum_sum` and `sub_sum`, and the rows `pending_first` and
    `pending_sum` in place of `checkpoint_first` and `checkpoint_sum`.
    `valid_depth`, `old_far`, `old_near` and `first_momentum` are gone. The
    tree has 33 fields, before 37.
- **Breaking:** `warmuphmc_prototype` no longer holds the rows
  `checkpoint_first`, `checkpoint_sum` and `checkpoint_last`, and
  `fixed_dense_prototype` no longer holds `checkpoint_first` and
  `checkpoint_sum`. The waiting runs are values of the method, `pending_...`
  as above: `warmuphmc_carried` lists them, and the Python bundle sizes them
  for the dense warm-up. A caller that sized or filled the old rows drops
  them. New in `warmuphmc_prototype` is `search_iterations`, the step sizes
  that the last search tried after its first.
- `reactive_nuts_method`, `nuts_segment_method`, `nuts_advance_method`,
  `nuts_advance_kernel` and `nuts_advance_state` take `rule=:stan`. It makes
  the three turn tests of `:dynamichmc` and also counts a dot product of
  exactly zero as a turn, as Stan does. `:dynamichmc` does not count it, as
  DynamicHMC does not.
- Under `:dynamichmc` and `:stan` a state whose log density is `+Inf` has no
  weight and ends its tree as a divergence, as in DynamicHMC. Before, such a
  state passed with infinite weight. `:blackjax` is unchanged. The search for
  the first step size after DynamicHMC (in `warmuphmc_method` and in the NUTS
  segment) does not follow this rule yet: it still takes such a trial point
  for a perfect step and tries a larger one, where DynamicHMC tries a smaller
  one.
- An update can keep a fixed number of records and address them by a computed
  index: `pending = Vector{typeof(tree)}(undef, max_depth)`,
  `pending[height + 1] = tree` and `waiting = pending[height + 1]`. The index is
  any expression for one entry, such as `rows[n - i]`; `end`, `begin` and `:`
  are refused. An entry is a number, an array or a named tuple of those. Each
  field is stored as one array with the entry index as its first axis. An entry
  takes a value that has no name, as in `rows[i] = i .* v` and
  `pending[level] = (; value, moment)`. A field of an entry can stand in a
  larger expression, as in `2 .* pending[level].moment`. A whole entry needs a
  name first, `row = rows[i]`. Two declarations of one bank must name the same
  number of entries.
- Fixed: a field of an entry inside a larger expression, as in
  `z = 2 .* draws[k].position` for a record of arrays, gave one number instead
  of the entry's row when the field was a matrix, in 0.1.90 too. The same held
  for an index that is not a name, as in `draws[k - 1].position`. Updates and
  a state's equations now read the row. In an anonymous function, and under a
  condition in an equation, such a read failed before; the message now says to
  give the entry a name first.
- Two states held under names that would share a slot, such as `a` with a
  field `b_c` and `a_b` with a field `c`, are refused.
- `jax_source(method)`, the module that keeps a flag beside every value, emits
  a method that copies records, leaves a loop early or takes a field from a
  second producer. It refused those since 0.1.85.
- Fixed: `run = (; first=p, last=p)` gave both fields one slot, so a later
  write of one field changed the other. Each field now has a slot of its own.
- A state with its own updates can be held inside another state. In the
  holder's equations `da = dual_averaging(; target=target_acceptance)` holds
  one under a name, its updates call `fit!(da, acceptance_rate)`, and
  `da.step` reads a field. An input given where the state is held names a
  quantity of the holder. Every other input and field is the holder's
  `<name>_<field>`, such as `da_log_step`. A held state can hold states, and
  an update of the holder or a free update takes one as a record.
- **Breaking:** in an update named with `!`, a call of a name ending in `!`
  is an update call wherever it stands as a statement. Before, the last
  statement was read as the returned value when Julia defines a function of
  that name, such as `take!` or `empty!`. To return such a function's value,
  write `return f!(x)`.
- The two warm-ups are put together from adaptation rules that are written
  apart from them: dual averaging, Welford's covariance, Stan's windows and
  WarmupHMC's halo recorder (`src/adaptation.jl`, `src/window_adaptation.jl`,
  `leaf_recorder` in `src/warmuphmc.jl`). The constructors, keywords,
  prototype names and outputs of `fixed_dense_method` and `warmuphmc_method`
  are unchanged. The temporaries that `warmuphmc_carried` lists beside them
  have new names, and `window_stop` of the dense warm-up stays 0 until the
  first slow window ends. A NUTS segment (`nuts_segment_method`) keeps its own
  text of dual averaging.
- An update can draw its own random numbers. It takes a stream,
  `rng = random_stream(key)`, and calls `rand(rng)`, `rand(rng, Bool)`,
  `rand(rng, 1:n)`, `rand(rng, length(x))`, `randn(rng)`,
  `randn(rng, length(x))` or `randexp(rng)`, in the body, in a loop, in a
  branch or as the default of an argument. Each draw is one equation over
  ReactiveKernels' counter-based draws, so compiled Julia, JAX and C++ compute
  it from the same definition: uniform numbers, coins and indices with the same
  bits, normal and exponential numbers to the last places. `random_stream` and
  `draws_from` are new exports. The draws are 64-bit.
- `hamiltonian_monte_carlo` and `metropolis_hastings` take `rng`, a stream.
  The step then draws its momentum or noise and its uniform inside the method
  and also returns `rng`, the stream after its draws.
  `transition!(prepared, generator)` gives such a step one key per call. HMC
  draws its momentum for a diagonal and for a dense inverse mass. A stream is
  refused for a `Float32` position.
- Without `rng` both constructors are unchanged: the same inputs, outputs,
  seeded draws and emitted programs. Their methods now show the draws,
  `momentum = kinetic_momentum(z.inverse_mass, randn(rng, length(z.position)))`
  and `uniform = rand(rng)`, as the defaults of the arguments a caller may
  supply.
- An argument that an update stores first and reads nowhere else, as in
  `z.momentum = momentum`, is no longer copied before the call. A prepared
  Metropolis or HMC step on supplied variates allocates nothing per warm call
  (0.1.90: 64 and 1,344 bytes). With its own draws it allocates the arrays it
  draws, 80 to 448 bytes in the cases measured on Julia 1.10.
- `prepare_julia` no longer copies an array only because it passes through
  several names, such as the arguments and the result of a function in an
  update. After `b = a` it reads `a` for `b` until one of the two is written,
  and drops a copy that nothing reads any more. Results are the same, and a
  preparation can hold fewer arrays. Emitted JAX, C and C++ are unchanged.
- A method that `prepare_julia` prepared compares its destinations with the
  inputs it reads, no longer with every input. An array passed for an input
  that the method never reads may now share storage with a destination.
- `python/rkm_bundle.py` runs a dense export that an earlier version wrote,
  also with another `max_tree_depth` than the export's. A fit started under an
  earlier version is not resumed: `run_fits(..., resume=True)` refuses it with
  "restart identity mismatch", as for every change of the package's Python.
- **Breaking:** `warmuphmc_carried` lists only what a chain has to keep between
  rounds: the names of the prototype, `logdensity`, `gradient`, and the parts of
  an unfinished NUTS tree that a later round reads. In 0.1.90 it listed every
  local of the method, and JAX copied each of them for every chain in every
  round. `jax_source(method, carried)` and `warmuphmc_state_spec` follow the
  list. A caller that resolves the round itself with
  `resolve_method(method.method; valid=carried, outputs=carried)` names the
  other sources as `locals`. A caller that reads a local such as
  `drift_velocity` from a chain's state between rounds no longer finds it there.
- A prepared round of `warmuphmc_method` that adapts its centring allocates in
  the leaf score, once per evaluation of the target: at most 296,864 bytes in
  a window of 7 rounds in 2 dimensions and 332,640 in 5, measured on Julia
  1.10. With a fixed centring such a window allocates at most 320 and 384
  bytes, as before.
- A loop `for i in 1:n` that only its last statement can leave, as in
  `converged && break` at its end, is emitted with its body in the loop itself.
  Before, the body stood under a condition in the loop's test, and under
  `jax.vmap` JAX copied all that a condition reads once per chain, also data
  that the chains share. The emitted text of every method with such a loop
  changes, a method of your own included. What it computes does not.
- Around such a loop, and around a `while` over a Boolean local, the scheduler
  keeps apart the paths on which another round follows and those on which the
  loop ends. A round sees only what the first leave current, the statements
  after the loop only what the second do. So a gradient that every finished
  step leaves current is not computed again by the next one, although a step
  that fails leaves it stale. A loop that makes no round changes nothing.
  Because of that case, a value that was stale before the loop also counts as
  stale after it, and a read there computes it again. This holds for a value
  that only an equation gives and that is stale on every path into the loop.
  It does not hold for the result of an opaque function or for a value that an
  update assigns. In NUTS under BlackJAX's rule it costs one velocity per
  doubling, which is computed again although it is current.
- In a window of `warmuphmc_method`, the JAX emitter calls the kernel of 15
  values as a whole instead of writing out its steps, before 12. New are
  `da_log_step`, `da_log_step_bar`, `half_size`, `half_weight` and one
  condition; `da_m` and `sub_weight` are gone. `prepare_julia` does so for 10
  values, before 12.
- **Breaking:** the centring warm-up in windows of a fixed number of
  transitions is removed, with the opaque sampler bindings it ran.
  `warmuphmc_method` is the package's centring warm-up, and
  `fixed_dense_method` its warm-up with a dense metric shared within a fit.
  What to change:
  - `adaptive_centering_method` and `centering_state`: use
    `warmuphmc_prototype(T, dimension; n_cells, centering=:adapt)`,
    `warmuphmc_method` and `warmuphmc_state`. The target is one
    `value_and_gradient` binding. The `sampler_init`, `sampler_step` and
    `sampler_tuning` keywords have no successor.
  - `fixed_shared_method` and `fixed_state`: use `fixed_dense_prototype`,
    `fixed_dense_method` and `fixed_dense_state`. A caller that bound three
    `JAXBinding("rkm_blackjax", …)` kernels binds one `value_and_gradient`
    instead.
  - `native_nuts`, `native_adaptive_nuts` and the WarmupHMC extension are
    removed, and WarmupHMC is no longer a weak dependency. Use
    `reactive_nuts_method` for a NUTS transition.
  - Python: the modules `rkm_blackjax` (`nuts_step`, `make_nuts`,
    `make_adaptive_nuts`, `sampler_init`, `sampler_step`, `sampler_tuning`)
    and `rkm_progress` (`SamplerProgress`) are removed. So are
    `centering_state`, `fixed_state`, `chain_batch` and `chain_report` of
    `rkm_state`, which keeps `quorum_thresholds` and `value`. Run exported
    bundles with `rkm_fits.run_fits`.
  - The stored programs `generated/adaptive_centering.py` and
    `generated/panel/method.py` with its `verification.md`, and the examples
    `centering_definition.jl`, `brm_sample.py` and `brm_diagnostics.jl`, are
    removed. To sample the panel, export it with
    `examples/panel_export.jl <new-output-dir>`, load the directory with
    `WarmupHMCBundle` and run it with `rkm_fits.run_fits`. `generated/panel/`
    keeps the model, the centring map and the native checkpoint, which the
    NUTS benchmark reads.
- A call with keywords of an ordinary function works inside an update and in a
  state's equations, as in `y = f(x; scale, by=2b)`, and so does an anonymous
  function, as in `map((u, w) -> f(u; w), a, b)`. Its arguments are its own
  names. Both failed with a syntax error or an unknown quantity before. A
  function given in `bindings` still takes its arguments by position.
- The centring that adaptive centring chooses can change for a model in which
  a group has two or more correlated effects, such as a correlated intercept
  and slope, and for grouped HSGP levels, in a fit exported with
  `warmuphmc=(; centering=:adapt)`. The sampled distribution is the same. A
  model whose groups have one effect each, or effects without a correlation,
  is scored as before.
  The reason: in such a block, a candidate `t` for cell `k` is now scored with
  `h_k / s_k^t`, where
  `h_k = s_k^c_k * g_k + sum over j > k of c_j * C[j,k] * g_j` is the gradient
  with respect to the cell's innovation, `g` the gradient in the sampled
  frame, `c` the controls and `C` the block's factor. No other cell's control
  enters that score, which is BayesianRegressionModels' rule for a block.
  Before, the score was `g_k * s_k^(c_k - t)`, which moves with the controls
  of the later cells centred on cell `k`.
  One case still differs from BayesianRegressionModels, as before: an HSGP
  cell whose log scale has fallen to -110 or below. That package lets all
  candidates tie there and chooses the non-centred one. Here the score uses
  the floored scale, and rounding can choose another.
  `centering_kernels` and `brm_centering_kernels` return the block's leaf
  score as `score` (`nothing` where every block has one cell), and the
  warm-up reads it from the frame (next entry).
- **Breaking:** a warm-up that adapts its centring takes the centring frame as
  one argument, `centering=k`, where `k` is what `centering_kernels` or
  `brm_centering_kernels` returns. It replaces the keywords `to_model`,
  `from_model`, `geometry` and `level` of such a warm-up, so that the frame's
  leaf score cannot be left out. What to change:
  - before: `warmuphmc_method(; value_and_gradient, prototype, to_model=k.map, from_model=k.from_model, geometry=k.geometry, level=k.level)`
  - after: `warmuphmc_method(; value_and_gradient, prototype, centering=k)`

  A prototype with fixed centring still takes `to_model=k.map`. A frame
  written by hand is a named tuple with `map`, `from_model`, `geometry` and
  `score`; write `score=nothing` if every block has one cell. An old keyword
  is refused with a message that gives the new spelling.

## 0.1.90

### Tests that pin what the package claims

- No public name changes in this group. `test/claims_samplers.jl` measures the
  warm allocations of the prepared, buffer-writing form (`prepare_julia`) of
  the native samplers at dimensions 2 and 5: Metropolis, HMC with a diagonal
  and a dense metric, Riemannian HMC, the NUTS segment under both rules with a
  diagonal and a low-rank metric, and one WarmupHMC window. A case that
  allocates is recorded with its bytes per warm call, its zero assertion is
  `@test_broken`, and the test fails when the bytes grow. No other form of a
  sampler is claimed to be allocation-free. Measured on Julia 1.10.12 with
  ReactiveKernels 0.2.242:

  | Prepared form | Bytes per warm call |
  | --- | --- |
  | NUTS segment of 4 transitions, all eight cases | 0 |
  | Metropolis, a step on supplied variates | 64 |
  | Metropolis, a step with fresh draws | 144 (d=2), 160 (d=5) |
  | HMC, a step on supplied variates, either metric | 1,344 |
  | HMC, a step with fresh draws | 2,304 to 2,592 |
  | Riemannian HMC, an accepting step | 12,144 (d=2), 21,664 (d=5) |
  | Riemannian HMC, a rejecting step | 816 (d=2), 1,184 (d=5) |
  | Riemannian HMC, a step with fresh draws | 18,240 (d=2), 28,896 (d=5) |
  | WarmupHMC, the 7 rounds of a chain's first window together | 320 (d=2), 384 (d=5) |

  Every case prepares and runs.
- The same file records, by sampler, which quantities the Julia and the JAX
  emitter pass on whole instead of writing them as arithmetic, and fails when
  a sampler adds one. The recorder is `src/emitter_fallbacks.jl`, used by
  tests only; emitted text is unchanged. Recorded today:
  - Metropolis and HMC: none in Julia. In JAX the accept flag, and for HMC
    the target's value and gradient, which are a Julia function in this test.
  - Riemannian HMC: 7 in Julia, 10 in JAX.
  - NUTS segment: 7 in Julia with a diagonal metric, 12 or 14 with a low-rank
    metric. `jax_source` refuses the segment's program, because it asks for
    the type of the input `variates`; the package's JAX form of a segment is
    one ReactiveKernels kernel, `nuts_segment_kernel`.
  - One WarmupHMC round: 12 in Julia, 12 in JAX.
- `test/claims_guards.jl` holds two guards read from the sources, each with
  the exceptions of today recorded, and fails when a list grows:
  - A module in `python/` that computes with JAX is generated or recorded,
    with what it computes. Thirteen modules are recorded. The new
    `python/rkm_checks.py` is one of them: it reduces the runtime checks to
    one failed-or-not flag with `jnp.any` and `jnp.logical_or`. Its
    `jax.experimental.checkify` names count as host names, like `jax.jit`
    and `jax.vmap`: they return a function's checks as a value and compute
    nothing.
  - `src/` and `ext/` name 16 private ReactiveKernels bindings at 28 places
    and read ReactiveKernels structs with a literal `getfield` at 17. A name
    that starts with an underscore is private whatever docstring it has.
- `test/sampler_forms.jl` tries nine samplers in eight forms on tiny problems
  and compares the result with the table `generated/sampler_forms.md`: runs
  and matches the reference, or refused with the error. A cell that changes
  in either direction fails until the table is written again. Today:
  - The prepared Julia form of all nine matches the interpreter, and all
    nine have a JAX source.
  - The JAX module runs and matches, alone and under `jax.vmap`, for
    Metropolis, HMC, Riemannian HMC, the replica exchange pair, NUTS and the
    SVI iteration. The file does not run the modules of the three quorum
    methods (the WarmupHMC warm-up, adaptive centering, fixed shared).
  - C++ source and the one ReactiveKernels kernel exist for Metropolis, HMC,
    the replica exchange pair and NUTS. They are refused for the five whose
    method calls an opaque function: Riemannian HMC's metric, the warm-up's
    random draws, the two centering examples' sampler and the SVI terms.
  - NUTS emits to JAX from the method that reads its variates with the
    package's Python functions (`nuts_randomness(:injected)`) and a target
    kernel with declared input types. `jax_source` refuses the method whose
    variates are read by graph kernels (`:injected_graph`), which C++ takes.
  - The SVI row needs `RKM_GPU_TESTS`, because BRM builds it; no GPU is
    used. Without the variable the row keeps its recorded cells.
- `benchmark/c_emission/README.md` names the two first-stage entries
  PreWarmupHMC has, `first_start` and `first_step`. It had listed a third,
  `first_points`, which no revision of PreWarmupHMC defines.

### The printed form of a method and of its scheduled program, and a checker

- `method_text(method)` prints a method, and `program_text(program)` prints the
  scheduled program that `resolve_method` makes of it. The text reads like
  pseudocode: the quantities with their equations, then every instruction,
  with branches and loops indented under `then:`, `else:`, `test:` and
  `body:`. The first line of each gives the number of instructions, and a
  scheduled program also lists every kernel it calls with the number of
  places that call it (`call sites: target() 3, energy 2`), so a program that
  is much larger than its method shows in its first lines. `show` for
  `text/plain` prints the same text for a `MethodSpec` and a
  `ResolvedMethod`. Both functions also take a `SamplerTransition`. A local
  of an update method is printed under its name in the source (`accepted`,
  and `z0_energy` for `z0.energy`), as emitted code names it, and not under
  its name in the graph (`#hmc!_13_accepted`). Two quantities that would
  read alike keep their names in the graph, and `graph_names=true` prints
  every quantity under that name.
- `check_program(program)` follows every path through a scheduled program
  without running a kernel. It returns the program, or raises a
  `ProgramCheckError` that names the quantity, the place and the instruction
  of each fault: a value read where it is not current, an output that is not
  current at the end of every path, a write to an input listed in `readonly`,
  a condition or a count tested before it is produced, a name the graph does
  not have, a `reserve` that takes its layout from a quantity without a value,
  and a cache flag that is true where its quantity is stale. With
  `strict=true`, computing a quantity that is already current is a fault too.
- `generated/samplers/methods` and `generated/samplers/programs` hold the
  method and the scheduled program of every documented sampler example as
  text, and the NUTS leaf step as `nuts_advance.txt`.
  `examples/emit_samplers.jl` writes them and checks each program first, and
  `test/sampler_programs.jl` compares them byte for byte. Known defect: with
  `strict=true` the checker refuses twelve instructions of the Riemannian
  sampler, which compute `metric_jacobian` or `dH_dq` where the value is
  already current. The test records that number.
- `docs/kernel_pages.jl` keeps an example's result only where the program
  has one. The NUTS leaf step is only printed and has no result, and the
  documentation could not be built with it.

### ESS, R-hat and PSIS

- New public API: bulk and tail effective sample size (ESS), rank-normalized
  split R-hat and Pareto-smoothed importance sampling (PSIS), as ReactiveKernels
  `@traceable` functions that run in Julia and emit to JAX, portable C++ and
  WebAssembly. Nothing existing changes. Six names are exported:
  - `coordinate_ess_rhat(V, m, n)`: bulk ESS, tail ESS and R-hat of one
    coordinate of `m` chains of `n` draws; one chain alone is allowed.
  - `worst_ess_rhat(draws, counted, n)`: the smallest bulk ESS, the smallest
    tail ESS and the largest R-hat over the coordinates of saved draws, and
    whether every value read is finite. `draws` is any `AbstractMatrix`,
    `counted` marks the chains that count and `n` is a run-time number.
  - `effective_sample_size(Z, m, n)` and `split_rhat(Z, m, n)`: the two
    estimators the first two are built on, of the values as they are given.
  - `psis_log_weights(lr, n)`: the smoothed, normalized log weights and the
    Pareto shape.
  - `kish_effective_size(lw, n)`: Kish's effective sample size of normalized
    log weights.
- The estimators are numpyro 0.22's `effective_sample_size` and
  `split_gelman_rubin`, and arviz-stats 1.3's `psislw`. The ESS is taken on
  unsplit chains: estimators that split each chain in two first (Stan's,
  ArviZ's, MCMCDiagnosticTools' by default) give other numbers for the same
  draws.
- The functions come from PreWarmupHMC, at its commit `b5d14f1`, with their
  arithmetic unchanged, so that it can use these instead of its own:

  | PreWarmupHMC | ReactiveKernelMethods | Exported |
  | --- | --- | --- |
  | `online_coordinate_diagnostics` | `coordinate_ess_rhat` | yes |
  | `online_ess_rhat` | `worst_ess_rhat` | yes |
  | `online_chain_ess` | `effective_sample_size` | yes |
  | `online_split_rhat` | `split_rhat` | yes |
  | `online_psis` | `psis_log_weights` | yes |
  | `online_kish` | `kish_effective_size` | yes |
  | `online_sort_order` | `heap_sortperm` | no |
  | `online_average_ranks` | `average_ranks` | no |
  | `online_rank_scores` | `rank_normal_scores` | no |
  | `online_normal_quantile` | `normal_quantile` | no |
  | `online_linear_quantile` | `linear_quantile` | no |
  | `online_chain_variances` | `chain_variances` | no |
  | `online_mean_autocovariance` | `chain_autocovariance` | no |
  | `online_autocovariances` | `chain_autocovariances` | no |
  | `online_psis_tail` | `psis_tail_length` | no |
  | `online_gpdfit` | `generalized_pareto_fit` | no |
  | `online_daily_normalized` | `normalized_log_weights` | no |
  | `online_ess_point` (kernel) | `ess_rhat_point` | no, and not public yet |

  A name that is not exported is documented and reached as
  `ReactiveKernelMethods.<name>`. The arguments keep their order and meaning.
  The first argument of `worst_ess_rhat`, and the kernel's input of the same
  name, is `draws` where PreWarmupHMC has `KS`; the kernel's outputs are
  `ess_bulk`, `ess_tail`, `rhat` and `finite` as before. The kernel's public
  name is decided with the method that wraps it.
- The hand-written heap sort moved as it is, as `heap_sortperm`: traced JAX has
  no stable `sortperm` yet. Tied values come in no particular order. Ranks,
  quantiles, ESS and R-hat do not depend on that order; PSIS depends on it only
  in which of several equal ratios receives which smoothed weight. The function
  is replaced when ReactiveKernels translates a stable `sortperm` to JAX.
- `test/diagnostics.jl` holds the functions to recorded outputs of numpyro
  (nine cases, `test/diagnostics_reference.jl`) and arviz-stats (three cases,
  `test/psis_reference.jl`), ESS and R-hat within 1e-9 and PSIS within 1e-12:
  natively, and as the JAX, C++ and wasm32 programs ReactiveKernels 0.2.242
  emits for `ess_rhat_point` and for a kernel around `psis_log_weights`.
- `THIRD_PARTY_NOTICES.md` names PreWarmupHMC, NumPyro, arviz-stats, SciPy and
  NumPy, with their licence texts in `LICENSES/`.

## 0.1.89

- The completion quorum no longer leaves out a chain only because it mixes
  slowly. Slow mixing biases a chain's estimated log mass low, by more the more
  coordinates there are: at 1,000 coordinates and 8 effective draws the score
  of a chain on the right distribution was 89 nats too low, and the chain was
  left out as `stuck_low_mass`. A finished chain's score now carries
  WarmupHMC's correction (`_volume_bias`, WarmupHMC 0.3.32), in
  `warmuphmc_method`, `adaptive_centering_method` and replica exchange.
  **The set of admitted chains of a fit can change.** The draws of a chain do
  not.
- For the correction every chain carries the moments of the first and the last
  half of its draws, four more numbers per coordinate. An exported module has
  to be written again for this version's Python files. A fit checkpointed
  before it is refused on resume with a restart identity mismatch, as after
  any change of the emitted code.
- `adaptive_centering_method` without `streaming` no longer fails in native
  Julia for a chain that keeps 11 to 19 draws.

## 0.1.88

- Batched JAX fits no longer fail with a false `BoundsError: index outside
  array axis 1`. Under `jax.vmap`, JAX runs both arms of a `jax.lax.cond` and
  the finished lanes of a `jax.lax.while_loop` for every chain, and a runtime
  check that raises through a host callback then raised for a chain that
  never took the branch. `jax_source` (every method), `jax_kernels` and
  `jax_nuts_source` take `runtime_checks = :checkify`: ReactiveKernels emits
  the kernels' checks as `jax.experimental.checkify` checks, every function
  of a compiled program that the module exports collects its checks, every
  map the module prints functionalizes them inside the map, and the module
  says so in `RUNTIME_CHECKS`. The default stays `runtime_checks = :raise`,
  whose text is unchanged.
- New `python/rkm_checks.py`, which a `:checkify` module imports:
  `lanes(one, ...)` in place of `jax.vmap`, `compiled(function, ...)` in
  place of `jax.jit` (the compiled program returns its failed checks and the
  call raises them on the host), `collected(function)`, `unchecked` and
  `Checks.of(module)`, which gives the map and the compilation for a module
  of either mode. Every fit driver maps and compiles through it.
- **Breaking** for a caller that maps or compiles a bundle's functions
  itself: `export_brm_method`, `write_replica_exchange` and the bundle of
  `WarmupHMCGPU` are written with `runtime_checks = :checkify`. In the
  caller's own `jax.jit(jax.vmap(f))`, JAX refuses a function that runs a
  check with `Cannot abstractly evaluate a checkify.check which was not
  functionalized`. That holds for the functions the modules export and for
  the bundle's model functions (`bundle.model.log_density` and the others)
  when they run a check. A function that runs no check compiles and runs as
  before. The change: map with `bundle.checks.lanes` in place of `jax.vmap`
  and compile with `bundle.checks.compiled` in place of `jax.jit`, and wrap a
  function that is compiled without a map in `rkm_checks.collected`
  (`bundle.checks.compiled(rkm_checks.collected(f))`). Or export with
  `runtime_checks = :raise`, which `export_brm_method` and
  `write_replica_exchange` take. A bundle whose emitted modules disagree in
  mode is refused when it is loaded, with a sentence that names both.
- In a `:checkify` module a failed check raises checkify's `JaxRuntimeError`,
  a `ValueError`, also where a direct call of a `:raise` module raises
  `IndexError`.
- With `runtime_checks = :checkify` the emitted lockstep operations
  `run_quorum`, `advance_quorum` and `round_quorum` compile only for a round
  whose loops run equally long in every chain, because JAX's `checkify`
  refuses a mapped loop that does not. The fit drivers do not use them.
- `run_reader(...; checks=bundle.checks)` maps the draws of a `:checkify`
  bundle's functions with their checks inside the map.
- Requires ReactiveKernels 0.2.238 or later, the first version with
  `runtime_checks = :checkify`. `[compat]` is now `ReactiveKernels =
  "0.2.238"` (it was `"0.1.674, 0.2"`), which drops the 0.1 series.
  `:checkify` modules need the JAX build ReactiveKernels names for them.
- Not changed: the SVI bundles are still written with `:raise`.

## 0.1.87

- New environments of this package resolve again. OutputSignatures 0.2.0
  arrived on 22 December 2026. The pinned ReactiveKernels 0.2.196 accepted
  only OutputSignatures 0.1, so no fresh environment could be built. The
  five projects and the README install recipe now pin ReactiveKernels
  0.2.242, which accepts OutputSignatures 0.2. The test environment admits
  OutputSignatures 0.2.
- The root project, `test/logexp` and the README install recipe pin
  MutatingFunctions 0.1.11 in place of 0.1.6. ReactiveKernels has required
  MutatingFunctions 0.1.10 or later since 0.2.185, which the old pin
  excluded.
- Temporary: the test and held-out panel projects pin
  ReparametrizableDistributions 0.3.4. BayesianRegressionModels 0.3.124
  requires the 0.3 series, and the current ReparametrizableDistributions is
  0.4. Both entries are removed when the pinned BayesianRegressionModels
  accepts 0.4 (todo `0n6811i`).

## 0.1.86

- `jax_source(method::MethodSpec)` takes `float_type` and by default emits the
  precision its kernels' types declare, as `jax_source(::QuorumMethod)` and
  `jax_kernels` do. A `Float32` method was emitted as a `Float64` module that
  turned on JAX's 64-bit mode for the whole process.
- A `Float32` module with an integer cache placeholder no longer turns on
  JAX's 64-bit mode. The integer takes the width JAX is set to.
- Starting a `Float32` fit in a process without JAX's 64-bit mode no longer
  warns that an `int64` or `float64` array was truncated. `warmuphmc_state`
  and `quorum_thresholds` take JAX's default integer and float.
- Native Julia methods again compute undotted array arithmetic such as
  `q + dt * p` in one loop. ReactiveKernels 0.2 gives each of its steps a
  buffer, which kept such an equation out of the emitted driver.
- `WarmupHMCBundle` refuses an export whose `dtype` is neither `float32` nor
  `float64`, as `ExportBundle` does.
- `brm_centering_kernels` and `examples/brm_export.jl` no longer carry
  branches for BayesianRegressionModels before 0.3.116. The package has
  required 0.3.124 since 0.1.83.

## 0.1.85

- The states and updates of a sampler can hold phase points and named tuples.
  `z0 = copy(z)` keeps a phase point, `copy!(z, z0)` restores it, and
  `init = phase(q, p, target)` declares one inside a state. A copy takes
  along every derived field that is current, so a rejected proposal does not
  evaluate the target again. Fields of a named tuple are read as `a.mu`.
- Updates take ordinary Julia: expressions as arguments (`fit!(m / 2)`,
  `leapfrog!(z; stepsize=2stepsize)`), default arguments, methods that return
  a value (`if grow!(d)`), `break`, `continue`, early `return`, `go && bump!()`,
  loops over `2:n`, `1:(n + 1)` and `eachcol(X)`, `(; a, b) = z`, swaps, and
  an update passed as an argument. A construct that is still refused, such as
  recursion, names the supported way to write it.
- `@recipe metric = metric_only(q)` beside a joint `metric, jacobian = both(q)`
  is used where a trial point needs the metric alone.
- Metropolis–Hastings, both HMC samplers and replica exchange are written as
  their equations in these forms. Their constructors, inputs, outputs, draws
  and target calls are unchanged.

## 0.1.84

- GPU minibatch SVI supports `centering=LearnedCentering(; fields=true)`
  with `field_states=:units`. Neighbouring observations and conditionals
  contribute to local gradients and Newton acceptance. Checkpoints retain
  the neighbour counts. A new window keeps the fitted field controls and
  can read a saved station even if it has no observations in that window.
  The default `fields=false` keeps field coordinates packed.

## 0.1.83

- GPU minibatch SVI supports packed `field_states=:units` for
  `gmrf(...; neighbors=m)` with BayesianRegressionModels 0.3.124,
  ReactiveKernels 0.2.196 and ReactiveKernelsPPL 0.2.119 or later.
  Each iteration reuses one draw per neighbouring unit. Shared states
  stay global. A new observation window on the same support uses the saved
  Gaussian as its prior. Learned field sweeps still require the CPU.

## 0.1.82

- GPU minibatch SVI supports `unit_reoptimize=k` for dense units with
  `unit_curvature=:orthogonal`. Each copy takes up to `k` Newton steps at
  the sampled globals. Only the global gradient uses the accepted copy.
  The local update and ELBO still use the original factor. Resuming a
  legacy checkpoint with in-place re-optimization still requires the CPU.

## 0.1.81

- GPU minibatch SVI accepts a previous fit or `brm_svi_checkpoint`
  for a disjoint window of observations. Returning units use the previous
  Gaussian factors, including their coupling and centring. New units use
  their model priors. An optimizer resume keeps the window's prior fixed.
  Streaming with `field_states=:units` still requires the CPU.

## 0.1.80

- GPU minibatch SVI supports ordinary sparse reader sites in both
  `brm_svi_fit` and `brm_svi_resume`. Each visited reader refreshes its
  contribution once per batch entry. Checkpoints retain the accumulated
  precision and pull across all station shapes. Collapsed sparse globals
  still require the CPU.
- Low-rank SVI fits now use BRM's shared mean directions during settling
  and polishing. Resuming a checkpoint retains all Adam moments.
- **Breaking:** The optional BayesianRegressionModels integration requires
  version 0.3.122 or later for its device kernels and prepared site layout.
  When calling `minibatch_svi_method` directly, extend both global Adam
  vectors by `rank` zeros on the first whitened step.

## 0.1.79

- Build the default `cdar` level frame from BRM 0.3.116’s public
  `adaptive_centering_frame` in centring kernels and exports. New level
  bundles follow the native starts. Pass `initial_control` to override
  them or `cdar_coordinates=:innovations` at export for the older map.
  Adaptive WarmupHMC fits state controls on the retained halo and compares
  whole walks between rounds. Existing bundles keep their defaults.

## 0.1.78

- **Breaking:** Re-export dense fits with `kind=:fixed_dense` and use a
  fresh output directory. Old whole-transition exports and in-flight checkpoints
  cannot resume on the new lane scheduler. `ExportBundle` runs the new
  `fixed_dense_method` in gradient-evaluation rounds. Each chain completes
  at least `warmup` transitions (default 1,000). Early finishers continue
  adapting step size until all siblings can share their mean inverse mass
  and minimum averaged step. Frozen sampling retains every chain. Allow at
  least `chains` lanes. Seeded trajectories change.
- **Breaking:** The fixed-window `centering` export has retired. For
  adaptive centring, export `kind=:warmuphmc` with `warmuphmc=(; centering=:adapt)`
  and run `WarmupHMCBundle`. The lower-level opaque binding methods remain
  available for callers that supply their own sampler.

## 0.1.77

- **Breaking:** the `@sampler`, `@steps` and `@derived` authoring macros are
  removed, and `MethodSource`, `method_graph` and `method_prototypes` are no
  longer exported. Samplers have one authoring route: a `@kernel` state
  whose fields are the equations, a free `@kernel` update, and
  `compile_state_transition`. A `@derived` equation becomes a field of the
  state kernel, and a function argument becomes a `bindings` entry with a
  shape example in `hints`. `examples/authored_leapfrog.jl` shows the route.
  Packing several values into one tuple-valued local and unpacking it again
  (`pair = q, p; x, v = pair`) was lowered only by `@sampler`; in a `@kernel`
  update, name the values directly. No other repository used the removed
  names.
- **Breaking:** `export_brm_method` (`examples/brm_export.jl`) and the Python
  `ExportBundle` no longer choose `kind` for the caller. Their old default,
  `:centering` / `"centering"`, runs adaptive centring in fixed windows of
  `window_length` transitions, which is not WarmupHMC's warm-up. A call
  without `kind` now raises an error that names the options:
  `:warmuphmc` (run by `WarmupHMCBundle`), `:centering` or `:fixed_dense`.
  Add `kind=:centering` (`kind="centering"`) to keep the previous behaviour.
  The README's shared-fit example now leads with `WarmupHMCBundle`.
- An interrupted `ReplicaExchangeBundle` batch resumes with `resume=True`.
  Between calibration rounds and between sampling segments it commits a
  checkpoint to the batch manifest's `lane_state`, spaced as for other lane
  batches, and a resume continues from it exactly on the physical lane count
  the batch started with. Batches started before 0.1.77 committed none and
  still refuse to resume.
- The emitter docstrings no longer say to keep generated source private.
  Emitted sources take the publication scope of the model and data they
  embed: code from a private model stays private.

## 0.1.76

- `compile_state_transition` again preserves captured values and argument
  order when ReactiveKernels splits a bound call such as
  `f(x, rows[i], rows[4], rows[5], data)`. This fixes a `MethodError`
  during chart warm-up in PreWarmupHMC.

## 0.1.75

- `prepare_julia(...; data=(:data,))` accepts read-only arrays of arrays
  and records in declared data. One preparation can run datasets with
  different row counts and row lengths. Output buffers must also be
  disjoint from arrays inside those rows.

## 0.1.74

- `prepare_julia` tracks one interval per name and reuses arrays after
  their last use. This avoids recording every pair of values that are live
  together. Repeated writes to a name reserve its storage between the first
  and last use, which can leave fewer opportunities to share an array.
- For ordinary Julia arrays, a transition checks destination storage against
  a set of storage identifiers. Views and custom arrays retain their own
  `Base.mightalias` checks.

## 0.1.73

- `run_fits(..., resume=True)` continues an interrupted `WarmupHMCBundle`
  batch. Before, a lane batch that stopped before it finished could only be
  rerun into a new output. Between rounds, the batch now commits a checkpoint
  of every lane's state and of the scheduler: which chain each lane runs, the
  queued chains, the quorum inputs, the chain reports and the trace references.
  A resume continues from the last commit, and a stop loses only the rounds
  since then. A batch that runs for hours can therefore run as a series of
  shorter jobs into one output. On a CPU, the resumed batch writes the same
  trace blocks and outcomes as an uninterrupted run.
- The batch manifest keeps the latest checkpoint as `lane_state`, and its
  `resumed_at_rounds` lists the round each resume continued from. Each commit
  removes the previous checkpoint block, and the sampling commit removes the
  last one. The run commits after a round once the time since the last commit
  is at least 20 times what that commit took. A small state therefore commits
  after every round, and checkpoints take at most about a twentieth of a run
  with a large one.
- An interrupted `ReplicaExchangeBundle` batch still cannot resume. It now
  refuses with that reason, and a batch manifest that belongs to another run
  is refused as a restart identity mismatch, as in other batches.

## 0.1.72

- A natively prepared method keeps fewer arrays. Two intermediate values of the
  same array type and size now share one array when no point of the method
  needs both, whether the method runs them in sequence, in the arms of a
  branch or in a loop. Results are the same as before.
- An entry input that a method updates from its own value, before anything
  else writes it (`KS = fill_store(KS, x)`), is now computed directly in its
  workspace array, or in the buffer a prepared sampler returns. Before, it was
  computed in a second array of its size first.
- PreWarmupHMC's online step (d = 220, 16 chains, 1,000 kept draws each)
  held its store of kept draws four times and now holds it three times: the
  entry example and the two result buffers. Its workspace arrays went from
  34.2 to 4.9 MiB. Across its entries and their nested methods, the arrays
  held went from 268.0 to 231.0 MiB.

## 0.1.71

- A native transition no longer allocates to carry a record of 32 or more
  fields, or a call with that many results. Before, the entry checks, stores
  and result checks boxed every field of such a record at each call: a
  transition with one record of 38 fields took about 30 microseconds and 50 kB,
  and now takes 0.3 microseconds and allocates nothing. The same holds for
  records nested in records beside declared data, at any length, and for a
  prepared sampler with more than 32 entry inputs.
- A prepared sampler computes a record of 32 or more fields directly in the
  buffers it returns, as it does for shorter ones.
- `nuts_advance_result` has a type known to the compiler and allocates nothing.
  Given another number of values than `nuts_advance_outputs` names, it still
  throws an `ArgumentError`, with a new message.

## 0.1.70

- Preparing one method again with inputs of the same types now gives a driver
  of the same type, which Julia has already compiled. Before, the locals of an
  inlined `@traceable` helper kept their process-wide `gensym` numbers in the
  driver (`traced_value_1948`), so each `prepare_julia` made a new driver type
  and its first call compiled the whole driver again.
- A kernel's local may have the name of a function that an inlined helper
  calls, such as `max = a + b`, or of a driver's own storage, such as
  `y_buffer` in an equation for `y`. Before, the local hid the function or the
  storage inside the driver, and the transition threw.

## 0.1.69

- `resolved_kernel` and `cpp_source` write an array in place however else the
  program reads it. Before, one read of the array by any other call, such as a
  sum after the loop that fills it, made every slice write copy the whole
  array, and the loop quadratic in the array's size. A call's output that may
  share the array's storage is now copied once, at that call, and only when it
  is read after a later write. Results are unchanged.
- `b = replace(a, i, v)`, a slice update assigned to another name, now takes
  effect when `b` is also updated in place elsewhere. Before, `b` silently kept
  its old value.

## 0.1.68

- The first `compile_state_transition` and `prepare_julia` of a process no
  longer compile the builder again for every kernel type of the method. Its
  code has one compiled copy for all kernels, and a precompile workload stores
  that copy in the package image. The drivers are the same as before.
  Both functions still compile a method's own equations and the driver.
- PrecompileTools is a new dependency.

## 0.1.67

- BayesianRegressionModels 0.3 is admitted beside 0.2.478 and later. BRM 0.3
  reads model code outside formulas as plain Julia, so a model with one
  observation per row is now written `y .~ Normal.(mu, sigma)`. The centring
  kernels and their calls are unchanged. BRM 0.3.0 needs a ReactiveKernels 0.1
  release from 0.1.704 on and does not admit ReactiveKernels 0.2.
- `panel_model` in `examples/panel_export.jl` uses that spelling. Its
  definition hash therefore differs from the one recorded in the committed
  `generated/panel`, which stays as it was emitted.

## 0.1.66

- `nuts_advance_method` runs the leapfrog step of `nuts_advance_kernel`
  natively on a target given as Julia functions, such as a `BlackBoxKernel`
  with a `NativeBinding`, which the kernel cannot emit. Resolve it with
  `nuts_advance_inputs` and `nuts_advance_outputs`, prepare it with
  `prepare_julia(program, nuts_advance_prototypes(method; ...); gradient)`,
  and read each `transition!` with `nuts_advance_result`, which gives the
  kernel's result. Its transitions equal the kernel's and the segment's bit
  for bit, and each call evaluates the target once.

## 0.1.65

- `nuts_advance_kernel` advances one cached NUTS chain by one leapfrog step.
  Start with `nuts_advance_state` and carry the tree and point between calls.
  Each chain can start another transition on the round after it finishes.
  The caller updates the step size on completion. Both segment stopping
  rules and the diagonal and low-rank metrics use the segment's variates.

## 0.1.64

- A sampler prepared with `prepare_julia(sampler)` computes each array result
  in the result buffer it returns, instead of in a workspace array that it
  copied out at the end, and keeps no copy of the transition's exemplars.
  Each prepared sampler then holds about two fewer dense copies of the
  transition's state.
- `prepare_julia` keeps no workspace array for an entry input that the method
  only reads until an argument of another array type needs converting.
- A compiled `SamplerTransition` keeps its entry examples, which also supply
  omitted entry inputs. For every other array exemplar, such as hints and
  computed quantities, it keeps only the element type and size. Reading
  `sampler.prototypes` still returns one example per quantity, and allocates
  the arrays the transition does not keep.
- A prepared sampler's step that throws can leave the alternate result buffer
  partly written. The previous result stays intact, so retry from it as
  before. A workspace from `prepare_julia(program, prototypes)` still leaves
  the destinations passed to `transition!` untouched when it throws.

## 0.1.63

- From BayesianRegressionModels 0.2.580 the native centring wrapper samples
  active `cdar` walks (`fields = true`) in level-path coordinates by default.
  Cell rows cannot describe that frame, so `brm_centering_kernels` passes on
  BRM's `ArgumentError` for such a model. Its docstring now says to pass
  `cdar_coordinates = :innovations` to it and to `adaptive_centering_problem`.
- `examples/brm_export.jl` requests that per-innovation frame for its rows and
  its native wrapper whenever BRM accepts the keyword, and records it in
  `centering_options`. An export with `fields = true` of a model with a `cdar`
  walk now builds on BRM 0.2.580, and its native checkpoint compares the same
  map. Earlier BRM releases, which have only that frame, are called as before.

## 0.1.62

- **Breaking:** Metropolis–Hastings and both HMC variants now reject replay
  noise, momentum and cached gradients that differ in shape from the position
  vector. Pass one component per coordinate, including in generated JAX.
  Regenerate existing JAX modules to get these checks at trace time.
- Julia checks built-in sampler arguments before drawing. After an entry
  error, correct the inputs and retry with the same RNG. An error in the
  target or another callback can still advance the generator.

## 0.1.61

- Native streaming now pools tuning when all chains finish shared warm-up,
  before judging that round. This lets a fixed shared fit start sampling or
  finish immediately when it requests zero draws.
- **Breaking:** Give each quorum slot a distinct `MethodState`. Reusing one
  object now raises `ArgumentError` before the first judgement. Separate
  states may still have the same keys and values.
- **Breaking:** Pass vectors matching the model dimension and centring cell
  count to `warmuphmc_prototype` and `warmuphmc_state`. Diagonal inverse mass
  must stay positive and finite at the working precision. For warm-up and
  its replay tapes, pass an integer `max_tree_depth` of at least one.
  Standalone NUTS depth settings are unchanged.

## 0.1.60

- Support ReactiveKernels 0.2 and require at least 0.1.674 on the 0.1
  line. In a pure `@kernel`, use `@recipe (energy, force) = joint(q)` when
  another equation already defines `energy`. Use a new name for a new
  value. Ordered sampler updates keep their existing assignment semantics.
- The installation example selects ReactiveKernels 0.1.674 and its
  Treebars 0.1.14 dependency. The test and held-out environments use
  ReactiveKernelsPPL 0.1.403 to meet BayesianRegressionModels' requirement.

## 0.1.59

- Add `metric=:lowrank` to `nuts_segment_method` and
  `nuts_step_size_search_method` for both rules. Pass `metric_directions`
  (d × k) and `metric_variances` (length k) immediately after `inverse_mass`
  in the entry, and by keyword in the prototypes. The orthonormal directions
  and their positive variances modify the diagonal metric in O(dk) work per
  leapfrog step. Use a zero column with variance 1 for each unused direction.
  With every column unused, the results match the diagonal entry bit for bit
  in Julia and JAX. The default diagonal entries are unchanged.
- `kernel_method` applies input renames in `groups` to imported equations
  as well as state updates.

## 0.1.58

- Require ReactiveKernels 0.1.667 for prepared data through mixed records in
  JAX. A kernel called through a record such as `frame(control, data)` can
  use `1:prod(data.modes)` when `data` is declared run-fixed, also after
  tuple unpacking such as `(modes, offset) = basis` (RK 0.1.647 and
  0.1.658); `control` remains a changing input. String metadata among the
  prepared data stays static to `jax.jit` (RK 0.1.660), with one class per
  Python process, so the results of two kernels holding the same labels
  join in an `if` of the transition (RK 0.1.667). The package, maintained
  environments and public installation recipe select RK `e108d623`.
- `prepare_data` of `jax_source(...; data)` returns only the run-fixed data
  the transition still reads, beside each call's prepared data. Data used
  only by preparation, such as a model's string level names, is no longer an
  argument of `jax.jit(transition)(*inputs, **prepared)`; data read by a
  branch or loop of the transition remains a keyword. **Breaking** only for
  a caller that passed run-fixed data to `transition` by hand instead of
  through `prepare_data`: drop the keywords the transition no longer takes.
- Add native/JIT regression coverage for mixed and nested records, calls
  inside transition loops, changing prepared values at unchanged shape,
  changed array lengths, empty ranges and changing controls, and for unused
  string labels in run-fixed data beside branches and counted loops.

## 0.1.57

- When `jax_source(...; data)` cannot emit a call even after composing into
  it the calls that produce its inputs from declared data, such as a record
  `frame(control, data)`, the refusal names what stops the composed call:
  the attempt with the most static information. The call alone's refusal
  follows it, with the inputs whose producing calls were composed in.
  Before, the call alone's refusal was raised, which could name a size the
  composition had already made static and hide the construct actually
  blocking the call, such as an untranslatable keyword argument in
  PreWarmupHMC's online refit.

## 0.1.56

- Prepare the public distribution: MIT license and third-party notices, a public dependency installation recipe, portable documentation commands, and removal of the retired compiler and study-specific launcher from the current tree. The retired source remains in git history; the documentation retains its historical authoring fixture.

- `jax_source(...; data)` retains fixed sizes through a pure record constructor
  that combines declared data with changing state, such as
  `fc = frame(control, data)`. If a consumer needs those sizes, the emitter
  composes the constructor into it through ReactiveKernels. Nested records,
  local copies and equivalent constructors on both arms of an `if` retain
  the data; state arguments retain their values at construction, including
  after reassignment or inside a nested loop. A size depending on changing
  state is still refused. Before, a size read through such a record was
  traced, preventing PreWarmupHMC's online `step` from emitting.
- Materialized tuple and named-record arguments use ReactiveKernels' positional
  tuple input layout, including nested records. Named-record results remain
  dictionaries. Before, a named-record result passed to another pure kernel
  could raise `KeyError: 0` under `jax.jit`.
- Requires ReactiveKernels 0.1.628 (`ab7d5461`), with prepared-data record
  reads, in the package and maintained test, documentation and benchmark
  environments.

## 0.1.55

- `prepare_julia(program, prototypes; data = (...))` and
  `prepare_julia(sampler; data = (...))` name entry inputs that stay the same
  for every call of a run, such as the model's data record, as
  `jax_source(...; data)` does. One native preparation then serves every
  dataset of the model: each call may pass another dataset's values of the
  same element types, dimensions and record structure, with other array
  lengths. The driver borrows the data's arrays wherever it would copy them
  into its own storage, so a copy, a field read or a record of them (also one
  that mixes them with per-call values, such as PreWarmupHMC's frame control
  `(; control, ..., data)`) holds the current dataset's arrays, and a result
  that holds one returns it. Kernel bindings receive them as they are. An
  array the method computes from them in its own updates keeps its
  prototype's shape and raises `DimensionMismatch` for another one; compute
  such arrays inside a kernel binding. Without `data` the entry is as before.
  Before, another dataset's lengths raised `DimensionMismatch("Julia
  transition array axes")`, so each dataset needed its own preparation.

## 0.1.54

- `wasm_sources` writes a float vector of `inputs.mjs` and `meta.mjs` as
  `new Float64Array([...])`, and one of +0.0s only as
  `new Float64Array(n)`. Before, it wrote `Float64Array.of(...)`, a call with
  one argument per number: a module with a vector of 32,768 numbers, such as
  PreWarmupHMC's first report buffers, failed to import in a Chrome Web
  Worker (`RangeError: Maximum call stack size exceeded`), and one of
  65,526 or more failed to parse in Chrome and Node alike (V8 takes at most
  65,525 arguments). The values are the same, bit for bit.

## 0.1.53

- `jax_source(program; data = (...))` and `jax_source(sampler; data = (...))`
  name entry inputs that stay the same for every call of a run: sizes,
  capacities, settings, the model's data. The module then exports
  `prepare_data(*DATA)`, which takes them in the order of `DATA` and computes
  once what depends on them alone, and `transition(*inputs, **prepared)`
  takes the other inputs, `INPUTS`, and the dictionary `prepare_data`
  returns. Each call that reads them gets RK's prepared data
  (`ReactiveKernels.jax_source(spec; data)`), with what is computed from them
  alone composed in, so their integers that set a size, a loop bound or a
  branch are static to `jax.jit`, also when they are a record's fields or are
  computed by other updates from them alone, or a local copies them
  (`carried = s.control`); new values trace again. Without `data` the module
  is as before. Before, such a size was refused as "an array whose length
  depends on data". A record built from data and per-call values, such as
  `(; control, data)` with a `control` that changes between calls, is not
  data: RK traces the fields it reads.
- A static integer written again by the same recipe from the same arguments,
  such as `dim = size(R, 1)` in each update that reads it, stays static, and
  so does a local that copies one. Before, a second write or a copy made it
  data.
- The refusal of a size, loop bound or branch that JAX would trace names the
  call it happened in and the entry inputs its value is computed from, with
  the `data` declaration that makes them known while JAX traces.

## 0.1.52

- Requires ReactiveKernels 0.1.590 (`47591a0f`), whose `jax_source`
  translates integer `<<`, `>>` and `>>>`, keeping a shift of static operands
  static. A closed method that binds `variates = nuts_variates_kernel()` and
  calls it with static `n_transitions`, `dimension` and `max_depth` now emits
  to JAX and runs under `jax.jit`: its tapes are those of `nuts_variates`, and
  a failed argument check raises a JAX runtime error. Before, its emission
  stopped at the leaf count's `1 << max_depth`.

## 0.1.51

- In `jax_source`, an integer local written by one literal (`count = 2`)
  stays static, as one computed from array sizes does since 0.1.50: a call
  that reads it can size an allocation with it. Before, it was data, so such
  a call was refused as "an array whose length depends on data".
- A bound kernel whose signature declares its arguments (`n::Int64`) now
  reads static integers too. Its typed ports read an untyped size, such as
  `d = size(X, 1)`, through an identity recipe of the declared type. Before,
  RK refused to compose the two, so the call fell back to data sizes. In
  particular, a closed method that binds `variates = nuts_variates_kernel()`
  and calls `variates(seed, first, 1, size(pool, 1), 0)` sizes the tapes
  statically in JAX. Its JAX emission also needs ReactiveKernels to translate
  `<<`, which `nuts_variates` uses for the leaf count; that is snag
  `ReactiveKernels/jax-integer-shif-20cd901b`.

## 0.1.50

- An update's local may hold an array's size: `d = size(X, 1)` (or `size(X)`)
  needs no layout hint, as `length(X)` already did not. In `jax_source`, an
  integer computed only from array sizes, integer literals and calls of these
  (`2 * size(X, 1)`, `pair_count()`) stays static, as it is when written
  inline: a call that reads it, such as `zeros(2d, n)`, gets the integer's
  producer composed into its own kernel, so RK reads the size from the
  array's shape. Before, such an allocation was refused as "an array whose
  length depends on data". An integer that also depends on an entry argument
  is still data.

## 0.1.49

- The step-size search runs natively on a black-box target. New export
  `nuts_step_size_search_locals(search)` names the search's workspace, the
  sources outside `nuts_step_size_search_inputs`, which the search writes
  before it reads. `resolve_method(search; valid=nuts_step_size_search_inputs(search;
  cached), outputs, locals=nuts_step_size_search_locals(search))` then resolves
  it for its own arguments, and `prepare_julia(program,
  nuts_step_size_search_prototypes(search; ...); gradient=:eval)` runs it with
  the target as an oracle, as the segment runs natively. Before, only the
  emitted kernel had a public resolve, and it needs a closed target. Both
  rules, cached or not, give bitwise the closed target's results.
- `resolve_method`'s missing-source error says to give the source an entry
  value or list it in `locals`.

## 0.1.48

- `nuts_step_size_search_method` takes a `rule` keyword: `:dynamichmc`, the
  default and the search it ran before, or `:prewarmuphmc`, PreWarmupHMC's
  first-step heuristic (`first_step_size`). The new rule tests a trial's
  acceptance probability, `exp(min(0, ΔH)) >= acceptance_threshold`, keeps the
  last step size that passed when doubling, stops at `max_step_size` when
  doubling and at `min_step_size` when halving, runs at most `max_iterations`
  rounds and returns at least `step_size_floor`. Its settings are runtime
  inputs in place of `log_threshold`: `acceptance_threshold`,
  `max_iterations`, `max_step_size`, `min_step_size` and `step_size_floor`
  (PreWarmupHMC: 0.8, 220, 1e6, 1e-250, 1e-290).
  `nuts_step_size_search_inputs`, `nuts_step_size_search_prototypes`,
  `nuts_step_size_search_kernel` and `nuts_step_size_search_cpp_source` /
  `_cpp_header` follow the method's rule, and the emitted entry checks the
  new settings (status 1). `nuts_step_size_search_prototypes` refuses the
  other rule's settings. The `:dynamichmc` search, its inputs and its emitted
  entry are unchanged.

## 0.1.47

- A browser module carries what its outputs mean. New keyword `meta` on
  `wasm_sources(dir, entries; inputs, meta)` writes `meta.mjs` exporting it
  as `meta`: values fixed on the Julia side that a page needs to read the
  outputs and that no entry takes, such as a trace row's field names, the
  layout of a packed output or the model's coordinate names. Besides what
  `inputs` takes it writes strings, symbols (as strings), `nothing` (null),
  tuples and vectors of any of these (arrays), and object keys that are not
  identifiers as strings. A value with no literal throws before anything is
  written. New exports `packed_layout(parts)` and `unpack_layout(layout,
  values)`: the layout of numbers packed one after another into one vector
  (a `NamedTuple` of shapes `()`, `(n,)` or `(rows, cols)` in column order,
  or names of numbers), as `(; length, fields)` with each part's `offset`
  and `shape`, and its reader. `wasm_sources` also writes `layout.mjs`,
  whose `unpackLayout(layout, values)` reads the same layout in JavaScript.
  Inputs are written as before.

## 0.1.46

- Run emitted entries in the browser. New export: `wasm_sources(dir, entries;
  inputs=nothing)` writes a browser module of ReactiveKernels `CppEntry`s:
  each entry's portable C++, ReactiveKernels' generated WebAssembly binding of
  all of them (`bindings.c`, `bindings.mjs`), `resumable_driver.mjs` and, with
  `inputs`, `inputs.mjs`, the inputs fixed on the Julia side. Built for wasm32
  and linked into one module, the driver's `runResumable({ module, entry,
  inputs, resume, start, startInputs, stopRequested, onCall })` calls one
  resumable entry as `entry({ ...inputs, ...last })` until the entry reports
  `finished`, where `last` is everything the previous call returned: an
  output the entry also takes, its state as one record or as separate fields,
  goes back in under its name. The first `last` is the outputs of the `start`
  entry, or `resume`. It hands every call's outputs to `onCall`, yields one
  macrotask after each call, stops between calls when `stopRequested()` holds,
  and returns `{ finished, stopped, calls, outputs }`; a stopped run continues
  with `resume: outputs`. The driver decides nothing: when to end warm-up,
  when to stop and every number come from the entries or the inputs. Requires
  ReactiveKernels 0.1.551 or later (0.1.553 is pinned).
- Internal: the segment and the search draw their momentum as one broadcast,
  which ReactiveKernels 0.1.544 translates to portable C++; the emitted
  entries compute the same values.

## 0.1.45

- `@sampler` now accepts short-form Julia function definitions (`@sampler f(x) =
  ...`), and `@sampler` / `MethodSource` layout inference generalizes from the
  fixed arithmetic allowlist to compiler-verified pure scalar functions
  (`LogExpFunctions`, `SpecialFunctions`, `Base.inv`, etc.) and structural array
  operations (`zero`, `copy`, `similar`, `oftype`, `vec`, `diag`, `transpose`,
  `adjoint`, `Symmetric`, and `cholesky(::Symmetric)`) without evaluating caller
  callback parameters.
- `jax_source(::QuorumMethod)` and `jax_kernels` derive their module floating-point
  precision from the method prototypes and kernel port types instead of
  hardcoding `Float64`, so `Float32` `QuorumMethod` and `PureKernel` modules
  stay in `float32` without enabling `jax_enable_x64`. `jax_source` also inlines
  multi-statement straight-line RK kernels and pure `jax.lax`, `jax.nn`, and
  `jax.scipy.special` scalar operations directly instead of wrapping them in
  `_build_kernel_*` closures.
- `prepare_julia` generalizes inline math recovery to compiler-verified pure
  scalar functions, multi-use scalar locals, tuple/record projections, undotted
  linear array algebra (`q + dt * p`), in-place `LinearAlgebra.mul!` for dense
  matrix-vector/matrix products, last-axis array gathers (`_GatherStep`), masked
  last-axis slice scatters, and threshold-free `unsafe_copyto!` vector copies,
  while skipping dead entry input loads.
- `resolve_method` folds constant-boolean `Choose` branches on non-overridden
  `Bool` literals and runs dead-instruction liveness pruning to fixed point
  across `ResolvedConst`, `ResolvedPlaceholder`, zero-dependency literal
  computes, empty branches, and dead `ResolvedPublish` lanes.
- `resolved_kernel` extends in-place indexed-slice storage from input arrays to
  locally initialized rank-1 and rank-2 arrays whose initialization is wrapped
  once in `copy(...)`.
- `minibatch_svi_method` replaces dense $O(N \cdot B)$ one-hot matrix gather and
  scatter kernels with $O(B)$ indexed gathers and whole-slice masked `ifelse.`
  scatters while keeping `MINIBATCH_SVI_CONTROLS` compatible.
- `centering_kernels` replaces the $O(K^2)$ nested loop in
  `_centering_log_simplex` with an $O(K)$ reverse suffix scan and specializes
  `_centering_cell_logscale` and `_centering_cell_transform` to present atom
  families at trace time via `@traceable` higher-order helpers.

## 0.1.44

- A NUTS target's gradient can come from AD inside the emitted code: a
  target `PureKernel` whose body calls a ReactiveKernels
  `ad_value_and_gradient_kernel(model, AutoEnzyme(); active=:position,
  want=:lp)` over a log-density-only `@kernel` emits through
  `nuts_cpp_source` and `nuts_segment_cpp_source` unchanged. The model's
  derivative is DifferentiationInterface with Enzyme natively and static
  Enzyme in the emitted C++, so a source with such a target compiles only
  through the Enzyme pass (LLVM's `opt` with the Enzyme plugin, libEnzyme
  `cb5597b1` or later); RK's `export.py` turns it into C that needs no
  plugin. No RKM code changed: the target is an ordinary closed `PureKernel`
  (snag `portable-nuts-ta-e6ba139e`, decision `02p810r`).
- Require ReactiveKernels 0.1.553 (`cb85d7d9`), which adds
  `ad_value_and_gradient_kernel`. Every maintained environment pins it.

## 0.1.43

- `nuts_variates_kernel()` is the seeded variate generator as a public
  `PureKernel` from `(seed, first_transition, n_transitions, dimension,
  max_depth)` to `result`, the segment's `variates` tuple. A closed method
  binds it to draw a segment's variates inside its own entry, so no host
  sequences the draws between calls; `resolved_kernel` and `cpp_source` emit it
  inline. It draws what `nuts_variates` and `nuts_variates_cpp_source` draw.
  Bind it instead of the internal `_nuts_variates`.

## 0.1.42

- `resolved_kernel`, `cpp_source` and `cpp_header` now lower a child kernel
  with no inputs, which a free update makes from a helper called only on
  literals (`pending = online_nan(0.0)`). Construction failed with a
  `MethodError` for `KernelSpec` (the empty input list had element type
  `Union{}`), and RK reads a child called with no arguments as a graph view,
  not a value. Such a child is now applied through its prepared kernel, so the
  closed kernel, the emitted C++ and `run!` give the same values.

## 0.1.41

- `nuts_segment_kernel`, `nuts_step_size_search_kernel` and
  `nuts_transition_kernel` (same arguments as their `*_cpp_source`, without
  `name`) are the portable entries those functions emit, as public
  `PureKernel`s that another closed method binds. Each takes the entry's
  arguments in its order and builds every workspace inside the call; its one
  result `result` is a named tuple of the method's outputs. An update of
  `compile_state_transition` calls the segment's as
  `seg = segment(variates, position, ...)`, reads `seg[k]` by position with
  `hints=(; seg=exemplar)`, and `resolved_kernel` and `cpp_source` emit it
  inside that method's entry. Bind these instead of the internal
  `_nuts_segment_cpp_spec`, `_nuts_step_size_search_cpp_spec` and
  `_nuts_cpp_spec`. The segment resolved with `valid=nuts_segment_inputs(m)`
  is not this kernel: it takes every source, workspaces included.

## 0.1.40

- `cpp_source`, `cpp_header` and `resolved_kernel` of a `SamplerTransition`
  name the result by the transition's outputs, as its native result and
  `jax_source` do: the C++ record's fields are `rk_result.rk_<output>`, and
  the closed kernel's result has the same keys. A free update's exported
  locals were named by internal slots (`rk__halve_local__3_tries_6`), which
  an unrelated edit to the update renumbers. `outputs=` on these methods
  selects by the same names. New keyword `output_names` on
  `resolved_kernel`, `cpp_source` and `cpp_header` of a `ResolvedMethod`
  names the result fields by position; it defaults to `outputs`, so their
  emission is unchanged. **Breaking:** a C caller of a free update's record
  that used the internal field names uses `rk_<output>` instead, and
  `outputs=` takes the public names, not internal slots.

## 0.1.39

- Emit a resumable segment of NUTS transitions with step-size adaptation.
  New exports: `nuts_segment_method(; value_and_gradient, rule,
  step_size_rule)` runs `n_transitions` transitions of the diagonal-metric
  NUTS from a state and caller-supplied variates, and adapts the step size
  between transitions through a replaceable `PureKernel` rule;
  `dual_averaging_rule` and `dual_averaging_state` give `warmuphmc_method`'s
  dual averaging as such a rule. It counts no transitions: it adapts while
  the state's `adapting` flag holds, and the caller ends adaptation on its own
  evidence by copying the state's `averaged_step_size` into the step size and
  clearing the flag. `nuts_segment_inputs`,
  `nuts_segment_outputs` and `nuts_segment_prototypes` run it natively;
  `nuts_segment_cpp_source` and `nuts_segment_cpp_header` emit
  `int nuts_segment(const nuts_segment_inputs*, nuts_segment_outputs*)`,
  which returns the trace and the state to continue from. A second call from
  that state continues the run exactly.
- Emit the initial step-size search. New exports:
  `nuts_step_size_search_method(; value_and_gradient, step_size_start)` is
  `warmuphmc_method`'s search (DynamicHMC's `InitialStepsizeSearch`) from a
  supplied momentum of standard normals, returning the step size, the step-size
  rule's starting state, whether it crossed, and its iterations;
  `nuts_step_size_search_inputs`, `nuts_step_size_search_outputs` and
  `nuts_step_size_search_prototypes` run it natively;
  `nuts_step_size_search_cpp_source` and `nuts_step_size_search_cpp_header`
  emit `int nuts_step_size_search(...)`. `dual_averaging_settings` holds dual
  averaging's settings as one record and `dual_averaging_start` starts the
  state from a step size as a `PureKernel`; `dual_averaging_state` builds the
  same state natively. `warmuphmc_method` and the segment's rule now share one
  definition of the dual-averaging restart and update.
- Draw the segment's variates from a seed. New exports: `nuts_variates(seed,
  first_transition, n_transitions, dimension, max_depth)` returns the
  segment's `variates` tuple for those transitions, drawn with
  ReactiveKernels' counter-based Threefry2x32-20 draws from keys folded from
  the seed by tape and transition. A transition's columns depend only on the
  seed and its number, so a run is the same whatever calls it is split into;
  transition 0's normals are the initial step-size search's momentum.
  `nuts_variates_cpp_source` and `nuts_variates_cpp_header` emit
  `int nuts_variates(const nuts_variates_inputs*, nuts_variates_outputs*)`.
- Require ReactiveKernels 0.1.543: its counter-based draws (0.1.542), and a
  portable runtime that hands call-owned results and single-owner storage on
  without copying them (0.1.543). A segment's peak memory now grows by one
  copy of each transition's outputs, not three: at d = 100, 1,633 bytes per
  transition. Maintained environments pin ReactiveKernels `69747e4e`,
  including its nested packages.
- `resolved_kernel` writes an input array in place when the program reads and
  writes it only through indexed storage (one copy at entry) instead of
  copying it at every write. The NUTS transition's peak memory at d = 100 and
  depth 10 falls from 150 KB to 108 KB; emitted results are byte-identical.
  Its checks of rank-1 indexed storage use `length`, which RK's portable C++
  translates.

## 0.1.38

- Require ReactiveKernels 0.1.536, whose portable C++ loops free each
  iteration's dead arrays. The peak memory of one emitted NUTS transition now
  grows with the tree depth, by 12 (DynamicHMC) or 8 (BlackJAX)
  position-length vectors per doubling, instead of with the number of visited
  leaves. At d = 100 and depth 10 the DynamicHMC peak is 150 KB instead of
  38.9 MB. Emitted results are byte-identical.
  Maintained environments pin ReactiveKernels 0.1.536 (`4042c005`), including
  its nested packages.

## 0.1.37

- Emit a resolved method, including one fixed-metric NUTS transition, to
  portable C++17 through ReactiveKernels' record ABI. New exports:
  `resolved_kernel(program, prototypes)` re-expresses a `resolve_method`
  result as one RK `KernelSpec`; `cpp_source` and `cpp_header` emit it;
  `nuts_cpp_source` and `nuts_cpp_header` emit the NUTS entry
  `int nuts_transition(const nuts_transition_inputs*, nuts_transition_outputs*)`,
  which checks shapes first (status 1), refuses a short output buffer
  (status 6) and writes no output on failure. The method must be closed over
  RK graphs, with `nuts_randomness(:injected_graph)`, which now expresses the
  injected-variates contract as `PureKernel`s. RK's `export.py` lowers the
  emitted C++ to plain C11 (`benchmark/c_emission/nuts_cbe.jl`).
- Require ReactiveKernels 0.1.533, which declares a local assigned in every
  arm of a conditional before it and copies a borrowed array assigned to an
  owned workspace. Maintained environments pin ReactiveKernels 0.1.535
  (`51c7f28d`), including its nested packages.
- `test/runtests.jl` includes `resolved_kernel.jl` and `nuts_cpp.jl`, which
  compile the emitted C++ with a C++17 compiler (clang++-21 or c++).

## 0.1.36

- Declare SpecialFunctions in `[sources]` at the fork's `dogfood` branch
  instead of its commit `34ca7f6c`, matching BayesianRegressionModels 0.2.497
  and its pinned Distributions fork. A package depending on
  ReactiveKernelMethods now resolves without choosing SpecialFunctions' source
  itself. The resolved code is unchanged today: `dogfood` points at
  `34ca7f6c`. The in-repository test, docs and benchmark environments keep that
  exact commit.

## 0.1.35

- PythonCall setup disables Python bytecode writes before importing bundled
  helpers, preserving installed Julia package trees, including Treebars.
  The policy remains active for later imports in that Python interpreter.
  Standalone examples, tests and benchmark drivers set the same policy before
  their imports; direct consumers start Python with `-B` or
  `PYTHONDONTWRITEBYTECODE=1`.

## 0.1.34

- Require MutatingFunctions 0.1.6 and ReactiveKernels 0.1.510 for the shared
  dense-array addition/subtraction adapters. Maintained environments pin the
  published MutatingFunctions release and ReactiveKernels 0.1.512, including
  its nested packages. Native transitions retain their existing fixed-shape
  storage, caller-input ownership and output-publication contract.

## 0.1.33

- Authored `compile_state_transition` loops now fall back to selective runtime
  cache checks when their derived reads cannot be scheduled statically. Reads
  preserve supplied and assigned cache overrides until invalidation, without
  extra author-maintained state or speculative native target calls. Existing
  static schedules keep their emission. Pass `cache_mode=:static` to require
  one; low-level `resolve_method` retains that default and accepts `:auto`.
- JAX export of a resolved runtime-cache program accepts `prototypes` for
  unavailable carried values, without evaluating recipes to discover shapes.
  Authored transitions supply these layouts from their inputs and hints.
  As with other mapped conditionals, JAX batching may execute target work
  for lanes that do not need it; it does not preserve scalar call counts.

## 0.1.32

- Preserve Julia call arguments when importing bound function calls into a
  state transition. Expressions such as `f(x + step)` are evaluated before
  calling `f`; repeated arguments, literals, captures and nested bound calls
  retain their positional semantics across Julia and JAX execution.

## 0.1.31

- Free update kernels can export final local values with a terminal
  `return tries` or `return tries, accepted`. `compile_state_transition`
  selects these results by name alongside state fields; interpreter, native
  Julia and JAX preserve the selected names and order. Locals initialized by
  the update need no scratch input or state field.
- **Breaking:** selecting a reassigned update argument without explicitly
  returning it now raises an informative error instead of returning its stale
  entry value. Add a terminal return to export the local result, or keep the
  counter in a declared state field. Unknown fields and outputs also explain
  the available authoring forms.

## 0.1.30

- Add explicit post-consumer trace compaction with `register_fit_consumer` and
  `compact_fit_traces`. Verified durable checkpoints and outputs, a current
  consumer validation callback, finalized diagnostics and all shared-block
  owners' releases are required. Removal commits preserve historical hashes,
  every chain's outcomes, diagnostics and provenance before unlinking raw
  files; carries and adaptation inputs remain. Interrupted removal is retryable.
  `fit_ledger` exposes partial/compacted trace disposition; raw readers and
  exact resume raise `CompactedTraceError` rather than silently refitting or
  auditing removed bytes.

## 0.1.29

- Dynamic JAX methods now import callback and module names containing Python
  keywords through the same safe import path as resolved methods.
- `jax_kernels` rejects Python keywords and `__debug__` as export names with
  `ArgumentError`, instead of returning invalid Python. Valid export aliases
  that resemble generated helper names keep their own kernels.
- Native streamed traces retain owned blocks and assemble each epoch once,
  avoiding repeated copying of all earlier draws.

## 0.1.28

- GPU replica fits now treat `lanes` as an upper bound. Before warm-up,
  the runner sizes the physical batch against the process's remaining allocator
  budget, using the exported array shapes and compiled workspace. Sampling
  runs in whole-ladder chunks and judges cold chains at the original admission
  boundaries. The group manifest records the requested width, physical width,
  budget and estimated peak by phase.

## 0.1.27

- GPU station fits use ReactiveKernels 0.1.376. Its JAX exporter prepares repeated station indices once and batches indexed reads with shared branch conditions. Regenerate existing JAX model exports to pick up the changes.

## 0.1.26

- Stream posterior reads into an ordered callback or memory-mapped array with
  Python's `rkm_fits.run_reader` or Julia's `run_reader`. The JAX runner keeps
  shared inputs on the selected device, fuses an optional per-draw reduction,
  and starts with a block that fits its memory budget. Use `tune=True` to
  benchmark block sizes and reuse measured throughput across reports.

## 0.1.25

- **Breaking:** A finalized fit with fewer admitted chains than `min_completed`
  now has status `quorum_failed`. Sampled and finalized attempts report
  `quorum.admitted` and `quorum.required`. Use `fit_ledger(output)` to recover
  the verdict for older outputs. Python and Julia sample readers report the
  shortfall, and the original traces remain available for inspection.

## 0.1.24

- Add `rkm_fits.sample_fits(...)` and `finalize_fit_diagnostics(output)`.
  A GPU job can exit with its traces and outcomes committed, then a CPU job
  can finish the agreement reports. `run_fits` returns completed reports and
  can overlap a batch's diagnostics with sampling the next batch.

## 0.1.23

- Refill replica warm-up lanes as individual temperatures finish and narrow the
  batch as the queue drains. Sampling and admission keep their original groups
  of cold chains.

## 0.1.22

- Add opt-in likelihood replica exchange to the shared lane runner. Each independent ladder
  warms up at the specified temperatures, freezes its tuning and exchanges model positions
  between local HMC transitions. Posterior traces and admission use the cold chains.
  Manifests include per-temperature work, divergences, neighboring swap counts and round trips.

## 0.1.21

- **Breaking:** A completed `run_fits` attempt can report `diagnostics.status="disagree"` when admitted chains exceed the bundle's `rhat_threshold` (default 1.02), or `"unavailable"` when agreement cannot be measured. Use `diagnostics.finite` for the previous all-chain, all-epoch finiteness check. Both runners now report the maximum rank-normalized split R-hat, minimum bulk and tail ESS, the coordinates responsible, and retained divergences. Install `arviz-stats` in the fit runner's Python environment.

## 0.1.20

- Float32 WarmupHMC lane rounds support both ring and online halos with JAX's 64-bit mode enabled. Re-export older Float32 bundles to regenerate the method and its carried state. To reproduce an older ring-halo run, pass `warmuphmc=(; halo=:ring)` along with the original warm-up settings.

## 0.1.19

- `centering_kernels` and `brm_centering_kernels` read BayesianRegressionModels 0.2.387's public centring rows. A random-effect cell's location adds each entry of `location.terms` as `weight * x[coordinate]`, times `exp(x[log_scale])` when the entry names a log-scale coordinate, and the effect `scale * value` of each earlier walk cell in `location.walks`, by its weight. The innovation cells of a zero-start `rw(...)` walk (`family = :rw`) map like random-effect cells. **Breaking:** the rows of BayesianRegressionModels before 0.2.387, whose locations list `factors`, are no longer read; the compatibility floor is now 0.2.387 (was 0.2.332).
- A variance-scaled ICAR field's cells (`car(...; type=:icar, scaled=true)`, BRM 0.2.345 and later) are scaled by `exp(scale.log_scale_shift)` as BRM's rows specify. The kernels ignored that factor, so their map and log-Jacobian for these cells differed from BRM's wrapper; the posterior was unaffected, since map and Jacobian stayed consistent with each other.
- `test/warmuphmc_ode_bundle.jl` and `test/warmuphmc_ode_bundle.py` check that a Float32 warmuphmc bundle of a model with an `rk_ode_rk45_tol` solve evaluates its density and gradient in float32 with JAX's 64-bit mode on and agrees with the Float64 bundle.

## 0.1.18

- `WarmupHMCBundle(..., init="pathfinder_from_start")` runs Pathfinder from the exported start for each chain. Both Pathfinder modes draw from the selected fit and use its covariance diagonal as the first metric. A supplied point must have finite density and gradient. If it yields no fit, Pathfinder retries with Gaussian jitter of standard deviation 0.05, then 1, then uses the supplied point with a unit metric. The default `init="pathfinder"` tries up to ten uniform starts when a random point is invalid or yields no fit.
- **Breaking:** Under `init="pathfinder"`, giving only `FitJob.initial["position"]` now runs Pathfinder from each row. To start directly at those positions, select `init="start"` or also pass `inverse_mass` (ones for a unit metric).

## 0.1.17

- A float32 `WarmupHMCBundle` can use `init="pathfinder"` (the default). BlackJAX's Pathfinder, run under the 64-bit mode a bundle switches on, evaluated the density at float64 points and returned a float64 draw, which a float32 model or centring map rejected (`TypeError: cond branches must have equal output types`). `rkm_warmuphmc.pathfinder_start` now casts every point BlackJAX hands the density to the bundle's dtype, and its start and metric come back in that dtype. The 64-bit mode stays on, as the emitted modules need it for their internal float64 and int64 arithmetic.

## 0.1.16

- `warmuphmc_prototype`'s halo is online by default (`halo=:online`: running sums of the picked leaves, no halo rows), and WarmupHMC's ring (`halo=:ring`) only under `centering=:adapt`, which moves the ring's rows into a new centring frame. A lane's state is then O(d): at d = 3,075 it is 5.1 MB with 128-draw trace segments where the ring's two `recording_target × d` matrices made it 52 MB, which held a 216-lane batch off an 8 GB card. `export_brm_method(...; kind=:warmuphmc)` follows the same default and records the halo in `export.json["settings"]`. Pass `halo=:ring` to keep WarmupHMC's ring at fixed centring. Existing exports are unchanged; a new export without `halo` draws differently for a given seed than the same export under 0.1.14.

## 0.1.15

- BayesianRegressionModels' explicit GPU fits run from the Julia process. With BayesianRegressionModels and PythonCall loaded, the new extension `ReactiveKernelMethodsBRMPythonCallExt` runs RKM's emitted JAX programs in the Python that PythonCall hosts. PythonCall is a new weak dependency (`PythonCall = "0.9"`). The extension defines BRM's two device hooks when the loaded BRM has them, and the returned `execution` names the device and reports compilation, computation and transfer seconds.
- `brm_svi_fit(rk; device=:gpu, subject_group, ...)` and `brm_svi_resume(...; device=:gpu)` advance BRM's station-minibatched SVI on the device (`BRM.brm_svi_device_runner(::Val{:gpu})`). The runner covers both global families, dense and diagonal-plus-low-rank station factors, also mixed in one fit, learned centring, linear coupling, and the exploring, settling and polishing phases. BRM draws the batches and the noise from the checkpoint's Julia RNG; checkpoints and Julia callbacks receive the host state. A streaming prior, sparse sites, a field sweep or local reoptimization raise an `ArgumentError`: use `device=:cpu` for those. With a BRM that provides `narrow_geometry` (0.2.382 and later), the runner stops before an update that reads a diagonal-plus-low-rank factor in that regime, for the global factor or a structured station, with BRM's error naming the factor and the iteration; the host keeps its last synchronized state.
- `WarmupHMCGPU(; chains=4, min_completed=3, seed, output, lanes, float_type, settings...)` is the sampler for `brm_fixed_hyper_fit(WarmupHMCGPU(...), rk, start; device=:gpu)` (`BRM.brm_fixed_hyper_sample(::Val{:gpu}, ...)`): the emitted `warmuphmc_method` on the problem's free coordinates, run on `run_fits` lanes.
- Neither path compiles data values into its programs. The model's data, the fixed packed point and the index and coefficient tables are inputs, so a compilation depends on the model's structure and on array shapes only. With JAX's persistent compilation cache (`JAX_COMPILATION_CACHE_DIR`), an SVI program compiled for one dataset is reused for another of the same shapes.
- `MappedKernel(kernel; mapped)` applies a `PureKernel` to every slice along the last axis of its flagged inputs: a loop natively, `jax.vmap` in JAX.
- `minibatch_svi_method(kernels; ...)` composes one iteration of BRM's station-minibatched SVI from BRM's shared kernels as a resolved method. `MINIBATCH_SVI_STATE`, `MINIBATCH_SVI_DRAWS` and `MINIBATCH_SVI_CONTROLS` name its positional interface.
- `rkm_fits.admitted_draws(output, fit_id)` returns a completed fit's admitted chains' retained draws and log densities, reading one trace block at a time.
- Requires ReactiveKernels 0.1.369 (was 0.1.339), the release whose JAX station reads evaluate events with runtime checks, which BRM's clustered station models need. It also includes the Float32 ODE solve fix of 0.1.367.

## 0.1.14

- WarmupHMC lane batches publish one trace file per round that produces draws. **Breaking:** consumers that opened a lane trace's `file` directly with NumPy must pass the fit's manifest reference to `Store(group_directory).read_arrays(reference)`. It reads and verifies the requested fit's block and also accepts existing standalone archives.

## 0.1.13

- `export_brm_method` accepts a `checkpoint` named tuple to set the central-difference step and the absolute and relative tolerances for its four native gradient checks. The defaults are `step=1e-5`, `atol=1e-4` and `rtol=1e-4`. Exports record the settings alongside the directional slopes. A failed check reports the settings, both slopes of all four directions and, for each direction, the difference between the two at steps from `1e-2` to `1e-7`, so one failed export shows whether the disagreement is evaluation error of the density (it shrinks towards larger steps, as for an adaptive ODE solve) or an error in the gradient, and which settings fit.

## 0.1.12

- `warmuphmc_prototype(...; centering=:adapt, indices)` adapts the centring cells' controls as WarmupHMC's `adaptive_warmup_mcmc` does with `nonlinear_adapt = true` and a candidate-scoring plan. Every good NUTS leaf adds each cell's candidate observations to weighted moments (`:all_good_leaves`). A restarting window selects each cell's first minimal finite loss, and a changed control moves the halo and the current point into the new frame, rolling back on a nonfinite result. `warmuphmc_method` then takes `from_model` and `geometry`; `warmuphmc_centering(prototype)` names the mode. The default stays `:fixed`, and the online halo refuses `:adapt`. `export_brm_method(...; kind=:warmuphmc, warmuphmc=(; centering=:adapt))` exports it, and exports record `centering` in their settings.
- A `QuorumMethod` can carry a per-chain step between rounds (`between`, `between_when`). The native drivers run it after a chain's round. The emitted quorum module exposes it as `between(state)` with `BETWEEN_WHEN`, `round_quorum` runs it, and `run_fits` lanes run it for the flagged lanes.
- `advance_streaming!(carry; stop)` stops after the round where `stop(carry)` holds.
- The centring scorer's moment kernels work on whole columns, with each row's arithmetic unchanged.

## 0.1.11

- Add `warmuphmc_method`, WarmupHMC's adaptive warm-up as one reactive method with the reactive NUTS (DynamicHMC rule), emitted to native Julia and JAX: DynamicHMC's initial step-size search and dual averaging, windows budgeted in gradient evaluations, the halo, the restart test, the diagonal refit and the divergence gate, at fixed centring controls. Each chain steps one gradient evaluation at a time on its own tree. `warmuphmc_prototype`, `warmuphmc_state`, `warmuphmc_randomness` (`:native` or `:replay` with `warmuphmc_replay_tapes`), `warmuphmc_carried` and `warmuphmc_state_spec` build and describe its state.
- Emit a quorum method through the resolver with `jax_source(method, carried)`, whose module also exports `admit` and `summary`. Run a streaming quorum natively with `advance_streaming!`.
- The reactive NUTS tree is split into per-step methods with an opt-in leaf hook (`observe`); its emitted programs are unchanged.
- `export_brm_method(...; kind=:warmuphmc)` exports BRM models with or without centring cells. `run_fits` runs a `WarmupHMCBundle`'s chains on refilled lanes (`lanes=`), judging every fit's quorum after each round of gradient evaluations.
- `warmuphmc_prototype(...; halo=:online)` keeps no halo rows: running sums of the leaves picked in the current window, restarted at every window end, in place of WarmupHMC's ring of `recording_target` rows (two `recording_target × d` matrices per chain). `warmuphmc_halo(prototype)` names the mode; exports record it in their settings.
- The shared streaming recorder writes whole columns; programs emitted from earlier releases loop over coordinates and remain valid.

## 0.1.10

- Preserve sampler field names in generated Julia and JAX transitions. The prepared Julia driver emits supported scalar equations and in-place broadcasts directly. JAX emits supported array equations inside its conditionals and loops. Model callbacks retain their bindings.
- Emit stateful warm-up updates in execution order with named field reads, writes and loop bodies.

## 0.1.9

- Compile a reactive phase point and its separate update methods with `compile_state_transition`. Use `using ReactiveKernelMethods: @kernel` for the stateful forms. Pure phase points use the ReactiveKernels graph, including its choice of producer for each quantity.
- Share a leapfrog update between Euclidean HMC and NUTS, and express Metropolis–Hastings, generalized leapfrog and NUTS tree operations as methods on their state. The compiler schedules field reads, target evaluation, and the ordered updates for the Julia and JAX backends.
- Express the fixed and adaptive warm-up schedules as named update methods on their `@kernel` states.

## 0.1.8

- Define a sampler with `@sampler`, write reactive equations with `@derived`, and use Julia assignments, branches and loops. The compiler infers local storage from physical inputs and shape examples for opaque results.
- Add Metropolis–Hastings, fixed-length Euclidean HMC and dense Riemannian HMC. The same transition supports the interpreter, prepared Julia execution and JAX emission. Julia callers can draw fresh variates from an RNG or replay supplied variates.
- Express NUTS tree construction, leapfrog and the existing warm-up control flows with the shared `@steps` frontend. The NUTS entry points and outputs retain their previous order.

## 0.1.7

- Add `bind_julia_oracle(workspace, oracle!)` for running an emitted Julia transition with different model types through the same compiled sampler. Each workspace owns its argument and scalar result storage.

## 0.1.6

- Add an opt-in fixed-metric NUTS method with BlackJAX and DynamicHMC stopping rules, diagonal or dense inverse mass, supplied randomness and optional leaf histories and probabilities. `jax_nuts_source` emits a cached step with a replaceable joint target or scalar log density.
- Add pre-test `While`, parallel publication in the resolved program, entry-cache specialization with `resolve_method`, and a static black-box call report. `run_resolved` and `jax_source(program)` consume ordered entry values, including cached overrides.
- Require ReactiveKernels 0.1.334 for buffered dense row products in the BlackJAX-rule Julia integrator and typed integer carries in JAX. Typed entry templates support allocation-free replacement of a subset of arguments between native transitions.
- Compile a resolved method with `prepare_julia` and execute it with `transition!`. The generated Julia driver supports counted and pre-test loops, conditional and simultaneous publication, caller-owned array results, and a separately supplied destination-passing gradient. Inspect its expression with `julia_expr`.
- Native bindings can fill array and mixed tuple outputs directly with `into!`, use `prepare_into` for workspace-owned state, and opt into exclusive first-operand buffer reuse with `reuse_first=true`. Native keyed NUTS momentum reuses its RNG and dense Cholesky storage.
- NUTS updates individual checkpoint and tape rows in its native workspace. Recorded transitions reweight only the live leaves.

## 0.1.5

- Require ReactiveKernels 0.1.297 or later, whose JAX emitter converts a stored value to the array's element type as Julia's `setindex!` does. The Float32 centring module is regenerated with it and no longer triggers JAX's mixed-precision scatter `FutureWarning`; its values are unchanged.

## 0.1.4

- `centering_kernels` and `brm_centering_kernels` build native and JAX kernels for every cell family an RKBRMI's `adaptive_centering_cells` rows describe: HSGP basis weights (squared-exponential and periodic spectra; sampled, known and bounded hyperparameters), grouped HSGP level cells (`hsgp_levels = true`; bounded or predicted hyperparameters) and `car` / `cdar` field cells (`fields = true`). Before, an `:hsgp` row, which BRM returns by default since 0.2.330, raised `type NamedTuple has no field log_scales`.
- `brm_centering_kernels` forwards `hsgp`, `hsgp_levels` and `fields` to BRM's `adaptive_centering_cells`. `export_brm_method` in `examples/brm_export.jl` takes the same keywords and uses one selection for its kernels, native sampler, checkpoint and saved cells, and saves it as `centering_options`.
- A simplex scale atom is mapped by the transform its row names: `:stick_breaking` for an RKBRMI's R2D2 shares, `:stan` for an SBBRMI's. Before, every simplex atom used Stan's transform, so an RKBRMI's R2D2-scaled block was mapped differently from BRM's wrapper.
- A row family or HSGP block kind these kernels do not build raises an `ArgumentError` naming it.
- Requires BayesianRegressionModels 0.2.332, whose HSGP block rows name their `kind`, and adds SpecialFunctions as a dependency for the periodic spectrum.

## 0.1.3

- Add resumable `quorum_state` / `advance!` and emitted `begin_quorum`, `advance_quorum`, `round_quorum`, and `judge_quorum`. A storage pause never settles the quorum or repeats admission.
- Add opt-in streamed centring output and `fixed_shared_method` / `fixed_state`: dense per-chain BlackJAX warm-up, within-fit mean inverse mass and minimum step size, then frozen sampling with every chain retained.
- Add the Python `ExportBundle`, `FitJob`, and `run_fits` interface, with stable fit/chain keys, shape-compatible fit batching, complete carry checkpoints, checksummed trace blocks and atomic restart manifests. Preserve all sampling epochs and excluded or nonfinite chain outcomes. Changed-target starts require explicit values and parent coordinate/frame provenance and adapt again. Batches with the same prepared shapes and length share one compilation, and a resume does not rerun completed batches. The root ledger is written at the start and end of a call; `fit_ledger` reads it reconciled with the batch manifests after a hard stop.
- Compile runner GPU work with deterministic XLA operations and autotuning disabled; record compiler options and graph fingerprints. A model without deterministic lowering fails compilation. Synchronization publishes related transition outputs together, preserving their valid caches.
- Scope BlackJAX defaults to the position precision and materialize opaque adaptation state there, preserving Float32 transitions under an x64-enabled caller without changing its configuration.
- Add `streaming`, `kind`, `float_type` and `values` to the BRM export helper. The original full-buffer Float64 export remains the default; the shared runner requires streaming output. A cold `FitJob(initial=...)` without a parent overrides per-chain start positions, controls, step sizes and metrics. Exact resume requires the recorded source, input, precision, environment and batch configuration.

## 0.1.2

- **Breaking:** `adaptive_centering_method` returns a `QuorumMethod` and needs a `log_jacobian` kernel and a `sampler_tuning` binding. The sampler interface becomes `init(key, position, control, window_length, step_size, inverse_mass)`, `step(...) -> (key, state, position, gradient, logdensity, divergent)` and `tuning(state) -> (step_size, inverse_mass)`; `native_adaptive_nuts` and `make_adaptive_nuts` return all three. `centering_state` takes `schedule` and `max_windows` instead of `n_windows`, and a batch of states runs through `run!(states, method; min_completed)` (emitted: `run_quorum`). The driver's `--windows N` becomes `--schedule fixed --max-windows N`.
- Each chain warms up until WarmupHMC's marginal-scale test passes (at most `max_windows` windows), tests its sampling rounds as WarmupHMC does and restarts on failure, and the batch stops at a quorum with WarmupHMC's three admission checks (`CENTERING_STATUSES`). The default driver runs this schedule, three of four chains; left-out chains are reported and saved apart. On the exact synthetic panel it meets max rank R-hat ≤ 1.02 over the admitted chains on seeds 51–56 (`generated/panel/verification.md`).
- Each centring window starts from the previous window's step size and metric, on both targets, instead of restarting BlackJAX's tuning from scratch.
- `centering_kernels` also returns `log_jacobian`. `brm_diagnostics.jl` reads the admitted chains and reports the all-full-chain R-hat.

## 0.1.1

- **Breaking:** archive the original iterative compiler and nested sampler packages under `backup/2026-11-15/`. The old stateful compiler APIs are no longer exported; build fresh methods with `MethodGraph` and `MethodSpec`.
- Start the native/JAX method layer with lazy dependency invalidation, explicit method control flow, and target-specific black-box bindings.
- Author adaptive-centring maps and scoring primitives once as RK kernels, with a shared window method and checked-in Python emission.
- Bind native WarmupHMC and JAX BlackJAX NUTS without translating their samplers.
- Retain separate warm-up and sampling divergence totals through centring-frame changes.
- Report standalone Python sampling through Treebars, including transition counts inside JIT and separate compilation/sampling phases.
- Add `centering_kernels` over public BRM cell metadata and `brm_centering_kernels` through an optional BRM extension. The exact synthetic panel meets its CUDA mixing criterion with eight centering windows, the driver's default, and not with four. See `generated/panel/verification.md` for the synthetic-panel evidence.
- Earlier versions below describe the archived package; its nested packages remain in repository history under `backup/2026-11-15/packages/`.

## 0.1.0

- The iterative-method compiler, moved out of ReactiveKernels at
  [`a7aacf3fb`](https://github.com/nsiccha/ReactiveKernels.jl/commit/a7aacf3fb89c61eb28de1b0746eb858cee64165f):
  `compile_stateful`, `stateful_compiler_bindings`, `functionalize_stateful`,
  `stateful_snapshot`, `compile_state_transition`, `initial_transition_state`,
  `validated_compiled_transition`, `stateful_control_bounds`, the effect and
  observation ports, `rng_provider`, `OrderedRNGReplay`, `prepare_transpiled`,
  `initial_transpiled_state`, `transpiled_endpoint`, `partial` and
  `PartialFunction`. Code that called them from `ReactiveKernels` loads
  `ReactiveKernelMethods` and calls them from there.
- The stateful `@kernel` front end, moved out of ReactiveKernels with the
  compiler. Its `@kernel` (imported explicitly:
  `using ReactiveKernelMethods: @kernel`) builds method-bearing objects with the
  frozen method and recipe source and the definition-time callee and type
  snapshots, and builds free update methods (Mode 2), which ReactiveKernels'
  `@kernel` now rejects; every other body expands as with ReactiveKernels'.
  Its objects wrap a pure ReactiveKernels object skeleton, so their pure
  endpoints work as before. With it come `copy!!`, `KernelObject`,
  `KernelView`, the primitive effect registry and its domain contracts, and
  the registered-kernel resolver (`kernel_registration`, `kernel_rebound`).
- The nested packages `ReactiveKernelsNUTSExamples`,
  `ReactiveKernelsStreamingStats` and `ReactiveKernelsHMCDiagnostics` (same
  names and UUIDs), with the ReactiveHMC, NUTS, WALNUTS, Pathfinder and nutpie
  corpora, benchmarks, receipts and documentation pages.
- The nested package `ReactiveKernelsHMCExamples`: `ReactiveHMCExamples` (the
  ReactiveHMC.jl phase-point and integrator ports, formerly in
  `ReactiveKernelsCompatibilityExamples`), `HMCExample` (the scalar HMC
  transition batched through `replica`, formerly in
  `ReactiveKernelsKernelExamples`) and `ReactiveHMCArtifacts`, the ReactiveHMC
  half of `CompatibilityArtifacts`.
- The motorcycle HSGP HMC driver (`benchmark/brm_hsgp/hmc.jl`), its report and
  receipts, and the historical matched-T HMC receipts, which leave
  ReactiveKernels with its sampler code.
