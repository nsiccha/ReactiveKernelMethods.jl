# Adding code to a sampler

```@setup kernels
using Main.KernelPages: code, files
```

The samplers of this package are methods built from texts. Another package adds code to one without copying those texts, in five ways:

- it listens at a point that the method names;
- it keeps a running statistic there with one of the package's accumulators;
- it holds the NUTS tree in a state of its own, which owns the step;
- it puts a routine or a rule of its own in place of a part that the method opens;
- it chooses the texts of a NUTS method by a type of its own.

What added code reads and writes is checked when the method is built. A method without added code is the program it was before.

Every text on this page is one that `test/extensions.jl` or `test/nuts_tree.jl` builds and runs.

## Listen at a point

A NUTS transition names two points, and a chain names a third. A point is a routine that the method calls and that does nothing by itself.

| Point | Where the method calls it | What it passes |
| :-- | :-- | :-- |
| `observe_initial!` | at the first state of a transition | `z` |
| `observe_leaf!` | at every state that a leapfrog step adds, with that state's energy error | `z`, `energy_error`, `index` |
| `observe_chain_start!` | once in a chain of `warmuphmc_method` or `fixed_dense_method`, before its first transition | `position` |

- `z` is the phase point: `z.position`, `z.momentum`, `z.logdensity`, `z.gradient`, `z.velocity` and `z.energy`.
- `energy_error` is the energy of the transition's first state less the energy of this one. Under `:dynamichmc` and `:stan` it is `-Inf` for every state whose log density is not finite. Under `:blackjax`, which is also the rule of `fixed_dense_method`, it is `-Inf` where that difference is NaN, and `+Inf` for a state whose log density is `+Inf`. The transition's output `acceptance_rate` is the mean of `exp(min(energy_error, 0))` over these states, so under `:blackjax` such a state counts there as accepted.
- `index` is the number of the state in the order of integration, counted from 1. The first state of the transition is number 0.
- `position` is where the chain starts, in the coordinates of `z.position`. No momentum is drawn there yet, so this point passes no phase point.

An observer is a state that defines a routine under the name of a point, and no routine under another name: a helper is a routine of the module, as the test's `call_through!`, or an update of a state that the observer holds, as `call!` of the test's `counts_calls`. The routine at a point takes those of the point's values that it names:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel energy_watch", to=r"^end$", limit=12)
```

Every builder of a NUTS method takes observers by keyword: `reactive_nuts_method`, `nuts_advance_method`, `nuts_segment_method`, `warmuphmc_method` and `fixed_dense_method`.

```@eval kernels
code("test/extensions.jl"; from=r"^\s*forward = method_text\(reactive_nuts_method\(; value_and_gradient=target, observers=\(energy_watch, leaf_count\)\)\)$")
```

Observers run in the order given, which the test reads off the method's text. A point without a listener leaves no instruction in the program, and the statements of a listener stand in the method's text in the place of the point.

## What an observer reads and writes

An observer **reads** the values that a point passes, its own fields, and the names in its header. It **writes** its own fields. An assignment to a name declared with `local` stays inside the call. For instance, `local count = 0` in one method gives it a private counter. Another method and an output named `count` still see the observer's field. It writes nothing else: no quantity of the method, no field of another observer, no name of its header, and nothing through a value that a point passes. The method therefore computes with an observer what it computes without one, and the draws are the same.

A header names what the observer depends on besides the points:

| A name in the header | Example | Where |
| :-- | :-- | :-- |
| an input of the method | `max_depth` | every builder |
| the number of doublings done, 0 while the first tree is built | `num_doublings` | every builder |
| the step size and the depth limit of the transition under way | `step_size`, `max_depth` | the two chains, which keep them in their state |
| the transitions since the last restart, and the number of restarts | `epoch_transitions`, `restarts` | `warmuphmc_method` |
| a setting of a chain's prototype | `n_draws` | the two chains |
| an input of the observer's own | `limit` | every builder, with `inputs` |

A setting is a keyword of the prototype's builder, `warmuphmc_prototype` or `fixed_dense_prototype`. Any other name of the method is refused when the method is built, and the refusal says what the name is and how to take it.

Load the JAX printer with `using ReactiveKernelsJAX` before emitting code. An emitted entry returns a field of an observer when `outputs` names it, as in `jax_nuts_source(method; outputs=(nuts_outputs(method)..., :worst))`. A function of Julia that the observer calls is written into a JAX module where ReactiveKernels has a translation of it, or can write the function's own code, as it does for `divrem`. Where it can do neither, writing the module stops with an error that shows the call.

A caller that resolves the method itself names the field as one more output, and takes the entry for those outputs from the function that gives the method's own, with the keyword `outputs`: `nuts_inputs(method; outputs)`, `nuts_segment_inputs(method; outputs)` or `nuts_advance_inputs(method; outputs)`. The test resolves and runs a method with this helper:

```@eval kernels
code("test/extensions.jl"; from=r"^\s*run_program\(method, prototypes, valid, outputs\) = begin$", to=r"^\s*end$")
```

On the leaf step it asks for the count of `leaf_count` beside the step's own outputs, twice:

```@eval kernels
code("test/extensions.jl"; from=r"^\s*outputs = \(nuts_advance_outputs\(leaf\)\.\.\., :visited\)$",
    to=r"^\s*second_leaf = run_program\(leaf, carried, nuts_advance_inputs\(leaf; outputs\), outputs\)$")
```

Without the keyword a list is for the method's own outputs, and a resolve for a field of an observer can be refused with the name of a source that the list lacks. The values for the list come from the prototypes (`reactive_nuts_prototypes`, `nuts_segment_prototypes`, `nuts_advance_prototypes`). The list has a field of an observer where a call reads the field as it was left. On the leaf step that is every field that a leaf builds on, as a count or a largest value: one call makes one leaf, and `observe_initial!` runs only in the call that begins a transition. So the caller of the leaf step carries such a field as it carries the tree: the first call takes the field's value from the prototypes, and every later call takes what the call before returned for it. A caller that gives the prototype's value at every call gets the count of one leaf from every call, and nothing refuses that. `nuts_advance_result` takes the values of `nuts_advance_outputs(method)` alone, so the field is read from the program's result beside them.

## An input of the observer's own

A name in the header that the method does not have is an input that the observer adds:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel error_count", to=r"^end$", limit=12)
```

The builder takes an example of every such input, by name. The spelling is the same on every builder:

```@eval kernels
code("test/extensions.jl"; from=r"^\s*counted = nuts_advance_method\(; value_and_gradient=target, observers=\(error_count,\), inputs=\(; limit=0.5\)\)$")
```

- **The example gives the input its type.** A floating-point example takes the method's floating-point type, whatever precision it was written in. An integer stays an integer and a flag a flag.
- **A value given later takes the example's type.** `reactive_nuts_state` and `reactive_nuts_prototypes` take the value as `inputs=(; limit=0.5)` too. A floating-point input takes a real number, an integer input an integer, a flag a flag, and an array an array of as many dimensions. Any other value is refused, by the Julia entries and by the emitted JAX entry alike. A whole floating-point number such as `2.0` is no integer.
- **A NUTS state gives an observer's field a size on each axis.** It is one of these:
  - the dimension, the depth, or the `2^depth` states of the longest trajectory. A segment's state also follows its transitions and, under a low-rank metric, its directions;
  - the size of an array that is given in `inputs`. A field that the text starts as `zero(edges)` has as many entries as the `edges` that the state is given, whatever size the example had. An axis with one entry in the example is the exception: it is one entry in every state, since Julia repeats such an axis beside any other. Give an example with two entries or more there, or say `axes=(; edges=(:own,))`. A method with a text that ties sizes other than by one number is the second exception, below;
  - a fixed number, as in `Vector{typeof(x)}(undef, 10)`. An axis of 1 stays 1.
- **Two axes of added arrays that have the same number of entries in the example count as one size.** So a text may multiply a square table by a vector. Where a field has that size, the values given later have to agree there too, and are refused by name otherwise. If the two may differ, give them examples that differ.
- **A text that ties sizes other than by one number keeps the sizes of the examples.** `joined = vec(table) .+ offsets` fits a table of 2 by 3 beside 6 offsets, and no second example that the build makes fits it. The method is then built at the caller's sizes for every added array that `axes` does not name, also for one that this text does not read. A number that the text makes of them is right for every size that fits. A field keeps the size that it had at the examples, as `joined` does and a field from `zero(edges)` in the same method, and a state that gives another size there is refused by the field's name. Build the method with examples of the sizes that the states have. For an array that no text combines with another, `axes=(; edges=(:own,))` gives its fields the size of the array that a state is given, unless a text of the method ties an axis of that word, as below.
- **`axes` says what an axis of an added array follows,** by name and with one word for each axis, as in `inputs=(; table=ones(1, 1)), axes=(; table=(:own, :dimension))`. `reactive_nuts_method`, `nuts_advance_method` and `nuts_segment_method` take it. An array that `axes` does not name is read by the numbers of its example, as above.
  - `:dimension` is the length of the position and `:max_depth` the depth limit. The axis has that size in every state, whatever number the example has there. A value that is given later with another number is refused by name, by a state and by the entries.
  - `:own` is a size of the array's own, which a state takes from the value that it is given. Unless a text ties an axis of that word to another, as below, the number of the example does not count, and an example with one entry is no exception.
- **A text that combines two axes of added arrays ties them.** In `misfit = observed .- table * z.position`, with `table` given as `(:own, :dimension)`, `table` has as many rows as `observed` has entries. The two have to agree in the examples and in every state. Where a field has their size, as `misfit` has, a state in which they differ is refused by name. The word `:own` does not part what a text combines. A method with such a text is built by the numbers of the examples on every axis that `axes` calls `:own`, as on the axes of an array that `axes` does not name:
  - two of these axes with one number of entries in the examples are one size, also where no text combines them. Give an axis that no text combines with the others another number of entries in its example. Where a field has that size, the refusal of a state that gives them different sizes names the arrays and says this;
  - an axis with one entry in its example is one entry in every state, whether `axes` calls it `:own` or does not name its array. Give the example more entries there;
  - an axis of 5 entries in its example is still no position, nor one of 7 the depth. A text that combines such an axis with the position is refused where the method is built, in words that point to `axes`.
- **Any other size is refused where the state is built,** as the squared dimension of `vec(x * transpose(x))` is, and so is a length that a number in `inputs` gives: the state takes sizes from arrays. A chain, built at its prototype, holds such a field.
- **The shapes of a method with an extension are worked out at two examples,** of 5 and 18 coordinates and depths of 7 and 8. This is how it tells the dimension from a fixed 5. A text that fits the first example alone is refused there, as one that multiplies the position entry by entry by an added array of 5. Where the array is meant to have the size of the position, say so, as `axes=(; weights=(:dimension,))`.
- **The length in `Vector{typeof(x)}(undef, n)`** is an integer, an input such as `max_depth` or a power of an input such as `2^max_depth`. Another expression in that place, as `max_depth + 1`, is refused where the text is defined. A name in that place stands for an integer, for an input that the text does not assign, for a field of such an input, or for a copy of one of these. Any other name is refused where the method is built, as after `levels = max_depth + 1`, since the build does not know its value. A call whose number is larger than the one that the array was made for is refused at its start: make a new state with the larger number, or write the larger arrays first and the number after them. In an emitted JAX module, plain `jax.jit` does not refuse a traced number that did not come through the module's writer for it.
- **On a chain the example is the input's value** in every chain, unless the prototype that a chain's state is made from has a field of that name.
- **An example is refused** under a name that the method has, under a name that no header takes, and for an input that no text of the observer reads.

In the emitted JAX module an integer input has the integer type of JAX's mode, 32 bits unless `jax_enable_x64` is set. The C++ entry takes the added inputs in a typed record. A field that an initialiser of the record leaves out is 0, as C has it, and the call runs with 0. A record that is declared without an initialiser holds whatever its memory held, so its caller sets every field. The field of an input is its name behind `rk_`, as in `rk_limit`. The record of the results is `rk_result`, so an input named `result` has the field `rk_v_result`.

## Keep a running statistic

The package's accumulators are states with their own updates: `welford` for a running mean and covariance, `dual_averaging` for a step size, and `shifted_sums` for sums of values and of their squares. [The warm-up schedules](samplers/warmup.md) show their texts. The package does not export them; a text that holds one imports it by name, as in `using ReactiveKernelMethods: shifted_sums`. An observer holds an accumulator as a method of the package does, and calls its updates:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel leaf_sums\(", to=r"^end$", limit=14)
```

- **The accumulator keeps its values in fields of the observer.** The observer's own text assigns each of them, and that assignment is the field's start and its shape. An update of the accumulator writes those fields and nothing else of the method.
- **A value that the accumulator only reads is an input in the observer's header,** given where the accumulator is held, as `aim` is in `leaf_averaging` below.
- **`shifted_sums` reads how many values its sums hold, as `count`.** Whoever holds the sums counts them, so the observer keeps the count in a field of its own: 0 where it starts the sums, and one more with each value it adds. Without `count=` the state is refused where it is held ("has no value for its input count"). With the count the sums give `sums.mean` and `sums.sd`, the mean and the corrected standard deviation of each coordinate; `sd` is NaN below two values.
- **Each accumulator keeps its values in fields of its own.** Two accumulators of one observer that are given the same field, and whose updates both write it, are refused when the method is built: the second would be the first, written once more. Two may read the same value. Nor does an accumulator write a value which another one keeps as its own, as `sums.delta` is: an update that assigns it is refused, whether the accumulator was given the value where it is held (`other = resets(sums.delta)`), or its update is told the value or handed the other accumulator at the call. It may read such a value.
- **The arguments of an update mean what they mean in Julia.** What an update is told where it is called, as `z.position` in `add!(sums, z.position)`, it reads. A write into an array that it is told, as `x[i] = v`, `x .= v` or `copy!(x, v)`, reaches the caller's array. An assignment to the name, as `x = 2 .* x`, gives the name a new value, and the caller's stays as it is. An update that assigns the name and then neither reads it for anything else nor returns it is refused when the method is built. Where the update both writes into the array and gives one of its two names another value, or where an equation gives the array, the update has a copy, and the method is refused if a later line misses a write. Return the new array there, as in `x = add!(x, y)`. A named tuple, a random stream or a state that is handed whole to an update is the caller's own: `copy!(r, q)` gives the caller's the whole value, `r.counter = 0` writes its field, and a random stream moves with each draw. An assignment to the name of a named tuple or a stream, as `r = (; r..., counter=0)` or `r = q`, gives the name a new value, and the caller's stays as it is. An update that writes into such an argument or draws from it, and gives the name another value in a later line, is refused when the method is built, and so is an assignment to the name of an argument that holds a state. Give the new value a name of its own there. If the update gives the caller's own name another value, as `d = (; d..., low=1.0)` in an update that is called as `act!(d)`, its argument stays what the call gave, as in Julia. An update that also writes into one of the two is refused there. An accumulator writes a field of the observer only where it was given that field where it is held. Two arguments still follow a later line without an error, where Julia's keep the value of the call: one that holds a state, after the update gives the caller's name of that state another state, and a field that an equation computes, in a named tuple, after a write to what the equation reads. Read the field in a line before.
- **What is handed whole is no copy.** An update that is handed the phase point `z` or another accumulator whole, and assigns a field of it, writes that field itself. The text is refused where the field is the method's, as every field of `z` is, and where the other accumulator keeps the field as its own. Where the field is one of the observer's own, the text is built and the write arrives. A second name for a record, as an equation `again = kept` gives one, is the same record and no copy, so a write through one name shows through the other.
- **`held = copy(z)` is a copy of the phase point.** Its fields are fields of the observer, as `held_position` and `held_logdensity`, and `outputs` can name one. An observer that gives such a name a value of its own, as in `held_position = 2 .* z.position`, is refused: the two would be one value. The `inverse_mass` of a low-rank metric is no such record but one value with the metric's three parts, and an observer that copies it is refused when the method is built.

A value that an accumulator computes is read with a dot, as a method of the package reads it. It is a quantity of the method under the accumulator's name: `averaging.step` is `averaging_step`. This observer tells `dual_averaging` the acceptance probability of each state of a transition, `exp(min(energy_error, 0))`:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel leaf_averaging", to=r"^end$", limit=20)
```

`observe_initial!` assigns the five fields, and `restart!` on the next line assigns them again. The first assignments are needed: a name given to an accumulator is a field of the observer only where the observer's own text assigns it, and that assignment is its type and its shape. A field that the text only updates, as `visited += 1` with no `visited = 0`, has neither: `reactive_nuts_method`, `nuts_segment_method` and `nuts_advance_method` refuse such an observer, with `cannot infer sampler layout for visited`.

**The build has to know the shape of the right side of that assignment.** It knows that of dotted calls, of sums and of matrix products, also of a vector times a matrix of one row (`x * transpose(x)` or `x * x'`), and `transpose(x) * y` of two vectors is a number, as in Julia; of several numbers that a pure function of Julia returns together (`half, rest = divrem(k, 2)`), of one number that such a function makes of a named tuple or a tuple of numbers (`width = gap_of((; low, high))`); of a number, or of several together, that a function marked `@traceable` makes of arrays (`near = all_near(before, after, 1e-9)`); and of a kernel of the module (`y = mine(x)`, with `mine` a `@kernel` of the same module; for one with several results, `r = mine(x)` and then `r.low`). An argument of such a call may be an expression, as in `y = mine(2 .* x)`, and the call may stand inside one, as in `y = z .+ mine(2 .* x) ./ 2`. On the interpreter and as compiled Julia the argument is computed once, before the kernel's equations, also where they read it twice. The tests compare the values in JAX and compiled C++ too. They count calls of the argument only in Julia. Such a call can give a keyword, leave out an argument that has a default, and have a splat, as a call of a Julia function can: `y = mine(x; rate=0.25)`, `y = mine(x)` and `y = mine(both...)`. Where a default is left out, the build runs nothing to find its shape: it knows that of a number, as `rate=0.5` and `last=length(x)` give one, and not that of an array, for which the refusal says to hand the argument over. A call that the kernel cannot take is refused where the text is defined, wherever it stands in the statement, in the words of ReactiveKernels and with the call as you wrote it: "`mine(v = x)` gives the keyword `v`, but the kernel `mine` takes `v` by position: write `mine(x)`". A call of a kernel that is defined below the text is asked where the method is built. A function that a value of the method holds is not called: for `y = model.scale(x)` with an input `model`, give the function itself in `bindings=(; scale=...)` and write `y = scale(x)`, or call a function of the module. Among the equations of a state, `p = mine(x, y)` alone makes a phase point, which takes the name of a quantity for every input; there such a call stands inside a larger right side, or gives several results by their place, as in `low, high = mine(x; rate=0.25)`. `(; low, high) = mine(x, y)` makes a phase point there too. For its shape the kernel's equations are asked with the argument as it is written: with a transposed vector for `mine(transpose(x), y)`, as an equation that has `transpose(x)` in it is. After `r = transpose(x)`, the product `r * y` is refused, since a name keeps a transposed vector as a matrix of one row: write `dot(x, y)`, or `transpose(x) * y` in one equation. It is refused too where `r` started from a matrix of one row, and where an example in `hints` or an input is a transposed vector. So is an equation that reads `r` and has no shape that the build knows, also where its result has an example, and a function of `bindings` that is given `r`, unless the build knows one shape of its result for both. A comparison of such a part is refused as well: `r * y == 5.0` compares a number for the transposed vector, and a vector of one entry for the matrix. The same holds in a chain and for `r * y in (5.0, 6.0)`. The build does not see a comparison inside a function, neither in one of your own nor in one that you hand to `any`, `count` or `findfirst`: `any(v -> v == 5.0, (r * y, z))` is built, and compiled Julia can give another value than Julia, without an error. The same holds for a generator over such parts, as `any(v == 5.0 for v in (r * y, z))`. Write `dot(x, y)` there in place of `r * y`, and give a function the vector `x` in place of `r`. The build also finds a transposed vector by the type that Julia infers, as in `r = transpose(f(x))` with a function `f` of your own. That type can leave open whether `r` is a transposed vector or a matrix. Then only a line that treats the two differently is refused. For a vector, write `r = vec(f(x))` and then `transpose(r) * y`. For a matrix, start from an array of its size and fill it: `r = zero(A)` and then `r .= f(x)`. Julia can also infer no type at all, as for an `f` whose branches return different number types. The method is built then. Compiled Julia stops at a result whose axes are not those of its example, and `jax_source` refuses a line whose result has another number of axes than its example, or can have, since JAX keeps a transposed vector like a vector. A method whose function reads a global without `const` is built too, and `jax_source` refuses it with the name of the global: declare it `const`, or make it an input. Where the build knows no shape, the method is refused with `cannot infer sampler layout for <field>`. The refusal shows the equation and names two ways out. In an observer the first one works: a line before that one starts the field from a value whose shape the build knows, as `zero(z.position)` does. The second one, `hints`, is for `compile_state_transition`; no builder that takes observers has that keyword.

For a call such as `near = all_near(before, after, 1e-9)`, put `@traceable` on
the method Julia selects for those arguments. To infer the result from a
recorded method, the builder checks that the method matches the call. You can
omit keyword arguments that have defaults. Give positional arguments explicitly
when filling in their defaults would select a method again. The mark records
source for translation. It does not prove purity or make writes to inputs safe.

A copy such as `out = result` can give `result` the layout of `out`.
A hint can also supply the layout. Neither determines which Julia method runs.
For example, if `probe(v) = v[1]` is marked and an unmarked
`probe(v::Vector{Float64}) = v[1] + 10` is more specific, `probe([2.0])`
must give `12.0`. ReactiveKernelsJAX 0.1.23 could emit the broader method and
give `2.0`. Version 0.1.24 corrected the selection. Version 0.1.25 could
refuse this export when `v` had no annotation, even when the caller supplied
`types=(; v=Vector{Float64})`. Version 0.1.26 uses the supplied type in that case.
An explicit `v::AbstractVector` still allows views, so export can stop when
the choice of method depends on whether `v` is a view.

ReactiveKernelsJAX 0.1.29 also accepts an explicit conversion to `Float32`
after a choice between `Float64` and `Float32`, as in the HSGP scale.
This works even when a helper returns the choice.

Regenerate affected modules with ReactiveKernelsJAX 0.1.31 or later.
If the module uses prepared data, run `prepare_data` again.

The method is built and run as any other, here with both observers and an example of `aim`. `ext_target()` is the test's target, and `EXT_ARGS` holds its key, position, step size, inverse mass and depth limit:

```@eval kernels
code("test/extensions.jl"; from=r"^\s*aim = 0\.8$", to=r"^\s*run!\(state, method\)$", limit=5)
```

### Over a whole run

With `reactive_nuts_method` the loop over transitions is the caller's. A statistic begins at `observe_initial!` there, and one that goes on over several transitions is the caller's to carry: in as an input of the observer's own, out as an output.

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel tally\(counter\)", to=r"^end$")
```

`warmuphmc_method` and `fixed_dense_method` have the loop inside, and they keep an observer's fields in the chain's state. **In a new state every field of an observer is zero, and a flag is `false`. A field keeps its value from one transition to the next and from one round to the next.** A statistic over a whole run starts at `observe_chain_start!`, which each of the two chains calls once, before its first transition:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel chain_moments", to=r"^end$", limit=12)
```

- The call stands in the chain's first round. The fields of a state that is read before that round are zero, whatever the observer starts them with.
- A chain that goes on from the values another one carries has begun. It is not called again, and its fields are what they were.
- The warm-up does not call the point when it restarts. An observer that begins again there names `restarts` in its header and compares it with the number it saw last.
- A builder that takes examples refuses an observer that defines this point.

The JAX module of `jax_source(method, warmuphmc_carried(method))` keeps each field that a routine writes, also one that no text reads, if it is a real number or an array of them. A name that an equation of the observer gives, as `doubled = 2 * limit`, is no value of the module: Julia computes it when it is read.

`welford` reads `eye` beside its matrix, so `chain_scatter` takes its shape from `eye`, an array that the caller adds as `inputs=(; eye)`. A chain is built at its prototype, so the field has the array's own size there. A state of a method built by `reactive_nuts_method` gives it the size of the array that the state is given, as said above.

## Hold the tree in a state of your own

An observer reads a transition and changes nothing of it. A sampler that changes the metric, the step size or anything else between two transitions owns the step. Its state holds the NUTS tree and calls it:

```@eval kernels
code("test/nuts_tree.jl"; from=r"^@kernel scaled_nuts", to=r"^end$", limit=20)
```

`nuts_tree` makes the tree for a target, a rule and a metric. `bindings` gives it the name that the text calls:

```julia
inputs = (; z, scales, trajectories=0, visited=0, step_size, max_depth, key, window)
nuts = nuts_tree(; value_and_gradient, rule=:stan, metric=:diagonal)
method = compile_state_transition(scaled_nuts, :step!, inputs;
    bindings=(; nuts), outputs=(:z, :trajectories, :visited, :states))
```

**Which of the two to take.** Give an observer where you want to know something of a transition, such as a count, a largest value or a mean over its states. It works on every builder of a NUTS method, the chains among them. Hold the tree where your method does something with the result: here it sets a new metric after every `window` transitions.

The example assumes a target `value_and_gradient(position, control)` that fits the position. Its author supplies these values:

| Input | What it is | At the next call |
| :-- | :-- | :-- |
| `z` | the phase point, `(; position, inverse_mass)`, and `control` where the target reads it | the `z` that the method returned |
| `scales` | one positive scale for each coordinate | the same |
| `trajectories`, `visited` | the two counters, 0 at the first call | the values that the method returned |
| `step_size`, `max_depth` | a positive step size and a depth limit from 1 | the same |
| `key` | what names the draws of the transition | a fresh key |
| `window` | the number of transitions between two changes of the metric, from 1 | the same |

- **`step!(tree)` makes one transition of `z`.** With the same key it gives the draw of `reactive_nuts_method`. An update that calls `step!(tree)` twice gives `key` a new value between the two calls. Otherwise both use the same draws.
- **The metric is `z.inverse_mass`.** It is a vector for `metric=:diagonal` and a matrix for `metric=:dense`. Assign it after `step!(tree)`, for the next transition. A listener runs inside a transition. One that writes `z`, what the tree was given, or a value from which an equation computes either is refused when the method is built.
- **`z` comes back with the fields that it was given.** Give it `logdensity` and `gradient` too, the values at `position`, and they come back with the new position. A transition then does not evaluate the target at its first state.
- **`observe_leaf!` and `observe_initial!` take an update of your state.** The points are those of an observer, and pass the same values: `z`, `energy_error` and `index` at a leaf. The update names those that it takes, and writes values of your state. A tree that is given no listener leaves no instruction for one in the program.
- **`visited` counts the leaves of all transitions, and `tree.n_states` those of the last one.** Both count a leaf that diverged.
- **`tree.name` reads what the last transition returned,** for the names of `nuts_outputs(method)`. Any other value of the tree is refused by name, since its text may change from one version to the next.
- **`divergence_threshold` is 1000** where the line that holds the tree leaves it out.

A state can hold several trees. Each has its own rule, metric, draws and limits. Trees that move the same `z` are made from the same target, metric and float type.

## Another implicit step for Riemannian HMC

`riemannian_hmc` opens its implicit step, `generalized_leapfrog!`. A routine bound under that name stands in its place. It takes what the step takes, and calls the step it replaces as `next`:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel half_step!", to=r"^end$")
```

```@eval kernels
code("test/extensions.jl"; from=r"^\s*build\(step_size, n_steps; kwargs\.\.\.\) = riemannian_hmc", to=r"kwargs\.\.\.\)$")
```

The test builds the method with `build(0.125, 3; bindings=(; generalized_leapfrog! = half_step!))`, and its result is that of the standard method at half the step size.

In a routine that is bound so, `next` is the routine it replaces, whatever else has that name where the routine was written. The routine therefore means the same in every module. In every other text `next` is a name like any other. The routine reads its arguments and what they hold, and writes of the phase point what the standard step writes. An assignment to the name of an argument, as `step_size = step_size / 2`, changes the routine's own copy, so a routine that then reads the name nowhere is refused when the method is built.

## Another step-size rule for the warm-up

The chain of `warmuphmc_method` holds its step-size rule as a state. `step_size_rule` has another state held in its place. The chain uses this much of a rule, and a rule gives all of it:

| What the chain uses | |
| :-- | :-- |
| the input `target` | the target acceptance rate |
| the update `restart!(step_size)` | resets the rule. After a search or an adapting restart, the chain uses this exact step first |
| the update `fit!(acceptance)` | updates the rule with one transition's acceptance rate |
| the value `step` | the proposal after a fit, used for the next transition unless the chain restarts |
| the value `average` | the step to keep when adaptation ends or an adapting epoch restarts |

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel kept_step\(", to=r"^end$", limit=12)
```

The first transition after a search or an adapting restart uses the exact step passed to `restart!`. A custom rule that changes `step` during `restart!` can no longer override that first step. The chain takes the rule's proposal after `fit!`.

With an adaptation limit of `L > 1`, the chain calls `fit!` after transitions 1 through `L - 1` of each epoch. It takes `average` after transition `L` or when restarting, even if the restart comes earlier. With a limit of 0 or 1, the chain skips `fit!` and searches again after a restart. In either case `average` must be safe to evaluate before a fit because `ifelse` can evaluate both arms.

The rule's other inputs are its own. The prototype carries them as `da_<name>`, so the prototype is built with the same rule and with their start:

```@eval kernels
code("test/extensions.jl"; from=r"^\s*kept_prototype = warmuphmc_prototype\(Float64, 2; small\.\.\., step_size_rule=kept_step,$",
    to=r"^\s*kept = rounds\(kept_prototype, 60; step_size_rule=kept_step\)$")
```

A rule may hold a state in its own text, and that state may be the package's dual averaging (`using ReactiveKernelMethods: dual_averaging`). The rule gives it the rule's own values to keep and calls its updates from its own. The rule below adds nothing to dual averaging: its prototype carries the five values that the standard one carries, and a chain with it takes the step sizes of the standard chain. A rule that differs from dual averaging in one place starts from this text:

```@eval kernels
code("test/extensions.jl"; from=r"^@kernel holds_averaging", to=r"^end$", limit=12)
```

A rule's header may also name two counts of the chain. `epoch_transitions` is the number of transitions since the chain last restarted: the first `fit!` after a restart is told 1, and `restart!` itself is still told the count before it. `restarts` is the number of restarts, with the one under way. A window that closes without a restart changes neither count. An update of a rule writes the rule's own values, and not what it is told.

A rule state is taken by `warmuphmc_method` and by `warmuphmc_prototype`. `fixed_dense_method` has no such keyword. `nuts_segment_method` has a keyword of the same name that takes another thing: a `PureKernel` that the segment calls after every transition, as `dual_averaging_rule(float_type)` is. It refuses a rule state.

## Choose the texts of a NUTS method by a type

A stopping rule can be a value of a type besides the Symbols `:dynamichmc`, `:stan` and `:blackjax`. `DynamicHMCRule()`, `StanRule()` and `BlackJAXRule()` give the methods of those Symbols. `nuts_pieces(rule, metric)` returns the texts that a method is built from, and `merge(pieces, observer)` returns them with one more observer behind those they have.

The pieces say which rule they are of, and a method takes its test of a turn from them. So the pieces of `:stan` and of `StanRule()` give Stan's method wherever they are built from: under a builder that is given them as `pieces=`, under `warmuphmc_method`, which has no `rule`, and under a rule type of another package that builds on them. With pieces of DynamicHMC's rule or of Stan's a builder's `rule` is left out. Pieces of BlackJAX's rule are given together with `rule=:blackjax`, because the kernels of a method are those of the builder's `rule`. A `rule` of the package beside pieces that are of another rule is refused.

Another package describes its own method with a type and one method of `nuts_pieces`. In the excerpt `R` is the test file's name for this package, `const R = ReactiveKernelMethods`:

```@eval kernels
code("test/extensions.jl"; from=r"^struct CountedRule", to=r"^R\.nuts_pieces\(::CountedRule")
```

After `using ReactiveKernelMethods` a package writes the five exported names alone, and adds its method as `ReactiveKernelMethods.nuts_pieces(::CountedRule, metric::Val) = ...`.

`reactive_nuts_method(; value_and_gradient, rule=CountedRule())` is then the method that `observers=(leaf_count,)` gives, and observers that its caller adds run behind the rule's own. The method can choose by the metric as well, as in `nuts_pieces(::CountedRule, ::Val{:dense})`.

A rule type of another package takes DynamicHMC's kernels in this version, whatever its pieces are built on. So its pieces are built on `DynamicHMCRule()`, as those of `CountedRule` are, or on `StanRule()`, whose texts are DynamicHMC's with another test of a turn. Pieces built on `BlackJAXRule()` are refused under such a type where the method is built. A method of BlackJAX's rule takes an observer by the keyword, as in `reactive_nuts_method(; value_and_gradient, rule=:blackjax, observers=(leaf_count,))`.

```@eval kernels
files("Every text of this page, with its tests" => "test/extensions.jl",
    "The state that holds the NUTS tree, with its tests" => "test/nuts_tree.jl")
```
