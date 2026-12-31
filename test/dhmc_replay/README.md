# DynamicHMC trajectory replay

The eight Float64 fixtures in `trajectories.toml` record one standard-normal
transition each. They contain every position and gradient in evaluation order,
including the initial state, the energy error and marginal proposal probability
of every leaf, and the step count, depth, termination span and acceptance rate.
The recorded reference used DynamicHMC 3.6.0's `sample_tree` and WarmupHMC
0.3.12's leaf observer and `leaf_weights!`. The reference environment now
tracks the maintained dependencies declared in `Project.toml`; its default
run checks those implementations against the historical fixtures. Updating
dependencies does not regenerate the expected trajectories.

## Check a candidate

Include the standard-library harness from a candidate's test environment.
Pass a function that adapts one sampler transition to the contract documented
on `check_replay`.

```julia
include("test/dhmc_replay/replay.jl")
DHMCReplay.check_replay(my_transition)
```

The adapter receives `(input, value_gradient!)`. Call
`value_gradient!(gradient_buffer, position)` to obtain the log density and
fill the gradient. A sampler taking an already evaluated state should make the
initial call in its adapter. Direction bits are consumed lowest first, with
one meaning forward. `input.uniforms` supplies deterministic proposal choices.
DynamicHMC consumes `-log(u)` for a merge whose log probability is negative.
Replay compares the trajectory and marginal probabilities across samplers
with different proposal selection orders.

Depth counts successful doublings. The last attempted subtree can contribute
to the gradient count and acceptance rate while receiving zero proposal mass.
A turn at a successful doubling includes the joined subtree in the proposal.
The stored `span` uses DynamicHMC's native indices, which can decrease for
a backward invalid subtree. For turning cases, `turn_tests` records the
left cross-span, right cross-span and full-span outcomes in that order.

## Run the reference

Resolve the `Project.toml` in this directory as an isolated Julia environment.
With Pkg source-table support, run these commands from the repository root.

```sh
julia --project=test/dhmc_replay -e 'using Pkg; Pkg.instantiate()'
julia --project=test/dhmc_replay test/dhmc_replay/reference.jl
```

On Julia 1.10, resolve the Git sources declared in the active project together.
On a managed host, the standard repository resolver can use local checkouts
at the revisions in `Project.toml`. With ordinary Pkg the setup command is the
following. It also names the two forks that WarmupHMC needs on Julia 1.10,
since the registered PrecompileTools and RecipesBase 1.4 require Julia 1.12.

```sh
julia --project=test/dhmc_replay -e '
    using Pkg, TOML
    sources = TOML.parsefile(Base.active_project())["sources"]
    specs = [PackageSpec(name=name, url=s["url"], rev=s["rev"]) for (name, s) in sources]
    push!(specs,
        PackageSpec(url="https://github.com/nsiccha/PrecompileTools.jl",
            rev="e1198b45970f68eb507df5088696ce49684c7eff"),
        PackageSpec(url="https://github.com/nsiccha/Plots.jl", subdir="RecipesBase",
            rev="27d626b6ee13fc89bac5a318dba45071931c311f"))
    Pkg.add(specs)
'
```

Run `reference.jl --record` in the resolved environment to refresh the
stored outputs from the inputs. It validates the named turn witnesses against
the momenta observed at the terminating merge before replacing the fixture,
and records the versions used for the new outputs. The default invocation
checks the reference against the stored data without changing that provenance.

## Cross-backend replay

`test/runtests.jl` checks the interpreter, resolved interpreter and compiled
Julia transition against the stored DynamicHMC trajectories and WarmupHMC
probabilities (`test/dhmc_transitions.jl`). To run that check alone, call
`julia --project=. test/dhmc_replay/candidate.jl` from the repository root.
The oracle records calls to the actual target and checks their order.

For both stopping policies, including the complete endpoint and proposal states,
run the following from the repository root with JAX in Python and
ReactiveKernelsJAX in the [checkout environment](../../README.md#install).

```sh
directory=$(mktemp -d)
julia --project=.local-env test/dhmc_replay/cross_target.jl "$directory"
PYTHONPATH=python python test/dhmc_replay/cross_target.py "$directory"
```
