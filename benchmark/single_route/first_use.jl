# What a session pays before its first transition in native Julia, for one form
# of one sampler. Each form needs a process of its own, because the first one in
# a process also compiles what both use:
#
#   julia --project=<env> benchmark/single_route/first_use.jl emitter|form hmc|nuts [dimension]
#
# `emitter` is `prepare_julia`, and `form` the method's structured form in
# storage that it keeps (`cases.jl`). Both build the same method first. Take a
# project that turns the preference `nuts_workload` off, as test/Project.toml
# does: with it the package's image holds a compiled `prepare_julia` for NUTS and
# nothing of the kind for the form.
#
# Who installs the package has that image. To see their first use, put a copy of
# the tree without `.git` at <depot>/packages/ReactiveKernelMethods/Ab2cD, take the
# preference out of its test/Project.toml, and run the copy's file in the copy's
# test project with JULIA_DEPOT_PATH=:<depot>. The printed `workload` says which
# image a process had.
loading = @elapsed include(joinpath(@__DIR__, "cases.jl"))
const ROUTE = (emitter=rkm_route, form=storage_route)[Symbol(ARGS[1])]
const BUILD = (hmc=hmc_case, nuts=nuts_case)[Symbol(ARGS[2])]
const DIMENSION = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 10

building = @elapsed case = first(BUILD(DIMENSION))
args = case.entry(1)
preparing = @elapsed route = ROUTE(case)
first_call = @elapsed route(args)
later_call = @elapsed route(args)
@printf("%s %s d=%d, workload %s: load %.1f s, build %.1f s, prepare %.2f s, first call %.2f s, second call %.6f s\n",
    ARGS[1], ARGS[2], DIMENSION, RKM._NUTS_WORKLOAD[], loading, building, preparing, first_call, later_call)
