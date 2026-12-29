# The test files in groups, one group per process. test/groups.toml names the
# groups; .github/workflows/test.yml runs each as a job of its own.
#
#   julia --project=<environment> test/groups.jl <group>    run one group
#   julia test/groups.jl --plan [<request>]                 print a request's groups as a JSON list
#
# A request is `all` (the default) or group names joined by `+`, a comma or a
# space. A name that is no group stops either call before any test runs.
#
# A group runs test/runtests.jl itself with every `include` of a file outside
# the group left out, so the runner's own lines (its `using`, its conditions)
# hold for the group as they do for the whole suite. Then come the group's
# files that stand outside the runner. Each file runs inside a test set of its
# own: a failing file neither stops the files after it nor loses its counts.
#
# What a run prints, one line per file and one at the end:
#
#   === FILE END <file> pass=<n> fail=<n> error=<n> broken=<n> skipped=<n> secs=<s>
#   === GROUP END <group> files=<n> pass=<n> fail=<n> error=<n> broken=<n> skipped=<n> secs=<s> result=passed|failed
#
# `broken` counts `@test_broken` and `@test_skip`; `skipped` is the `@test_skip`
# part, including when another test in the same file fails. The process ends
# with code 1 when a file failed or errored, when a file of the group did not
# run because a condition of test/runtests.jl was false, or when a file skipped
# more tests than test/groups.toml declares for it under [skipped]. Many test
# sets skip themselves when a tool they call is missing (the JAX Python named
# by RK_JAX_PYTHON, for one), and such a run must not read as a pass.
module TestGroups

using Test, TOML

const TEST_DIR = @__DIR__
const RUNNER = joinpath(TEST_DIR, "runtests.jl")
const TABLE = joinpath(TEST_DIR, "groups.toml")
const RESERVED = ("all", "rest")

function stop(message)
    # On a hosted runner the prefix puts the message on the run's page as well.
    println(stderr, haskey(ENV, "GITHUB_ACTIONS") ? "::error::" : "", "test/groups.jl: ", message)
    exit(2)
end

is_include(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 2 &&
    ex.args[1] === :include && ex.args[2] isa String

# Every file test/runtests.jl includes, also inside its `if` blocks, in order.
function runner_files()
    files = String[]
    walk(ex) = ex isa Expr && (is_include(ex) ? push!(files, ex.args[2]) : foreach(walk, ex.args))
    walk(Meta.parseall(read(RUNNER, String); filename = RUNNER))
    files
end

# The table, checked: `listed` maps each group to its files (the runner's in the
# runner's order, then the others as written), `rest` holds the runner's files
# that no group and no [local] entry names.
function groups()
    table = TOML.parsefile(TABLE)
    in_runner = runner_files()
    position = Dict(file => i for (i, file) in enumerate(in_runner))
    locals = get(table, "local", Dict{String,Any}())
    listed = Dict{String,Vector{String}}()
    owner = Dict{String,String}()
    for (name, files) in get(table, "groups", Dict{String,Any}())
        occursin(r"^[a-z][a-z0-9-]*$", name) || stop("group name `$name`: lower-case letters, digits and `-` only")
        name in RESERVED && stop("`$name` is not a name a group can take")
        for file in files
            isfile(joinpath(TEST_DIR, file)) || stop("group `$name` names test/$file, which does not exist")
            haskey(locals, file) && stop("test/$file is under [local] and in group `$name`")
            haskey(owner, file) && stop("test/$file is in the groups `$(owner[file])` and `$name`")
            owner[file] = name
        end
        inside = sort!([String(f) for f in files if haskey(position, f)]; by = f -> position[f])
        listed[name] = vcat(inside, [String(f) for f in files if !haskey(position, f)])
    end
    for file in keys(locals)
        isfile(joinpath(TEST_DIR, file)) || stop("[local] names test/$file, which does not exist")
    end
    skipped = Dict{String,Int}()
    for (file, count) in get(table, "skipped", Dict{String,Any}())
        isfile(joinpath(TEST_DIR, file)) || stop("[skipped] names test/$file, which does not exist")
        count isa Integer && count > 0 || stop("[skipped] gives test/$file `$count`; it takes a count above 0")
        skipped[file] = count
    end
    rest = [file for file in in_runner if !haskey(owner, file) && !haskey(locals, file)]
    (; listed, rest, in_runner, skipped)
end

function known_names(g)
    names = sort!(collect(keys(g.listed)))
    isempty(g.rest) ? names : push!(names, "rest")
end

function plan(request)
    g = groups()
    wanted = unique!(String.(split(request, r"[+,\s]+"; keepempty = false)))
    (isempty(wanted) || wanted == ["all"]) && return known_names(g)
    for name in wanted
        name == "all" && stop("`all` stands alone in a request, got `$request`")
        name == "rest" && isempty(g.rest) && stop("the group `rest` holds no file at this commit")
        (name == "rest" || haskey(g.listed, name)) ||
            stop("`$name` is no group; the groups are: $(join(known_names(g), ", "))")
    end
    wanted
end

const NONE = (pass = 0, fail = 0, error = 0, broken = 0, skipped = 0)
plus(a, b) = map(+, a, b)
counts(set::Test.DefaultTestSet) = foldl(plus, map(counts, set.results); init = merge(NONE, (pass = set.n_passed,)))
counts(::Test.Fail) = merge(NONE, (fail = 1,))
counts(::Test.Error) = merge(NONE, (error = 1,))
counts(result::Test.Broken) = merge(NONE, (broken = 1, skipped = Int(result.test_type === :skipped)))
counts(_) = NONE

function row_line(label, name, row)
    string("=== ", label, " ", name,
        label == "GROUP END" ? " files=$(row.files)" : "",
        " pass=", row.pass, " fail=", row.fail, " error=", row.error, " broken=", row.broken,
        " skipped=", row.skipped, " secs=", round(row.secs; digits = 1))
end

const ROWS = NamedTuple[]
const STARTED = Set{String}()
const DUPLICATES = Set{String}()

function run_file(file)
    if file in STARTED
        push!(DUPLICATES, file)
        println("=== FILE DUPLICATE ", file)
        return
    end
    push!(STARTED, file)
    println("\n=== FILE BEGIN ", file)
    flush(stdout); flush(stderr)
    start = time()
    # TestSetException omits the distinction between skips and broken tests.
    # Keep the actual set even when finish throws.
    outcome = Ref{Test.DefaultTestSet}()
    try
        @testset verbose = true "$file" begin
            outcome[] = Test.get_testset()
            Base.include(Main, joinpath(TEST_DIR, file))
        end
    catch thrown
        thrown isa Test.TestSetException || rethrow()
    end
    row = merge((; file), counts(outcome[]), (secs = time() - start,))
    push!(ROWS, row)
    println(row_line("FILE END", file, row))
    flush(stdout); flush(stderr)
    nothing
end

# test/runtests.jl with the includes of other groups' files left out.
only_group(ex, wanted) = ex
function only_group(ex::Expr, wanted)
    is_include(ex) && return ex.args[2] in wanted ? Expr(:call, run_file, ex.args[2]) : nothing
    Expr(ex.head, Any[only_group(arg, wanted) for arg in ex.args]...)
end

function summary_table(name, total, missing_files, skipped_more, passed)
    path = get(ENV, "GITHUB_STEP_SUMMARY", "")
    isempty(path) && return
    open(path, "a") do io
        println(io, "### Group `", name, "`: ", passed ? "passed" : "failed", "\n")
        println(io, "| File | Pass | Fail | Error | Broken | Skipped | Seconds |")
        println(io, "| :-- | --: | --: | --: | --: | --: | --: |")
        for row in vcat(ROWS, [merge((file = "**total**",), total)])
            println(io, "| ", row.file, " | ", row.pass, " | ", row.fail, " | ", row.error, " | ", row.broken,
                " | ", row.skipped, " | ", round(row.secs; digits = 1), " |")
        end
        for file in missing_files
            println(io, "\n`", file, "` returned no result.")
        end
        for file in skipped_more
            println(io, "\n`", file, "` skipped more tests than `test/groups.toml` declares for it.")
        end
    end
end

function begin_group(name, files)
    println("=== GROUP BEGIN ", name, " files=", length(files), " julia=", VERSION, " project=", Base.active_project())
    for variable in ("RK_JAX_PYTHON", "JAX_PLATFORMS", "RKM_PYTHON_TESTS", "RKM_GPU_TESTS", "RKM_ENZYME_PLUGIN",
                     "RK_CPP_ENZYME_PLUGIN",
                     "RKM_NODE", "JULIA_PYTHONCALL_EXE", "JULIA_CONDAPKG_BACKEND")
        println("=== ENV ", variable, "=", get(ENV, variable, "(unset)"))
    end
end

function run_files(files, g)
    # The runner starts without arguments; a test file must not read the group's name as its own.
    empty!(ARGS)
    wanted = Set(files)
    Base.include(ex -> only_group(ex, wanted), Main, RUNNER)
    for file in files
        file in g.in_runner || run_file(file)
    end
end

function finish_group(name, files, g, start; processes_ok = true)
    ran = Set(row.file for row in ROWS)
    missing_files = [file for file in files if !(file in ran)]
    for file in missing_files
        println("=== FILE MISSING ", file, ": no result from test/runtests.jl")
    end
    skipped_more = String[]
    for row in ROWS
        declared = get(g.skipped, row.file, 0)
        if row.skipped > declared
            push!(skipped_more, row.file)
            println("=== FILE SKIPPED MORE ", row.file, " skipped=", row.skipped, " declared=", declared,
                ": a tool the tests call is missing here, or [skipped] in test/groups.toml needs this file's count")
        end
    end
    total = merge((files = length(ROWS),), foldl(plus, (counts_of(row) for row in ROWS); init = NONE),
        (secs = time() - start,))
    passed = processes_ok && total.fail == 0 && total.error == 0 && isempty(skipped_more) &&
        isempty(DUPLICATES) && length(ROWS) == length(ran) == length(files) && isempty(missing_files)
    println("\n", row_line("GROUP END", name, total), " result=", passed ? "passed" : "failed")
    summary_table(name, total, missing_files, skipped_more, passed)
    flush(stdout); flush(stderr)
    exit(passed ? 0 : 1)
end

function run_group(name)
    g = groups()
    (name == "rest" || haskey(g.listed, name)) ||
        stop("`$name` is no group; the groups are: $(join(known_names(g), ", "))")
    files = name == "rest" ? g.rest : g.listed[name]
    isempty(files) && stop("the group `$name` holds no file at this commit")
    begin_group(name, files)
    start = time()
    run_files(files, g)
    finish_group(name, files, g, start)
end

counts_of(row) = (pass = row.pass, fail = row.fail, error = row.error, broken = row.broken, skipped = row.skipped)

function main(args)
    if !isempty(args) && args[1] == "--plan" && length(args) <= 2
        names = plan(length(args) == 2 ? args[2] : "all")
        println("[", join(("\"" * name * "\"" for name in names), ","), "]")
    elseif length(args) == 1 && !startswith(args[1], "-")
        run_group(args[1])
    else
        stop("usage: julia --project=<environment> test/groups.jl <group>, or julia test/groups.jl --plan [<request>]")
    end
end

end # module TestGroups

if abspath(PROGRAM_FILE) == @__FILE__
    TestGroups.main(copy(ARGS))
end
