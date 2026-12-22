# One scheduled program that holds every kind of instruction, for the tests of
# the printed form and of the checker. Its kernels are opaque, so its printed
# form does not depend on how ReactiveKernels words an equation.
if !@isdefined(program_form_fixture)
    # Instruction types that neither the printed form nor the checker knows.
    struct ProgramFormUnknownStep <: ReactiveKernelMethods.ResolvedInstruction end
    struct ProgramFormUnknownInstruction <: ReactiveKernelMethods.MethodInstruction end

    function program_form_kernel(name, f)
        BlackBoxKernel(name; native=NativeBinding(f))
    end

    """
    The fixture's graph and the parts of its program by name. `change` replaces
    parts: `program_form_fixture(finish=ResolvedSequence())` drops what `finish` holds.
    """
    function program_form_fixture(; change...)
        R = ReactiveKernelMethods
        twice = program_form_kernel(:twice, x -> 2x)
        add = program_form_kernel(:add, +)
        graph = MethodGraph([
            Quantity(:x), Quantity(:n), Quantity(:i), Quantity(:go), Quantity(:total), Quantity(:spare),
            Quantity(:double, (:x,), twice),
            Quantity(:more, (:total, :n), program_form_kernel(:below, <)),
        ])
        step = R.ResolvedCall((:x,), twice, (:x,))
        parts = Dict{Symbol,Any}(
            :reserve => R.ResolvedPlaceholder(:spare, :x),
            :start => R.ResolvedConst(:total, 0),
            :double => R.ResolvedCompute(:double),
            :count => R.ResolvedSequence(R.ResolvedCall((:total,), add, (:total, :i))),
            :first => R.ResolvedSequence(step),
            :body => R.ResolvedSequence(step),
            :finish => R.ResolvedSequence(R.ResolvedCompute(:double)),
            :empty => R.ResolvedSequence(),
            :test => R.ResolvedSequence(R.ResolvedCompute(:more)),
            :grow => R.ResolvedSequence(R.ResolvedCall((:total,), add, (:total, :n))),
            :yes => R.ResolvedSequence(R.ResolvedPublish((:x, :spare), (:double, :x))),
            :no => R.ResolvedSequence(R.ResolvedPublish((:spare,), (:x,))),
            :inputs => (:x, :n, :go),
            :outputs => (:total, :x, :spare),
        )
        merge!(parts, Dict{Symbol,Any}(change))
        order = get(parts, :order, (:reserve, :start, :double, :repeat, :peel, :while, :if))
        parts[:repeat] = R.ResolvedRepeat(:n, :i, parts[:count], (:i, :total))
        parts[:peel] = R.ResolvedPeelRepeat(:n, nothing, parts[:first], parts[:body], (:x,),
            parts[:empty], parts[:finish], (:x, :double))
        parts[:while] = R.ResolvedWhile(parts[:test], :more, parts[:grow], (:total, :more))
        parts[:if] = R.ResolvedIf(:go, parts[:yes], parts[:no], (:x, :spare))
        body = R.ResolvedSequence(R.ResolvedInstruction[parts[name] for name in order])
        R.ResolvedMethod(graph, parts[:inputs], parts[:outputs], body)
    end

    """
        program_form_without(unwanted, instruction)

    The scheduled instruction without every instruction for which
    `unwanted(instruction, guards)` holds, where `guards` names the conditions
    and counts of the branches and loops around it.
    """
    function program_form_without(unwanted, x, guards=())
        R = ReactiveKernelMethods
        inner(body, guard) = program_form_without(unwanted, body, (guards..., guard))
        x isa R.ResolvedSequence && return R.ResolvedSequence(R.ResolvedInstruction[
            program_form_without(unwanted, step, guards) for step in x.instructions if !unwanted(step, guards)])
        x isa R.ResolvedIf && return R.ResolvedIf(x.condition, inner(x.yes, x.condition), inner(x.no, x.condition), x.merged)
        x isa R.ResolvedRepeat && return R.ResolvedRepeat(x.count, x.index, inner(x.body, x.count), x.carried)
        x isa R.ResolvedPeelRepeat && return R.ResolvedPeelRepeat(x.count, x.index, inner(x.first, x.count),
            inner(x.body, x.count), x.carried, inner(x.empty, x.count), inner(x.finish, x.count), x.merged)
        x isa R.ResolvedWhile && return R.ResolvedWhile(inner(x.test, x.condition), x.condition,
            inner(x.body, x.condition), x.carried)
        x
    end

    """How many instructions a scheduled instruction holds, itself included; a sequence counts as none."""
    function program_form_count(x)
        R = ReactiveKernelMethods
        kind = R._step_kind(x)
        kind === :sequence && return sum(program_form_count, R._step_steps(x); init=0)
        kind in (:if, :repeat, :peel_repeat, :while) || return 1
        1 + sum(program_form_count ∘ last, R._step_regions(x); init=0)
    end
end
