using Test, ReactiveKernelMethods

# `constants` can give a name a `Symbol` or `nothing`, which no value of the run holds. An update that is given the name
# decides its branches by it where the method is built, as the text of the state does. Every update below is also Julia's
# text for the value that is tested.
module ConstantsGiven
using ReactiveKernelMethods: @kernel

# Never reads what it is given.
@kernel raise!(p, how) = begin
    p.x += 1.0
end
@kernel by_rule!(p, how) = begin
    if how == :normal
        p.x += 1.0
    else
        p.x += 10.0
    end
end
@kernel unless!(p, how) = begin
    p.x += how != :normal ? 1.0 : 10.0
end
@kernel by_identity!(p, how) = begin
    if how === :normal
        p.x += 1.0
    else
        p.x += 10.0
    end
end
@kernel by_keyword!(p; how) = begin
    if how == :normal
        p.x += 1.0
    else
        p.x += 10.0
    end
end
@kernel hand_on!(p, how) = begin
    by_rule!(p, how)
    by_identity!(p, how)
end
@kernel add_part!(p, part) = begin
    if isnothing(part)
        p.x += 1.0
    else
        p.x += part
    end
end
# `part` takes a value of the run where it is `nothing`.
@kernel fill_part!(p, part) = begin
    if isnothing(part)
        part = 2p.y
    end
    p.x += part
end
# The branch chooses the field that is written, and `u` is the value of a field from before the call. So what is read of
# the text for its writes and what is built have to take the same arm.
@kernel write_one!(p, u, how) = begin
    if how == :normal
        p.x = 100.0
    else
        p.y = 100.0
    end
    p.z = u
end
# Read as a value.
@kernel take!(p, how) = begin
    p.x = how
end
@kernel add!(p, how) = begin
    p.x += how
end
@kernel name_field!(p, scores, how) = begin
    p.x = scores[how]
end
# `how` takes a value of the run in place of what it is given.
@kernel assign!(p, how) = begin
    how = 2p.y
    p.x = how
end

@kernel given(x, y, z, w, scores, family, second, prior, number, table) = begin
    raises!() = begin
        raise!(__self__, family)
    end
    raises_with_nothing!() = begin
        raise!(__self__, prior)
    end
    rules!() = begin
        by_rule!(__self__, family)
    end
    differs!() = begin
        unless!(__self__, family)
    end
    identical!() = begin
        by_identity!(__self__, family)
    end
    keyword!() = begin
        by_keyword!(__self__; how=family)
    end
    hands_on!() = begin
        hand_on!(__self__, family)
    end
    # One update under two names of `constants`.
    both!() = begin
        by_rule!(__self__, family)
        by_rule!(__self__, second)
    end
    # The same through a table, which an update could be given before.
    of_table!() = begin
        by_rule!(__self__, table.rule)
    end
    step_by!(how) = begin
        if how == :normal
            x += 1.0
        else
            x += 10.0
        end
    end
    own!() = begin
        step_by!(family)
    end
    in_loop!() = begin
        for _ in 1:3
            by_rule!(__self__, family)
        end
    end
    under_condition!() = begin
        if w > 0.0
            by_rule!(__self__, family)
        end
    end
    adds_part!() = begin
        add_part!(__self__, prior)
    end
    fills_part!() = begin
        fill_part!(__self__, prior)
    end
    writes_x!() = begin
        write_one!(__self__, x, family)
    end
    writes_y!() = begin
        write_one!(__self__, y, family)
    end
    assigns!() = begin
        assign!(__self__, family)
    end
    # Refused below.
    takes!() = begin
        take!(__self__, family)
    end
    adds!() = begin
        add!(__self__, family)
    end
    takes_nothing!() = begin
        take!(__self__, prior)
    end
    names_field!() = begin
        name_field!(__self__, scores, family)
    end
    own_text!() = begin
        x = family
    end
    own_text_adds!() = begin
        x += family
    end
    own_text_nothing!() = begin
        x = prior
    end
    own_text_adds_nothing!() = begin
        x += prior
    end
    own_text_adds_number!() = begin
        x += number
        y += number
    end
    adds_of_table!() = begin
        x += table.rule
    end
end
end

@testset "an update is given a name of `constants` that holds a `Symbol` or `nothing`" begin
    C = ConstantsGiven
    method_of(update; w=1.0, outputs=(:x,), hints=(;), given...) = compile_state_transition(C.given, update,
        (; x=1.0, y=2.0, z=3.0, w, scores=(; normal=5.0, other=6.0)); outputs, hints,
        constants=(; family=:normal, second=:other, prior=nothing, number=4, table=(; rule=:normal), given...))
    both_values(update; more...) = begin
        method = method_of(update; more...)
        values(run!(method)), values(transition!(prepare_julia(method)))
    end
    @testset "$update" for (update, normal, other) in (
            (:raises!, 2.0, 2.0), (:rules!, 2.0, 11.0), (:differs!, 11.0, 2.0), (:identical!, 2.0, 11.0),
            (:keyword!, 2.0, 11.0), (:hands_on!, 3.0, 21.0), (:both!, 12.0, 21.0), (:own!, 2.0, 11.0),
            (:in_loop!, 4.0, 31.0), (:under_condition!, 2.0, 11.0))
        @test both_values(update) == ((normal,), (normal,))
        @test both_values(update; family=:other) == ((other,), (other,))
    end
    # The call stands in a branch that the run does not take.
    @test both_values(:under_condition!; w=-1.0) == ((1.0,), (1.0,))
    @test both_values(:of_table!) == ((2.0,), (2.0,))
    @test both_values(:of_table!; table=(; rule=:other)) == ((11.0,), (11.0,))
    @test both_values(:raises_with_nothing!) == ((2.0,), (2.0,))
    @test both_values(:adds_part!) == ((2.0,), (2.0,))
    @test both_values(:adds_part!; prior=4.0) == ((5.0,), (5.0,))
    @test both_values(:adds_part!; prior=4) == ((5.0,), (5.0,))
    @test both_values(:fills_part!) == ((5.0,), (5.0,))
    for hints in ((;), (; family=1.0)), family in (:normal, :other)
        @test both_values(:assigns!; hints, family) == ((4.0,), (4.0,))
    end
    # An example under the name of a number does not stand in for the number.
    for hints in ((;), (; number=1))
        @test both_values(:own_text_adds_number!; outputs=(:x, :y), hints) == ((5.0, 6.0), (5.0, 6.0))
    end
    # `z` is the field from before the call, whichever of the two the update writes.
    all_fields = (:x, :y, :z)
    @test both_values(:writes_x!; outputs=all_fields) == ((100.0, 2.0, 1.0), (100.0, 2.0, 1.0))
    @test both_values(:writes_x!; outputs=all_fields, family=:other) == ((1.0, 100.0, 1.0), (1.0, 100.0, 1.0))
    @test both_values(:writes_y!; outputs=all_fields) == ((100.0, 2.0, 2.0), (100.0, 2.0, 2.0))
    @test both_values(:writes_y!; outputs=all_fields, family=:other) == ((1.0, 100.0, 2.0), (1.0, 100.0, 2.0))

    @testset "refused where the method is built" begin
        said(update; more...) = try
            method_of(update; more...)
            "built"
        catch err
            err isa ArgumentError ? err.msg : rethrow()
        end
        # A name that stands alone names no field, so nothing advises to write one.
        @testset "$update" for update in (:adds!, :names_field!, :own_text_adds!)
            message = said(update)
            @test occursin(":normal is fixed when the method is built and is no value of the run; it decides a branch", message)
            @test !occursin("names a field", message)
        end
        # `x` is an input of the method, so no line can give it a value that the run does not hold.
        for (update, value, hints) in ((:own_text!, ":normal", (;)), (:own_text!, ":normal", (; family=1.0)),
                (:own_text_nothing!, "nothing", (;)), (:own_text_nothing!, "nothing", (; prior=1.0)))
            message = said(update; hints)
            @test occursin("`x` takes $value, which is fixed when the method is built, and `x` is an input of the method", message)
            @test occursin("Give the value a name of its own", message)
            @test !occursin("names a field", message)
        end
        # An example of the name gives it no value.
        for update in (:adds!, :own_text_adds!)
            @test occursin(":normal is fixed when the method is built and is no value of the run", said(update; hints=(; family=1.0)))
        end
        for hints in ((;), (; prior=1.0))
            @test occursin("a part that is `nothing` here is read as a value; read it under `if !isnothing(...)`",
                said(:own_text_adds_nothing!; hints))
        end
        # A field that is given it, as it is where a table gives it.
        @test occursin("a field cannot take :normal, fixed when the method is built, here", said(:takes!))
        @test occursin("a field cannot take nothing, fixed when the method is built, here", said(:takes_nothing!))
        # The field of a table names a field in turn, and the words for it say so.
        @test occursin("it decides a branch, or names a field as in `values[family.scale]`", said(:adds_of_table!))
        # A number that the build sets is one of three types. Every other value is refused with its name.
        for value in (1.5f0, Int32(2), 3//2, "normal")
            message = said(:adds_part!; prior=value)
            @test occursin("`prior`", message) && occursin(repr(value), message)
            @test occursin("a `Bool`, an `Int` or a `Float64`", message)
        end
    end
end
