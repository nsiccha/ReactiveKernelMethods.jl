module WasmSourcesMeta
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernels

ReactiveKernels.@kernel squared(x) = begin
    result = x * x
end
@kernel point(step, target) = begin
    value = target(step)
end
@kernel halve_local!(s; limit) = begin
    tries = 0
    while tries < limit
        s.step /= 2
        tries += 1
    end
    accepted = tries == limit
    return tries, accepted
end

# Node imports the module's meta.mjs, inputs.mjs and layout.mjs as a page does and prints what it read, one
# `name<TAB>value` line each; strings go as UTF-8 hex so every character is compared.
const CHECK = raw"""
import { meta } from './meta.mjs';
import { inputs } from './inputs.mjs';
import { unpackLayout } from './layout.mjs';
const out = [];
const put = (k, v) => out.push(`${k}\t${v}`);
const hex = (s) => Buffer.from(s, 'utf8').toString('hex');
put('note', hex(meta.note));
put('keys', Object.keys(meta).map(hex).join(','));
put('coordinates', meta.coordinates.map(hex).join(','));
put('missing', String(meta.missing));
put('bounds', [meta.bound, meta.lower, meta.nan].map(String).join(','));
put('n', `${typeof meta.n} ${meta.n}`);
put('flags', meta.flags.join(','));
put('weird', String(meta['theta[1]']));
put('control', `${meta.control.length} ` +
  meta.control.fields.map(([n, { offset, shape }]) => `${n}:${offset}:${shape.join('x')}`).join(','));
const v = Float64Array.from({ length: meta.control.length }, (_, i) => i + 1);
const chart = unpackLayout(meta.control, v);
put('chart', [chart.flag, chart.d.constructor.name, Array.from(chart.d).join(' '), chart.beta.rows, chart.beta.cols,
  Array.from(chart.beta.data).join(' '), Array.from(chart.m).join(' ')].join(';'));
chart.d[0] = -1;
put('copy', String(v[1]));
put('trace', Object.entries(unpackLayout(meta.trace, [7, 8])).map(([k, x]) => `${hex(k)}=${x}`).join(','));
let threw = 'none';
try { unpackLayout(meta.control, [1, 2]); } catch (e) { threw = e.constructor.name; }
put('threw', threw);
put('inputs', `${inputs.limit} ${inputs.x.constructor.name} ${Array.from(inputs.x).map(String).join(' ')}`);
put('zero', `${inputs.zero.constructor.name} ${Array.from(inputs.zero).join(' ')}`);
put('signed', Array.from(inputs.signed, (v) => (Object.is(v, -0) ? '-0' : String(v))).join(' '));
put('long', `${inputs.long.constructor.name} ${inputs.long.length} ${inputs.long[0]} ${inputs.long.at(-1)}`);
console.log(out.join('\n'));
"""

@testset "packed_layout and unpack_layout" begin
    chart = packed_layout((; flag=(), d=(3,), beta=(3, 2), m=(2,)))
    @test chart.length == 12
    @test chart.fields == (("flag", (; offset=0, shape=())), ("d", (; offset=1, shape=(3,))),
        ("beta", (; offset=4, shape=(3, 2))), ("m", (; offset=10, shape=(2,))))
    u = unpack_layout(chart, collect(1.0:12.0))
    @test u == (; flag=1.0, d=[2.0, 3.0, 4.0], beta=reshape(5.0:10.0, 3, 2), m=[11.0, 12.0])
    values = collect(1.0:12.0)
    unpack_layout(chart, values).d[1] = -1.0
    @test values[2] == 2.0
    @test_throws DimensionMismatch unpack_layout(chart, ones(11))
    trace = packed_layout((:transition, "step size"))
    @test trace == (; length=2, fields=(("transition", (; offset=0, shape=())), ("step size", (; offset=1, shape=()))))
    @test unpack_layout(trace, [7.0, 8.0]) == NamedTuple{(:transition, Symbol("step size"))}((7.0, 8.0))
    @test packed_layout((;)) == (; length=0, fields=())
    @test_throws ArgumentError packed_layout((; a=(2, 2, 2)))
    @test_throws ArgumentError packed_layout((; a=(-1,)))
    @test_throws ArgumentError packed_layout((; a=3))
    @test_throws ArgumentError packed_layout(("a", "a"))
    @test_throws ArgumentError packed_layout((1, 2))
end

@testset "wasm_sources writes what the outputs mean beside the module" begin
    s = compile_state_transition(point, halve_local!, (; step=1.0, limit=3);
        bindings=(; target=squared), outputs=(:accepted, :tries, :step))
    entry = ReactiveKernels.cpp_entry(resolved_kernel(s); want=:result, name=:halve)
    chart = packed_layout((; flag=(), d=(3,), beta=(3, 2), m=(2,)))
    trace = packed_layout((:transition, "step size"))
    note = "say \"hi\" \\ \$x\n\ttab \x01   € 𝔼"
    coordinates = ("mu", "log_tau", "theta[1]")
    meta = merge((; note, coordinates, missing=nothing, bound=Inf, lower=-Inf, nan=NaN, n=3, flags=[true, false],
                  trace, control=chart), NamedTuple{(Symbol("theta[1]"),)}((1.5,)))
    # A float vector longer than a JavaScript call takes arguments (V8: about 65,500), and one of +0.0s only, which
    # is written as its length; -0.0 is not +0.0.
    long = collect(1.0:65_536.0)
    mktempdir() do dir
        bundle = wasm_sources(dir, [entry];
            inputs=(; limit=3, x=[1.0, NaN], M=[1 2; 3 4], zero=zeros(3), signed=[0.0, -0.0], long), meta)
        @test Set(keys(bundle.paths)) == Set([:halve, :bindings_c, :bindings, :inputs, :meta, :driver, :layout])
        @test read(bundle.paths.layout, String) == read(joinpath(pkgdir(ReactiveKernelMethods), "js", "layout.mjs"), String)
        # The inputs keep the binding's form, text for text.
        @test readlines(bundle.paths.inputs)[2] ==
            "export const inputs = { limit: 3, x: new Float64Array([1.0, NaN]), M: { data: [1, 3, 2, 4], rows: 2, " *
            "cols: 2 }, zero: new Float64Array(3), signed: new Float64Array([0.0, -0.0]), long: new Float64Array([" *
            join(string.(long), ", ") * "]) };"
        # A transition's outputs reach the binding under their public names (0.1.40), not the update's locals.
        js = read(bundle.paths.bindings, String)
        @test all(n -> occursin("[\"$n\", {", js), ("accepted", "tries", "step")) && !occursin("halve_local", js)
        node = Sys.which(get(ENV, "RKM_NODE", "node"))
        if node === nothing
            @warn "no node on PATH: meta.mjs and layout.mjs were written but not read back"
            @test_skip "node reads meta.mjs and layout.mjs"
        else
            write(joinpath(dir, "check.mjs"), CHECK)
            lines = split(read(`$node --no-warnings $(joinpath(dir, "check.mjs"))`, String), '\n'; keepempty=false)
            got = Dict(String(k) => String(v) for (k, v) in (split(l, '\t'; limit=2) for l in lines))
            hex(x) = bytes2hex(codeunits(String(x)))
            @test got["note"] == hex(note)
            @test got["keys"] == join(hex.(keys(meta)), ',')
            @test got["coordinates"] == join(hex.(coordinates), ',')
            @test got["missing"] == "null"
            @test got["bounds"] == "Infinity,-Infinity,NaN"
            @test got["n"] == "number 3"
            @test got["flags"] == "true,false"
            @test got["weird"] == "1.5"
            @test got["control"] == "12 flag:0:,d:1:3,beta:4:3x2,m:10:2"
            # The JavaScript reader agrees with Julia's.
            u = unpack_layout(chart, collect(1.0:12.0))
            ints(x) = join(Int.(vec(x)), ' ')
            @test got["chart"] == "$(Int(u.flag));Float64Array;$(ints(u.d));3;2;$(ints(u.beta));$(ints(u.m))"
            @test got["copy"] == "2"
            @test got["trace"] == "$(hex("transition"))=7,$(hex("step size"))=8"
            @test got["threw"] == "RangeError"
            @test got["inputs"] == "3 Float64Array 1 NaN"
            @test got["zero"] == "Float64Array 0 0 0"
            @test got["signed"] == "0 -0"
            @test got["long"] == "Float64Array 65536 1 65536"
        end
    end
    # A value with no literal leaves no module behind.
    mktempdir() do root
        dir = joinpath(root, "module")
        @test_throws ArgumentError wasm_sources(dir, [entry]; meta=(; f=sin))
        @test_throws ArgumentError wasm_sources(dir, [entry]; meta=(; bad=String([0xff])))
        @test !ispath(dir)
    end
end
end
