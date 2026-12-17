# resumable_c_check.jl: the driver `resumable_c` writes, against hand-written C entries; needs a C compiler and no
# package (about ten seconds):
#
#   julia --startup-file=no benchmark/c_emission/resumable_c_check.jl [gcc]
#
# The three entries follow ReactiveKernels' record ABI (the headers' shape, the null-buffer size query, status 6 for a
# short buffer): `group` steps a block a chain, `coordinate` reads every chain, and `step` does both in one call. The
# driver is compiled with every warning an error and the address and undefined-behaviour sanitizers. For five groupings
# of 8 chains (one group, two halves, every other chain, three uneven groups, one chain a group in reverse order) the
# record after each barrier must equal the record after each `step`, byte for byte. Each refusal must return its status
# and leave the record as it was: masks that are no partition, an empty group, an array without equal blocks, a null
# array, and a group or a coordinator that refuses. A run stopped after 3 barriers and resumed must end the same.
include(joinpath(@__DIR__, "resumable_c.jl"))

view_in(n, f, T, mat) = "typedef struct $(n)_inputs_rk_$f {\n  const $T* data;\n" * (mat ? "  int64_t rows;\n  int64_t cols;\n" : "  int64_t length;\n") * "} $(n)_inputs_rk_$f;\n"
view_out(n, f, T, mat) = "typedef struct $(n)_outputs_rk_$f {\n  $T* data;\n  int64_t capacity;\n" * (mat ? "  int64_t rows;\n  int64_t cols;\n" : "  int64_t length;\n") * "} $(n)_outputs_rk_$f;\n"
function header(n, inputs, outputs)
    io = IOBuffer()
    print(io, "#ifndef RK_CPP_C_HEADER_$(n)_INCLUDED\n#define RK_CPP_C_HEADER_$(n)_INCLUDED\n#include <stdint.h>\n#include <stdbool.h>\n",
          "#ifndef RK_CPP_WORKSPACE_DECLARED\n#define RK_CPP_WORKSPACE_DECLARED\ntypedef struct rk_cpp_workspace rk_cpp_workspace;\n#endif\n")
    for (f, T, d) in inputs; d == 0 || print(io, view_in(n, f, T, d == 2)); end
    print(io, "typedef struct $(n)_inputs {\n", (d == 0 ? "  $T rk_$f;\n" : "  $(n)_inputs_rk_$f rk_$f;\n" for (f, T, d) in inputs)..., "} $(n)_inputs;\n")
    for (f, T, d) in outputs; d == 0 || print(io, view_out(n, f, T, d == 2)); end
    print(io, "typedef struct $(n)_outputs {\n", (d == 0 ? "  $T rk_$f;\n" : "  $(n)_outputs_rk_$f rk_$f;\n" for (f, T, d) in outputs)..., "} $(n)_outputs;\n")
    print(io, "int $n(const $(n)_inputs* rk_inputs, $(n)_outputs* rk_outputs);\nrk_cpp_workspace* $(n)_workspace_new(void);\n",
          "void $(n)_workspace_free(rk_cpp_workspace* rk_workspace);\nint $(n)_ws(rk_cpp_workspace* rk_workspace, const $(n)_inputs* rk_inputs, $(n)_outputs* rk_outputs);\n#endif\n")
    String(take!(io))
end
const CHAIN = [("X", "double", 2), ("n", "int64_t", 1), ("out", "double", 1), ("ran", "bool", 1)]
const SEEDS, SHARED = ("seeds", "int64_t", 1), [("scale", "double", 0), ("phase", "int64_t", 0)]
const COORD = [("total", "double", 0), ("phase", "int64_t", 0), ("finished", "bool", 0), ("n", "int64_t", 1), ("ran", "bool", 1)]
H = (; group = (; header = header("group", [SEEDS; SHARED; CHAIN], CHAIN)),
       coordinate = (; header = header("coordinate", [SHARED; ("total", "double", 0); CHAIN], COORD)),
       step = (; header = header("step", [SEEDS; SHARED; ("total", "double", 0); CHAIN], [CHAIN[1], CHAIN[3], COORD...])))
names = (; inputs = [:seeds, :X, :n, :out, :ran], outputs = [:X, :n, :out, :ran])
D = resumable_c(collect(H); prefix = "t", barrier = (; group = :group, coordinate = :coordinate, names...))

const ENTRIES_C = raw"""
/* Three entries by ReactiveKernels' rules: a null array output of capacity zero asks for its size and nothing is written;
   a buffer too small returns 6; `fail_at` makes the group entry refuse (4) the call that holds that seed. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "t_driver.h"
int64_t fail_at = -1, group_calls = 0;
struct rk_cpp_workspace { int used; };
#define WS(n) rk_cpp_workspace* n##_workspace_new(void) { return calloc(1, sizeof(rk_cpp_workspace)); } \
  void n##_workspace_free(rk_cpp_workspace* w) { free(w); }
WS(group) WS(coordinate) WS(step)
enum { D = 3, PER = 2, OUT = 4 };            /* X: D x 2C; out: 4C */
static double move(double x, int64_t seed, int64_t n, double scale, int64_t phase, int64_t i) {
  return sin(x * 1.25 + scale * (double)(seed % 97)) + 0.1 * (double)(n + phase) + 1e-3 * (double)i;
}
#define SHAPE(o, need, set) do { set; if ((o).data == NULL && (o).capacity == 0) query = 1; else if ((o).capacity < (need)) small = 1; } while (0)
static void advance(int64_t C, const int64_t *seeds, const double *X, const int64_t *n, const double *out, double scale,
                    int64_t phase, double *X1, int64_t *n1, double *out1, bool *ran1) {
  for (int64_t c = 0; c < C; ++c) {
    for (int64_t i = 0; i < D * PER; ++i) X1[c * D * PER + i] = move(X[c * D * PER + i], seeds[c], n[c], scale, phase, i);
    n1[c] = n[c] + 1 + seeds[c] % 3;
    for (int64_t i = 0; i < OUT; ++i) out1[c * OUT + i] = 0.5 * out[c * OUT + i] + X1[c * D * PER + i];
    ran1[c] = (seeds[c] + phase) % 2 == 0;
  }
}
static void settle(int64_t C, const double *X, const int64_t *n, const double *out, const bool *ran, double total, int64_t phase,
                   double *total1, int64_t *phase1, bool *finished, int64_t *n1, bool *ran1) {
  double t = total;
  for (int64_t c = 0; c < C; ++c) t = t / 3.0 + X[c * D * PER + 1] * out[c * OUT + 2] + (ran[c] ? 0.25 : 0.0);
  *total1 = t; *phase1 = phase + 1; *finished = phase + 1 >= 9;
  for (int64_t c = 0; c < C; ++c) { n1[c] = n[c] + (t > 0 ? 1 : 2); ran1[c] = false; }
}
int group_ws(rk_cpp_workspace *w, const group_inputs *in, group_outputs *o) {
  int64_t C = in->rk_seeds.length; int query = 0, small = 0; (void)w; ++group_calls;
  if (in->rk_X.rows != D || in->rk_X.cols != C * PER || in->rk_n.length != C || in->rk_out.length != C * OUT || in->rk_ran.length != C) return 1;
  for (int64_t c = 0; c < C; ++c) if (in->rk_seeds.data[c] == fail_at) return 4;
  SHAPE(o->rk_X, D * PER * C, (o->rk_X.rows = D, o->rk_X.cols = PER * C)); SHAPE(o->rk_n, C, o->rk_n.length = C);
  SHAPE(o->rk_out, OUT * C, o->rk_out.length = OUT * C); SHAPE(o->rk_ran, C, o->rk_ran.length = C);
  if (query) return 0;
  if (small) return 6;
  advance(C, in->rk_seeds.data, in->rk_X.data, in->rk_n.data, in->rk_out.data, in->rk_scale, in->rk_phase,
          o->rk_X.data, o->rk_n.data, o->rk_out.data, o->rk_ran.data);
  return 0;
}
int coordinate_ws(rk_cpp_workspace *w, const coordinate_inputs *in, coordinate_outputs *o) {
  int64_t C = in->rk_n.length; int query = 0, small = 0; (void)w;
  SHAPE(o->rk_n, C, o->rk_n.length = C); SHAPE(o->rk_ran, C, o->rk_ran.length = C);
  if (query) return 0;
  if (small) return 6;
  if (isnan(in->rk_total)) return 3;
  settle(C, in->rk_X.data, in->rk_n.data, in->rk_out.data, in->rk_ran.data, in->rk_total, in->rk_phase, &o->rk_total, &o->rk_phase,
         &o->rk_finished, o->rk_n.data, o->rk_ran.data);
  return 0;
}
int step_ws(rk_cpp_workspace *w, const step_inputs *in, step_outputs *o) {
  int64_t C = in->rk_seeds.length; int query = 0, small = 0; (void)w;
  SHAPE(o->rk_X, D * PER * C, (o->rk_X.rows = D, o->rk_X.cols = PER * C)); SHAPE(o->rk_out, OUT * C, o->rk_out.length = OUT * C);
  SHAPE(o->rk_n, C, o->rk_n.length = C); SHAPE(o->rk_ran, C, o->rk_ran.length = C);
  if (query) return 0;
  if (small) return 6;
  int64_t n[64]; bool ran[64];
  advance(C, in->rk_seeds.data, in->rk_X.data, in->rk_n.data, in->rk_out.data, in->rk_scale, in->rk_phase, o->rk_X.data, n, o->rk_out.data, ran);
  settle(C, o->rk_X.data, n, o->rk_out.data, ran, in->rk_total, in->rk_phase, &o->rk_total, &o->rk_phase, &o->rk_finished, o->rk_n.data, o->rk_ran.data);
  return 0;
}
"""
const MAIN_C = raw"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "t_driver.h"
extern int64_t fail_at, group_calls;
enum { C = 8 };
static int64_t seeds[C]; static double X[3 * 2 * C], out[4 * C]; static int64_t n[C]; static bool ran[C];
static int bad = 0;
#define CHECK(x) do { if (!(x)) { ++bad; printf("FAILED line %d: %s\n", __LINE__, #x); } } while (0)
static void start(t_driver *d) {
  t_init(d);
  d->rec.seeds.data = seeds; d->rec.seeds.length = C; d->rec.X.data = X; d->rec.X.rows = 3; d->rec.X.cols = 2 * C;
  d->rec.n.data = n; d->rec.n.length = C; d->rec.out.data = out; d->rec.out.length = 4 * C; d->rec.ran.data = ran; d->rec.ran.length = C;
  d->rec.scale = 0.37; d->rec.phase = 0; d->rec.total = 1.0;
}
static int same(const t_driver *a, const t_driver *b) {
  const t_record *p = &a->rec, *q = &b->rec;
  return p->total == q->total && p->phase == q->phase && p->finished == q->finished && p->X.cols == q->X.cols && p->X.rows == q->X.rows &&
    !memcmp(p->X.data, q->X.data, sizeof X) && !memcmp(p->n.data, q->n.data, sizeof n) && !memcmp(p->out.data, q->out.data, sizeof out) &&
    !memcmp(p->ran.data, q->ran.data, sizeof ran);
}
static const bool *grouping(int g, int64_t *k) {
  static bool m[C * C]; memset(m, 0, sizeof m);
  *k = (int64_t[]){1, 2, 2, 3, 8}[g];
  for (int c = 0; c < C; ++c) m[(g == 0 ? 0 : g == 1 ? c / 4 : g == 2 ? c % 2 : g == 3 ? (c == 5 ? 0 : c < 3 ? 2 : 1) : C - 1 - c) * C + c] = true;
  return m;
}
static t_driver *the_driver; static int64_t the_g;
static int one_barrier(t_driver *d) { int64_t k; const bool *m = grouping((int)the_g, &k); return t_barrier(d, m, k, C); }
static int mixed(t_driver *d) { int s = t_group(d); return s ? s : t_coordinate(d); }
static int stop_at(void *ctx) { return --*(int *)ctx < 0; }
int main(void) {
  for (int c = 0; c < C; ++c) { seeds[c] = 1001 + 7 * c; n[c] = c; }
  for (int i = 0; i < 48; ++i) X[i] = cos(i * 1.7);
  for (int i = 0; i < 32; ++i) out[i] = i * 0.01;
  for (int g = 0; g < 5; ++g) {
    t_driver a, b; start(&a); start(&b); the_driver = &b; the_g = g; int64_t k;
    int steps = 0;
    while (!a.rec.finished) {
      CHECK(t_step(&a) == 0); CHECK(one_barrier(&b) == 0); CHECK(same(&a, &b)); ++steps;
      if (steps == 4) {       /* refusals leave the record as it was, byte for byte, and the run goes on */
        t_record before = b.rec; double x[48]; memcpy(x, b.rec.X.data, sizeof x);
        const bool *m = grouping(g, &k); bool wrong[C * C]; memcpy(wrong, m, sizeof wrong);
        wrong[0] = !wrong[0]; CHECK(t_barrier(&b, wrong, k, C) == 1);
        memset(wrong, 0, sizeof wrong); memset(wrong, 1, C); CHECK(t_barrier(&b, wrong, 2, C) == 1);  /* an empty group */
        CHECK(t_barrier(&b, NULL, 1, C) == 1); CHECK(t_barrier(&b, m, 0, C) == 1);
        fail_at = seeds[C - 1]; CHECK(t_barrier(&b, m, k, C) == 4); fail_at = -1;                      /* a group refuses */
        b.rec.seeds.length = 7; CHECK(t_barrier(&b, m, k, C) == 1); b.rec.seeds.length = C;            /* no equal blocks */
        const double *X0 = b.rec.X.data; b.rec.X.data = NULL; CHECK(t_barrier(&b, m, k, C) == 1); b.rec.X.data = X0;
        double t = b.rec.total; b.rec.total = NAN; CHECK(t_barrier(&b, m, k, C) == 3); b.rec.total = t; /* the coordinator refuses */
        CHECK(!memcmp(&before, &b.rec, sizeof before)); CHECK(!memcmp(x, b.rec.X.data, sizeof x)); CHECK(same(&a, &b));
      }
      if (steps == 6) { CHECK(t_step(&a) == 0); CHECK(mixed(&b) == 0); CHECK(same(&a, &b)); }          /* one call of all chains */
    }
    t_driver e; start(&e); int left = 3; int64_t calls = 0;                                             /* stop and resume */
    CHECK(t_run(&e, one_barrier, stop_at, NULL, &left, &calls) == 0 && calls == 3 && !e.rec.finished);
    CHECK(t_run(&e, one_barrier, NULL, NULL, NULL, &calls) == 0 && calls == 6 && same(&a, &e));
    printf("grouping %d: %d barriers, phase %lld, total %.17g\n", g, steps, (long long)b.rec.phase, b.rec.total);
    t_free(&a); t_free(&b); t_free(&e);
  }
  printf("%s, %lld group calls\n", bad ? "FAILED" : "ALL SAME", (long long)group_calls);
  return bad != 0;
}
"""

refused(b) = try resumable_c(collect(H); prefix = "t", barrier = b); error("accepted: ", b) catch e; e isa ArgumentError ? e.msg : rethrow() end
base = (; group = :group, coordinate = :coordinate, names...)
for (what, b) in ["no such entry" => merge(base, (; group = :gone)), "not an input" => merge(base, (; inputs = [names.inputs; :total])),
                  "a scalar" => merge(base, (; inputs = [names.inputs; :scale])), "an output left out" => merge(base, (; outputs = [:X, :n, :out])),
                  "not an output" => merge(base, (; outputs = [names.outputs; :seeds])), "output not an input" => merge(base, (; inputs = [:seeds, :X, :n, :ran])),
                  "a name twice" => merge(base, (; inputs = [names.inputs; :X]))]
    println(rpad(what, 22), refused(b))
end

mktempdir() do dir
    for (f, s) in ("t_driver.h" => D.header, "t_driver.c" => D.source, "entries.c" => ENTRIES_C, "main.c" => MAIN_C)
        write(joinpath(dir, f), s)
    end
    cc = isempty(ARGS) ? "gcc" : ARGS[1]
    cd(dir) do
        run(`$cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-sanitize-recover=all
             t_driver.c entries.c main.c -lm -o check`)
        run(`./check`)
    end
end
