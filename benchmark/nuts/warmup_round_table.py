"""One table of a warmup_round_variants.py result, and the GPU compiler's stage times per compile.

usage: warmup_round_table.py OUT.json [LOG]
LOG is the standard error of a run of warmup_round_variants.py on a GPU with
TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_VMODULE=gpu_compiler=1,nvptx_compiler=1,compile_module_to_llvm_ir=1,nvptx_backend=1
in its environment: per compile, the seconds of the backend's passes and of its code generation, the
number of kernels, and the slowest kernels' seconds to PTX and to a binary.
"""
import json, re, sys, collections
r = json.load(open(sys.argv[1]))
e = r["environment"]
print("device", e.get("device"), "shared", e.get("gpu_slot_shared"), "load", [round(x, 1) for x in e["load"]])
print(f"{'variant':22s} {'eqns':>6s} {'lowered':>7s}  trace+lower     compile          first   second  differing")
order = []
for v, x in r["variants"].items():
    runs = x["runs"]; order.append(v)
    tl = [round(a["trace_seconds"] + a["lower_seconds"], 2) for a in runs]
    c = [round(a["compile_seconds"], 2) for a in runs]
    f = [round(a["first_call_seconds"], 3) for a in runs if "first_call_seconds" in a]
    s = [round(a["second_call_seconds"], 3) for a in runs if "second_call_seconds" in a]
    d = [a.get("against_emitted", {}).get("differing_leaves", "-") for a in runs]
    print(f"{v:22s} {x['equations']:6d} {x['lowered_operations']:7d}  {str(tl):15s} {str(c):16s} {str(f[:1]):8s} {str(s):16s} {d}")
turns = {v: sorted(x["alternating_call_seconds"]) for v, x in r["variants"].items() if x.get("alternating_call_seconds")}
if turns:
    print("calls in turn, seconds: least, median, most")
    for v, t in turns.items():
        print(f"{v:22s} {t[0]:8.3f} {t[len(t) // 2]:8.3f} {t[-1]:8.3f}   of {len(t)}")
if len(sys.argv) > 2:
    tm = re.compile(r'\] (.*?) time: ([0-9.]+) (s|ms|us|ns)\b \((\d+) us\)')
    segs, cur = [], None
    for l in open(sys.argv[2], errors="replace"):
        t = tm.search(l)
        if not t:
            continue
        label, us = t.group(1), int(t.group(4))
        if label.startswith("GpuCompiler::RunHloPasses for "):
            cur = dict(module=label.split(" for ")[1], passes=us / 1e6, backend=0.0, ptx=[], cubin=[]); segs.append(cur)
        if cur is None:
            continue
        if "PtxToCubin" in label: cur["cubin"].append(us / 1e6)
        elif "CompileToPtx" in label: cur["ptx"].append(us / 1e6)
        elif label.startswith("GpuCompiler::RunBackend for "): cur["backend"] = us / 1e6
    big = [s for s in segs if s["module"] == "jit__lambda"]
    reps = len(big) // len(order)
    names = order * reps
    for n, s in zip(names, big):
        c = sorted(s["cubin"], reverse=True); p = sorted(s["ptx"], reverse=True)
        print(f"{n:22s} passes {s['passes']:5.2f} backend {s['backend']:5.2f}  kernels {len(c):3d}  to PTX sum {sum(p):5.2f} top {[round(x, 2) for x in p[:5]]}  to binary sum {sum(c):5.2f} top {[round(x, 2) for x in c[:5]]}  over 0.5 s: {sum(1 for x in c if x > 0.5)}")
