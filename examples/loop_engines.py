"""Where a loop body runs: workspace kinds, and the loop engines that
compile(loop_engines=...) names. Every result is compared against the scalar
CPU loop; whether a GPU is present changes where the body runs, not what this
script prints."""
import warnings

import numpy as np
import aadc

print("aadc", aadc.__version__, "engine", aadc.__engine_version__)

N = 200_000
with aadc.record_kernel() as k:
    S0 = aadc.idouble(100.0); aS0 = S0.mark_as_input()
    sig = aadc.idouble(0.2); asig = sig.mark_as_input()

    def call(z):
        ST = S0 * aadc.math.exp(-0.5 * sig * sig + sig * z)
        return aadc.iif(ST > 100.0, ST - 100.0, 0.0)

    pv = aadc.loop_reduce(call, aadc.philox(N, 1, "normal", seed=42), name="mc")
    apv = pv.mark_as_output()


def replay(kind):
    """pv, delta, vega in lane 0 at S0 = 105, sigma = 0.25."""
    ws = k.create_workspace(kind=kind)
    ws.set_val(aS0, 105.0); ws.set_val(asig, 0.25)
    ws.forward()
    ws.set_diff(apv, 1.0); ws.reverse()
    first = lambda v: float(np.atleast_1d(v)[0])
    return np.array([first(ws.val(apv)), first(ws.diff(aS0)), first(ws.diff(asig))])


ref = replay("scalar")
print("CPU loop, scalar workspace: pv %.8f  delta %.8f  vega %.8f" % tuple(ref))
print("the loop block replays on", k.blocks()[1]["kinds"])


def row(what, got, rtol):
    print(f"  {what:<46} {'yes' if np.allclose(got, ref, rtol=rtol, atol=0) else 'NO'}")


print("\nagrees with the scalar CPU loop:")
row("CPU loop, 'avx2' workspace (1e-12)", replay("avx2"), 1e-12)
row("CPU loop, 'avx2-f32' workspace (1e-4)", replay("avx2-f32"), 1e-4)

# The loop engine is chosen at compile time, per loop block, without
# recording again. The workspace kind is independent of it.
r = k.compile(loop_engines="jit")
print("\ncompile(loop_engines='jit') ->", r["loop_engines"])
row("CPU AVX2 JIT engine, double (1e-12)", replay("scalar"), 1e-12)
r = k.compile(loop_engines={"*": "jit-f32"})
print("compile(loop_engines={'*': 'jit-f32'}) ->", r["loop_engines"])
row("CPU AVX2 JIT engine, single precision (1e-4)", replay("scalar"), 1e-4)

# A GPU engine runs the body on the GPU when this process has one; otherwise
# the block stays on its CPU loop and compile() says why, once, with a
# LoopEngineFallbackWarning.
print()
for engine in ("ptx", "sass", "amdgpu", "metal"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e = k.compile(loop_engines=engine)["loop_engines"]["top/mc"]
    warned = any(issubclass(w.category, aadc.LoopEngineFallbackWarning) for w in caught)
    on_gpu = e["engine"] == engine and e["reason"] is None and not warned
    on_cpu = e["engine"] == "cpu" and isinstance(e["reason"], str) and warned
    print(f"  {engine!r:<9} on the GPU, or on 'cpu' with a reason and a warning: "
          f"{'yes' if on_gpu or on_cpu else 'NO'}")
    row(f"  {engine!r} result (1e-4)", replay("scalar"), 1e-4)

# A bad plan raises and changes nothing: the block stays on the engine of the
# previous compile ('jit-f32' here, whose results differ from the CPU loop's in
# the last bits), and the replay gives the same bits as before the bad plan.
# {} puts every block back on its CPU loop.
k.compile(loop_engines={"*": "jit-f32"})
before = replay("scalar")
try:
    k.compile(loop_engines={"top/no_such_loop": "jit"})
except KeyError as e:
    print("\nunknown path: KeyError:", e)
print("after it, the block's engine:", k.blocks()[1]["loop_engine"]["engine"])
print("  same bits as before the bad plan:", "yes" if np.array_equal(replay("scalar"), before) else "NO")
print("  and those bits differ from the CPU loop's:", "NO" if np.array_equal(before, ref) else "yes")
print("compile(loop_engines={}) ->", k.compile(loop_engines={})["loop_engines"])
