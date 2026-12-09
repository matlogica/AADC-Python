"""Calibration -> Monte Carlo. A volatility is solved from an active market
quote with aadc.root_scalar; the loop body reads it, so the derivative with
respect to the quote flows back through the loop block and the solver. Then
16 scenarios on 4 threads: the body is never called at replay."""
import numpy as np
import aadc

print("aadc", aadc.__version__, "engine", aadc.__engine_version__)

z = np.sin(0.7 * np.arange(10_000) + 0.3) * 1.7      # plain data: copied into the tape
calls = {"n": 0}


def record(loop):
    with aadc.record_kernel() as k:
        S0 = aadc.idouble(100.0); aS0 = S0.mark_as_input()
        q = aadc.idouble(18.0);   aq = q.mark_as_input()      # market quote
        # calibration: S0 * (1 - exp(-vol)) = q
        vol = aadc.root_scalar(lambda v: S0 * (1.0 - aadc.math.exp(-v)) - q, x0=0.1)

        def payoff(zi):                                       # reads S0 and vol
            calls["n"] += 1
            ST = S0 * aadc.math.exp(-0.5 * vol * vol + vol * zi)
            return aadc.iif(ST > 100.0, ST - 100.0, 0.0)

        if loop:
            pv = aadc.loop_reduce(payoff, z, name="mc_pricer")
        else:
            pv = sum((payoff(zi) for zi in z), aadc.idouble(0.0)) / len(z)
        apv = pv.mark_as_output()
    return k, aS0, aq, apv


res = {}
for loop in (False, True):
    k, aS0, aq, apv = record(loop)
    v, d, _ = aadc.evaluate(k, {apv: [aS0, aq]}, {aS0: [103.0], aq: [21.0]}, aadc.ThreadPool(1))
    res[loop] = np.array([v[apv][0], d[apv][aS0][0], d[apv][aq][0]])
    print(f"{'loop_reduce' if loop else 'unrolled':11s}  pv {res[loop][0]:.10f}"
          f"  dpv/dS0 {res[loop][1]:.10f}  dpv/dq {res[loop][2]:.10f}")


# Independent reference in plain NumPy: solve the calibration in closed form, vol = -log(1 - q / S0), price the
# same draws, and take the derivatives by central finite differences of that function.
def numpy_pv(S0, q):
    vol = -np.log(1.0 - q / S0)
    return np.mean(np.maximum(S0 * np.exp(-0.5 * vol * vol + vol * z) - 100.0, 0.0))


h = 1e-5
ref = np.array([numpy_pv(103.0, 21.0),
                (numpy_pv(103.0 + h, 21.0) - numpy_pv(103.0 - h, 21.0)) / (2 * h),
                (numpy_pv(103.0, 21.0 + h) - numpy_pv(103.0, 21.0 - h)) / (2 * h)])
print(f"numpy       pv {ref[0]:.10f}  dpv/dS0 {ref[1]:.10f}  dpv/dq {ref[2]:.10f}  (closed-form vol, FD)")
ok = (np.allclose(res[True], res[False], rtol=1e-12, atol=0)
      and abs(res[True][0] - ref[0]) < 1e-8 * abs(ref[0])
      and np.allclose(res[True][1:], ref[1:], rtol=1e-6, atol=0))
print("loop_reduce == unrolled (1e-12); pv matches NumPy (1e-8), derivatives match its finite differences (1e-6):",
      "yes" if ok else "NO")

calls["n"] = 0
k, aS0, aq, apv = record(True)
print("\nbody calls while recording:", calls["n"], f"(N = {len(z)}; one recorded, one paused check)")
for b in k.blocks()[1:]:                 # [0] is the top level
    print(f"  block {b['name']!r:12s} replays on {b['kinds']}")

calls["n"] = 0
quotes = 15.0 + 0.5 * np.arange(16)
v, d, _ = aadc.evaluate(k, {apv: [aq]}, {aS0: 100.0, aq: quotes}, aadc.ThreadPool(4))
print("16 scenarios on 4 threads; body calls during replay:", calls["n"])
ws = k.create_workspace(kind="scalar")
ws.set_val(aS0, 100.0); ws.set_val(aq, quotes[5]); ws.forward()
print("scenario 5 == a scalar replay, bitwise:", "yes" if v[apv][5] == ws.val(apv) else "NO")
print("dpv/dq at quotes 15, 17.5, 20:", np.round(d[apv][aq][[0, 5, 10]], 10))
