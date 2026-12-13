"""One kernel, several threads: aadc.evaluate over a thread pool, a workspace
per Python thread, recording in two threads at once, and a kernel that one
thread recompiles while others replay it."""
import threading

import numpy as np
import aadc

print("aadc", aadc.__version__, "engine", aadc.__engine_version__)


def record(strike):
    with aadc.record_kernel() as k:
        S0 = aadc.idouble(100.0); aS0 = S0.mark_as_input()
        sig = aadc.idouble(0.2); asig = sig.mark_as_input()

        def call(z):
            ST = S0 * aadc.math.exp(-0.5 * sig * sig + sig * z)
            return aadc.iif(ST > strike, ST - strike, 0.0)

        apv = aadc.loop_reduce(call, aadc.philox(20_000, 1, seed=1), name="mc").mark_as_output()
    return k, aS0, asig, apv


k, aS0, asig, apv = record(100.0)
spots = np.linspace(80.0, 120.0, 64)

# 1. aadc.evaluate: the scenarios spread over threads; the GIL is released.
request = {apv: [aS0, asig]}
inputs = {aS0: spots, asig: 0.25}
v1, d1, _ = aadc.evaluate(k, request, inputs, aadc.ThreadPool(1))
v8, d8, _ = aadc.evaluate(k, request, inputs, aadc.ThreadPool(8))
print("1. evaluate on 1 and on 8 threads, the same bits:",
      "yes" if np.array_equal(v1[apv], v8[apv]) and np.array_equal(d1[apv][aS0], d8[apv][aS0]) else "NO")


# 2. Your own threads: one workspace per thread, one kernel shared.
def price(kernel, spot, out, i):
    ws = kernel.create_workspace()           # never share a workspace between threads
    ws.set_val(aS0, spot); ws.set_val(asig, 0.25)
    ws.forward()
    out[i] = ws.val(apv)


out = np.empty(len(spots))
threads = [threading.Thread(target=price, args=(k, s, out, i)) for i, s in enumerate(spots)]
for t in threads: t.start()
for t in threads: t.join()
print("2. 64 Python threads, a workspace each: the values of evaluate:", "yes" if np.array_equal(out, v1[apv]) else "NO")

# 3. Two recordings in two threads started together, each with its own Functions.
kernels = {}
rec = [threading.Thread(target=lambda K=K: kernels.__setitem__(K, record(K))) for K in (95.0, 105.0)]
for t in rec: t.start()
for t in rec: t.join()


def values(kernel, a_s, a_v, a_pv):
    return aadc.evaluate(kernel, {a_pv: []}, {a_s: spots, a_v: 0.25})[0][a_pv]


same = all(np.array_equal(values(*kernels[K]), values(*record(K))) for K in (95.0, 105.0))
print("3. two kernels recorded in two threads started together, each equal to one recorded alone:", "yes" if same else "NO")

# 4. One thread changes the kernel (compile with another loop-engine plan)
# while others replay it. A call that changes the kernel waits for the
# replays in progress, and a replay waits for it: each replay runs on one
# plan, and its value agrees with the reference to rounding. 'scalar' compiles
# the rest of the tape for the single-lane workspaces the readers use.
stop = threading.Event()
plans = ["jit", {}]


def recompile():
    i = 0
    while not stop.is_set():
        k.compile("scalar", loop_engines=plans[i % 2]); i += 1


bad = []


def replays():
    try:
        for _ in range(200):
            ws = k.create_workspace(kind="scalar")
            ws.set_val(aS0, 105.0); ws.set_val(asig, 0.25)
            ws.forward()
            if not np.isclose(ws.val(apv), ref, rtol=1e-12, atol=0):
                bad.append(ws.val(apv))
    except Exception as e:                   # a reader that dies is a failure, not a pass
        bad.append(repr(e))


ws = k.create_workspace(kind="scalar"); ws.set_val(aS0, 105.0); ws.set_val(asig, 0.25); ws.forward()
ref = ws.val(apv)
t0 = threading.Thread(target=recompile); t0.start()
readers = [threading.Thread(target=replays) for _ in range(4)]
for t in readers: t.start()
for t in readers: t.join()
stop.set(); t0.join()
print("4. 800 replays while another thread recompiles: all agree with the reference (1e-12):", "NO" if bad else "yes")
