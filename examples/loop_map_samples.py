"""loop_map, active samples, 2-D samples and vector results; how many times
the body is called while recording, and with what; the same call outside a
recording."""
import numpy as np
import aadc

print("aadc", aadc.__version__, "engine", aadc.__engine_version__)

# Active samples: each rate is an input and gets its own derivative.
with aadc.record_kernel() as k:
    rates = aadc.array([0.01, 0.015, 0.02, 0.03]); ar = rates.mark_as_input()
    annuity = aadc.loop_map(lambda r: (1.0 - aadc.math.exp(-5.0 * r)) / r, rates, name="annuities")
    print("loop_map while recording:", type(annuity).__name__, annuity.shape)
    aout = annuity.mark_as_output()
ar, aout = list(ar), list(aout)
new = [0.012, 0.011, 0.025, 0.031]
v, d, _ = aadc.evaluate(k, {aout[2]: ar}, {a: [x] for a, x in zip(ar, new)}, aadc.ThreadPool(1))
print("annuity[2] at the new rates:", round(v[aout[2]][0], 12),
      " closed form:", round((1 - np.exp(-5 * 0.025)) / 0.025, 12))
print("d annuity[2] / d rate[j]:", [round(float(d[aout[2]][a][0]), 10) for a in ar])
r2 = 0.025
f2, df2 = (1 - np.exp(-5 * r2)) / r2, (5 * r2 * np.exp(-5 * r2) - (1 - np.exp(-5 * r2))) / r2**2
grad = [float(d[aout[2]][a][0]) for a in ar]
ok = abs(v[aout[2]][0] - f2) < 1e-12 and abs(grad[2] - df2) < 1e-9 and grad[:2] + grad[3:] == [0.0, 0.0, 0.0]

# 2-D samples (N, d): the body receives a length-d array. A body returning a
# sequence of length m gives (m,) from loop_reduce and (N, m) from loop_map.
paths = np.random.default_rng(1).standard_normal((50, 3))
with aadc.record_kernel() as k:
    a = aadc.idouble(1.5); aa = a.mark_as_input()
    legs = aadc.loop_reduce(lambda w: [a * aadc.math.exp(0.1 * w[0]) + w[1], a * w[2] * w[2]],
                            paths, reduce="sum")
    rows = aadc.loop_map(lambda w: [a * w[0], a * w[1]], paths)
    print("\n2-D samples", paths.shape, "-> loop_reduce", legs.shape, " loop_map", rows.shape)
    al = legs.mark_as_output()
v, d, _ = aadc.evaluate(k, {al[1]: [aa]}, {aa: [2.0]}, aadc.ThreadPool(1))
print("d legs[1] / d a =", round(d[al[1]][aa][0], 10),
      " closed form:", round(float(np.sum(paths[:, 2] ** 2)), 10))
ok = ok and abs(d[al[1]][aa][0] - np.sum(paths[:, 2] ** 2)) < 1e-10 and legs.shape == (2,) and rows.shape == (50, 2)

# While recording the body is called three times, all on sample 0: once with
# an idouble (the call that is recorded), then twice with recording paused and
# a plain float (the two paused results must be equal: the check that the body
# keeps no state). The other samples'
# record-time values come from the recorded body, not from Python.
seen = []
with aadc.record_kernel():
    x = aadc.idouble(1.0); x.mark_as_input()
    def spy(zi):
        seen.append(type(zi).__name__)
        return x * zi * zi
    aadc.loop_reduce(spy, [1.0, 2.0, 3.0])
print("\nargument types seen by the body:", seen)

# Outside a recording: an ordinary loop, plain numbers out.
plain_sum = aadc.loop_reduce(lambda r: r * r, [1.0, 2.0, 3.0], reduce="sum")
plain_map = aadc.loop_map(lambda r: r * r, [1.0, 2.0, 3.0])
print("outside a recording:", plain_sum, plain_map)

ok = ok and seen == ["idouble", "float", "float"] and plain_sum == 14.0 and list(plain_map) == [1.0, 4.0, 9.0]
print("values and derivatives match the closed forms:", "yes" if ok else "NO")
