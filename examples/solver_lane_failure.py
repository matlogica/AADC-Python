"""A solver that fails on one scenario: that scenario reads NaN, the others
are exact. A Newton calibration (aadc.root_scalar) feeds an aadc.loop_reduce;
scenario 1 is given a quote the calibration cannot match (no real root)."""
import numpy as np
import aadc

print("aadc", aadc.__version__, "engine", aadc.__engine_version__)

N = 20_000
with aadc.record_kernel() as k:
    quote = aadc.idouble(10.0); aq = quote.mark_as_input()
    S0 = aadc.idouble(100.0); aS0 = S0.mark_as_input()
    # sigma solves 0.4 * S0 * s * (1 + 0.1 s) = quote: no real root for quote < -100
    sigma = aadc.root_scalar(lambda s: 0.4 * S0 * s * (1.0 + 0.1 * s) - quote, x0=0.2)

    def call(z):
        ST = S0 * aadc.math.exp(0.02 - 0.5 * sigma * sigma + sigma * z)
        return aadc.iif(ST > 100.0, ST - 100.0, 0.0) * np.exp(-0.02)

    pv = aadc.loop_reduce(call, aadc.philox(N, 1, "normal", seed=7), name="mc")
    asig, apv = sigma.mark_as_output(), pv.mark_as_output()

quotes = np.array([10.0, -300.0, 12.0, 8.0])   # scenario 1 has no solution

# 1. A vector workspace of this CPU (4 lanes with AVX2, 2 on Apple silicon):
# lane 1 fails, the other lanes continue.
ws = k.create_workspace(kind="auto")
L = ws.lanes
ok_lanes = [l for l in range(L) if l != 1]
ws.set_val(aq, quotes[:L]); ws.set_val(aS0, 104.0)
ws.forward()
flags_fwd = [ws.is_any_error(lane=l) for l in range(L)]
print("1. failed check on lane 1:", [e[2] for e in ws.errors(lane=1) if e[3]])
print("   failed check on lane 0:", [e[2] for e in ws.errors(lane=0) if e[3]])
ws.set_diff(apv, 1.0); ws.reverse()
lanes = np.array([ws.val(asig), ws.val(apv), ws.diff(aq), ws.diff(aS0)]).T
np.set_printoptions(precision=10, suppress=True)
print("   lane  sigma, pv, dpv/dquote, dpv/dS0")
for l in range(L):
    print(f"   {l}    {lanes[l]}")
print("   is_any_error after forward():", flags_fwd)
print("   is_any_error after reverse():", [ws.is_any_error(lane=l) for l in range(L)])


def scalar(q):
    s = k.create_workspace(kind="scalar")
    s.set_val(aq, q); s.set_val(aS0, 104.0)
    s.forward(); s.set_diff(apv, 1.0); s.reverse()
    return np.array([s.val(asig), s.val(apv), s.diff(aq), s.diff(aS0)]), s.is_any_error()


for l in ok_lanes:
    ref, err = scalar(quotes[l])
    print(f"   lane {l} against a scalar replay: same bits {'yes' if np.array_equal(lanes[l], ref) else 'NO'}; "
          f"scalar replay error {err}")

# 2. aadc.evaluate raises ComputeBlockError; the batch it computed is attached.
try:
    aadc.evaluate(k, {apv: [aq, aS0]}, {aq: quotes, aS0: 104.0})
except aadc.ComputeBlockError as e:
    print("\n2. evaluate: ComputeBlockError; first_scenario", e.first_scenario,
          "scenarios", e.scenarios)
    print("   .values[pv]          ", e.values[apv])
    print("   .derivs[pv][quote]   ", e.derivs[apv][aq])
    same = (np.array_equal(e.values[apv][ok_lanes], lanes[ok_lanes, 1])
            and np.array_equal(e.derivs[apv][aq][ok_lanes], lanes[ok_lanes, 2]))
    print(f"   rows {', '.join(map(str, ok_lanes))} equal the workspace lanes:", "yes" if same else "NO")
else:
    print("\n2. evaluate raised ComputeBlockError: NO")
