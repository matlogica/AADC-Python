"""aadc.root_scalar: an implied volatility that is re-solved at every replay, with its exact derivatives.

The Black-Scholes implied volatility is the root of  BS(vol) - price = 0. `aadc.root_scalar` records that equation
once, as a Newton solver. At replay the solver runs again on the new price, and the reverse pass gives the
derivatives of the root by the implicit function theorem:

    d vol / d price = 1 / vega,      d vol / d spot = -delta / vega.

No Newton iteration is unrolled onto the tape, so the iteration count is not frozen at the recorded one.
"""
import math

import aadc

K, T, R = 100.0, 1.0, 0.02


def norm_cdf(x):
    return 0.5 * (1.0 + aadc.math.erf(x / math.sqrt(2.0)))


def bs_call(spot, vol):
    d1 = (aadc.math.log(spot / K) + (R + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    return spot * norm_cdf(d1) - K * math.exp(-R * T) * norm_cdf(d2)


def bs_float(spot, vol):
    d1 = (math.log(spot / K) + (R + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    d2 = d1 - vol * math.sqrt(T)
    n = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    return spot * n(d1) - K * math.exp(-R * T) * n(d2), n(d1), spot * math.sqrt(T) * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)


with aadc.record_kernel() as kernel:
    # The inputs are plain idoubles, created before the solve; the solver function closes over them. (In aadc
    # 2.37.1 and 2.37.2, an element of an active aadc.array indexed INSIDE the solver function is recorded as a
    # constant: take such elements out before the solve, as here.)
    spot = aadc.idouble(100.0); spot_arg = spot.mark_as_input()
    price = aadc.idouble(10.0); price_arg = price.mark_as_input()
    vol = aadc.root_scalar(lambda v: bs_call(spot, v) - price, x0=0.2, xtol=1e-12)
    vol_res = vol.mark_as_output()

print("passive warnings:", kernel.num_passive_warnings())

ok = kernel.num_passive_warnings() == 0
for s, p in ((100.0, 10.0), (105.0, 12.0), (95.0, 6.5)):
    values, derivs, _ = aadc.evaluate(kernel, {vol_res: [spot_arg, price_arg]}, {spot_arg: [s], price_arg: [p]})
    v = values[vol_res][0]
    dv_ds, dv_dp = derivs[vol_res][spot_arg][0], derivs[vol_res][price_arg][0]
    repriced, delta, vega = bs_float(s, v)
    print(f"spot {s:5}  price {p:5}:  implied vol {v:.10f}  (re-priced {repriced:.10f})"
          f"   d vol/d price {dv_dp:.8f} vs 1/vega {1 / vega:.8f}"
          f"   d vol/d spot {dv_ds:.8f} vs -delta/vega {-delta / vega:.8f}")
    ok = (ok and abs(repriced - p) < 1e-9 and abs(dv_dp - 1 / vega) < 1e-8 * abs(1 / vega)
          and abs(dv_ds + delta / vega) < 1e-8 * abs(delta / vega))

print("every replay re-solves, and both derivatives match 1/vega and -delta/vega (1e-8):", "yes" if ok else "NO")
