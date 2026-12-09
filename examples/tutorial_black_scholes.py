"""Tutorial: Black-Scholes call price and Greeks, checked against finite differences."""
import numpy as np
import aadc


def norm_cdf(z):
    return 0.5 * (1.0 + aadc.math.erf(z / np.sqrt(2.0)))


def bs_call(spot, strike, vol, rate, t):
    """Plain Python: works on floats and, unchanged, on idouble."""
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    return spot * norm_cdf(d1) - strike * np.exp(-rate * t) * norm_cdf(d2)


# Record once.
with aadc.record_kernel() as kernel:
    spot, vol, rate = aadc.idouble(100.0), aadc.idouble(0.2), aadc.idouble(0.03)
    spot_arg, vol_arg, rate_arg = (v.mark_as_input() for v in (spot, vol, rate))
    price_res = bs_call(spot, 100.0, vol, rate, 1.0).mark_as_output()

print("passive warnings:", kernel.num_passive_warnings())

# Replay at a point that was NOT the recording point.
point = {spot_arg: 110.0, vol_arg: 0.25, rate_arg: 0.01}
ws = kernel.create_workspace()
for h, v in point.items():
    ws.set_val(h, v)
ws.forward()
ws.set_diff(price_res, 1.0)
ws.reverse()

# Central finite differences on the plain-float pricer, as an independent oracle.
S, V, R = 110.0, 0.25, 0.01
h = 1e-5
fd = {
    "delta": (bs_call(S + h, 100.0, V, R, 1.0) - bs_call(S - h, 100.0, V, R, 1.0)) / (2 * h),
    "vega":  (bs_call(S, 100.0, V + h, R, 1.0) - bs_call(S, 100.0, V - h, R, 1.0)) / (2 * h),
    "rho":   (bs_call(S, 100.0, V, R + h, 1.0) - bs_call(S, 100.0, V, R - h, 1.0)) / (2 * h),
}
aad = {"delta": ws.diff(spot_arg), "vega": ws.diff(vol_arg), "rho": ws.diff(rate_arg)}

print(f"price  AADC {ws.val(price_res):.8f}   plain Python {bs_call(S, 100.0, V, R, 1.0):.8f}")
for g in ("delta", "vega", "rho"):
    print(f"{g:6} AADC {aad[g]:12.8f}   FD {fd[g]:12.8f}   |diff| {abs(aad[g] - fd[g]):.1e}")
print("every Greek within 1e-6 of finite differences:",
      "yes" if all(abs(aad[g] - fd[g]) < 1e-6 for g in fd) else "NO")

# Many spots at once.
spots = np.linspace(80.0, 120.0, 5)
values, derivs, _ = aadc.evaluate(
    kernel, {price_res: [spot_arg, vol_arg]},
    {spot_arg: spots, vol_arg: 0.25, rate_arg: 0.01})
print("\n  spot     price     delta      vega")
for i, s in enumerate(spots):
    print(f"{s:6.1f} {values[price_res][i]:9.4f} {derivs[price_res][spot_arg][i]:9.4f} "
          f"{derivs[price_res][vol_arg][i]:9.4f}")
