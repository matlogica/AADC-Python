"""QuantLib on aadc: price a portfolio of OIS swaps once, get every curve delta from one reverse pass, and replay
the recorded QuantLib code on thousands of curve scenarios.

The QuantLib here is the AADC-enabled QuantLib (the `aadc-quantlib` wheel): QuantLib 1.38 with its sources adapted to
AADC's active number type, used through QuantLib's ordinary Python API. Its C++ code (curves, swaps, schedules, the
discounting engine) is what gets recorded. The standard `QuantLib` wheel (plain doubles) is the reference for every
number here; it runs in a separate process (see _portfolio.py).

    pip install -U aadc aadc-quantlib
    pip install "QuantLib==1.38"
"""
import time

import numpy as np

import aadc
import aadc_quantlib as aql      # QuantLib built for aadc: every Real can be an aadc.idouble
from _portfolio import FORECAST, PILLARS_M, SPREAD, plain_quantlib_npvs, portfolio_npv


def yes(ok):
    return "yes" if ok else "NO"


# Record once. The inputs are the 12 forecast zero rates and the discount spread.
t0 = time.perf_counter()
with aadc.record_kernel() as kernel:
    rates = [aadc.idouble(r) for r in FORECAST]
    rate_args = [r.mark_as_input() for r in rates]
    spread = aadc.idouble(SPREAD)
    spread_arg = spread.mark_as_input()
    npv_res = portfolio_npv(aql, rates, spread).mark_as_output()
t_record = time.perf_counter() - t0
print(f"recorded QuantLib in {t_record * 1e3:.0f} ms; passive warnings: {kernel.num_passive_warnings()}")

# Value and all 13 sensitivities from one forward + one reverse pass.
args = rate_args + [spread_arg]
inputs = {a: [r] for a, r in zip(rate_args, FORECAST)}
inputs[spread_arg] = [SPREAD]
values, derivs, _ = aadc.evaluate(kernel, {npv_res: args}, inputs)
npv = values[npv_res][0]
aad = np.array([derivs[npv_res][a][0] for a in args]) * 1e-4            # per basis point

# Reference: plain QuantLib, each input bumped up and down by 0.01 bp (central differences).
h = 1e-6
cases = [(FORECAST, SPREAD)]
for i in range(len(FORECAST)):
    up, dn = list(FORECAST), list(FORECAST)
    up[i] += h
    dn[i] -= h
    cases += [(up, SPREAD), (dn, SPREAD)]
cases += [(FORECAST, SPREAD + h), (FORECAST, SPREAD - h)]
ref_npvs = plain_quantlib_npvs(cases)
ref = ref_npvs[0]
fd = np.array([(ref_npvs[1 + 2 * i] - ref_npvs[2 + 2 * i]) / (2 * h) for i in range(len(args))]) * 1e-4

print(f"portfolio NPV: aadc {npv:,.4f}   plain QuantLib {ref:,.4f}")
print(f"{'input':>16} {'aadc, per bp':>14} {'bump, per bp':>14}")
labels = [f"zero rate {m}M" for m in PILLARS_M] + ["discount spread"]
for name, a, b in zip(labels, aad, fd):
    print(f"{name:>16} {a:14.2f} {b:14.2f}")
gross = np.abs(fd).sum()
print("value matches plain QuantLib (1e-8 relative):", yes(abs(npv - ref) <= 1e-8 * abs(ref)))
print("every delta matches plain-QuantLib bumps (1e-6 of the total absolute delta):",
      yes(np.abs(aad - fd).max() <= 1e-6 * gross))

# The recorded QuantLib code, replayed on 10,000 curve scenarios: parallel shifts and twists.
rng = np.random.default_rng(7)
n = 10_000
shift, twist = rng.normal(0, 0.0050, n), rng.normal(0, 0.0020, n)
w = np.linspace(-1.0, 1.0, len(FORECAST))
scen = {a: FORECAST[i] + shift + twist * w[i] for i, a in enumerate(rate_args)}
scen[spread_arg] = np.full(n, SPREAD)
kernel.compile("auto")
t0 = time.perf_counter()
values, derivs, _ = aadc.evaluate(kernel, {npv_res: args}, scen, aadc.ThreadPool(1))
t_replay = time.perf_counter() - t0
print(f"\n{n:,} scenarios, value + 13 sensitivities each, 1 thread: {t_replay * 1e3:.0f} ms "
      f"({t_replay / n * 1e6:.1f} us per scenario)")
check = rng.choice(n, 5, replace=False)
ref5 = plain_quantlib_npvs([([float(scen[a][k]) for a in rate_args], SPREAD) for k in check])
worst = max(abs(values[npv_res][k] - r) for k, r in zip(check, ref5))
print(f"5 random scenarios re-priced with plain QuantLib, worst difference: {worst:.1e}")
print("scenario values match plain QuantLib (1e-6 absolute):", yes(worst < 1e-6))
