"""Why record at all: replay 20 000 scenarios, vectorised, with derivatives.

Timings depend on the machine this runs on -- read the RATIO, not the
milliseconds.

`compile('auto')` (also what `compile()` with no argument does) installs the
best vector JIT this machine and licence run (on x86-64 the AVX2 JIT in the
Community Edition, the AVX-512 JIT where a licence has the 'avx512' feature;
'arm64-jit' on AArch64 -- free on macOS, licensed on Linux AArch64), which
evaluates several scenarios per instruction -- the one to use for
`aadc.evaluate()` over a batch. Where no vector JIT is available, 'auto' is
the portable scalar JIT (`compile('scalar')`), one scenario at a time. The
report's 'target' names what was installed.
"""
import math
import time
import numpy as np
import aadc


def black_scholes(spot, strike, vol, rate, t):
    """A pricer in ordinary Python arithmetic. Nothing here knows about AADC."""
    d1 = (np.log(spot / strike) + (rate + 0.5 * vol * vol) * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    n = lambda z: 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))
    return spot * n(d1) - strike * np.exp(-rate * t) * n(d2)


def _erf(z):
    # np has no erf; aadc.idouble carries one, and math.erf serves the plain
    # float run. Same function either way.
    return z.erf() if hasattr(z, "erf") else math.erf(z)


N = 20_000
rng = np.random.default_rng(7)
spots = 100.0 + 10.0 * rng.standard_normal(N)

# --- 1. plain Python, once per scenario, no derivatives ----------------------
t0 = time.perf_counter()
plain = np.array([black_scholes(s, 105.0, 0.2, 0.03, 1.0) for s in spots])
t_plain = time.perf_counter() - t0

# --- 2. record ONCE ----------------------------------------------------------
f = aadc.Functions()
f.start_recording()
s = aadc.idouble(100.0)
a_s = s.mark_as_input()
a_price = black_scholes(s, 105.0, 0.2, 0.03, 1.0).mark_as_output()
f.stop_recording()
print(f"recorded  : {f.num_passive_warnings()} passive warnings")

report = f.compile('auto')
print(f"compiled  : backend={report['backend']}, target={report['target']}, "
      f"forward={report['forward_kernels']}, reverse={report['reverse_kernels']}, "
      f"unavailable={report['unavailable']}")

# --- 3. replay the whole batch, with the delta ------------------------------
t0 = time.perf_counter()
values, derivs, _ = aadc.evaluate(f, {a_price: [a_s]}, {a_s: spots})
t_batch = time.perf_counter() - t0

replayed = np.asarray(values[a_price])
deltas = np.asarray(derivs[a_price][a_s])

print(f"compiled path ran: {f.last_forward_used_compiled()}")
err = np.max(np.abs(plain - replayed))
print(f"max |plain - replayed| = {err:.2e}"
      f"   (the same arithmetic, not an approximation)")
print("replayed prices within 1e-10 of plain Python:", "yes" if err < 1e-10 else "NO")
print(f"plain Python      {t_plain * 1e3:8.1f} ms   {N} prices, no derivatives")
print(f"batched replay    {t_batch * 1e3:8.1f} ms   {N} prices AND their deltas")
print(f"ratio             {t_plain / t_batch:8.1f}x")
print(f"delta at spot={spots[0]:.2f} -> {deltas[0]:.6f}")
