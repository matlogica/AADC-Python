"""aadc.evaluate: many scenarios, values and derivatives, in one call."""
import numpy as np
import aadc

with aadc.record_kernel() as kernel:
    s = aadc.idouble(100.0); s_arg = s.mark_as_input()
    v = aadc.idouble(0.2);   v_arg = v.mark_as_input()
    k = 100.0
    price = aadc.iif(s > k, (s - k) * v, aadc.idouble(0.0))
    p_res = price.mark_as_output()

n = 10
rng = np.random.default_rng(1)
inputs = {s_arg: rng.uniform(80.0, 120.0, n), v_arg: 0.2}
request = {p_res: [s_arg, v_arg]}                 # output -> derivatives wanted

values, derivs, errors = aadc.evaluate(kernel, request, inputs)

print(" spot     price   d/dspot   d/dvol")
for i in range(n):
    print(f"{inputs[s_arg][i]:6.2f} {values[p_res][i]:8.4f} "
          f"{derivs[p_res][s_arg][i] + 0.0:8.4f} {derivs[p_res][v_arg][i] + 0.0:8.4f}")

# The same call, spread over worker threads.
values4, derivs4, _ = aadc.evaluate(kernel, request, inputs, aadc.ThreadPool(4))
print("4 threads, identical:", "yes" if np.array_equal(values4[p_res], values[p_res]) else "NO")

# Independent reference, in NumPy: price = max(s - k, 0) * v, d/dspot = v above the strike, d/dvol = s - k above it.
spot = inputs[s_arg]
itm = spot > k
ok = (np.allclose(values[p_res], np.where(itm, (spot - k) * 0.2, 0.0), rtol=1e-12, atol=1e-14)
      and np.allclose(derivs[p_res][s_arg], np.where(itm, 0.2, 0.0), rtol=1e-12, atol=1e-14)
      and np.allclose(derivs[p_res][v_arg], np.where(itm, spot - k, 0.0), rtol=1e-12, atol=1e-14))
print("every price and both derivatives match the closed form (1e-12):", "yes" if ok else "NO")
