"""Quick start, step 3 of 3: every scenario in one call, on compiled code."""
import numpy as np
import aadc

with aadc.record_kernel() as kernel:
    x, y, z = aadc.idouble(0.5), aadc.idouble(1.1), aadc.idouble(0.1)
    x_arg, y_arg, z_arg = x.mark_as_input(), y.mark_as_input(), z.mark_as_input()
    f_res = np.exp(x / y + z).mark_as_output()

# Compile once, before the first replay. 'auto' picks the processor's vector
# JIT, which runs several scenarios per instruction; 'target' names it.
# Optional: without it the replay is interpreted and gives the same numbers,
# more slowly.
info = kernel.compile("auto")
print("compiled:", info["forward_kernels"], "forward and",
      info["reverse_kernels"], "reverse kernel(s) on target", repr(info["target"]))

# One array per input: a row per scenario. A scalar is broadcast to every row.
inputs = {
    x_arg: np.array([1.0, 2.0, 3.0, 4.0]),
    y_arg: 2.0,
    z_arg: np.array([0.1, 0.2, 0.3, 0.4]),
}
request = {f_res: [x_arg, y_arg, z_arg]}      # outputs -> derivatives wanted

values, derivs, errors = aadc.evaluate(kernel, request, inputs)

print("f     =", values[f_res])
print("df/dx =", derivs[f_res][x_arg])
print("df/dy =", derivs[f_res][y_arg])
print("df/dz =", derivs[f_res][z_arg])
print("compiled code ran:", kernel.last_forward_used_compiled(),
      "| reverse:", kernel.last_reverse_used_compiled())

# The same values and derivatives by hand: f = exp(x/y + z)
x, y, z = inputs[x_arg], 2.0, inputs[z_arg]
f = np.exp(x / y + z)
ok = (np.allclose(values[f_res], f, rtol=1e-12) and np.allclose(derivs[f_res][x_arg], f / y, rtol=1e-12)
      and np.allclose(derivs[f_res][y_arg], -f * x / y**2, rtol=1e-12)
      and np.allclose(derivs[f_res][z_arg], f, rtol=1e-12))
print("values and derivatives match the closed form (1e-12):", "yes" if ok else "NO")
