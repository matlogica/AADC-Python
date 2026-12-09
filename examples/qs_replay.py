"""Quick start, step 2 of 3: replay at new inputs — values, then derivatives."""
import numpy as np
import aadc

with aadc.record_kernel() as kernel:
    x, y, z = aadc.idouble(0.5), aadc.idouble(1.1), aadc.idouble(0.1)
    x_arg, y_arg, z_arg = x.mark_as_input(), y.mark_as_input(), z.mark_as_input()
    f_res = np.exp(x / y + z).mark_as_output()

ws = kernel.create_workspace()
for xv, zv in [(1.0, 0.1), (2.0, 0.2), (3.0, 0.3), (4.0, 0.4)]:
    ws.set_val(x_arg, xv)
    ws.set_val(y_arg, 2.0)
    ws.set_val(z_arg, zv)
    ws.forward()                 # values

    ws.set_diff(f_res, 1.0)      # adjoint seed: we want df/d(inputs)
    ws.reverse()                 # every derivative, in one pass

    print(f"f({xv}, 2.0, {zv}) = {ws.val(f_res):.6f}   "
          f"df/dx = {ws.diff(x_arg):.6f}   "
          f"df/dy = {ws.diff(y_arg):.6f}   "
          f"df/dz = {ws.diff(z_arg):.6f}")

# Closed form at the last point: df/dx = f/y, df/dy = -f*x/y^2, df/dz = f.
fv = np.exp(4.0 / 2.0 + 0.4)
print(f"closed form at (4, 2, 0.4): f = {fv:.6f}   df/dx = {fv / 2:.6f}   "
      f"df/dy = {-fv * 4 / 4:.6f}   df/dz = {fv:.6f}")
got = [ws.val(f_res), ws.diff(x_arg), ws.diff(y_arg), ws.diff(z_arg)]
print("replay matches the closed form (1e-12):",
      "yes" if np.allclose(got, [fv, fv / 2, -fv, fv], rtol=1e-12, atol=0) else "NO")
