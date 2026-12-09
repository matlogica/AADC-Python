"""Quick start, step 1 of 3: record the calculation into a kernel."""
import numpy as np
import aadc

with aadc.record_kernel() as kernel:
    # Values here only seed the recording; replay supplies its own.
    x, y, z = aadc.idouble(0.5), aadc.idouble(1.1), aadc.idouble(0.1)

    x_arg, y_arg, z_arg = x.mark_as_input(), y.mark_as_input(), z.mark_as_input()
    f_res = np.exp(x / y + z).mark_as_output()

print("recorded:", kernel.recording_stats())
print("passive warnings:", kernel.num_passive_warnings(), " (0 = nothing was frozen)")
print("handles:", x_arg, y_arg, z_arg, "->", f_res)
ws = kernel.create_workspace()
ws.set_val(x_arg, 0.5); ws.set_val(y_arg, 1.1); ws.set_val(z_arg, 0.1)
ws.forward()
ok = kernel.num_passive_warnings() == 0 and abs(ws.val(f_res) - np.exp(0.5 / 1.1 + 0.1)) < 1e-14
print("kernel replays exp(x/y + z):", "yes" if ok else "NO")
