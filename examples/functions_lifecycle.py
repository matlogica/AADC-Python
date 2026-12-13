"""Functions (a.k.a. Kernel): record once in a recording context, inspect, compile, replay."""
import numpy as np
import aadc

states = [aadc.is_recording()]
print("recording?", states[-1])
with aadc.record_kernel() as kernel:        # a Functions object; recording is open inside
    states.append(aadc.is_recording())
    print("recording?", states[-1])
    x = aadc.idouble(1.0); x_arg = x.mark_as_input()
    y = aadc.idouble(2.0); y_arg = y.mark_as_input()
    u_res = (x * y).mark_as_output()
    v_res = (np.exp(x) + y).mark_as_output()
states.append(aadc.is_recording())
print("recording?", states[-1])
print(type(kernel).__name__, "|", kernel.recording_stats())
print("passive warnings:", kernel.num_passive_warnings())

# The context stops recording even when the calculation raises.
try:
    with aadc.record_kernel() as broken:
        z = aadc.idouble(1.0); z.mark_as_input()
        raise ValueError("model failed")
except ValueError:
    pass
states.append(aadc.is_recording())
print("recording after an exception?", states[-1])

# Optional: JIT-compile the kernel to machine code for the scalar Workspace path
# ('scalar': one lane; compile() with no argument picks the best
# vector target, whose workspaces hold several lanes). It never raises for a
# valid backend name; if the backend is unavailable, replay falls back to the
# interpreter with identical numbers.
info = kernel.compile("scalar")
print("compiled forward kernels:", info["forward_kernels"] > 0)

ws = kernel.create_workspace()
ws.set_val(x_arg, 0.0)
ws.set_val(y_arg, 3.0)
ws.forward()
print("u =", ws.val(u_res), " v =", ws.val(v_res))
print("compiled code ran:", kernel.last_forward_used_compiled())

# u = x*y = 0, v = e^x + y = 1 + 3 at x=0, y=3
ok = (states == [False, True, False, False] and kernel.num_passive_warnings() == 0
      and ws.val(u_res) == 0.0 and ws.val(v_res) == 4.0)
print("recording opens and closes as shown; u and v are right:", "yes" if ok else "NO")
