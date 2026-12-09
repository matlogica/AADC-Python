"""Workspace: values in, values out, and one seeded reverse pass per output."""
import numpy as np
import aadc

with aadc.record_kernel() as kernel:
    x = aadc.idouble(1.0); x_arg = x.mark_as_input()
    y = aadc.idouble(2.0); y_arg = y.mark_as_input()
    u_res = (x * y).mark_as_output()           # u = x*y
    v_res = (np.exp(x) + y).mark_as_output()   # v = e^x + y

ws = kernel.create_workspace()
ws.set_val(x_arg, 0.0)
ws.set_val(y_arg, 3.0)
ws.forward()                                   # one forward serves every output

ws.set_diff(u_res, 1.0); ws.reverse()
print("du/dx =", ws.diff(x_arg), "  du/dy =", ws.diff(y_arg))
got = [ws.diff(x_arg), ws.diff(y_arg)]

ws.set_diff(v_res, 1.0); ws.reverse()          # a fresh seed replaces the old one
print("dv/dx =", ws.diff(x_arg), "  dv/dy =", ws.diff(y_arg))
got += [ws.diff(x_arg), ws.diff(y_arg)]

# Seeding several outputs at once gives the weighted sum of their gradients.
ws.set_diff(u_res, 1.0); ws.set_diff(v_res, 2.0); ws.reverse()
print("d(u + 2v)/dx =", ws.diff(x_arg), "  d(u + 2v)/dy =", ws.diff(y_arg))
got += [ws.diff(x_arg), ws.diff(y_arg)]

# Workspaces are independent: two of them hold two scenarios side by side.
ws2 = kernel.create_workspace()
ws2.set_val(x_arg, 1.0); ws2.set_val(y_arg, 1.0); ws2.forward()
print("ws.u =", ws.val(u_res), "  ws2.u =", ws2.val(u_res))

# at x=0, y=3: du = (y, x) = (3, 0); dv = (e^x, 1) = (1, 1); d(u+2v) = (5, 2)
ok = got == [3.0, 0.0, 1.0, 1.0, 5.0, 2.0] and ws.val(u_res) == 0.0 and ws2.val(u_res) == 1.0
print("every derivative matches the hand calculation:", "yes" if ok else "NO")
