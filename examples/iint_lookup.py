"""iint: an index that is recomputed at every replay (piecewise-constant lookup)."""
import numpy as np
import aadc

knots = np.array([0.0, 1.0, 2.0, 3.0])
levels = np.array([10.0, 20.0, 30.0, 40.0])

with aadc.record_kernel() as kernel:
    x = aadc.idouble(1.5); x_arg = x.mark_as_input()
    rate = aadc.idouble(2.0); r_arg = rate.mark_as_input()

    i = aadc.lower_bound(knots, x)           # iint: count of knots < x
    level = aadc.get(levels, i - 1)          # element of the containing interval
    y_res = (level * rate).mark_as_output()

print("passive warnings:", kernel.num_passive_warnings())
ws = kernel.create_workspace()
ok = kernel.num_passive_warnings() == 0
for xv in (0.5, 1.5, 2.5):
    ws.set_val(x_arg, xv); ws.set_val(r_arg, 2.0)
    ws.forward()
    ws.set_diff(y_res, 1.0); ws.reverse()
    print(f"x={xv}: y={ws.val(y_res)}  dy/drate={ws.diff(r_arg)}")
    level_now = levels[np.searchsorted(knots, xv) - 1]     # the same lookup in plain NumPy
    ok = ok and ws.val(y_res) == level_now * 2.0 and ws.diff(r_arg) == level_now
print("lookup re-done at every replay (matches NumPy):", "yes" if ok else "NO")
