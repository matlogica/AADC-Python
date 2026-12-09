"""The four ways to mark an idouble, and what each one lets you do at replay."""
import aadc

with aadc.record_kernel() as kernel:
    a = aadc.idouble(2.0); a_arg = a.mark_as_input()          # settable, has derivative
    b = aadc.idouble(3.0); b_arg = b.mark_as_diff()           # frozen,   has derivative
    c = aadc.idouble(5.0); c_arg = c.mark_as_input_no_diff()  # settable, no derivative
    d = aadc.idouble(7.0)                                     # constant
    y_res = (a * b * c * d).mark_as_output()

for name, h in [("a", a_arg), ("b", b_arg), ("c", c_arg)]:
    print(f"{name}: is_random={h.is_random()!s:5}  is_diff={h.is_diff()}")

ws = kernel.create_workspace()
ws.set_val(a_arg, 1.0)
ws.set_val(c_arg, 1.0)
refused = False
try:
    ws.set_val(b_arg, 10.0)
except (ValueError, RuntimeError) as e:
    refused = True
    print("set_val(b) refused:", e)
ws.forward()
ws.set_diff(y_res, 1.0)
ws.reverse()
print("y =", ws.val(y_res), "  (a=1, b=3 as recorded, c=1, d=7)")
print("dy/da =", ws.diff(a_arg), "  dy/db =", ws.diff(b_arg),
      "  dy/dc =", ws.diff(c_arg), "(no derivative requested)")
ok = (refused and ws.val(y_res) == 21.0 and ws.diff(a_arg) == 21.0 and ws.diff(b_arg) == 7.0
      and ws.diff(c_arg) == 0.0
      and (a_arg.is_random(), a_arg.is_diff()) == (True, True)
      and (b_arg.is_random(), b_arg.is_diff()) == (False, True)
      and (c_arg.is_random(), c_arg.is_diff()) == (True, False))
print("each marking behaves as described:", "yes" if ok else "NO")
