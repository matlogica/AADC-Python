"""The whole library in fifteen lines: record once, replay with derivatives."""
import aadc

f = aadc.Functions()
f.start_recording()
x = aadc.idouble(2.0)
ax = x.mark_as_input()
y = x * x + 3.0
ay = y.mark_as_output()
f.stop_recording()

ws = f.create_workspace()

ok = True
for value in (5.0, 6.0, 7.0):
    ws.set_val(ax, value)
    ws.forward()
    ws.reset_diff()
    ws.set_diff(ay, 1.0)
    ws.reverse()
    print(f"x = {value:>4}   y = {ws.val(ay):>6}   dy/dx = {ws.diff(ax):>5}")
    ok = ok and ws.val(ay) == value * value + 3.0 and ws.diff(ax) == 2.0 * value
print("y = x*x + 3 and dy/dx = 2x at every x:", "yes" if ok else "NO")
