"""NumPy that differentiates: a whole gradient from one reverse pass."""
import numpy as np
import aadc

weights0 = np.array([0.25, 0.25, 0.30, 0.20])
prices0 = np.array([101.5, 98.2, 55.0, 220.0])

f = aadc.Functions()
f.start_recording()

w = aadc.array(weights0)
p = aadc.array(prices0)
aw = w.mark_as_input()
ap = p.mark_as_input()

value = np.sum(w * p)                 # ordinary NumPy, active operands
concentration = np.sum(w * w)         # a second output off the same inputs
a_value = value.mark_as_output()
a_conc = concentration.mark_as_output()
f.stop_recording()

ws = f.create_workspace()
for h, v in zip(aw, weights0):
    ws.set_val(h, v)
for h, v in zip(ap, prices0):
    ws.set_val(h, v)
ws.forward()

print(f"portfolio value = {ws.val(a_value):.4f}")
print(f"concentration   = {ws.val(a_conc):.4f}")

# ONE reverse pass gives d(value)/d(every weight) and d(value)/d(every price).
ws.set_diff(a_value, 1.0)
ws.reverse()
d_value_dw = [ws.diff(h) for h in aw]
d_value_dp = [ws.diff(h) for h in ap]
print("d(value)/d(w) =", [round(g, 4) for g in d_value_dw], " (== prices)")
print("d(value)/d(p) =", [round(g, 4) for g in d_value_dp], " (== weights)")

# A different output gets its own seed and its own reverse pass.
# Concentration does not depend on the prices.
ws.set_diff(a_conc, 1.0)
ws.reverse()
print("d(conc)/d(w)  =", [round(ws.diff(h), 4) for h in aw], " (== 2w)")
print("d(conc)/d(p)  =", [round(ws.diff(h), 4) for h in ap], " (== 0)")
ok = (abs(ws.val(a_value) - weights0 @ prices0) < 1e-12 and abs(ws.val(a_conc) - weights0 @ weights0) < 1e-15
      and np.allclose([ws.diff(h) for h in aw], 2 * weights0, rtol=0, atol=1e-15)
      and all(ws.diff(h) == 0.0 for h in ap)
      and np.allclose(d_value_dw, prices0, rtol=0, atol=1e-12)
      and np.allclose(d_value_dp, weights0, rtol=0, atol=1e-15))
print("values and both gradients match the closed form:", "yes" if ok else "NO")

print(f"""
Cost of the gradient: ONE reverse pass, whatever the number of inputs. Bumping
would need {len(weights0) + len(prices0)} extra forward passes for the same
answer, and would be approximate.""")
