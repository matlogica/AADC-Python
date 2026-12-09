"""ibool and iif: a condition that is re-evaluated at every replay."""
import aadc

with aadc.record_kernel() as kernel:
    s = aadc.idouble(100.0); s_arg = s.mark_as_input()
    lo, hi = 90.0, 110.0

    inside = (s > lo) & (s < hi)                 # ibool; & | ~ ^ combine ibools
    payoff = aadc.iif(inside, s - lo, aadc.idouble(0.0))
    p_res = payoff.mark_as_output()

print("passive warnings:", kernel.num_passive_warnings())
ws = kernel.create_workspace()
ok = kernel.num_passive_warnings() == 0
for spot in (80.0, 100.0, 120.0):
    ws.set_val(s_arg, spot)
    ws.forward()
    ws.set_diff(p_res, 1.0)
    ws.reverse()
    print(f"spot {spot:5}: payoff {ws.val(p_res):5}  d/dspot {ws.diff(s_arg)}")
    inside_now = lo < spot < hi
    ok = ok and ws.val(p_res) == (spot - lo if inside_now else 0.0) and ws.diff(s_arg) == (1.0 if inside_now else 0.0)
print("payoff and d/dspot follow the replayed spot, not the recorded one:", "yes" if ok else "NO")
