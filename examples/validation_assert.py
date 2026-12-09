"""aadc_assert: a precondition that is re-checked at every replay."""
import numpy as np
import aadc

with aadc.record_kernel() as kernel:
    vol = aadc.idouble(0.2); vol_arg = vol.mark_as_input()
    aadc.aadc_assert(vol > 0.0, "vol must be positive")
    y_res = np.sqrt(vol).mark_as_output()

print("checks on the tape:", kernel.get_error_checks_num())
print("passive warnings:  ", kernel.num_passive_warnings())

ws = kernel.create_workspace()
flags = []
for value in (0.04, -0.01):
    ws.set_val(vol_arg, value)
    ws.forward()
    print(f"vol={value:5}: any error? {ws.is_any_error()}")
    flags.append(ws.is_any_error())
    for file, line, message, failed, context in ws.errors():
        if failed:
            print(f"   line {line}: {message}")

# Outside a recording the same call is an ordinary check that raises.
raised = False
try:
    aadc.aadc_assert(aadc.idouble(-1.0) > 0.0, "vol must be positive")
except Exception as e:
    raised = True
    print("outside recording:", type(e).__name__)

ok = kernel.get_error_checks_num() == 1 and flags == [False, True] and raised
print("check passes at vol>0, fails at vol<0, raises outside recording:", "yes" if ok else "NO")
