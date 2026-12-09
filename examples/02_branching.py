"""The trap, measured: a plain `if` on an active value freezes the branch.

Same payoff, recorded two ways, then replayed at a point on the OTHER side of
the strike from where it was recorded. One of them gives the wrong number.
"""
import warnings

import aadc


def record(use_iif):
    f = aadc.Functions()
    f.start_recording()
    spot = aadc.idouble(100.0)          # recorded BELOW the strike
    a_spot = spot.mark_as_input()
    strike = 105.0

    if use_iif:
        payoff = aadc.iif(spot > strike, spot - strike, aadc.idouble(0.0))
    else:
        if spot > strike:               # forces bool -> freezes the branch
            payoff = spot - strike
        else:
            payoff = aadc.idouble(0.0)

    a_payoff = payoff.mark_as_output()
    f.stop_recording()
    return f, a_spot, a_payoff


def replay(f, a_spot, a_payoff, spot):
    ws = f.create_workspace()
    ws.set_val(a_spot, spot)
    ws.forward()
    ws.reset_diff()
    ws.set_diff(a_payoff, 1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ws.reverse()
    unseeded = any(issubclass(w.category, aadc.UnseededReverseWarning) for w in caught)
    return ws.val(a_payoff), ws.diff(a_spot), unseeded


print(f"{'recorded with':<16} {'warnings':>8}   {'replay @120':>12} {'delta':>7}   truth")
seen = {}
for label, use_iif in (("plain if", False), ("aadc.iif", True)):
    f, a_spot, a_payoff = record(use_iif)
    value, delta, unseeded = replay(f, a_spot, a_payoff, 120.0)
    seen[use_iif] = (f.num_passive_warnings(), value, delta)
    print(f"{label:<16} {f.num_passive_warnings():>8}   {value:>12} {delta:>7}   15.0 / 1.0"
          + ("   (reverse() warned: UnseededReverseWarning)" if unseeded else ""))

print("""
The kernel recorded at spot=100 with a plain `if` took the else-branch, and
that choice is now part of the tape: replaying it at 120 still returns 0. The
delta is 0 too, so a bump-based check on the SAME kernel agrees with it -- the
error is invisible from inside.

num_passive_warnings() is what makes it visible. Zero is the goal. The
UnseededReverseWarning says the same from the other side: the frozen kernel's
output is the constant 0.0, so it does not depend on spot at all and the
reverse pass has nothing to propagate.""")

# The demonstration itself is the check: the plain `if` must be frozen AND flagged, aadc.iif must be right.
ok = seen[False] == (1, 0.0, 0.0) and seen[True] == (0, 15.0, 1.0)
print("\nplain if frozen and flagged (1 warning); aadc.iif gives 15.0 / 1.0:", "yes" if ok else "NO")
