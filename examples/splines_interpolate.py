"""aadc.scipy.interpolate: SciPy's CubicSpline and interp1d on active values.

A cubic spline through curve nodes (here zero rates), queried at a point. With the node values and the query point
as inputs, one reverse pass gives d(value)/d(every node) and d(value)/d(query). At replay the query can move to
another interval: the interval search is recorded, not frozen at the recorded one.

The reference is scipy.interpolate itself: the same spline with one node or the query bumped (central finite
differences).
"""
import numpy as np
from scipy.interpolate import CubicSpline as ScipyCubicSpline
from scipy.interpolate import interp1d as scipy_interp1d

import aadc
from aadc.scipy.interpolate import CubicSpline, interp1d

np.set_printoptions(precision=6, suppress=True, linewidth=150)

tenors = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 30.0])          # years
rates0 = np.array([0.031, 0.030, 0.029, 0.030, 0.032, 0.034])  # zero rates at the nodes


def yes(ok):
    return "yes" if ok else "NO"


def record(kind):
    with aadc.record_kernel() as kernel:
        rates = aadc.array(rates0)
        rate_args = list(rates.mark_as_input())
        q = aadc.idouble(3.0)                                    # recorded in the interval (2, 5)
        q_arg = q.mark_as_input()
        if kind == "cubic":
            curve = CubicSpline(tenors, rates, bc_type="natural")
        else:
            curve = interp1d(tenors, rates, kind="linear")
        out_res = curve(q).mark_as_output()
    return kernel, rate_args, q_arg, out_res


def scipy_curve(kind, rates):
    if kind == "cubic":
        return ScipyCubicSpline(tenors, rates, bc_type="natural")
    return scipy_interp1d(tenors, rates, kind="linear")


ok_all = True
for kind in ("cubic", "linear"):
    kernel, rate_args, q_arg, out_res = record(kind)
    print(f"{kind}: passive warnings {kernel.num_passive_warnings()}")
    ok = kernel.num_passive_warnings() == 0
    h = 1e-6
    for query in (3.0, 7.5, 0.8):                                # 7.5 and 0.8 are in other intervals
        inputs = {a: [r] for a, r in zip(rate_args, rates0)}
        inputs[q_arg] = [query]
        values, derivs, _ = aadc.evaluate(kernel, {out_res: rate_args + [q_arg]}, inputs)
        value = values[out_res][0]
        d_nodes = np.array([derivs[out_res][a][0] for a in rate_args])
        d_query = derivs[out_res][q_arg][0]

        ref = float(scipy_curve(kind, rates0)(query))
        fd_nodes = np.array([(float(scipy_curve(kind, rates0 + h * e)(query))
                              - float(scipy_curve(kind, rates0 - h * e)(query))) / (2 * h) for e in np.eye(len(rates0))])
        fd_query = (float(scipy_curve(kind, rates0)(query + h)) - float(scipy_curve(kind, rates0)(query - h))) / (2 * h)
        print(f"   t = {query:4}: value {value:.10f} (scipy {ref:.10f})   d/d(nodes) {np.round(d_nodes, 6)}"
              f"   d/dt {d_query:.8f} (FD {fd_query:.8f})")
        ok = (ok and abs(value - ref) < 1e-14 and np.allclose(d_nodes, fd_nodes, rtol=0, atol=1e-8)
              and abs(d_query - fd_query) < 1e-7)
    print(f"   {kind}: values match scipy, node and query derivatives match finite differences:", yes(ok))
    ok_all = ok_all and ok

print("every interpolant checked:", yes(ok_all))
