"""The forward-Jacobian kernel on a 2x2 function: the sparsity pattern before
any replay, then f AND J from ONE forward replay, checked against the closed
form and against reverse mode (one sweep per row)."""
import numpy as np
import aadc


def record(mark):
    """f1 = x*y + sin x, f2 = exp(y) / x.  `mark` marks an input."""
    with aadc.record_kernel() as f:
        x, y = aadc.idouble(1.0), aadc.idouble(2.0)
        xa, ya = mark(x), mark(y)
        r1 = (x * y + aadc.math.sin(x)).mark_as_output()
        r2 = (aadc.math.exp(y) / x).mark_as_output()
    return f, [xa, ya], [r1, r2]


# The kernel is forward-only, so the inputs need no adjoint plane:
# mark_as_input_no_diff() (mark_as_input() is accepted too).
f, (xa, ya), (r1, r2) = record(lambda v: v.mark_as_input_no_diff())

fj = aadc.ForwardJacobian(f, seeds=[xa, ya], outputs=[r1, r2])
print(fj)
print("rows, cols, nnz:", fj.rows, fj.cols, fj.nnz)
print("row_ptr:", fj.row_ptr, " col_idx:", fj.col_idx, "   <- CSR, known before any replay")

x0, y0 = 0.5, -1.0
fv, jac = fj.evaluate({xa: x0, ya: y0})          # ONE forward replay
print("f  :", fv)
print("jac:", jac, "  CSR order: [df1/dx df1/dy df2/dx df2/dy]")

exact_f = np.array([x0 * y0 + np.sin(x0), np.exp(y0) / x0])
exact_J = np.array([y0 + np.cos(x0), x0, -np.exp(y0) / x0**2, np.exp(y0) / x0])
print("f within 1e-15 of the closed form:", "yes" if np.allclose(fv, exact_f, rtol=1e-15, atol=0) else "NO")
print("J within 1e-13 of the closed form:", "yes" if np.allclose(jac, exact_J, rtol=1e-13, atol=0) else "NO")

# Reverse mode as the independent reference: a recording whose inputs carry
# adjoints, one reverse sweep per output row.
g, (ga, gb), (s1, s2) = record(lambda v: v.mark_as_input())
vals, derivs, _ = aadc.evaluate(g, {s1: [ga, gb], s2: [ga, gb]}, {ga: [x0], gb: [y0]}, aadc.ThreadPool(1))
J_rev = np.array([derivs[s1][ga][0], derivs[s1][gb][0], derivs[s2][ga][0], derivs[s2][gb][0]])
f_rev = np.array([vals[s1][0], vals[s2][0]])
print("f bitwise equal to the source forward:", "yes" if np.array_equal(fv, f_rev) else "NO")
print("J within 1e-12 of reverse mode:", "yes" if np.allclose(jac, J_rev, rtol=1e-12, atol=0) else "NO")

# m points at once: [m] columns in, f[m, rows] and jac[m, nnz] out.
xs, ys = np.linspace(0.3, 1.5, 5), np.linspace(-1.0, 1.0, 5)
fv_m, jac_m = fj.evaluate({xa: xs, ya: ys})
print("5 points:", fv_m.shape, jac_m.shape,
      " df1/dx == y + cos x at every point:", "yes" if np.allclose(jac_m[:, 0], ys + np.cos(xs), rtol=1e-14, atol=0) else "NO")
