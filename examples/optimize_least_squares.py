"""aadc.optimize.least_squares: a fit that is re-solved at every replay, with the derivatives of the fitted
parameters with respect to the data.

`aadc.optimize.least_squares` has the signature of `scipy.optimize.least_squares(..., method='lm')`. Under a
recording it records the residual function once, as a Levenberg-Marquardt solver. At replay the solver runs again
on the new data, and the reverse pass gives d(fitted parameters)/d(data) by the implicit function theorem. The
iterations are never unrolled onto the tape.

The model is y = a * exp(-b * x) + c. The reference for every derivative is scipy itself: re-fit with one data
point bumped up and down (central finite differences).
"""
import numpy as np
from scipy.optimize import least_squares as scipy_least_squares

import aadc
import aadc.optimize


def model(p, x):
    return p[0] * np.exp(-p[1] * x) + p[2]


def record_fit(x_data, y_data, x0=(1.0, 1.0, 0.0)):
    """Record a fit of `model` to y_data; the data points are the kernel's inputs."""
    with aadc.record_kernel() as kernel:
        # One idouble per data point, taken out BEFORE the solve; the residual function reads these elements.
        # In aadc 2.37.1 and 2.37.2 an element of an active aadc.array indexed INSIDE the residual function is
        # recorded as a constant: the replay would not re-fit, its derivative would be 0, and no warning is given.
        ys = [aadc.idouble(v) for v in y_data]
        y_args = [y.mark_as_input() for y in ys]
        fit = aadc.optimize.least_squares(
            lambda p: [model(p, x_data[i]) - ys[i] for i in range(len(ys))], list(x0))
        p_res = [v.mark_as_output() for v in fit.x]
    return kernel, y_args, p_res


def replay(kernel, y_args, p_res, y_data):
    """Fitted parameters and their gradient with respect to every data point, from one call."""
    values, derivs, _ = aadc.evaluate(kernel, {p: y_args for p in p_res},
                                      {a: [y] for a, y in zip(y_args, y_data)})
    params = np.array([values[p][0] for p in p_res])
    jac = np.array([[derivs[p][a][0] for a in y_args] for p in p_res])
    return params, jac


TIGHT = dict(method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15)


def scipy_fit(x_data, y_data, x0=(1.0, 1.0, 0.0)):
    return scipy_least_squares(lambda p: model(p, x_data) - y_data, list(x0), **TIGHT).x


def scipy_fd(x_data, y_data, p0, h=1e-6):
    jac = np.zeros((len(p0), len(y_data)))
    for j in range(len(y_data)):
        up, dn = y_data.copy(), y_data.copy()
        up[j] += h
        dn[j] -= h
        jac[:, j] = (scipy_fit(x_data, up, p0) - scipy_fit(x_data, dn, p0)) / (2 * h)
    return jac


def yes(ok):
    return "yes" if ok else "NO"


# 1. A calibration: three parameters, three quotes. The fit is exact (zero residual).
x3 = np.array([0.0, 2.0, 6.0])
y3 = np.array([6.0, 2.9, 1.2])
kernel, y_args, p_res = record_fit(x3, y3)
print("passive warnings:", kernel.num_passive_warnings())

params, jac = replay(kernel, y_args, p_res, y3)
ref = scipy_fit(x3, y3)
fd = scipy_fd(x3, y3, ref)
print("1. calibration to 3 quotes")
print("   aadc  a, b, c =", np.round(params, 10))
print("   scipy a, b, c =", np.round(ref, 10))
print("   d(a, b, c)/d(quote j), aadc:\n", np.round(jac, 8))
print("   max |aadc - scipy finite differences| =", f"{np.abs(jac - fd).max():.1e}")
print("   parameters match scipy (1e-10):", yes(np.allclose(params, ref, rtol=0, atol=1e-10)))
print("   derivatives match finite differences (1e-7):", yes(np.allclose(jac, fd, rtol=0, atol=1e-7)))

# The same kernel at new quotes: the solver runs again, it does not return the recorded answer.
y3_new = y3 * np.array([1.05, 0.97, 1.10])
params_new, _ = replay(kernel, y_args, p_res, y3_new)
print("   replay at new quotes, aadc :", np.round(params_new, 10))
print("   scipy fit of the new quotes:", np.round(scipy_fit(x3, y3_new), 10))
print("   replay re-solves (matches scipy, 1e-9):",
      yes(np.allclose(params_new, scipy_fit(x3, y3_new), rtol=0, atol=1e-9)))

# 2. A regression: ten noisy points, three parameters. The fit leaves a residual, and then the derivatives are
# approximate. aadc differentiates "residual = 0" (the Gauss-Newton form), which is exact at a zero-residual
# solution, as in part 1, and off by an amount that grows with the residual otherwise.
rng = np.random.default_rng(42)
x10 = np.linspace(0.0, 10.0, 10)
y10 = model([5.0, 0.5, 1.0], x10) + rng.normal(0.0, 0.2, 10)
kernel, y_args, p_res = record_fit(x10, y10)
params, jac = replay(kernel, y_args, p_res, y10)
ref = scipy_fit(x10, y10)
fd = scipy_fd(x10, y10, ref)
err = np.abs(jac - fd).max() / np.abs(fd).max()
print("\n2. regression on 10 noisy points")
print("   aadc  a, b, c =", np.round(params, 8), "  scipy", np.round(ref, 8))
print("   da/dy, aadc  :", np.round(jac[0], 4))
print("   da/dy, scipy :", np.round(fd[0], 4))
print(f"   largest derivative difference, relative to the largest derivative: {err:.1e}")
# At its default tolerances the aadc solver stops within about 1e-6 (relative) of SciPy's tightly converged fit;
# here it is closer, but 1e-6 is what to expect in general.
print("   parameters match scipy (1e-6 relative):", yes(np.allclose(params, ref, rtol=1e-6, atol=0)))
print("   derivatives within 1% here (approximate when a residual is left):", yes(err < 1e-2))
