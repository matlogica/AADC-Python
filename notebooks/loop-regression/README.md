# Regression inside a loop block

`loop_regression_learn.ipynb` shows the map/reduce pattern of `aadc.loop_reduce` on a problem where the reduction is
the whole point: **linear regression**. Ordinary least squares needs only sample averages (the normal equations
`beta = mean(phi phi^T)^-1 · mean(phi y)`). So the loop body maps one sample to its contributions,
`loop_reduce(..., reduce="mean")` averages them with the body recorded **once**, and a small k×k solve after the loop
gives `beta`. Adjoints flow back through the solve and the mean into everything the samples depend on.

The example is the regression step of Longstaff–Schwartz: two lognormal steps per path, a regression of
`y = max(S2 − K, 0)` on `phi(S1) = [1, x, x²]` (`x = S1/100`), then the continuation value `C = phi(S0)·beta`.

What the notebook checks (recorded at S0 = 100, σ = 0.20; replayed at S0 = 105, σ = 0.25; N = 20,000):

1. forward: `beta` and `C` against `numpy.linalg.lstsq`;
2. adjoints d/dS0 and d/dσ against the same maths recorded unrolled;
3. adjoints against central finite differences.

The stored outputs come from a headless run on aadc 2.37.1 from PyPI.

```sh
pip install "aadc>=2.37.1,<3" jupyterlab
jupyter lab loop_regression_learn.ipynb
```
