# Forward Jacobian, step by step

`aadc.ForwardJacobian` builds a second kernel from a finished recording. One forward replay of that kernel returns
$f$ **and** the exact sparse Jacobian in CSR form. It needs no reverse sweep, no bumping and no colouring, and the
sparsity pattern is known before any replay.

| | notebook |
|---|---|
| 1 | `fj_01_first_kernel_learn.ipynb`: a 2×2 function: pattern, one replay, closed form, reverse mode, batch |
| 2 | `fj_02_handles_and_parameters_learn.ipynb`: seeds vs parameters, source vs kernel handles, CSR → SciPy, every error shown |
| 3 | `fj_03_branches_learn.ipynb`: `iif` / `max` / `abs` choose at replay; the builtin-`min` trap |
| 4 | `fj_04_sparsity_and_cost_learn.ipynb`: an arrow-head Jacobian, n = 200 / 800: kernel vs finite differences vs reverse mode, measured |
| 5 | `fj_05_newton_ode_learn.ipynb`: an implicit-Euler Newton step on a stiff ODE (right-hand side in `_cvs_rhs.py`) |

Every notebook opens with a version check. It prints the `aadc` version and fails with a clear message if
`ForwardJacobian` is missing. The stored outputs come from a headless run on aadc 2.37.1 from PyPI.

```sh
pip install "aadc>=2.37.1,<3" scipy jupyterlab
jupyter lab fj_01_first_kernel_learn.ipynb
```

Headless, from the repository root: `./run_notebooks.sh`.
