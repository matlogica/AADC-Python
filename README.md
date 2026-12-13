# AADC-Python

Examples and notebooks for `aadc`, the Python package of AADC 2.x.

You write a calculation in ordinary Python and NumPy and run it once with AADC's active types. AADC records it into a
**kernel**: a recorded program that AADC compiles to machine code and replays at new inputs. Each replay returns the
values and, from one reverse pass, the exact derivatives of an output with respect to every input. A kernel replays
several scenarios at a time on the CPU's vector units, and across threads. A loop block records the body of a Monte
Carlo loop once and can replay it on an NVIDIA, AMD or Apple GPU. Solvers, splines and the AADC-enabled QuantLib work
inside a recording too.

Every example checks its own results, for instance against a closed form, SciPy, QuantLib or finite differences, and
prints `yes` for each check that passes. The [AADC documentation](https://matlogica.com/docs/2.41.0/python/index.html)
explains each topic; the examples follow the order of its Python book.

## Install

```sh
pip install -U aadc
pip install -U aadc aadc-quantlib "QuantLib==1.38"   # optional: the AADC-enabled QuantLib
```

The examples need `aadc` 2.41.0 or later (`requirements.txt` asks for 2.41.0), and the QuantLib GPU notebook 2.39.1 or
later. Wheels exist for CPython 3.10–3.14 on Linux (x86-64, AArch64), macOS (Apple silicon) and Windows (x86-64),
with NumPy 2. Install and upgrade `aadc` and `aadc-quantlib` together; the QuantLib
examples compare against the standard `QuantLib` 1.38. Without a licence file `aadc` runs as the Community Edition:
free for non-commercial and academic use, with an internal commercial evaluation for 60 days from first use. It prints
one line saying so at the first recording ([Installation](https://matlogica.com/docs/2.41.0/python/install.html),
[Licensing](https://matlogica.com/docs/2.41.0/python/licensing.html)). `aadc` 2.x has a different API from 1.x.

## A first example

[`examples/01_first_derivative.py`](examples/01_first_derivative.py) records `y = x*x + 3` once, then replays it at
three new inputs:

```python
import aadc

f = aadc.Functions()
f.start_recording()
x = aadc.idouble(2.0)
ax = x.mark_as_input()
y = x * x + 3.0
ay = y.mark_as_output()
f.stop_recording()

ws = f.create_workspace()
for value in (5.0, 6.0, 7.0):
    ws.set_val(ax, value)
    ws.forward()
    ws.set_diff(ay, 1.0)
    ws.reverse()
    print(f"x = {value:>4}   y = {ws.val(ay):>6}   dy/dx = {ws.diff(ax):>5}")
```

```
[aadc] Community Edition -- free for non-commercial and academic use; internal commercial evaluation permitted through <date> (60 days from first use). For a commercial licence or advanced features contact info@matlogica.com
x =  5.0   y =   28.0   dy/dx =  10.0
x =  6.0   y =   39.0   dy/dx =  12.0
x =  7.0   y =   52.0   dy/dx =  14.0
```

The first line is the Community Edition notice, with the date your evaluation period ends.

The quick start takes the same steps on a NumPy expression and ends with four scenarios in one call on compiled code
(`examples/qs_record.py`, `examples/qs_replay.py`, `examples/qs_batch.py`):

```
compiled: 1 forward and 1 reverse kernel(s) on target 'x86_64-avx2-f64-jit'
f     = [ 1.8221188   3.32011692  6.04964746 11.02317638]
df/dx = [0.9110594  1.66005846 3.02482373 5.51158819]
df/dy = [ -0.4555297   -1.66005846  -4.5372356  -11.02317638]
df/dz = [ 1.8221188   3.32011692  6.04964746 11.02317638]
```

[Quick Start](https://matlogica.com/docs/2.41.0/python/quickstart.html) walks through the same steps.

## The examples

| example | what it shows | chapter |
|---|---|---|
| `examples/licence_status.py` | what `aadc.license_status()` reports | [Licensing](https://matlogica.com/docs/2.41.0/python/licensing.html) |
| `examples/idouble_marking.py` | the four ways to mark an `idouble`, and what each lets you set or differentiate at replay | [idouble](https://matlogica.com/docs/2.41.0/python/idouble.html) |
| `examples/ibool_iif.py`, `examples/iint_lookup.py` | conditions (`aadc.iif`) and indices (`iint`) decided again at every replay | [ibool](https://matlogica.com/docs/2.41.0/python/ibool.html), [iint](https://matlogica.com/docs/2.41.0/python/iint.html) |
| `examples/03_arrays.py` | NumPy on active arrays: a whole gradient from one reverse pass | [Active arrays and NumPy](https://matlogica.com/docs/2.41.0/python/arrays.html) |
| `examples/02_branching.py` | a plain `if` freezes the branch taken while recording; `aadc.iif` decides at every replay | [Branches](https://matlogica.com/docs/2.41.0/python/branches.html) |
| `examples/functions_lifecycle.py` | record, inspect, compile and replay a kernel | [Functions](https://matlogica.com/docs/2.41.0/python/functions.html) |
| `examples/workspace_seeds.py` | values in, values out, and one seeded reverse pass per output | [Workspace](https://matlogica.com/docs/2.41.0/python/workspace.html) |
| `examples/evaluate_batch.py` | `aadc.evaluate`: values and derivatives for many scenarios in one call | [Batched evaluation](https://matlogica.com/docs/2.41.0/python/evaluate.html) |
| `examples/04_batch_and_compile.py` | 20,000 option prices and their deltas from one batched replay on compiled code, timed against plain Python | [Batched evaluation](https://matlogica.com/docs/2.41.0/python/evaluate.html) |
| `examples/validation_assert.py` | `aadc.aadc_assert`: a check recorded with the calculation and evaluated at every replay | [Validation](https://matlogica.com/docs/2.41.0/python/validation.html) |
| `examples/tutorial_black_scholes.py` | Black–Scholes price and Greeks, against finite differences | [Tutorial: Black-Scholes](https://matlogica.com/docs/2.41.0/python/tutorial-black-scholes.html) |
| `examples/root_scalar_implied_vol.py` | `aadc.root_scalar`: an implied volatility solved again at every replay, with its derivatives | [Solvers](https://matlogica.com/docs/2.41.0/python/solvers.html) |
| `examples/optimize_least_squares.py` | `aadc.optimize.least_squares`: a fit solved again at every replay, with d(parameters)/d(data), against SciPy | [Solvers](https://matlogica.com/docs/2.41.0/python/solvers.html) |
| `examples/solver_lane_failure.py` | a solver that cannot solve one scenario: that scenario reads NaN, the others are exact | [Solvers](https://matlogica.com/docs/2.41.0/python/solvers.html) |
| `examples/fj_2x2.py` | `aadc.ForwardJacobian`: f and its sparse Jacobian from one forward replay | [Forward Jacobian](https://matlogica.com/docs/2.41.0/python/forward-jacobian.html) |
| `examples/loop_map_samples.py` | `aadc.loop_map`: a loop body recorded once and replayed for every sample | [Loop blocks](https://matlogica.com/docs/2.41.0/python/loop-blocks.html) |
| `examples/loop_calibrated_mc.py` | a calibration feeding a Monte Carlo loop, with derivatives through both | [Loop blocks](https://matlogica.com/docs/2.41.0/python/loop-blocks.html) |
| `examples/loop_engines.py` | the loop engines of `compile(loop_engines=...)`, GPU engines included, against the CPU loop | [Loop blocks](https://matlogica.com/docs/2.41.0/python/loop-blocks.html) |
| `examples/splines_interpolate.py` | `aadc.scipy.interpolate.CubicSpline` and `interp1d`: derivatives to every node and to the query point | [Interpolation](https://matlogica.com/docs/2.41.0/python/interpolation.html) |
| `examples/05_tracing.py` | source tracing: the file, line and function behind each recorded operation | [Source tracing](https://matlogica.com/docs/2.41.0/common/tracing.html) |
| `examples/compile_backends.py` | every compiled backend gives the numbers of the uncompiled kernel | [Compilation Backends](https://matlogica.com/docs/2.41.0/python/compilation.html) |
| `examples/threads_kernel.py` | one kernel replayed from several threads, one workspace per thread | [Multi-threading](https://matlogica.com/docs/2.41.0/python/multithreading.html) |
| `examples/quantlib/ois_swap_risk.py` | an OIS swap portfolio: every curve delta from one reverse pass, then 10,000 curve scenarios (portfolio in `examples/quantlib/_portfolio.py`) | [QuantLib](https://matlogica.com/docs/2.41.0/python/quantlib.html) |

### Solvers

`aadc.root_scalar` and `aadc.optimize.least_squares` are recorded once and solve again at every replay. The reverse
pass gives the derivatives of the solution by the implicit function theorem. From `root_scalar_implied_vol.py`:

```
spot 100.0  price  10.0:  implied vol 0.2277230316  (re-priced 10.0000000000)   d vol/d price 0.02558132 vs 1/vega 0.02558132   d vol/d spot -0.01483511 vs -delta/vega -0.01483511
spot 105.0  price  12.0:  implied vol 0.1987422269  (re-priced 12.0000000000)   d vol/d price 0.02636317 vs 1/vega 0.02636317   d vol/d spot -0.01771659 vs -delta/vega -0.01771659
```

### Forward Jacobian

`aadc.ForwardJacobian` turns a recording into a kernel that returns f and its exact sparse Jacobian from one forward
replay. The notebooks in [`notebooks/forward-jacobian/`](notebooks/forward-jacobian/) build it up in five steps:

| notebook | what it shows |
|---|---|
| `fj_01_first_kernel_learn.ipynb` | a 2×2 function: the sparsity pattern, one replay, the closed form |
| `fj_02_handles_and_parameters_learn.ipynb` | seeds and parameters; the Jacobian as a SciPy CSR matrix |
| `fj_03_branches_learn.ipynb` | `iif`, `max` and `abs` choose at replay |
| `fj_04_sparsity_and_cost_learn.ipynb` | an arrow-head Jacobian at n = 200 and 800, timed against finite differences and reverse mode |
| `fj_05_newton_ode_learn.ipynb` | an implicit-Euler Newton step on a stiff ODE (right-hand side in `_cvs_rhs.py`) |

### Loop blocks

`aadc.loop_reduce` and `aadc.loop_map` record the body of a loop once and replay it for every sample, forward and
reverse, so the recording does not grow with the number of paths. A `loop_reduce` body can then run on a GPU with
`kernel.compile(loop_engines=...)`: `sass` and `ptx` on NVIDIA, `amdgpu` on AMD, `metal` on Apple. The engines are in
the wheel. Without a matching GPU the loop stays on the CPU, and `compile()` says why.

[`notebooks/loop-regression/loop_regression_learn.ipynb`](notebooks/loop-regression/loop_regression_learn.ipynb) does
a least-squares regression inside `loop_reduce`, the regression step of Longstaff–Schwartz, with derivatives through
the solve. [Using a GPU](https://matlogica.com/docs/2.41.0/python/loop-blocks.html#gpu-setup) in the Loop blocks
chapter shows the setup.

### Interpolation

`aadc.scipy.interpolate` has SciPy's `CubicSpline` and `interp1d` for active values. The values match SciPy, and the
derivatives to every node and to the query point match finite differences.

### QuantLib

The AADC-enabled QuantLib, `aadc-quantlib`, is QuantLib 1.38 with its sources adapted to AADC's active number type.
You call QuantLib's own Python API. `examples/quantlib/ois_swap_risk.py` prices a swap portfolio, gets all 13 curve
deltas from one reverse pass, and replays the recorded QuantLib code on 10,000 curve scenarios. One run printed:

```
portfolio NPV: aadc -38,216.6955   plain QuantLib -38,216.6955
every delta matches plain-QuantLib bumps (1e-6 of the total absolute delta): yes
10,000 scenarios, value + 13 sensitivities each, 1 thread: 9 ms (0.9 us per scenario)
```

[`notebooks/ql-irs-gpu/aadc_ql_irs_gpu.ipynb`](notebooks/ql-irs-gpu/aadc_ql_irs_gpu.ipynb) records QuantLib inside a
`loop_reduce` over Hull–White paths and replays it on the GPU. For 300 swaps on 49,152 paths × 21 dates, one valuation
of the exposure profile plus 18 adjoint Greeks took 3.39 ms on an NVIDIA RTX PRO 5000 Blackwell (`sass-fast`) and
10.7 ms on an Apple M5 Max GPU (`metal`), in single precision, in single runs on machines that also run other
work. The same kernel on the CPU's thread pool (`aadc.set_thread_pool_size`) took 29.0 ms on the AMD EPYC 7643 in
single precision (`jit-f32` on 32 threads: the NVIDIA GPU is 8.55× faster, like for like) and 52.2 ms on all 18 cores
of the Apple M5 Max in double precision (the GPU is 4.89× faster); on one CPU thread it took 723 ms and 563 ms in
double precision. The GPU results agree with the double-precision CPU results within 0.0001 Monte Carlo standard errors.
**See the executed notebooks with GPU results:**
[NVIDIA RTX PRO 5000](notebooks/ql-irs-gpu/results/nvidia-rtx-pro-5000.ipynb),
[Apple M5 Max](notebooks/ql-irs-gpu/results/apple-m5-max.ipynb) and
[AMD gfx1036](notebooks/ql-irs-gpu/results/amd-gfx1036.ipynb).
[`RESULTS.md`](notebooks/ql-irs-gpu/RESULTS.md) has all the measurements side by side, and the notebook's
[README](notebooks/ql-irs-gpu/README.md) lists the GPUs each engine supports.

### C++

The engine behind `aadc` is the AADC C++ SDK. The same kernel, workspace, loop blocks and GPU loop engines are
available from C++, with the active type `idoubleNG` in place of `double`. Its manual is the [C++
book](https://matlogica.com/docs/2.41.0/cpp/index.html).

## Run everything

```sh
pip install -r requirements.txt           # aadc (brings NumPy and SciPy)
./run_all.sh                              # the 27 examples, ~15 s
pip install -r requirements-optional.txt  # aadc-quantlib, QuantLib 1.38, pandas, matplotlib, nbconvert, ipykernel, pytest
./run_all.sh                              # now also examples/quantlib/
./run_notebooks.sh                        # every notebook, on the CPU, ~40 s
python -m pytest tests/ -q                # smoke test
```

`run_all.sh` fails if an example exits with an error or prints a failed check (`NO`). Until
`requirements-optional.txt` is installed it skips the QuantLib examples and says so. `run_notebooks.sh` runs copies of
the notebooks and fails on any error cell.

The examples for `aadc` 1.x are in this repository's history, up to commit `ef9e958`.
