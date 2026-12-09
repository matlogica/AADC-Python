# AADC-Python

Runnable examples and notebooks for the `aadc` Python package, **AADC 2.x**. `aadc` records a calculation written in
ordinary Python/NumPy once, then replays it as compiled code with all derivatives (automatic adjoint
differentiation), on many scenarios, on the CPU or on a GPU.

## Ordinary C++ on the GPU, with adjoint Greeks, and no GPU code

Ordinary C++ library code that computes with AADC's active number type is **recorded once** and then **replayed on
NVIDIA, Apple and AMD GPUs**, and on the CPU, with **adjoint Greeks** from one reverse pass. The user writes no CUDA,
Metal or HIP code. From Python the C++ library is QuantLib: the **AADC-enabled QuantLib (the `aadc-quantlib`
wheel)**, which is QuantLib 1.38 with its sources adapted to AADC's active number type. You call QuantLib's own
Python API. In C++, any code written on the active type is recorded the same way.

```sh
pip install -U aadc aadc-quantlib
```

[`notebooks/ql-irs-gpu/`](notebooks/ql-irs-gpu/) records QuantLib's yield curves, swaps and discounting engine once,
inside an `aadc.loop_reduce` over Monte Carlo paths. It then replays that one recording on whichever GPU or CPU loop
engines the machine has. On NVIDIA this QuantLib kernel needs the `sass` engines, that is a GPU of compute capability
12.0 (Blackwell): its PTX is larger than the 1 MiB that the `ptx` engines accept, so on other NVIDIA GPUs (for example
A100, H100, RTX 40 series) it stays on the CPU, and `compile()` says why. Smaller loop bodies run on any NVIDIA GPU
through `ptx`. [`RESULTS.md`](notebooks/ql-irs-gpu/RESULTS.md) has the measurements for 300 swaps × 49,152
paths × 21 dates, one valuation plus 18 Greeks (forward and reverse pass):

| GPU (engine, single precision, f32) | GPU | same machine's CPU, `jit`, 1 thread (f64) | same machine's CPU, `jit`, thread pool (f64) |
|---|---|---|---|
| NVIDIA RTX PRO 5000 Blackwell (`sass-fast`) | 3.38 ms | 770 ms | 32.7 ms (64 threads) |
| Apple M5 Max (`metal`) | 10.94 ms | 536 ms | 46.8 ms (18 threads) |
| AMD integrated GPU, 2 compute units (`amdgpu-fast`) | 290 ms | 369 ms | 30.7 ms (32 threads) |

Each row comes from a **single session on a shared machine**, so read the times as upper bounds. The GPU computes in
single precision (f32) and the CPU columns in double (f64). `RESULTS.md` also has the like-for-like single-precision
CPU figures. The thread-pool column is the engine's own loop thread pool, which splits one loop's paths across
threads; the 2.37.1 wheel has no Python call that sets it, so it was measured through the C interface and the
notebook does not show it. On every machine the GPU results agree with the CPU double-precision replay within 0.0002
Monte Carlo standard errors, and the adjoint Greeks agree with bump-and-revalue. The AMD row shows portability, not
speed: there the CPU thread pool is about ten times faster than the small integrated GPU.

## Install

```sh
pip install "aadc>=2.37.1,<3"           # aadc alone
pip install -U aadc aadc-quantlib       # with the AADC-enabled QuantLib (installs aadc too)
```

Install and upgrade `aadc` and `aadc-quantlib` together, from the same package index. Wheels exist for CPython
3.10–3.14 on Linux (x86-64, AArch64), macOS (Apple silicon) and Windows (x86-64). They need NumPy 2.0 or newer.

`aadc` 2.x is a new engine with a different API from the 1.x line; 1.x code does not run unchanged.

Without a licence file `aadc` runs as the **Community Edition** (non-commercial and academic use): it prints one
notice line at the first recording, and `examples/licence_status.py` shows what it reports. The release notes ship
inside the package:

```sh
python -c "import aadc, pathlib; print(pathlib.Path(aadc.__file__).with_name('release_notes.md'))"
```

## Run everything

```sh
# aadc 2.37.1 on an x86-64 CPU with AVX-512 only (see below):
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR X86_V4"

pip install -r requirements.txt           # aadc (brings NumPy and SciPy)
./run_all.sh                              # the 27 examples, ~15 s
pip install -r requirements-optional.txt  # aadc-quantlib, QuantLib 1.38, pandas, matplotlib, nbconvert, pytest
./run_all.sh                              # now also examples/quantlib/
./run_notebooks.sh                        # every notebook, on the CPU, ~40 s
python -m pytest tests/ -q                # smoke test
```

`run_all.sh` fails if an example exits non-zero, if one of its self-checks fails, or if it has none. Every example
prints at least one self-check line ending in `yes` or `NO`, and a `NO` anywhere fails the run. Without
`aadc-quantlib` the QuantLib examples are skipped (and the script says so). `run_notebooks.sh` executes copies of the
notebooks and fails on any error cell.

**aadc 2.37.1 on a CPU with AVX-512.** While recording a loop, aadc evaluates the body for sample 0 twice, and in
2.37.1 the two results must be bit-identical. NumPy's AVX-512 code paths can change the last bit, and on some CPUs
with AVX-512 the recording of the QuantLib notebook then stops with "the loop body is not a function of its sample
alone". The `export` line above keeps NumPy off those code paths. It does not affect the replay, which does not use
NumPy. NumPy 2.2 names those paths `AVX512F` … `AVX512_SPR`, and newer releases group them as `X86_V4`. Each NumPy
version ignores the names it does not know. The QuantLib notebook's first code cell also sets the variable if it is
unset, so `jupyter lab` works without it. From aadc 2.37.2, which is not on PyPI yet, the check accepts rounding
differences and the variable is no longer needed.

**Known limitation in aadc 2.37.1 (and 2.37.2).** Inside the function given to `aadc.root_scalar` or
`aadc.optimize.least_squares`, do not index an active `aadc.array`. An element taken inside that function (`lambda p:
model(p) - q[i]`) is recorded as a constant, and so is the same array indexed in a loop body recorded after the solve.
The replay then does not re-solve, the derivative is 0, and no warning is given. Take the elements out **before** the
solve instead (`ys = [aadc.idouble(v) for v in quotes]`, or `a = q[0]`), as every example here does.

## Examples

| example | what it shows |
|---|---|
| `qs_record.py`, `qs_replay.py`, `qs_batch.py` | quick start: record, replay, batch |
| `01_first_derivative.py` | the whole library in fifteen lines |
| `02_branching.py` | a plain `if` freezes the branch; `aadc.iif` does not |
| `03_arrays.py` | NumPy that differentiates |
| `04_batch_and_compile.py` | batched replay on compiled code |
| `05_tracing.py` | source tracing: which code produced each operation |
| `evaluate_batch.py` | `aadc.evaluate`: values and derivatives for many scenarios |
| `functions_lifecycle.py` | record, inspect, compile, replay |
| `idouble_marking.py` | the four ways to mark an `idouble` |
| `ibool_iif.py`, `iint_lookup.py` | `ibool` / `iif`, `iint` lookups |
| `solver_lane_failure.py` | a solver that fails on one scenario: that scenario reads NaN, the others are exact |
| `loop_engines.py` | loop engines, **including the GPU engines** (`ptx`, `sass`, `amdgpu`, `metal`), with CPU fallback |
| `loop_map_samples.py`, `loop_calibrated_mc.py` | `loop_map`; calibration followed by Monte Carlo |
| `fj_2x2.py` | forward Jacobian: sparsity pattern, then f and J from one pass |
| `compile_backends.py` | every backend gives the numbers of the uncompiled kernel |
| `threads_kernel.py` | one kernel, several threads |
| `validation_assert.py` | `aadc_assert`, re-checked at every replay |
| `workspace_seeds.py` | workspace in/out, seeded reverse pass |
| `tutorial_black_scholes.py` | Black–Scholes price and Greeks vs finite differences |
| `splines_interpolate.py` | `aadc.scipy.interpolate.CubicSpline` / `interp1d` on a zero curve: derivatives to every node and to the query point, vs SciPy |
| `optimize_least_squares.py` | `aadc.optimize.least_squares`: a fit re-solved at every replay; d(parameters)/d(data) vs SciPy re-fits |
| `root_scalar_implied_vol.py` | `aadc.root_scalar`: implied volatility re-solved at every replay; d vol/d price = 1/vega |
| `licence_status.py` | what `aadc.license_status()` reports |
| `quantlib/ois_swap_risk.py` | AADC-enabled QuantLib (the `aadc-quantlib` wheel), an OIS swap portfolio: all curve deltas from one reverse pass, vs plain-QuantLib bumps; 10,000 curve scenarios |

## Notebooks

| folder | what | needs |
|---|---|---|
| `notebooks/forward-jacobian/` | the forward-Jacobian kernel in five parts | `aadc`, SciPy |
| `notebooks/loop-regression/` | least-squares regression inside `loop_reduce` (the Longstaff–Schwartz step) | `aadc` |
| `notebooks/ql-irs-gpu/` | swap-portfolio exposure and Greeks with the AADC-enabled QuantLib: QuantLib recorded once, replayed on GPU and CPU loop engines; measured on NVIDIA, Apple and AMD GPUs in `RESULTS.md` | `aadc`, `aadc-quantlib`, `QuantLib`; a GPU is optional |

## GPU loop engines

A loop recorded with `aadc.loop_reduce` over data or `aadc.philox` samples, with no solver or `aadc.aadc_assert` in
its body, can be replayed on a GPU with `kernel.compile(loop_engines=...)`. Other loops (`aadc.loop_map`, active
samples) stay on their CPU loop, and `compile()` says why. The wheel contains every engine, so there is nothing more to install:

| GPU | engines | needs |
|---|---|---|
| NVIDIA | `sass`, `sass-fast` | Linux, a GPU of compute capability 12.0 (e.g. RTX PRO Blackwell, GeForce RTX 50 series) and the NVIDIA driver; the machine code is written by aadc |
| NVIDIA | `ptx`, `ptx-fast` | Linux, any NVIDIA GPU and its driver, which compiles the kernel at the first replay. A loop body whose forward and reverse kernels together exceed 1 MiB of PTX text stays on the CPU loop, and `compile()` says so |
| AMD | `amdgpu`, `amdgpu-fast`, `amdgpu-asm`, `amdgpu-asm-fast` | Linux with the ROCm HIP runtime and code-object manager, and a GPU architecture aadc emits code for |
| Apple | `metal`, `metal-fast` | Apple silicon, macOS 15 or later |

The NVIDIA and AMD engines are Linux-only. If the machine has no matching GPU, the loop stays on the CPU:
`compile()` reports the reason and issues a `LoopEngineFallbackWarning`. Results do not change, apart from
single-precision rounding on the GPU. **On Linux with an AMD GPU**, start Python (or Jupyter) with
`GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384` in the environment, so that the HIP runtime can still be
loaded after `import aadc`. Without it an AMD engine can stay on the CPU with the reason `libamdhip64 not found`.
The other engines do not need it.

## The 1.x material

This repository used to hold examples, notebooks, tests and a manual for `aadc` 1.x. Its git history still has
them; the last 1.x state is commit `ef9e958`.
