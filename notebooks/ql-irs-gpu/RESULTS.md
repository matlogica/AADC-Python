# Measured results: the same QuantLib kernel on three GPUs and their CPUs

Ordinary QuantLib C++ code (curves, swaps, the discounting engine) from the AADC-enabled QuantLib (the
`aadc-quantlib` wheel from PyPI: QuantLib 1.38 with its sources adapted to AADC's active number type), recorded once by
`aadc` and replayed on an NVIDIA, an Apple and an AMD GPU and on their CPUs, with no CUDA, Metal or HIP code written
for it. One valuation plus 18 adjoint Greeks took **3.38 ms** on the NVIDIA GPU, **10.94 ms** on the Apple GPU and
290 ms on the 2-CU AMD integrated GPU (GPU f32, single runs: upper bounds). In single precision on the GPU, the results agree with the CPU double-precision
replay within 0.0002 Monte Carlo standard errors on all three. The tables below give the full numbers, the
precision of each row and the caveats.

**What was measured.** A portfolio of 300 vanilla interest-rate swaps, revalued by QuantLib on every path of a
one-factor Hull–White simulation: 49,152 paths × 21 dates (today, then every 6 months to 10 years). Each valuation
gives the exposure profile and value distribution (41 CDF levels per date) and, from one reverse pass, the 18 Greeks
of the time-averaged EPE. The QuantLib code is recorded once, inside `aadc.loop_reduce`, and the one recorded kernel
is replayed on every engine. The model, path function and recording are the ones in `aadc_ql_irs_gpu.ipynb`; to run
it at this size, set `N = 49_152`, `N_SWAPS = 300`, `HORIZON_YEARS = 10`.

**Software, the same on all three machines:** aadc 2.37.1 installed from PyPI, aadc-quantlib 1.38.10 and QuantLib
1.38 from PyPI, NumPy 2.5.5, Python 3.13, no licence file (Community Edition).

**Which run.** Every number on this page, except the one marked in footnote 1, comes from one session per machine
on 2026-12-08, all three with the same wheels. Within a session each configuration was timed several times; the tables give the median of those
repeats (the source notebooks report median ± IQR).

**Caveats.**
- These are **single runs**: one session per machine, on machines shared with other work. Read every time as an
  upper bound, not as a benchmark.
- The GPU engines compute in single precision (the `-fast` ones also with approximate `exp`/`log`/division); the CPU
  `jit` engine computes in double precision and `jit-f32` in single. Every row states its precision, and every speed
  ratio says whether it compares like with like.
- These runs used the original version of this notebook, which records the identical kernel. The published notebook
  is a shortened rewrite: same model, path function and checks 1–4, but no CPU thread-pool section. So far the
  rewrite has been executed only on a CPU. Its stored outputs come from such a run, with the small default size.

## Time for one valuation + 18 Greeks (forward + reverse), milliseconds

| | NVIDIA RTX PRO 5000 Blackwell | Apple M5 Max (40-core GPU) | AMD Ryzen iGPU gfx1036 (2 CUs) |
|---|---|---|---|
| CPU of the same machine | AMD EPYC 7643, 48 cores | Apple M5 Max, 18 cores | AMD Ryzen 9 9950X3D2, 16 cores |
| **GPU f32, fast engine** | **3.38** (`sass-fast`) | 11.07 (`metal-fast`) | **290** (`amdgpu-fast`) ¹ |
| GPU f32, standard engine | 4.36 (`sass`) | **10.94** (`metal`) | 291 (`amdgpu`) ¹ |
| CPU f32, `jit-f32`, 1 thread | 409 | — ² | 203 |
| CPU f64, `jit`, 1 thread | 770 | 536 | 369 |
| CPU f32, `jit-f32`, engine loop thread pool ³ | 16.6 (32 threads) | — ⁴ | 18.9 (32 threads) |
| CPU f64, `jit`, engine loop thread pool ³ | 32.7 (64 threads) | 46.8 (18 threads) | 30.7 (32 threads) |
| **best GPU f32 vs CPU `jit-f32` 1 thread** (both f32: like for like) | **121×** | — ² | **0.70×** (the CPU is faster) |
| best GPU f32 vs CPU `jit` 1 thread (f32 vs f64) | 228× | 49× | 1.3× |
| **best GPU f32 vs CPU `jit-f32` thread pool** (both f32: like for like) | **4.9×** | — ⁴ | 0.065× (the CPU is faster) |
| best GPU f32 vs CPU `jit` thread pool (f32 vs f64) | 9.7× | 4.3× | 0.11× (the CPU is faster) |
| plain QuantLib, Python loop, 1 thread, f64, **value only** (scaled to 49,152 paths) | 50,062 (50 s) | 22,960 (23 s) | 23,295 (23 s) |
| plain QuantLib, Python loop, 1 thread, f64, **value + 18 Greeks by central bump-and-revalue** (37 valuations, scaled) | 1,852,286 (31 min) | 849,515 (14 min) | 861,930 (14 min) |

¹ Measured while other processes kept about 3 CPU cores busy; a separate earlier session on the same machine
  (2026-12-07), with no competing load and the same aadc 2.37.1 wheel, measured 226 ms. The 2-CU integrated GPU here is a correctness and
  portability result, not a speed one.
² On Apple silicon, `jit-f32` ran the loop on the generic CPU loop (1,241 ms), not as vector code, so there is no
  like-for-like single-precision CPU figure.
³ The engine's own loop thread pool, which splits a loop's paths across threads, forward and reverse. In aadc 2.37 it
  is set through the C interface only; the Python API does not expose it yet, and the notebook does not show it. The
  pool size shown is the fastest of the sizes tried on that machine (`jit-f32` capped at 32 threads).
⁴ On Apple silicon `jit-f32` has no vector engine (see ²): its thread-pool run used the generic CPU loop (172.9 ms on
  18 threads), so there is no like-for-like single-precision figure.

`ptx` / `ptx-fast` on the NVIDIA GPU: `compile()` kept the loop on the CPU because this loop body's PTX is larger
than aadc's limit for PTX compiled at the first replay ("2689 KB of PTX text (limit 1024 KB)"). `sass` / `sass-fast` compile directly for the GPU and are
the NVIDIA engines that ran.

## Agreement (the same on all three machines)

| check | result |
|---|---|
| GPU single precision vs CPU double precision: avg EPE, EPE and E[V] profiles, 18 Greeks | worst 0.0001–0.0002 Monte Carlo s.e. (Greeks 0.0000 s.e.) |
| t = 0 value vs QuantLib NPV, relative to the gross PV | CPU 3.4e-15 to 3.5e-15; GPU 4.6e-9 to 1.2e-8 |
| E[D(0,t) V(t)] vs QuantLib PV of the later cash flows, 20 horizons | worst 2.82 s.e. (85 % within 2 s.e.) |
| aadc (CPU, double) vs plain QuantLib on the same 192 paths, 1,176 outputs | 2e-13 to 3e-13 relative; 0 CDF indicators differ |
| adjoint vs bump-and-revalue, 18 Greeks | 1.2e-8 to 1.8e-8 relative (0.0000 s.e.) |

## aadc 2.37.1 on CPUs with AVX-512

With aadc 2.37.1 on a CPU with AVX-512, the recording can stop with
`the loop body is not a function of its sample alone: evaluating sample 0 a second time gave X instead of X`.
While recording, aadc evaluates the loop body for sample 0 twice and, in 2.37.1, requires the two results to be
bit-identical. With NumPy's AVX-512 code paths enabled the two differ in the last bit; with them disabled the check
passes. This was seen on some CPUs with AVX-512: the AMD machine above and an Intel Xeon without a GPU. From aadc
2.37.2, which is not on PyPI yet, that check accepts rounding differences (relative 1e-12).

With 2.37.1, NumPy must stay off its AVX-512 code paths while recording. The notebook's first code cell sets this on
x86 when it is not already set, before NumPy is imported. Outside the notebook, export it before starting Python:

```sh
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR X86_V4"
```

It does not affect the replayed kernel, which does not use NumPy. NumPy names its AVX-512 code paths differently from
version to version (NumPy 2.2, the last release for Python 3.10, uses `AVX512F` … `AVX512_SPR`; newer releases group
them as `X86_V4`), so the list names both; a version skips the names it does not know. The AMD run above set this
variable.
