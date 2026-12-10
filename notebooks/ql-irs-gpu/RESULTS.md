# Measured results: the same QuantLib kernel on three GPUs and their CPUs

Ordinary QuantLib C++ code (curves, swaps, the discounting engine) from the AADC-enabled QuantLib (the
`aadc-quantlib` wheel from PyPI: QuantLib 1.38 with its sources adapted to AADC's active number type), recorded once by
`aadc` and replayed on an NVIDIA, an Apple and an AMD GPU and on their CPUs, with no CUDA, Metal or HIP code written
for it. One valuation plus 18 adjoint Greeks took **3.39 ms** on the NVIDIA GPU, **10.4 ms** on the Apple GPU and
227 ms on the 2-CU AMD integrated GPU (GPU f32, single runs: upper bounds). In single precision on the GPU, the results agree with the CPU double-precision
replay within 0.0002 Monte Carlo standard errors on all three. The tables below give the full numbers, the
precision of each row and the caveats.

**What was measured.** A portfolio of 300 vanilla interest-rate swaps, revalued by QuantLib on every path of a
one-factor Hull–White simulation: 49,152 paths × 21 dates (today, then every 6 months to 10 years). Each valuation
gives the exposure profile and value distribution (41 CDF levels per date) and, from one reverse pass, the 18 Greeks
of the time-averaged EPE. The QuantLib code is recorded once, inside `aadc.loop_reduce`, and the one recorded kernel
is replayed on every engine. The model, path function and recording are the ones in `aadc_ql_irs_gpu.ipynb`; to run
it at this size, set `N = 49_152`, `N_SWAPS = 300`, `HORIZON_YEARS = 10`.

**Software, the same on all three machines:** aadc 2.39.0, aadc-quantlib 1.38.10 and QuantLib 1.38, all installed
from PyPI, NumPy 2.5.5, Python 3.13, no licence file (Community Edition).

**Which run.** Every number on this page comes from one session per machine on 2026-12-10, all three with the same
wheels. Within a session each configuration was timed several times; the tables give the median of those repeats (the
source notebooks report median ± IQR). Other load during the sessions: on the NVIDIA machine, none (the GPU was
reserved for the run); on the Apple machine, a virtual machine kept about 1 CPU core busy; on the AMD machine, a server
process kept about 2–3 CPU cores busy.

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
| **GPU f32, fast engine** | **3.39** (`sass-fast`) | **10.4** (`metal-fast`) | **227** (`amdgpu-fast`) ¹ |
| GPU f32, standard engine | 4.37 (`sass`) | 10.7 (`metal`) | 229 (`amdgpu`) ¹ |
| CPU f32, `jit-f32`, 1 thread | 405 | — ² | 206 |
| CPU f64, `jit`, 1 thread | 714 | 557 | 399 |
| CPU f32, `jit-f32`, engine loop thread pool ³ | 28.8 (32 threads) | — ⁴ | 28.0 (32 threads) |
| CPU f64, `jit`, engine loop thread pool ³ | 34.1 (64 threads) | 51.4 (18 threads) | 32.0 (32 threads) |
| **best GPU f32 vs CPU `jit-f32` 1 thread** (both f32: like for like) | **119×** | — ² | **0.91×** (the CPU is faster) |
| best GPU f32 vs CPU `jit` 1 thread (f32 vs f64) | 211× | 54× | 1.8× |
| **best GPU f32 vs CPU `jit-f32` thread pool** (both f32: like for like) | **8.5×** | — ⁴ | 0.12× (the CPU is faster) |
| best GPU f32 vs CPU `jit` thread pool (f32 vs f64) | 10× | 4.9× | 0.14× (the CPU is faster) |
| plain QuantLib, Python loop, 1 thread, f64, **value only** (scaled to 49,152 paths) | 50,255 (50 s) | 23,548 (24 s) | 24,454 (24 s) |
| plain QuantLib, Python loop, 1 thread, f64, **value + 18 Greeks by central bump-and-revalue** (37 valuations, scaled) | 1,859,418 (31 min) | 871,268 (15 min) | 904,796 (15 min) |

¹ The `amdgpu-asm-fast` and `amdgpu-asm` engines measured the same (226 and 230 ms). The 2-CU integrated GPU here is a
  correctness and portability result, not a speed one.
² On Apple silicon, `jit-f32` ran the loop on the generic CPU loop (1,270 ms), not as vector code, so there is no
  like-for-like single-precision CPU figure.
³ The engine's own loop thread pool, which splits a loop's paths across threads, forward and reverse. In aadc 2.39 it
  is set through the C interface only; the Python API does not expose it, and the notebook does not show it. The
  pool size shown is the fastest of the sizes tried on that machine (`jit-f32` capped at 32 threads).
⁴ On Apple silicon `jit-f32` has no vector engine (see ²): its thread-pool run used the generic CPU loop (180.7 ms on
  16 threads), so there is no like-for-like single-precision figure.

`ptx` / `ptx-fast` on the NVIDIA GPU: `compile()` kept the loop on the CPU because this loop body's PTX is larger
than aadc's limit for PTX compiled at the first replay ("2689 KB of PTX text (limit 1024 KB)"). `sass` / `sass-fast` compile directly for the GPU and are
the NVIDIA engines that ran.

## Agreement (the same on all three machines)

| check | result |
|---|---|
| GPU single precision vs CPU double precision: avg EPE, EPE and E[V] profiles, 18 Greeks | worst 0.0001–0.0002 Monte Carlo s.e. (Greeks 0.0000 s.e.) |
| t = 0 value vs QuantLib NPV, relative to the gross PV | CPU 3.4e-15 to 3.5e-15; GPU 4.6e-9 to 1.2e-8 |
| E[D(0,t) V(t)] vs QuantLib PV of the later cash flows, 20 horizons | worst 2.82 s.e. (85 % within 2 s.e.) |
| aadc (CPU, double) vs plain QuantLib on the same 192 paths, 1,176 outputs | 3e-14 to 3e-13 relative; 0 CDF indicators differ |
| adjoint vs bump-and-revalue of the recorded kernel, 18 Greeks | 1.2e-8 to 1.8e-8 relative (0.0000 s.e.) |
| adjoint vs bump-and-revalue of plain QuantLib (no recording), 4 Greeks, the same 192 paths | 5.9e-10 to 1.0e-9 relative |
