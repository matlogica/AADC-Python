# Measured results: the same QuantLib kernel on three GPUs and their CPUs

Ordinary QuantLib C++ code (curves, swaps, the discounting engine) from the AADC-enabled QuantLib (the
`aadc-quantlib` wheel from PyPI: QuantLib 1.38 with its sources adapted to AADC's active number type), recorded once by
`aadc` and replayed on an NVIDIA, an Apple and an AMD GPU and on their CPUs, with no CUDA, Metal or HIP code written
for it. One valuation plus 18 adjoint Greeks took **3.39 ms** on the NVIDIA GPU, **10.5 ms** on the Apple GPU and
260 ms on the AMD integrated GPU (GPU f32, single runs: upper bounds). In single precision on the GPU,
the results agree with the CPU double-precision replay within 0.0001 Monte Carlo standard errors on all three.

**The executed notebooks.** Every number on this page comes from one of three runs of
[`aadc_ql_irs_gpu.ipynb`](aadc_ql_irs_gpu.ipynb), published with all their outputs:

- [`results/nvidia-rtx-pro-5000.ipynb`](results/nvidia-rtx-pro-5000.ipynb): NVIDIA RTX PRO 5000 Blackwell
- [`results/apple-m5-max.ipynb`](results/apple-m5-max.ipynb): Apple M5 Max
- [`results/amd-gfx1036.ipynb`](results/amd-gfx1036.ipynb): AMD Radeon gfx1036, integrated in a Ryzen 9 9950X3D2

Each run is the notebook from this repository with one change, in its parameters cell: `N = 49_152`,
`N_SWAPS = 300`, `HORIZON_YEARS = 10`. Set the same three values to reproduce them.

**What was measured.** A portfolio of 300 vanilla interest-rate swaps, revalued by QuantLib on every path of a
one-factor Hull–White simulation: 49,152 paths × 21 dates (today, then every 6 months to 10 years). Each valuation
gives the exposure profile and value distribution (41 CDF levels per date) and, from one reverse pass, the 18 Greeks
of the time-averaged EPE. The QuantLib code is recorded once, inside `aadc.loop_reduce`, and the one recorded kernel
is replayed on every engine.

**Software, the same on all three machines:** aadc 2.39.0, aadc-quantlib 1.38.10 and QuantLib 1.38, all installed
from PyPI, Python 3.13, no licence file (Community Edition).

**Which run.** One session per machine on 2026-12-10. Each time is the median ± IQR of 5 calls after one untimed
call, as the notebook reports it. Other load during the sessions:
- NVIDIA machine: the GPU was reserved for the run, and other processes used less than one CPU core.
- Apple machine: a virtual machine kept about one CPU core busy.
- AMD machine: other processes kept about two CPU cores busy. The machine's NVIDIA card was hidden from the run
  (`CUDA_VISIBLE_DEVICES=-1`, `HIP_VISIBLE_DEVICES=0`), so only the AMD GPU was used.

**Caveats.**
- These are **single runs**: one session per machine, on machines shared with other work. Read every time as an
  upper bound, not as a benchmark.
- The GPU engines compute in single precision (the `-fast` ones also with approximate `exp`/`log`/division); the CPU
  `jit` engine computes in double precision and `jit-f32` in single. Every row states its precision, and every speed
  ratio says whether it compares like with like.
- The CPU rows use one thread, as the notebook runs them.

## Time for one valuation + 18 Greeks (forward + reverse), milliseconds

| | NVIDIA RTX PRO 5000 Blackwell | Apple M5 Max | AMD Radeon gfx1036 (integrated) |
|---|---|---|---|
| CPU of the same machine | AMD EPYC 7643, 96 logical CPUs | Apple M5 Max, 18 logical CPUs | AMD Ryzen 9 9950X3D2, 32 logical CPUs |
| **GPU f32, fast engine** | **3.39 ± 0.01** (`sass-fast`) | **10.5 ± 0.3** (`metal-fast`) | 280.0 ± 46.0 (`amdgpu-fast`) ³ |
| GPU f32, standard engine | 4.36 ± 0.01 (`sass`) | 10.8 ± 0.4 (`metal`) | 260.1 ± 12.0 (`amdgpu`) ³ |
| CPU f32, `jit-f32`, 1 thread | 401.8 ± 1.0 | — ¹ | 186.2 ± 1.8 |
| CPU f64, `jit`, 1 thread | 705.4 ± 11.1 | 545.6 ± 4.5 | 395.0 ± 17.3 |
| **best GPU f32 vs CPU `jit-f32`** (both f32: like for like) | **119×** | — ¹ | 0.72× (the CPU is faster) |
| best GPU f32 vs CPU `jit` (f32 vs f64) | 208× | 52× | 1.5× |
| plain QuantLib, Python loop, 1 thread, f64, **value only**, scaled to 49,152 paths ² | 89,828 | 29,447 | 30,809 |

The ratios are computed from the medians in the rows above. On the AMD machine the CPU beats the small integrated
GPU: that run shows that the AMD path works end to end and gives the same numbers, not that it is fast.

¹ There is no single-precision CPU JIT on Apple silicon yet: `compile()` kept `jit-f32` on the CPU loop and said why
  (see the engine table in the notebook), so there is no like-for-like single-precision CPU figure.
² Timed on 16 paths and scaled linearly. Its Greeks by central bump-and-revalue would need 2 × 18 + 1 = 37 such
  valuations.
³ The two AMD engines are within run-to-run noise of each other here; "best GPU" uses the faster of the two in
  this run (`amdgpu`).

`ptx` / `ptx-fast` on the NVIDIA GPU: `compile()` kept the loop on the CPU because this loop body's PTX is larger
than aadc's limit for PTX compiled at the first replay ("2689 KB of PTX text (limit 1024 KB)"). `sass` / `sass-fast`
compile directly for the GPU and are the NVIDIA engines that ran.

## Agreement (section 7 of each notebook)

| check | result |
|---|---|
| GPU single precision vs CPU double precision: avg EPE and 18 Greeks, every GPU engine used | worst 0.0001 Monte Carlo s.e. |
| t = 0 value vs QuantLib NPV, relative to the gross PV | CPU 3.4e-15 to 3.5e-15; GPU 4.6e-9 to 1.2e-8 |
| E[D(0,t) V(t)] vs QuantLib PV of the later cash flows, 20 horizons | worst 2.82 s.e. |
| aadc (CPU, double) vs plain QuantLib on the same 16 paths, every output | 1.5e-14 to 2.6e-14 relative; 0 CDF indicators differ |
| adjoint vs bump-and-revalue of the recorded kernel, 18 Greeks | 0.0001 s.e., 2.6e-7 relative |

All 5 checks pass in all three runs.
