# Measured results: the same QuantLib kernel on three GPUs and their CPUs

Ordinary QuantLib C++ code (curves, swaps, the discounting engine) from the AADC-enabled QuantLib (the
`aadc-quantlib` wheel from PyPI: QuantLib 1.38 with its sources adapted to AADC's active number type), recorded once by
`aadc` and replayed on an NVIDIA, an Apple and an AMD GPU and on their CPUs, with no CUDA, Metal or HIP code written
for it. One valuation plus 18 adjoint Greeks took **3.40 ms** on the NVIDIA GPU, **8.45× faster than its CPU in the
same precision** (28.7 ms, `jit-f32` on 32 threads, the sweep's cap, of 48 cores), and **10.4 ms** on the Apple GPU,
**4.7× faster than all 18 CPU cores** (48.9 ms, `jit` in double precision). On the AMD machine the CPU on all cores
(17.3 ms) is faster than its small integrated GPU (229 ms). These are single runs: read the times as upper bounds. In
single precision on the GPU, the results agree with the CPU double-precision replay within 0.0001 Monte Carlo
standard errors on all three, and the CPU results are bit-identical at every pool size tried.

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
is replayed on every engine. On the CPU it runs on one thread without a pool, and then on a thread pool
(`aadc.set_thread_pool_size(n)`, section 9 of the notebook) of 1 thread, the number of physical cores and the number
of logical CPUs, at most 64 threads for `jit` and 32 for `jit-f32` (in our measurements more threads did not make one
loop faster). The fastest pool size is the "all cores" row.

**Software, the same on all three machines:** aadc 2.39.1, aadc-quantlib 1.38.10 and QuantLib 1.38, Python 3.13, no
licence file (Community Edition).

**Which run.** One run per machine on 2026-12-11. Each time is the median ± IQR of 5 calls after one untimed call, as
the notebook reports it. Other load during the runs:
- NVIDIA machine: the GPU was reserved for the run. In the first 7 seconds (set-up, before any timing) other load was 4
  to 5 CPU cores, mostly two services that restart when the GPU is reserved; from then on, through all the timings,
  other processes used less than one core. The rule, fixed before the run: repeat until a run whose other load stays
  at or below one core after the first 15 seconds, and take the first such run. It was the first attempt. Earlier
  runs that day, with the notebook before a wording change, gave the same all-cores times when the machine was quiet
  (`jit` 31.2 to 31.8 ms, `jit-f32` 28.6 to 29.3 ms) and 45 to 47 ms for `jit` while a virtual machine on the same
  host kept 3 to 15 cores busy.
- Apple machine: a virtual machine kept about one CPU core busy.
- AMD machine: other processes kept about three CPU cores busy. The machine's NVIDIA card was hidden from the run
  (`CUDA_VISIBLE_DEVICES=-1`, `HIP_VISIBLE_DEVICES=0`), so only the AMD GPU was used.

**Caveats.**
- These are **single runs** on machines that also run other work. Read every time as an upper bound, not as a
  benchmark. The all-cores times are the most sensitive to other load, because they use every core.
- The GPU engines compute in single precision (the `-fast` ones also with approximate `exp`/`log`/division); the CPU
  `jit` engine computes in double precision and `jit-f32` in single. Every row states its precision, and every speed
  ratio says whether it compares like with like.

## Time for one valuation + 18 Greeks (forward + reverse), milliseconds

| | NVIDIA RTX PRO 5000 Blackwell | Apple M5 Max | AMD Radeon gfx1036 (integrated) |
|---|---|---|---|
| CPU of the same machine | AMD EPYC 7643, 48 cores, 96 logical CPUs | Apple M5 Max, 18 cores, 18 logical CPUs | AMD Ryzen 9 9950X3D2, 16 cores, 32 logical CPUs |
| **GPU f32, fast engine** | **3.40 ± 0.01** (`sass-fast`) | **10.4 ± 0.0** (`metal-fast`) | 229.3 ± 1.1 (`amdgpu-fast`) |
| GPU f32, standard engine | 4.35 ± 0.01 (`sass`) | 10.9 ± 0.2 (`metal`) | 270.5 ± 0.7 (`amdgpu`) |
| **CPU f32, `jit-f32`, all cores** | **28.7 ± 1.4** (32 threads ³) | — ¹ | **17.3 ± 0.7** (32 threads) |
| **CPU f64, `jit`, all cores** | **31.1 ± 0.3** (64 threads) | **48.9 ± 0.7** (18 threads) | **31.8 ± 0.6** (32 threads) |
| CPU f32, `jit-f32`, 1 thread | 392.8 ± 2.3 | — ¹ | 189.0 ± 0.3 |
| CPU f64, `jit`, 1 thread | 729.1 ± 8.5 | 554.8 ± 2.2 | 388.0 ± 2.8 |
| **best GPU f32 vs CPU `jit-f32` on all cores** (both f32: like for like) | **8.45×** | — ¹ | 0.0755× (the CPU is faster) |
| best GPU f32 vs CPU `jit` on all cores (f32 vs f64) | 9.16× | 4.7× | 0.139× (the CPU is faster) |
| best GPU f32 vs CPU `jit` on **1 thread** (f32 vs f64) | 215× | 53.3× | 1.69× |
| plain QuantLib, Python loop, 1 thread, f64, **value only**, scaled to 49,152 paths ² | 63,731 | 29,127 | 32,010 |

The ratios are the ones each notebook prints in its summary (section 10), from the unrounded medians. "All cores" is
the fastest pool size of section 9. Against one thread without a pool it is 23.4× faster (`jit`) and 13.7× (`jit-f32`)
on the EPYC, 11.3× on the M5 Max, and 12.2× and 10.9× on the Ryzen. A pool of one thread is 9–22 % slower than no
pool. On the AMD machine the CPU beats the small integrated GPU: that run shows that the AMD path works end to end and
gives the same numbers, not that it is fast.

¹ There is no single-precision CPU JIT on Apple silicon yet: `compile()` kept `jit-f32` on the CPU loop and said why
  (see the engine table in the notebook), so there is no like-for-like single-precision CPU figure.
² Timed on 16 paths and scaled linearly. Its Greeks by central bump-and-revalue would need 2 × 18 + 1 = 37 such
  valuations.
³ The sweep stops `jit-f32` at 32 threads (in our measurements more did not make one loop faster), so on this 48-core
  CPU it did not run on every core; the like-for-like ratio is against that best single-precision CPU time.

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
| CPU thread pool: the value, 1,176 loop outputs and 18 Greeks at every pool size tried | bit-identical on all three machines: `jit` on each, `jit-f32` where it runs (NVIDIA and AMD); vs no pool 9.0e-13 (`jit`) and 1.7e-15 (`jit-f32`) relative |

All 6 checks pass in all three runs.
