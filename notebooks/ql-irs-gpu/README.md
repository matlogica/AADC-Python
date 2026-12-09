# QuantLib inside an aadc loop, on the GPU

**What this shows: ordinary C++ library code, here QuantLib, running on the GPU with adjoint Greeks and no GPU code.**
The C++ library is the AADC-enabled QuantLib (the `aadc-quantlib` wheel from PyPI): QuantLib 1.38 with its sources
adapted to AADC's active number type, used through QuantLib's ordinary Python API (yield curves, swaps, the
discounting engine). `aadc` records it once and replays the recording on NVIDIA, Apple and AMD GPUs and on the CPU.
The user writes no CUDA, Metal or HIP code.

`aadc_ql_irs_gpu.ipynb` values a portfolio of interest-rate swaps with QuantLib on every path of a Hull–White
Monte Carlo simulation. It records the QuantLib code once, inside `aadc.loop_reduce`, and replays that one kernel
on every loop engine the machine has: NVIDIA (`sass`, `ptx`), AMD (`amdgpu`), Apple (`metal`) and the CPU (`jit`).
It shows the exposure profile, the value distribution and 18 Greeks from one reverse pass, and checks them against
plain QuantLib and against bump-and-revalue.

| file | what |
|---|---|
| `aadc_ql_irs_gpu.ipynb` | the notebook; the stored outputs are from a CPU-only run at the default (small) size |
| `RESULTS.md` | measured times and agreement on an NVIDIA, an Apple and an AMD GPU, at full size |
| `gpu_helpers.py` | GPU/CPU description, timing statistics, and the collector for aadc's "ran on the CPU" notice |
| `build_notebook.py` | regenerates the notebook without outputs |

## Run it

```sh
python -m venv .venv && . .venv/bin/activate
pip install -U aadc aadc-quantlib
pip install "QuantLib==1.38" pandas matplotlib jupyterlab
# Linux with an AMD GPU only: let the HIP runtime load after aadc
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384
# aadc 2.37.1 on an x86-64 CPU with AVX-512 only (see below)
export NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR X86_V4"
jupyter lab aadc_ql_irs_gpu.ipynb
```

Without a GPU the notebook still runs, on the CPU, in seconds. For each GPU engine it lists the reason `compile()`
gave for not using it, e.g. `no usable NVIDIA GPU or CUDA driver in this process`.

Which GPUs work:

- **NVIDIA** (Linux only): `sass` / `sass-fast` need a GPU of compute capability 12.0 (Blackwell) and the NVIDIA
  driver. `ptx` / `ptx-fast` hand PTX text to the driver's compiler at the first replay; aadc keeps a loop on the CPU when its PTX
  is above 1024 KB. This model's loop body is larger, so those engines stay on the CPU, and the notebook says why.
- **Apple**: `metal` / `metal-fast` on Apple silicon, macOS 15 or later.
- **AMD** (Linux only): `amdgpu` / `amdgpu-fast` (the notebook tries these two; `amdgpu-asm` / `amdgpu-asm-fast` also
  exist) with the ROCm HIP runtime, on a GPU architecture aadc emits code for. Start Jupyter with
  `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384` in its environment, or the engine may not load the HIP
  runtime and stays on the CPU (`libamdhip64 not found`). The other engines do not need it.

**aadc 2.37.1 on a CPU with AVX-512**: on some CPUs with AVX-512 the recording can stop with "the loop body is not a
function of its sample alone" unless NumPy stays off its AVX-512 code paths while the notebook records. Export the
variable shown above before starting Python or Jupyter. The notebook's first code cell also sets it on x86-64 when it
is not already set, so run that cell first. The list names the AVX-512 code paths of NumPy 2.2 and of newer releases.
From aadc 2.37.2, which is not on PyPI yet, the variable is not needed. The end of `RESULTS.md` explains why.

To reproduce the full-size runs in `RESULTS.md`, set `N = 49_152`, `N_SWAPS = 300`, `HORIZON_YEARS = 10` in the
parameters cell.
