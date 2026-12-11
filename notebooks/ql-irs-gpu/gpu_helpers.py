"""Small helpers for aadc_ql_irs_gpu.ipynb: what GPU and CPU are present (for the record, and for the thread counts
to try on the CPU), timing statistics, and a collector for the one-line notice aadc prints on the process's standard
error when a loop compiled for a GPU engine had to run on the CPU instead (a notebook does not display the process's
stderr).

Nothing here decides where the loop runs: that is `kernel.compile(loop_engines=...)`, which reports the engine it
installed and, if it could not, the reason.
"""
from __future__ import annotations

import contextlib
import glob
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _hidden(var: str) -> bool:
    """True when the environment variable var selects no device ("" or a negative index such as -1)."""
    v = os.environ.get(var)
    return v is not None and (v.strip() == "" or v.split(",")[0].strip().startswith("-"))


def _amd_gpu_names() -> list[str]:
    """gfx names of the AMD GPUs the kernel driver lists, from rocminfo when installed, else from the driver's
    topology in /sys (gfx_target_version 100306 is gfx1036)."""
    out = _run(["rocminfo"], timeout=20) if shutil.which("rocminfo") else ""
    names = {l.split(":", 1)[1].strip() for l in out.splitlines() if l.strip().startswith("Name:")}
    names = {n for n in names if re.fullmatch(r"gfx[0-9a-f]+", n)}     # not the ISA name amdgcn-amd-amdhsa--gfx...
    if not names:
        for props in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"):
            try:
                with open(props) as f:
                    kv = dict(line.split() for line in f if len(line.split()) == 2)
                v = int(kv.get("gfx_target_version", 0))
            except (OSError, ValueError):
                continue
            if v:
                names.add(f"gfx{v // 10000}{v // 100 % 100}{v % 100:x}")
    return sorted(names)


def gpu_description() -> str:
    """A one-line description of the GPUs this process may use, or 'none found'. A GPU hidden from the process by
    CUDA_VISIBLE_DEVICES (NVIDIA) or HIP_VISIBLE_DEVICES (AMD; HIP falls back to CUDA_VISIBLE_DEVICES) is left out.
    Informational only; never raises."""
    if sys.platform == "darwin":
        out = _run(["system_profiler", "SPDisplaysDataType"], timeout=20)
        names = [l.split(":", 1)[1].strip() for l in out.splitlines() if "Chipset Model" in l]
        return ", ".join(names) or "Apple GPU (not identified)"
    found = []
    if shutil.which("nvidia-smi") and not _hidden("CUDA_VISIBLE_DEVICES"):
        out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"])
        rows = [r for r in out.splitlines() if r.strip()]
        fields = [x.strip() for x in rows[0].split(",")] if rows else []
        if len(fields) == 3:                      # nvidia-smi present but no driver: no rows, or an error line
            found.append(f"{fields[0]} (driver {fields[1]}, {fields[2]} MiB)")
    amd_var = "HIP_VISIBLE_DEVICES" if "HIP_VISIBLE_DEVICES" in os.environ else "CUDA_VISIBLE_DEVICES"
    if os.path.exists("/dev/kfd") and not _hidden(amd_var):
        names = _amd_gpu_names()
        found.append("AMD GPU " + (", ".join(names) if names else "(/dev/kfd present)"))
    return ", ".join(found) or "none found"


def physical_cores() -> int:
    """Number of physical CPU cores (logical CPUs without their SMT siblings); os.cpu_count() when unknown."""
    if sys.platform == "darwin":
        out = _run(["sysctl", "-n", "hw.physicalcpu"]).strip()
        if out.isdigit():
            return int(out)
    if sys.platform == "linux":
        cores, phys, core = set(), None, None
        try:
            with open("/proc/cpuinfo") as f:
                for line in list(f) + [""]:
                    key, _, val = line.partition(":")
                    key = key.strip()
                    if key == "physical id":
                        phys = val.strip()
                    elif key == "core id":
                        core = val.strip()
                    elif not line.strip():                 # end of one logical CPU's block
                        if core is not None:
                            cores.add((phys, core))
                        phys = core = None
        except OSError:
            pass
        if cores:
            return len(cores)
    return os.cpu_count() or 1


def cpu_description() -> str:
    counts = f"{physical_cores()} cores, {os.cpu_count()} logical CPUs"
    if sys.platform == "linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return f"{line.split(':', 1)[1].strip()}, {counts}"
        except OSError:
            pass
    if sys.platform == "darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        if name:
            return f"{name}, {counts}"
    return f"{platform.processor() or platform.machine()}, {counts}"


def time_calls(fn, reps: int, warmup: int = 1) -> list[float]:
    """Wall time of `reps` calls of fn() after `warmup` untimed calls. fn must read its results back, so that it does
    not return before the work is done."""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return ts


def summarize(ts_seconds) -> dict:
    """Median, quartiles and IQR in milliseconds."""
    ts = sorted(ts_seconds)
    if len(ts) == 1:
        q1 = q3 = ts[0]
    else:
        q1, _, q3 = statistics.quantiles(ts, n=4, method="inclusive")
    return {"n": len(ts), "median_ms": statistics.median(ts) * 1e3, "iqr_ms": (q3 - q1) * 1e3}


def fmt_ms(s: dict) -> str:
    """'12.3 ± 0.4' (median ± IQR, ms)."""
    m, i = s["median_ms"], s["iqr_ms"]
    d = 3 if m < 1 else 2 if m < 10 else 1 if m < 1000 else 0
    return f"{m:,.{d}f} ± {i:,.{d}f}"


@contextlib.contextmanager
def gpu_fallback_notices():
    """Collect aadc's 'ran on the CPU' notices written to the process's stderr while the block runs; anything else
    written there is passed on."""
    found: list[str] = []
    sys.stderr.flush()
    try:
        saved = os.dup(2)
    except OSError:                    # no file descriptor 2 (some embedded interpreters): collect nothing
        yield found
        return
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield found
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            lines = tmp.read().decode(errors="replace").splitlines()
            found.extend(x for x in lines if "ran on the CPU" in x)
            rest = [x for x in lines if "ran on the CPU" not in x and x.strip()]
            if rest:
                print("\n".join(rest), file=sys.stderr)
