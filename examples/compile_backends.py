"""kernel.compile(backend): every backend gives the numbers of the uncompiled
kernel. A backend this machine or this licence cannot install installs
nothing, and the result says why. What this script prints does not depend on
which backends installed here."""
import platform
import warnings

import numpy as np
import aadc

print("aadc", aadc.__version__, "engine", aadc.__engine_version__)


def record():
    with aadc.record_kernel() as k:
        S = aadc.idouble(100.0); aS = S.mark_as_input()
        v = aadc.idouble(0.2); av = v.mark_as_input()
        d1 = (aadc.math.log(S / 100.0) + 0.5 * v * v) / v
        price = S * aadc.math.erf(d1 / np.sqrt(2.0)) * 0.5 + aadc.iif(S > 100.0, S - 100.0, 0.0)
        ap = price.mark_as_output()
    return k, aS, av, ap


spots = np.linspace(80.0, 120.0, 32)


def run(k, aS, av, ap):
    vals, ders, _ = aadc.evaluate(k, {ap: [aS, av]}, {aS: spots, av: 0.25})
    return np.concatenate([vals[ap], ders[ap][aS], ders[ap][av]])


ref = run(*record())                       # never compiled: the interpreter

k, aS, av, ap = record()
r = k.compile()
print("compile() returns", sorted(r))

print(f"\n{'backend':12} {'same numbers as uncompiled':28} {'kernels installed, or a reason given'}")
for backend in (None, "scalar", "jit", "avx2", "auto", "avx512", "avx2-c", "scalar-c"):
    k, aS, av, ap = record()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = k.compile(backend)
    same = np.allclose(run(k, aS, av, ap), ref, rtol=1e-13, atol=1e-13)
    installed = r["forward_kernels"] > 0 and r["unavailable"] is None and not caught
    explained = r["forward_kernels"] == 0 and isinstance(r["unavailable"], str) and any(
        issubclass(w.category, aadc.BackendUnavailableWarning) for w in caught)
    print(f"{str(backend):12} {'yes' if same else 'NO':28} {'yes' if installed or explained else 'NO'}")

# Single-precision workspaces replay the whole kernel in float.
VEC = "avx2" if platform.machine().lower() in ("x86_64", "amd64") else "arm64"   # this CPU's vector kind
k, aS, av, ap = record()
ws64, ws32 = k.create_workspace(kind=VEC), k.create_workspace(kind=VEC + "-f32")
for ws in (ws64, ws32):
    ws.set_val(aS, 105.0); ws.set_val(av, 0.25); ws.forward()
print(f"\nlanes: '{VEC}' {len(ws64.val(ap))}, '{VEC}-f32' {len(ws32.val(ap))}")
print(f"'{VEC}-f32' workspace agrees with '{VEC}' to 1e-6:",
      "yes" if np.allclose(ws32.val(ap)[0], ws64.val(ap)[0], rtol=1e-6, atol=0) else "NO")
