"""What aadc.license_status() reports.

Without a licence file aadc runs as the Community Edition (free for
non-commercial and academic use, with an internal commercial evaluation for 60
days from first use): every feature works, a few backends fall back to the
interpreter with identical results, and a one-line notice is printed at the
first recording. A licence file, if you have one, is found through the
environment variable AADC_NG_LICENSE or in the default locations listed in the
release notes; there is no activation step and no network access.
"""
import warnings

import aadc

with aadc.record_kernel():          # the licence is read when it is first needed
    x = aadc.idouble(1.0)
    x.mark_as_input()
    (x * 2.0).mark_as_output()

st = aadc.license_status()
granted = [k for k, v in st["features"].items() if v]
print(f"state         : {st['state']}  ({st['detail']})")
print(f"licensee      : {st['licensee'] or '-'}")
print(f"version_max   : {st['version_max'] or '-'}   (this build: {st['build_version']})")
print(f"features      : {', '.join(granted) or 'none'}")

if st["state"] == "licensed":
    print("\nA licence file was found: the licensed backends compile natively.")
else:
    print("\nCommunity Edition: a backend that needs a licence feature still runs,")
    print("on the interpreter, with the same numbers; compile() names the missing")
    print("feature in its 'unavailable' field and issues a BackendUnavailableWarning.")
    with aadc.record_kernel() as k:
        y = aadc.idouble(1.0); ay = y.mark_as_input(); (y * y).mark_as_output()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        r = k.compile("avx512")
    print("compile('avx512') ->", "installed" if r["unavailable"] is None else f"unavailable: {r['unavailable']}")
print("status reported:", "yes" if st["state"] in ("licensed", "unlicensed", "expired", "invalid") else "NO")
