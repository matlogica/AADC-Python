"""Source tracing: ask the tape which code produced each operation.

Record with `trace=True` and every recorded operation carries the file, line
and function that emitted it. That turns "what does this number depend on?"
from a reading exercise into a query.
"""
import aadc


def discount(rate, t):
    return 1.0 / (rate * t).exp()


def annuity(rate, times):
    total = aadc.idouble(0.0)
    for t in times:
        total = total + discount(rate, t)
    return total


f = aadc.Functions()
f.start_recording(trace=True)

r = aadc.idouble(0.04)
a_r = r.mark_as_input()
a_pv = annuity(r, [1.0, 2.0, 3.0, 4.0, 5.0]).mark_as_output()

f.stop_recording()

report = f.trace_report(outputs={a_pv: "annuity"})

# The report is long -- section 6 embeds whole source files -- so pull out the
# counters rather than printing all of it. Match the summary TABLE rows only:
# because the report embeds the source it cites, a plain substring search also
# matches this script's own text.
for line in report.splitlines():
    if line.startswith("|") and any(k in line for k in (
            "tape entries", "source attribution", "active-to-passive")):
        print(line.rstrip())

print("\nper-function index (trace_toc), the 'Functions, by share' table:")
toc = f.trace_toc()
rows = [l for l in str(toc).splitlines() if l.startswith("|")]
for line in rows[:5]:
    print("   ", line)

# Checks: nothing was frozen, `discount` ran once per cash flow, and the traced kernel replays the right PV.
ws = f.create_workspace()
ws.set_val(a_r, 0.05)
ws.forward()
pv = sum(1.0 / __import__("math").exp(0.05 * t) for t in [1.0, 2.0, 3.0, 4.0, 5.0])
discount_row = [l for l in rows if l.startswith("| `discount`")]
ok = ("| active-to-passive SITES | 0 |" in report and len(discount_row) == 1
      and discount_row[0].split("|")[5].strip() == "5" and abs(ws.val(a_pv) - pv) < 1e-14)
print("\nno frozen operation; discount() ran 5 times; replayed PV matches (1e-14):", "yes" if ok else "NO")

print("""
Two things an agent can do with this that it cannot do by reading source:

  * ATTRIBUTE. Every operation names the function that emitted it, so "which
    code computed this number" has an answer that does not depend on guessing
    which branch ran.
  * BOUND. trace_toc() gives [begin, end) operation ranges per function, so
    "how much of this calculation is this function responsible for" is a
    measurement rather than an impression.""")
