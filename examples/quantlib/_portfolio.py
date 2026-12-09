"""The OIS portfolio of ois_swap_risk.py, written once for both QuantLib builds.

`portfolio_npv(ql, forecast, spread)` takes the QuantLib module as an argument: `aadc_quantlib` (recorded by aadc)
or the standard `QuantLib` wheel (plain doubles, the reference).

Run as a script, it is the reference: it imports only the standard QuantLib and prices the (forecast, spread)
pairs it reads as JSON on stdin. The reference runs in its own process because aadc-quantlib 1.38.10 and the standard
QuantLib wheel cannot both create interest-rate indexes in one process: the process then aborts at exit.
"""
import json
import subprocess
import sys

PILLARS_M = [0, 1, 3, 6, 12, 18, 24, 36, 60, 84, 120, 144]                    # curve pillars, months
FORECAST = [0.0190, 0.0195, 0.0200, 0.0210, 0.0220, 0.0230, 0.0240, 0.0250, 0.0265, 0.0275, 0.0285, 0.0290]
SPREAD = -0.0010                                                               # discount = forecast + spread
SWAPS = [(2, 0.0230, 10e6), (5, 0.0255, -25e6), (7, 0.0270, 15e6), (10, 0.0280, 5e6)]  # years, fixed, nominal


def portfolio_npv(ql, forecast, spread):
    today = ql.Date(30, 11, 2026)
    ql.Settings.instance().evaluationDate = today
    dates = [today + ql.Period(m, ql.Months) for m in PILLARS_M]
    forecast_curve = ql.YieldTermStructureHandle(ql.ZeroCurve(dates, list(forecast), ql.Actual365Fixed()))
    discount_curve = ql.YieldTermStructureHandle(
        ql.ZeroCurve(dates, [r + spread for r in forecast], ql.Actual365Fixed()))
    engine = ql.DiscountingSwapEngine(discount_curve)
    total = 0.0
    for years, fixed, nominal in SWAPS:
        swap = ql.MakeOIS(ql.Period(years, ql.Years), ql.Estr(forecast_curve), fixed, nominal=nominal)
        swap.setPricingEngine(engine)
        total = total + swap.NPV()
    return total


def plain_quantlib_npvs(cases):
    """NPVs from the standard QuantLib wheel, in a separate Python process. cases: [(forecast, spread), ...]"""
    out = subprocess.run([sys.executable, __file__], input=json.dumps(cases), capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout)


if __name__ == "__main__":
    import QuantLib
    print(json.dumps([portfolio_npv(QuantLib, f, s) for f, s in json.load(sys.stdin)]))
