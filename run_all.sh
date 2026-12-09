#!/usr/bin/env bash
# Run every example. An example FAILS when it exits non-zero, when one of its
# self-checks fails, or when it has none: every self-check prints a line with the
# word "yes" or "NO", so any output line containing the word NO fails the run,
# and so does an example that prints neither.
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")" ;; esac
EX=$(ls examples/*.py)
# The QuantLib examples need aadc-quantlib (pip install -r requirements-optional.txt); without it they are skipped.
if "$PY" -c "import aadc_quantlib, QuantLib" 2>/dev/null; then
  EX="$EX $(ls examples/quantlib/[!_]*.py)"
else
  echo "examples/quantlib/*.py                SKIPPED (aadc-quantlib not installed)"
fi
rc=0
for f in $EX; do
  printf '%-36s ' "$f"
  out=$(timeout 300 "$PY" "$f" 2>&1); code=$?
  failed=$(printf '%s\n' "$out" | grep -E '(^|[[:space:]])NO([[:space:]]|$)')
  checks=$(printf '%s\n' "$out" | grep -cE '(^|[[:space:]])(yes|NO)([[:space:]]|$)')
  if [ $code -ne 0 ]; then
    echo "FAIL (exit $code)"; printf '%s\n' "$out" | tail -5; rc=1
  elif [ -n "$failed" ]; then
    echo "FAIL (self-check)"; printf '%s\n' "$failed"; rc=1
  elif [ "$checks" -eq 0 ]; then
    echo "FAIL (no self-check line)"; rc=1
  else
    echo OK
  fi
done
exit $rc
