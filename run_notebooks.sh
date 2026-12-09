#!/usr/bin/env bash
# Execute the notebooks headless (no GPU needed); any error cell fails the run.
#   ./run_notebooks.sh             execute copies in a temporary directory (the repo is not touched)
#   ./run_notebooks.sh --inplace   execute in place and store the outputs (to refresh them)
# Needs: pip install nbconvert ipykernel scipy matplotlib   (in the environment that has aadc)
#        + aadc-quantlib QuantLib==1.38 pandas for notebooks/ql-irs-gpu (skipped without them)
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
case "$PY" in */*) PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")" ;; esac   # the script cd's
NBS="notebooks/forward-jacobian/fj_0*_learn.ipynb notebooks/loop-regression/loop_regression_learn.ipynb"
# The QuantLib/GPU notebook also runs on a CPU-only machine; include it when aadc-quantlib is installed.
if "$PY" -c "import aadc_quantlib, QuantLib, pandas" 2>/dev/null; then
  NBS="$NBS notebooks/ql-irs-gpu/aadc_ql_irs_gpu.ipynb"
fi
inplace=0; [ "${1:-}" = "--inplace" ] && inplace=1
rc=0
for nb in $NBS; do
  printf '%-64s ' "$nb"
  dir=$(dirname "$nb"); base=$(basename "$nb")
  if [ $inplace = 1 ]; then
    out=$(cd "$dir" && "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 "$base" 2>&1); code=$?
  else
    tmp=$(mktemp -d)
    cp -r "$dir"/. "$tmp"/
    out=$(cd "$tmp" && "$PY" -m jupyter nbconvert --to notebook --execute --inplace \
          --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600 "$base" 2>&1); code=$?
    rm -rf "$tmp"
  fi
  if [ $code -eq 0 ]; then echo OK; else echo FAIL; printf '%s\n' "$out" | tail -15; rc=1; fi
done
exit $rc
