"""Smoke test: the examples run on the installed aadc wheel."""
import pathlib
import subprocess
import sys

import aadc

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_version_is_2x():
    assert aadc.__version__.split(".")[0] == "2", aadc.__version__


def test_first_example_runs():
    r = subprocess.run([sys.executable, "examples/01_first_derivative.py"],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
