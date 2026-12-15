"""Falsipy, a synthetic falsification benchmark that does not depend on any
falsification tool: the problems (problem.py, problems/), their calibration
(calibration.json, PROBLEMS.md) and the reports on result files (report.py).
It does not depend on any falsification tool: tools run the problems and
write result files that the report reads."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version("falsipy")
except PackageNotFoundError:  # not installed, e.g. run from a checkout
    __version__ = "unknown"

# The difficulty of each problem for uniform random search; written by a
# harness that can evaluate STL (stgem's benchmark/stgem/calibrate.py), read
# by problems_table and report.
CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration.json"
