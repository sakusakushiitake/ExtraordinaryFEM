"""R1 (SiH4/Ar CoupledDriver) audit helpers for the regression tests.

Both helpers recompute the independent R1 checks from the current fields.
Unlike ``r1_audit.audit`` they do not write warnings, stats or metadata, so a
test may perturb a shared fixture, recheck it and restore it.
"""
from extraordinaryfem.r1_audit import _checks


def r1_checks(result):
    """{check: passed} of a result."""
    return _checks(result)[0]


def r1_states(result):
    """{check: "passed" | "failed" | "missing"}. Missing evidence (absent or
    unreadable inputs) is neither a pass nor a numerical failure."""
    ok, missing = _checks(result)
    return {k: "missing" if k in missing else "passed" if v else "failed" for k, v in ok.items()}
