"""Versioned changes for new DuckDB attempts only. No change to the original pilot."""
import os

VERSION = "native-repair-v1"
ADE_MIN_TEST_SECONDS = 300


def enabled():
    return (os.getenv("ELT_EVAL_PROFILE") == "pilot1" and
            os.getenv("ELT_EVAL_REPAIRS") == VERSION)
