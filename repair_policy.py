"""Versioned changes for new DuckDB attempts only. No change to the original pilot."""
import os

VERSION = "native-repair-v2"
ADE_MIN_TEST_SECONDS = 300
ADE_MIN_SETUP_SECONDS = 420
SWE_MIN_STARTUP_SECONDS = 180
SWE_MIN_INTERRUPT_SECONDS = 10
PRICE_TASK = "dbt-price-elasticity"
PRICE_PROJECT = "/app/dbt_project"


def enabled():
    return (os.getenv("ELT_EVAL_PROFILE") == "pilot1" and
            os.getenv("ELT_EVAL_REPAIRS") == VERSION)
