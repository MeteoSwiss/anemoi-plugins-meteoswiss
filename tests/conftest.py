"""Test configuration."""

import os
from pathlib import Path

# Import anemoi-transform's filter registry before this package, as anemoi-inference
# does: its first import loads every plugin entry point, and if that happens while
# anemoi_plugins_meteoswiss.transform.filters is still being imported, this
# package's own entries are recorded as errors and cannot be created by name.
import anemoi.transform.filters  # noqa: F401
import pytest


@pytest.fixture
def hostname():
    return os.environ.get("CLUSTER_NAME") or os.uname().nodename


@pytest.fixture
def data_dir() -> Path:
    """Path to the test data directory."""
    # TODO: tests use a template file with an empty data section
    # we have to set up proper tests with real data
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    return out
