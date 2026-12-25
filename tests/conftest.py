import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repository root, before any test imports from it

from forecaster import record  # noqa: E402


@pytest.fixture(autouse=True)
def _record_in_a_temporary_folder(tmp_path, monkeypatch):
    """No test may write to the repository's own status/ folder."""
    monkeypatch.setattr(record, "STATUS_DIR", tmp_path / "status-under-test")
