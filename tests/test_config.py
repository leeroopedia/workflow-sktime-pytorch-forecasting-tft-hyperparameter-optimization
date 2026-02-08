"""Smoke tests for configuration loading."""

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils.config import load_config


def test_load_default_config():
    config = load_config(_PROJECT_ROOT / "config" / "default.yaml")
    assert "data" in config
    assert "search_space" in config
    assert "optimization" in config
    assert "output" in config


def test_load_missing_config():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")
