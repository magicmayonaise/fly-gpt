"""Shared test isolation."""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_ncbi_env(monkeypatch, tmp_path):
    """Keep a developer's NCBI_* variables and any ./.env out of every test."""
    for name in list(os.environ):
        if name.upper().startswith("NCBI_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
