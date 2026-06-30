"""Shared pytest fixtures for the football analysis test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import PipelineConfig


@pytest.fixture(scope="session")
def default_config() -> PipelineConfig:
    return PipelineConfig()


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent
