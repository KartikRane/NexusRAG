"""Verify that uv installs the src-layout distribution and its package."""

from importlib.metadata import version

import nexus_rag


def test_installed_package_imports() -> None:
    assert nexus_rag.__name__ == "nexus_rag"
    assert version("nexus-rag") == "0.1.0"
