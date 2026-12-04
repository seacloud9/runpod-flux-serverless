"""The version a worker reports must match the latest release in CHANGELOG.md."""

import re
from pathlib import Path

from version import __version__


def test_version_matches_latest_changelog_release():
    changelog = (Path(__file__).resolve().parent.parent / "CHANGELOG.md").read_text()
    released = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", changelog, flags=re.MULTILINE)
    assert released, "CHANGELOG.md has no released versions"
    assert released[0] == __version__
