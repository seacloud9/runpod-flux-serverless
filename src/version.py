"""Worker release version, returned as ``worker_version`` in every successful response.

Runpod builds this worker from GitHub releases. Bump this together with CHANGELOG.md when cutting a release, so a
single job shows which build an endpoint is serving. ``tests/test_version.py`` checks that the two agree.
"""

__version__ = "0.2.0"
