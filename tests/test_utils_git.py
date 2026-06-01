"""Smoke test for ``rpnr.utils.git.repo_git_sha``.

Cannot pin the exact SHA (CI/git-state-dependent), but can pin:
- it returns a non-empty hex-ish string when run inside a git repo
- it returns "unknown" when pointed at a non-git directory (never raises)
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rpnr.utils.git import repo_git_sha


class RepoGitShaTests(unittest.TestCase):
    def test_returns_unknown_for_non_git_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual("unknown", repo_git_sha(Path(tmpdir)))

    def test_returns_hexish_string_for_self_repo(self) -> None:
        sha = repo_git_sha()
        self.assertNotEqual("unknown", sha)
        self.assertGreaterEqual(len(sha), 7)
        # SHA chars are 0-9a-f only.
        self.assertTrue(all(c in "0123456789abcdef" for c in sha.lower()))


if __name__ == "__main__":
    unittest.main()
