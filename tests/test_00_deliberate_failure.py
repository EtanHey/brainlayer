"""Scratch commit: shows on GitHub that one failing test in one part turns the required checks red. Reverted next."""

import os


def test_deliberate_failure_on_github_only():
    assert not os.environ.get("GITHUB_ACTIONS"), "deliberate failure to prove the joined check"
