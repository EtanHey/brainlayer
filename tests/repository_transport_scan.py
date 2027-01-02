"""One transport scan of this repository, shared by the tests that check it against the closed policy.

The scan reads every source file and takes seconds. ``check_policy`` and ``render`` still run in full;
only their call to ``inventory`` for this repository gets the shared result.
"""

import copy
import functools
from pathlib import Path
from unittest import mock

from scripts import retirement_inventory, retirement_policy_generate

ROOT = Path(__file__).resolve().parents[1]
_scan = retirement_inventory.inventory


@functools.cache
def _shared():
    return _scan(ROOT)


def repository_inventory(root=ROOT):
    assert root == ROOT, "the shared scan covers only this repository"
    return copy.deepcopy(_shared())


def repository_policy_report():
    with mock.patch.object(retirement_inventory, "inventory", repository_inventory):
        return retirement_inventory.check_policy(ROOT)


def rendered_repository_policy():
    with mock.patch.object(retirement_policy_generate, "inventory", repository_inventory):
        return retirement_policy_generate.render(ROOT)
