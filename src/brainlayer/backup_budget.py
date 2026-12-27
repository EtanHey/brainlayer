"""How long a backup phase is expected to take, readable without importing the backup itself.

The schedule needs these numbers to tell whether a snapshot still fits before midnight. Taking them
from `backup_daily` made everything that reads a schedule import the whole backup, and the CLI with it.
"""

from __future__ import annotations

import logging
import math
import os

LOG = logging.getLogger(__name__)

# The calendar kills at its budget; the backup's own deadline must fire this much earlier so its
# supervisor (SIGALRM, 10 s grace, SIGKILL) can still write the BackupTimeoutError receipt.
SNAPSHOT_RECEIPT_RESERVE_SECONDS = 60


def setting(name: str, default: float, *, zero_ok: bool = False) -> float:
    """A backup setting. A typo in one must not stop every backup, so it logs and uses the default."""
    raw = os.environ.get(name)
    if raw is None:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and (value > 0 or (zero_ok and value == 0)):
        return value
    LOG.warning("%s=%r is not a %s number; using %g", name, raw, "nonnegative" if zero_ok else "positive", default)
    return float(default)


def expected_phase_seconds(phase: str | None = None) -> float:
    phase = phase or os.environ.get("BRAINLAYER_BACKUP_PHASE", "all")
    defaults = {"snapshot": 2400, "upload": 1800, "all": 4200}
    if phase not in defaults:
        raise ValueError("backup phase must be all, snapshot, or upload")
    return setting(f"BRAINLAYER_BACKUP_HEAVY_EXPECTED_{phase.upper()}_SECONDS", defaults[phase])
