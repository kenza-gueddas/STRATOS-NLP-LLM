"""Portable process-memory measurement (``resource`` does not exist on Windows)."""

from __future__ import annotations

import sys
from typing import Optional

try:  # Unix only
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

try:  # optional, cross-platform
    import psutil
except ImportError:  # pragma: no cover - psutil not installed
    psutil = None


def peak_memory_mb() -> Optional[float]:
    """Peak (or, failing that, current) resident memory of this process in MB.

    Order of preference: ``resource`` peak RSS (Linux reports KiB, macOS bytes), then
    ``psutil`` (peak working set on Windows, current RSS elsewhere). Returns ``None`` when
    neither is available, so callers can record "unavailable" instead of failing.
    """
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    if psutil is not None:
        info = psutil.Process().memory_info()
        return getattr(info, "peak_wset", info.rss) / (1024 * 1024)
    return None
