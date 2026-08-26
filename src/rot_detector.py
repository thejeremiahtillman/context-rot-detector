"""Finds the point where accuracy sustainably drops below a threshold,
rather than firing on a single noisy dip that later recovers.
"""

from __future__ import annotations


def detect_rot_point(results: list[dict], threshold: float = 0.75) -> float | None:
    """`results` must be sorted by depth ascending, each a dict with at
    least 'depth' and 'accuracy'. Returns the depth of the first point
    where accuracy is below `threshold` AND the mean accuracy of every
    depth from there onward also stays below `threshold` (a sustained
    drop) — or None if accuracy never sustainably drops below threshold.
    """
    n = len(results)
    for i in range(n):
        remaining = [r["accuracy"] for r in results[i:]]
        sustained_mean = sum(remaining) / len(remaining)
        if results[i]["accuracy"] < threshold and sustained_mean < threshold:
            return results[i]["depth"]
    return None
