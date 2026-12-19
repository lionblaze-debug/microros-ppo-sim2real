"""Unified authorized acceptance counts; task physics and metrics are unchanged."""
from __future__ import annotations

CAPTURE_PERCENT = 80
COLLISION_PERCENT = 20
STOP_MAX = .20
POLICY_VERSION = "v2.7-unified-80-20"


def gate_counts(episodes: int, stage: int | None = None, kind: str = "confirmation") -> tuple[int, int]:
    n = int(episodes)
    if n <= 0:
        raise ValueError("episodes must be positive")
    if stage is not None and int(stage) not in range(8):
        raise ValueError(f"unsupported stage: {stage}")
    exact = {64: (52, 12), 128: (103, 25), 200: (160, 40)}
    return exact.get(n, ((CAPTURE_PERCENT * n + 99) // 100,
                         COLLISION_PERCENT * n // 100))


def minimum_captures(episodes: int, stage: int | None = None, kind: str = "confirmation") -> int:
    return gate_counts(episodes, stage, kind)[0]


def maximum_collisions(episodes: int, stage: int | None = None, kind: str = "confirmation") -> int:
    return gate_counts(episodes, stage, kind)[1]


def passes_counts(summary: dict, episodes: int, stage: int | None = None, kind: str = "confirmation") -> bool:
    captures_min, collisions_max = gate_counts(episodes, stage, kind)
    return (int(summary.get("episodes", -1)) == int(episodes)
            and int(summary.get("captures", -1)) >= captures_min
            and int(summary.get("collisions", 10**9)) <= collisions_max
            and float(summary.get("stopped_fraction", 1.0)) < STOP_MAX)
