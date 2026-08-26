"""Runs the probe set against a model at increasing context depths."""

from __future__ import annotations

from .models import Model
from .probes import Probe
from .transcript import build_transcript, token_count


def run_eval(
    model: Model,
    probes: list[Probe],
    depths: list[int],
    trials_per_depth: int = 5,
    seed: int = 0,
) -> list[dict]:
    """For each requested depth, builds a transcript at (approximately)
    that depth, asks every probe question `trials_per_depth` times, and
    records the fraction answered correctly.
    """
    results = []
    for depth in depths:
        correct = 0
        total = 0
        actual_depths = []
        for trial in range(trials_per_depth):
            transcript = build_transcript(probes, depth, seed=seed * 1000 + trial)
            actual_depths.append(token_count(transcript))
            for probe in probes:
                response = model.answer(transcript, probe.question)
                total += 1
                if probe.expected_answer_substring.lower() in response.lower():
                    correct += 1
        results.append(
            {
                "requested_depth": depth,
                "depth": sum(actual_depths) / len(actual_depths),
                "accuracy": correct / total if total else 0.0,
                "n": total,
            }
        )
    return results
