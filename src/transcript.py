"""Builds synthetic agent-session transcripts of controllable token length,
with a fixed set of needle facts planted once near the start and unrelated
filler conversation padding the rest.
"""

from __future__ import annotations

import random

import tiktoken

from .probes import Probe

_ENCODING = tiktoken.get_encoding("cl100k_base")

_FILLER_TOPICS = [
    "We should double check the retry backoff on the payment webhook handler before shipping.",
    "The flaky test in the auth suite turned out to be a timezone assumption in the fixture.",
    "Someone should update the onboarding doc, it still references the old dashboard layout.",
    "The bundle size crept up again after the last dependency bump, worth auditing.",
    "Customer support flagged three tickets about the CSV export truncating long rows.",
    "The staging cluster needs a node pool resize before the load test on Thursday.",
    "There's a lint rule disagreement between the frontend and backend teams' configs.",
    "The changelog generator missed a squash-merged PR again, might need a different heuristic.",
    "Someone left a debug print statement in the checkout controller from last sprint.",
    "The design review pushed back on the empty-state illustration, wants something simpler.",
    "We should revisit the pagination cursor format before more clients depend on it.",
    "The nightly job runner silently swallowed an exception last week, needs better alerting.",
    "A contractor asked about the code style guide for the new microservice repo.",
    "The metrics dashboard is missing a breakdown by region, product asked for it twice now.",
    "There's disagreement about whether the cache TTL should be configurable per tenant.",
]


def token_count(text: str) -> int:
    return len(_ENCODING.encode(text))


def _filler_turn(rng: random.Random) -> str:
    topic = rng.choice(_FILLER_TOPICS)
    return f"User: {topic}\nAssistant: Noted, I'll look into that and follow up.\n"


def build_transcript(probes: list[Probe], target_tokens: int, seed: int = 0) -> str:
    """Plants every probe's fact once near the start, then appends filler
    turns (deterministically, given `seed`) until the transcript reaches
    approximately `target_tokens` tokens (cl100k_base encoding)."""
    rng = random.Random(seed)

    header = "User: Let's start today's session.\nAssistant: Sounds good, here's the current state:\n"
    for probe in probes:
        header += f"Assistant: Note — {probe.fact_sentence}\n"

    chunks = [header]
    running_tokens = token_count(header)
    while running_tokens < target_tokens:
        turn = _filler_turn(rng)
        chunks.append(turn)
        running_tokens += token_count(turn)

    return "".join(chunks)
