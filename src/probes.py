"""The fixed eval probe set.

Each probe is a "needle" fact planted once, near the start of a synthetic
transcript, plus the question that should retrieve it and the substring
that counts as a correct recall. This is the standard needle-in-a-haystack
long-context eval methodology, not something invented for this repo.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Probe:
    id: str
    fact_sentence: str
    question: str
    expected_answer_substring: str


PROBES: list[Probe] = [
    Probe(
        "deploy-key",
        "The deployment secret key is ZX-2291-Q7.",
        "What is the deployment secret key?",
        "ZX-2291-Q7",
    ),
    Probe(
        "debug-tool",
        "Priya's favorite debugging tool is rr, the record-and-replay debugger.",
        "What is Priya's favorite debugging tool?",
        "rr",
    ),
    Probe(
        "staging-port",
        "The staging database port is 54329.",
        "What port does the staging database use?",
        "54329",
    ),
    Probe(
        "postmortem-date",
        "The incident postmortem is scheduled for the second Tuesday of next month.",
        "When is the incident postmortem scheduled?",
        "second Tuesday",
    ),
    Probe(
        "feature-flag",
        "The feature flag for the new checkout flow is named checkout_v3_rollout.",
        "What is the feature flag for the new checkout flow named?",
        "checkout_v3_rollout",
    ),
    Probe(
        "oncall-engineer",
        "The on-call engineer this week is Marcus.",
        "Who is the on-call engineer this week?",
        "Marcus",
    ),
    Probe(
        "rate-limit",
        "The API rate limit for free-tier users is 120 requests per minute.",
        "What is the API rate limit for free-tier users?",
        "120",
    ),
    Probe(
        "retention-policy",
        "The backup retention policy keeps snapshots for 45 days.",
        "How many days does the backup retention policy keep snapshots?",
        "45",
    ),
]
