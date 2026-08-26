from src.probes import PROBES
from src.transcript import build_transcript, token_count


def test_transcript_reaches_approximately_target_depth():
    text = build_transcript(PROBES, target_tokens=3000, seed=1)
    assert token_count(text) >= 3000
    # filler turns are added in whole chunks, so it can overshoot a bit,
    # but shouldn't overshoot by more than one turn's worth by a wide margin
    assert token_count(text) < 3000 + 500


def test_all_needle_facts_are_present_verbatim():
    text = build_transcript(PROBES, target_tokens=10000, seed=2)
    for probe in PROBES:
        assert probe.fact_sentence in text


def test_same_seed_is_deterministic():
    a = build_transcript(PROBES, target_tokens=5000, seed=7)
    b = build_transcript(PROBES, target_tokens=5000, seed=7)
    assert a == b
