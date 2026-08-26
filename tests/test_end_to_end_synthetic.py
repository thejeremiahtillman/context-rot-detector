from src.harness import run_eval
from src.models import SyntheticDecayModel
from src.probes import PROBES
from src.rot_detector import detect_rot_point


def test_pipeline_detects_the_injected_decay_point():
    decay_start = 8000
    decay_span = 15000
    model = SyntheticDecayModel(PROBES, decay_start=decay_start, decay_span=decay_span, seed=42)

    depths = [1000, 4000, 8000, 12000, 16000, 20000, 25000, 30000]
    results = run_eval(model, PROBES, depths, trials_per_depth=10, seed=1)

    rot_point = detect_rot_point(results, threshold=0.75)

    assert rot_point is not None
    # With `trials_per_depth=10` (80 samples per depth) the measured rot
    # point should land near where accuracy actually crosses 0.75 given
    # the injected linear decay — not exactly at decay_start, since the
    # curve is still at base_accuracy there and only crosses the
    # threshold partway into the decay span.
    expected_crossing = decay_start + decay_span * (0.95 - 0.75) / (0.95 - 0.05)
    assert abs(rot_point - expected_crossing) < 6000


def test_accuracy_is_high_before_decay_and_low_after():
    model = SyntheticDecayModel(PROBES, decay_start=8000, decay_span=15000, seed=42)
    depths = [1000, 30000]
    results = run_eval(model, PROBES, depths, trials_per_depth=10, seed=1)

    before, after = results
    assert before["accuracy"] > 0.8
    assert after["accuracy"] < 0.3
