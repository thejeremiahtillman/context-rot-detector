from src.rot_detector import detect_rot_point


def test_monotonic_decay_is_detected():
    results = [
        {"depth": 1000, "accuracy": 0.95},
        {"depth": 5000, "accuracy": 0.90},
        {"depth": 10000, "accuracy": 0.60},
        {"depth": 15000, "accuracy": 0.40},
        {"depth": 20000, "accuracy": 0.20},
    ]
    assert detect_rot_point(results, threshold=0.75) == 10000


def test_single_noisy_dip_that_recovers_is_not_flagged():
    results = [
        {"depth": 1000, "accuracy": 0.95},
        {"depth": 5000, "accuracy": 0.60},  # noisy dip
        {"depth": 10000, "accuracy": 0.92},  # recovers
        {"depth": 15000, "accuracy": 0.90},
    ]
    assert detect_rot_point(results, threshold=0.75) is None


def test_never_drops_returns_none():
    results = [
        {"depth": d, "accuracy": 0.9}
        for d in (1000, 5000, 10000, 20000)
    ]
    assert detect_rot_point(results, threshold=0.75) is None


def test_always_below_threshold_flags_first_depth():
    results = [
        {"depth": 1000, "accuracy": 0.5},
        {"depth": 5000, "accuracy": 0.4},
    ]
    assert detect_rot_point(results, threshold=0.75) == 1000
