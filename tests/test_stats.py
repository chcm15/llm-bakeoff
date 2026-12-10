import random
import statistics

import pytest

from bakeoff.stats import derive_seed, paired_bootstrap, percentile


def test_percentile_matches_linear_interpolation():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == pytest.approx(5.5)
    assert percentile(values, 95) == pytest.approx(9.55)
    assert percentile(values, 0) == 1
    assert percentile(values, 100) == 10
    assert percentile([7.0], 95) == 7.0


def test_constant_difference_gives_a_degenerate_interval():
    a = [0.9, 0.7, 0.5, 0.8]
    b = [x - 0.1 for x in a]
    result = paired_bootstrap(a, b, samples=500, seed=1)
    assert result.mean == pytest.approx(0.1)
    assert result.low == pytest.approx(0.1)
    assert result.high == pytest.approx(0.1)


def test_identical_models_have_zero_difference():
    a = [0.2, 0.9, 0.4, 1.0]
    result = paired_bootstrap(a, list(a), samples=500, seed=1)
    assert (result.mean, result.low, result.high) == (0.0, 0.0, 0.0)


def test_interval_matches_normal_theory_for_a_known_sample():
    # 100 differences of +1 and -1: mean 0, standard error close to 0.1.
    diffs = [1.0, -1.0] * 50
    result = paired_bootstrap(diffs, [0.0] * 100, samples=4000, seed=7)
    assert result.mean == 0.0
    assert result.low == pytest.approx(-0.196, abs=0.03)
    assert result.high == pytest.approx(0.196, abs=0.03)


def test_pairing_removes_case_difficulty():
    # Case difficulty varies a lot, but model a is always 0.05 better.
    rng = random.Random(3)
    difficulty = [rng.uniform(0.2, 0.9) for _ in range(40)]
    a = [d + 0.05 for d in difficulty]
    b = difficulty
    paired = paired_bootstrap(a, b, samples=1000, seed=1)
    assert paired.low > 0  # paired test sees the difference

    # An unpaired comparison of the two means would not.
    se = (statistics.variance(a) / len(a) + statistics.variance(b) / len(b)) ** 0.5
    assert 0.05 - 1.96 * se < 0


def test_bootstrap_is_deterministic_for_a_seed():
    a, b = [0.1, 0.5, 0.9, 0.3], [0.2, 0.4, 0.6, 0.6]
    assert paired_bootstrap(a, b, seed=5) == paired_bootstrap(a, b, seed=5)


def test_bootstrap_rejects_unpaired_input():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])


def test_derive_seed_is_stable():
    assert derive_seed(42, "troca-01", 0) == derive_seed(42, "troca-01", 0)
    assert derive_seed(42, "troca-01", 0) != derive_seed(42, "troca-01", 1)
