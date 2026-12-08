"""Tests for seizure.eval.chance (Task 2.3), including Snyder et al.'s worked example."""

from __future__ import annotations

import math

import numpy as np
import pytest

from seizure.eval.chance import (
    SurrogateStream,
    chance_sensitivity,
    chance_test,
    sample_times,
    snyder_rate,
    surrogate_test,
)

# Decision D27 (O3): the spec's rounded figures are met within 0.001.
SNYDER_TOLERANCE = 0.001


def ref_binomial_tail(n: int, total: int, prob: float) -> float:
    return sum(
        math.comb(total, k) * prob**k * (1 - prob) ** (total - k) for k in range(n, total + 1)
    )


def test_snyder_worked_example() -> None:
    # τw0 = 1/60 h (sph), τw = 1.5 h (sph + sop), ρ = 0.265, N = 5, n = 3.
    sph_h, sop_h = 1 / 60, 1.5 - 1 / 60
    result = chance_test(5, 3, 0.265, sph_h, sop_h)
    assert result.rate_per_h == pytest.approx(0.205, abs=SNYDER_TOLERANCE)
    assert result.chance_sensitivity == pytest.approx(0.263, abs=SNYDER_TOLERANCE)
    assert result.p_value == pytest.approx(0.118, abs=SNYDER_TOLERANCE)
    assert result.ioc == pytest.approx(3 / 5 - result.chance_sensitivity)


def test_the_formula_as_written() -> None:
    sph_h, sop_h, tiw = 0.25, 0.75, 0.3
    rate = -math.log(1 - tiw) / (sph_h + sop_h)
    expected = 1 - math.exp(-rate * (sph_h + sop_h) + (1 - math.exp(-rate * sph_h)))
    assert snyder_rate(tiw, sph_h, sop_h) == pytest.approx(rate, rel=1e-12)
    assert chance_sensitivity(tiw, sph_h, sop_h) == pytest.approx(expected, rel=1e-12)


def test_without_an_sph_chance_equals_time_in_warning() -> None:
    for tiw in (0.0, 0.01, 0.2, 0.7):
        assert chance_sensitivity(tiw, 0.0, 0.5) == pytest.approx(tiw, abs=1e-12)


def test_no_warning_and_constant_warning() -> None:
    assert chance_sensitivity(0.0, 5 / 60, 25 / 60) == 0.0
    assert chance_test(4, 0, 0.0, 5 / 60, 25 / 60).p_value == 1.0
    assert chance_sensitivity(1.0, 5 / 60, 25 / 60) == 1.0
    assert math.isinf(snyder_rate(1.0, 5 / 60, 25 / 60))
    assert chance_test(4, 4, 1.0, 5 / 60, 25 / 60).p_value == pytest.approx(1.0)


def test_chance_rises_with_time_in_warning() -> None:
    values = [chance_sensitivity(t, 5 / 60, 25 / 60) for t in np.linspace(0, 0.99, 50)]
    assert all(b > a for a, b in zip(values, values[1:], strict=False))


@pytest.mark.parametrize("total", [1, 3, 8, 25])
def test_p_is_the_binomial_tail(total: int) -> None:
    for n in range(total + 1):
        for tiw in (0.01, 0.1, 0.4):
            chance = chance_sensitivity(tiw, 5 / 60, 25 / 60)
            p = chance_test(total, n, tiw, 5 / 60, 25 / 60).p_value
            assert p == pytest.approx(ref_binomial_tail(n, total, chance), rel=1e-9, abs=1e-15)


def test_the_chance_test_checks_its_input() -> None:
    with pytest.raises(ValueError, match="predicted"):
        chance_test(0, 0, 0.1, 0.1, 0.4)
    with pytest.raises(ValueError, match="predicted"):
        chance_test(3, 4, 0.1, 0.1, 0.4)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        chance_test(3, 1, 1.2, 0.1, 0.4)


# -- surrogates --------------------------------------------------------------------------


def test_sampled_times_are_uniform_over_the_intervals(rng: np.random.Generator) -> None:
    starts, ends = np.array([0.0, 100.0, 1000.0]), np.array([10.0, 130.0, 1060.0])
    times = sample_times(starts, ends, (100_000,), rng)
    inside = [(times >= a) & (times < b) for a, b in zip(starts, ends, strict=True)]
    assert np.all(np.any(inside, axis=0))
    shares = [float(np.mean(m)) for m in inside]
    assert shares == pytest.approx([0.1, 0.3, 0.6], abs=0.01)
    with pytest.raises(ValueError, match="positive"):
        sample_times(np.array([5.0]), np.array([5.0]), (3,), rng)


def test_well_placed_alarms_beat_their_surrogates(rng: np.random.Generator) -> None:
    # Five 10 h streams, each with one alarm 15 min before its seizure.
    streams = [SurrogateStream((18_000.0 - 900.0,), (0.0,), (36_000.0,), 1) for _ in range(5)]
    p = surrogate_test(streams, 5, 999, 300.0, 1500.0, rng)
    # A random onset falls in the 25 min prediction window with probability 25/600.
    assert p == pytest.approx(1 / 1000)


def test_alarms_everywhere_never_beat_their_surrogates(rng: np.random.Generator) -> None:
    # Alarms every 10 min predict any onset, so every surrogate does as well.
    alarms = tuple(np.arange(0.0, 36_000.0, 600.0).tolist())
    streams = [SurrogateStream(alarms, (1800.0,), (36_000.0,), 2)]
    assert surrogate_test(streams, 2, 200, 300.0, 1500.0, rng) == 1.0


def test_surrogate_p_values_under_the_null_are_roughly_uniform(rng: np.random.Generator) -> None:
    # With onsets placed at random, the surrogate p-value is about uniform.
    p_values = []
    for _ in range(300):
        alarms = tuple(np.sort(rng.uniform(0, 36_000, size=6)).tolist())
        onset = float(rng.uniform(0, 36_000))
        observed = int(any(a + 300.0 <= onset <= a + 1800.0 for a in alarms))
        stream = SurrogateStream(alarms, (0.0,), (36_000.0,), 1)
        p_values.append(surrogate_test([stream], observed, 99, 300.0, 1500.0, rng))
    assert np.mean(np.array(p_values) <= 0.05) <= 0.1


def test_surrogates_are_reproducible_with_a_seed() -> None:
    streams = [SurrogateStream((100.0, 5000.0), (0.0,), (20_000.0,), 1)]
    first = surrogate_test(streams, 1, 500, 300.0, 1500.0, np.random.default_rng(7))
    again = surrogate_test(streams, 1, 500, 300.0, 1500.0, np.random.default_rng(7))
    assert first == again
    with pytest.raises(ValueError, match="at least one"):
        surrogate_test(streams, 1, 0, 300.0, 1500.0, np.random.default_rng(7))
