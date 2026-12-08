"""Chance comparison (SPEC.md, Task 2.3), following Snyder et al. 2008.

A random predictor that spends the same share of time in warning, ρ, as the method
under test is modelled as a Poisson alarm process with rate λ:

- τw = sph + sop and τw0 = sph, in hours; λ = -ln(1 - ρ) / τw;
- chance sensitivity = 1 - exp(-λ·τw + (1 - exp(-λ·τw0))), exactly as the spec writes it
  (decision D27);
- p = P(X ≥ n) for X ~ Binomial(N, chance sensitivity), one-sided for better than
  chance; IoC = sensitivity - chance sensitivity.

The optional surrogate test (``evaluation.surrogates > 0``) keeps the alarms and moves
each scored onset to a uniformly random time in its own test stream, many times over. Its
p-value is the share of surrogates whose sensitivity reaches the observed one, counting
the observation itself: ``(1 + hits) / (1 + surrogates)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from seizure.eval.events import predicted_onsets

__all__ = [
    "ChanceResult",
    "SurrogateStream",
    "chance_sensitivity",
    "chance_test",
    "sample_times",
    "snyder_rate",
    "surrogate_test",
]


@dataclass(frozen=True)
class ChanceResult:
    rate_per_h: float  # λ
    chance_sensitivity: float
    p_value: float
    ioc: float  # improvement over chance: sensitivity - chance sensitivity


@dataclass(frozen=True)
class SurrogateStream:
    """What the surrogate test needs from one test stream."""

    alarm_times: tuple[float, ...]
    starts: tuple[float, ...]  # test time as disjoint intervals in time order
    ends: tuple[float, ...]
    n_seizures: int  # scored seizures, each moved to a random time per surrogate


def snyder_rate(tiw: float, sph_h: float, sop_h: float) -> float:
    """λ = -ln(1 - ρ) / τw, per hour; infinite when ρ = 1."""
    _check_tiw(tiw)
    if tiw >= 1.0:
        return math.inf
    return -math.log1p(-tiw) / (sph_h + sop_h)


def chance_sensitivity(tiw: float, sph_h: float, sop_h: float) -> float:
    """``1 - exp(-λ·τw + (1 - exp(-λ·τw0)))`` with τw = sph + sop and τw0 = sph, in hours."""
    rate = snyder_rate(tiw, sph_h, sop_h)
    if math.isinf(rate):
        return 1.0
    return 1.0 - math.exp(-rate * (sph_h + sop_h) + (1.0 - math.exp(-rate * sph_h)))


def chance_test(
    n_seizures: int, n_predicted: int, tiw: float, sph_h: float, sop_h: float
) -> ChanceResult:
    """Snyder's comparison of ``n_predicted`` of ``n_seizures`` with chance at time in warning ρ."""
    if n_seizures < 1 or not 0 <= n_predicted <= n_seizures:
        raise ValueError(f"need 0 <= predicted ({n_predicted}) <= seizures ({n_seizures}), >= 1")
    chance = chance_sensitivity(tiw, sph_h, sop_h)
    return ChanceResult(
        rate_per_h=snyder_rate(tiw, sph_h, sop_h),
        chance_sensitivity=chance,
        p_value=float(binom.sf(n_predicted - 1, n_seizures, chance)),
        ioc=n_predicted / n_seizures - chance,
    )


def sample_times(
    starts: np.ndarray, ends: np.ndarray, size: tuple[int, ...], rng: np.random.Generator
) -> np.ndarray:
    """Times drawn uniformly over the disjoint intervals ``[starts, ends)``."""
    starts = np.asarray(starts, dtype=np.float64)
    lengths = np.asarray(ends, dtype=np.float64) - starts
    if starts.size == 0 or np.any(lengths < 0) or lengths.sum() <= 0:
        raise ValueError("need intervals with positive total length")
    before = np.concatenate(([0.0], np.cumsum(lengths)))
    u = rng.uniform(0.0, before[-1], size=size)
    k = np.clip(np.searchsorted(before, u, side="right") - 1, 0, starts.size - 1)
    return starts[k] + (u - before[k])


def surrogate_test(
    streams: Sequence[SurrogateStream],
    n_predicted: int,
    n_surrogates: int,
    sph_s: float,
    sop_s: float,
    rng: np.random.Generator,
) -> float:
    """Surrogate p-value for ``n_predicted`` seizures predicted over ``streams``."""
    if n_surrogates < 1:
        raise ValueError("the surrogate test needs at least one surrogate")
    hits = np.zeros(n_surrogates, dtype=np.int64)
    for stream in streams:
        if stream.n_seizures == 0:
            continue
        onsets = sample_times(
            np.asarray(stream.starts),
            np.asarray(stream.ends),
            (n_surrogates, stream.n_seizures),
            rng,
        )
        found = predicted_onsets(np.asarray(stream.alarm_times), onsets.ravel(), sph_s, sop_s)
        hits += found.reshape(n_surrogates, stream.n_seizures).sum(axis=1)
    return float((1 + np.count_nonzero(hits >= n_predicted)) / (1 + n_surrogates))


def _check_tiw(tiw: float) -> None:
    if not 0.0 <= tiw <= 1.0:
        raise ValueError(f"time in warning must lie in [0, 1], got {tiw}")
