"""Leading seizures, scorability, window labels and patient inclusion (SPEC.md, Task 1.5, R5).

All times are seconds on the case timeline (:mod:`seizure.data.timeline`).

- A seizure is *leading* if its onset is at least ``labels.leading_gap_min`` after the
  offset of every earlier seizure. The first seizure is always leading.
- A leading seizure is *scorable* if at least 80% of its preictal span
  ``[onset - sph - sop, onset - sph]`` is covered by recorded segments that have all
  configured channels.
- A window is *preictal* (label 1) if it lies wholly inside the preictal span of a
  scorable leading seizure, *interictal* (label 0) if it lies at least
  ``labels.interictal_margin_h`` from every seizure's ``[onset, offset]``, and *excluded*
  (label -1) otherwise. Windows always come from one segment, so windows touching a
  gap never exist. A window that overlaps any seizure is never preictal (R5: ictal data
  is excluded); with the default config this cannot happen anyway.
- A case is *included* if it has at least ``min_leading_seizures`` scorable leading
  seizures and ``min_interictal_h`` interictal hours, and at most
  ``max_seizures_per_day`` seizures per recorded day.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from seizure.config import Config
from seizure.data.timeline import Seizure, Timeline

__all__ = [
    "EXCLUDED",
    "INTERICTAL",
    "PREICTAL",
    "SCORABLE_MIN_COVERAGE",
    "Inclusion",
    "LabelParams",
    "SeizureLabels",
    "coverage",
    "decide_inclusion",
    "label_windows",
    "leading_flags",
    "preictal_span",
    "seizure_labels",
]

PREICTAL, INTERICTAL, EXCLUDED = 1, 0, -1

#: Task 1.5: a leading seizure is scorable if at least this share of its preictal span
#: is recorded with every configured channel. The spec states it in the task text, not
#: in default.yaml (docs/decisions.md).
SCORABLE_MIN_COVERAGE = 0.8


@dataclass(frozen=True)
class LabelParams:
    """The ``labels`` section of the config, in seconds where it is a duration."""

    sph_s: float
    sop_s: float
    leading_gap_s: float
    interictal_margin_s: float
    min_leading_seizures: int
    min_interictal_h: float
    max_seizures_per_day: float

    @classmethod
    def from_config(cls, cfg: Config) -> LabelParams:
        lab = cfg.labels
        return cls(
            sph_s=lab.sph_min * 60.0,
            sop_s=lab.sop_min * 60.0,
            leading_gap_s=lab.leading_gap_min * 60.0,
            interictal_margin_s=lab.interictal_margin_h * 3600.0,
            min_leading_seizures=lab.min_leading_seizures,
            min_interictal_h=float(lab.min_interictal_h),
            max_seizures_per_day=float(lab.max_seizures_per_day),
        )


@dataclass(frozen=True)
class SeizureLabels:
    """Per-seizure flags, in the order of ``Timeline.seizures``."""

    leading: tuple[bool, ...]
    coverage: tuple[float, ...]  # recorded share of the preictal span
    scorable: tuple[bool, ...]  # leading and covered enough

    @property
    def scorable_ids(self) -> list[int]:
        return [i for i, ok in enumerate(self.scorable) if ok]


@dataclass(frozen=True)
class Inclusion:
    included: bool
    reasons: tuple[str, ...]  # why the case is excluded; empty when included
    seizures_per_day: float


def leading_flags(seizures: Sequence[Seizure], leading_gap_s: float) -> list[bool]:
    """Leading seizures: onset at least ``leading_gap_s`` after every earlier offset."""
    flags = []
    latest_offset = None
    for seizure in seizures:
        flags.append(latest_offset is None or seizure.onset_s - latest_offset >= leading_gap_s)
        latest_offset = (
            seizure.offset_s if latest_offset is None else max(latest_offset, seizure.offset_s)
        )
    return flags


def preictal_span(onset_s: float, params: LabelParams) -> tuple[float, float]:
    """``[onset - sph - sop, onset - sph]``."""
    return onset_s - params.sph_s - params.sop_s, onset_s - params.sph_s


def coverage(start: float, end: float, intervals: Sequence[tuple[float, float]]) -> float:
    """Share of ``[start, end]`` covered by non-overlapping ``intervals``."""
    if end <= start:
        return 0.0
    covered = sum(max(0.0, min(end, b) - max(start, a)) for a, b in intervals)
    return covered / (end - start)


def seizure_labels(timeline: Timeline, params: LabelParams) -> SeizureLabels:
    usable = [
        (seg.start_s, timeline.seg_end(i)) for i, seg in enumerate(timeline.segments) if seg.usable
    ]
    leading = leading_flags(timeline.seizures, params.leading_gap_s)
    covered = [coverage(*preictal_span(z.onset_s, params), usable) for z in timeline.seizures]
    scorable = [
        lead and share >= SCORABLE_MIN_COVERAGE - 1e-12
        for lead, share in zip(leading, covered, strict=True)
    ]
    return SeizureLabels(tuple(leading), tuple(covered), tuple(scorable))


def label_windows(
    t_start: np.ndarray,
    t_end: np.ndarray,
    seizures: Sequence[Seizure],
    flags: SeizureLabels,
    params: LabelParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Label windows ``[t_start, t_end)`` of one segment.

    Returns ``(label, seizure_id)``: label 1, 0 or -1, and for preictal windows the index
    of their seizure in ``seizures`` (-1 otherwise).
    """
    t_start = np.asarray(t_start, dtype=np.float64)
    t_end = np.asarray(t_end, dtype=np.float64)
    interictal = np.ones(t_start.shape, dtype=bool)
    touches_seizure = np.zeros(t_start.shape, dtype=bool)
    preictal_id = np.full(t_start.shape, -1, dtype=np.int32)
    margin = params.interictal_margin_s
    for index, seizure in enumerate(seizures):
        interictal &= (t_end <= seizure.onset_s - margin) | (t_start >= seizure.offset_s + margin)
        touches_seizure |= (t_start < seizure.offset_s) & (t_end > seizure.onset_s)
        if flags.scorable[index]:
            lo, hi = preictal_span(seizure.onset_s, params)
            inside = (t_start >= lo) & (t_end <= hi) & (preictal_id < 0)
            preictal_id[inside] = index
    preictal = (preictal_id >= 0) & ~touches_seizure
    label = np.full(t_start.shape, EXCLUDED, dtype=np.int8)
    label[interictal] = INTERICTAL
    label[preictal] = PREICTAL
    seizure_id = np.where(preictal, preictal_id, -1).astype(np.int32)
    return label, seizure_id


def decide_inclusion(
    n_scorable: int,
    interictal_h: float,
    n_seizures: int,
    recorded_s: float,
    params: LabelParams,
) -> Inclusion:
    """Task 1.5 patient inclusion; every failed rule is listed as a reason."""
    days = recorded_s / 86_400.0
    per_day = n_seizures / days if days > 0 else float("inf")
    reasons = []
    if n_scorable < params.min_leading_seizures:
        reasons.append(
            f"{n_scorable} scorable leading seizure(s), fewer than {params.min_leading_seizures}"
        )
    if interictal_h < params.min_interictal_h:
        reasons.append(
            f"{interictal_h:.2f} interictal hours, fewer than {params.min_interictal_h:g}"
        )
    if per_day > params.max_seizures_per_day:
        reasons.append(
            f"{per_day:.1f} seizures per recorded day, more than {params.max_seizures_per_day:g}"
        )
    return Inclusion(not reasons, tuple(reasons), per_day)
