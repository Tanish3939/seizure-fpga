"""Log band-power features for the baseline (SPEC.md, Task 2.5).

Per window and channel: remove the window's mean, estimate the power spectral density
with Welch's method and sum it over each band, times the bin width; the feature is the
natural log of that power. The bands 0.5-4, 4-8, 8-13, 13-30 and 30-40 Hz give 20
features for 4 channels, channel by channel: feature ``c * 5 + b`` is band b of channel c.

Welch uses Hann segments of :data:`WELCH_NPERSEG` samples with half overlap and removes
each segment's mean (SciPy's defaults), giving a one-sided density in counts²/Hz. Band
``[lo, hi)`` takes the bins at frequencies ``lo <= f < hi``. Power below
:data:`POWER_FLOOR` (a flat channel) is raised to it so the log stays finite. Decision
D33 in ``docs/decisions.md`` records these choices.

Windows come from the raw int16 caches of Phase 1 (``<interim>/<case>/raw/<file>.npy``,
shape ``(channels, samples)``), in the counts of the case's common scale (N2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import welch

from seizure.data.timeline import Timeline

__all__ = [
    "BANDS_HZ",
    "POWER_FLOOR",
    "WELCH_NPERSEG",
    "band_power",
    "case_features",
    "n_features",
]

#: Task 2.5's bands, in Hz.
BANDS_HZ: tuple[tuple[float, float], ...] = (
    (0.5, 4.0),
    (4.0, 8.0),
    (8.0, 13.0),
    (13.0, 30.0),
    (30.0, 40.0),
)
#: Welch segment length in samples: 1 s at 256 Hz, three half-overlapping segments per
#: 2 s window and 1 Hz bins (decision D33).
WELCH_NPERSEG = 256
#: Smallest band power in counts², so a flat channel gives log(1e-6) rather than -inf.
POWER_FLOOR = 1e-6
#: Windows processed at a time, to bound memory.
CHUNK_WINDOWS = 4096


def n_features(n_channels: int) -> int:
    return n_channels * len(BANDS_HZ)


def band_power(windows: np.ndarray, fs: float) -> np.ndarray:
    """Log band power of ``windows`` shaped ``(n, channels, samples)``: ``(n, channels * 5)``."""
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected windows shaped (n, channels, samples), got {x.shape}")
    x = x - x.mean(axis=-1, keepdims=True)
    freqs, psd = welch(x, fs=fs, nperseg=min(WELCH_NPERSEG, x.shape[-1]), axis=-1)
    width = freqs[1] - freqs[0]
    bands = []
    for lo, hi in BANDS_HZ:
        inside = (freqs >= lo) & (freqs < hi)
        if not inside.any():
            raise ValueError(f"no frequency bin falls in {lo}-{hi} Hz at fs = {fs} Hz")
        bands.append(psd[..., inside].sum(axis=-1) * width)
    power = np.stack(bands, axis=-1)  # (n, channels, bands)
    return np.log(np.maximum(power, POWER_FLOOR)).reshape(x.shape[0], -1)


def case_features(
    train_windows: np.ndarray,
    eval_stream: np.ndarray,
    timeline: Timeline,
    raw_dir: Path,
    window_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Features of every row of both window tables of one case.

    Each file's raw cache is read once; a window that both tables hold (same file and
    start sample) is computed once.
    """
    n_channels = len(timeline.channels)
    width = n_features(n_channels)
    out_train = np.empty((train_windows.size, width), dtype=np.float64)
    out_stream = np.empty((eval_stream.size, width), dtype=np.float64)
    segments = np.union1d(np.unique(train_windows["seg_idx"]), np.unique(eval_stream["seg_idx"]))
    for seg in segments.tolist():
        rows_t = np.flatnonzero(train_windows["seg_idx"] == seg)
        rows_s = np.flatnonzero(eval_stream["seg_idx"] == seg)
        starts_t = train_windows["start_sample"][rows_t]
        starts_s = eval_stream["start_sample"][rows_s]
        starts = np.union1d(starts_t, starts_s)
        raw = np.load(timeline.cache_path(raw_dir, seg), mmap_mode="r", allow_pickle=False)
        if raw.dtype != np.int16 or raw.ndim != 2 or raw.shape[0] != n_channels:
            raise ValueError(
                f"{timeline.cache_path(raw_dir, seg)}: expected int16 shaped "
                f"({n_channels}, samples), got {raw.dtype} {raw.shape}"
            )
        if starts.size and int(starts[-1]) + window_samples > raw.shape[1]:
            raise ValueError(f"{timeline.cache_path(raw_dir, seg)}: windows run past the cache")
        features = np.empty((starts.size, width), dtype=np.float64)
        offsets = np.arange(window_samples)
        for lo in range(0, starts.size, CHUNK_WINDOWS):
            part = starts[lo : lo + CHUNK_WINDOWS]
            windows = np.asarray(raw[:, part[:, None] + offsets]).transpose(1, 0, 2)
            features[lo : lo + part.size] = band_power(windows, timeline.fs)
        out_train[rows_t] = features[np.searchsorted(starts, starts_t)]
        out_stream[rows_s] = features[np.searchsorted(starts, starts_s)]
    return out_train, out_stream
