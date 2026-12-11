"""Configuration schema, loader and hash (SPEC.md, "Configuration").

Every tunable number lives in ``configs/default.yaml``. This module mirrors that
file with pydantic models that reject unknown keys, applies experiment files and
``--set key=value`` overrides, and hashes the resolved config so every result can
record exactly what produced it (R12).

Experiment files under ``configs/experiments/`` hold only the keys they change and
name their parent with ``extends:``, resolved relative to the file. Mappings are
merged key by key; lists and scalars are replaced whole.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

# The channel counts, head size and layer stacks of N9 and H4 live in the golden package:
# one table for the models, the blob and the hardware parameters.
from seizure.golden.arch import ALLOWED_N_CHANNELS, HEAD_CHANNELS, HEAD_LENGTH, VARIANT_LAYERS

__all__ = [
    "ALLOWED_N_CHANNELS",
    "LATER_KEYS",
    "VARIANT_LAYERS",
    "Config",
    "ConfigError",
    "canonical_json",
    "config_hash",
    "config_hashes",
    "config_to_dict",
    "conv_out_len",
    "dump_config",
    "hash_matches",
    "layer_lengths",
    "load_config",
]

EXTENDS_KEY = "extends"

PosInt = Annotated[int, Field(gt=0)]
NonNegInt = Annotated[int, Field(ge=0)]
PosFloat = Annotated[float, Field(gt=0)]
NonNegFloat = Annotated[float, Field(ge=0)]
OpenUnit = Annotated[float, Field(gt=0, lt=1)]
NonEmptyStr = Annotated[str, Field(min_length=1)]


class ConfigError(ValueError):
    """An invalid config file, experiment chain or ``--set`` override."""


class _Section(BaseModel):
    """Base for every config section: unknown keys fail and values are read-only."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsCfg(_Section):
    raw_chbmit: NonEmptyStr
    raw_siena: NonEmptyStr
    interim: NonEmptyStr
    processed: NonEmptyStr
    results: NonEmptyStr
    vectors: NonEmptyStr


class DataCfg(_Section):
    dataset: Literal["chbmit", "siena"]
    fs: PosInt
    channels: tuple[NonEmptyStr, ...]
    cases: Literal["all"] | tuple[NonEmptyStr, ...]
    window_s: PosFloat
    train_hop_s: PosFloat
    eval_hop_s: PosFloat

    @field_validator("channels")
    @classmethod
    def _check_channels(cls, channels: tuple[str, ...]) -> tuple[str, ...]:
        if len(channels) not in ALLOWED_N_CHANNELS:
            raise ValueError(
                f"needs {', '.join(map(str, ALLOWED_N_CHANNELS))} channels (H1), "
                f"got {len(channels)}"
            )
        for name in channels:
            parts = name.strip().split("-")
            if len(parts) != 2 or not all(parts):
                raise ValueError(f"{name!r} is not a bipolar name like 'FP1-F7'")
        folded = [name.strip().upper() for name in channels]
        if len(set(folded)) != len(folded):
            raise ValueError("channel names repeat (they are matched case-insensitively)")
        return channels

    @field_validator("cases")
    @classmethod
    def _check_cases(cls, cases: str | tuple[str, ...]) -> str | tuple[str, ...]:
        if isinstance(cases, tuple):
            if not cases:
                raise ValueError("an explicit case list must not be empty")
            if len(set(cases)) != len(cases):
                raise ValueError("case names repeat")
        return cases

    @property
    def window_samples(self) -> int:
        return round(self.window_s * self.fs)

    @property
    def train_hop_samples(self) -> int:
        return round(self.train_hop_s * self.fs)

    @property
    def eval_hop_samples(self) -> int:
        return round(self.eval_hop_s * self.fs)


class LabelsCfg(_Section):
    sph_min: NonNegInt
    sop_min: PosInt
    leading_gap_min: PosInt
    interictal_margin_h: PosFloat
    min_leading_seizures: PosInt
    min_interictal_h: PosFloat
    max_seizures_per_day: PosFloat


class SplitsCfg(_Section):
    scheme: Literal["loso"]
    val_tail_fraction: OpenUnit
    same_subject_groups: tuple[tuple[NonEmptyStr, ...], ...]
    boundary_buffer_min: NonNegInt  # Task 1.7: drop train/val windows this close to a test block

    @field_validator("same_subject_groups")
    @classmethod
    def _check_groups(cls, groups: tuple[tuple[str, ...], ...]) -> tuple[tuple[str, ...], ...]:
        seen: set[str] = set()
        for group in groups:
            if len(group) < 2:
                raise ValueError(f"group {list(group)} needs at least two cases")
            for case in group:
                if case in seen:
                    raise ValueError(f"case {case} appears in more than one group or twice")
                seen.add(case)
        return groups


class FilterCfg(_Section):
    notch_hz: PosFloat
    notch_q: PosFloat
    bandpass_hz: tuple[PosFloat, PosFloat]
    bandpass_order: PosInt
    coef_frac_bits: PosInt
    state_frac_bits: PosInt
    state_bits: PosInt
    settle_s: NonNegFloat

    @field_validator("bandpass_hz")
    @classmethod
    def _check_band(cls, band: tuple[float, float]) -> tuple[float, float]:
        if not band[0] < band[1]:
            raise ValueError(f"low edge {band[0]} must be below high edge {band[1]}")
        return band


class LayerCfg(_Section):
    out: PosInt
    k: PosInt
    stride: PosInt
    dilation: PosInt
    pool: PosInt

    @property
    def pad(self) -> int:
        """'Same' padding, ``dil × (k - 1) / 2`` (N5)."""
        return self.dilation * (self.k - 1) // 2

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return (self.out, self.k, self.stride, self.dilation, self.pool)


class ModelCfg(_Section):
    variant: Literal["v0", "v1", "v2"]
    padding: Literal["same"]
    layers: tuple[LayerCfg, ...]
    head: Literal["logit_difference"]

    @model_validator(mode="after")
    def _layers_match_variant(self) -> ModelCfg:
        actual = tuple(layer.as_tuple() for layer in self.layers)
        expected = VARIANT_LAYERS[self.variant]
        if actual != expected:
            raise ValueError(
                f"model.layers {list(actual)} are not variant {self.variant} "
                f"{list(expected)} (N9). "
                f"Switch variants with --config configs/experiments/model_{self.variant}.yaml, "
                "which sets the variant and its layers together"
            )
        return self


class QuantCfg(_Section):
    weight_bits: Annotated[int, Field(ge=2, le=8)]
    act_bits: Annotated[int, Field(ge=2, le=8)]
    bias_bits: Annotated[int, Field(ge=8, le=32)]
    scales: Literal["power_of_two"]
    granularity: Literal["per_tensor"]
    rounding: Literal["half_up"]
    input_shift: Literal["auto"] | Annotated[int, Field(ge=0, le=15)]


class AugmentCfg(_Section):
    amplitude_scale: tuple[PosFloat, PosFloat]
    time_shift_samples: NonNegInt

    @field_validator("amplitude_scale")
    @classmethod
    def _check_scale(cls, scale: tuple[float, float]) -> tuple[float, float]:
        if scale[0] > scale[1]:
            raise ValueError(f"lower bound {scale[0]} exceeds upper bound {scale[1]}")
        return scale


class TrainCfg(_Section):
    optimizer: Literal["adamw"]
    lr: PosFloat
    weight_decay: NonNegFloat
    batch_size: PosInt
    epochs_fp32: PosInt
    early_stop_patience: PosInt
    class_balance: Literal["weighted_sampler"]
    augment: AugmentCfg
    epochs_qat: PosInt
    lr_qat: PosFloat


class AlarmsCfg(_Section):
    smooth_windows: PosInt
    threshold_mode: Literal["target_fpr"]
    target_fpr_per_h: PosFloat
    refractory: Literal["sph_plus_sop"]


class EvaluationCfg(_Section):
    chance_test: Literal["snyder"]
    alpha: OpenUnit
    surrogates: NonNegInt


class PersonalizeCfg(_Section):
    base_model: Literal["cross_patient"]
    adabn: bool
    finetune_layers: Annotated[
        tuple[Literal["fc", "conv3", "conv3_affine"], ...], Field(min_length=1)
    ]
    min_seizures_for_finetune: NonNegInt
    calib_minutes: PosFloat
    adabn_minutes: PosFloat
    ft_after_seizures: Annotated[tuple[PosInt, ...], Field(min_length=1)]
    ft_epochs: PosInt
    ft_lr: PosFloat
    ft_qat_epochs: PosInt
    base_epoch_windows: PosInt
    fc_l2: PosFloat

    @model_validator(mode="after")
    def _checks(self) -> PersonalizeCfg:
        if self.adabn_minutes > self.calib_minutes:
            raise ValueError(
                f"personalize.adabn_minutes ({self.adabn_minutes}) exceeds "
                f"personalize.calib_minutes ({self.calib_minutes}); AdaBN uses the start of "
                "the calibration period"
            )
        after = self.ft_after_seizures
        if list(after) != sorted(set(after)):
            raise ValueError(f"personalize.ft_after_seizures must increase strictly, got {after}")
        if after[0] < self.min_seizures_for_finetune:
            raise ValueError(
                f"personalize.ft_after_seizures starts at {after[0]}, below "
                f"personalize.min_seizures_for_finetune ({self.min_seizures_for_finetune})"
            )
        if len(set(self.finetune_layers)) != len(self.finetune_layers):
            raise ValueError(f"personalize.finetune_layers repeats a layer: {self.finetune_layers}")
        return self


class HwCfg(_Section):
    board: Literal["pynq-z2"]
    part: NonEmptyStr
    clock_mhz: PosFloat
    mac_parallel: PosInt
    max_channels: PosInt
    window_samples: PosInt
    # Vivado's default, or the spec's second timing contingency (Phase 8, D82).
    impl_strategy: Literal["Vivado Implementation Defaults", "Performance_Explore"]


class BoardCfg(_Section):
    host: NonEmptyStr
    user: NonEmptyStr
    deploy_dir: NonEmptyStr


class Config(_Section):
    """The resolved project configuration. Mirrors ``configs/default.yaml`` key for key."""

    seed: NonNegInt
    paths: PathsCfg
    data: DataCfg
    labels: LabelsCfg
    splits: SplitsCfg
    filter: FilterCfg
    model: ModelCfg
    quant: QuantCfg
    train: TrainCfg
    alarms: AlarmsCfg
    evaluation: EvaluationCfg
    personalize: PersonalizeCfg
    hw: HwCfg
    board: BoardCfg

    @model_validator(mode="after")
    def _cross_checks(self) -> Config:
        fs = self.data.fs
        for key, seconds in (
            ("data.window_s", self.data.window_s),
            ("data.train_hop_s", self.data.train_hop_s),
            ("data.eval_hop_s", self.data.eval_hop_s),
        ):
            samples = seconds * fs
            if abs(samples - round(samples)) > 1e-9:
                raise ValueError(f"{key} × data.fs = {samples} is not a whole number of samples")
        if self.data.window_samples != self.hw.window_samples:
            raise ValueError(
                f"data.window_s × data.fs = {self.data.window_samples} samples but "
                f"hw.window_samples = {self.hw.window_samples}"
            )
        if len(self.data.channels) > self.hw.max_channels:
            raise ValueError(
                f"{len(self.data.channels)} channels exceed "
                f"hw.max_channels = {self.hw.max_channels}"
            )
        hop = self.data.eval_hop_s
        for key, minutes, least in (
            ("personalize.calib_minutes", self.personalize.calib_minutes, 1),
            ("personalize.adabn_minutes", self.personalize.adabn_minutes, 2),
        ):
            windows = minutes * 60.0 / hop
            if abs(windows - round(windows)) > 1e-9 or round(windows) < least:
                raise ValueError(
                    f"{key} × 60 / data.eval_hop_s = {windows} must be a whole number of "
                    f"evaluation windows, at least {least}"
                )
        last = max(self.personalize.ft_after_seizures)
        if last >= self.labels.min_leading_seizures:
            raise ValueError(
                f"personalize.ft_after_seizures reaches seizure {last}, but an included patient "
                f"may have only labels.min_leading_seizures = {self.labels.min_leading_seizures} "
                "leading seizures, which leaves no test block after it"
            )
        nyquist = fs / 2
        if self.filter.bandpass_hz[1] >= nyquist or self.filter.notch_hz >= nyquist:
            raise ValueError(f"filter frequencies must stay below Nyquist ({nyquist} Hz)")
        final_len = layer_lengths(self.hw.window_samples, self.model.layers)[-1]
        if self.model.layers[-1].out != HEAD_CHANNELS or final_len != HEAD_LENGTH:
            raise ValueError(
                f"conv3 must give {HEAD_CHANNELS} channels × {HEAD_LENGTH} samples (N6), "
                f"got {self.model.layers[-1].out} × {final_len}"
            )
        return self

    @property
    def n_channels(self) -> int:
        return len(self.data.channels)

    @property
    def settle_samples(self) -> int:
        """Samples after a filter reset before outputs count: ``filter.settle_s`` at ``data.fs``."""
        return round(self.filter.settle_s * self.data.fs)

    @property
    def refractory_s(self) -> float:
        """Alarm refractory period, ``(sph + sop) × 60`` seconds (Task 2.1)."""
        return float((self.labels.sph_min + self.labels.sop_min) * 60)


def conv_out_len(length: int, layer: LayerCfg) -> int:
    """Output length of one convolution with 'same' padding, before pooling (N5)."""
    span = layer.dilation * (layer.k - 1)
    return (length + 2 * layer.pad - span - 1) // layer.stride + 1


def layer_lengths(window_samples: int, layers: Sequence[LayerCfg]) -> list[int]:
    """Time length after each layer, pooling included (pooling drops any remainder, N5)."""
    lengths = []
    length = window_samples
    for layer in layers:
        length = conv_out_len(length, layer) // layer.pool
        lengths.append(length)
    return lengths


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> Config:
    """Load a config file, follow its ``extends`` chain, apply overrides and validate.

    ``overrides`` are ``"section.key=value"`` strings; the value is parsed as YAML, so
    ``data.channels=[FP1-F7,F7-T7]`` gives a list. Integer path parts index lists, for
    example ``model.layers.0.k=7``. Unknown keys raise :class:`ConfigError`, whether
    they come from a file or an override.
    """
    if isinstance(overrides, str):
        raise TypeError("overrides must be a sequence of 'key=value' strings, not one string")
    tree = _resolve(Path(path), ())
    for item in overrides:
        _apply_override(tree, item)
    try:
        return Config.model_validate(tree)
    except ValidationError as exc:
        raise ConfigError(f"invalid config {path}:\n{exc}") from exc


def config_to_dict(cfg: Config) -> dict[str, Any]:
    """Plain JSON-compatible dict of the resolved config."""
    return cfg.model_dump(mode="json")


def dump_config(cfg: Config) -> str:
    """YAML text that :func:`load_config` reads back to an equal config."""
    return yaml.safe_dump(config_to_dict(cfg), sort_keys=False, default_flow_style=None)


#: Keys added to the config after earlier phases recorded results with it, oldest first,
#: as ``(phase, section, keys)`` (decision D63). No earlier phase reads them, so a result
#: an earlier phase made with a config recorded the hash of that config without them.
LATER_KEYS: tuple[tuple[int, str, tuple[str, ...]], ...] = (
    (
        6,
        "personalize",
        (
            "calib_minutes",
            "adabn_minutes",
            "ft_after_seizures",
            "ft_epochs",
            "ft_lr",
            "ft_qat_epochs",
            "base_epoch_windows",
            "fc_l2",
        ),
    ),
    (8, "hw", ("impl_strategy",)),
)


def _canonical(tree: dict[str, Any]) -> str:
    return json.dumps(
        tree, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def canonical_json(cfg: Config) -> str:
    """Canonical JSON form: sorted keys, no whitespace, ASCII only."""
    return _canonical(config_to_dict(cfg))


def config_hash(cfg: Config) -> str:
    """SHA-256 of the canonical JSON; stored with every result (R12)."""
    return hashlib.sha256(canonical_json(cfg).encode("ascii")).hexdigest()


def config_hashes(cfg: Config) -> tuple[str, ...]:
    """:func:`config_hash` of ``cfg``, then the hash of ``cfg`` without the keys of each
    later phase in :data:`LATER_KEYS`, the latest phase's removed first: every hash that a
    result made with ``cfg`` can have recorded, by whichever phase made it (D63)."""
    tree = config_to_dict(cfg)
    hashes = [config_hash(cfg)]
    for _, section, keys in reversed(LATER_KEYS):
        tree = {**tree, section: {k: v for k, v in tree[section].items() if k not in keys}}
        hashes.append(hashlib.sha256(_canonical(tree).encode("ascii")).hexdigest())
    return tuple(hashes)


def hash_matches(recorded: object, cfg: Config) -> bool:
    """Whether a result that recorded the config hash ``recorded`` was made with ``cfg``,
    by the current phase or by an earlier one before later phases added keys (D63)."""
    return isinstance(recorded, str) and recorded in config_hashes(cfg)


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must hold a mapping at the top level")
    return data


def _resolve(path: Path, chain: tuple[Path, ...]) -> dict[str, Any]:
    path = path.resolve()
    if path in chain:
        loop = " -> ".join(str(p) for p in (*chain, path))
        raise ConfigError(f"config files extend each other in a loop: {loop}")
    data = _read_mapping(path)
    parent = data.pop(EXTENDS_KEY, None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent:
        raise ConfigError(f"{path}: '{EXTENDS_KEY}' must be a relative or absolute file path")
    return _deep_merge(_resolve(path.parent / parent, (*chain, path)), data)


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_override(tree: dict[str, Any], item: str) -> None:
    key, sep, text = item.partition("=")
    key = key.strip()
    if not sep or not key:
        raise ConfigError(f"override {item!r} must look like section.key=value")
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"override {item!r}: value is not valid YAML: {exc}") from exc
    parts = key.split(".")
    node: Any = tree
    for depth, part in enumerate(parts):
        here = ".".join(parts[: depth + 1])
        last = depth == len(parts) - 1
        if isinstance(node, dict):
            if part not in node:
                raise ConfigError(f"unknown config key '{here}' in override {item!r}")
            if last:
                node[part] = value
            else:
                node = node[part]
        elif isinstance(node, list):
            if not part.isdigit() or int(part) >= len(node):
                raise ConfigError(f"'{here}' is not a valid list index in override {item!r}")
            if last:
                node[int(part)] = value
            else:
                node = node[int(part)]
        else:
            raise ConfigError(f"'{here}' goes below a plain value in override {item!r}")
