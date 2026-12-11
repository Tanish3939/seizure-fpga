"""Tests for seizure.config: schema, loader, overrides and hash (Phase 0 tasks 3-4, acceptance)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from seizure.config import (
    LATER_KEYS,
    VARIANT_LAYERS,
    Config,
    ConfigError,
    canonical_json,
    config_hash,
    config_hashes,
    config_to_dict,
    dump_config,
    hash_matches,
    layer_lengths,
    load_config,
)

EXPERIMENTS = (
    "model_v0.yaml",
    "model_v2.yaml",
    "ch8.yaml",
    "sop15.yaml",
    "external_data.yaml",
    "external_v0.yaml",
    "external_v2.yaml",
    "external_ch8.yaml",
)

#: Keys that later phases of the spec add to default.yaml (Task 1.7 adds
#: splits.boundary_buffer_min; Phase 6 adds personalize keys). Each phase adds its
#: keys here when it lands, so the comparison with SPEC.md stays exact. The last three
#: personalize keys are tunables that decision D63 adds for Phase 6, and
#: hw.impl_strategy one that D82 adds for Phase 8's timing contingency (all tunables
#: live in default.yaml).
SPEC_ADDITIONS: dict[str, dict] = {
    "splits": {"boundary_buffer_min": 10},
    "personalize": {
        "calib_minutes": 60,
        "adabn_minutes": 15,
        "ft_after_seizures": [1, 2],
        "ft_epochs": 20,
        "ft_lr": 5.0e-4,
        "ft_qat_epochs": 3,
        "base_epoch_windows": 100000,
        "fc_l2": 1.0e-2,
    },
    "hw": {"impl_strategy": "Vivado Implementation Defaults"},  # Phase 8 (D82)
}


@pytest.fixture(scope="module")
def default_cfg(default_config_path: Path) -> Config:
    return load_config(default_config_path)


def _write(tmp_path: Path, name: str, data: dict | str) -> Path:
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data), encoding="utf-8")
    return path


def _spec_yaml_block(repo_root: Path) -> dict:
    spec = (repo_root / "SPEC.md").read_text(encoding="utf-8")
    section = spec.split("\n## Configuration\n", 1)[1]
    match = re.search(r"```yaml\n(.*?)```", section, re.DOTALL)
    assert match, "SPEC.md has no yaml block under '## Configuration'"
    return yaml.safe_load(match.group(1))


def test_default_yaml_is_exactly_the_spec(repo_root: Path, default_config_path: Path) -> None:
    spec = _spec_yaml_block(repo_root)
    for section, keys in SPEC_ADDITIONS.items():
        spec[section].update(keys)
    ours = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    assert ours == spec


def test_default_loads_with_spec_values(default_cfg: Config) -> None:
    assert default_cfg.seed == 1234
    assert default_cfg.data.channels == ("FP1-F7", "F7-T7", "FP2-F8", "F8-T8")
    assert default_cfg.data.cases == "all"
    assert default_cfg.model.variant == "v1"
    assert tuple(layer.as_tuple() for layer in default_cfg.model.layers) == VARIANT_LAYERS["v1"]
    assert default_cfg.quant.input_shift == "auto"
    assert default_cfg.splits.same_subject_groups == (("chb01", "chb21"),)
    assert default_cfg.filter.bandpass_hz == (0.5, 40.0)
    assert default_cfg.train.lr == pytest.approx(1.0e-3)
    assert default_cfg.hw.part == "xc7z020clg400-1"


def test_derived_values(default_cfg: Config) -> None:
    assert default_cfg.n_channels == 4
    assert default_cfg.data.window_samples == 512
    assert default_cfg.data.train_hop_samples == 256
    assert default_cfg.data.eval_hop_samples == 512
    assert default_cfg.settle_samples == 30 * 256
    assert default_cfg.refractory_s == 1800.0
    assert [layer.pad for layer in default_cfg.model.layers] == [3, 2, 8]


@pytest.mark.parametrize("variant", sorted(VARIANT_LAYERS))
def test_layer_lengths_match_n9(repo_root: Path, variant: str) -> None:
    path = (
        repo_root
        / "configs"
        / ("default.yaml" if variant == "v1" else f"experiments/model_{variant}.yaml")
    )
    cfg = load_config(path)
    # N9: pool 16x128 -> pool 32x32 -> conv3 32x32 for every variant.
    assert layer_lengths(512, cfg.model.layers) == [128, 32, 32]


def test_round_trip(default_cfg: Config, tmp_path: Path) -> None:
    path = _write(tmp_path, "dumped.yaml", dump_config(default_cfg))
    again = load_config(path)
    assert again == default_cfg
    assert config_to_dict(again) == config_to_dict(default_cfg)
    assert config_hash(again) == config_hash(default_cfg)


def test_hash_is_sha256_of_canonical_json(default_cfg: Config) -> None:
    text = canonical_json(default_cfg)
    assert json.loads(text) == config_to_dict(default_cfg)
    assert text == json.dumps(json.loads(text), sort_keys=True, separators=(",", ":"))
    digest = config_hash(default_cfg)
    assert digest == hashlib.sha256(text.encode("ascii")).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_hash_is_stable_and_tracks_values(default_config_path: Path, default_cfg: Config) -> None:
    assert config_hash(load_config(default_config_path)) == config_hash(default_cfg)
    changed = load_config(default_config_path, ["seed=1235"])
    assert config_hash(changed) != config_hash(default_cfg)


def test_earlier_phases_hashes_leave_out_later_keys(default_cfg: Config) -> None:
    """D63: a result of an earlier phase recorded the hash of the config before later
    phases added their keys (Phase 6's personalize keys, Phase 8's hw.impl_strategy). The
    i-th hash after the first leaves out the keys of the last i phases in LATER_KEYS."""
    hashes = config_hashes(default_cfg)
    assert hashes[0] == config_hash(default_cfg)
    assert len(hashes) == len(LATER_KEYS) + 1 and len(set(hashes)) == len(hashes)
    tree = config_to_dict(default_cfg)
    for i, (_, section, keys) in enumerate(reversed(LATER_KEYS), start=1):
        assert set(keys) <= set(tree[section])
        tree = {**tree, section: {k: v for k, v in tree[section].items() if k not in keys}}
        text = json.dumps(tree, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        assert hashes[i] == hashlib.sha256(text.encode("ascii")).hexdigest()
    assert all(hash_matches(h, default_cfg) for h in hashes)
    assert not hash_matches("0" * 64, default_cfg) and not hash_matches(None, default_cfg)


def test_later_phases_are_listed_oldest_first() -> None:
    phases = [phase for phase, _, _ in LATER_KEYS]
    assert phases == sorted(set(phases)) and phases[:2] == [6, 8]


@pytest.mark.parametrize(
    ("later_key", "spec_key", "kept"),
    [
        # A Phase 6 key leaves the hash that Phases 1-5 recorded (the last one) unchanged.
        ("personalize.ft_lr=1.0e-3", "personalize.adabn=false", -1),
        # A Phase 8 key also leaves the hash that Phases 6 and 7 recorded unchanged.
        ("hw.impl_strategy=Performance_Explore", "hw.clock_mhz=80", 1),
    ],
)
def test_a_later_key_changes_only_the_current_hash(
    default_config_path: Path, later_key: str, spec_key: str, kept: int
) -> None:
    """Changing a later phase's key leaves the earlier phases' results valid; changing any
    other key does not."""
    base = load_config(default_config_path)
    tuned = load_config(default_config_path, [later_key])
    assert config_hash(tuned) != config_hash(base)
    assert config_hashes(tuned)[kept] == config_hashes(base)[kept]
    other = load_config(default_config_path, [spec_key])
    assert config_hashes(other)[kept] != config_hashes(base)[kept]


def test_unknown_top_level_key_raises(tmp_path: Path, default_config_path: Path) -> None:
    data = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    data["surprise"] = 1
    with pytest.raises(ConfigError, match="surprise"):
        load_config(_write(tmp_path, "bad.yaml", data))


def test_unknown_nested_key_raises(tmp_path: Path, default_config_path: Path) -> None:
    data = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    data["labels"]["sph_minutes"] = 5
    with pytest.raises(ConfigError, match="sph_minutes"):
        load_config(_write(tmp_path, "bad.yaml", data))


def test_unknown_key_in_experiment_raises(tmp_path: Path, default_config_path: Path) -> None:
    experiment = {"extends": str(default_config_path), "model": {"depth": 4}}
    path = _write(tmp_path, "exp.yaml", experiment)
    with pytest.raises(ConfigError, match="depth"):
        load_config(path)


@pytest.mark.parametrize("override", ["model.varient=v0", "nosuch.key=1", "data.fs.hz=256"])
def test_unknown_override_key_raises(default_config_path: Path, override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(default_config_path, [override])


@pytest.mark.parametrize("override", ["model.variant", "=v0", ""])
def test_malformed_override_raises(default_config_path: Path, override: str) -> None:
    with pytest.raises(ConfigError, match="key=value"):
        load_config(default_config_path, [override])


def test_overrides_must_be_a_sequence(default_config_path: Path) -> None:
    with pytest.raises(TypeError):
        load_config(default_config_path, "labels.sop_min=15")


def test_override_values_are_parsed_as_yaml(default_config_path: Path) -> None:
    cfg = load_config(
        default_config_path,
        [
            "labels.sop_min=15",
            "data.channels=[FP1-F7, F7-T7]",
            "train.lr=1e-4",
            "quant.input_shift=5",
            "data.cases=[chb01, chb03]",
            "personalize.adabn=false",
        ],
    )
    assert cfg.labels.sop_min == 15
    assert cfg.data.channels == ("FP1-F7", "F7-T7")
    assert cfg.train.lr == pytest.approx(1e-4)
    assert cfg.quant.input_shift == 5
    assert cfg.data.cases == ("chb01", "chb03")
    assert cfg.personalize.adabn is False


def test_override_can_index_lists(default_config_path: Path) -> None:
    cfg = load_config(default_config_path, ["data.channels.0=fp1-f7"])
    assert cfg.data.channels[0] == "fp1-f7"
    with pytest.raises(ConfigError, match="list index"):
        load_config(default_config_path, ["data.channels.9=T7-P7"])


def test_last_override_wins(default_config_path: Path) -> None:
    cfg = load_config(default_config_path, ["seed=1", "seed=2"])
    assert cfg.seed == 2


def test_variant_alone_is_rejected(default_config_path: Path) -> None:
    # A variant name becomes the blob's arch_id (H4), so its layers must come with it.
    with pytest.raises(ConfigError, match="model_v0.yaml"):
        load_config(default_config_path, ["model.variant=v0"])


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiments_change_only_their_keys(
    repo_root: Path, default_cfg: Config, name: str
) -> None:
    cfg = load_config(repo_root / "configs" / "experiments" / name)
    base, exp = config_to_dict(default_cfg), config_to_dict(cfg)
    changed = {
        f"{section}.{key}"
        for section in base
        if isinstance(base[section], dict)
        for key in base[section]
        if base[section][key] != exp[section][key]
    }
    external = {"paths.raw_chbmit", "paths.raw_siena", "paths.interim", "paths.processed"}
    ch8_paths = {"paths.interim", "paths.processed", "paths.results"}
    expected = {
        "model_v0.yaml": {"model.variant", "model.layers"},
        "model_v2.yaml": {"model.variant", "model.layers"},
        # 8 channels keep their own data tree and results (D47).
        "ch8.yaml": {"data.channels", *ch8_paths},
        "sop15.yaml": {"labels.sop_min"},
        "external_data.yaml": external,
        "external_v0.yaml": {"model.variant", "model.layers", *external},
        "external_v2.yaml": {"model.variant", "model.layers", *external},
        "external_ch8.yaml": {"data.channels", *external, *ch8_paths},
    }[name]
    assert changed == expected
    assert base["seed"] == exp["seed"]


def test_experiment_values(repo_root: Path) -> None:
    experiments = repo_root / "configs" / "experiments"
    ch8 = load_config(experiments / "ch8.yaml")
    assert ch8.data.channels == (
        "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    )  # fmt: skip
    assert load_config(experiments / "sop15.yaml").labels.sop_min == 15
    for variant in ("v0", "v2"):
        cfg = load_config(experiments / f"model_{variant}.yaml")
        assert cfg.model.variant == variant
        assert tuple(layer.as_tuple() for layer in cfg.model.layers) == VARIANT_LAYERS[variant]


def test_experiment_plus_override(repo_root: Path) -> None:
    cfg = load_config(repo_root / "configs/experiments/ch8.yaml", ["labels.sop_min=15"])
    assert cfg.n_channels == 8
    assert cfg.labels.sop_min == 15


@pytest.mark.parametrize(
    "override",
    [
        "data.channels=[FP1-F7, F7-T7, FP2-F8]",  # 3 channels: H1 allows 2, 4, 6 or 8
        "data.channels=[FP1F7, F7-T7, FP2-F8, F8-T8]",  # not a bipolar name
        "data.channels=[FP1-F7, fp1-f7, FP2-F8, F8-T8]",  # repeats, case-insensitively
        "data.window_s=3.0",  # 768 samples, but hw.window_samples is 512
        "data.train_hop_s=0.001",  # not a whole number of samples
        "data.cases=[]",
        "data.cases=chb01",  # must be 'all' or a list
        "data.dataset=tuh",
        "filter.bandpass_hz=[40.0, 0.5]",
        "filter.bandpass_hz=[0.5, 200.0]",  # above Nyquist at 256 Hz
        "quant.input_shift=16",
        "quant.input_shift=fast",
        "quant.weight_bits=9",
        "alarms.target_fpr_per_h=0",
        "evaluation.alpha=1.5",
        "splits.same_subject_groups=[[chb01]]",
        "splits.boundary_buffer_min=-1",
        "personalize.finetune_layers=[]",
        "personalize.finetune_layers=[conv9]",
        "personalize.finetune_layers=[fc, fc]",
        "personalize.calib_minutes=0",
        "personalize.calib_minutes=60.01",  # not a whole number of 2 s windows
        "personalize.adabn_minutes=90",  # longer than the calibration period
        "personalize.adabn_minutes=0.03",  # 0.9 windows
        "personalize.ft_after_seizures=[]",
        "personalize.ft_after_seizures=[2, 1]",  # must increase
        "personalize.ft_after_seizures=[0, 2]",  # below min_seizures_for_finetune
        "personalize.ft_after_seizures=[1, 3]",  # labels.min_leading_seizures is 3
        "personalize.ft_epochs=0",
        "personalize.ft_lr=0",
        "personalize.ft_qat_epochs=0",
        "personalize.base_epoch_windows=0",
        "personalize.fc_l2=0",
        "hw.window_samples=1024",
        "hw.max_channels=2",
        "model.layers.2.dilation=2",  # not variant v1 any more
        "seed=-1",
    ],
)
def test_invalid_values_raise(default_config_path: Path, override: str) -> None:
    with pytest.raises(ConfigError):
        load_config(default_config_path, [override])


def test_config_is_read_only(default_cfg: Config) -> None:
    with pytest.raises(ValidationError):
        default_cfg.seed = 1  # type: ignore[misc]
    with pytest.raises(ValidationError):
        default_cfg.labels.sop_min = 15  # type: ignore[misc]


def test_extends_loop_raises(tmp_path: Path) -> None:
    _write(tmp_path, "a.yaml", {"extends": "b.yaml"})
    _write(tmp_path, "b.yaml", {"extends": "a.yaml"})
    with pytest.raises(ConfigError, match="loop"):
        load_config(tmp_path / "a.yaml")


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "nope.yaml")


@pytest.mark.parametrize("text", ["- just\n- a list\n", "seed: [unclosed\n"])
def test_bad_yaml_raises(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "bad.yaml", text))
