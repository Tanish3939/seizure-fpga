"""Task 10.1: the C baseline (``cpu_baseline/cnn_int.c``) against the golden model.

The program is built once per session with its Makefile and the system C compiler
(``c_baseline`` in tests/conftest.py). Every comparison is word for word with files the
golden model wrote (``seizure.golden.vectors.write_set``), so this is the same check
``make -C cpu_baseline test`` makes on the board.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from seizure.config import load_config
from seizure.golden.blob import BlobError, Profile, expected_shapes, pack, unpack
from seizure.golden.cnn_int import Int32RangeError
from seizure.golden.filter_coeffs import design_sos, quantize_sos
from seizure.golden.filter_fixed import StateRangeError
from seizure.golden.vectors import FLAG_BYPASS_FILTER, FLAG_RESET_FILTER, run_windows, write_set

WINDOW = 512
EXACT, MISMATCH, ERROR = 0, 1, 2


def cnn(c_baseline: Path, *args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(c_baseline), *map(str, args)], capture_output=True, text=True, check=False
    )


def top_level_env() -> dict[str, str]:
    """The environment without a parent make's variables, so make prints no
    "Entering directory" lines (GNU make 4 under ``make test``)."""
    return {k: v for k, v in os.environ.items() if k not in {"MAKEFLAGS", "MFLAGS", "MAKELEVEL"}}


@pytest.fixture(scope="module")
def coeffs(default_config_path: Path) -> np.ndarray:
    cfg = load_config(default_config_path)
    return quantize_sos(design_sos(cfg), cfg.filter.coef_frac_bits)


def random_profile(
    rng: np.random.Generator, n_channels: int, coeffs: np.ndarray, profile_id: int
) -> Profile:
    weight_shapes, bias_shapes = expected_shapes(1, n_channels)
    weights = tuple(
        np.clip(np.rint(rng.normal(0.0, 40.0, s)), -127, 127).astype(np.int64)
        for s in weight_shapes
    )
    biases = tuple(rng.integers(-2000, 2001, s) for s in bias_shapes)
    return Profile(profile_id, n_channels, 1, 3, (9, 11, 11), 0, coeffs, weights, biases)


def write(directory: Path, profile: Profile, samples: np.ndarray, flags: np.ndarray) -> Path:
    write_set(directory, profile, samples, flags, description="test", source={"test": True})
    return directory


def test_make_test_passes_on_the_local_vector_sets(
    repo_root: Path, c_baseline: Path, tmp_path: Path
) -> None:
    out = tmp_path / "c.json"
    done = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-C",
            str(repo_root / "cpu_baseline"),
            f"BUILD={c_baseline.parent}",
            f"JSON={out}",
            "test",
        ],
        capture_output=True,
        text=True,
        env=top_level_env(),
        check=False,
    )
    assert done.returncode == EXACT, done.stdout + done.stderr
    assert done.stdout.rstrip().endswith("all exact")
    record = json.loads(out.read_text())
    assert record["passed"] and record["arch_id"] == 1 and record["window_samples"] == WINDOW
    names = [Path(s["set"]).name for s in record["sets"]]
    assert "sample" in names
    for s in record["sets"]:
        assert s["status"] == "exact" and s["first_mismatch"] is None
        assert set(s["exact"].values()) == {s["windows"]}


def test_random_profiles_of_every_channel_count_are_exact(
    coeffs: np.ndarray, c_baseline: Path, tmp_path: Path
) -> None:
    rng = np.random.default_rng(1010)
    flags = np.array(
        [FLAG_RESET_FILTER, 0, FLAG_BYPASS_FILTER, 0, FLAG_RESET_FILTER | FLAG_BYPASS_FILTER, 0],
        dtype=np.uint32,
    )
    sets = []
    for n in (2, 4, 6, 8):
        profile = random_profile(rng, n, coeffs, 4000 + n)
        scale = 300.0 if n % 4 else 6000.0  # mostly unsaturated, and mostly saturated
        samples = np.clip(np.rint(rng.normal(0.0, scale, (len(flags), n, WINDOW))), -32768, 32767)
        sets.append(write(tmp_path / f"ch{n}", profile, samples.astype(np.int16), flags))
    done = cnn(c_baseline, "test", "--json", tmp_path / "c.json", *sets)
    assert done.returncode == EXACT, done.stdout + done.stderr
    record = json.loads((tmp_path / "c.json").read_text())
    assert record["passed"]
    assert [s["n_channels"] for s in record["sets"]] == [2, 4, 6, 8]
    assert all(
        s["exact"] == dict.fromkeys(("y16", "x8", "layers", "score"), 6) for s in record["sets"]
    )


def test_a_mismatch_names_the_first_differing_word(
    repo_root: Path, c_baseline: Path, tmp_path: Path
) -> None:
    sample = shutil.copytree(repo_root / "vectors" / "sample", tmp_path / "sample")
    y16 = sample / "expected_y16.bin"
    data = bytearray(y16.read_bytes())
    window_bytes = 4 * 8 * WINDOW // 2
    data[2 * window_bytes + 4 * 10] ^= 0x01  # window 2, word 10
    y16.write_bytes(bytes(data))
    done = cnn(c_baseline, "test", "--json", tmp_path / "c.json", sample)
    assert done.returncode == MISMATCH
    assert "y16 3/4" in done.stdout and done.stdout.rstrip().endswith("MISMATCH")
    record = json.loads((tmp_path / "c.json").read_text())
    assert not record["passed"]
    assert record["sets"][0]["first_mismatch"].startswith("window 2, y16 word 10")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ("magic", 1),
        ("version", 2),
        ("truncated", 3),
        ("total_words", 3),
        ("arch", 4),
        ("channels", 5),
        ("crc", 6),
    ],
)
def test_bad_profiles_get_the_golden_model_error_code(
    repo_root: Path, c_baseline: Path, tmp_path: Path, change: str, code: int
) -> None:
    sample = shutil.copytree(repo_root / "vectors" / "sample", tmp_path / "sample")
    blob = bytearray((sample / "profile.bin").read_bytes())
    word = {"magic": 0, "version": 1, "total_words": 2, "arch": 5, "channels": 4}
    if change == "truncated":
        blob = blob[:-4]
    elif change == "crc":
        blob[4 * 30] ^= 0x10  # a conv1 weight
    else:
        value = {"magic": 0x31505A54, "version": 2, "total_words": 2156, "arch": 0, "channels": 3}
        blob[4 * word[change] : 4 * word[change] + 4] = value[change].to_bytes(4, "little")
    with pytest.raises(BlobError) as golden:
        unpack(bytes(blob), arch_id=1)
    assert golden.value.code == code
    (sample / "profile.bin").write_bytes(bytes(blob))
    done = cnn(c_baseline, "test", sample)
    assert done.returncode == ERROR
    assert f"error {code} (" in done.stderr


def _bypass_set(
    tmp_path: Path, coeffs: np.ndarray, bias: int, weight: int, level: int
) -> tuple[Profile, Path]:
    """A profile whose first conv1 output is ``bias`` + six weights of ``weight``, fed
    constant samples ``level`` with the filter bypassed, so x8 is known exactly."""
    rng = np.random.default_rng(7)
    good = random_profile(rng, 8, coeffs, 77)
    w1 = np.zeros_like(good.weights[0])
    w1[0, 0, :6] = weight
    b1 = np.array(good.biases[0])
    b1[0] = bias
    profile = Profile(
        77, 8, 1, 3, (9, 11, 11), 0, coeffs, (w1, *good.weights[1:]), (b1, *good.biases[1:])
    )
    samples = np.full((2, 8, WINDOW), level, dtype=np.int16)
    flags = np.full(2, FLAG_BYPASS_FILTER, dtype=np.uint32)
    directory = write(tmp_path / "set", good, samples, flags)
    (directory / "profile.bin").write_bytes(pack(profile))
    return profile, directory


def test_an_accumulator_beyond_int32_is_an_error_as_in_the_golden_model(
    coeffs: np.ndarray, c_baseline: Path, tmp_path: Path
) -> None:
    # x8 = 2000 >> 3 = 250, saturated to 127: the accumulator is 2,147,400,000 + 6 x 127 x 127.
    profile, directory = _bypass_set(tmp_path, coeffs, 2_147_400_000, 127, 2000)
    samples = np.full((1, 8, WINDOW), 2000, dtype=np.int16)
    with pytest.raises(Int32RangeError):
        run_windows(profile, samples, np.array([FLAG_BYPASS_FILTER]))
    done = cnn(c_baseline, "test", directory)
    assert done.returncode == ERROR and "left int32 (N7)" in done.stderr


def test_a_large_bias_that_stays_inside_int32_is_exact(
    coeffs: np.ndarray, c_baseline: Path, tmp_path: Path
) -> None:
    # The operands could reach 2^31 (so the int64 path runs), but negative weights on
    # positive samples keep every accumulator at or below the bias.
    profile, directory = _bypass_set(tmp_path, coeffs, 2_147_400_000, -127, 2000)
    samples = np.full((2, 8, WINDOW), 2000, dtype=np.int16)
    expected, _ = run_windows(profile, samples, np.full(2, FLAG_BYPASS_FILTER))
    write(directory, profile, samples, np.full(2, FLAG_BYPASS_FILTER, dtype=np.uint32))
    done = cnn(c_baseline, "test", directory)
    assert done.returncode == EXACT, done.stdout + done.stderr
    assert expected.score.shape == (2,)


def test_a_filter_state_at_the_d37_bound_is_an_error_as_in_the_golden_model(
    coeffs: np.ndarray, c_baseline: Path, tmp_path: Path
) -> None:
    one = 1 << 24
    unstable = np.array(
        [[one, 0, 0, -(2 * one - 1), one - 1], [one, 0, 0, 0, 0], [one, 0, 0, 0, 0]]
    )
    rng = np.random.default_rng(3)
    good = random_profile(rng, 2, coeffs, 5)
    profile = Profile(5, 2, 1, 3, (9, 11, 11), 0, unstable, good.weights, good.biases)
    samples = np.full((1, 2, WINDOW), 1000, dtype=np.int16)
    with pytest.raises(StateRangeError):
        run_windows(profile, samples, np.array([FLAG_RESET_FILTER]))
    directory = write(
        tmp_path / "set", good, samples, np.array([FLAG_RESET_FILTER], dtype=np.uint32)
    )
    (directory / "profile.bin").write_bytes(pack(profile))
    done = cnn(c_baseline, "test", directory)
    assert done.returncode == ERROR and "filter state reached 2^37" in done.stderr


def test_crc_is_zlibs(c_baseline: Path, tmp_path: Path) -> None:
    check = tmp_path / "check.txt"
    check.write_bytes(b"123456789")
    assert cnn(c_baseline, "crc", check).stdout.strip() == "0xCBF43926"  # SPEC risk table
    data = np.random.default_rng(11).integers(0, 256, 5000, dtype=np.uint8).tobytes()
    check.write_bytes(data)
    assert int(cnn(c_baseline, "crc", check).stdout, 16) == zlib.crc32(data)


def test_bench_times_each_window_and_scores_as_the_golden_model(
    repo_root: Path, c_baseline: Path
) -> None:
    sample = repo_root / "vectors" / "sample"
    done = cnn(
        c_baseline,
        "bench",
        "--windows",
        5,
        "--warmup",
        2,
        sample / "profile.bin",
        sample / "input.bin",
    )
    assert done.returncode == EXACT, done.stderr
    record = json.loads(done.stdout)
    assert (record["windows"], record["warmup"], record["input_windows"]) == (5, 2, 4)
    for key in ("wall_ns", "cpu_ns", "filter_ns", "cnn_ns"):
        assert len(record[key]) == 5 and all(v >= 0 for v in record[key])
    profile = unpack((sample / "profile.bin").read_bytes())
    data = np.frombuffer((sample / "input.bin").read_bytes(), dtype="<i2")
    x = data.reshape(-1, WINDOW, 8).transpose(0, 2, 1)
    flags = np.zeros(7, dtype=np.uint32)
    flags[0] = FLAG_RESET_FILTER
    expected, _ = run_windows(profile, x[np.arange(7) % 4], flags)
    assert record["score_sum"] == int(expected.score.sum())


def test_soak_runs_for_the_time_given(repo_root: Path, c_baseline: Path) -> None:
    sample = repo_root / "vectors" / "sample"
    done = cnn(c_baseline, "soak", "--seconds", 1, sample / "profile.bin", sample / "input.bin")
    assert done.returncode == EXACT, done.stderr
    record = json.loads(done.stdout)
    assert record["mode"] == "soak" and record["seconds"] >= 1.0 and record["windows"] > 0
    assert record["windows_per_s"] == pytest.approx(record["windows"] / record["seconds"], rel=1e-3)


@pytest.mark.parametrize(
    "args",
    [
        ["bench", "vectors/sample/profile.bin", "vectors/sample/input.bin"],
        ["bench", "--windows", "5", "vectors/sample/profile.bin", "vectors/sample/input.bin"],
        ["soak", "--windows", "5", "vectors/sample/profile.bin", "vectors/sample/input.bin"],
        ["bench", "--windows", "x", "--warmup", "1", "a", "b"],
        ["test"],
        ["nothing"],
    ],
)
def test_usage_errors(repo_root: Path, c_baseline: Path, args: list[str]) -> None:
    done = subprocess.run(
        [str(c_baseline), *args], cwd=repo_root, capture_output=True, text=True, check=False
    )
    assert done.returncode == ERROR and "cnn_int: " in done.stderr


def test_the_board_build_uses_the_spec_flags(repo_root: Path) -> None:
    done = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "-n",
            "-C",
            str(repo_root / "cpu_baseline"),
            "MACHINE=armv7l",
            "BUILD=b",
            "all",
        ],
        capture_output=True,
        text=True,
        env=top_level_env(),
        check=False,
    )
    assert done.returncode == 0, done.stderr
    compile_line = [line for line in done.stdout.splitlines() if "cnn_int.c" in line]
    assert compile_line == [
        "gcc -O3 -mcpu=cortex-a9 -mfpu=neon -std=c99 -Wall -Wextra -pedantic "
        "-I../hw/hls/include -o b/cnn_int cnn_int.c"
    ]


def test_the_source_compiles_without_warnings(repo_root: Path) -> None:
    done = subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-pedantic",
            "-Werror",
            "-fsyntax-only",
            "-I",
            str(repo_root / "hw" / "hls" / "include"),
            str(repo_root / "cpu_baseline" / "cnn_int.c"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
