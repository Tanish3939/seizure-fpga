# Decisions

This is a dated log of every choice the spec leaves open (CLAUDE.md). Each entry says what was decided and why. Open questions that need the user, or that belong to a later phase, are listed at the end. Each moves into the log once it is settled.

## 2026-12-07

### D0. PYNQ image and Vivado versions (HUMAN, open)

- PYNQ image on the PYNQ-Z2: **to be filled by the user**. Give the exact version string from pynq.io (v3.x).
- Vivado + Vitis HLS version that this PYNQ release documents: **to be filled by the user**. It must be within 2022.2–2023.1.
- Phase 8 path: PYNQ-Z2 board files installed in Vivado, or `hw/vivado/pynq_z2_ps7_preset.tcl`: **to be filled by the user**.

### D1. Host machine for Phase 0

The spec's host is Ubuntu 22.04 on x86-64. Phase 0 was built and tested on macOS 26.6 on Apple Silicon (arm64), the machine Claude Code ran on. Phases 0–6 are plain Python and run here. Vivado and Vitis HLS do not run on macOS, so Phases 7–8 need a Linux x86-64 machine (open question O1). CI runs on `ubuntu-22.04` as the spec asks, so every push is also tested on the spec's OS.

### D2. Disk space (HUMAN, open)

This Mac had about 11 GB free after `make setup`. CHB-MIT alone is 42.6 GB, and the spec budgets about 120 GB. `make data` cannot run here as things stand. Options:

- Run Phase 1 onwards on the Linux host.
- Keep the data on an external drive and point `paths.*` at it with a small experiment file.
- Use the spec's fallback of downloading only the included cases plus a few spares. That still needs well over 11 GB.

Decide before Phase 1.

### D3. Python, uv and the lock file

- uv 0.13.13. On this Mac it was installed with `pip install --user uv`; CI installs the same version with pipx.
- Python 3.11.18 is managed by uv. `.python-version` pins 3.11 and `requires-python = "==3.11.*"`.
- `uv.lock` resolved on 2026-12-07 to: torch 2.15.0, brevitas 0.13.4, numpy 2.4.6, numba 0.68.1, scipy 1.17.1, pandas 3.1.2, pyedflib 0.1.42, pydantic 2.14.4 and scikit-learn 1.9.1.
- Phase 0 only smoke-tests Brevitas with this torch (`tests/test_environment.py`). Phase 5 is where the "Brevitas API differs" fallback from the risk table would apply.

### D4. CPU-only torch on Linux

`[tool.uv.sources]` takes torch from the PyTorch CPU index on Linux, so the host and CI never download CUDA wheels. macOS uses the PyPI wheel. The spec says the CPU build is enough. To train on a CUDA GPU on the Linux host, change that source and log the change. The lock covers Linux and macOS only (`[tool.uv] environments`).

### D5. Development tools beyond the spec's list

- `ruff` (lint and format) and `pre-commit` sit in the `dev` dependency group, next to pytest and pytest-xdist.
- `make setup` installs local pre-commit hooks only: `ruff check`, `ruff format --check`, and a hook that refuses files under `data/` and EDF files (R14). The hooks run tools from `.venv`, so installing them needs no network. `make lint` runs the same checks.
- `mne` is the optional extra `plots` (`uv sync --extra plots`) and is not installed by default.

### D6. How experiments and overrides work

- Experiment files hold only the keys they change. Each names its parent with `extends: ../default.yaml`, resolved relative to the file. Mappings merge key by key; lists and scalars are replaced whole. `extends` is not part of the resolved config.
- `--set a.b=value` parses the value as YAML, so `[a, b]` is a list and `1e-4` is a number. Integer parts index lists (`model.layers.0.k=7`), and the last override wins.
- Unknown keys raise `ConfigError`, whether they come from a file or an override.
- Config objects are frozen (read-only), so the hash always describes what ran.
- `load_config(path, overrides=())` takes a tuple default instead of the spec's `[]`, which avoids a mutable default argument. Callers pass lists exactly as the spec shows.
- `config_hash` is the SHA-256 of the JSON form with sorted keys, no whitespace and ASCII only.

### D7. Contract checks in the config schema

Besides types and ranges, the schema enforces contract invariants. An invalid experiment then fails at load time instead of producing a bad blob later. It checks:

- 2, 4, 6 or 8 channels (H1), and no more than `hw.max_channels`
- `data.window_s × data.fs == hw.window_samples`, and hops that are whole samples
- filter frequencies below Nyquist
- conv3 producing 32 channels × 32 samples (N6)
- `model.layers` equal to the N9 definition of `model.variant`, because the variant becomes the blob's `arch_id` (H4)

As a result, `--set model.variant=v0` on its own is rejected, with a message pointing to `configs/experiments/model_v0.yaml`. The Configuration section of the spec gives `--set model.variant=v0` as an example of override syntax. I read it as illustrating the syntax, because the layers must change with the variant. **Flag for the user** in case the example was meant literally.

### D8. CLI and Makefile stubs

- Sub-commands for later phases exit with status 3 and name the phase that builds them. The `make` targets for Phases 7–9 do the same. A gate therefore cannot pass by accident.
- I added `seizure config`, which prints the resolved config and its SHA-256. It is not in the spec's list, but it is harmless and handy for checking overrides.
- A bad config exits with status 2.
- `make ip` (Toolchain table) also answers to `make hls-ip` (Part C).
- Every config-driven `make` target accepts `CONFIG=` and `SET="key=value ..."`.

### D9. Repository layout additions

- Added: `.github/workflows/ci.yml`, `.pre-commit-config.yaml`, `.python-version`, `tests/conftest.py`, `tests/fixtures/` (for Phase 1), and `docs/figures/system_architecture.png` (the spec's figure, extracted from the PDF).
- `SPEC.md` is a Markdown transcription of the PDF, with the wording unchanged. The PDF stays outside the repository, in the parent folder.
- Directories with no files yet carry `.gitkeep`, so a clean clone has the full tree. Each module file in the layout is created by the phase that implements it, not as an empty placeholder.
- `board/__init__.py` makes `board` importable, which `python -m board.verify` needs (Definition of done).

### D10. No-skip guard for tests

`tests/conftest.py` fails the run if any test is skipped, xfailed or xpassed, unless it carries the `board` or `vivado` marker (Definition of done 1, R13). `make test` deselects those markers with `-m`, so they never count as skips. pytest runs with `--import-mode=importlib`, so test files in mirrored subfolders may share names.

### D11. `golden/fixed.py` details the spec leaves open

- Scalars in give Python ints out. Arrays of any integer dtype give int64 out, computed in int64. Floats and booleans raise `TypeError`.
- On arrays, `rshift_round` takes shifts up to 63 and raises `OverflowError` rather than wrap. Python ints have no limit.
- Packing uses little-endian words with the first value in the lowest bits: H3 states this for int16, and 8-bit values follow the same rule. The last word is zero-padded. `signed=` picks int8 or uint8 ranges (int16 or uint16 for 16-bit).
- Pack takes only scalars or 1-D arrays, so callers state the layout. For example, `x.T.reshape(-1)` gives H3's time-major order. Unpack needs a count that matches the number of words exactly.
- I added `words_to_bytes` and `bytes_to_words` (little-endian) for blobs and vectors.

## Open questions

I found these while transcribing the spec. CLAUDE.md says not to change contracts silently, so nothing here has been changed. Each one is to be raised when its phase starts.

| # | Phase | Question |
|---|---|---|
| O1 | 7–8 | Which Linux x86-64 machine runs Vivado and Vitis HLS? (HUMAN) |
| O2 | 1 | Which validation set? R2 says "the last 25% (by time) of each training fold" (`splits.val_tail_fraction`). Task 1.7 says "the block whose leading seizure is latest among the others". The config comment says "validation-tail AUC" and Task 4.3 says "validation-block window AUC". |
| O3 | 2 | The Task 2.3 formula gives λ = 0.20526 per hour, chance sensitivity 0.26249 and p = 0.11712. The spec quotes ≈26.3% and ≈0.118, and p matches only if the sensitivity is first rounded to 0.263. Proposal: test with an absolute tolerance of 0.001. |
| O4 | 3 | N3 int64 margin. With \|state\| < 2^38 each product fits int64, but b1·x − a1·y can reach 1.99 × 2^63 with the default coefficients. Asserting \|state\| < 2^37 closes the gap; real states are near 2^33. Separately, section 3's b1 is exactly −2.0 = −2^25, the most negative 26-bit value: it fits, with no room to spare. |
| O5 | 4 | The N9 parameter counts (8,274 for v1) exclude BatchNorm, and the FP32 SeizureNet1D has 160 more BN affine parameters. Proposal: count conv and linear parameters, which equal the folded model's count. |
| O6 | 5, 7 | The element order inside each DEBUG_LAYERS tensor is not specified (DEBUG_TAP is time-major). Proposal: channel-major `[c][t]`, as stored in the ping-pong buffers. |
| O7 | 7 | `hw/rtl/cycle_counter.v` is used but `hw/rtl/` is not in the layout. Proposal: add it. |
| O8 | 8 | Names disagree. H7 and Definition of done say `seizure_accel.bit` / `.hwh` (DoD puts them in `hw/build/`), but Task 8.2 says `hw/build/out/seizure.bit`. The layout names `bd_pynqz2.tcl` and `build.tcl`, but Phase 8 names `build_bd.tcl` and `build_bitstream.tcl`. The DMA length register is 23-bit in H7 but 26-bit in Task 8.1. |
| O9 | 9 | `board/` layout: the layout lists `driver.py`, `verify.py` and `benchmark.py`, but Phases 9–11 use `board/driver/seizure_accel.py`, `board/verify/{run_vectors,replay_stream}.py`, `board/benchmark/bench.py` and `board/demo/run_demo.py`. `_golden` lists `filter.py` (the module is `filter_fixed.py`) and also needs `fixed.py` and `alarms.py`. Register offsets come from `ip.register_map` in H1 but from generated constants in Task 9.2. The golden model's optional numba import clashes with R11 on the board. "Unpack output as H4" in Task 9.2 probably means H2. |
| O10 | 9 | Does `make deploy` use rsync over SSH (Toolchain) or scp (Task 9.1)? |
| O11 | 10 | The benchmark covers "1, 2, 4 and 8" channels, but H1 allows 2, 4, 6 and 8. The C baseline file is `cnn_int8.c` in the layout but `cnn_int.c` in Task 10.1. Task 10.4 says `channels.selected`, but the key is `data.channels`. |
