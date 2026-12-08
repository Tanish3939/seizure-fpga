# Progress

Each phase's task list is copied here when the phase starts and ticked as work lands (CLAUDE.md). A gate passes only by running its command (SPEC.md, Part C). Every pass is logged below with the date, git hash and command.

## Gate log

| Phase | Date | Git hash | Command | Result |
|---|---|---|---|---|
| 0 | 2026-12-07 | `b3e8704` | `make setup && make test` on a fresh `git clone` (macOS arm64) | Passed: 280 tests, exit 0. CI not run yet: the repository has no GitHub remote (HUMAN). |
| 1 | 2026-12-07 | `5bf67a0` | `make data CONFIG=configs/experiments/external_data.yaml` (data on the SU700 drive, decisions D2), then `make test` (macOS arm64) | Passed: all 24 cases built in 72 s with the download already verified, 16 included, leakage check passed on all 96 folds; 442 tests passed, exit 0. Open for the user before Phase 2: O12, folds whose training or validation set lacks a class. CI not run yet (D12). |
| 1 | 2026-12-07 | `a02501f` | `make data CONFIG=configs/experiments/external_data.yaml`, then `make test` (macOS arm64) | Re-run after O12 was settled by validating on the last 25% of each class (decisions D26). Passed: `make data` took 7 s with the download already verified and the raw caches reused; 24 cases built, 16 included, leakage check passed on all 96 folds. Of the 80 LOSO folds, 1 (chb23 loso_04) lacks interictal windows, down from 42 folds lacking a class; open question O13 proposes skipping it. 446 tests passed, exit 0. CI not run yet (D12). |

## Phase 0: Repository bootstrap

Gate: `make setup && make test` passes on a clean clone; CI is green; `load_config('configs/default.yaml')` round-trips; unknown keys raise.

- [x] 1. Directory tree from "Repository layout" with `__init__.py` files, and `.gitignore` entries for `data/`, `vectors/` (except `vectors/sample/`), `results/` (except summaries) and `hw/build/`
- [x] 2. `pyproject.toml` for Python 3.11 with the host packages, then `uv lock`
- [x] 3. `src/seizure/config.py`: pydantic models with `extra="forbid"`, `load_config(path, overrides)`, `config_hash(cfg)`
- [x] 4. `configs/default.yaml` exactly as specified, plus `model_v0.yaml`, `model_v2.yaml`, `ch8.yaml` and `sop15.yaml`
- [x] 5. `src/seizure/golden/fixed.py`: `rshift_round`, `sat`, `pack_int8_words`, `unpack_int8_words`, `pack_int16_words`, `unpack_int16_words`
- [x] 6. `src/seizure/cli.py` with stub sub-commands
- [x] 7. `Makefile` targets from "Toolchain", with stubs for later phases
- [x] 8. `tests/test_config.py` and `tests/test_fixed.py`
- [x] 9. GitHub Actions workflow running `uv sync` and `make test`, with `board` and `vivado` excluded
- [x] 10. `docs/progress.md`, `docs/decisions.md` (first entry: PYNQ image version, for the user) and a README skeleton with the R15 statement

Gate checks:

- [x] `make setup && make test` on a clean clone (`b3e8704`, 280 passed)
- [x] `load_config('configs/default.yaml')` round-trips (`tests/test_config.py::test_round_trip`)
- [x] Unknown keys raise (`tests/test_config.py`, unknown-key tests)
- [ ] CI green: needs the repository pushed to GitHub (HUMAN). Phase 1 started with this check open, by the user's choice (decisions D12).

## Phase 1: CHB-MIT data pipeline

Gate: `make data` completes on all 24 cases; inclusion rules applied; split tests pass; `reports/phase1_data.md` exists; all tests pass.

- [x] 1.1 Download (`data/download.py`, `make data`): mirror `https://physionet.org/files/chbmit/1.0.0/` into `data/raw/chbmit/`; resume partial downloads and verify every file against the project's `SHA256SUMS.txt`; re-running is a no-op when files are complete; `--cases chb01,chb02` allows partial downloads
- [x] 1.2 Summary parser (`data/chbmit_summary.py`): `parse_summary(path) -> CaseSummary` with `FileEntry(name, start_hms, end_hms, seizures=[(onset_s, offset_s)])` and channel-list blocks; both "Seizure Start Time:" and "Seizure 1 Start Time:" styles, "Channels changed:" blocks, missing start/end times, hours above 23; unit tests on fixture snippets in `tests/fixtures/` covering each format
- [x] 1.3 EDF reading (`data/edf_io.py`): `read_channels(path, names) -> (int16 [n_ch, n_samples], uv_per_count [n_ch], start_datetime)` with pyedflib `digital=True` (N2); names matched case-insensitively after stripping; channels named "-" ignored; first match of a repeated name wins; a missing channel raises `MissingChannels` and the caller excludes and logs the file; assert `fs == 256` for every channel
- [x] 1.4 Timeline (`data/timeline.py`): `Timeline(case, segments, seizures, gaps)` in absolute seconds from the first file's start; EDF header start cross-checked against the summary (above 2 s is logged, the header wins); day rollover makes starts strictly increasing; absolute seizure times; gaps between segments; `data/interim/chbNN/timeline.json` and raw caches `data/interim/chbNN/raw/<file>.npy` (int16, channels × samples, N2 rescaling) for files with all channels
- [x] 1.5 Labels (`data/labels.py`): leading seizures (`leading_gap_min`; the first is always leading); scorable (at least 80% of `[onset - sph - sop, onset - sph]` recorded with all channels); preictal, interictal (`interictal_margin_h` from every seizure) and excluded windows; patient inclusion (`min_leading_seizures`, `min_interictal_h`, `max_seizures_per_day`)
- [x] 1.6 Window tables (`data/windows.py`): `train_windows` (every labelled window at `train_hop_s`: `seg_idx, start_sample, t_start, t_end, label, seizure_id, block_id`) and `eval_stream` (every window at `eval_hop_s`, `label` 0/1/-1 and `segment_break`) in `data/processed/chbNN/windows.npz`
- [x] 1.7 Folds (`data/splits.py`): N blocks cut at the midpoints between consecutive scorable leading seizures; LOSO fold i tests on block i and trains on the other blocks; validation is the last 25% (by time) of each class in the training fold (R2; decisions D26, which replaced D14's latest-other-block rule); training and validation windows within `splits.boundary_buffer_min` (new key, default 10) of a test-block edge dropped; chronological fold (test N, same validation rule, identical to the last LOSO fold); cross-patient folds keep `same_subject_groups` together (R6); `data/processed/chbNN/folds.json`
- [x] 1.8 Report: `reports/phase1_data.md`, one row per case: files, recorded hours, files dropped for missing channels, seizures, leading, scorable, interictal hours, included (yes/no) and the reason

Required tests:

- [x] Synthetic-timeline tests for leading-seizure logic, rollover, gaps and every labelling rule (`tests/data/test_labels.py`, `test_timeline.py`, `test_windows.py`)
- [x] Property test: for every fold of every included case, no sample index appears in both training/validation windows and the test block (`tests/data/test_splits.py` on 40 seeded synthetic cases; `build-data` checks every real fold, D15)
- [x] chb01 and chb21 never split in cross-patient folds (`tests/data/test_splits.py::test_chb01_and_chb21_are_never_split`)

Gate checks:

- [x] `make data` completes on all 24 cases (`5bf67a0`, exit 0)
- [x] `reports/phase1_data.md` exists, with the inclusion rules applied (16 of 24 cases included)
- [x] `make test` passes (442 passed)
