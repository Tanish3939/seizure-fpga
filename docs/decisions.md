# Decisions

This is a dated log of every choice the spec leaves open (CLAUDE.md). Each entry says what was decided and why. Open questions that need the user, or that belong to a later phase, are listed at the end. Each moves into the log once it is settled.

## 2026-12-07

### D0. PYNQ image and Vivado versions (HUMAN, open)

- PYNQ image on the PYNQ-Z2: **to be filled by the user**. Give the exact version string from pynq.io (v3.x).
- Vivado + Vitis HLS version that this PYNQ release documents: **to be filled by the user**. It must be within 2022.2–2023.1.
- Phase 8 path: PYNQ-Z2 board files installed in Vivado, or `hw/vivado/pynq_z2_ps7_preset.tcl`: **to be filled by the user**.

### D1. Host machine for Phase 0

The spec's host is Ubuntu 22.04 on x86-64. Phase 0 was built and tested on macOS 26.6 on Apple Silicon (arm64), the machine Claude Code ran on. Phases 0–6 are plain Python and run here. Vivado and Vitis HLS do not run on macOS, so Phases 7–8 need a Linux x86-64 machine (open question O1). CI runs on `ubuntu-22.04` as the spec asks, so every push is also tested on the spec's OS.

### D2. Disk space (HUMAN, decided)

This Mac had about 11 GB free after `make setup`. CHB-MIT alone is 42.6 GB, and the spec budgets about 120 GB. `make data` cannot run here as things stand. Options:

- Run Phase 1 onwards on the Linux host.
- Keep the data on an external drive and point `paths.*` at it with a small experiment file.
- Use the spec's fallback of downloading only the included cases plus a few spares. That still needs well over 11 GB.

Decide before Phase 1.

**Decided by the user on 2026-12-07:** the data lives on the external drive SU700, in `/Volumes/SU700/seizure-fpga-data/`. `configs/experiments/external_data.yaml` points `paths.raw_chbmit`, `paths.raw_siena`, `paths.interim` and `paths.processed` there, so Phase 1 runs as `make data CONFIG=configs/experiments/external_data.yaml`. The default config keeps the spec's `data/` paths. To combine the drive with another experiment, extend `external_data.yaml` or pass the four paths with `SET=`. The drive is exFAT (D24).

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

### D12. Phase 1 started before the Phase 0 CI check

CLAUDE.md says not to start a phase before the previous phase's acceptance tests pass. Phase 0's gate is met except "CI is green", which needs the repository pushed to GitHub (HUMAN; there is no remote yet). On 2026-12-07 the user chose to go on with Phase 1 and log the exception. The CI check stays unticked in `docs/progress.md` until the workflow passes.

### D13. CHB-MIT licence (HUMAN)

On 2026-12-07, before anything was downloaded, the user read the licence on the PhysioNet page of the CHB-MIT Scalp EEG Database v1.0.0 (Open Data Commons Attribution License v1.0) and accepted it. The citations are in the README, and the Phase 1 report names the licence. Siena's licence is a separate HUMAN step in Phase 10.

### D14. Validation set: the latest other block (O2)

Superseded on 2026-12-07 by D26 (O12). Kept as the record of the first choice.

The spec gives two rules. R2 says validation is "the last 25% (by time) of each training fold" (`splits.val_tail_fraction`). Task 1.7 says it is "the block whose leading seizure is latest among the others". On 2026-12-07 the user chose Task 1.7's rule.

- LOSO fold i validates on block N-1, or on block N-2 when i = N-1 (blocks numbered from 0), and trains on the other blocks.
- `splits.val_tail_fraction` stays in the config because the spec defines it, but nothing reads it; its comment says so. The comment on `train.early_stop_patience` now reads "validation-block window AUC", as Task 4.3 says.
- R2's purpose still holds: the leakage check covers validation windows and the validation stream as well as training windows.
- Consequences for later phases:
  - The last block usually runs to the end of the recording, so in N-1 of the N LOSO folds the validation block is large, often larger than the training set. The Phase 1 report gives the median training and validation windows per fold for every case.
  - The chronological fold (the spec's "train on blocks 1…N-2, validate on N-1, test on N") is identical to the last LOSO fold. It is kept as its own entry because the spec names it.
  - Many folds lack a class. Interictal windows (at least 4 h from any seizure) gather in a few long blocks, often the last one, so validation on that block can take all of a case's interictal data. The `make data` run found that, of the 80 LOSO folds of the included cases, 13 train with no interictal window and 30 validate with no interictal window. The report counts these per case. This is open question O12, for the user before Phase 2.

### D15. How the leakage property test runs

The user chose on 2026-12-07 to run it on synthetic data in `make test` and also as a check inside `make data`.

- `make test`, and so CI, runs the property in `tests/data/test_splits.py` on 40 random cases seeded from the config seed. The cases run at 2 Hz, where every sample time is exact, and draw random horizons so that all three cut rules of D21 occur. Each runs with no buffer and with the configured buffer.
  - For every fold, a brute-force reference marks each test-block sample. It checks that no training window, validation window or validation-stream window holds a test-block sample, or a sample within the buffer.
  - It also checks that the test stream covers the whole test block, and that no window outside the buffer is dropped.
  - A planted leak shows the reference is not vacuous.
  - Three more cases at 256 Hz with the default config run `check_fold` plus a check on window times.
- `build-data` runs `check_fold` on every fold of every real included case. A leak fails the build. The result is written to `folds.json`, `cases.json` and the report.
- So the property is tested on every push without the 42.6 GB download, and the real folds are checked whenever they are built.

### D16. Download details (Task 1.1)

- "The project's `SHA256SUMS.txt`" is read as PhysioNet's checksum file for the CHB-MIT 1.0.0 project; PhysioNet calls each dataset release a project.
  - It lists 856 files: 686 EDF files, 141 `.seizures` files, 24 summaries, and `ANNOTATORS`, `RECORDS`, `RECORDS-WITH-SEIZURES`, `SUBJECT-INFO` and `shoeb-icml-2010.pdf`.
  - All 856 files are mirrored.
- The checksum file is fetched once over HTTPS and kept; delete it to fetch it again. Its own SHA-256 goes into `cases.json` and the report.
- Each file downloads into a `.part` file and resumes with an HTTP range request. It is renamed into place only when its SHA-256 matches. A resumed file that fails the check is fetched once more from scratch. Network errors are retried 5 times with a growing pause. A full disk stops the run with a clear message.
- `.verified.json` in the raw directory records the size, modification time and digest of each verified file. A complete re-run therefore makes no network request and reads no file contents: the no-op the spec asks for. A file whose size or time changed is hashed again, and downloaded again if the digest differs.
- `--cases` picks case folders; the top-level files always come along. `--jobs N` (default 4) sets how many files download at once. The full download ran at about 41 MB/s.
- `build-data` refuses to run while any file of the selected cases is missing or unverified.

### D17. Timeline placement (Task 1.4)

Files are placed by their EDF header start, date and time of day together. I surveyed all 24 cases before choosing:

- The header dates are surrogates, but each case is consistent: every midnight crossing advances the date, and no two files overlap.
- Where the summary gives a start time, it agrees with the header within 2 s for every file.
- Some gaps exceed a day: chb10 (95.8 h), chb11 (24.2 h), chb17 (48.2 h) and chb18 (about 24 h). A rule that used only the time of day, adding a day at each apparent rollover, would shorten them.
- chb03_25 was recorded before chb03_24, so name order is not time order.

Files are therefore ordered by header start, and names only break exact ties. Starts are then strictly increasing, which covers day rollover. Two files starting at the same second, or overlapping, are errors.

A summary start more than 2 s from the header is logged with the difference. The comparison is modulo a day, because summary hours may exceed 23. Files without a summary start (all of chb24) are noted as unchecked. Recorded hours count every file, including those dropped for missing channels.

### D18. Summary and annotation quirks

- chb09_08.edf closes its second seizure with "Seizure 1 End Time". Starts and ends are paired by position, and the mismatch is noted. Anything else unexpected in a summary is an error, so a changed release cannot pass silently.
- chb24's summary has no start or end times, and 10 of its EDF files are not listed. An unlisted file is treated as seizure-free only if `RECORDS-WITH-SEIZURES` does not list it and it has no `.seizures` file; otherwise the build stops. All 10 pass, and the report names them.
- `RECORDS-WITH-SEIZURES` lists chb07_18.edf, but the summary puts the seizure in chb07_19.edf. The summaries are used, and the report's cross-checks list every disagreement between the summaries, `RECORDS-WITH-SEIZURES` and the `.seizures` files.

### D19. Numeric contract N2 in practice

- Samples are read with pyedflib's `digital=True` and cached as int16. CHB-MIT headers declare a digital range of −2048…2047, but some samples go beyond it. All of them fit int16, so nothing is clipped.
- µV per count comes from each channel's header: the physical range divided by the digital range, with the unit converted to µV.
- Each case has a single scale: 0.586 µV per count in chb10, 0.977 in chb15, and 0.3907 in the other 22 cases. N2's 1% rule therefore rescales nothing. The code still applies it (round half up, saturate to int16) and would log any rescale in the timeline notes.

### D20. Labelling details (Task 1.5)

- The 80% coverage rule for scorable seizures is the constant `SCORABLE_MIN_COVERAGE` in `labels.py`. The spec states it in the task text, and the config has no key for it.
- Leading: the gap is measured from the latest offset of all earlier seizures. In CHB-MIT seizures never overlap, so this is the previous seizure. A gap of exactly `leading_gap_min` counts as leading.
- A window [t_start, t_end) is preictal when t_start ≥ onset − SPH − SOP and t_end ≤ onset − SPH. Every sample then lies in [onset − 30 min, onset − 5 min), as the config comment writes it. Interictal needs t_end ≤ onset − margin or t_start ≥ offset + margin, for every seizure.
- A window that overlaps any seizure is never preictal (R5). With the default config this cannot happen, because a leading seizure's preictal span starts after the previous offset. It matters only for experiments with `leading_gap_min` below SPH + SOP. Where two scorable seizures' spans overlap (again only in such experiments), a window takes the earlier seizure's id.
- Interictal hours for inclusion count evaluation-stream windows labelled interictal, times `eval_hop_s`: the interictal time the models can actually use.
- Seizures per day divide all seizures by the recorded days: total file duration, without the gaps.
- With these rules 16 of the 24 cases are included, where the spec expected roughly a dozen (Truong et al. kept 13). No rule was tuned to change the count. **Flag for the user.**

### D21. Blocks and folds (Task 1.7)

- Only scorable leading seizures make blocks. Each cut starts at the midpoint of the seizure-free interval between two of them, from the earlier one's offset to the later one's onset. Two limits apply:
  - The cut moves earlier if needed, so the later seizure's preictal span lies wholly in its own block. chb01 needs this for two of its six cuts: gaps of 34 and 47.5 minutes put the plain midpoint inside the next preictal span.
  - It never moves earlier than the earlier seizure's offset.
- The first block starts at the case's first sample, and the last block ends with its last file.
- A window belongs to a block only if the block wholly contains it. Windows that straddle a cut get `block_id` -1 and are never used.
- The boundary buffer drops training windows, validation windows and validation-stream windows that come within `boundary_buffer_min` of either edge of the test block. The test block itself stays whole.
- Folds need at least 3 blocks, which the inclusion rule (`min_leading_seizures: 3`) guarantees for included cases.
- `folds.json` names windows as `[start, stop)` row ranges into the two window tables. It is written for every case: an excluded case gets its blocks and no folds. Each file carries the config hash, git commit and seed (R12).

### D22. Cross-patient folds (for Phase 6)

There is one fold per subject among the included cases. A subject is an entry of `same_subject_groups` (chb01 with chb21) or a single case. Each fold tests on the subject's included cases and trains on every other included case, so chb01 and chb21 are never on opposite sides (R6). The folds are written to `processed/cross_patient_folds.json`.

### D23. Layout and CLI additions for Phase 1

- `src/seizure/data/build.py` is the `build-data` driver; the layout lists the stage modules but no driver.
- `configs/experiments/external_data.yaml` holds the drive paths (D2).
- Outputs beyond the spec's:
  - `processed/cases.json`, the report's rows plus provenance;
  - `processed/cross_patient_folds.json`;
  - `.verified.json` in the raw directory.
- Tests live in `tests/data/`, and synthetic summary snippets in `tests/fixtures/chbmit/`. The tests write their own small EDF files, so no binary fixture is committed.
- CLI: `download` and `build-data` take `--cases chb01,chb02` and `--jobs N`, and `build-data` takes `--report PATH`. Without `--cases`, both use `data.cases`.
- Beyond Task 1.8's table, the report adds:
  - a second table with usable and preictal hours, blocks, folds, window counts, per-fold medians, the leakage result, and how many LOSO folds have training or validation windows of one class only (D26);
  - the notes logged while building;
  - the dataset cross-checks.
- `folds.json` also records each fold's preictal and interictal window counts for training and validation, and the interictal windows of its validation stream.

### D24. macOS companion files on the exFAT drive

macOS writes a `._name` file next to each file it creates on an exFAT drive. Every directory listing in the pipeline skips names that start with ".", so these never count as EDF files or annotations. They are not part of the release and not in `SHA256SUMS.txt`.

### D25. Lint scope

`pyproject.toml` excluded `"data"` from ruff. That pattern matches every directory named `data`, so `make lint` and the pre-commit hooks skipped `src/seizure/data/` and `tests/data/`. The patterns are now anchored at the repository root (`./data`, `./vectors`, `./results`), so all Phase 1 code is linted.

### D26. Validation set: the last 25% of each class (R2), settling O12

On 2026-12-07 the user settled O12 by choosing R2's rule, taken per class. It replaces D14's rule (the latest other block).

- A fold's training fold is every block except the test block, less the boundary buffer (D21). Validation is the last `splits.val_tail_fraction` (25%) of it by time, for each class separately:
  - Preictal: the latest ⌈0.25 k⌉ of the fold's k seizures, each with all of its preictal windows. A seizure is never split: its preictal windows overlap and are strongly correlated, so splitting one would put near-copies of training windows into validation and inflate validation AUC. Rounding up means validation always covers the last quarter, and training always keeps at least one seizure. In the included cases, folds validate on 1 seizure (45 LOSO folds), 2 (25) or 3 (10).
  - Interictal: the latest ⌈0.25 n⌉ of the fold's n interictal windows. The start of the first of them is the fold's interictal cut (`val_interictal_from_s` in `folds.json`). Interictal windows that start earlier train.
  - The validation stream, which Phase 2 uses to set thresholds, is the evaluation stream from the interictal cut on, within the training fold.
  - A validation window, labelled or in the stream, that shares a sample with a training window is dropped. In practice this drops the one window at the interictal cut, plus stream windows inside the preictal span of any training seizure that comes after the cut.
- Leave-one-seizure-out also covers windows labelled preictal for the test seizure that lie outside its block. This can happen only if the leading gap is shorter than SPH + SOP, so never with the default config. Such windows neither train nor validate.
- `check_fold` runs on every fold in `build-data`. It now also checks four things:
  - validation shares no sample with training;
  - the validation seizures' preictal windows all follow the training ones;
  - interictal validation windows start at or after the cut, and training ones before it;
  - no training or validation window is preictal for the test seizure.
- The property test rebuilds every fold of 40 random cases from these rules with independent code and compares the results.
- The chronological fold still tests on the last block under the same rule, so it is still identical to the last LOSO fold.
- Config and file format:
  - `splits.val_tail_fraction` is now used.
  - The comments on it and on `train.early_stop_patience` ("on validation-tail AUC") are back to the spec's wording.
  - `folds.json` is now version 2: `val_blocks` is replaced by `val_seizures` and `val_interictal_from_s`.
- Effect on the 80 LOSO folds of the 16 included cases (old rule → new rule):
  - Folds that train with no interictal window: 13 → 1.
  - Folds that validate with no interictal window: 30 → 1.
  - Folds with no preictal window: 0 → 0.
  - The fold left is chb23 loso_04, and the chronological fold identical to it. All 51,180 of chb23's interictal training windows lie in its last block (from 12.4 h to 46.9 h), which is that fold's test block, so no validation rule can give it interictal data (O13).
  - Folds whose validation stream holds under 1 interictal hour, where Task 2.1 falls back to training-fold interictal scores: 32 → 7. The median is 3.8 h.

## Open questions

I found these while transcribing the spec. CLAUDE.md says not to change contracts silently, so nothing here has been changed. Each one is to be raised when its phase starts.

| # | Phase | Question |
|---|---|---|
| O1 | 7–8 | Which Linux x86-64 machine runs Vivado and Vitis HLS? (HUMAN) |
| O3 | 2 | The Task 2.3 formula gives λ = 0.20526 per hour, chance sensitivity 0.26249 and p = 0.11712. The spec quotes ≈26.3% and ≈0.118, and p matches only if the sensitivity is first rounded to 0.263. Proposal: test with an absolute tolerance of 0.001. |
| O4 | 3 | N3 int64 margin. With \|state\| < 2^38 each product fits int64, but b1·x − a1·y can reach 1.99 × 2^63 with the default coefficients. Asserting \|state\| < 2^37 closes the gap; real states are near 2^33. Separately, section 3's b1 is exactly −2.0 = −2^25, the most negative 26-bit value: it fits, with no room to spare. |
| O5 | 4 | The N9 parameter counts (8,274 for v1) exclude BatchNorm, and the FP32 SeizureNet1D has 160 more BN affine parameters. Proposal: count conv and linear parameters, which equal the folded model's count. |
| O6 | 5, 7 | The element order inside each DEBUG_LAYERS tensor is not specified (DEBUG_TAP is time-major). Proposal: channel-major `[c][t]`, as stored in the ping-pong buffers. |
| O7 | 7 | `hw/rtl/cycle_counter.v` is used but `hw/rtl/` is not in the layout. Proposal: add it. |
| O8 | 8 | Names disagree. H7 and Definition of done say `seizure_accel.bit` / `.hwh` (DoD puts them in `hw/build/`), but Task 8.2 says `hw/build/out/seizure.bit`. The layout names `bd_pynqz2.tcl` and `build.tcl`, but Phase 8 names `build_bd.tcl` and `build_bitstream.tcl`. The DMA length register is 23-bit in H7 but 26-bit in Task 8.1. |
| O9 | 9 | `board/` layout: the layout lists `driver.py`, `verify.py` and `benchmark.py`, but Phases 9–11 use `board/driver/seizure_accel.py`, `board/verify/{run_vectors,replay_stream}.py`, `board/benchmark/bench.py` and `board/demo/run_demo.py`. `_golden` lists `filter.py` (the module is `filter_fixed.py`) and also needs `fixed.py` and `alarms.py`. Register offsets come from `ip.register_map` in H1 but from generated constants in Task 9.2. The golden model's optional numba import clashes with R11 on the board. "Unpack output as H4" in Task 9.2 probably means H2. |
| O10 | 9 | Does `make deploy` use rsync over SSH (Toolchain) or scp (Task 9.1)? |
| O11 | 10 | The benchmark covers "1, 2, 4 and 8" channels, but H1 allows 2, 4, 6 and 8. The C baseline file is `cnn_int8.c` in the layout but `cnn_int.c` in Task 10.1. Task 10.4 says `channels.selected`, but the key is `data.channels`. |
| O13 | 2, 4 | chb23 loso_04 and chb23's chronological fold, which is identical to it, have no interictal window outside their test block (the last block), so they can neither train nor validate on interictal data (D26). Proposal: skip both in per-patient training and evaluation, and list them as skipped in the results. |

Settled on 2026-12-07: O2, the validation set (D14), and then O12, folds that lack a class, which replaced that rule (D26).
