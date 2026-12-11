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

Outcome: on 2026-12-07 the repository was pushed to a private GitHub repository, and the `ci` workflow passed on its first run, at `bc23f54`. The user checked the result on the repository's Actions page. The check is now ticked, which completes Phase 0's gate; Phases 1 to 3 ran while it was open.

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

### D27. Snyder worked example: tolerance 0.001 (O3)

On 2026-12-07 the user settled O3. The formula stays exactly as Task 2.3 writes it. The required test compares λ, chance sensitivity and p with the spec's figures (0.205, 0.263 and 0.118) within an absolute 0.001. The code gives 0.20526, 0.26249 and 0.11712.

### D28. Folds that cannot train are skipped (O13)

On 2026-12-07 the user settled O13. A fold whose training windows lack a class is skipped in training and evaluation. The results file and the report list it with the reason.
- Only chb23 loso_04 and chb23's chronological fold, which is identical to it, are skipped.
- chb23's pooled LOSO result uses its other four folds, and chb23 has no chronological result.
- The rule is `eval/metrics.skip_reason`, so later phases apply it the same way.

### D29. Alarm and threshold details (Task 2.1)

- **Smoothing.** Each window's last n scores are summed directly, not by differencing a running total, so n = 1 returns the scores exactly. Smoothing in a sub-stream (validation or test) restarts at three places:
  - its first window, so a test block always starts fresh;
  - every segment start;
  - every place where its rows jump.
- **Alarm time and refractory period.** An alarm is raised at its window's end time. The refractory period counts clock time, recording gaps included.
- **Candidate thresholds.** The distinct values of `np.percentile` (linear interpolation) at 0, 0.5, …, 100 of the smoothed scores of the whole validation stream, every label included.
- **The search.** It scans from the lowest candidate up and stops at the first that meets the target. It does not bisect, because the false-alarm count need not fall as the threshold rises: an earlier alarm's refractory period can hide later ones. The highest candidate, the largest score, always qualifies, since no score lies above it.
- **Validation false alarms.** They use Task 2.2's definition (D30), with the seizure onsets outside the test block (R2).
  - Interictal hours are interictal windows × `eval_hop_s`.
  - A false-alarm count exactly equal to target × hours passes.
- **Fallback.** When the validation stream holds under 1 interictal hour, the threshold is chosen on the interictal windows of the fold's whole training-fold stream, validation part included.
  - That stream is the training blocks, less the boundary buffer and the test seizure's preictal windows (`splits.training_stream_rows`).
  - Smoothing restarts wherever those rows jump.
  - The model has seen these windows in training. This is the spec's fallback; it is logged per fold and listed in the report.
- **NumPy only.** `eval/alarms.py` imports only the standard library and NumPy, so Task 9.4 can copy it to the board; `tests/test_import_rules.py` checks this. For the same reason `choose_threshold` reads the config by attribute instead of importing it. It takes the stream's window end times and break flags as keyword arguments beyond the spec's signature.
- **Constants.** `PERCENTILE_STEP = 0.5` and `MIN_VAL_INTERICTAL_H = 1.0` come from the task text, and the config has no keys for them.

### D30. Event scoring details (Task 2.2)

- **Scored seizure.** Each test block scores its own seizure. Any other seizure in the block is not scored, but its onset can still excuse an alarm.
- **Correct alarm.** An alarm at t_a is correct when t_a + sph ≤ onset ≤ t_a + sph + sop, closed at both ends.
- **False alarm.** "Raised during interictal time" means the alarm's window is labelled interictal. With the default config no onset can lie in such an alarm's prediction span, because interictal windows lie 4 h from every seizure. The onset clause is implemented anyway, for other configs.
- **Test time.** Each window stands for [t_start, t_start + hop), which is the window itself at the default 2 s hop. Test time is the union of these, so recording gaps are not test time.
- **Time in warning.** TiW is the share of test time covered by the union of [t_a, t_a + sph + sop]. A warning that runs into a gap or past the end of the block counts only where it overlaps test time, so TiW never exceeds 1.
- **Undefined FPR/h.** A stream with no interictal window has no FPR/h; it is shown as "–". Medians leave such patients out, and the report counts them.

### D31. Pooling and summary (Task 2.4)

- **Pooled counts.** Per patient, the LOSO folds' seizures, predicted seizures, false alarms, interictal hours, test hours and warning hours add up, because their test blocks are disjoint. TiW is total warning time over total test time, and the chance test runs on the pooled numbers.
- **Above chance.** A patient is above chance when p < `evaluation.alpha`, strictly.
- **Window AUC.** It uses the raw scores, not the smoothed ones, of the test windows labelled preictal or interictal, pooled over the patient's folds; each fold's model scores its own block. It is undefined when only one class is present, as for chb23's LOSO folds, whose test blocks hold no interictal window.
- **Medians.** They use NumPy's median, which averages the middle two values for an even count.
- **Chronological fold.** It is pooled on its own. It is the same fold as the last LOSO fold (D26), so its numbers repeat that fold's.

### D32. Surrogate test (Task 2.3, off by default)

With `evaluation.surrogates` = R > 0, the test works as follows.
- Each scored onset moves to a time drawn uniformly over its own block's test time (D30). This is repeated R times, and sensitivity is recomputed at the same alarms each time.
- p = (1 + number of surrogates that predict at least as many seizures) / (1 + R).
- The generator is seeded from the config seed and the case name.

The default config leaves the test off.

### D33. Band-power features (Task 2.5)

- **Welch settings.** Welch uses 256-sample segments: 1 s at 256 Hz, which gives 1 Hz bins and three half-overlapping segments per 2 s window. It uses SciPy's defaults otherwise: a Hann taper, each segment's mean removed and a one-sided density. The window's own mean is removed first, as the task says.
- **Bands.** Band [lo, hi) takes the bins at lo ≤ f < hi, so 0.5–4 Hz is the 1, 2 and 3 Hz bins. Band power is the sum of density × bin width.
- **Feature value.** The feature is the natural log of band power. Power below 1e-6 counts² is raised to that floor, which only a flat channel reaches.
- **Input.** Features come from the raw int16 caches, in counts at the case's common scale (N2). They are ordered channel by channel: feature c·5 + b is band b of channel c. Units do not matter after standardisation.
- **Reading.** Each file's cache is read once, and a window that both tables hold is computed once.

### D34. Baseline classifier and command (Task 2.5)

- **Model.** scikit-learn's `LogisticRegression(class_weight="balanced", max_iter=1000)`, otherwise at its defaults (L2 penalty, C = 1, lbfgs), with `random_state` set to the config seed.
- **Standardisation.** Features are standardised by a `StandardScaler` fit on the fold's training windows only (R3).
- **Training and scoring.** It trains on the fold's training windows at the 1 s training hop and scores every window of the 2 s evaluation stream with the decision function. The fold evaluation reads only the rows it needs.
- **Command.** `seizure baseline` (`make baseline`) writes `results/baseline/results.json` and `reports/phase2_baseline.md`. The results file is committed, like other results JSON.
  - Like `build-data`, it runs cases in parallel with `--jobs` and takes `--cases` and `--report`.
  - It exits with status 1 if the random-score check fails (D35).
- **New modules.**
  - `eval/metrics.py` also holds the per-fold evaluation (`plan_fold`, `evaluate_fold`).
  - `eval/report.py` writes the results file and renders the report from it, so no number is typed by hand.
  - `features/bandpower.py` and `train/baseline.py` are as the task names them.

### D35. Random-score check (Task 2.6)

- **Noise.** Every fold of every patient gets independent N(0, 1) scores, one per stream window. They are drawn afresh for each of the 200 repetitions (`CALIBRATION_REPEATS`, from the task text).
- **Pipeline.** The noise goes through the whole evaluation: threshold choice with its fallback, alarms, events, pooling and the chance test. Skipped folds stay skipped.
- **Seeding.** The generator is seeded from the config seed and the case name, so the result does not depend on `--jobs`.
- **Verdict.** LOSO and chronological are checked separately, over patient × repetition trials. A scheme passes unless a one-sided exact binomial test finds its share above alpha, at level alpha. The report also gives a two-sided exact 95% interval.

### D36. Evaluation protocol confirmed (HUMAN)

On 2026-12-07 the user read `reports/phase2_baseline.md` and confirmed the evaluation protocol as built (D27–D35). That covers five points raised with the report:
- the threshold targets 0.15 false alarms per validation interictal hour, while the baseline reaches 0.88 per hour on test data;
- 10 folds choose their threshold on training-fold interictal scores, because validation held under 1 interictal hour;
- smoothing restarts after every recording gap and at the start of each test block;
- time in warning counts recorded test time only (D30);
- the chronological fold repeats the last LOSO fold.

Models may now be trained against this harness (Phase 4).

### D37. Filter state bound: 2^37 (O4)

On 2026-12-07 the user settled O4. The golden filter checks that every state (`y`, `s1` and `s2` of every section) stays below 2^37 in magnitude, one bit tighter than N3's 2^38.
- **Why.** With states up to 2^38, `b1·x − a1·y` can reach 1.99 × 2^63 and overflow int64. Below 2^37 every sum stays under 2^63 for any 26-bit coefficients.
- **Effect.** None on real or test data. For any int16 input, the configured filters (60 Hz or 50 Hz notch) reach states of at most 2^32.3 and sums of at most 2^56.5. These figures come from the l1 norms of the state impulse responses and match an exact integer run on the worst-case input. The hardware keeps its 40-bit saturating states and 72-bit products.
- **Saturation.** N3's 40-bit saturation is still spelled out in `filter_ref`. No int16 input can reach it, so its tests start from large states.
- **Coefficient range.** Section 3's `b1` quantises to exactly −2^25, the most negative 26-bit value. The 26-bit check passes with no room to spare, as O4 noted.

### D38. Unsettled windows are treated like a recording gap (Task 3.4)

On 2026-12-07 the user chose how training and evaluation skip unsettled windows. This changes the protocol confirmed in D36, which did not yet have the rule.
- **Flag.** Both window tables gain a `settled` field. It is false when the window starts less than `filter.settle_s` (30 s) after its segment's start: the first 15 evaluation windows and the first 30 training windows of every file.
- **Folds.** Unsettled windows leave every fold's training, validation, validation-stream and test-stream rows, and the training-fold stream of the Task 2.1 fallback. They are not trained on, get no score, raise no alarm and count as neither test time nor interictal time, as if each recording started 30 s later. Smoothing restarts at the first settled window, as it does after any jump in the stream's rows.
- **Size.** The rule removes 0.5% of windows: 6,975 of the 1,373,749 evaluation windows of the 16 included cases.
- **Inclusion.** Patient inclusion (Task 1.6) still counts every labelled window, settled or not. No case sits near a threshold: the smallest included case has 4.7 interictal hours and the largest excluded one 1.6, so the rule changes no inclusion.
- **Re-runs.** `make data` rebuilds the window tables and folds, and `make baseline` re-runs Phase 2 on them, so that Phase 4 is compared with the baseline on the same windows.
- **Outcome.** `make data` includes the same 16 cases and passes the leakage check on all 96 folds. The baseline barely moves:
  - LOSO: none above chance, median sensitivity 0.29 and median FPR/h 0.88, as before; median time in warning 39.1% (was 39.4%). Predicted seizures change in four patients (chb01 5 → 3 of 7, chb05 3 → 2, chb13 0 → 1, chb14 3 → 2), as thresholds and smoothing shift a little.
  - Chronological: the median sensitivity falls from 1.00 to 0.00, because chb01's last seizure is no longer predicted: 7 of 15 patients predict their last seizure, against 8. With one seizure per patient, this median flips on a single seizure.
  - One more fold, chb14 loso_04 (0.99 validation interictal hours), takes the Task 2.1 fallback: 11 folds instead of 10.
  - The random-score check still passes: 0.9% (LOSO) and 0.6% (chronological) of trials called above chance.

### D39. Layout and CLI additions for Phase 3

- **Modules.** `src/seizure/data/filtered.py` drives `seizure filter-golden` (coefficient files, SNR check, cache, input shifts, results and report). `src/seizure/data/filter_report.py` holds the SNR check, the frequency responses, the state bound and the report text. The golden modules hold only what the board can run (D40).
- **Outputs beyond the spec's.**
  - `results/filter/results.json`, committed like the baseline's;
  - `reports/figures/phase3_filter_response.png`, the report's figure;
  - `<interim>/<case>/filt/manifest.json` beside each case's cache, with the coefficients, the format, the files and provenance.
- **Tests.** `tests/golden/` for the golden modules, and `tests/data/test_filter_report.py` and `tests/data/test_filtered.py`. The synthetic dataset fixture moved from `tests/train/conftest.py` to `tests/conftest.py`, so the data tests share it.
- **CLI.** `filter-golden` takes `--cases`, `--jobs` and `--report`, like `baseline`. It exits with status 1 if a case fails or the SNR is below 80 dB.

### D40. Filter design and golden filter details (Tasks 3.1 and 3.2)

- **No SciPy in the golden package.** The board runs the golden filter and has no SciPy (R11, O9). `design_sos` therefore ports SciPy 1.17.1's `iirnotch` and `butter(..., 'bandpass', output='sos')` to NumPy: the analogue prototype, prewarping, the low-pass to band-pass transform, the bilinear transform, and `zpk2sos` with SciPy's "nearest" pairing. Tests compare it with SciPy bit for bit: the configured design with either notch, notches at four frequencies and three Q values, and band-passes of order 2, 4 and 6 over six bands. Only even orders are built, and N3 needs order 2.
- **Errors.** `quantize_sos` raises `ValueError` when a coefficient falls outside 26 bits, so the check survives `python -O`. For the same reason the state check raises `StateRangeError`, a subclass of `AssertionError` that names the channel and sample.
- **Format.** `FilterFormat.from_config` takes the coefficient and state fraction bits and the state width from `cfg.filter`. The state bound is derived from the coefficient format, 2^(61 − coef_frac_bits), which is 2^37 for Q2.24 (D37).
- **Speed.** numba compiles the kernel on first use and caches it. `backend=` picks numba or NumPy. The NumPy fallback loops over samples, vectorised across channels. Both are tested equal to `filter_ref`. With numba, an hour of 4-channel signal filters in about 30 ms.
- **Files.** Each coefficient JSON holds a version, the layout, the fraction bits, the integer coefficients, the float design and its parameters, and provenance. `load_coeffs` checks the version, the shape and the 26-bit range.

### D41. SNR check details (Task 3.3)

- **Comparison.** The integer output is compared at the state scale (y / 2^16, in counts), before N4 rounds it to int16. The reference is `scipy.signal.sosfilt` with the unquantised float64 design. The error therefore holds coefficient quantisation and the rounding inside the filter; it leaves out N4's final half-count rounding, which belongs to the output format rather than the filter.
- **Signal.** The spec gives no amplitudes, so I used typical scalp EEG amplitudes, in counts at about 0.39 µV per count, with random phases from the config seed:
  - 1/f noise (white noise shaped to power ∝ 1/f), 80 counts RMS (about 31 µV);
  - a 10 Hz sine of 50 counts (20 µV);
  - drift at 0.02 Hz of 500 counts (195 µV);
  - mains hum of 250 counts (98 µV) at the notch frequency.
- **Result.** 83.1 dB, near the spec's "about 84 dB". The rounding noise has a fixed size, so the SNR depends on the signal's amplitude: at a quarter of these amplitudes it is about 74 dB.
- **50 Hz.** The 50 Hz set is checked the same way, with 50 Hz hum, and reported (83.1 dB). Only the configured notch's result decides the gate.

### D42. Cache and input shift details (Tasks 3.4 and 3.5)

- **Cache.** Each usable file is one segment. The filter resets at its start and runs over all of it, in chunks of 2^20 samples with the state carried over; a test checks that this equals one call. Files without every configured channel have no raw cache (Phase 1), so they have no filtered cache either. The `.npy` files are written atomically, and the whole cache is rebuilt on every run (under a minute for the 16 cases).
- **Samples for the shift.** A fold's shift is chosen on the y16 samples that its training windows cover: each sample once, even where the 1 s-hop windows overlap, with all channels pooled. Validation windows are left out (R2). Training windows are all settled (D38).
- **Percentile.** NumPy's default definition, linear interpolation between order statistics, computed exactly from a histogram of the int16 values.
- **Rule.** I kept the rule as written: the smallest s with p99.9 / 2^s ≤ 127. With N4's round-half-up shift, values up to 127.5 · 2^s would still fit, so the rule is slightly conservative.
- **Storage.** Phase 4's fold results do not exist yet, so each fold's shift is stored in `results/filter/results.json` under its case and fold name, and Phase 4 copies it into each fold's own results. A number in `quant.input_shift` replaces the choice for every fold.
- **Saturation.** The report gives the share of samples whose x8 saturates at the fold's shift, on its training samples and on its test block's settled windows. The test share is descriptive only.
- **Patient percentiles.** The report's per-patient |y16| percentiles pool every settled sample of every file: every sample from `settle_s` on, whether or not a window covers it.

### D43. Frequency response and state bound in the report

- **"Fixed" response.** This is the exact response of the quantised coefficients (each integer ÷ 2^24), from `sosfreqz`. The largest passband difference is taken over 4,000 log-spaced points from 0.5 to 40 Hz (+0.50 mdB, at 0.78 Hz).
- **Measured gain.** To show that the integer arithmetic does not change the response, the report also drives the integer filter with sines at nine frequencies. The measured gain matches the quantised response to within 2 × 10^-8.
- **Figure.** It has two panels on a log-frequency axis: gain from 0.1 to 128 Hz for both designs, and fixed minus float across the passband. Gains below −80 dB are drawn at the axis floor.
- **State bound.** The report gives D37's bound from the l1 norms of the state impulse responses, computed in float64 with the quantised coefficients: 2^32.32, at the output of section 3.

## 2026-12-08

### D44. Parameter counts: convolution and linear layers (O5)

On 2026-12-08 the user settled O5. The Task 4.2 test counts the weights and biases of the three Conv1d layers and the Linear layer. That is N9's count and also the folded network's (N8): 6,226 for v0, 8,274 for v1 and 7,762 for v2 on 4 channels, and 8,722 for v1 on 8 channels.
- **BatchNorm.** The FP32 network's BatchNorm adds a scale and a shift per channel, 160 in all (2 × (16 + 32 + 32)). Its running statistics are buffers, not parameters. `batchnorm_parameters` counts the 160, and the results files and the report give them separately.
- **Other N9 columns.** `arch_stats` computes the weight bytes, MACs per window and receptive field with N9's formulas. The tests compare them with N9's table and with the network built from the same layers.

### D45. Optimisation details (Task 4.3)

- **Epoch size.** On 2026-12-08 the user chose the epoch size: each epoch draws, with replacement, as many windows as the fold's training set holds. The sampler weighs each window by the inverse of its class's count, so both classes are drawn equally often on average. A preictal window is drawn several times per epoch; most interictal windows are drawn once or not at all.
- **Optimiser.** `torch.optim.AdamW` over every parameter, biases and BatchNorm included, with `train.lr` (1e-3), `train.weight_decay` (1e-4), PyTorch's default betas and eps, and no learning-rate schedule. The loss is plain cross-entropy over the two logits; the sampler does the balancing.
- **Batches.** 256 windows. If an epoch's last batch would hold a single window, that window is left out, because BatchNorm needs two in training mode.
- **Early stopping.** After each epoch the network scores the fold's validation windows in eval mode, without augmentation, and the window AUC is computed with preictal as positive. An epoch counts as better only if its AUC is strictly higher, so a tie keeps the earlier epoch. Training stops after `train.early_stop_patience` (10) epochs without a better one, or after `train.epochs_fp32` (60), and the best epoch's weights are restored. Each fold's history of training loss, validation loss and validation AUC is saved for the report's curves.
- **Initialisation.** PyTorch's default, drawn from the fold's torch seed (D47).

### D46. Datasets and augmentation (Task 4.1)

- **Splits.** `train` and `val` are the fold's training and validation rows of the training-window table (1 s hop; validation per D26). `test` is the test block's rows of the evaluation stream (2 s hop). Each split keeps only labelled, settled windows (D38). The Phase 2 harness scores its own stream rows (validation stream, training-fold stream for the fallback, test stream) from the same cache, without augmentation.
- **Inputs.** x8 = sat(rshift_round(y16, input_shift), 8) from the filtered cache (Task 3.4), with the fold's shift from `results/filter/results.json` (D42), as float32. Nothing else is scaled.
- **Cache check.** A case's cache is refused if its manifest lists other filter coefficients than the config's (R9), or if its timeline holds other channels than `data.channels`.
- **Amplitude.** One factor per window, uniform on `train.augment.amplitude_scale` ([0.8, 1.2]). It multiplies y16, the result is rounded half up and saturated to int16, and then N4 applies. The augmented windows therefore saturate as the board would.
- **Time shift.** A window's start moves by a whole number of samples drawn uniformly from [lo, hi], at most `train.augment.time_shift_samples` (64) either way. It may move later only when the next row of the training table is also one of the fold's training windows, in the same segment, one hop (256 samples) later, with the same label and seizure. Moving earlier needs the same of the previous row. A moved window then lies inside two neighbouring training windows: inside the label's allowed span, the recording and the settled part. It covers only samples that training windows already cover (R1). A window at either end of a run moves only inward, and a lone window does not move. A shift larger than the hop is refused.
- **Draw order.** For each batch the shifts are drawn first, then the factors, from the fold's augmentation generator. Validation and test windows are never augmented.

### D47. Runs, outputs and resuming (Task 4.3)

- **Four runs.** One `make train` per run: v1 on 4 channels (`configs/experiments/external_data.yaml`), v0 (`external_v0.yaml`), v2 (`external_v2.yaml`) and v1 on 8 channels (`external_ch8.yaml`). Configs cannot be stacked, so each run has its own file. The external files only point the data paths at the SU700 drive; `model_v0.yaml`, `model_v2.yaml` and `ch8.yaml` define the variants.
- **Eight channels.** `ch8.yaml` now has its own data tree (`data/interim_ch8` and `data/processed_ch8`; `ch8/interim` and `ch8/processed` on the SU700 drive) and its own results folder, `results/ch8`. Building it leaves the 4-channel caches and the Phase 1–3 results alone. `seizure build-data` and `seizure filter-golden` build it like the 4-channel tree, including each fold's input shift (D42, pooled over the 8 channels). Every usable file of the 16 included cases holds all 8 channels, so the cases, windows and folds should be the same; this is checked after building.
- **Outputs.** Each trained fold writes `<results>/fp32/<variant>/<case>/fold_<i>/`, where i is its test block:
  - `model.pt`: the weights and the fold's metadata;
  - `metrics.json`: provenance, seeds, class counts, the training history and the evaluations;
  - `scores.npz`: the scored stream rows and the validation scores, compressed. The scores are stored as float32, the precision the network computes in, so nothing is lost; this Mac's disk has about 1 GB free.

  `<results>/fp32/<variant>/results.json` collects the run. As for every result, only the JSON files are committed.
- **Chronological fold.** It has the same training, validation and stream rows, test block and input shift as the patient's last LOSO fold. One model is trained for both and evaluated under each name, and the results list the chronological fold as `trained_as` that LOSO fold. A fold that cannot train is skipped and listed (D28).
- **Seeds.** Each fold's seeds come from NumPy's `SeedSequence([seed, 4, crc32(case), crc32(fold)])`, spawned into four: Python's and NumPy's global generators, torch (initial weights), augmentation and the sampler. They do not depend on the variant. Every run therefore draws the same windows, shifts and factors in the same order, so the four runs are paired.
- **Determinism.** Training runs on the CPU with one thread and `torch.use_deterministic_algorithms(True)`; both settings are restored after each fold. Tests check that a re-run reproduces a fold's scores bit for bit, and that two workers give the same results as one.
- **Parallel folds.** `--jobs N` (`make train JOBS=N`) trains N folds at once in worker processes, largest training sets first.
- **Resuming.** A re-run reuses a fold when its `metrics.json` carries the same config hash and git commit, and its `model.pt` and `scores.npz` exist. It re-evaluates the saved scores. A tree with uncommitted changes gives a commit ending in `-dirty`. So the code is committed before training starts, and tracked files are not edited while a run is going.
- **Layout and CLI.** The modules are `models/cnn.py`, `train/dataset.py`, `train/train_fp32.py` and `train/fp32_report.py`, with tests in `tests/models/` and `tests/train/`. `seizure train` takes `--cases` and `--jobs`. `seizure train-report`, which the spec does not name, writes the Phase 4 report from the runs given with `--run` (D48). `make train` and `make train-report` pass `JOBS` and `TRAIN_RUNS` on. The report's figure is `reports/figures/phase4_training_curves.png`.

### D48. Variant choice, fixed before any training (Task 4.4)

- **Rule.** The chosen run has the highest mean validation window AUC over all trained folds of all included patients, each fold at its kept epoch. Each trained model counts once, so the chronological fold, which reuses the last LOSO fold's model, is not counted twice. Patients with more seizures have more folds and weigh more. A tie (equal means) goes to fewer parameters (D44), then to fewer channels. Per-patient means are reported but do not enter the rule.
- **Comparability.** `train-report` refuses runs that trained different folds or come from different git commits.
- **Recording the choice.** `seizure train-report` (`make train-report`) reads only the runs' validation sections. It writes `results/fp32/selection.json` with a SHA-256 over the rule, each run's numbers and the choice, then stops with status 4 and prints the decision entry to add. It writes the report and its test tables only once `docs/decisions.md` at HEAD quotes the first 16 hex digits of that hash. The report names the oldest commit whose diff contains the hash (`git log -S`), so git history shows the choice before the test tables. That entry will be D49.
- **Training curves (Task 4.5).** The three representative patients of the chosen run are those with the highest, the median (the ⌈n/2⌉-th highest) and the lowest mean validation AUC over their folds. For each, the plotted fold is the one whose validation AUC is the patient's median in the same sense. Ties go to the earlier name. Like the choice, this uses validation numbers only.

### D49. Variant chosen: v1 with 8 channels (Task 4.4)

Chosen variant: **v1, 8 channels**, by the rule of D48 (highest mean validation window AUC over the trained folds of all included patients (each fold's best epoch); a tie goes to fewer parameters, then fewer channels).

| Run | Parameters | Trained folds | Mean validation window AUC |
|---|---:|---:|---:|
| v0, 4 channels | 6,226 | 79 | 0.7573 |
| v1, 4 channels | 8,274 | 79 | 0.7586 |
| v2, 4 channels | 7,762 | 79 | 0.7673 |
| v1, 8 channels (chosen) | 8,722 | 79 | 0.7763 |

Selection sha256 `ff266b5c554f40f8` (`seizure train-report`, git commit `75ca98cbcf1d`). No test result was read to make this choice.

- **Runs.** All four were trained with `make train` at commit `75ca98c` on 2026-12-08, on the data on the SU700 drive (`configs/experiments/external_v0.yaml`, `external_data.yaml`, `external_v2.yaml` and `external_ch8.yaml`). Each trained the same 79 models in 16 cases and skipped the same two chb23 folds (D28). `results/fp32/selection.json` holds every run's numbers and the full hash.
- **Recorded before the test tables.** This entry is committed before `seizure train-report` writes `reports/phase4_fp32.md`; until then the command stops with status 4 (D48).

### D50. Phase 5 runs on the chosen run's config (user decision)

The chosen variant uses 8 channels, but `configs/default.yaml` keeps the spec's 4 channels. On 2026-12-08 the user chose to run Phase 5 with the config that trained the chosen run, `configs/experiments/external_ch8.yaml`: `make quant CONFIG=configs/experiments/external_ch8.yaml` and `make vectors CONFIG=configs/experiments/external_ch8.yaml`. The QAT models, profiles and results go under `results/ch8/`, next to the FP32 models they start from; the vectors go to `vectors/` as usual. `configs/default.yaml` is unchanged, so the Phase 1–4 outputs still match it. The alternative, making 8 channels the default, would have changed the default config's hash and data paths.

### D51. DEBUG_LAYERS element order: channel-major (O6, user decision)

Inside each tensor that `DEBUG_LAYERS` returns (conv1 after pooling, conv2 after pooling, conv3, then `g`), the elements are channel-major: all time steps of channel 0, then channel 1, and so on (`[c][t]`), the order in which they sit in the activation buffers. The uint8 values are packed 4 per word as H2 says, first value in bits 7:0, and each tensor starts on a new word. `expected_layers.bin` in the test vectors uses the same layout. `DEBUG_TAP` stays time-major, channel-minor (H2). The user settled this on 2026-12-08.

### D52. How each Brevitas setting of Task 5.2 is achieved (Brevitas 0.13.4)

`models/qcnn.py` builds `QuantSeizureNet` from the folded network (Task 5.1):

- **Input `QuantTensor` of scale 1, zero-point 0, 8-bit signed.** `quant_input` wraps each x8 window in `IntQuantTensor(x, scale=1, zero_point=0, bit_width=8, signed=True)`. The data are already N4's integers, so no input quantiser runs; a `QuantIdentity` with a fixed scale of 1 would do the same.
- **`QuantConv1d` with `Int8WeightPerTensorFixedPoint` and `Int32Bias`.** Used unchanged, with `return_quant_tensor=True`.
  - The weight quantiser is signed and narrow-range (`narrow_range=True`, so [-127, 127]). Its per-tensor scale comes from the current max |w| (`STATS`/`MAX`, recomputed at every step, not learned), rounded up to a power of two (`CeilSte` in the log2 domain): S_w = 2^ceil(log2(max|w| / 128)). The largest weight therefore maps to between 64 and 127, so few weights sit at ±127; the Phase 5 report gives the share.
  - Weights round as Brevitas rounds them (half to even). Export reads the integers back with `quant_weight().int()`, so it matches by construction.
  - `Int32Bias` rounds b / (S_w · S_in) into int32 with `torch.round`; export uses the same expression.
- **`QuantReLU` with `Uint8ActPerTensorFixedPoint`.** Subclassed as `Uint8ActPoT` with three changes:
  - `float_to_int_impl = RoundHalfUpSte` (floor(x + 0.5) with a straight-through gradient): N1's `rshift_round` rounds ties up, while Brevitas's default `round_ste` rounds them to even.
  - `scaling_stats_momentum = None` and `collect_stats_steps = 2^31 − 1`: statistics are gathered only by the calibration pass (D53), which then fixes the scale.

  The scale stays a learned per-tensor parameter (`PARAMETER_FROM_STATS`), restricted to a power of two with `CeilSte`. The output is 8-bit unsigned: [0, 255].
- **`QuantMaxPool1d`.** Brevitas 0.13.4 has none. `F.max_pool1d` on the `IntQuantTensor` returns an `IntQuantTensor` with the same scale (Brevitas's `__torch_function__` handler), which is what that layer did. It drops any remainder, as N5 does.
- **Global average pooling.** `HalfUpMean` averages the integer values over time and rounds half up, at conv3's scale: N6's rshift_round(Σ_t a, 5). Brevitas's own average pool truncates, so it is not used. The gradient is that of the plain mean.
- **`QuantLinear` with `Int8WeightPerTensorFixedPoint` and `Int32Bias`.** As for the convolutions. It returns float logits z = (W · g + b) · S_w,fc · S_g; the score in integer units is (z1 − z0) / (S_w,fc · S_g).
- **Weights in [-127, 127].** Guaranteed by `narrow_range=True`; `blob.validate` also rejects -128.
- **Exact arithmetic.** Every scale is a power of two and every integer stays below 2^24, so float32 holds every product and sum exactly. The model therefore equals the golden model bit for bit, provided its convolutions only multiply and add.
  - PyTorch's NNPACK backend breaks that: it computes stride-1, undilated convolutions of a batch of 16 or more with FFT or Winograd transforms, which land a few ulps off. The v0 and v2 tests found it: conv3 values on a rounding tie rounded the other way.
  - The model therefore runs its convolutions with NNPACK off (`exact_convs`). v1's dilated conv3 never used NNPACK; with it off, a v1 QAT step is about 10% faster.
- **Tests.** `tests/models/test_qcnn.py` checks that every scale the model reports is an exact power of two: input, weights, accumulators, activations, pools, g and FC. It checks after calibration and after a QAT step, in both modes. It also checks that an exported profile reproduces the model's layers, logits and scores exactly for v0, v1 and v2.

### D53. Calibration of the activation scales (Task 5.3)

Before QAT, each activation scale is set from one pass over the fold's training windows:

- Every window is used once, in table order, without augmentation, in batches of `train.batch_size`, with the model in training mode and no gradients.
- Brevitas records the 99.999th percentile of each ReLU output per batch (its default for `Uint8ActPerTensorFixedPoint`) and averages it over the batches to give P.
- `init_scale()` then sets the scale to 2^ceil(log2(P / 256)), and QAT learns it from there.

Calibrating on all the training windows costs one inference pass and leaves nothing to tune. A config key for a smaller calibration set would have changed every config's hash, because `config_hash` covers the whole config, and so broken the hash check of the Phase 4 results. Phase 5 adds no config keys for that reason. Each fold records its validation AUC right after calibration (`calibrated_val_auc`).

### D54. QAT schedule and the kept epoch (Task 5.3)

- **Schedule.** QAT reuses Phase 4's `fit` (D45–D47): `train.epochs_qat` epochs (15) at `train.lr_qat` (2e-4), with a fresh AdamW at Phase 4's weight decay and batches of 256. It keeps the class-balanced sampler, the augmentation (amplitude scale and time shift) and early stopping on the fold's validation window AUC after `train.early_stop_patience` epochs (10). The validation AUC is the Brevitas model's, which for INT8 is bit-exact with the golden model.
- **Kept epoch.** The best QAT epoch is kept. The calibrated state before the first epoch is not a candidate, so every profile is a QAT model.
- **Seeds.** Each fold's seeds come from `SeedSequence([seed, 5, crc32(case), crc32(fold)])`, where Phase 4 uses key 4. They are the same for the INT8 and INT4 runs, which therefore differ only in bit width.
- **Determinism.** Training runs on one CPU thread with deterministic algorithms, as in Phase 4.
- **`fit` and `predict`.** Both now take any module, and `fit` takes optional `epochs` and `lr`. Phase 4's defaults are unchanged.
- **Result (2026-12-09).** On the chosen run, INT8 calibration alone kept FP32's validation AUC (median change −0.0002 over 79 folds). The kept QAT epoch then scored below the calibrated state in 65 folds (median −0.012; mean 0.7505 against 0.7752). Part of that gap is selection, since FP32's kept epoch, and so the calibrated state, was chosen on the same validation data. The rule was fixed before the run, so it stays; changing it would mean re-running `make quant` (about 6 h) and `make vectors`. For INT4, QAT raised the calibrated validation AUC in 54 of 79 folds.

### D55. The INT4 comparison run (Task 5.6)

INT4 is a second QAT run with `quant.weight_bits = quant.act_bits = 4`, made in memory by `int4_config`:

- **Weights.** 4-bit and narrow-range, in [-7, 7], with S_w = 2^ceil(log2(max|w| / 8)). The FC weights are 4-bit too.
- **Activations.** 4-bit unsigned, in [0, 15], with scale 2^ceil(log2(P / 16)), rounded half up.
- **Unchanged.** Biases stay int32, and the input stays the 8-bit x8 that N4 fixes. Everything else is the INT8 run's: the FP32 starting point, calibration, schedule and seeds.

INT4 exists in software only, since the accelerator and H4 are INT8. No profile is written. Its numbers come from the Brevitas model's scores, which are exact integers times a power-of-two score scale, and its thresholds are chosen on its own validation scores. Its outputs go to `<results>/qat/<variant>/w4a4/`, next to INT8's `w8a8/`. Its results record its own config hash and the INT8 config's hash, which the FP32 models must match.

### D56. Each profile's default alert threshold

`default_alert_thresh` (H4) is the fold's LOSO threshold rounded down and saturated to int32. The harness chooses that threshold on smoothed golden scores, by the Phase 2 rules.

For an integer score s, s > t holds exactly when s > floor(t). The window decision of N6, `score > default_alert_thresh`, therefore agrees with the harness's comparison for every window score. Smoothing over `alarms.smooth_windows` windows remains the PS software's job (Phase 11), with the same threshold.

The chronological fold has no profile of its own: it uses the patient's last LOSO model (D47), whose profile carries that LOSO fold's threshold.

### D57. Brevitas–golden agreement (Task 5.6)

The agreement rate is counted over every LOSO test window of every trained fold. It compares the window decision of N6, `score > default_alert_thresh`, between the Brevitas score in integer units, (z1 − z0) / (S_w,fc · S_g), and the golden score.

The report also gives:

- the agreement of the harness's decision (smoothed score above the fold's threshold) on the same windows;
- how many scored windows (every threshold and test row) have equal scores.

The target is at least 99% (Task 5.6). With exact arithmetic (D52), the rate should be 100%.

### D58. Vector file conventions (Task 5.7)

- **Words.** Files are little-endian 32-bit words, as in H3 and H4.
- **Input and flags.** `input.bin` is the H3 stream of every window, back to back. `flags.bin` holds one uint32 per window: bit 0 is `RESET_FILTER` and bit 1 is `BYPASS_FILTER` (H1).
- **Flag semantics.**
  - `RESET_FILTER` zeroes the filter state before the window.
  - `BYPASS_FILTER` takes the window's input as y16 and leaves the filter state untouched, so the next filtered window continues from the state before the bypass.
  - With both bits set, the state is zeroed and the window is bypassed.
- **Expected outputs.**
  - `expected_y16.bin` is packed as the input.
  - `expected_x8.bin` holds the x8 words of `DEBUG_TAP`: time-major, channel-minor, four per word.
  - `expected_layers.bin` holds the data words of `DEBUG_LAYERS`: conv1 and conv2 after pooling, then conv3 and g, each channel-major (D51) and each starting on a new word.
  - The score word that `DEBUG_TAP` and `DEBUG_LAYERS` append is not repeated: it is the window's int32 in `expected_score.bin`.
- **`meta.json`.** It records:
  - the format version, window count, channel count and arch_id;
  - the profile's ID and shifts, and which windows reset or bypass;
  - the words per window of each file, the layer shapes and the layout;
  - the set's source, and every file's size and SHA-256.

  It holds no time stamps and no absolute paths, so a re-run writes the same bytes. `<results>/vectors.json` adds the provenance and one SHA-256 over every file of every set.

### D59. Which vector sets (Task 5.7)

- **Patient sets.** One per representative patient of the chosen run, picked by D48's rule from validation numbers only: highest, median and lowest mean validation AUC, each with its median fold. Each set is named after the case and holds that fold's profile.
  - The 100 windows are consecutive windows of the fold's test block. They come from the raw cache as raw samples, back to back in one segment, with the filter reset on the first.
  - Of all unbroken runs of 100, the one with the most preictal windows is used; a tie goes to the latest.
  - The samples are raw because the IP filters them itself. The reset on window 0 makes each set independent of the windows before it.
- **Edge sets.** Each holds 8 windows on the first patient set's profile, with the filter reset on window 0:
  - `zeros`: all-zero input;
  - `square`: full-scale square waves (+32767 and −32768), half-periods of 8 to 64 samples by channel;
  - `noise`: uniform int16 noise;
  - `impulse`: one full-scale sample per window, alternating in sign, so the filter rings into the next windows;
  - `reset`: the synthetic EEG-like signal of Task 3.3, with a second reset on window 4;
  - `bypass`: the same signal, with windows 4 and 5 bypassed and given int16 noise as y16.
- **`sample`.** Committed as `vectors/sample/`: the first patient set's profile and 4 windows of the synthetic EEG-like signal, with the filter reset on the first. The input is synthetic so that no recording enters git (R14); the profile holds only weights.
- **Randomness.** It comes from `SeedSequence([seed, 6, crc32(set name)])`.

### D60. Profiles: names, IDs and one per trained model (Task 5.4)

- **Names.** Each trained LOSO model gets one profile, `<results>/profiles/<case>_fold<i>.bin`, where i is its test block, as the spec names it; with D50 that is `results/ch8/profiles/`. Folds that cannot train (D28) get none.
- **IDs.** The profile ID is the patient number × 1000 + i, following H4's example; chb23's block 4, for instance, is 23004.
- **Checks.** Before a blob is written, it is unpacked and compared with the profile; the write is atomic and its SHA-256 is recorded. `seizure quant` checks every profile again before writing the report.
- **Not committed.** Like the other non-JSON results (D47), the blobs are not committed. The committed set `vectors/sample/` carries the one profile that CI and the HLS testbench need; the patient sets hold raw recordings, so they stay out of git (R14).

### D61. Phase 5 implementation notes

- **Layer table.** `golden/arch.py` holds N9's layer table, shared by the config, the models and the blob. `golden/` therefore needs neither PyTorch nor the config, as the import rules require.
- **`blob.unpack`.** It runs the loader's checks in H6 order (magic, version, length, arch, channels, CRC) and raises the code of the first that fails. It then validates the fields (N3–N5), including weights in [-127, 127].
- **Integer CNN.** It computes each convolution as one matrix product over gathered windows (im2col). The product is in float64 when every partial sum is provably below 2^53, and in int64 otherwise. Every accumulator and logit is asserted to fit in int32 (N7).
- **QAT outputs.** Each fold writes `<results>/qat/<variant>/<w8a8|w4a4>/<case>/fold_<i>/`, holding `model.pt`, `metrics.json` and `scores.npz`; each run writes its own `results.json`. Resuming follows D47, and for INT8 it also requires the profile's recorded SHA-256.
- **FP32 checks.** QAT refuses an FP32 model whose `metrics.json` records another config hash, or whose saved variant, channel count, input shift, case or fold differ.
- **Tests and disk.** `make test` runs `pytest --dist loadgroup`, so the Phase 5 end-to-end tests, which share one trained fixture, run on one worker. `tmp_path_retention_policy = "failed"` deletes a passing run's scratch datasets, about 2 GB with `-n auto`. Before this change, the three runs pytest keeps filled the Mac's disk on 2026-12-08. The user chose to keep the code, environment and git on the Mac, because the SU700 drive is exFAT and cannot hold their symlinks and permissions.

## 2026-12-09

### D62. Stages that cannot train (Phase 6, user decision)

Some patients have no labelled interictal window in the blocks a stage may use; their early blocks hold preictal windows only. In the 8-channel data's block census:

- block 0 holds no interictal window in six patients (chb01, chb03, chb06, chb14, chb17 and chb23);
- blocks 0 and 1 together hold none in four (chb03, chb06, chb14 and chb23).

The run's report lists the stages this actually affects.

On 2026-12-09 the user chose to carry stages forward:

- **Fine-tuning.** A fine-tuning stage whose blocks hold no labelled interictal (or no preictal) window keeps the previous stage's model and threshold, as a deployed system would. `ftB1` keeps `calibA`, and `ftB2` keeps `ftB1`. The kept profile is written again under the stage's own profile ID. Its `metrics.json` names the stage it kept (`carried_from`) and why, and the report marks every kept stage. The adaptation curve thus covers every included patient.
- **Reference.** `ps` cannot train where its training blocks (0 to K−1) hold no interictal window, or its validation tail lacks a class. It is reported missing, as D28 does for folds. Its `metrics.json` records the reason, and no `profile.bin` is written.

So a patient may have four profiles rather than the five the gate asks for. The report lists each missing `ps`.

### D63. Phase 6's config keys and the config hash

- **Spec keys.** `personalize` gains the five keys the spec names: `calib_minutes: 60`, `adabn_minutes: 15`, `ft_after_seizures: [1, 2]`, `ft_epochs: 20` and `ft_lr: 5.0e-4`.
- **Keys the spec leaves open.** All tunables live in `default.yaml`, so three more are added:
  - `ft_qat_epochs: 3` sets the length of the "short QAT pass" after fine-tuning. It runs at `train.lr_qat`. Phase 5 runs 15 QAT epochs for a whole model; a pass that trains only the classifier needs far fewer.
  - `base_epoch_windows: 100000` sets the windows drawn per epoch of a cross-patient base model. Fifteen patients pool about 1.7 million training windows. Drawing all of them would make one epoch about ten minutes long, and early stopping would act on few, very long epochs. Phase 4's epochs drew between 10,000 and 320,000 windows.
  - `fc_l2: 1.0e-2` is the L2 weight of the on-board FC refit (Task 6.5). It is small next to the class-weighted log-loss summed over hundreds of windows, and it keeps the weights finite when the classes separate.
- **Validation.** The loader refuses:
  - `adabn_minutes` above `calib_minutes`;
  - periods that are not a whole number of evaluation windows, or have under one calibration window or two AdaBN windows;
  - `ft_after_seizures` that do not increase strictly, or that start below `min_seizures_for_finetune`;
  - a last seizure count that leaves no test block for a patient with only `labels.min_leading_seizures` seizures;
  - a repeated layer in `finetune_layers`.
- **Hash.** `config_hash` covers the whole config, so the new keys change every config's hash. Phases 1–5 never read them. Their results recorded the hash of the config without these keys. `config.LATER_KEYS` lists the keys each later phase added. `config_hashes(cfg)` gives the config's hash and, for each later phase, the hash without its keys. `hash_matches` accepts any of them. The checks that read earlier phases' results use it:
  - `train-report`;
  - `quant-report`;
  - `vectors`;
  - QAT's check of the FP32 models.

  The hashes of the 8-channel, v0, v2 and `external_data` runs (INT8 and INT4) all match this way, so their reports and vectors still regenerate. Resuming still needs the same git commit, as before. Phase 6's own results record the full hash.

### D64. The personalisation protocol (Phase 6)

- **Test blocks.** K = max(`ft_after_seizures`) = 2. Every stage of a patient is scored on blocks K to N−1, the blocks after the 2nd leading seizure. Everything a stage learns from ends at least `splits.boundary_buffer_min` before block K starts; this is checked.
- **`base`.** One FP32 model per subject fold (D22: chb01 and chb21 are held out together). Training:
  - Every training patient's whole recording is used. Each patient keeps its own D26 validation tail, and the tails are pooled for early stopping.
  - Each patient's windows are converted with its own input shift: Task 3.5's rule on the 99.9th percentile of |y16| over all its settled samples, as Phase 3 recorded.
  - Otherwise Phase 4's recipe applies: class-balanced sampler over the pooled windows, augmentation, AdamW, early stopping.

  The patient has no data in the base profile. Its profile therefore uses:
  - the training patients' lower-median input shift;
  - post-training activation scales from their first `calib_minutes`;
  - a threshold chosen by Task 2.1's rule on their validation streams, scored by the golden model at that shift. The streams are laid end to end, with gaps longer than a refractory period plus the prediction horizon, so no alarm or onset reaches across.

  `base_models/<fold>/profile.bin` (ID 0) is the template. Each patient's `base` is a copy with the patient's ID.
- **`calibA`.** The first `calib_minutes` of settled evaluation-stream windows (1,800 windows), whatever their labels, because the stage is unlabelled. Steps:
  1. The input shift comes from Task 3.5's rule on the samples those windows cover.
  2. AdaBN runs on the first `adabn_minutes` (450 windows; D65).
  3. The model is re-folded and quantised after training (D65).
  4. The threshold comes from Task 6.2 (D66).
- **`ftB1`, `ftB2`.** Each starts from the `calibA` FP32 model, with `calibA`'s input shift and calibration windows. It trains on the labelled windows of blocks 0 to k−1, less those near block K (D67).
  - Early stopping uses block k−1's labelled windows when they hold both classes, otherwise all k blocks.
  - The threshold follows Task 2.1's rule on block k−1's stream, or on all k blocks' when block k−1 holds under an hour of interictal time. Onsets before block K may excuse an alarm.
- **`ps`.** Phase 4 and Phase 5 on a fold with blocks 0 to K−1 for training and block K as its test block. It has the D26 validation tail, and its input shift comes from Task 3.5's rule on its training windows. QAT calibrates on percentiles and keeps the best QAT epoch (D53, D54). The threshold follows Task 2.1 (validation stream, else training interictal).
- **Scores.** Every threshold and every result comes from the golden integer model running the stage's profile. Phase 2's harness scores each test block, and the blocks are pooled per patient with Snyder's test and, when configured, surrogates.
- **IDs and seeds.**
  - A stage's profile ID is patient × 1000 + 100 + the stage's index: `base` 100 to `ps` 104, above Phase 5's fold IDs.
  - Seeds come from `SeedSequence([seed, 6, crc32(name), crc32(stage)])`, where the name is the fold or patient. Each QAT pass uses the stage name plus `/qat`.
  - Results do not depend on the number of workers; a test checks this.

### D65. AdaBN and post-training quantisation (Task 6.1)

- **AdaBN.** Every BatchNorm layer's statistics are reset. The AdaBN windows then pass once, as one batch, in training mode with no gradient, and with the momentum set to a cumulative average. Each running mean and variance becomes exactly that batch's statistics, with each layer seeing the layers before it normalised by theirs. The weights and the affine parameters stay as they are.
- **PTQ.** Activation scales come from the largest value M of each ReLU output over the calibration windows. Layers are taken in order, each with the layers before it already quantised. The scale is 2^ceil(log2(M/256)), the rule Phase 5 applies to its percentile statistic (D53). Weights keep Brevitas's per-tensor power-of-two scales from their largest magnitude.
- **Return value.** `ptq_export` returns Phase 5's `Export`. Its `.profile` is the `Profile` the spec names, and it also carries the scales: the pipeline needs the score scale to check Brevitas against the golden model.

### D66. A threshold from unlabelled calibration data (Task 6.2)

Every alarm on the calibration stream counts as false, since the stage knows no seizures. The period is "too short to observe the target" when `target × hours` allows fewer than one alarm.

- **Long enough.** Task 2.1's candidates (every 0.5th percentile of the smoothed scores) are tried from the lowest up. The first whose alarms, with the refractory period, number at most `target × hours` is kept.
- **Too short.** The threshold is the quantile 1 − target × hop / 3600 of the smoothed scores: on average `target` windows per hour lie above it. This is logged.

With the defaults (60 minutes at 0.15 alarms per hour, 0.15 alarms allowed) the quantile always applies. It is the 0.99992 quantile, close to the largest smoothed score of the hour.

### D67. Fine-tuning (Task 6.3)

- **FP32 pass.** Only the `finetune_layers` parameters train: `fc` is the classifier; `conv3` is conv3 and its BatchNorm affine; `conv3_affine` is that affine alone. BatchNorm layers stay in eval mode, so AdaBN's statistics do not move. Phase 4's `fit` runs `ft_epochs` epochs at `ft_lr`, with the class-balanced sampler, augmentation and early stopping (`train.early_stop_patience`), and keeps the best epoch.
- **QAT pass.** The model is folded and quantised after training on `calibA`'s calibration windows. Then only the folded parameters that hold the fine-tuned ones train: `fc` or conv3. This runs for `ft_qat_epochs` epochs at `train.lr_qat`, with the activation scales fixed. As in Phase 5 (D54), the best QAT epoch is kept, so every fine-tuned profile is a QAT model. The AUC right after quantisation is recorded.
- **Effect with `[fc]`.** The convolutions, their scales and shifts stay `calibA`'s exactly; only the FC section of the profile changes. A test checks this.

### D68. The on-board FC refit (Task 6.5, stretch goal G7)

- **Model.** `board/personalize_fc.py` uses NumPy and the standard library only. It fits the logit w · x + b, with x = g · S_g, minimising the balanced class-weighted log-loss plus (`fc_l2`/2)·|w|². The bias is not penalised.
- **Solver.** Newton's method with a backtracking line search, then two full Newton steps. These reach machine precision, which a line search cannot see through rounding.
- **FC layer.** The score is z1 − z0 (N6), so the FC layer is W = [−w/2, +w/2] with biases [−b/2, +b/2].
  - Weights are taken at S_W = 2^−f, with f the largest integer keeping max|W|/S_W ≤ 127.
  - Biases are taken at S_W · S_g as int32.
  - Rounding is half to even, as Phase 5's export rounds.
- **S_g.** It is conv3's activation scale. Each stage's `metrics.json` records it (`export.scales_log2.g`), and the board needs it alongside the blob.
- **Patching.** The patcher replaces only the 16 FC weight words and 2 bias words before the CRC, recomputes the CRC and hands the blob to the loader it is given.
- **Tests.** They compare the fit with scikit-learn's Newton–Cholesky solver; its L-BFGS solver stops near 1e-4. They also compare the integers with an independent quantisation of that reference, and check that only the FC bytes and the CRC change.

### D69. Phase 6 implementation notes

- **Outputs.** Under `<results>/personalize/`:
  - `base_models/<fold>/{model.pt, profile.bin, metrics.json}`;
  - `<case>/<stage>/{profile.bin, metrics.json}` (Task 6.4);
  - `results.json` for the run.

  As for every result, only the JSON files are committed.
- **Scores not kept.** No `scores.npz` is kept, because the Mac's disk is tight. The test-block scores are recomputed from the profiles when needed, and a test checks that this reproduces the saved events.
- **Resuming.** A job resumes when its `metrics.json` records the same config hash and git commit, and its profile still has the recorded SHA-256. A base model also needs its `model.pt`.
- **Scheduling.** `seizure personalize --jobs N` (`make personalize JOBS=N`) runs the base models and the references first. Each patient's base, A and B stages are queued as soon as that patient's base model is done. Every job is single-threaded and deterministic, as in Phases 4 and 5.
- **Report.** `seizure personalize` writes `reports/phase6_personalization.md` (`--report` changes the path) and `reports/figures/phase6_personalization_curve.png`. The report is written only after every profile unpacks, validates and matches its recorded SHA-256.
- **Supporting changes.**
  - `splits.tail_fold` builds folds from any training blocks, with or without a test block, and keeps the D26 tail. `make_folds` now uses it.
  - `RowWindows` and `PooledWindows` serve any rows of a case, or several cases at once, to Phase 4's `fit`.
  - `fit` takes `epoch_windows` and trains only parameters that require gradients.
  - `metrics.evaluate_test` scores a test block at a given threshold.
  - `qcnn.calibrate_max_abs` sets the post-training scales.

## 2026-12-10

### D70. Personalisation curve accepted (HUMAN)

On 2026-12-10 the user read the personalisation curve in `reports/phase6_personalization.md` and accepted it as it stands. Nothing is re-run before the hardware phases. The run (`make personalize` at `0be18c5`; results, report and curve in `0c6eb68`) wrote 76 profiles for 16 patients, and the curve is flat:

- median IoC by stage is −0.018 (`base`), −0.020 (`calibA`), +0.000 (`ftB1`), −0.018 (`ftB2`) and +0.000 (`ps`);
- 1 of the 76 patient-stage results is above chance (chb21 `calibA`, p = 0.048). Phase 2's random-score check called under 1% of random trials above chance, so one such result in 76 is no evidence of skill;
- `ps`, trained on every block before the test blocks, is at chance for all 12 patients that have one.

These numbers suggest that the limit is the model and the few seizures each patient has, not how the model adapts, since even `ps` is at chance. A variant of the fine-tuning stages, such as `finetune_layers: [conv3, fc]`, is therefore not expected to lift the curve. Any re-run would start from scratch, base models included, because a job resumes only on the same config hash and git commit (D69); this run took 4 h 36 min.

The profiles stay as committed. Phase 10's final report presents every stage and the curve, and Phase 11's demo swaps between a patient's profiles at runtime.

### D71. Phase 7 without a Vitis machine (O1, HUMAN)

On 2026-12-10, at the start of Phase 7, the user answered O1: there is no Linux x86-64 machine with Vivado and Vitis HLS yet. Phase 7 is therefore written in full on the Mac and checked there as far as a C++ compiler can go (D72). The gate (`make hls-csim hls-cosim hls-ip` and the budget check) waits for such a machine, and Phase 8 waits for the gate. O1 stays open, and so does D0.

### D72. Checking the IP's C code on the Mac (`make hls-host`, user decision)

The user chose to compile the HLS sources on the Mac against AMD's open-source headers.

- **Headers.** github.com/Xilinx/HLS_arbitrary_Precision_Types (Apache-2.0), the open-source release of `ap_int.h` and `ap_fixed.h`, pinned at commit `200a9aecaadf471592558540dc5a88256cbf880f`. Make fetches it into the git-ignored `hw/build/ext/` and refuses any other commit.
- **Stand-ins.** `hw/hls/tb/host/hls_stream.h` and `ap_axi_sdata.h` replace Vitis's `hls::stream` (a queue) and `ap_axiu<D,0,0,0>` (data, keep, strb, last). They are on the include path only for `make hls-host`; Vitis uses its own. Reading an empty stream aborts, where Vitis C simulation warns and returns a default (the RTL would hang), so the host check is the stricter one.
- **Apple clang** needs `-D__AP_INT_SPECIAL_H__ -D__AP_FIXED_SPECIAL_H__`: the headers' `std::complex` specialisations are ambiguous there.
- **Result.** The test bench (D79) is exact on all ten local vector sets: 1,744,032 checks, 0 mismatches, 22 s. As a check of the test bench itself, 13 bugs were planted one at a time (rounding, a convolution index, pooling, the bank a load writes, the alert and settle comparisons, the sign of a2, the CRC check, draining on error 5, early TLAST, the GAP shift, `RESET_FILTER` and settle, `BYPASS_FILTER`), and each one made it fail.
- **Limits.** This says nothing about synthesis: II, resources, timing and the RTL come only from Vitis (D71).

### D73. `hw/rtl/` added to the layout (O7, user decision)

`hw/rtl/` holds `cycle_counter.v` (Task 7.7), and the layout test lists it. O7 is settled.

### D74. Where Phase 7's numbers come from

- **The header.** `hw/scripts/gen_params.py` writes `hw/hls/include/accel_params.h` from the config and the golden architecture table: the Task 7.1 names, plus the head, the filter's fixed-point widths and the buffer sizes. It refuses shapes the HLS code cannot build, such as a `mac_parallel` that does not divide the output channels. The header is committed, so the C code builds without Python. A test fails if it differs from the script's output for the default config (`make hls-params` regenerates it), and checks the layer table against N9 for v0, v1 and v2 at 4 channels and v1 at 8 (8,722 parameters, 34,880 cycles). The header names the config hash, so any config change regenerates it and reruns synthesis.
- **Channels.** The header is sized for `hw.max_channels` = 8. Conv1's loop runs the profile's channel count at run time, so a 4-channel profile takes N9's 27,712 MAC cycles and an 8-channel one 34,880.
- **`HW_VERSION`** = 0x0001_0000 is in `seizure.golden.arch` next to the architecture IDs, so the Phase 9 driver checks the same constant.
- **Part and clock** come from `hw.part` and `hw.clock_mhz`, written to `hw/build/hls_params.tcl` for `run_hls.tcl`.
- **The 12.5% clock uncertainty and the budget** are the spec's acceptance numbers (Task 7.9), not tunables, so they live in `run_hls.tcl` and `hw/scripts/check_hls_report.py`, not in the config.

### D75. Cycle counters (Task 7.7)

- **The port.** `timestamp` is `volatile ap_uint<64> &` with `ap_none`, where the spec's signature passes it by value. Vitis HLS reads a value argument once, when the call starts; each read of a volatile reference is its own read of the port. The RTL port is the same 64-bit input.
- **The reads**, each in a `#pragma HLS protocol fixed` region: when the call starts, before and after `cnn_window`, and right after the last output word. `cycles_total` therefore runs from the start of the call, not from the first input word; Phase 9's driver is to start the DMA before `ap_start`, so that the first word is already waiting. `cycles_compute` covers `cnn_window`, which in `DEBUG_LAYERS` includes streaming the layers out. Both differences are modulo 2^32.
- **The counter.** `hw/rtl/cycle_counter.v` is free-running with a synchronous active-low reset. Phase 8 clocks and resets it with the IP.
- **Simulation.** The test bench holds `timestamp` constant, so both counts read 0. Co-simulation's report gives each call's latency.
- **Risk.** It is not yet known whether Vitis co-simulation accepts several reads of one `ap_none` port. If it does not, or if the counts prove unreliable on the board, the fallback is Task 7.7's: cycles from co-simulation and `perf_counter_ns`, logged.

### D76. Micro-architecture

- **Filter.** One loop over the window's 512 × 8 channel-sample slots, t outer and c inner, at II = 8 (Task 7.5). A `DEPENDENCE` pragma tells HLS that a channel's state is next used 8 iterations later, so the three sections' 72-bit products can share multipliers over those 8 cycles. Slots of channels beyond `n_channels` do nothing, so the filter takes 32,768 cycles per window for any channel count.
- **Convolution.** One `conv_layer` template. The four nested loops of Task 7.6 (t, then the output-channel group, then c, then k) are one flattened `CONV_MAC` loop with counters, so it pipelines at II = 1 with no flush between inner loops. Weights are reshaped cyclically by `PAR` on the output-channel dimension, which gives one 128-bit read of 16 weights per cycle.
- **Buffers.** The activation buffers are `[PAR][256]`, reshaped across the 16 lanes. Output channel o sits in lane o % 16 at row (o / 16) · L + t. The filter writes `x8[c][t]` at flat index c · 512 + t, in lane flat % 16. Max-pool works in place in a second pass. GAP and FC are in `head()`.
- **Estimated latency** from the loop trip counts: `INFER` ≈ 32,768 (filter) + ≈ 35,500 (CNN at 8 channels) ≈ 68,000 cycles, and `DEBUG_LAYERS` ≈ 72,000–75,000, both under the 100,000 budget. Synthesis gives the real figures (D71).

### D77. Transactions and errors

H1–H6 leave these open:

- **TLAST.** Every call sends exactly one word with TLAST, its last word.
- **Failed calls.** A failed call ends with the status word. The one exception is `FILTER_ONLY` with a missing TLAST (below).
- **What each error reads:**
  - error 8 reads nothing;
  - errors 5 and 7 read the input to its TLAST and discard it;
  - error 9 for an early TLAST stops reading there; `DEBUG_TAP` has by then sent the `x8` words of the whole input words before it;
  - error 9 for a missing TLAST: the window is processed, then the input is read to the next TLAST. `FILTER_ONLY` sends the whole `y16` window and reports error 9 in the status register.
- **`RESET_FILTER`** applies only when the filter runs. `LOAD_PROFILE`, and calls failing with error 5, 7 or 8, leave the filter state alone.
- **Settled.** The counter counts filtered (not bypassed) samples since the last `RESET_FILTER`, up to `SETTLE_SAMPLES` (7,680). `RESET_FILTER` and error 9 set it back to 0, since the signal broke.
- **Alert.** Every call that scores a window (all modes but `LOAD_PROFILE` and `FILTER_ONLY`) sets alert to `score > alert_thresh`. A successful load clears it.
- **Kept values.** `score` and `cycles_compute` keep the last scored window's values through calls that score nothing (H1: "of the last window").
- **Reset.** `ap_rst_n` resets only the control logic, Vitis's default (`config_rtl -reset control`). The profiles, filter state and flags are static storage initialised by the bitstream, so a PL reset keeps a loaded profile, and a new bitstream starts unloaded with zero state.

### D78. The HLS flow (Task 7.9)

- **Steps.** `hw/hls/run_hls.tcl` runs the steps named in `HLS_STEPS` (`csim`, `synth`, `cosim`, `export`) on the vector sets in `HLS_SETS`. C simulation runs in a project of its own, `hw/build/hls_csim`, so it never discards the synthesized solution in `hw/build/hls` (the spec's project) that co-simulation and export reuse. Make reruns synthesis only when a source, the parameters or the script changes. Export copies `solution1/impl/ip` to `hw/build/ip/`, with `component.xml` at its top, for Phase 8.
- **Running it.** Make runs Vitis from `hw/build/`, so its logs stay in the git-ignored build tree. The script refuses a repository path containing whitespace: this Mac's path has spaces, so the Linux checkout must not.
- **Vector sets.** `make hls-csim` uses `vectors/sample`, `chb06`, `chb07` and `chb23`; `make hls-cosim` uses `vectors/sample` and `chb07` (`CSIM_SETS` and `COSIM_SETS` override them). The full sets are git-ignored, so they must be copied to the Linux machine. Co-simulating them runs about 35 million cycles, so expect a long run.
- **The report check.** `check_hls_report.py` reads `csynth.xml` and the per-module reports, and fails on any of these:
  - DSP > 40, BRAM_18K / 2 > 40, LUT > 25,000 or FF > 30,000;
  - an estimated clock over 8.75 ns;
  - a worst-case call latency over 100,000 cycles, which bounds `INFER`, since `DEBUG_LAYERS` is the longest mode;
  - a `CONV_MAC`, `POOL_PASS`, `GAP` or `FC` loop missing or not at II = 1;
  - CNN modules whose summed worst-case latency exceeds N9 at `MAX_CH` plus 10% (38,368 cycles for v1 at 8 channels).

  It was tested on synthetic reports laid out as Vitis HLS 2022.x writes them, so the first real report may need the parser adjusted.

### D79. The test bench (Task 7.8)

- **Arguments.** One or more vector-set directories, from `argv[1]` on. For each set it runs, in order:
  - the checks before a load: `INFER` and `FILTER_ONLY` give error 7, modes 6 and 7 give error 8;
  - the load;
  - the error tests: bad magic, short and long blobs, version, architecture, channel counts and one flipped byte (error 6), each leaving the previous profile active; then the wrong `n_channels` (error 5) and an early and a missing TLAST (error 9);
  - five passes over every window, each starting with `RESET_FILTER`: `INFER`, `DEBUG_TAP`, `DEBUG_LAYERS`, `FILTER_ONLY`, and a pass that rotates through the modes, where `FEATURES` is checked;
  - the swap test: a derived profile (FC bias 1 + 1000, a new ID), 10 windows scoring 1000 higher, the original reloaded, 10 windows as before;
  - a swap from the previous set's profile.
- **Every call** is checked for status, score, `profile_id`, `hw_version`, TLAST on the last word only, and an input read to its end. Thresholds alternate between the expected score minus 1 and the expected score, which tests the alert bit both ways.
- **Exit.** The test bench returns 0 only with zero mismatches. It prints up to 10, each with the set, pass, window, tensor, index, expected and actual values.

### D80. The Phase 7 gate on a rented cloud machine (O1, user decision)

On 2026-12-10 the user asked whether the hardware phases could be skipped. Skipping would end the project as software, since Phases 7–11 all need Vivado. No accuracy result would change, because the golden model is the bit-exact reference the chip must match. The user chose to rent a cloud machine for Phase 7's gate, and to decide about Phases 8–11 with its numbers in hand.

- **Machine.** Google Cloud `e2-standard-8` (8 vCPUs, 32 GB) with Ubuntu 22.04 x86-64 and a 200 GB disk. Google's free trial gives new accounts $300 of credit for 90 days and bills nothing unless the account is upgraded by hand. Its in-browser SSH uploads and downloads files.
- **Tools.** Vivado ML Standard and Vitis HLS 2023.1, the newest version in D0's range, with Zynq-7000 devices only. AMD's 2023.1 documents list Ubuntu 22.04. Version 2022.2 is used instead if the board's PYNQ image documents it. D0 stays open until the user names the image; the gate log records the tool versions.
- **Code.** A git bundle of `main` and the three patient vector sets travel as one upload, `hw/build/phase7_upload.tar.gz` (git-ignored; `vivado_upload.tar.gz` since D81). The cloud machine therefore needs no GitHub login, and the commit under test is fixed. A fix travels the same way.
- **Ubuntu fixes,** from AMD's and users' notes: `libtinfo5` and `libncurses5`, and `LIBRARY_PATH=/usr/lib/x86_64-linux-gnu` so that C simulation links. uv is 0.13.13, as in CI.
- **Run.** `make -k hls-csim hls-cosim hls-ip`, so one run collects every report even if an early step fails. The steps are in `docs/vivado_cloud_session.md` (`docs/phase7_cloud_gate.md` until D81).
- **Results** come back as one archive: the gate log with make's exit status, the commit and `git status`, the C simulation, synthesis and co-simulation reports, and the exported IP.

### D81. One Vivado session at the end (user decision)

On 2026-12-10, after reading how the cloud machine is set up (D80), the user chose to rent it once, at the end, so that every Vivado and Vitis HLS step runs in one session. Until then, the later phases are written on the Mac and tested there as far as they can be without AMD's tools.

- **Phase order.** Phase 8 therefore starts before Phase 7's gate has run. This departs from CLAUDE.md's rule that a phase starts only once the previous one's acceptance tests pass. It is the user's decision, and no Ground rule orders the phases. Phase 8's gate counts only once Phase 7's has passed.
- **The session** runs `make -k hls-csim hls-cosim hls-ip bitstream`, so one run collects both phases' reports. Its steps are in `docs/vivado_cloud_session.md`, which replaces `docs/phase7_cloud_gate.md` (D80). It adds the PYNQ-Z2 board files (D82), the bitstream, and a results archive with Vivado's reports, logs and the overlay. The upload is now `hw/build/vivado_upload.tar.gz`.
- **Risk.** Phase 8's scripts assume the IP's interface as Phase 7 wrote it: `s_in`, `s_out`, `s_axi_control`, `timestamp` and `interrupt`. If Phase 7's gate forces a change there, both phases are fixed and the session reruns on the stopped machine. Every script that drives AMD's tools has run only against stand-ins (D78, D83), so the first real run may need fixes. The results archive carries the logs needed to make them.
- **O1** is settled: the machine is D80's, for Phases 7 and 8.

### D82. The block design (O8, Task 8.1, user decision)

On 2026-12-10 the user settled O8 by the hardware contract:

- **Names.** The overlay is `seizure_accel.bit` and `seizure_accel.hwh` in `hw/build/` (H7 and the Definition of done), not Task 8.2's `seizure.bit`. The scripts are Phase 8's `hw/vivado/build_bd.tcl` and `build_bitstream.tcl`, not the layout's `bd_pynqz2.tcl` and `build.tcl`. Reports go to `hw/build/out/reports/` (Task 8.2).
- **DMA length register:** 23 bits (H7), not Task 8.1's 26. A transfer can then be up to 8 MB less 1 byte, far above the largest the driver sends, a few tens of KB.

The spec leaves these open:

- **Zynq PS settings.**
  - They come from the PYNQ-Z2 board files when Vivado finds them, in `VIVADO_BOARD_REPO` or in the store that Vivado's own board installer fills (`~/.Xilinx/Vivado/<version>/xhub/board_store`). The script picks the newest `*:pynq-z2:*` board part, which in AMD's board store is `tul.com.tw:pynq-z2:part0:1.0`. It sets the part before the block design, and the PS7 automation then applies the board's preset (DDR, MIO and clocks).
  - Otherwise the script sources `hw/vivado/pynq_z2_ps7_preset.tcl`. That file is not in git; Part C's HUMAN step may provide one. With neither, the script stops.
  - It writes which source it used to `build_info.txt`, and the Phase 8 report prints it. The session fetches the board files from AMD's board store on GitHub (branch 2023.1) and records the store's commit.
- **On top of the preset:** FCLK_CLK0 = `hw.clock_mhz`, M_AXI_GP0, S_AXI_HP0 at 64 bits, and the fabric interrupt IRQ_F2P.
- **Interconnects** (H7):
  - an AXI Interconnect (1 slave, 2 masters) on GP0 for the two register ports;
  - a SmartConnect (2 slaves, 1 master) from the DMA's MM2S and S2MM masters to HP0.
- **One clock and one reset.**
  - FCLK_CLK0 drives every block, so nothing crosses a clock domain.
  - One `proc_sys_reset`, `rst_fclk0`. Its `interconnect_aresetn` goes to the AXI Interconnect's core, and `peripheral_aresetn` to everything else, the counter included, so the counter restarts with the rest of the PL.
- **Interrupts.**
  - `irq_concat` takes In0 from the DMA's MM2S, In1 from its S2MM, and In2 from `seizure_accel_0`: the DMA's two, then the accelerator's (H7).
  - PYNQ's interrupt support needs an AXI interrupt controller, which H7 does not include. The Phase 9 driver is therefore to poll; Phase 9 confirms this.
- **The counter** is a module reference to `hw/rtl/cycle_counter.v`. X_INTERFACE attributes on `clk` and `rst_n` mark them as a clock and its active-low reset; the logic is unchanged.
- **IP versions.** Each IP is the newest of its kind in the catalog, so the script runs on 2022.2 and 2023.1 alike.
- **Implementation strategy.**
  - New config key `hw.impl_strategy`, default `Vivado Implementation Defaults`. Phase 8's second contingency is `Performance_Explore`, so trying it is a config change, and the report records it.
  - `config.LATER_KEYS` lists the key for Phase 8 (D63), so results recorded before it existed, Phase 6's, still match their config hash. `personalize/report.py` now checks the hash that way; it compared one exact hash.
  - `accel_params.h` was regenerated; only its config-hash line changed.
  - `gen_params.py --vivado-tcl` writes the part, board, clock and strategy to `hw/build/vivado_params.tcl` for the scripts.

### D83. Building and gating the bitstream (Tasks 8.2–8.4)

- **Implementation.**
  - `build_bitstream.tcl` opens the project, sets the strategy, resets synthesis, then runs it and implementation through `write_bitstream`, with 4 jobs.
  - A run that ends short of 100% or without "Complete" stops the script with the path to the run's log.
  - It writes `utilization.rpt`, `timing_summary.rpt` (10 paths) and `power.rpt`, and copies the bitstream and hand-off into `hw/build/out/` as `seizure_accel.bit` and `.hwh`.
- **Staging.**
  - `make bitstream` first deletes `hw/build/out/` and the overlay in `hw/build/`.
  - It copies the overlay to `hw/build/`, where `make deploy` takes it, only after `check_impl.py` passes. A failed build therefore leaves no overlay to deploy.
  - `make impl-check` reruns the gate alone.
- **The gate** (`hw/scripts/check_impl.py`) fails on any of these:
  - the worst setup, hold or pulse-width slack is below 0. Task 8.3 names the first two; a pulse-width violation fails timing too;
  - no endpoint is timed, in which case WNS would read inf;
  - `check_timing` counts any `no_clock`, `unconstrained_internal_endpoints`, `no_input_delay` or `no_output_delay` endpoint, which is how this reads Task 8.3's "unconstrained endpoints";
  - the clock is off. Either `clk_fpga_0`'s period is not 1000 / `hw.clock_mhz` ns, or FCLK_CLK0 as the PS's dividers make it is not `hw.clock_mhz`; the gate reads that frequency from `build_info.txt`, else from the `.hwh`.
    - Phases 9 and 10 turn cycles into time at `hw.clock_mhz`.
    - The PS divides a PLL by two integers, so the 80 MHz contingency must use a frequency the dividers make exactly;
  - LUT > 60%, BRAM > 60% (36 Kb tiles) or DSP > 50% (Task 8.3). These are the spec's acceptance numbers, so they live in the script, as in D74;
  - `seizure_accel_0` or `axi_dma_0` lacks exactly one range on M_AXI_GP0 inside its window (0x4000_0000–0x7FFF_FFFF), or the two ranges overlap;
  - the registers disagree. The IP's driver header (`hw/build/ip/drivers/*/src/xseizure_accel_hw.h`, else under `hw/build/hls/`) lacks an H1 argument or gives one a width other than H1's. Or the `.hwh`'s register map of `seizure_accel_0` gives an argument a different offset from the header's.
    - Task 8.4's "the H2 table" is read as H1's register table, since H2 lists modes.
    - Vitis HLS assigns the offsets, so they are checked against each other and against H1, never against fixed numbers.

  Its exit status is 0 for a pass, 1 for a fail, and 2 when a file is missing or lacks a figure.
- **The report**, `reports/phase8_impl.md`, is written pass or fail. It holds:
  - every check;
  - utilisation and slack;
  - an Fmax estimate of 1000 / (period − WNS) MHz, labelled as an estimate, since a faster target places and routes differently;
  - Vivado's vectorless power estimate, labelled as such, with the PL's dynamic power (dynamic less PS7) that Task 10.3 reports;
  - the address map and the offsets.
- **The register map.** When the gate passes, it also writes the build's address map and register offsets into the "Register map" section of `docs/architecture.md`, which the layout lists as generated. A failing build leaves the page alone.
- **Testing without Vivado.**
  - `tests/hw/test_vivado_tcl.py` runs both scripts under `tclsh` with `tests/hw/vivado_stub.tcl`. The stand-ins record each Vivado command and model each block's pins as its properties set them.
    - The tests check the cells and their properties, that every pin is connected exactly once, the clock, reset, interrupt and stream nets, the order of the final steps, the refusals, and that a failed run leaves no overlay.
    - They cannot check that Vivado accepts the properties, or that the design validates, meets timing or works. Only the session can.
  - `tests/hw/test_check_impl.py` runs the gate on synthetic reports laid out as Vivado 2023.1 writes them. As with D78, the first real reports may need the parser adjusted. It also checks the gate's H1 table against SPEC.md and the IP's source.
  - CI installs `tcl` for the first.
- **Contingencies,** Phase 8's, in order:
  1. pipelining in the HLS code;
  2. `hw.impl_strategy=Performance_Explore`;
  3. a lower `hw.clock_mhz`, logged.

  Each is a code or config change, then `make bitstream` again.

### D84. The board's layout and registers (O9, user decision)

On 2026-12-10, at the start of Phase 9, the user settled O9's paths and register offsets:

- **Paths** are the tasks': `board/driver/seizure_accel.py`, `board/verify/run_vectors.py` and `board/verify/replay_stream.py`; Phases 10 and 11 add `board/benchmark/` and `board/demo/`. The layout's `driver.py`, `verify.py` and `benchmark.py` are not made. `tests/test_layout.py` lists the two new packages.
- **Register offsets** come from PYNQ's register map of `seizure_accel_0` at run time, by name (H1), not from constants generated from the HLS header (Task 9.2). Vitis HLS assigns the offsets, and the Phase 8 gate checks the header against the `.hwh`, so the two agree; reading the map leaves nothing to regenerate. Names are matched without regard to case, and a missing argument stops the driver.
- **"Unpack output as H4"** in Task 9.2 is read as H2, the table of output words.

The rest of O9, the copies of the golden model, is D87.

### D85. Deploying (O10, Task 9.1, user decision)

On 2026-12-10 the user chose rsync over SSH, with scp where the board lacks rsync.

- **The steps.** `make deploy BOARD=<ip>` refreshes `board/_golden/` (`make board-golden`, D87). Then `seizure deploy-manifest` writes `hw/build/deploy/manifest.tsv` and `deploy_info.json`, and `hw/scripts/deploy.sh push` copies what they list to `<board.user>@<BOARD>:<board.deploy_dir>` (`xilinx`, `/home/xilinx/seizure`). Without `BOARD`, the address is `board.host`.
- **What goes:**
  - `board/`;
  - the overlay's `.bit`, `.hwh` and `.json` into `overlay/` (H7's names, D82; the `.json` is D86's);
  - each vector set into `vectors/`, and each exported stream into `streams/` (D88). By default all of them; `VECTOR_SETS=` and `STREAMS=` choose;
  - profiles named with `PROFILES=` into `profiles/`. Each vector set and stream carries its own;
  - `deploy_info.json`: the commit, config hash and seed (R12), the target, and the SHA-256 of what was sent. Every results file on the board quotes it.
- **Copying.** rsync runs when both ends have it: `-a`, and `--delete` for folders, so a folder on the board is replaced and stale files go; `__pycache__`, `.DS_Store` and `*.pyc` stay behind. Otherwise `scp -rp`, which cannot delete. The run says which it used. Remote folders are made first with `mkdir -p`.
- **Logins.** ssh runs with `BatchMode=yes` and a 10 s connect timeout. It never asks for a password, and none is stored. Without a key login it stops before copying and prints the `ssh-copy-id` command (HUMAN). Addresses and remote paths are checked against `[A-Za-z0-9._/-]`, since they end up in remote shell commands. `-n` prints the commands instead of running them.
- **Pulling.** `deploy.sh pull` copies the board's `results/board/` into `<results>/board/` for `board-compare` (D88).

### D86. The driver (Task 9.2)

- **The overlay's parameters.** The IP has no `ARCH_ID` register. So `make bitstream` writes `seizure_accel.json` beside the `.bit`, with `gen_params.py --overlay-json` and the config that wrote the HLS header. It holds the header's values (`ARCH_ID`, `HW_VERSION`, `MAX_CH`, `WIN`, `BLOB_MAX_WORDS`, the layer table) and the config hash. `make impl-check` copies it to `hw/build/` with the overlay, and the session's results archive carries it. The driver refuses (`OverlayMismatch`) if the file is missing, if its `HW_VERSION` or `WIN` differs from the golden model's, if the channel count exceeds `MAX_CH`, if `ARCH_ID`'s layer table differs from `golden/arch.py`'s, or if the blob would not fit.
- **The hardware's version.** The IP writes `status`, `profile_id` and `hw_version` at the end of every call, so before any call they read 0. The constructor therefore makes one call in mode 7, which must fail with error 8 and read nothing (D77); `hw_version` must then be 0x00010000. An IP that accepts mode 7 is refused too.
- **Buffers.** One input and one output buffer, uint32, allocated once for the largest transfer at the driver's channel count: a window or the largest blob in, `DEBUG_LAYERS` or `FILTER_ONLY` out. `close()`, or leaving a `with` block, frees them.
- **A call.**
  1. Write the scalars.
  2. Flush the output buffer and start the receive channel.
  3. Flush the input buffer and start the send channel.
  4. Set `ap_start`.
  5. PYNQ's `wait()` has no timeout, so the driver polls each channel's idle and error bits against one deadline, 50 ms after `ap_start` by default. It calls `wait()` only once the channel is idle.
  6. Poll `ap_done`, which clears on read, against the same deadline.
  7. Invalidate the output buffer and read `status`.

  The driver polls because H7 has no interrupt controller (D82).
- **Errors.**
  - A timeout raises `AccelTimeout` with the accelerator's registers and the DMA's status registers.
  - A failed status raises `ProfileError` in mode 0, else `AccelError`, with the H6 code.
  - A DMA error bit, or a word count other than H2's, raises `AccelError`.
- **The API** is Task 9.2's, with keywords added:
  - `reset=` and `bypass=` on the window calls, H1's flags;
  - `alert_thresh=` on `load_profile`, by default the profile's own;
  - `timeout_s=` on the constructor.

  `reset_filter()` sets the reset flag on the next window call, and a failed call keeps it pending. `load_profile` refuses a blob whose channel count is not the driver's. `last` holds the last call's mode, flags, word count and time, and in the scoring modes its score and compute cycles.
- **Packing** uses NumPy views: H3 by a transpose and `view("<u4")`; outputs in H2's word layout, as in the vector files.

### D87. The golden model on the board (O9, R11)

- **The copies.** `make board-golden`, which `make deploy` runs first, copies `golden/{arch,blob,cnn_int,filter_fixed,fixed,vectors}.py` and `eval/alarms.py` into `board/_golden/`. That is more than Task 9.2's three files:
  - `filter.py` is `filter_fixed.py`;
  - the golden modules import `arch` and `fixed` relatively;
  - the board reads vector sets and scores streams with `vectors.py`;
  - Task 9.4 asks for `alarms.py`.

  `tests/board/test_golden_copies.py` checks every copy byte for byte, that the folder holds nothing else, and that the Makefile copies the same list.
- **numba.** `filter_fixed.py` imported numba at module level whenever it was installed, and R11 allows only the standard library, NumPy and pynq. It now imports numba the first time its numba backend is asked for. The board always asks for NumPy: `run_windows` passes `backend` on, and `replay_stream.py` sets it.
  - A test runs the driver, both scripts and the golden scores in a fresh interpreter, and checks that neither numba nor `seizure` was imported.
  - The import rule allows `board.*` inside `board/`, and numba only in `board/_golden/filter_fixed.py`.

### D88. Test streams and the host comparison (Tasks 9.4, 9.5)

- **Which fold.** The board is compared with Phase 5's golden scores, which exist per fold, so a stream is one fold's test block. `seizure export-stream` (`make export-stream`) takes each included case's first fold with Phase 5 results; `--fold` picks another.
- **What a stream holds.** Phase 3's filtered cache was made with the filter reset at each recording segment's start (Task 3.4), and a test block starts inside a segment. So for each segment the block touches, the stream holds every window from the segment's first window to the block's last in that segment, raw int16 from Phase 1's cache. `RESET_FILTER` is set on each segment's first window, so the board's filter state equals the cache's at every window.
  - This needs back-to-back evaluation windows (`data.eval_hop_s` = `data.window_s`, as configured); the export refuses otherwise.
  - The metadata marks the test windows, where smoothing restarts among them (as `evaluate_test` restarts it), their end times, and the fold's threshold, smoothing length and refractory period.
- **Files.** `<stem>.npy` (int16, windows × channels × 512), `<stem>.json` and `<stem>.bin` (the fold's profile). The stem is `<case>_fold<i>`, and the folder `<processed>/streams/` by default: the samples are raw data (R14), so never under `results/`. The board writes `results/board/stream_<stem>.npz` and `.json`. Task 9.4 says `stream_<case>`; the fold is added, since a patient has several.
- **On the board.** `replay_stream.py` checks the files' SHA-256 and loads the profile. It runs every window in `INFER`, then the same windows through `board/_golden` on the ARM, with the filter state carried across chunks. The two score series must be identical. On the test windows, the copied alarm logic then gives each series its alarm times.
  - A run with `--limit` is marked partial and never passes.
  - If the accelerator stops answering, the run records why and stops.
  - **Time.** The ARM's golden filter loops over samples in Python: 15 ms a window on the Mac (Apple M-series), measured, and from that perhaps 0.3–0.5 s on the board's Cortex-A9, an estimate. A patient's stream of some 10,000 windows may then take one to two hours. This is why the acceptance's "first 3 patients" may be needed.
- **On the host.** `seizure board-compare` (`make board-compare BOARD=<ip>`) pulls `results/board/`. It requires every vector set to be exact. For each stream it requires:
  - that the board replayed the exported files, in full;
  - board = ARM on every window;
  - board = Phase 5's golden scores on every test window;
  - that evaluating the fold again with the board's scores, Phase 5's threshold and Phase 5's code (`evaluate_test`), gives exactly Phase 5's alarm times and event metrics;
  - that the alarm times the board computed itself are those too.

  It writes `<results>/board/board_compare.json`, which names the patients with an exact stream and those still missing, for the acceptance's "one per included patient, or the first 3, logged".

### D89. Phase 9 before the board is set up (user decision)

On 2026-12-10 the user said the board is not set up yet. As with Vivado (D81), Phase 9 is written and tested on the Mac now, and its board steps run at the end, after the cloud session.

- **The stand-in.** `tests/board/conftest.py` models three things:
  - PYNQ v3.0.1's overlay, simple-mode DMA and buffers, as read from PYNQ's source;
  - the accelerator, by the golden model, following H1–H6 and D77;
  - one register map with Vitis HLS's names, which some tests shuffle or upper-case.
- **The tests** cover every mode on the sample vectors, the probe and the overlay checks, timeouts, DMA errors and short answers, and the cache operations. They also cover the vector replay with its negative and swap tests, and the deploy script with stand-in ssh, rsync and scp. One test runs a whole stream on the synthetic dataset: export, replay, then `board-compare`, with a test block that spans two recording segments.
- **What only the board can show:** the real register map's names, PYNQ's behaviour, DMA timing, and whether 50 ms is enough. As in D78 and D83, the first run on the board may need fixes.

## 2026-12-11

### D90. Phase 10 before the board and the cloud session (O11 in part)

On 2026-12-11 the user started Phase 10. As with Phases 7–9 (D81, D89), the parts that run on the Mac are written and tested now. The C baseline's run on the board, the board benchmark, Vivado's power report and the power-meter readings come at the end, after the cloud session and Phase 9's board steps.

- **Paths are the tasks'**, by the rule the user chose for Phase 9 (D84). The C baseline is `cpu_baseline/cnn_int.c`; the layout's `cnn_int8.c` is not made. The benchmark is `board/benchmark/bench.py`, which `python -m board.benchmark` (the definition of done) also runs.
- **`channels.selected`** in Task 10.4 is the config's `data.channels`.
- The benchmark's channel counts, the rest of O11, are settled when Task 10.2 is written.

### D91. Siena: licence, storage, inclusion and test files (user decisions)

On 2026-12-11, before any Siena data was downloaded or seen, the user settled four things:

- **Licence (HUMAN, "before Phase 10").** The user read the Siena Scalp EEG Database page on PhysioNet and accepted its licence, Creative Commons Attribution 4.0. Version 1.0.0, DOI 10.13026/5d4a-j060: 14 patients, 47 seizures, about 128 h at 512 Hz, 20.3 GB unpacked.
- **Storage.** The data goes to the SU700 drive, `/Volumes/SU700/seizure-fpga-data/raw/siena`, where `configs/experiments/external_*.yaml` already point. This Mac has 10 GiB free.
- **Which patients are evaluated.** Every patient with at least one leading seizure. Every other Phase 1 rule is unchanged: SPH 5 min and SOP 25 min, the 30 min leading gap, the 4 h interictal margin, the exclusion of windows touching a gap, at least 3 h of interictal data, and at most 10 seizures a day. Each evaluated patient gets base and calibA; ftB1 needs at least 2 leading seizures (Task 10.4). This was fixed before the data was seen, so nothing about it is tuned on Siena (R7).
- **The parser test** reads two real annotation files, committed under `tests/fixtures/siena/` with a credit note (CC BY 4.0). They are about 1.5 KB of text each. EEG recordings stay out of git (R14).

### D92. Benchmark, C baseline and energy (Tasks 10.1–10.3, O11)

- **Channel counts (O11).** The spec's 1, 2, 4 and 8. H1 allows 2, 4, 6 and 8, so 1 is skipped and the results say why. A count with no trained profile is timed with a timing-only profile made from the trained profile with the most channels: conv1 keeps the weights of its first n input channels and everything else stays. Its scores mean nothing, but every loop has the n-channel shape. `--trained-only` skips such counts instead. Every profile so far has 8 channels, so 2 and 4 are timing-only, and the results label them so.
- **The protocol lives in the script.** `board/benchmark/bench.py` holds the spec's protocol: the counts, 1,000 timed calls after 50 warm-up calls, and the CPU baselines on core 1 (core 0 takes the OS's interrupts). As with Phase 7's numbers (D74), these are the spec's protocol, not tunable settings, and a new config key would change the config hash. The evaluation hop and the clock come from the config that `make deploy` records in `deploy_info.json`.
- **What is timed.** `cycles_compute` and `cycles_total`, also in µs at the PL clock PYNQ reports (else `hw.clock_mhz`, labelled so); `infer()` end to end with `perf_counter_ns`; the C baseline and the NumPy golden model per window, each in its own process pinned to core 1 (thread CPU time and wall time); sustained throughput; `load_profile` on the largest blob; and the real-time margin, the hop over the p99 end-to-end time. All three implementations see the same windows, so the sums of their scores must agree, and the results say whether they do.
- **C baseline** (`cpu_baseline/cnn_int.c`, one C99 file). The golden model's integer filter and CNN, reading the same blobs and vector sets. `test` compares every set (y16, x8, every layer and the score) and can write JSON, `bench` times windows, and `soak` streams for the power meter. Its Makefile builds with `-O3 -mcpu=cortex-a9 -mfpu=neon` on the board and `-O3` elsewhere; CI and the Mac test it on the local vector sets.
- **FP32 reference** (`seizure bench-host`, Task 10.1). The PyTorch CNN only, one thread, batch 1, on the development PC, labelled "development PC, not the board".
- **Outputs.** On the board: `results/board_bench.csv` (one row per metric, channel count and statistic), `results/board/board_bench.json` (the same, with every sample) and `results/board/cpu_baseline.json`. `make board-compare` now pulls the board's whole results folder.
- **Energy** (`seizure.energy`; `make report` writes `<results>/energy.json`). Vivado: PL dynamic power × the median `ip_total` time of the largest trained profile. Board: (mean active − mean idle) × 1 / the median soak rate of that target, with the range from the extreme readings. `power_manual.json` must name the meter and its resolution, with at least 3 readings per target, each over at least 60 s; `numpy` is optional. The two sources are always labelled and never combined.

### D93. Siena: annotations, files, samples and the one test (Task 10.4)

- **Seizure lists are read as written.** A line-by-line reader: each "Seizure n" entry takes the file name and registration times given before it. A field with two times keeps both, and the earliest start and latest end are used. In a file name, the letter O for a zero (`PNO6`) is read as a zero, with a note.
- **Files are matched by name.** A list's name that names no file (`PN01.edf`, PN11) is matched instead by its registration start time to one file's header start, within 2 s.
- **The EDF header's start time wins** over the list's registration time where they differ (PN10 seizure 7, PN14 seizure 3); the notes give the difference.
- **A seizure outside its file drops the patient**, as the spec's risk table says ("Drop the affected patients and list them in the report; never hand-edit annotations"). PN00 is dropped this way: its seizure 3 ends after its file does.
- **Placing files.** Files go in number order (`PN10-4.5.6` after `PN10-1`). Each starts at the first moment at or after the previous file's end whose time of day matches its header. The header dates are de-identified, so every gap is a lower bound.
- **Channels.** Labels such as `EEG Fp1` match case-insensitively; the old names T3, T4, T5 and T6 count as T7, T8, P7 and P8. The pairs are the config's `data.channels` (D90). A missing electrode drops the patient.
- **Samples.** Digital values × each channel's scale give µV. The pair's difference is resampled to 256 Hz with `resample_poly(x, 1, 2)` in float64, divided by CHB-MIT's µV per count (the most common scale among the included cases), rounded half up and clipped to int16. Saturated samples are counted, and the scale factor is logged per file.
- **Notch.** Siena was recorded in Italy, on 50 Hz mains, so its recordings go through Task 3.1's 50 Hz coefficient set (`SIENA_MAINS_HZ` in `data/siena.py`), and its profiles carry those coefficients like any others. This follows from the recording site, not from the data, so nothing is tuned on Siena (R7). The CHB-MIT models were trained on 60 Hz-notched data; the report lists that as a limitation. It is set before `frozen-v1` and can be changed only before then.
- **Inclusion.** Phase 1's rules with at least one scorable leading seizure (D91). It is the constant `SIENA_MIN_LEADING`, not a config key, because a new key would change the config hash.
- **Stages and test windows.** base is one cross-patient model trained on every included CHB-MIT case (`<results>/external/base_model`). calibA adapts it to each patient's first calibration minutes. A patient with at least 2 scorable leading seizures also gets ftB1, fine-tuned on the data up to the first and tested from the next block. With one, base and calibA are tested on every window from the boundary buffer after the calibration period, and that seizure's preictal span must lie in it.
- **Profile IDs.** 500,000 + 1,000 × the patient's number + 100 + the stage's index (base 0, calibA 1, ftB1 2), clear of CHB-MIT's.
- **Once only (R7).** `check_frozen` refuses without the tag `frozen-v1`, with any change or untracked file in the tree, or when HEAD is not the tagged commit. A second run is refused once `results.json` exists.
- **Results.** `<results>/external/siena/results.json` records the CHB-MIT scale, both notches, the Siena config's hash (which the stage metrics carry) and the SHA-256 of the `SHA256SUMS.txt` that every file was checked against.

### D94. The final report and the bit-exactness chain (Task 10.5)

- **Two results folders.** The chosen run's (`results/ch8`, from `--config`) holds the data, models, profiles, vectors, board, energy and Siena results. The project's (`results`, from `--project-config`, default `configs/default.yaml`) holds the Phase 2 baseline, the Phase 4 variant choice and the hardware runs, which use the default config (Phases 7 and 8).
- **Which config.** `make report CONFIG=configs/experiments/external_ch8.yaml`. A config that is not Phase 4's chosen run is refused.
- **Tracing.** Every number goes through one class that records its source: a file and key path, a count, sum or ratio of such values, or a text field the number is part of. `reports/final_report.trace.json` lists them. The tests re-read every source and check that the report holds no other number, both on synthetic results and on the committed report. Code, link targets, versions, dates and names such as `chb01` or Phase 5 are not numbers for this check.
- **Inputs from outside `results/`.** Phase 1's case table is copied from `<processed>/cases.json` to `<results>/data/cases.json`, and the energy figures go to `<results>/energy.json`. Each is rewritten only when more than its timestamp and commit would change.
- **The chain's records.** `make hls-host`, `hls-csim` and `hls-cosim` save the testbench's output to `hw/build/<step>.log`, and `hw/scripts/record_sim.py` writes `<results>/hw/<step>.json` with the sets, windows, checks and mismatches. The target keeps the simulation's exit status. Until the cloud session, the host build of the IP's C code (D72) stands in for Vitis C simulation, labelled so. `hw/scripts/check_impl.py` writes `<results>/hw/impl.json` for the hardware section and the energy figures.
- **Which reports `make report` rewrites.** The final report and its figure, and the Phase 2, 5 and 6 reports, which render from results files alone; on 2026-12-11 all three came out byte-identical to the committed ones. Phase 5 and 6's checks read the profile files, which git does not keep, so on a fresh clone those two are skipped with the reason. The Phase 1, 3, 4, 7 and 8 reports need raw data, the filter's caches, Phase 4's four run configs or the Vitis and Vivado outputs, so their own targets rewrite them.

## Open questions

I found these while transcribing the spec. CLAUDE.md says not to change contracts silently, so nothing here has been changed. Each one is to be raised when its phase starts.

None are open.

Settled on 2026-12-07: O2, the validation set (D14), and then O12, folds that lack a class, which replaced that rule (D26); O3, the Snyder example's tolerance (D27); O13, folds that cannot train (D28); O4, the filter's state bound (D37). Settled on 2026-12-08: O5, the parameter counts (D44); O6, the DEBUG_LAYERS element order (D51). Settled on 2026-12-10: O7, `hw/rtl/` in the layout (D73); O1, the Vivado machine, a rented Google Cloud machine for Phases 7 and 8 in one session (D80, D81); O8, Phase 8's names and the DMA's length register (D82); O9, the board's layout, registers and golden copies (D84, D87); O10, deploying with rsync, else scp (D85). Settled on 2026-12-11: O11, the benchmark's channel counts (D92).
