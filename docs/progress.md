# Progress

Each phase's task list is copied here when the phase starts and ticked as work lands (CLAUDE.md). A gate passes only by running its command (SPEC.md, Part C). Every pass is logged below with the date, git hash and command.

## Gate log

| Phase | Date | Git hash | Command | Result |
|---|---|---|---|---|
| 0 | 2026-12-07 | `b3e8704` | `make setup && make test` on a fresh `git clone` (macOS arm64) | Passed: 280 tests, exit 0. CI not run yet: the repository has no GitHub remote (HUMAN). |
| 1 | 2026-12-07 | `5bf67a0` | `make data CONFIG=configs/experiments/external_data.yaml` (data on the SU700 drive, decisions D2), then `make test` (macOS arm64) | Passed: all 24 cases built in 72 s with the download already verified, 16 included, leakage check passed on all 96 folds; 442 tests passed, exit 0. Open for the user before Phase 2: O12, folds whose training or validation set lacks a class. CI not run yet (D12). |
| 1 | 2026-12-07 | `a02501f` | `make data CONFIG=configs/experiments/external_data.yaml`, then `make test` (macOS arm64) | Re-run after O12 was settled by validating on the last 25% of each class (decisions D26). Passed: `make data` took 7 s with the download already verified and the raw caches reused; 24 cases built, 16 included, leakage check passed on all 96 folds. Of the 80 LOSO folds, 1 (chb23 loso_04) lacks interictal windows, down from 42 folds lacking a class; open question O13 proposes skipping it. 446 tests passed, exit 0. CI not run yet (D12). |
| 2 | 2026-12-07 | `e1750c1` | `make baseline CONFIG=configs/experiments/external_data.yaml`, then `make test` (macOS arm64) | Passed: the 16 included cases ran in 1 min 39 s. 94 folds were evaluated and 2 skipped: chb23 loso_04 and the chronological fold identical to it (decisions D28). 10 folds chose their threshold on training-fold interictal scores (Task 2.1). Random-score check passed: 1.44% of 3,200 LOSO and 0.67% of 3,000 chronological patient × repetition trials were called above chance, at α = 0.05. Baseline: 0 of 16 patients above chance (LOSO), median sensitivity 0.29, median FPR/h 0.88, median TiW 39.4%. 546 tests passed, exit 0. The user then reviewed the evaluation protocol in `reports/phase2_baseline.md` and confirmed it on 2026-12-07 (D36). CI not run yet (D12). |
| 1 | 2026-12-07 | `be71cea` | `make data CONFIG=configs/experiments/external_data.yaml` (macOS arm64) | Re-run with the `settled` flag: windows that start in the first 30 s of a file leave every fold (decisions D38). Passed: 24 cases built in 7 s with the raw caches reused, 16 included as before, leakage check passed on all 96 folds. CI not run yet (D12). |
| 2 | 2026-12-07 | `40e5356` | `make baseline CONFIG=configs/experiments/external_data.yaml` (macOS arm64) | Re-run on settled windows (D38). Passed: random-score check 0.91% of LOSO and 0.57% of chronological trials called above chance. LOSO: 0 of 16 patients above chance, median sensitivity 0.29, median FPR/h 0.88, median TiW 39.1% (was 39.4%). Chronological median sensitivity 0.00 (was 1.00): chb01's last seizure is no longer predicted. 11 folds use the training-fold threshold fallback (was 10). CI not run yet (D12). |
| 3 | 2026-12-07 | `40e5356` | `make filter-golden CONFIG=configs/experiments/external_data.yaml`, then `make test` (macOS arm64) | Passed: 16 cases, 465 files, 763.2 h filtered into the int16 cache. SNR 83.1 dB against float64 (target 80; 83.1 dB with the 50 Hz set). Largest passband difference +0.50 mdB. Worst-case state 2^32.32, below the 2^37 check (D37). Input shifts 2 to 5. 739 tests passed, exit 0. CI not run yet (D12). |
| 0 | 2026-12-07 | `bc23f54` | GitHub Actions `ci` workflow on push (ubuntu-22.04: `uv sync --locked`, then `make test`) | Passed on the first push to the private GitHub repository, as the user saw on the repository's Actions page (Claude cannot open the private page). This closes Phase 0's last gate check (decisions D12). |
| 4 | 2026-12-08 | `75ca98c` | `make train JOBS=8` with `configs/experiments/external_v0.yaml`, `external_data.yaml` (v1), `external_v2.yaml` and `external_ch8.yaml` (macOS arm64, data on the SU700 drive); then `make train-report` at `79e7dc5` and `make test` at `9640630` | Passed: each run trained 79 models in 16 cases and skipped chb23's two folds that cannot train (D28), in 74 min (v1), 97 min (v0), 5 h 12 min (v2) and 98 min (v1 with 8 channels). Mean validation window AUC: v0 0.7573, v1 0.7586, v2 0.7673, v1 with 8 channels 0.7763. The choice, v1 with 8 channels (D49), was committed in `2357224`, before the report and its test tables in `9640630`. Chosen run, leave-one-seizure-out: 3 of 16 patients above chance (baseline 0 of 16), median sensitivity 0.47, median FPR/h 1.27, median TiW 63.6%. The 8-channel data tree built for this run matched the 4-channel one in cases, segments, windows, blocks and folds; 10 folds' input shifts differ because the shift is taken over all 8 channels (D42). 808 tests passed, exit 0. CI runs on the next push. |
| 5 | 2026-12-09 | `ee7cf11` | `make quant CONFIG=configs/experiments/external_ch8.yaml JOBS=8` (macOS arm64, data on the SU700 drive), then `make vectors CONFIG=configs/experiments/external_ch8.yaml` twice and `make test` at `193d5ac` | Passed: the INT8 and INT4 QAT runs of v1 with 8 channels each trained 79 models in 16 cases and skipped chb23's two folds that cannot train (D28), in 2 h 14 min (INT8) and 4 h 8 min (INT4) of wall time. All 79 INT8 profiles unpack, validate (H4) and match their recorded SHA-256 (2,267 words each); layer shifts 5 to 8, input shifts 2 to 5, 0.001% of exported weights at ±127. Brevitas and the golden model agree on all 1,331,586 leave-one-seizure-out test-window decisions (100.00%, target 99%) and give equal scores on all 2,678,950 scored windows. Mean validation window AUC: FP32 0.7763, INT8 0.7505, INT4 0.7593. With INT8 golden scores, leave-one-seizure-out: 2 of 16 patients above chance (FP32 3), median sensitivity 0.58, median FPR/h 1.27, median TiW 59.9%. `make vectors` wrote 10 sets (3 patient sets, 6 edge sets and `sample`; 352 windows, 80 files) in 3 s, and a second run gave the same SHA-256 for every file (digest `4a8a603a`). 907 tests passed, exit 0. CI passed on the push of `d2e780d` on 2026-12-09, as the user saw on the repository's Actions page (Claude cannot open the private page). |
| 6 | 2026-12-10 | `0be18c5` | `make personalize CONFIG=configs/experiments/external_ch8.yaml JOBS=8` (macOS arm64, data on the SU700 drive), then `make test` at `0c6eb68` | Passed in 4 h 36 min of wall time, on a clean tree. 15 base models, one per subject fold (chb01 and chb21 together, R6), reached pooled validation AUC 0.742 to 0.808. 76 profiles for 16 patients: all five stages for 12, and four for chb03, chb06, chb14 and chb23, whose `ps` cannot train (D62). `ftB1` keeps `calibA` for 6 patients, and `ftB2` keeps `ftB1` for 4. Every profile unpacks, validates (H4) and matches its recorded SHA-256 and ID (2,267 words each), and every result records the run's config hash and commit. A separate check script confirmed three more things. Kept stages, and each patient's `base`, equal their source apart from the ID. Fine-tuned stages differ from `calibA` only in the FC layer, the threshold and the ID. Re-scoring six stages with the golden model reproduced their saved events. Median IoC by stage: `base` −0.018, `calibA` −0.020, `ftB1` +0.000, `ftB2` −0.018, `ps` +0.000. 1 of 76 patient-stage results is above chance (chb21 `calibA`, p = 0.048), and `ps` is at chance for all 12 patients that have one. The user accepted this flat curve on 2026-12-10, with no re-run (D70). 967 tests passed, exit 0. CI passed on the push of `3b36c6f` on 2026-12-10, as the user saw on the repository's Actions page (Claude cannot open the private page). |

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
- [x] CI green: the `ci` workflow passed on GitHub Actions at `bc23f54`, the first push to the private GitHub repository (2026-12-07). Phases 1 to 3 ran before this check passed, by the user's choice (decisions D12).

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

## Phase 2: Evaluation harness and baseline

Gate: `make baseline` generates `reports/phase2_baseline.md`; alarm, event and chance tests pass, including the Snyder worked example; random scores are not significant; all tests pass.

- [x] 2.1 Alarm logic (`eval/alarms.py`): `smooth(scores, segment_break, n)`, a causal moving mean over the last `n` windows that restarts at every segment break; `raise_alarms(t_end, smoothed, thr, refractory_s)` with `refractory_s = (sph + sop) × 60`; `choose_threshold(val_stream_scores, val_labels, cfg)`: candidates at every 0.5th percentile of the smoothed validation scores, the lowest whose validation false alarms per interictal hour are at most `target_fpr_per_h`; with under 1 interictal hour of validation, use training-fold interictal scores and log it
- [x] 2.2 Event scoring (`eval/events.py`): an alarm is correct for a seizure whose onset lies in `[t_a + sph, t_a + sph + sop]`; a leading, scorable seizure is predicted if any alarm is correct for it; a false alarm is an alarm raised during interictal time whose window contains no seizure onset; FPR/h; time in warning ρ; `EventResult(n_seizures, n_predicted, false_alarms, interictal_h, test_h, tiw, alarm_times)`
- [x] 2.3 Chance comparison (`eval/chance.py`, Snyder et al. 2008): λ, chance sensitivity, one-sided binomial p, IoC; the paper's worked example as a test; a seizure-time surrogate test when `evaluation.surrogates > 0`
- [x] 2.4 Aggregation and reports (`eval/metrics.py`, `eval/report.py`): per patient, pool the LOSO test blocks; across patients, the number above chance at α = 0.05 and the median sensitivity, FPR/h and TiW, with window AUC in a secondary column; the same for the chronological fold; every results JSON records config hash, git commit, seed and per-fold thresholds (R12)
- [x] 2.5 Baseline (`features/bandpower.py`, `train/baseline.py`): log band power from Welch's method on the mean-removed raw window, in 0.5–4, 4–8, 8–13, 13–30 and 30–40 Hz (20 features for 4 channels); logistic regression with `class_weight="balanced"`, standardised with training-fold statistics only (R3), scored by `decision_function`; every included patient through LOSO and chronological folds with the full alarm pipeline
- [x] 2.6 Harness calibration check: random-noise scores through the whole pipeline on every patient and fold, 200 times; the fraction of patients called significant at α = 0.05 is at most about 5%; recorded in the report
- [x] Deliverable: `reports/phase2_baseline.md` with the per-patient table, the cross-patient summary, the chronological results and the random-score check

Required tests:

- [x] Unit tests for alarms, events and chance, including the Snyder worked example

Gate checks:

- [x] `make baseline` generates `reports/phase2_baseline.md`
- [x] Alarm, event and chance tests pass, including the Snyder worked example
- [x] The random-score check passes
- [x] `make test` passes
- [x] HUMAN: the user reads `reports/phase2_baseline.md` and confirms the evaluation protocol before any model is trained. The user confirmed it on 2026-12-07 (decisions D36).

## Phase 3: Fixed-point filter golden model

Gate: `make filter-golden` generates `reports/phase3_filter.md`; the fixed-point filter tests pass; the SNR target is met; the filtered cache exists for every included case; all tests pass.

- [x] 3.1 Coefficients (`golden/filter_coeffs.py`): `design_sos(cfg)`, a float64 SOS array `[3, 6]` in the N3 order, for 60 Hz and, with `notch_hz=50`, for 50 Hz; `quantize_sos(sos, frac=24)`, an int32 `[3, 5]` array of `(b0, b1, b2, a1, a2)` with the N3 rounding and a 26-bit range check; both sets saved to `data/interim/filter_coeffs_60hz.json` and `_50hz.json` (decisions D40)
- [x] 3.2 Filter implementations (`golden/filter_fixed.py`): `filter_ref`, pure Python integers one sample at a time with every N3 saturation spelled out; `filter_fast`, a numba `@njit` loop with a pure-NumPy fallback, checking that states stay below 2^37 (decisions D37; N3 says 2^38); `to_y16(y)` and `to_x8(y16, input_shift)` exactly as N4
- [x] 3.3 Tests: `filter_fast == filter_ref` exactly on 50,000 samples each of random int16, full-scale steps, impulses, DC at ±32767 and a full-scale 60 Hz sine; SNR at least 80 dB against `scipy.signal.sosfilt` in float64 after the first 30 s of 10 minutes of synthetic EEG-like signal (1/f noise, a 10 Hz rhythm, slow drift, strong 60 Hz hum); filtering in 512-sample chunks with the state carried over equals one long call
- [x] 3.4 Filtered cache: for every included case and segment, reset the filter at the segment start, filter the whole segment and store `y16` as `data/interim/chbNN/filt/<file>.npy` (int16, memory-mapped); a `settled` flag on every window of both window tables, false when the window starts less than `settle_s` after its segment's start; training and evaluation skip unsettled windows, treated like a recording gap (decisions D38)
- [x] Re-run `make data` and `make baseline` with unsettled windows skipped, so Phase 4 is compared with the baseline on the same windows (decisions D38)
- [x] 3.5 Input shift: for each fold, on training windows only (R2), the smallest s in [0, 15] for which the 99.9th percentile of |y16| ÷ 2^s is at most 127, stored in the fold's results (`results/filter/results.json` until Phase 4 writes fold results; decisions D42)
- [x] Deliverable: `reports/phase3_filter.md` with the coefficient table and pole radii; float and fixed frequency responses from 0.1 to 128 Hz with the largest passband difference; the SNR test result; per-patient |y16| percentiles, the chosen shifts and the share of samples saturating at int8

Gate checks:

- [x] `make filter-golden` generates `reports/phase3_filter.md`
- [x] All Phase 3 tests pass and the SNR target is met
- [x] The filtered cache exists for every included case
- [x] `make test` passes

## Phase 4: Floating-point CNN training

Gate: `make train` runs every fold; `reports/phase4_fp32.md` exists; the decision entry with the variant choice precedes the test tables in git history; all tests pass.

- [x] 4.1 Dataset (`train/dataset.py`): `WindowDataset(case, fold, split, cfg, augment=False)` reads the `y16` memory maps, applies the fold's `input_shift` and returns `(x8` as a float32 tensor `[n_ch, 512]`, label), the values left as integers in [-128, 127]; training-only augmentation scales `y16` by a factor from `amplitude_scale` before the shift and saturation, and jitters window starts by up to `time_shift_samples` inside the label's allowed span; unsettled and label -1 windows are skipped (D46)
- [x] 4.2 Model (`models/cnn.py`): `SeizureNet1D(variant, n_ch)`, blocks of `Conv1d(bias=True, padding=dil*(k-1)//2)` → `BatchNorm1d` → `ReLU` → `MaxPool1d(pool)` when pool > 1, then global average pooling and `Linear(32, 2)`; `forward` returns logits [B, 2] and `score(x) = z1 - z0`; tests that every intermediate shape matches N9 for v0, v1 and v2 with 4 and 8 channels, and that the parameter counts match N9 exactly (convolution and linear parameters; open question O5, decision D44)
- [x] 4.3 Training loop (`train/train_fp32.py`), per included patient × fold × variant: AdamW with the config's lr and weight decay, batch 256, cross-entropy, a `WeightedRandomSampler` balancing the classes (an epoch draws as many windows as the training set holds, D45); up to `epochs_fp32` epochs with early stopping on validation window AUC (patience 10), keeping the best checkpoint; then the threshold with `choose_threshold` (Phase 2) on the validation stream, and alarms and event scoring on the test-block stream; outputs `results/fp32/<variant>/<case>/fold_<i>/{model.pt, metrics.json, scores.npz}`; Python, NumPy and torch seeded from `seed`, with `torch.use_deterministic_algorithms(True)` on CPU (D47)
- [x] 4.4 Variant selection: train v0, v1 and v2 with 4 channels and v1 with 8 channels; choose by mean validation window AUC across patients and folds, never by test results (R2); write the choice and its numbers into `docs/decisions.md` before the test-result tables are generated; report test results for every variant, with the pre-registered choice marked (rule fixed in D48)
- [x] 4.5 Report `reports/phase4_fp32.md`: a per-patient event-metric table for the chosen variant next to the Phase 2 baseline, the variant ablation table, and training-curve figures for three representative patients
- [x] Tests: shape and parameter-count tests; an over-fit test (on 64 windows, loss below 0.05 within 300 steps); a determinism test (re-running one fold on CPU reproduces its scores bit for bit)

Gate checks:

- [x] `make train` runs every fold: v0, v1 and v2 with 4 channels, and v1 with 8 channels
- [x] `reports/phase4_fp32.md` exists
- [x] The decision entry with the variant choice precedes the test tables in git history
- [x] `make test` passes

## Phase 5: Quantisation, export and golden vectors

Gate: all tests pass; every included fold has a valid profile; the vectors regenerate deterministically (same SHA-256 on re-run).

Runs on the chosen run's config, `configs/experiments/external_ch8.yaml` (v1 with 8 channels, D49), so results go under `results/ch8/` (D50).

- [x] 5.1 BatchNorm folding (`models/fold_bn.py`): `fold(model) -> FoldedSeizureNet` with plain biased convolutions (N8); test that outputs match the unfolded model in eval mode within 1e-5
- [x] 5.2 QAT model (`models/qcnn.py`), built with Brevitas from the folded network: a `QuantTensor` input with scale 1, zero-point 0, 8-bit signed; `QuantConv1d` with `Int8WeightPerTensorFixedPoint` weights and `Int32Bias` biases; `QuantReLU` with `Uint8ActPerTensorFixedPoint`, then `QuantMaxPool1d`; global average pooling, then `QuantLinear` with `Int8WeightPerTensorFixedPoint` and `Int32Bias`; weights restricted to [-127, 127]; how each Brevitas setting was achieved logged in `docs/decisions.md`; test that every scale the model reports is an exact power of two
- [x] 5.3 QAT training (`train/train_qat.py`): start from the folded FP32 weights; train `epochs_qat` epochs at `lr_qat` with the same sampler, validation and early stopping as Phase 4
- [x] 5.4 Export (`models/export.py`): weights `round(w / S_w)` asserted in [-127, 127]; biases `round(b / (S_w · S_in))` as int32; layer shifts `s_l = log2(S_out / (S_w · S_in))` asserted to be an integer in [0, 31] (retrain with the constraint and log it if an export fails); the FC input scale equals the conv3 activation scale; `Profile(...)` written with `blob.pack()` to `results/profiles/<case>_fold<i>.bin`
- [x] 5.5 Integer golden model (`golden/cnn_int.py`, NumPy only): `infer(profile, x8)` returns conv1, conv2, conv3, g, z and score per N5–N7 with int64 inside and asserted int32 ranges; a vectorised `infer_batch` (im2col-style gather); `infer_ref` with plain loops; `blob.py` with `pack`, `unpack` (magic, version, length and CRC checked, H6 error codes) and `validate`; tests: `infer_batch == infer_ref` on 500 random windows across 3 profiles, `unpack(pack(p)) == p`, a corrupted byte gives error 6
- [x] 5.6 INT8 evaluation: every test stream scored with the golden model; thresholds chosen on validation with the golden integer scores; FP32 vs INT8 (golden) vs INT4 (a QAT run with 4-bit weights and activations, simulated in software only); how often Brevitas and the golden model agree on the window decision (aim: at least 99%)
- [x] 5.7 Test vectors (`make vectors` → `vectors/<set>/`): three patients' profiles with 100 consecutive test windows each, plus edge sets (all-zero input, full-scale square waves, random int16 noise, single impulses, a filter reset mid-sequence); per set `profile.bin`, `input.bin` (H3), `flags.bin`, `expected_y16.bin` and `expected_x8.bin` (packed as in H2), `expected_layers.bin`, `expected_score.bin`, `meta.json` with counts, channel count, arch_id and a SHA-256 per file; a small committed set under `vectors/sample/` (1 profile, 4 windows)
- [x] Deliverable `reports/phase5_quant.md`: per-patient FP32/INT8/INT4 event metrics, every exported shift, the share of weights at ±127, and the Brevitas–golden agreement rate

Gate checks:

- [x] Every included fold has a valid profile
- [x] `make vectors` twice gives the same SHA-256 for every file
- [x] `reports/phase5_quant.md` exists
- [x] `make test` passes

## Phase 6: Personalisation pipeline

Gate: every included patient has all five profiles (`base`, `calibA`, `ftB1`, `ftB2`, `ps`), each passing `blob.validate`; results come from the golden integer model; tests cover the AdaBN statistics changes, the threshold selection and the FC patcher (only FC bytes and the CRC differ).

Runs on the chosen run's config, `configs/experiments/external_ch8.yaml`, as Phase 5 did (D50), so results go under `results/ch8/personalize/`. A fine-tune stage with no labelled interictal windows keeps the previous stage's model, and `ps` is reported missing where it cannot train (user decision, D62).

- [x] Config additions under `personalize:` (`calib_minutes: 60`, `adabn_minutes: 15`, `ft_after_seizures: [1, 2]`, `ft_epochs: 20`, `ft_lr: 5.0e-4`), plus `ft_qat_epochs`, `base_epoch_windows` and `fc_l2`, which the spec leaves open (D63)
- [x] Protocol per target patient P, chronological, every stage scored on the test blocks after P's 2nd leading seizure: `base` (cross-patient model trained on all other included patients, R6 groups kept together), `calibA` (first `calib_minutes` of settled recording, unlabelled: `input_shift`, AdaBN over the first `adabn_minutes`, re-fold, power-of-two PTQ, threshold from the calibration scores), `ftB1`/`ftB2` (labelled data up to and including the block of P's 1st/2nd leading seizure: `finetune_layers` retrained in FP32 at `ft_lr` for `ft_epochs`, a short QAT pass and export, threshold re-chosen on the latest labelled block), `ps` (all earlier blocks, as in Phase 5)
- [x] 6.1 `personalize/adabn.py`: `adabn(model_fp32, windows) -> model_fp32` resets and re-estimates BatchNorm running statistics in train mode with no gradient; `ptq_export(model, calib_windows) -> Profile` with power-of-two activation scales from max absolute values on the calibration windows
- [x] 6.2 `personalize/threshold.py`: `threshold_from_calibration(scores, target_fpr_per_h, refractory_s)` simulates alarms on the calibration stream and picks the lowest threshold meeting the target; when the calibration period is too short to observe that rate, the score quantile matching the target, logged
- [x] 6.3 `personalize/finetune.py`: everything frozen except `finetune_layers`, class-balanced sampling, early stopping on the most recent labelled block; returns a QAT-exported profile
- [x] 6.4 `cli personalize` writes `results/personalize/<case>/<stage>/{profile.bin, metrics.json}`
- [x] 6.5 Stretch (G7): `board/personalize_fc.py` fits a 2-class logistic regression (NumPy, L2, class weights) on `g` feature vectors from the FPGA's FEATURES mode plus labels; quantises with S_W = 2^-f, the largest f keeping max|W| ÷ S_W ≤ 127, and the bias at scale S_W · S_g; patches only the FC section of the current blob, recomputes the CRC and loads it; host tests check the integer FC weights against a host reimplementation on fixed features
- [x] Tests: AdaBN statistics changes, threshold selection, the FC patcher (only FC bytes and the CRC differ)
- [x] Deliverable `reports/phase6_personalization.md`: a per-patient table for base, calibA, ftB1, ftB2 and ps (sensitivity, FPR/h, TiW, IoC, p) and a figure of median IoC across patients by stage (the personalisation curve)

Gate checks:

- [x] `make personalize`: five profiles per included patient (less the `ps` profiles D62 reports missing), each passing `blob.validate`, all results from the golden model
- [x] `reports/phase6_personalization.md` exists
- [x] `make test` passes
- [x] HUMAN: the user reads the personalisation curve, the main result, and decides whether anything needs re-running before the hardware phases. The user accepted the flat curve on 2026-12-10, with no re-run (decisions D70).

## Phase 7: HLS accelerator

Gate: `make hls-csim hls-cosim hls-ip`. C simulation is exact on `vectors/sample` and three full sets; co-simulation is exact on `vectors/sample` and one full set; `check_hls_report.py` passes; the IP exports to `hw/build/ip/`. Budget for the synthesis estimates: DSP ≤ 40, BRAM36 ≤ 40, LUT ≤ 25,000, FF ≤ 30,000, estimated clock ≤ 8.75 ns, `INFER` latency ≤ 100,000 cycles, and II = 1 in every CNN inner loop.

Vivado and Vitis HLS do not run on this Mac (D1), so the gate needs a Linux x86-64 machine (open question O1, HUMAN).

- [x] 7.1 `hw/scripts/gen_params.py` reads the config and writes `hw/hls/include/accel_params.h`: `ARCH_ID`, `MAX_CH = 8`, `WIN = 512`, `PAR = 16`, `HW_VERSION`, `SETTLE_SAMPLES`, `BLOB_MAX_WORDS`, and for each layer `Lx_CIN, Lx_COUT, Lx_K, Lx_S, Lx_D, Lx_PAD, Lx_POOL, Lx_LIN, Lx_LOUT`; a test checks them against N9. Done: also the head, the filter's widths and the buffer sizes; the header is committed with a freshness test (D74).
- [x] 7.2 `accel_types.h`: `ap_int<16>` samples, `ap_int<8>` / `ap_uint<8>` activations, `ap_int<32>` accumulators, `ap_int<26>` filter coefficients, `ap_int<40>` filter state, `ap_int<72>` filter products, `ap_axiu<32,0,0,0>` stream words. Done.
- [x] 7.3 Top function `src/seizure_accel.cpp` with the spec's signature: `axis` on both streams, `s_axilite` (bundle `control`) on every scalar and on `return`, `ap_none` on `timestamp`; `static` state (two weight banks, the active-bank index, a profile-loaded flag, filter state `[MAX_CH][3][2]`, the samples-since-reset counter); dispatch on `mode` per H2, error 8 for an invalid mode. Done: `timestamp` is a volatile reference so that each read samples the counter (D75); transaction and error rules in D77.
- [x] 7.4 Profile loader `src/loader.cpp`: reads words up to `TLAST` into the inactive bank, updating a table-driven CRC-32 on the fly; checks magic, version, `total_words`, `arch_id` and CRC, and flips the active bank only if everything passes; header fields stored inside the bank. Done: every H6 load error checked in C (D79).
- [x] 7.5 Filter `src/filter.cpp`: loop over t, then c, applying the three sections exactly as N3 with saturation, then N4; II ≤ 8 per channel-sample; `x8` written to the activation buffer as `[c][t]`; `BYPASS_FILTER` treats input samples as `y16`. Done: exact in C; II = 8 is set by pragma, and synthesis confirms it at the gate (D76).
- [x] 7.6 CNN engine `src/cnn.cpp`: `conv_layer<CIN, COUT, K, S, D, PAD, LIN, LOUT>(in, out, W, B, shift)` looping over output position, output-channel group of `PAR`, input channel, then kernel tap, with II = 1 on the innermost loop, `PAR` accumulators fully partitioned and weights partitioned cyclically by `PAR`; requantise and ReLU per N5, then max-pool in a second pass; GAP and FC per N6; cycles within 10% of N9 (about 27,700 for v1); ping-pong buffers input → A, conv1 → B, conv2 → A, conv3 → B, 4,096 bytes each. Done: exact in C; II = 1 and the cycle count come from synthesis at the gate (D76, D78).
- [x] 7.7 Cycle counters: `hw/rtl/cycle_counter.v`, a free-running 64-bit counter wired to `timestamp`, read at the start and end of compute and stream I/O inside `#pragma HLS PROTOCOL fixed` regions; if that proves unreliable, cycles from co-simulation and `perf_counter_ns` on the board, logged. Done: whether the reads are reliable shows only in co-simulation and on the board (D75).
- [x] 7.8 Testbench `tb/tb_seizure_accel.cpp`: a vector-set directory as `argv[1]`; four passes, each after a filter reset: `INFER` (scores), `DEBUG_TAP` (`x8`), `DEBUG_LAYERS` (every layer) and `FILTER_ONLY` (`y16`); negative tests (one flipped byte gives error 6 and leaves the previous profile active; `INFER` before any load gives error 7); a swap test (profile A, 10 windows, profile B, 10 windows); returns 0 only if every comparison is exact, and prints the first mismatch with window, layer, index, expected and actual. Done: exact on all ten local sets with `make hls-host` (D72, D79).
- [x] 7.9 `run_hls.tcl`: project `hw/build/hls`, part `xc7z020clg400-1`, 10 ns clock with 12.5% uncertainty; `csim_design -argv`, `csynth_design`, `cosim_design -rtl verilog -argv` and `export_design -format ip_catalog`, with an environment variable selecting the steps; `hw/scripts/check_hls_report.py` parses `csynth.xml` and fails on budget violations. Done: dry-run with stand-in Vitis commands; the first real run is the gate (D78).

Status on 2026-12-10: every Phase 7 file is written, and everything this Mac can run passes: `make hls-host` (all ten local vector sets exact, 1,744,032 checks), the parameter and report-check tests, and `make test` (994 passed). CI failed on the push of `7c8d31b` in a Phase 1 test that failed at random on Linux, and passed on `eec1779`, which fixed that test, as the user saw on the repository's Actions page. There was no Linux machine with Vitis HLS (O1, D71), so the gate runs on a rented Google Cloud machine (D80). By the user's decision it runs once, at the end, in one session with Phase 8's build (D81; steps in `docs/vivado_cloud_session.md`). The checks below stay open until it has run.

Gate checks:

- [ ] HUMAN: a Linux x86-64 machine with Vivado and Vitis HLS 2022.2 or 2023.1 (O1; versions in D0). A rented Google Cloud machine (D80), in one session with Phase 8 (D81); the steps are in `docs/vivado_cloud_session.md`
- [ ] `make hls-csim`: exact on `vectors/sample` and three full sets
- [ ] `make hls-cosim`: exact on `vectors/sample` and one full set
- [ ] `check_hls_report.py` passes the budget
- [ ] `make hls-ip`: the IP exports to `hw/build/ip/`
- [ ] `make test` passes

## Phase 8: Vivado system integration

Gate: `make bitstream` runs end to end from a clean checkout plus the exported IP; `check_impl.py` passes (no negative setup, hold or pulse-width slack, no unconstrained endpoints, FCLK_CLK0 at `hw.clock_mhz`, LUT ≤ 60%, BRAM ≤ 60%, DSP ≤ 50%, the address map, and the register offsets against H1); `seizure_accel.bit` and `seizure_accel.hwh` exist in `hw/build/` with matching basenames.

Phase 8 started on 2026-12-10, before Phase 7's gate has run, by the user's decision: both run in one cloud session at the end (D81). Its gate counts only once Phase 7's has passed.

- [x] 8.1 Block design script `hw/vivado/build_bd.tcl`, run with `vivado -mode batch -source`: project `hw/build/vivado`, part `xc7z020clg400-1`; `board_part` only if the PYNQ-Z2 board files are installed, else the Zynq preset `hw/vivado/pynq_z2_ps7_preset.tcl`, logging which path was used; IP repository `hw/build/ip/`; `processing_system7_0` (FCLK_CLK0 100 MHz, M_AXI_GP0, S_AXI_HP0 64-bit, IRQ_F2P), `axi_dma_0` (simple mode, MM2S and S2MM, 32-bit streams, 26-bit length, 16-beat bursts), `seizure_accel_0`, `cycle_counter_0` from `hw/rtl/` wired to `timestamp`, interconnect or SmartConnect for control and data, `xlconcat` into IRQ_F2P, `proc_sys_reset` on FCLK_CLK0; streams MM2S → `s_in` and `s_out` → S2MM; `assign_bd_address`, validate, HDL wrapper; cell names exactly `axi_dma_0` and `seizure_accel_0`. Done: the DMA length register is H7's 23 bits (O8); the board files come from AMD's board store, and their source goes to `build_info.txt`; clock and reset nets, interrupt order and the counter's interface in D82.
- [x] 8.2 Implementation `hw/vivado/build_bitstream.tcl`: default strategies, 4 jobs; `.bit` and the handoff with the same basename; `utilization.rpt`, `timing_summary.rpt` and `power.rpt` in `hw/build/out/reports/`. Done: H7's names `seizure_accel.bit` and `.hwh` (O8, D82); the strategy is the config's `hw.impl_strategy`; make copies the overlay to `hw/build/` only once the gate passes (D83).
- [x] 8.3 Gate `hw/scripts/check_impl.py`: fails on WNS < 0, WHS < 0, any unconstrained endpoint, or LUT > 60%, BRAM > 60%, DSP > 50%; writes `reports/phase8_impl.md` with utilisation, slack, an Fmax estimate and Vivado's vectorless power estimate, labelled as an estimate. Done: also pulse-width slack, a timed-endpoint count and FCLK_CLK0's frequency; tested on synthetic Vivado 2023.1 reports, so the first real ones may need the parser adjusted (D83).
- [x] 8.4 Address map check: `seizure_accel_0` and `axi_dma_0` have base addresses in the `.hwh`, and the offsets in `xseizure_accel_hw.h` match the register table. Done: "the H2 table" read as H1's; the header's offsets must equal the `.hwh`'s register map and give every H1 argument at H1's width; a passing build's register map goes into `docs/architecture.md` (D83).

Status on 2026-12-10: every Phase 8 file is written and tested on the Mac without Vivado. The scripts run under `tclsh` with stand-ins for Vivado's commands (`tests/hw/test_vivado_tcl.py`), and the gate runs on synthetic reports (`tests/hw/test_check_impl.py`); `make test`: 1,071 passed in 162 s, and `make lint` is clean. CI passed on the push of `1f34b7f` on 2026-12-10, its first run with the step that installs Tcl, as the user saw on the repository's Actions page (Claude cannot open the private page). The gate checks below wait for the cloud session (D81).

Gate checks:

- [ ] HUMAN: the cloud session, with the PYNQ-Z2 board files from AMD's board store (D80–D82); the steps are in `docs/vivado_cloud_session.md`
- [ ] Phase 7's gate passes first
- [ ] `make bitstream` runs end to end from a clean checkout plus the exported IP
- [ ] `check_impl.py` passes and writes `reports/phase8_impl.md`
- [ ] `hw/build/seizure_accel.bit` and `seizure_accel.hwh` exist with matching basenames
- [ ] `make test` passes

## Phase 9: PYNQ driver and on-board verification

Gate: every vector set matches exactly on the board; the negative and swap tests pass; at least one full test stream per included patient (or the first 3 patients if time is short; log which) matches the host golden scores exactly.

Phase 9 started on 2026-12-10, before the gates of Phases 7 and 8 have run (D81). The board is not set up yet, so the code is written and tested on the Mac against a stand-in for PYNQ, and the board steps run at the end, after the cloud session (D89). Its gate counts only once Phase 8's has passed.

- [x] 9.1 Deploy (`make deploy BOARD=<ip>`): `hw/scripts/deploy.sh` copies `seizure.bit`, `seizure.hwh`, `board/`, the chosen profiles and the chosen vector sets to `/home/xilinx/seizure/` over scp; the address from `BOARD`; SSH keys from Phase 0, no stored password. Done: rsync over SSH, else scp (O10, D85); the overlay is H7's `seizure_accel.*` (D82) with its `.json` (D86); exported streams go too (D88); `deploy_info.json` records what was sent.
- [x] 9.2 Driver `board/driver/seizure_accel.py`: `SeizureAccel` with `load_profile`, `reset_filter`, `infer`, `features`, `debug_tap`, `debug_layers`, `filter_only` and `status`; buffers allocated once, flushed before and invalidated after each transfer; the call order and a 50 ms `ap_done` timeout raising `AccelTimeout` with a register dump; H3 packing with NumPy views; `hw_version` and `ARCH_ID` checked on construction. Done: offsets from `ip.register_map` by name (O9, D84); `ARCH_ID` from the overlay's `.json`, and `hw_version` from a probe call in mode 7; each DMA channel polled against the same deadline (D86).
- [x] 9.3 Vector replay `board/verify/run_vectors.py <set_dir>...`: for each set, reset, load the profile, every window in `INFER`, `DEBUG_TAP`, `DEBUG_LAYERS` and `FILTER_ONLY` against the expected files; Phase 7's negative tests (corrupted blob → error 6 with the profile kept; infer before load → error 7) and the swap test; `results/board/verify_<set>.json` with exact counts and the first mismatch. Done: also `FEATURES` and a mixed-mode pass, in the testbench's order (D79); the derived swap, and a swap between consecutive sets; each file records the overlay, `deploy_info.json` and the commit.
- [x] 9.4 Stream replay `board/verify/replay_stream.py`: an int16 test stream from `seizure export-stream`, window by window through the board and through `board/_golden` on the ARM; both series in `results/board/stream_<case>.npz`, identical; then the host's alarm logic (`eval/alarms.py` copied to `_golden`). Done: `seizure export-stream` writes one fold's test block, each touched segment from its start (D88); results are named `stream_<case>_fold<i>`; numba is never imported on the board (D87).
- [x] 9.5 Host comparison `seizure board-compare`: pulls the board's results and checks alarm times and event metrics against the host golden results exactly. Done: also every vector set, board = ARM, and board = Phase 5's golden scores on every test window; writes `<results>/board/board_compare.json` with the patients covered (D88).

Status on 2026-12-11: every Phase 9 file is written and tested on the Mac against the stand-in (D89); `make test`: 1,151 passed in 153 s, and `make lint` is clean. CI failed on the push of `e52e1f7`. Its log was not seen. The one Phase 9 test found to behave differently on Linux is the `make -n deploy` dry run: under `make test`, CI's GNU make 4.3 takes it for a sub-make and prints "Entering directory" lines, which macOS's make 3.81 does not. CI passed on `d6c5608`, which runs that make as a top-level make, as the user saw on the repository's Actions page (Claude cannot open the private page). Nothing has run on a board.

Gate checks:

- [ ] HUMAN: set up the board, after the cloud session (steps below)
- [ ] Phase 8's gate passes first
- [ ] `make deploy BOARD=<ip>` copies everything with a key login
- [ ] On the board, `run_vectors.py` on every vector set: all exact, with the negative and swap tests
- [ ] On the board, `replay_stream.py` on one stream per included patient, or the first 3, logged
- [ ] `make board-compare BOARD=<ip>` passes
- [ ] `make test` passes

The board steps, at the end (HUMAN where marked). The commands on the board follow PYNQ v3's documentation; confirm them on the image.

1. HUMAN: flash the PYNQ-Z2 image (v3.x) from the PYNQ website to a micro-SD card of 16 GB or more, set the boot jumper to SD, connect Ethernet and power, and note the board's address (192.168.2.99 when cabled straight to a computer; the router assigns one otherwise).
2. HUMAN, once: from the Mac, `ssh-copy-id xilinx@<ip>`, then change the default password on the board (`passwd`). Never paste a password into the chat or a file.
3. After the cloud session: copy `seizure_accel.bit`, `.hwh` and `.json` from the results archive's `out/` into `hw/build/` once Phase 8's gate passes (`docs/vivado_cloud_session.md`).
4. `make export-stream CONFIG=configs/experiments/external_ch8.yaml` (streams into `<processed>/streams/`, on the SU700 drive).
5. `make deploy BOARD=<ip> CONFIG=configs/experiments/external_ch8.yaml`.
6. On the board (`ssh xilinx@<ip>`): `sudo -i`, `source /etc/profile.d/pynq_venv.sh`, `cd /home/xilinx/seizure`, then `python3 -m board.verify.run_vectors vectors/*` and `nohup python3 -m board.verify.replay_stream streams/*.npy > replay.log 2>&1 &`. The stream replay may take one to two hours a patient (D88).
7. On the Mac: `make board-compare BOARD=<ip> CONFIG=configs/experiments/external_ch8.yaml`.

## Phase 10: Benchmarks, external test and final report

Gate: `make report` runs from the results with no manual steps; the C baseline matches the vectors exactly; the benchmarks are complete; Siena has run; the report lists both energy sources with labels; every number in the report is traced to a results file.

Phase 10 started on 2026-12-11, before the gates of Phases 7–9 have run (D81). The parts that run on the Mac are written and tested here. The board benchmark, the power-meter readings and Vivado's power report come at the end, after the cloud session and Phase 9's board steps.

- [x] 10.1 CPU baselines `cpu_baseline/`: `cnn_int.c`, a plain C99 port of the integer golden model (filter + CNN), built on the board with `gcc -O3 -mcpu=cortex-a9 -mfpu=neon`. It reads the same blobs and vectors and MUST match them exactly (`make -C cpu_baseline test` on the board). The NumPy golden model on the ARM (`board/_golden`) is a second baseline. For reference only: the FP32 PyTorch model on the development PC, labelled as a different machine. Done on the Mac: `cnn_int.c` matches every local vector set exactly in CI; `seizure bench-host` times FP32 on the development PC (D92). The board run comes at the end.
- [x] 10.2 Benchmark script `board/benchmark/bench.py`: for 1, 2, 4 and 8 channels where profiles exist, 1,000 windows after 50 warm-up calls. It reports the median, p95 and p99 of `cycles_compute` and `cycles_total` (in µs at the actual clock), the end-to-end `infer()` wall time, and the C and NumPy CPU times per window on one core. It also reports the profile load time (`load_profile` on the largest blob), the sustained throughput when streaming back to back, and the real-time margin: the window hop divided by the p99 end-to-end time. Done: `python -m board.benchmark`, counts as in D92 (1 skipped under H1; timing-only profiles where no trained one exists); tested on the Mac with stand-ins for the board.
- [x] 10.3 Energy, from two labelled sources: Vivado's `power.rpt` (PL dynamic power), and the board measured with an inline USB power meter (HUMAN). The meter gives the mean power idle with the bitstream loaded, while streaming the benchmark, and for the CPU baseline. Energy per inference = (P_active − P_idle) × time per window. Report the meter model and its resolution, and that board-level numbers include the whole board. Done: `seizure.energy` and the `power_manual.json` format (D92); `check_impl.py` saves Vivado's power in `hw/impl.json`. The readings themselves are HUMAN steps at the end.
- [x] 10.4 External test on Siena (`data/siena.py`, `seizure external-test`):
  - EDF headers give the sampling rate (512 Hz expected) and channel labels;
  - the bipolar pairs of the config's channels are built from the referential channels, and a patient missing an electrode is dropped and logged;
  - signals are resampled to 256 Hz with `resample_poly` and scaled to CHB-MIT's int16 units, with the scale factor logged;
  - seizure times come from the text annotations, with a parser test against two files checked by hand;
  - the Phase 1 rules apply, and base, calibA and (with ≥ 2 leading seizures) ftB1 are evaluated with the golden integer model;
  - the report gives results per patient and the share of patients beating chance at p < 0.05;
  - nothing is tuned on Siena, and it runs once, after `git tag frozen-v1` on a clean tree (R7).

  Done: `data/siena.py`, `seizure external-test` and `make siena-data` (D93), tested on the two hand-checked lists and synthetic patients. Siena itself runs once, after `frozen-v1`.
- [x] 10.5 Final report (`make report` → `reports/final_report.md` plus `reports/figures/`), in eight sections:
  1. summary, with the R15 disclaimer;
  2. data and inclusion;
  3. methods;
  4. results: per-patient tables (FP32, INT8, each personalisation stage), the chance tests, the personalisation curve and Siena;
  5. hardware: resources, timing, latency, throughput, energy and the CPU comparison;
  6. the bit-exactness chain, with match counts;
  7. limitations;
  8. reproduction.

  Done: `seizure report` (D94) writes the report, its trace and its figure, and rewrites the Phase 2, 5 and 6 reports; the trace test passes on synthetic results and on the committed report.

  Every number is read from a file in `results/`, and a test checks that each number in the report appears in some results file.

Status on 2026-12-11: every part of Phase 10 that runs on the Mac is written and tested (D92–D94); `make test`: 1,269 passed in 151 s, and `make lint` is clean. On the clean tree at `60d6764`, `make hls-host` matched all 10 vector sets (1,744,032 checks, 0 mismatches), and the first `make report` traced each of its 1,364 numbers to a results file (`1f8a84b`). CI passed on `1f8a84b`, as the user saw on the repository's Actions page. Nothing has run on a board. Siena ran once, from `frozen-v1` on `e71384f`: 2 of its 14 patients met the inclusion rules, and neither beat chance at any stage.

Gate checks:

- [x] HUMAN: read and accept the Siena licence on PhysioNet (2026-12-11, D91)
- [x] Siena downloaded to the SU700 drive (2026-12-11: 58 files, 21.80 GB, each checked against `SHA256SUMS.txt`)
- [ ] `make -C cpu_baseline test` on the board: exact on the vectors
- [ ] `python -m board.benchmark` on the board writes every metric
- [ ] Vivado's `power.rpt` from the cloud session; HUMAN: the power meter's readings in `results/board/power_manual.json`
- [x] `git tag frozen-v1`, then `seizure external-test` once, on a clean tree (2026-12-11: the tag is on `e71384f`, and the run took 34 min. Of 14 patients, PN00 was dropped and 2 were included, PN03 and PN14; 0 of 2 were above chance at p < 0.05 at base, calibA and ftB1)
- [ ] `make report` runs from the results with no manual steps, labels both energy sources, and traces every number
- [ ] `make test` passes
