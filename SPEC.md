# FPGA-Accelerated Personalized Seizure Prediction: Build Spec for Claude Code

Dec 7, 2026 · Tan

> This file is the Markdown export of the 45-page PDF *FPGA-Accelerated Personalized Seizure Prediction Build Spec for Claude Code*, transcribed on 2026-12-07. The wording is the original's. Only the formatting was rebuilt for Markdown: headings, tables, lists and code blocks. The system-architecture figure is in [docs/figures/system_architecture.png](docs/figures/system_architecture.png), with a text version below it.

## How to use this spec

This spec tells Claude Code exactly how to build a patient-personalised seizure-prediction system on a PYNQ-Z2 FPGA board, phase by phase, with every file, interface, number and acceptance test fixed in advance. It turns the companion literature review (a linked document; the link did not survive the PDF export) into buildable steps. Where the two disagree, this spec wins.

**The project in one paragraph.** The system takes 4 bipolar scalp EEG channels at 256 Hz and filters them in fixed-point hardware. It runs an INT8 1D convolutional network on every 2-second window in the FPGA fabric and returns a pre-seizure score. Python on the ARM cores smooths scores into alarms. It swaps in a new patient's weights, about 8 KB, over DMA without reloading the bitstream. Results are scored with event-level metrics on CHB-MIT, then tested once on the Siena dataset.

**How to hand this to Claude Code.**

1. Export this doc as Markdown and save it at the root of a new, empty git repository as `SPEC.md`.
2. Create `CLAUDE.md` next to it with the block below.
3. Start Claude Code in the repository and say: "Read CLAUDE.md and SPEC.md, then do Phase 0."
4. Run one phase per session. Check that phase's acceptance tests in Part C before asking for the next.

```markdown
# Project instructions for Claude Code
- SPEC.md is the full specification. Read all of Part A before writing any code.
- Work one phase at a time, in order. Do not start a phase until the previous phase's acceptance tests pass.
- At the start of each phase, copy its task list into docs/progress.md and tick items off as you finish them.
- Never break a rule in the "Ground rules" section. If a rule blocks you, stop and ask.
- All tunable numbers live in configs/default.yaml. Never hard-code a value the config defines.
- Run `make test` before calling any task done, and show the real test output.
- Steps marked HUMAN need the user. Stop, print exact instructions, and wait.
- Follow "Numeric contract" and "Hardware interface contract" exactly. If something there looks wrong, ask; do not change it silently.
- Keep a dated entry in docs/decisions.md for every choice the spec leaves open.
```

**Conventions.** MUST is mandatory and SHOULD is the default unless a logged decision says otherwise. HUMAN marks a step that needs a person, hardware or a licence. Paths are relative to the repository root. The golden model is the bit-exact Python reference that defines correct hardware behaviour.

# Part A. Rules and contracts

## Goals, scope and definition of done

The deliverable is an engineering demonstrator of personalised, reconfigurable EEG inference on an FPGA, evaluated honestly. It is not a clinical seizure predictor.

**Target platform.** The primary board is the TUL PYNQ-Z2, part `xc7z020clg400-1`, with 2 × Cortex-A9 at 650 MHz and 512 MB DDR3. All hardware phases target it. A Kria KV260 port is an optional stretch goal after Phase 11.

**Goals.**

| ID | Goal | Measured by |
|---|---|---|
| G1 | Reproducible CHB-MIT pipeline with event-level evaluation and a chance comparison | Phase 2 report: sensitivity, FPR/h, time in warning, IoC and p-value per patient |
| G2 | Per-patient INT8 1D CNN trained with QAT and power-of-two scales | Phase 5: FP32 vs INT8 table; integer golden model matches QAT export |
| G3 | One HLS accelerator IP doing filtering and CNN inference, bit-exact with the golden model | Phase 7 co-simulation and Phase 9 on-board checks: 100% exact match |
| G4 | Runtime patient swap by DMA, with no bitstream reload | Phase 9: swap time measured; scores change to the new patient's golden values |
| G5 | Honest benchmarks of latency, resources, power, energy and CPU baselines | Phase 10 report with the tables defined there |
| G6 | Live demo replaying recorded EEG with a "swap patient" button | Phase 11 dashboard |
| G7 (stretch) | On-board personalisation: the FPGA extracts features and the ARM retrains the final layer | Phase 6 feature mode plus on-board training script |

**Out of scope.** Clinical claims, recording from live people without HUMAN approval and electrical isolation, intracranial data, multi-day forecasting, ASIC work, and any GPU or cloud dependency at runtime.

**Definition of done.**

1. `make test` passes on the host with no skipped tests except those marked `@pytest.mark.board` or `@pytest.mark.vivado`.
2. `reports/phase2_baseline.md`, `reports/phase5_quant.md` and `reports/final_report.md` exist and are generated by scripts, not by hand.
3. `hw/build/seizure_accel.bit` and `.hwh` build from a clean checkout with `make bitstream`, and timing is met at 100 MHz.
4. On the board, `python -m board.verify` reports bit-exact scores on at least 1,000 test windows and every swapped patient.
5. `python -m board.benchmark` writes `results/board_bench.csv` with every metric listed in Phase 10.
6. The demo notebook runs end to end on the board from the README instructions.

## Ground rules

These rules protect the validity of every result. Claude Code MUST follow them in every phase, cite them by number in code review comments, and stop and ask if one blocks progress.

### Data and evaluation

**R1 — No random window splits.** Train/validation/test splits are made per patient by seizure and by time block (Phase 1). No sample may appear in both a training window and a test window. Overlapping windows are allowed only inside the training set.

**R2 — Test data is untouchable.** No threshold, channel choice, occurrence period, hyperparameter, normalisation statistic or early-stopping decision may use data from a test fold. Validation data is the last 25% (by time) of each training fold.

**R3 — Causal statistics only.** Any normalisation uses training-fold statistics or a causal running estimate, never statistics computed over a whole recording.

**R4 — Event-level metrics always.** Every reported result includes sensitivity, false alarms per hour, time in warning, improvement over chance and its p-value. Window accuracy and AUC are secondary and are never reported alone.

**R5 — Labelling rules are fixed.** Score leading seizures only. Interictal windows lie at least 4 h from any seizure. Preictal windows follow SPH and SOP from the config. Ictal and postictal data, and windows touching a recording gap, are excluded.

**R6 — Same person, same fold.** chb01 and chb21 are the same child and MUST share a fold in any cross-patient experiment.

**R7 — One external test.** The Siena test runs once, after `git tag frozen-v1`. Its script MUST refuse to run if the tag is missing or the working tree is dirty.

### Numerics and hardware

**R8 — The golden model is the truth.** Any bit difference between hardware and the golden model is a hardware bug. Changing the golden model requires a logged decision in `docs/decisions.md` and regenerated test vectors.

**R9 — Train on what the hardware sees.** CNN training data MUST come from the fixed-point causal filter golden model. Never use `filtfilt` or floating-point filters for training inputs.

**R10 — Contracts are frozen.** The numeric contract and hardware interface contract sections define formats, rounding, layouts and register meanings. Change them only through a logged decision and a version bump of the weight blob.

**R11 — Board code is NumPy-only.** Code under `board/` may import only the Python standard library, NumPy and PYNQ.

### Engineering hygiene

**R12 — Seeded and traceable.** All randomness comes from the config `seed`. Every results JSON records the config hash, git commit and seed.

**R13 — Tests before done.** Every module has unit tests. Every numeric kernel is tested against a slow, obviously-correct reference. Never skip, xfail or loosen a test to get CI green.

**R14 — No raw data in git.** Datasets download to `data/raw/`, which is git-ignored. The README cites every dataset as its licence requires.

### Safety and claims

**R15 — Not a medical device.** The README and every report say "research demonstrator, not a medical device". No wording may claim the system predicts seizures for patients.

**R16 — No live subjects without isolation.** Never write code or instructions that connect electrodes on a person to the FPGA board or to any mains-powered machine. Live EEG is optional, HUMAN-approved, and only through a battery-powered amplifier with a wireless link.

## Toolchain and environment

Three machines are involved: a Linux host for data, training and FPGA builds; the PYNQ-Z2 board; and optionally a second machine for live EEG. Claude Code runs on the host.

| Area | Requirement | Notes |
|---|---|---|
| Host OS | Ubuntu 22.04 LTS, x86-64 | AMD's FPGA tools support it; WSL2 is possible but slower for Vivado |
| Host hardware | 16 GB RAM or more; about 120 GB free disk; GPU optional | CHB-MIT alone is 42.6 GB; the model trains fine on a CPU |
| Python (host) | 3.11, managed with `uv` and a committed lock file | One environment for everything on the host |
| Python packages (host) | numpy, scipy, pandas, pyedflib, numba, torch 2.x (CPU build is enough), brevitas, scikit-learn, pyyaml, pydantic 2, matplotlib, tqdm, pytest, pytest-xdist | `mne` is optional, for plots only |
| FPGA tools | Vivado and Vitis HLS 2022.2 or 2023.1, free Standard edition | These versions use the Tcl `vitis_hls` flow. From 2023.2 AMD moved HLS to the unified `v++` flow; adapt `hw/hls/run_hls.tcl` if you use it |
| Board definition | TUL PYNQ-Z2 board files installed into Vivado | HUMAN step |
| RTL simulation (optional) | Verilator 5.x and cocotb for any hand-written RTL | Not needed if everything is HLS |
| Board image | Latest official PYNQ image for PYNQ-Z2 from pynq.io (v3.x) | Record the exact version in `docs/decisions.md` |
| Board Python | What the PYNQ image ships: Python 3, NumPy, the `pynq` package | No PyTorch on the board (R11) |
| Connectivity | Board on the same LAN as the host; SSH and Jupyter reachable | `make deploy` copies files with `rsync` over SSH |

**Make targets.** The `Makefile` is the single entry point and every phase adds its targets here:

| Target | Does | Phase |
|---|---|---|
| `make setup` | Creates the uv environment and installs pre-commit hooks | 0 |
| `make test` | Runs all host tests in parallel | 0 |
| `make data` | Downloads CHB-MIT, builds timelines, windows and splits | 1 |
| `make baseline` | Trains and evaluates the band-power baseline | 2 |
| `make filter-golden` | Builds filter coefficients and the filtered int16 cache | 3 |
| `make train` | Trains FP32 CNNs per patient with leave-one-seizure-out | 4 |
| `make quant` | Runs QAT, exports INT8 profiles, writes the quantisation report | 5 |
| `make vectors` | Writes golden test vectors for HLS and the board | 5 |
| `make personalize` | Builds base and per-patient profiles | 6 |
| `make hls-csim` / `make hls-cosim` / `make ip` | HLS C simulation, RTL co-simulation, IP export | 7 |
| `make bitstream` | Vivado block design, implementation, `.bit` and `.hwh` | 8 |
| `make deploy` | Copies `board/`, the overlay and profiles to the board | 9 |
| `make report` | Regenerates every report from results files | 10 |

## Repository layout

Claude Code MUST create exactly this structure and keep one source of truth for shared code. The integer golden model and blob packer live in `src/seizure/golden/`, which is NumPy-only. `make deploy` copies them into `board/`; they are never edited there.

```text
seizure-fpga/
├── CLAUDE.md                     # instructions block from "How to use this spec"
├── SPEC.md                       # this document, exported as Markdown
├── README.md                     # quick start, dataset citations, "not a medical device"
├── Makefile                      # all entry points (see Toolchain)
├── pyproject.toml, uv.lock
├── configs/
│   ├── default.yaml              # the one config (see Configuration)
│   └── experiments/              # small overrides: model_v0.yaml, model_v2.yaml, ch8.yaml, sop15.yaml ...
├── docs/
│   ├── progress.md               # per-phase checklists, ticked as work lands
│   ├── decisions.md              # dated log of every open choice
│   └── architecture.md           # generated diagrams and register map
├── data/                         # git-ignored
│   ├── raw/chbmit/  raw/siena/
│   ├── interim/                  # timelines (*.json), filtered int16 caches (*.npy, memory-mapped)
│   └── processed/                # window index tables (*.npz), fold definitions (*.json)
├── src/seizure/
│   ├── config.py                 # pydantic schema; load_config(path, overrides) -> Config
│   ├── cli.py                    # argparse sub-commands used by the Makefile
│   ├── data/
│   │   ├── download.py           # PhysioNet download with SHA256 check and resume
│   │   ├── chbmit_summary.py     # parse chbNN-summary.txt
│   │   ├── edf_io.py             # raw int16 reading with pyedflib, channel selection by name
│   │   ├── timeline.py           # absolute per-case timeline, gaps, seizures
│   │   ├── labels.py             # leading seizures; preictal / interictal / excluded masks
│   │   ├── windows.py            # window index tables
│   │   ├── splits.py             # leave-one-seizure-out folds, validation tails
│   │   └── siena.py              # same API for the Siena dataset
│   ├── golden/                   # NumPy-only (numba optional, with a NumPy fallback)
│   │   ├── fixed.py              # rounding, saturation and shift helpers used everywhere
│   │   ├── filter_coeffs.py      # biquad design and quantisation
│   │   ├── filter_fixed.py       # integer DF2T filter: fast path + slow reference
│   │   ├── cnn_int.py            # integer CNN: the hardware's exact arithmetic
│   │   └── blob.py               # pack / unpack / validate patient profiles
│   ├── features/bandpower.py     # baseline features
│   ├── models/
│   │   ├── cnn.py                # SeizureNet1D, variants v0 / v1 / v2
│   │   ├── fold_bn.py            # BatchNorm folding
│   │   ├── qcnn.py               # Brevitas QAT version of the folded network
│   │   └── export.py             # QAT model -> integer weights, biases, shifts -> profile
│   ├── train/   dataset.py  baseline.py  train_fp32.py  train_qat.py
│   ├── eval/    alarms.py  events.py  chance.py  metrics.py  report.py
│   └── personalize/  adabn.py  threshold.py  finetune.py
├── hw/
│   ├── scripts/gen_params.py     # config -> hw/hls/include/accel_params.h
│   ├── hls/
│   │   ├── include/  accel_types.h  accel_params.h (generated)
│   │   ├── src/      seizure_accel.cpp  filter.cpp  cnn.cpp  loader.cpp
│   │   ├── tb/       tb_seizure_accel.cpp   # reads vectors/*.bin, compares bit-exactly
│   │   └── run_hls.tcl
│   ├── vivado/   bd_pynqz2.tcl  build.tcl
│   └── build/                    # git-ignored outputs: IP, .bit, .hwh, reports
├── board/                        # deployed to the PYNQ-Z2; stdlib + NumPy + pynq only
│   ├── driver.py                 # SeizureAccel class
│   ├── verify.py                 # python -m board.verify
│   ├── benchmark.py              # python -m board.benchmark
│   ├── personalize_fc.py         # stretch: on-board FC retraining
│   ├── _golden/                  # copied from src/seizure/golden at deploy time; do not edit
│   └── notebooks/demo.ipynb
├── cpu_baseline/  cnn_int8.c  Makefile   # built on the board with gcc -O3 -mfpu=neon
├── vectors/                      # git-ignored except vectors/sample/
├── results/                      # git-ignored except *.csv and *.json summaries
├── reports/                      # generated Markdown and figures
└── tests/                        # mirrors src/; board tests marked @pytest.mark.board
```

## System architecture

Everything is trained, quantised and checked on the PC, and only finished artefacts go to the board. On the board the ARM cores move data and apply the alarm rule; the programmable logic does all the filtering and CNN arithmetic. The phase numbers in each box point to the part of this spec that builds it.

![System architecture: PC, processing system, programmable logic](docs/figures/system_architecture.png)

*System architecture · PC, processing system, programmable logic.*

Text version of the figure (headline: "The PC trains and builds; the board filters, scores and raises alarms". Solid arrows carry data, dashed is control. The hardware must match the accented golden model bit for bit):

- **Development PC.** Data + evaluation (CHB-MIT, Siena EDF; splits and alarms; chance test; Phases 1–2) → Training (FP32 CNN, then QAT; AdaBN, fine-tuning; PyTorch + Brevitas; Phases 4–6) → **Golden model**, accented (integer filter + CNN; source of truth, R8; blobs and vectors; Phases 3, 5) → HLS + Vivado (Vitis HLS IP; bit-exact C/RTL sim; bitstream + `.hwh`; Phases 7–8).
- **`make deploy` (scp):** the bitstream, `.hwh`, profile blobs and vectors go from the golden model and HLS + Vivado boxes to the board's driver.
- **Processing system: 2× ARM Cortex-A9, PYNQ.** Driver (Python; loads blobs, streams windows, reads score and status; Phase 9) → Alarm logic (threshold on z1 − z0; refractory period; same code as the host) → Demo + benchmarks (notebook, profile swap; C and NumPy baselines; Phases 10–11). The driver exchanges **DMA data** with the AXI DMA and drives the accelerator over **AXI-Lite: mode, threshold, status** (dashed, control).
- **Programmable logic: xc7z020, 100 MHz.** AXI DMA (simple mode, HP0; MM2S: data in; S2MM: results out) feeds **`seizure_accel`: one HLS IP, modes 0–5**, made of: Filter (3 sections, Q2.24, 40-bit state, rounds to int8 x8) → CNN engine (3 INT8 conv layers, 16 MACs per cycle, ping-pong buffers) → Pool + FC (global average pool, two logits, score = z1 − z0); and the Profile loader (mode 0: reads the blob, checks magic and CRC-32, writes the inactive bank of two, swaps banks only if every check passes), which supplies coefficients to the filter and weights to the CNN engine. Score, features or debug data go back through S2MM.

## Configuration

Every tunable number lives in `configs/default.yaml`, validated by a pydantic schema in `src/seizure/config.py`. Experiments override single keys, for example `--set model.variant=v0`. Results files store the full resolved config and its SHA-256. The defaults below are the spec; change them only with a logged decision.

```yaml
seed: 1234
paths:
  raw_chbmit: data/raw/chbmit
  raw_siena: data/raw/siena
  interim: data/interim
  processed: data/processed
  results: results
  vectors: vectors
data:
  dataset: chbmit
  fs: 256                         # Hz; Siena (512 Hz) is resampled to this
  channels: [FP1-F7, F7-T7, FP2-F8, F8-T8]   # bipolar names, matched case-insensitively
  cases: all                      # or an explicit list, e.g. [chb01, chb03]
  window_s: 2.0                   # 512 samples
  train_hop_s: 1.0                # overlap allowed inside training data only (R1)
  eval_hop_s: 2.0                 # non-overlapping at test time and on the board
labels:
  sph_min: 5                      # seizure prediction horizon
  sop_min: 25                     # occurrence period: preictal = [onset-30 min, onset-5 min)
  leading_gap_min: 30             # a seizure < 30 min after the previous one is not leading
  interictal_margin_h: 4          # interictal windows are >= 4 h from any seizure
  min_leading_seizures: 3         # patient inclusion
  min_interictal_h: 3             # patient inclusion
  max_seizures_per_day: 10        # patient exclusion
splits:
  scheme: loso                    # leave-one-leading-seizure-out, per patient
  val_tail_fraction: 0.25         # last 25% (by time) of each training fold
  same_subject_groups: [[chb01, chb21]]
filter:
  notch_hz: 60
  notch_q: 30
  bandpass_hz: [0.5, 40.0]
  bandpass_order: 2               # scipy butter N=2 -> 4th-order bandpass = 2 biquads
  coef_frac_bits: 24              # Q2.24 coefficients, stored as int32
  state_frac_bits: 16             # state = int16 sample scale x 2^16
  state_bits: 40                  # hardware state width, saturating
  settle_s: 30                    # outputs ignored for 30 s after a filter reset
model:
  variant: v1                     # v0 = blueprint, v1 = dilated conv3, v2 = long conv1
  padding: same
  layers:                         # v1; v0 and v2 live in configs/experiments/
    - {out: 16, k: 7, stride: 2, dilation: 1, pool: 2}
    - {out: 32, k: 5, stride: 2, dilation: 1, pool: 2}
    - {out: 32, k: 5, stride: 1, dilation: 4, pool: 1}
  head: logit_difference          # score = z1 - z0
quant:
  weight_bits: 8
  act_bits: 8                     # unsigned after ReLU
  bias_bits: 32
  scales: power_of_two
  granularity: per_tensor
  rounding: half_up               # add 2^(s-1), then arithmetic shift right by s
  input_shift: auto               # per patient: smallest shift whose 99.9th percentile |x| fits int8
train:
  optimizer: adamw
  lr: 1.0e-3
  weight_decay: 1.0e-4
  batch_size: 256
  epochs_fp32: 60
  early_stop_patience: 10         # on validation-tail AUC
  class_balance: weighted_sampler
  augment: {amplitude_scale: [0.8, 1.2], time_shift_samples: 64}
  epochs_qat: 15
  lr_qat: 2.0e-4
alarms:
  smooth_windows: 30              # 60 s moving mean of scores at a 2 s hop
  threshold_mode: target_fpr      # chosen on validation interictal data only (R2)
  target_fpr_per_h: 0.15
  refractory: sph_plus_sop        # no new alarm for 30 min after an alarm
evaluation:
  chance_test: snyder
  alpha: 0.05
  surrogates: 0                   # set > 0 to add a seizure-time surrogate test
personalize:
  base_model: cross_patient       # pretrained without the target patient
  adabn: true
  finetune_layers: [fc]           # alternatives: [fc, conv3_affine], [conv3, fc]
  min_seizures_for_finetune: 1
hw:
  board: pynq-z2
  part: xc7z020clg400-1
  clock_mhz: 100
  mac_parallel: 16                # output channels computed in parallel
  max_channels: 8
  window_samples: 512
board:
  host: pynq                      # hostname or IP address
  user: xilinx
  deploy_dir: /home/xilinx/seizure
```

## Numeric contract

This section defines the exact integer arithmetic that the golden model, the HLS code and the board all implement. Any two of them MUST produce identical integers for identical inputs (R8). Everything here is implemented once, in `src/seizure/golden/fixed.py`, and reused.

**N1 — Rounding and saturation helpers.**

- `rshift_round(v, s)`: for `s > 0` return `(v + (1 << (s - 1))) >> s`, an arithmetic shift that rounds half up; for `s == 0` return `v`. Negative `s` is illegal.
- `sat(v, bits, signed)`: clamp to `[-2^(bits-1), 2^(bits-1) - 1]` if signed, else `[0, 2^bits - 1]`.

Python's `>>` on negative integers is already arithmetic. HLS uses `ap_int<>` types, whose `>>` is arithmetic for signed values.

**N2 — Input samples.** Raw EDF digital values as int16, read with `pyedflib.EdfReader.readSignal(i, digital=True)`. Record each file's microvolts-per-count from the EDF header. If a file's scale differs from its case's most common scale by more than 1%, rescale it to that scale, then round and saturate to int16, and log it. Siena data is resampled 512 → 256 Hz with `scipy.signal.resample_poly(x, 1, 2)` on floats, then rounded and saturated to int16.

**N3 — Filter.** Three biquads in this order: 60 Hz notch (Q = 30), then the two sections of `scipy.signal.butter(2, [0.5, 40], 'bandpass', fs=256, output='sos')` in SciPy's order. Coefficient quantisation is `c_int = floor(c × 2^24 + 0.5)`, asserted to fit 26-bit signed (Q2.24), stored as int32. Per channel, per section, with state registers `s1, s2` and input `x` in the state domain:

$$
\begin{aligned}
x_s &= x_{16} \cdot 2^{16} \\
y &= R(b_0 x) + s_1 \\
s_1 &\leftarrow R(b_1 x - a_1 y) + s_2 \\
s_2 &\leftarrow R(b_2 x - a_2 y) \\
R(p) &= (p + 2^{23}) \gg 24
\end{aligned}
$$

Each section's `y` feeds the next section's `x`. After every update, `y`, `s1` and `s2` saturate to 40-bit signed. Products and sums MUST be at least 72 bits wide in HLS. The golden model uses int64 and asserts that every state stays below 2^38 in magnitude, so int64 products cannot overflow. A filter reset zeroes every state. In tests on synthetic EEG-like data this format gave about 84 dB SNR against float64.

**N4 — CNN input.** Two steps, so the filtered int16 signal can be cached and checked on its own: `y16 = sat(rshift_round(y_final, 16), 16, signed=True)`, then `x8 = sat(rshift_round(y16, input_shift), 8, signed=True)`. `input_shift` is a per-patient integer in [0, 15], stored in the profile. `FILTER_ONLY` mode outputs `y16`, and `BYPASS_FILTER` mode takes `y16` as its input.

**N5 — Convolution, requantisation, pooling.** For each layer, activations `a` are int8 for layer 1 and uint8 after that. Weights are int8 in [-127, 127]; biases are int32.

$$
\mathrm{acc}[o,t] = b[o] + \sum_{c}\sum_{k} w[o,c,k]\; a[c,\; t\cdot\mathrm{stride} + k\cdot\mathrm{dil} - \mathrm{pad}]
$$

Out-of-range input indices read as 0, and `pad = dil × (k - 1) / 2`. Then `q = sat(rshift_round(acc, s_l), 8, signed=False)`, which is requantisation and ReLU in one step, with `s_l` in [0, 31] per layer. Max-pooling of size `p` takes the maximum of each non-overlapping group of `p` values and drops any remainder.

**N6 — Head.** Global average pooling: `g[c] = rshift_round(sum_t a3[c,t], 5)` for a length of 32, saturated to uint8. FC: `z[j] = b_fc[j] + sum_c W[j,c] × g[c]` as int32. Output: `score = sat(z[1] - z[0], 32, signed=True)`. The decision `alarm_window = score > alert_thresh` is made on the PS (Phase 2 smoothing applies on top).

**N7 — Overflow guarantees.** The golden model asserts that every accumulator fits int32. For v1 the worst case is 160 products of 127 × 255 plus the bias, about 5.2 million, far inside int32.

**N8 — BatchNorm folding** happens in floating point before QAT. For each output channel, `w' = γ w / √(σ² + ε)` and `b' = β + γ (b - μ) / √(σ² + ε)`. The QAT model has no BatchNorm layers.

**N9 — Network variants** for 4 channels, 512 samples and "same" padding. Computed from the formulas above; cycles assume 16 MACs per clock:

| Variant | Layers (out, k, stride, dilation, pool) | Parameters | Weight bytes | MACs | Receptive field | Cycles at 16 MACs |
|---|---|---|---|---|---|---|
| v0 (blueprint) | (16,7,2,1,2) (32,5,2,1,2) (32,3,1,1,1) | 6,226 | 6,144 | 376,896 | 65 samples (254 ms) | 23,616 (236 µs) |
| v1 (default) | (16,7,2,1,2) (32,5,2,1,2) (32,5,1,4,1) | 8,274 | 8,192 | 442,432 | 289 samples (1.13 s) | 27,712 (277 µs) |
| v2 | (16,31,2,1,2) (32,5,2,1,2) (32,3,1,1,1) | 7,762 | 7,680 | 770,112 | 89 samples (348 ms) | 48,192 (482 µs) |

v1 tensor shapes are 4×512 → conv1 16×256 → pool 16×128 → conv2 32×64 → pool 32×32 → conv3 32×32 → GAP 32 → FC 2. Every variant ends with a length of 32, so the average is a 5-bit shift. With 8 channels, v1 has 8,722 parameters.

**N10 — Bit-exact** means identical integers for the filtered window `x8`, every layer output in debug mode, `g`, `z` and `score`.

## Hardware interface contract

The accelerator is one HLS IP, `seizure_accel`, with one AXI4-Stream input, one AXI4-Stream output and an AXI4-Lite control port. Each call (`ap_start` → `ap_done`) performs one transaction in one mode. The PS drives it through an AXI DMA in simple mode: MM2S feeds the input stream and S2MM collects the output stream.

**H1 — Control arguments.** These are HLS scalar arguments on `s_axilite`. Vitis HLS assigns their offsets, so the PYNQ driver MUST read offsets from `ip.register_map` and never hard-code them.

| Argument | Dir | Type | Meaning |
|---|---|---|---|
| `mode` | in | uint3 | Transaction type (H2) |
| `flags` | in | uint8 | bit0 `RESET_FILTER`: zero all filter state first. bit1 `BYPASS_FILTER`: input words are already-filtered int16 samples, so the filter is skipped |
| `n_channels` | in | uint4 | 2, 4, 6 or 8; must equal the active profile's value |
| `alert_thresh` | in | int32 | Sets the `alert` status bit when `score > alert_thresh` |
| `status` | out | uint32 | bit0 profile loaded; bit1 last call failed; bit2 alert; bit3 filter settled (at least `settle_s` of samples since reset); bits 8–15 error code (H6) |
| `score` | out | int32 | `z1 - z0` of the last window |
| `cycles_compute` | out | uint32 | Clock cycles from first CNN MAC to score |
| `cycles_total` | out | uint32 | Clock cycles from first input word to last output word |
| `profile_id` | out | uint32 | ID of the active profile |
| `hw_version` | out | uint32 | `0x0001_0000` for this spec; bumped with any contract change |

**H2 — Modes.**

| mode | Name | Input stream | Output stream |
|---|---|---|---|
| 0 | `LOAD_PROFILE` | One profile blob (H4) | 1 word: `status` |
| 1 | `INFER` | One window of samples (H3) | 2 words: `score`, `cycles_compute` |
| 2 | `FEATURES` | One window | 10 words: `g[0..31]` as uint8 packed 4 per word, then `score`, `cycles_compute` |
| 3 | `DEBUG_TAP` | One window | `x8` window, int8 packed 4 per word (time-major, channel-minor), then `score` |
| 4 | `DEBUG_LAYERS` | One window | conv1-pool, conv2-pool and conv3 outputs and `g`, uint8 packed 4 per word, in that order (2,048 + 1,024 + 1,024 + 32 bytes for v1), then `score` |
| 5 | `FILTER_ONLY` | One window | Filtered samples as `sat16(rshift_round(y, 16))`, int16 packed 2 per word |

The last output word carries `TLAST`. Filter state persists across `INFER`, `FEATURES`, `DEBUG_*` and `FILTER_ONLY` calls unless `RESET_FILTER` is set, so consecutive windows filter as one continuous signal.

**H3 — Sample stream.** Samples are ordered time-major, channel-minor: for t in 0…511, for c in 0…n_channels-1, one int16. They are packed two per 32-bit word, little-endian, with the first sample in bits 15:0. A 4-channel window is therefore 1,024 words. `TLAST` MUST be on the last word; an early or missing `TLAST` is error 9.

**H4 — Profile blob v1.** Little-endian 32-bit words, built by `golden/blob.py` and parsed by both the HLS loader and `blob.unpack`:

| Words | Field | Encoding |
|---|---|---|
| 0 | magic | `0x31505A53` (bytes "SZP1") |
| 1 | version | 1 |
| 2 | total_words | Including header and CRC |
| 3 | profile_id | uint32, for example patient number × 1000 + fold |
| 4 | n_channels | 2, 4, 6 or 8 |
| 5 | arch_id | Must equal the `ARCH_ID` compiled into the IP (v0 = 0, v1 = 1, v2 = 2) |
| 6 | input_shift | 0–15 (N4) |
| 7 | layer shifts | `s1 \| s2 << 8 \| s3 << 16`, each 0–31 (N5) |
| 8 | default_alert_thresh | int32, a suggestion for the driver |
| 9–23 | filter | 3 sections × (b0, b1, b2, a1, a2) as int32 Q2.24 (N3) |
| … | conv1 weights, then conv1 biases | int8 `[out][in][k]` packed 4 per word and zero-padded to a word; then int32 biases |
| … | conv2, then conv3 | Same layout |
| … | fc weights, then fc biases | int8 `[2][32]`, then 2 int32 |
| last | crc32 | `zlib.crc32` of all preceding bytes |

For v1 with 4 channels the blob is 2,155 words (8,620 bytes). The loader writes into the inactive weight bank. It checks magic, version, length, arch_id, n_channels and CRC, and only then flips the active bank. A bad blob therefore never disturbs the running profile.

**H5 — Memory map in the PL.** There are two weight banks, each holding one complete profile, plus two activation ping-pong buffers of 4,096 bytes and per-channel filter state of 3 sections × 2 × 40 bits. All of it is BRAM or registers; nothing touches DDR except through the DMA.

**H6 — Error codes in `status[15:8]`:** 0 OK, 1 bad magic, 2 bad version, 3 bad length, 4 arch mismatch, 5 channel mismatch, 6 CRC failure, 7 no profile loaded, 8 bad mode, 9 stream length error.

**H7 — Block design.** Zynq PS7 with the PYNQ-Z2 preset and `FCLK_CLK0` at 100 MHz. M_AXI_GP0 reaches the DMA and accelerator control through an AXI interconnect. One AXI DMA in simple mode, with 32-bit MM2S and S2MM streams and a 23-bit buffer length register, connects to S_AXI_HP0 through a SmartConnect. One processor system reset. The DMA's two interrupts and the accelerator's `interrupt` go through a Concat to `IRQ_F2P`. The overlay files are `seizure_accel.bit` and `seizure_accel.hwh` with the same base name.

# Part B. Build phases

## Phase 0: Repository bootstrap

**Goal.** An empty but working repository: environment, config loader, shared fixed-point helpers, test runner and continuous integration.

**Tasks.**

1. Create the full directory tree from "Repository layout", with `__init__.py` files and `.gitignore` entries for `data/`, `vectors/` (except `vectors/sample/`), `results/` (except summaries) and `hw/build/`.
2. Write `pyproject.toml` for Python 3.11 with the host packages from "Toolchain", then run `uv lock`.
3. Write `src/seizure/config.py`:
   - pydantic models mirroring every section of `default.yaml`, with `extra="forbid"` so unknown keys fail
   - `load_config(path: str, overrides: list[str] = []) -> Config`, where overrides look like `"model.variant=v0"`
   - `config_hash(cfg) -> str`, the SHA-256 of the canonical JSON
4. Write `configs/default.yaml` exactly as specified, plus `configs/experiments/model_v0.yaml`, `model_v2.yaml`, `ch8.yaml` (channels FP1-F7, F7-T7, T7-P7, P7-O1, FP2-F8, F8-T8, T8-P8, P8-O2) and `sop15.yaml`.
5. Write `src/seizure/golden/fixed.py` with `rshift_round`, `sat`, `pack_int8_words`, `unpack_int8_words`, `pack_int16_words` and `unpack_int16_words`. Each works on scalars and NumPy int64 arrays.
6. Write `src/seizure/cli.py` with argparse sub-commands (empty stubs for now): `download`, `build-data`, `baseline`, `filter-golden`, `train`, `quant`, `vectors`, `personalize`, `report`, `external-test`.
7. Write the `Makefile` targets from "Toolchain", with stubs where later phases fill in.
8. Write `tests/test_config.py` and `tests/test_fixed.py`. Cover `rshift_round` on negative values, its half-up behaviour (`rshift_round(-3, 1) == -1`, `rshift_round(3, 1) == 2`), saturation edges, and pack/unpack round trips.
9. Add a GitHub Actions workflow running `uv sync` and `make test` on Ubuntu, excluding `board` and `vivado` markers.
10. Create `docs/progress.md`, `docs/decisions.md` (first entry: PYNQ image version, to be filled by the user) and a README skeleton containing the "research demonstrator, not a medical device" statement (R15).

**Acceptance.** `make setup && make test` passes on a clean clone; CI is green; `load_config('configs/default.yaml')` round-trips; unknown keys raise.

## Phase 1: CHB-MIT data pipeline

**Goal.** For every case, a verified timeline, raw int16 channel caches, labelled window tables and leakage-free folds. Also a report saying which patients are usable and why.

**Task 1.1 — Download** (`data/download.py`, `make data`)

- Mirror `https://physionet.org/files/chbmit/1.0.0/` into `data/raw/chbmit/`.
- Resume partial downloads and verify every file against the project's `SHA256SUMS.txt`.
- Re-running must be a no-op when files are complete. A `--cases chb01,chb02` flag allows partial downloads for development.

**Task 1.2 — Summary parser** (`data/chbmit_summary.py`)

- `parse_summary(path) -> CaseSummary` with a list of `FileEntry(name, start_hms, end_hms, seizures=[(onset_s, offset_s)])` and channel-list blocks.
- Handle both "Seizure Start Time:" and "Seizure 1 Start Time:" styles, "Channels changed:" blocks, and missing start/end times. Hours may exceed 23 in some files.
- Unit-test it on fixture snippets in `tests/fixtures/` covering each format.

**Task 1.3 — EDF reading** (`data/edf_io.py`)

- `read_channels(path, names) -> (int16 array [n_ch, n_samples], uv_per_count [n_ch], start_datetime)`. Use pyedflib with `digital=True` (N2).
- Match names case-insensitively after stripping. Ignore channels named "-". If a name repeats, take the first match. If any configured channel is missing, raise `MissingChannels`; the caller excludes that file and logs it.
- Assert `fs == 256` for every channel.

**Task 1.4 — Timeline** (`data/timeline.py`)

- Build `Timeline(case, segments, seizures, gaps)` in absolute seconds from the first file's start.
- File start comes from the EDF header and is cross-checked against the summary. A difference above 2 s is logged, and the EDF header wins. Day rollover is handled by making starts strictly increasing.
- Seizure times become absolute. Gaps are the spans between segments.
- Save to `data/interim/chbNN/timeline.json`, and save raw caches as `data/interim/chbNN/raw/<file>.npy` (int16, channels × samples) for files with all channels.

**Task 1.5 — Labels** (`data/labels.py`), all times in seconds

- Leading seizure: its onset is at least `leading_gap_min` after the previous seizure's offset, and the first seizure is always leading.
- Scorable: at least 80% of `[onset - sph - sop, onset - sph]` is covered by recorded segments with all channels.
- Preictal window: the whole window lies inside `[onset - sph - sop, onset - sph]` of a scorable leading seizure and inside one segment.
- Interictal window: the whole window lies inside one segment and at least `interictal_margin_h` from every seizure's `[onset, offset]`, leading or not.
- Excluded: everything else, including ictal, postictal, gaps and the preictal spans of non-leading seizures.
- Patient inclusion: at least `min_leading_seizures` scorable leading seizures, at least `min_interictal_h` interictal hours, and at most `max_seizures_per_day` (all seizures ÷ recorded days).

**Task 1.6 — Window tables** (`data/windows.py`), saved to `data/processed/chbNN/windows.npz`

- `train_windows`: every labelled window at `train_hop_s`, with fields `seg_idx, start_sample, t_start, t_end, label (0/1), seizure_id, block_id`.
- `eval_stream`: every window at `eval_hop_s`, labelled or not, in time order, with `label (0/1/-1)` and `segment_break` flags. It is what alarms are evaluated on.

**Task 1.7 — Folds** (`data/splits.py`), saved to `data/processed/chbNN/folds.json`

- Sort the N scorable leading seizures by time. Cut the timeline into N contiguous blocks at the midpoints between consecutive leading seizures; block i contains seizure i.
- LOSO fold i: test = block i, all of it, as an evaluation stream. Validation = the block whose leading seizure is latest among the others. Train = the remaining blocks' labelled windows.
- Drop training and validation windows within `splits.boundary_buffer_min` (add this key, default 10) of a test-block edge.
- Chronological fold: train on blocks 1…N-2, validate on block N-1, test on block N. This is the deployment-realistic check.
- Cross-patient folds (Phase 6) leave out one patient at a time and keep `same_subject_groups` together (R6).

**Task 1.8 — Report.** `reports/phase1_data.md` with one row per case: files, recorded hours, files dropped for missing channels, seizures, leading, scorable, interictal hours, included (yes/no) and the reason.

**Tests (required).**

- Synthetic-timeline tests for leading-seizure logic, rollover, gaps and every labelling rule.
- A property test that, for every fold of every included case, no sample index appears in both training/validation windows and the test block.
- A test that chb01 and chb21 never split in cross-patient folds.

**Acceptance.** `make data` completes on all 24 cases. The Phase 1 report exists. Expect roughly a dozen included cases; Truong et al. kept 13 with similar rules. All tests pass.

## Phase 2: Evaluation harness and baseline

**Goal.** A trusted, tested evaluator that turns per-window scores into alarms and event-level metrics with a chance comparison, proven on a simple baseline before any neural network exists. This phase comes before the CNN on purpose.

**Task 2.1 — Alarm logic** (`eval/alarms.py`)

- `smooth(scores, segment_break, n) -> np.ndarray`: causal moving mean over the last `n` windows that restarts at every segment break. It averages whatever windows are available since the break.
- `raise_alarms(t_end, smoothed, thr, refractory_s) -> np.ndarray[alarm_times]`: an alarm fires at a window's end time when `smoothed > thr` and at least `refractory_s` has passed since the previous alarm. `refractory_s = (sph + sop) × 60`.
- `choose_threshold(val_stream_scores, val_labels, cfg) -> float`: search candidate thresholds (every 0.5th percentile of the smoothed validation scores). Pick the lowest whose validation false alarms per interictal hour are at most `target_fpr_per_h`. If validation has under 1 interictal hour, use training-fold interictal scores and log it.

**Task 2.2 — Event scoring** (`eval/events.py`)

- An alarm at `t_a` is correct for a seizure if its onset lies in `[t_a + sph, t_a + sph + sop]`. A leading, scorable seizure is predicted if any alarm is correct for it.
- A false alarm is an alarm raised during interictal time whose window contains no seizure onset of any kind.
- FPR/h = false alarms ÷ interictal hours in the test stream. Time in warning ρ = the union of `[t_a, t_a + sph + sop]` over all alarms ÷ total test time.
- Return `EventResult(n_seizures, n_predicted, false_alarms, interictal_h, test_h, tiw, alarm_times)`.

**Task 2.3 — Chance comparison** (`eval/chance.py`), following Snyder et al. 2008

- τw = sph + sop and τw0 = sph, in hours. λ = -ln(1 - ρ) / τw.
- `chance_sensitivity = 1 - exp(-λ · τw + (1 - exp(-λ · τw0)))`.
- `p = scipy.stats.binom.sf(n_predicted - 1, n_seizures, chance_sensitivity)`, one-sided for better than chance. IoC = sensitivity - chance_sensitivity.
- Required test: reproduce the paper's worked example. τw0 = 1/60 h, τw = 1.5 h, ρ = 0.265, N = 5, n = 3 must give λ ≈ 0.205 per hour, chance sensitivity ≈ 26.3% and p ≈ 0.118.
- If `evaluation.surrogates > 0`, also run a seizure-time surrogate test: shuffle onsets within the test streams and recompute sensitivity at the same alarms.

**Task 2.4 — Aggregation and reports** (`eval/metrics.py`, `eval/report.py`)

- Per patient, pool all LOSO test blocks; they are disjoint by construction. Compute sensitivity, FPR/h, TiW, chance sensitivity, IoC and p.
- Across patients, report the number above chance at α = 0.05, plus median sensitivity, FPR/h and TiW. Window AUC goes in a secondary column.
- Repeat for the chronological fold.
- Every results JSON records config hash, git commit, seed and per-fold thresholds (R12).

**Task 2.5 — Baseline model** (`features/bandpower.py`, `train/baseline.py`)

- Per window and channel, compute log band power from Welch's method on the mean-removed raw window, in bands 0.5–4, 4–8, 8–13, 13–30 and 30–40 Hz. That gives 20 features for 4 channels.
- Classify with logistic regression (`class_weight="balanced"`), standardised with training-fold statistics only (R3). The score is `decision_function`.
- Run every included patient through LOSO and chronological folds with the full alarm pipeline.

**Task 2.6 — Harness calibration check.** Replace the scores with random noise and run the whole pipeline on every patient and fold 200 times. The fraction of patients called significant at α = 0.05 MUST be at most about 5%, give or take sampling error. Record the result in the report; it proves the harness cannot manufacture significance.

**Deliverable.** `reports/phase2_baseline.md` with the per-patient table, the cross-patient summary, the chronological results and the random-score check.

**Acceptance.** Unit tests for alarms, events and chance pass, including the Snyder example. The random-score check passes. The baseline report is generated by `make baseline`. The baseline's numbers are whatever they are; they are the bar the CNN must beat.

## Phase 3: Fixed-point filter golden model

**Goal.** A bit-exact integer model of the hardware filter (N3, N4), proven against a slow reference and against floating point. It produces the filtered int16 cache that all CNN training uses (R9).

**Task 3.1 — Coefficients** (`golden/filter_coeffs.py`)

- `design_sos(cfg) -> np.ndarray[3, 6]` as a float64 SOS array in the N3 order, for 60 Hz and, with `notch_hz=50`, for 50 Hz.
- `quantize_sos(sos, frac=24) -> np.ndarray[3, 5] int32` holding `(b0, b1, b2, a1, a2)`, with the N3 rounding and a 26-bit range assertion.
- Save the quantised coefficients to `data/interim/filter_coeffs_60hz.json` and `_50hz.json`.

**Task 3.2 — Filter implementations** (`golden/filter_fixed.py`)

- `filter_ref(x16: list[int], coeffs, state) -> (y: list[int], state)`: pure Python integers, one sample at a time, with every N3 saturation spelled out. This is the obviously-correct reference.
- `filter_fast(x16: np.ndarray[int16, (n_ch, n)], coeffs, state: np.ndarray[int64, (n_ch, 3, 2)]) -> (y: np.ndarray[int64], state)`: a numba `@njit` loop over samples, with a pure-NumPy fallback when numba is absent. It asserts state magnitudes stay below 2^38.
- `to_y16(y)` and `to_x8(y16, input_shift)` exactly as N4.

**Task 3.3 — Tests.**

- `filter_fast == filter_ref` exactly on 50,000 samples of: random int16, full-scale steps, impulses, DC at ±32767 and a 60 Hz sine at full scale.
- Against `scipy.signal.sosfilt` in float64, on 10 minutes of synthetic EEG-like signal (1/f noise, a 10 Hz rhythm, slow drift and strong 60 Hz hum): SNR at least 80 dB after the first 30 s. The spec's own computation gave about 84 dB.
- Filtering a signal in chunks of 512 samples with state carried over gives the same output as one long call. This is what the hardware does.

**Task 3.4 — Filtered cache.**

- For every included case and every segment, reset the filter at the segment start, filter the whole segment, and store `y16` as `data/interim/chbNN/filt/<file>.npy` (int16, memory-mapped).
- Add a `settled` flag to every window in both window tables. It is false when the window starts less than `settle_s` after its segment's start. Training and evaluation skip unsettled windows, and the board does the same after a reset.

**Task 3.5 — Input shift.** For each fold, choose `input_shift` on training windows only (R2). It is the smallest s in [0, 15] for which the 99.9th percentile of |y16| ÷ 2^s is at most 127. Store it in the fold's results.

**Deliverable.** `reports/phase3_filter.md` with:

- the coefficient table and pole radii
- float vs fixed frequency responses from 0.1 to 128 Hz, with the largest passband difference
- the SNR test result
- per-patient |y16| percentiles, the chosen shifts, and the share of samples saturating at int8

**Acceptance.** All Phase 3 tests pass; the cache exists for every included case; the report is generated by `make filter-golden`.

## Phase 4: Floating-point CNN training

**Goal.** Per-patient FP32 networks trained on exactly what the hardware will see, scored with the Phase 2 harness, and a variant chosen using validation data only.

**Task 4.1 — Dataset** (`train/dataset.py`)

- `WindowDataset(case, fold, split, cfg, augment=False)` reads `y16` memory maps, applies the fold's `input_shift`, and returns `(x8 as float32 tensor [n_ch, 512], label)`. The values stay integers in [-128, 127]; do not rescale them, because the QAT input quantiser later uses scale 1.
- Training-only augmentation: multiply `y16` by a factor drawn from `amplitude_scale` before the shift and saturation, and jitter window starts by up to `time_shift_samples` while staying inside the label's allowed span.
- Skip unsettled windows and label -1 windows.

**Task 4.2 — Model** (`models/cnn.py`)

- `SeizureNet1D(variant: str, n_ch: int)`. Each block is `Conv1d(bias=True, padding=dil*(k-1)//2)` → `BatchNorm1d` → `ReLU` → `MaxPool1d(pool)` when pool > 1. Then a global average pool over time and `Linear(32, 2)`.
- `forward` returns logits [B, 2]; `score(x) = z1 - z0`.
- Unit-test that every intermediate shape matches N9 for v0, v1 and v2 with 4 and 8 channels, and that the parameter counts match N9 exactly.

**Task 4.3 — Training loop** (`train/train_fp32.py`), per included patient × fold × variant

- AdamW with the config's lr and weight decay, batch 256, cross-entropy loss, and a `WeightedRandomSampler` balancing the classes.
- Up to `epochs_fp32` epochs, with early stopping on validation-block window AUC (patience 10), keeping the best checkpoint.
- Then score the validation stream and set the threshold with `choose_threshold` (Phase 2). Score the test-block stream and run alarms and event scoring.
- Save `results/fp32/<variant>/<case>/fold_<i>/{model.pt, metrics.json, scores.npz}`.
- Determinism: seed Python, NumPy and torch from `seed`, and use `torch.use_deterministic_algorithms(True)` on CPU.

**Task 4.4 — Variant selection.**

- Train v0, v1 and v2 with 4 channels, and v1 with 8 channels (`configs/experiments/ch8.yaml`).
- Choose the variant by mean validation window AUC across patients and folds, never by test results (R2). Write the choice and its numbers into `docs/decisions.md` before generating the test-result tables.
- Report test results for every variant for transparency, with the pre-registered choice marked.

**Task 4.5 — Report.** `reports/phase4_fp32.md` with:

- a per-patient event-metric table for the chosen variant next to the Phase 2 baseline
- the variant ablation table
- training-curve figures for three representative patients

**Tests.** Shape and parameter-count tests. An over-fit test: on 64 windows, loss drops below 0.05 within 300 steps. A determinism test: re-running one fold on CPU reproduces its scores bit for bit.

**Acceptance.** `make train` runs every fold; the report exists; the decision entry precedes the test tables in git history. No minimum accuracy is required: the numbers are reported as they are.

## Phase 5: Quantisation, export and golden vectors

**Goal.** INT8 models with power-of-two scales, exported as profile blobs. A fast integer golden model that defines the hardware's output, and test vectors the HLS testbench and the board both replay.

**Principle.** The integer golden model, not Brevitas, is the final arbiter of INT8 behaviour. QAT only trains the weights; every INT8 metric in every report comes from `golden/cnn_int.py`.

**Task 5.1 — BatchNorm folding** (`models/fold_bn.py`). `fold(model) -> FoldedSeizureNet` with plain biased convolutions (N8). Test: outputs match the unfolded model in eval mode within 1e-5.

**Task 5.2 — QAT model** (`models/qcnn.py`), built with Brevitas from the folded network

- Input: a `QuantTensor` with scale 1, zero-point 0, 8-bit signed. The data are already integer `x8` values.
- Convolutions: `QuantConv1d` with `Int8WeightPerTensorFixedPoint` weights and `Int32Bias` biases.
- Activations: `QuantReLU` with `Uint8ActPerTensorFixedPoint`, then `QuantMaxPool1d`.
- Head: global average pooling followed by `QuantLinear` with `Int8WeightPerTensorFixedPoint` and `Int32Bias`.
- Restrict weights to [-127, 127], for example with a narrow-range option or a clamp before export. Log in `docs/decisions.md` exactly how each Brevitas setting was achieved, since APIs shift between versions.
- Test that every scale the model reports is an exact power of two.

**Task 5.3 — QAT training** (`train/train_qat.py`). Start from the folded FP32 weights. Train `epochs_qat` epochs at `lr_qat` with the same sampler, validation and early stopping as Phase 4.

**Task 5.4 — Export** (`models/export.py`)

- Weights: `round(w / S_w)`, asserted to lie in [-127, 127]. Biases: `round(b / (S_w · S_in))` as int32.
- Layer shifts: `s_l = log2(S_out / (S_w · S_in))`, asserted to be an integer in [0, 31]. If an export fails this, retrain with the constraint and log it.
- The FC input scale equals the conv3 activation scale, since rounded averaging keeps the scale.
- Assemble `Profile(profile_id, n_channels, arch_id, input_shift, shifts, default_alert_thresh, filter_coeffs, weights, biases)` and write it with `blob.pack()` to `results/profiles/<case>_fold<i>.bin`.

**Task 5.5 — Integer golden model** (`golden/cnn_int.py`, NumPy only)

- `infer(profile, x8: np.ndarray[int8, (n_ch, 512)]) -> dict(conv1, conv2, conv3, g, z, score)` implements N5–N7 exactly, using int64 internally with asserted int32 ranges.
- `infer_batch(profile, x8_batch)` is vectorised with an im2col-style gather, so whole test streams score in seconds.
- `infer_ref` uses plain nested loops for tests.
- `blob.py`: `pack(profile) -> bytes` and `unpack(bytes) -> profile`, which validates magic, version, length and CRC with the H6 error codes, plus `validate(profile)`.
- Tests: `infer_batch == infer_ref` on 500 random windows across 3 profiles; `unpack(pack(p)) == p`; a corrupted byte yields error 6.

**Task 5.6 — INT8 evaluation.** Score every test stream with the golden model. Choose thresholds on validation using the golden integer scores. Report FP32 vs INT8 (golden) vs INT4 (a QAT run with 4-bit weights and activations, simulated in software only). Also report how often Brevitas and the golden model agree on the window decision; aim for at least 99%.

**Task 5.7 — Test vectors** (`make vectors` → `vectors/<set>/`)

- Sets: three patients' profiles with 100 consecutive test windows each, plus edge sets: all-zero input, full-scale square waves, random int16 noise, single impulses, and a filter reset in mid-sequence.
- Files per set:
  - `profile.bin`
  - `input.bin`: the H3 stream for all windows back to back
  - `flags.bin`: one uint32 of flags per window
  - `expected_y16.bin` and `expected_x8.bin`, packed as in H2
  - `expected_layers.bin`
  - `expected_score.bin` (int32 per window)
  - `meta.json`: counts, channel count, arch_id and a SHA-256 for every file
- Commit a small set under `vectors/sample/` (1 profile, 4 windows) so CI and the HLS testbench run without the dataset.

**Deliverable.** `reports/phase5_quant.md` with per-patient FP32/INT8/INT4 event metrics, every exported shift, the share of weights at ±127, and the Brevitas–golden agreement rate.

**Acceptance.** All tests pass; every included fold has a valid profile; the vectors regenerate deterministically (same SHA-256 on re-run).

## Phase 6: Personalisation pipeline

**Goal.** Show how performance changes as a new patient's model is adapted with more of their own data, using only data that comes before the test period in time. The output is a family of profile blobs per patient, each swappable at runtime.

**Config additions** under `personalize:`: `calib_minutes: 60`, `adabn_minutes: 15`, `ft_after_seizures: [1, 2]`, `ft_epochs: 20`, `ft_lr: 5.0e-4`.

**Protocol per target patient P.** Everything is chronological, and the test blocks are always those after the data used to adapt.

| Stage | Uses from P | What changes | Profile name |
|---|---|---|---|
| Base | Nothing | Cross-patient model trained on all other included patients (R6 groups kept together) | `base` |
| A: calibration | The first `calib_minutes` of settled recording, unlabelled | `input_shift`; AdaBN over the first `adabn_minutes` (re-estimate BatchNorm statistics in the FP32 base, re-fold, post-training quantise with power-of-two scales); alarm threshold from the calibration period's score distribution | `calibA` |
| B1, B2: fine-tune | Labelled data up to and including the block of P's 1st (B1) or 2nd (B2) leading seizure | `finetune_layers` retrained in FP32 at `ft_lr` for `ft_epochs`, then a short QAT pass and export; threshold re-chosen on the latest labelled block | `ftB1`, `ftB2` |
| Reference | All earlier blocks, as in Phase 5 | Fully patient-specific model | `ps` |

All stages are scored on the same test blocks: those after P's 2nd leading seizure. This needs at least 3 scorable leading seizures, which the inclusion rule already ensures.

**Tasks.**

1. `personalize/adabn.py`: `adabn(model_fp32, windows) -> model_fp32` resets and re-estimates BatchNorm running statistics in train mode with no gradient. Also `ptq_export(model, calib_windows) -> Profile` picks power-of-two activation scales from max absolute values on the calibration windows.
2. `personalize/threshold.py`: `threshold_from_calibration(scores, target_fpr_per_h, refractory_s)` simulates alarms on the calibration stream and picks the lowest threshold meeting the target. If the calibration period is too short to observe that rate, use the score quantile matching the target and log it.
3. `personalize/finetune.py`: freezes everything except `finetune_layers` and fine-tunes with class-balanced sampling. Early stopping uses the most recent labelled block, and the function returns a QAT-exported profile.
4. `cli personalize` writes `results/personalize/<case>/<stage>/{profile.bin, metrics.json}`.
5. Stretch (G7): on-board final-layer training. `board/personalize_fc.py` takes `g` feature vectors collected with the FPGA's `FEATURES` mode plus labels. It fits a 2-class logistic regression in NumPy with L2 and class weights, then quantises: S_W = 2^-f with the largest f keeping max|W| ÷ S_W ≤ 127, and the bias at scale S_W · S_g. It patches only the FC section of the current blob, recomputes the CRC and loads it. Host tests check that this NumPy trainer gives the same integer FC weights as a host reimplementation on fixed features.

**Deliverable.** `reports/phase6_personalization.md` with:

- a per-patient table for base, calibA, ftB1, ftB2 and ps (sensitivity, FPR/h, TiW, IoC, p)
- a figure of median IoC across patients by stage

This personalisation curve is the project's central result.

**Acceptance.** Every included patient has all five profiles, each passing `blob.validate`. Results come from the golden integer model. Tests cover AdaBN statistics changes, threshold selection and the FC patcher (only FC bytes and the CRC differ).

## Phase 7: HLS accelerator

**Goal.** The `seizure_accel` IP implementing the hardware interface contract, bit-exact against the golden vectors in C simulation and RTL co-simulation, and meeting the resource and timing budget.

**Task 7.1 — Generated parameters.** `hw/scripts/gen_params.py` reads the config and writes `hw/hls/include/accel_params.h`. It defines `ARCH_ID`, `MAX_CH = 8`, `WIN = 512`, `PAR = 16`, `HW_VERSION`, `SETTLE_SAMPLES`, `BLOB_MAX_WORDS`, and for each layer `Lx_CIN, Lx_COUT, Lx_K, Lx_S, Lx_D, Lx_PAD, Lx_POOL, Lx_LIN, Lx_LOUT`. A test checks these against N9.

**Task 7.2 — Types** (`accel_types.h`). `ap_int<16>` samples, `ap_int<8>` / `ap_uint<8>` activations, `ap_int<32>` accumulators, `ap_int<26>` filter coefficients, `ap_int<40>` filter state, `ap_int<72>` filter products, and `ap_axiu<32,0,0,0>` stream words.

**Task 7.3 — Top function** (`src/seizure_accel.cpp`)

```cpp
void seizure_accel(hls::stream<ap_axiu<32,0,0,0>>& s_in,
                   hls::stream<ap_axiu<32,0,0,0>>& s_out,
                   ap_uint<3> mode, ap_uint<8> flags, ap_uint<4> n_channels,
                   ap_int<32> alert_thresh,
                   ap_uint<32>& status, ap_int<32>& score,
                   ap_uint<32>& cycles_compute, ap_uint<32>& cycles_total,
                   ap_uint<32>& profile_id, ap_uint<32>& hw_version,
                   ap_uint<64> timestamp);   // from hw/rtl/cycle_counter.v
```

- `axis` on both streams; `s_axilite` (bundle `control`) on every scalar and on `return`, which gives `ap_ctrl_hs` and an interrupt; `ap_none` on `timestamp`.
- State persists in `static` storage across calls: two weight banks (H5), the active-bank index, a profile-loaded flag, filter state `[MAX_CH][3][2]` and the samples-since-reset counter.
- Dispatch on `mode` per H2; an invalid mode sets error 8.

**Task 7.4 — Profile loader** (`src/loader.cpp`). Reads words up to `TLAST` into the inactive bank and updates a table-driven CRC-32 on the fly. It checks magic, version, `total_words`, `arch_id` and CRC, then flips the active bank only if everything passes. Header fields (`input_shift`, shifts, filter coefficients, `profile_id`) are stored inside the bank.

**Task 7.5 — Filter** (`src/filter.cpp`). Loop over t and then c, applying the three sections exactly as N3 with saturation, then N4. Interleaving channels hides the recursion latency; the target is II ≤ 8 per channel-sample. Write `x8` to the activation buffer as `[c][t]`. In `BYPASS_FILTER` mode, treat input samples as `y16` directly.

**Task 7.6 — CNN engine** (`src/cnn.cpp`)

- One template `conv_layer<CIN, COUT, K, S, D, PAD, LIN, LOUT>(in, out, W, B, shift)`. Loop order: output position t, then output-channel group of `PAR`, then input channel, then kernel tap, with `#pragma HLS PIPELINE II=1` on the innermost loop. `PAR` accumulators sit in a fully partitioned array. Weights are partitioned cyclically by `PAR` on the output-channel dimension, so `PAR` weights are read per cycle while one input value is broadcast.
- Requantise and ReLU per N5, then max-pool in a second short pass.
- GAP and FC per N6. The cycle count MUST match N9 within 10% overhead: about 27,700 cycles for v1.
- Ping-pong buffers: input → A, conv1 → B, conv2 → A, conv3 → B, each 4,096 bytes.

**Task 7.7 — Cycle counters.** `hw/rtl/cycle_counter.v` is a free-running 64-bit counter wired to `timestamp`. Read it at the start and end of compute and stream I/O inside `#pragma HLS PROTOCOL fixed` regions so the reads are not reordered. If that proves unreliable, report cycles from co-simulation instead, time the board with `perf_counter_ns`, and log the decision.

**Task 7.8 — Testbench** (`tb/tb_seizure_accel.cpp`)

- Takes a vector-set directory as `argv[1]` and runs four passes, resetting the filter before each: `INFER` comparing scores, `DEBUG_TAP` comparing `x8`, `DEBUG_LAYERS` comparing every layer, and `FILTER_ONLY` comparing `y16`.
- Negative tests: a blob with one flipped byte must return error 6 and leave the previous profile active. `INFER` before any load must return error 7.
- A swap test: load profile A, run 10 windows, load profile B, run 10 windows; scores must match each profile's expected values.
- Return 0 only if every comparison is exact. Print the first mismatch with window, layer, index, expected and actual.

**Task 7.9 — Script** (`run_hls.tcl`). Project `hw/build/hls`, part `xc7z020clg400-1`, 10 ns clock with 12.5% uncertainty. Run `csim_design -argv`, `csynth_design`, `cosim_design -rtl verilog -argv`, and `export_design -format ip_catalog`. An environment variable selects steps. `hw/scripts/check_hls_report.py` parses `csynth.xml` and fails on budget violations.

**Budget for synthesis estimates.** DSP ≤ 40, BRAM36 ≤ 40, LUT ≤ 25,000, FF ≤ 30,000, estimated clock ≤ 8.75 ns, `INFER` latency ≤ 100,000 cycles, and every CNN inner loop achieving II = 1.

**Acceptance.** C simulation is exact on `vectors/sample` and three full sets; co-simulation is exact on `vectors/sample` and one full set; the report check passes; the IP exports to `hw/build/ip/`.

## Phase 8: Vivado system integration

**Goal.** A bitstream and hardware handoff (`.bit` + `.hwh`) for the PYNQ-Z2 containing the Zynq processing system, one AXI DMA and `seizure_accel`, built entirely from a script with timing met.

**Task 8.1 — Block design script** (`hw/vivado/build_bd.tcl`), run with `vivado -mode batch -source`

- Project `hw/build/vivado`, part `xc7z020clg400-1`. Set `board_part` only if the PYNQ-Z2 board files are installed; otherwise apply the Zynq preset from `hw/vivado/pynq_z2_ps7_preset.tcl` (a HUMAN step in Phase 0 provides it) and log which path was used.
- Add the IP repository `hw/build/ip/` and instantiate:
  - `processing_system7_0` with `FCLK_CLK0` = 100 MHz, `M_AXI_GP0` enabled, `S_AXI_HP0` enabled (64-bit), and `IRQ_F2P` enabled
  - `axi_dma_0`: simple mode (scatter-gather off), MM2S and S2MM both on, 32-bit stream width, 26-bit buffer-length register (64 MB maximum transfer), 16-beat bursts
  - `seizure_accel_0`, plus `cycle_counter_0` from `hw/rtl/` wired to `timestamp`
  - `axi_interconnect` or SmartConnect for control (GP0 → DMA lite, accelerator lite) and for data (DMA MM2S/S2MM → HP0)
  - `xlconcat` merging the DMA's two interrupts and the accelerator's interrupt into `IRQ_F2P`
  - `proc_sys_reset` on `FCLK_CLK0`
- Streams: `axi_dma_0/M_AXIS_MM2S → seizure_accel_0/s_in` and `seizure_accel_0/s_out → axi_dma_0/S_AXIS_S2MM`.
- Run `assign_bd_address`, validate, then make and add the HDL wrapper.
- Cell names MUST stay exactly `axi_dma_0` and `seizure_accel_0`: the PYNQ driver finds them by name through the `.hwh`.

**Task 8.2 — Implementation** (`hw/vivado/build_bitstream.tcl`). Synthesis and implementation with the default strategies, 4 jobs. Then write `hw/build/out/seizure.bit` and copy the handoff as `seizure.hwh` (same basename, as PYNQ requires). Also write `utilization.rpt`, `timing_summary.rpt` and `power.rpt` to `hw/build/out/reports/`.

**Task 8.3 — Gate** (`hw/scripts/check_impl.py`). Parses the reports. Fails if worst negative slack < 0, worst hold slack < 0, any unconstrained endpoints are reported, or utilisation exceeds LUT 60%, BRAM 60% or DSP 50%. Writes `reports/phase8_impl.md` with utilisation, slack, Fmax estimate and Vivado's vectorless power estimate, clearly labelled as an estimate.

**Task 8.4 — Address map check.** `check_impl.py` also parses the `.hwh` and checks that `seizure_accel_0` and `axi_dma_0` have base addresses, and that every register offset in `hw/build/hls/.../xseizure_accel_hw.h` matches the H2 table. The driver reads offsets from that generated header, never hard-coded.

**Contingencies.** If timing fails at 100 MHz, first look at the critical path in the HLS report and adjust pipelining, then try `Performance_Explore`, then drop `FCLK_CLK0` to 80 MHz and log it. Never ship a bitstream with negative slack.

**Acceptance.** `make bitstream` runs end to end from a clean checkout plus the exported IP; the gate passes; `seizure.bit` and `seizure.hwh` exist with matching basenames.

## Phase 9: PYNQ driver and on-board verification

**Goal.** A Python driver on the board's ARM cores that loads profiles, streams windows through the accelerator and returns scores, and a verification run proving the board matches the golden vectors bit for bit.

**Where code runs.** Everything under `board/` runs on the PYNQ-Z2 (PYNQ v3.x image, Python 3, NumPy) and MUST NOT import PyTorch, Brevitas or anything under `src/seizure/train`. The only shared code is `board/_golden/`, a copy of `golden/{cnn_int.py, filter.py, blob.py}` that `make deploy` refreshes; a host test checks the copies match byte for byte.

**Task 9.1 — Deploy** (`make deploy BOARD=<ip>`). `hw/scripts/deploy.sh` copies `seizure.bit`, `seizure.hwh`, `board/`, the chosen profiles and the chosen vector sets to `/home/xilinx/seizure/` over `scp`. It reads the board address from the `BOARD` variable and uses SSH keys the HUMAN set up in Phase 0; it never stores a password.

**Task 9.2 — Driver** (`board/driver/seizure_accel.py`)

```python
class SeizureAccel:
    def __init__(self, bitfile: str, n_channels: int): ...
    def load_profile(self, blob: bytes) -> None: ...         # mode 0; raises ProfileError(code)
    def reset_filter(self) -> None: ...                       # sets the reset flag on the next call
    def infer(self, raw: np.ndarray) -> int: ...              # mode 1; raw int16 (n_ch, 512) -> score
    def features(self, raw: np.ndarray) -> np.ndarray: ...    # mode 2; -> uint8 g vector
    def debug_tap(self, raw) -> np.ndarray: ...               # mode 3; -> x8
    def debug_layers(self, raw) -> dict: ...                  # mode 4
    def filter_only(self, raw) -> np.ndarray: ...             # mode 5; -> y16
    def status(self) -> dict: ...                             # decoded status, cycles, profile_id, hw_version
```

- Load with `pynq.Overlay(bitfile)`. Get handles `ol.axi_dma_0` and `ol.seizure_accel_0`; register offsets come from constants generated from the HLS header in Phase 8.
- Allocate DMA buffers once with `pynq.allocate` (uint32, sized for the largest transfer) and reuse them; call `flush()` before and `invalidate()` after each transfer.
- Per call: write the scalars, start the receive channel, start the send channel, set `ap_start`, wait for both DMA channels, then poll `ap_done` with a timeout (default 50 ms) and read the status. A timeout raises `AccelTimeout` with the register dump.
- Pack input exactly as H3 and unpack output as H4 with NumPy views, without Python loops over samples.
- Check `hw_version` and `ARCH_ID` on construction and refuse to run on a mismatch.

**Task 9.3 — Vector replay** (`board/verify/run_vectors.py <set_dir>...`). For each set: reset, load the profile, run every window in `INFER`, then again in `DEBUG_TAP`, `DEBUG_LAYERS` and `FILTER_ONLY`, comparing each against the expected files. Also repeat the Phase 7 negative tests (corrupted blob → error 6 with the previous profile still active; infer before load → error 7) and the profile-swap test. Write `results/board/verify_<set>.json` with counts of exact matches and the first mismatch, if any.

**Task 9.4 — Stream replay** (`board/verify/replay_stream.py`). Reads a pre-converted int16 test stream (`.npy`, made on the host by `cli export-stream`), runs it window by window through the board and also through `board/_golden` on the ARM, and writes both score series to `results/board/stream_<case>.npz`. Scores MUST be identical. Then apply the same alarm logic as the host (`eval/alarms.py` copied to `_golden`) so the board's alarm times can be compared with the host's.

**Task 9.5 — Host comparison.** `cli board-compare` pulls the board results and checks that alarm times and event metrics equal the host golden results exactly.

**Acceptance.** All vector sets match exactly on the board; the negative and swap tests pass; at least one full test stream per included patient (or the first 3 patients if time is short; log which) matches the host golden scores exactly.

## Phase 10: Benchmarks, external test and final report

**Goal.** Honest numbers for speed, energy and resources against a CPU baseline; a check of how the approach holds up on a second dataset; and one report that gathers every result with its source.

**Task 10.1 — CPU baselines** (`cpu_baseline/`)

- `cnn_int.c`: a plain C99 port of the integer golden model (filter + CNN), built on the board with `gcc -O3 -mcpu=cortex-a9 -mfpu=neon`. It reads the same blobs and vectors and MUST match them exactly (`make -C cpu_baseline test` on the board).
- The NumPy golden model on the ARM (`board/_golden`) as a second baseline.
- For reference only: the FP32 PyTorch model on the development PC, labelled as a different machine.

**Task 10.2 — Benchmark script** (`board/benchmark/bench.py`). For 1, 2, 4 and 8 channels where profiles exist, 1,000 windows after 50 warm-up calls, report median, p95 and p99 of:

- `cycles_compute` and `cycles_total` from the IP, converted to µs at the actual clock
- end-to-end `infer()` wall time with `time.perf_counter_ns()`, including DMA and Python
- C and NumPy CPU times per window, on one core
- profile load time (`load_profile` on the largest blob)
- sustained throughput in windows per second, streaming back to back

Also compute the real-time margin: the window hop (from the config) divided by the p99 end-to-end time.

**Task 10.3 — Energy.** Two sources, kept separate and labelled:

- Vivado's estimate from `power.rpt` (PL dynamic power).
- Board measurement with an inline USB power meter (HUMAN step): mean power idle with the bitstream loaded, mean power while streaming the benchmark, and the same for the CPU baseline.

Energy per inference is (P_active − P_idle) × time per window. Report the meter model and its resolution, and say plainly that board-level numbers include the whole board.

**Task 10.4 — External test on Siena** (`data/siena.py`, `cli external-test`)

- Read each EDF header for the sampling rate (expected 512 Hz) and channel labels.
- Build the same bipolar pairs as `channels.selected` from the referential 10–20 channels (for example F7–T7 as F7 minus T7). If a needed electrode is missing, drop that patient and log it.
- Resample to 256 Hz with `scipy.signal.resample_poly` (an anti-aliasing filter is built in), scale to the same int16 units as CHB-MIT and log the scale factor.
- Parse the seizure times from the dataset's text annotations; write a parser test against two files checked by hand.
- Apply the Phase 1 rules (leading seizures, interictal distance, SPH/SOP). Siena has few seizures per patient, so personalisation is limited to stage A (calibration) plus stage B1 where a patient has at least 2 leading seizures. Evaluate base, calibA and, where possible, ftB1, all with the golden integer model.
- Report per patient, plus the share of Siena patients where the predictor beats chance at p < 0.05. Do not tune anything on Siena.

**Task 10.5 — Final report** (`make report` → `reports/final_report.md` plus `reports/figures/`)

1. Summary: one paragraph with the headline numbers and the R15 disclaimer.
2. Data and inclusion: patients used and excluded, with reasons.
3. Methods: preprocessing, model, quantisation, personalisation, evaluation protocol.
4. Results: per-patient tables (FP32, INT8, each personalisation stage), the chance-level tests, the personalisation curve, and Siena.
5. Hardware: resources, timing, latency, throughput, energy, and the CPU comparison.
6. Bit-exactness: the chain golden → C simulation → co-simulation → board, with match counts.
7. Limitations: scalp EEG, small cohort, retrospective replay, no clinical validation, and anything logged in `docs/decisions.md` that affects results.
8. Reproduction: commands, git hash, tool versions, data checksums.

Every number in the report is read from a file in `results/` by the report script; none is typed by hand. A test checks that each number in the report appears in some results file.

**Acceptance.** `make report` runs from the results with no manual steps; the C baseline matches the vectors exactly; the report lists both energy sources with labels.

## Phase 11: Demonstration

**Goal.** A demo that shows the whole idea in a few minutes: recorded EEG replayed through the board, the score rising before a seizure, an alert, and a live profile swap showing what personalisation changes. It uses recorded data only (R16).

**Task 11.1 — Demo notebook** (`board/notebooks/demo.ipynb`, plus `board/demo/run_demo.py` for headless use)

- Pick a patient and a test segment that contains a leading seizure, starting about 60 minutes before onset. Pick it from the results by a rule written in the notebook (for example the patient with the median IoC under `ftB2`), not by searching for the best-looking case, and say so on screen.
- Replay at a chosen speed-up (default 60×, so one hour plays in one minute) by feeding windows at the matching rate.
- Show, updating live with `ipywidgets` and `matplotlib`: the filtered EEG for each channel (last 10 s), the score with the threshold line, the alarm state, the SPH/SOP band once an alarm is raised, and the true onset marker revealed only when it is reached.
- Show a running panel of FPGA compute time per window and the CPU time for the same window.

**Task 11.2 — Profile swap.** A dropdown lists the profiles for the patient (base, calibA, ftB1, ftB2, ps). Changing it calls `load_profile` without stopping the stream. Show the measured swap time and mark the swap on the score plot.

**Task 11.3 — Board indicators (stretch).** If `ENABLE_GPIO=1` at build time, Phase 8 also adds `axi_gpio_0` wired to the PYNQ-Z2 LEDs and buttons through an XDC file in `hw/vivado/constraints/`. The demo then lights one RGB LED green (normal), amber (score above 80% of threshold) or red (alarm), and a button cycles profiles. Rebuilding with GPIO MUST pass the Phase 8 gate and re-run the Phase 9 vector replay.

**Task 11.4 — Script and recording.** `docs/demo_script.md` holds a 3-minute talk track: problem, data, method, board, live replay, profile swap, numbers, limits. The HUMAN records the screen and the board; Claude Code only writes the script.

**On-screen disclaimer, always visible:** "Research demonstrator replaying recorded EEG from a public dataset. Not a medical device. Not for clinical use."

**Acceptance.** The notebook runs from a fresh kernel on the board with no edits. The headless script produces the same alarm times as Phase 9 for the chosen segment. A profile swap during replay succeeds with no dropped windows (checked by window counter).

# Part C. Checks and handoffs

## Acceptance criteria at a glance

Claude Code MUST NOT start a phase until the previous phase's gate passes, and records each pass in `docs/progress.md` with the date, git hash and the command run. A gate is passed only by running its command, never by inspection.

| Phase | Command | Gate (all must hold) | Evidence |
|---|---|---|---|
| 0 Scaffold | `make setup && make test` | Clean clone passes; CI green; config round-trips; unknown keys raise | CI log |
| 1 Data | `make data` | All 24 cases indexed; inclusion rules applied; split tests pass | `reports/phase1_data.md` |
| 2 Evaluation harness | `make baseline` | Alarm, event and chance tests pass, including the Snyder worked example; random scores are not significant | `reports/phase2_baseline.md` |
| 3 Filter golden | `make filter-golden` | Fixed-point filter tests pass; SNR target met; cache for every included case | `reports/phase3_filter.md` |
| 4 FP32 CNN | `make train` | Every fold runs; decision entry committed before test tables | `reports/phase4_fp32.md` |
| 5 Quantisation | `make quant vectors` | Profiles valid; golden tests pass; vectors deterministic | `reports/phase5_quant.md`, `vectors/` |
| 6 Personalisation | `make personalize` | Five profiles per included patient; all from the golden model | `reports/phase6_personalization.md` |
| 7 HLS | `make hls-csim hls-cosim hls-ip` | C simulation and co-simulation bit-exact; budget met; IP exported | `hw/build/hls/` reports |
| 8 Vivado | `make bitstream` | No negative slack; utilisation within limits; register map matches H2 | `reports/phase8_impl.md` |
| 9 Board | `make deploy` then `run_vectors.py` and `replay_stream.py` on the board | Every vector bit-exact; negative and swap tests pass; stream scores equal host | `results/board/` |
| 10 Report | `make report` | C baseline exact; benchmarks complete; Siena run; every number traced to a results file | `reports/final_report.md` |
| 11 Demo | Notebook from a fresh kernel | Runs unedited; alarm times match Phase 9; swap drops no windows | `docs/demo_script.md`, recording |

Project-level definition of done: all twelve gates pass, `make report` regenerates the final report from a clean results directory, and the bit-exactness chain (golden → C simulation → co-simulation → board) holds with zero mismatches.

## Risks and fallbacks

When a risk materialises, Claude Code applies the fallback in order, logs it in `docs/decisions.md` with the evidence that triggered it, and never weakens a ground rule to make a number look better.

| Risk | How it shows up | Fallback, in order |
|---|---|---|
| Too few patients pass the inclusion rules | Fewer than 8 included cases in `phase1_data.md` | Report as is; keep the rules; rely on per-patient results plus Siena; state the small cohort as a limitation. Never relax the 4 h interictal gap or the SPH/SOP to gain patients. |
| CNN does not beat the baseline or chance | Phase 4 p-values ≥ 0.05 for most patients | Try only the pre-declared variants, chosen on validation (R2). If still no gain, report the negative result honestly; the hardware work is still valid. |
| Brevitas API differs from the spec | Import errors, or scales that are not powers of two | Pin the version that works and log it. Otherwise write `models/qcnn_fallback.py`: per-tensor power-of-two fake quantisation with a straight-through estimator in plain PyTorch, exporting the same profile format. |
| Large INT8 accuracy drop | INT8 window AUC more than 0.03 below FP32 on validation | Longer QAT; check clipping (share of weights at ±127); allow a different power-of-two scale per layer. Keep INT8 as the hardware format regardless. |
| Golden and HLS disagree by a few LSBs | First mismatch in the testbench | Almost always rounding of negative numbers or shift order: check `rshift_round` on negative inputs and the y16 → x8 two-step order. The golden model wins (R8). |
| CRC mismatch between host and IP | Every load returns error 6 | Test both against `zlib.crc32(b"123456789") == 0xCBF43926`, then compare the word order and the byte order within words. |
| HLS misses II = 1 or the resource budget | `check_hls_report.py` fails | Fix array partitioning first; then drop `PAR` to 8. Latency stays far below the real-time budget either way. |
| Co-simulation too slow | Hours per vector set | Co-simulate `vectors/sample` plus one short set only; rely on C simulation for the rest, as the acceptance table already allows. |
| Timing fails at 100 MHz | Negative slack in Phase 8 | Phase 8 contingencies: pipelining, `Performance_Explore`, then 80 MHz. |
| DMA hangs or times out on the board | `AccelTimeout` in Phase 9 | Check `TLAST` on the last word, transfer lengths in bytes, `flush()` / `invalidate()`, and that the receive channel starts before the send. Use `FILTER_ONLY` and `DEBUG_TAP` to isolate the stage. Use an ILA only as a last resort (HUMAN, needs the GUI). |
| Vivado and PYNQ versions mismatched | Overlay fails to load or `.hwh` parse errors | Use the Vivado version that the installed PYNQ image documents; record both in `docs/decisions.md`. |
| Not enough disk or memory | Download or caching fails | Download only included cases plus a few spare; keep only the int16 filtered cache; process one file at a time. |
| Siena channels or annotations do not map cleanly | Missing electrodes, unparsable times | Drop the affected patients and list them in the report; never hand-edit annotations. |
| Power readings too noisy to compare | Idle and active differ by less than the meter resolution | Average over at least 60 s per condition, repeat 3 times, report mean ± SD, and rely on Vivado's estimate for the PL-only figure. |

## HUMAN checklist

These are the steps only you can do. When Claude Code reaches one, it stops, prints the exact instructions and waits for you to confirm. Tick them off here as you go.

### Before Phase 0: equipment and accounts

- [ ] A development PC running Linux (Ubuntu 20.04 or 22.04 works best with Xilinx tools), with at least 16 GB RAM and about 150 GB free disk: 43 GB for CHB-MIT, room for Siena, caches, and roughly 60–80 GB for the Xilinx tools. A CUDA GPU is optional; the CNN is small enough to train on a CPU, just more slowly.
- [ ] A PYNQ-Z2 board, a micro-SD card of at least 16 GB, an Ethernet cable, and a micro-USB cable (or a 7–15 V barrel-jack supply).
- [ ] An inline USB power meter that shows volts, amps and watts, for Phase 10.
- [ ] An AMD (Xilinx) account to download the tools. The free edition covers the Zynq-7020 used here.

### Phase 0: tools and board

- [ ] Download the PYNQ-Z2 image (v3.x) from the PYNQ website, flash it to the SD card, boot the board and note its IP address.
- [ ] Check which Vivado version that PYNQ release documents, and install that Vivado + Vitis HLS (within 2022.2–2023.1). Record both versions in `docs/decisions.md`.
- [ ] Install the PYNQ-Z2 board files into Vivado, or provide the Zynq preset Tcl that Phase 8 expects.
- [ ] Set up SSH key login to the board (`ssh-copy-id xilinx@<board-ip>`) and change the default password. Never paste the password into the chat or into any file.

### Phase 1: data

- [ ] Read the CHB-MIT licence (ODC-By) on PhysioNet and confirm you accept it; Claude Code then runs the download.
- [ ] Before Phase 10, read the Siena Scalp EEG Database page and its licence on PhysioNet and confirm likewise.

### Gate reviews (about 10 minutes each)

- [ ] After Phase 2: read `phase2_baseline.md` and confirm the evaluation protocol is what you want before any model is trained.
- [ ] After Phase 4: confirm the chosen variant in `docs/decisions.md` was committed before the test tables.
- [ ] After Phase 6: read the personalisation curve. This is your main result; decide whether anything needs re-running before the hardware phases.

### Phases 8–11: hardware

- [ ] Power the board, connect Ethernet, and give Claude Code the IP for `make deploy BOARD=<ip>`.
- [ ] If Phase 9 hits a hang that needs an ILA or the Vivado GUI, do the GUI steps that Claude Code describes.
- [ ] Phase 10: put the USB power meter inline, then read and type the values into `results/board/power_manual.json` as Claude Code's prompt asks: idle and active, at least 60 s each, three repeats, plus the meter model.
- [ ] Phase 11: record the screen and the board during the demo and keep the disclaimer visible.

### Safety (R15, R16)

- [ ] Never connect electrodes on a person to the FPGA board, the PC or anything mains-powered.
- [ ] Any live-EEG experiment needs your explicit decision, a battery-powered EEG amplifier with a wireless link, and the right ethics approval where you are. It is outside this spec.
- [ ] Present the project everywhere as a research demonstrator, not a medical device.
