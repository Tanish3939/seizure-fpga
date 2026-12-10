# seizure-fpga

> **Research demonstrator, not a medical device.** This project replays recorded EEG from public datasets through an FPGA to study personalised, reconfigurable inference. It does not predict seizures for patients. It has no clinical validation and must not be used for any medical decision. (R15)

Personalised seizure-prediction inference on a TUL PYNQ-Z2 (Zynq-7020). Four bipolar scalp EEG channels at 256 Hz are filtered in fixed-point hardware. An INT8 1D CNN scores every 2-second window in the FPGA fabric, and Python on the ARM cores turns the scores into alarms. A new patient's weights (about 8 KB) swap in over DMA without reloading the bitstream. Results are scored with event-level metrics on CHB-MIT and tested once on the Siena dataset.

- [SPEC.md](SPEC.md) is the full specification: rules, numeric and hardware contracts, and the twelve build phases.
- [CLAUDE.md](CLAUDE.md) holds the working instructions for Claude Code.
- [docs/progress.md](docs/progress.md) has the per-phase checklists and the gate log.
- [docs/decisions.md](docs/decisions.md) logs every choice the spec leaves open, plus open questions.

## Status

Phases 0 (repository bootstrap), 1 (CHB-MIT data pipeline), 2 (evaluation harness and baseline), 3 (fixed-point filter golden model), 4 (floating-point CNN training), 5 (quantisation, export and golden vectors) and 6 (personalisation pipeline) have passed their gates. 16 of the 24 CHB-MIT cases meet the inclusion rules; [reports/phase1_data.md](reports/phase1_data.md) lists every case and the reason. Validation is the last 25% (by time) of each class in every training fold ([docs/decisions.md](docs/decisions.md), D26). [reports/phase2_baseline.md](reports/phase2_baseline.md) sets out the evaluation protocol and the band-power baseline that later models must beat. No patient is above chance with the baseline, and the harness calls random scores above chance in under 5% of trials, as it should. Two identical chb23 folds cannot train and are skipped (D28). The user confirmed the evaluation protocol on 2026-12-07 (D36). [reports/phase3_filter.md](reports/phase3_filter.md) describes the bit-exact integer filter that every CNN input passes through: SNR 83.1 dB against float64, the filtered int16 cache of all 16 included cases, and each fold's int8 input shift (2 to 5). Windows in the first 30 s of each recording file, while the filter settles, are left out of training and evaluation (D38), so Phases 1 and 2 were re-run with that rule. [reports/phase4_fp32.md](reports/phase4_fp32.md) reports the floating-point CNNs: v0, v1 and v2 with 4 channels and v1 with 8 channels, each trained per patient on every fold. v1 with 8 channels had the highest mean validation window AUC (0.776) and was chosen by a rule fixed before training (D48); the choice was committed before any test table was generated (D49). On the test blocks it is above chance for 3 of 16 patients (the baseline for none), with median sensitivity 0.47 and 1.27 false alarms per hour. [reports/phase5_quant.md](reports/phase5_quant.md) reports the INT8 models. Each fold's model is quantised with power-of-two scales and fine-tuned (QAT), then exported as a 2,267-word profile blob. It is scored by the integer golden model, which defines the hardware's output and agrees with Brevitas on every window decision. With INT8 scores, 2 of 16 patients are above chance, with median sensitivity 0.58 and 1.27 false alarms per hour; a 4-bit run, in software only, is reported alongside. `make vectors` writes the test vectors that the HLS testbench and the board replay, and a small synthetic set is committed under `vectors/sample/`. [reports/phase6_personalization.md](reports/phase6_personalization.md) follows each patient's model as it adapts with more of the patient's own data. Each stage is a profile that can be swapped in at runtime: a cross-patient model (`base`); that model adapted to the patient's first unlabelled hour (`calibA`); its classifier fine-tuned on the labelled data up to the 1st and then the 2nd seizure (`ftB1`, `ftB2`); and, for reference, a model trained on the patient alone (`ps`). All are scored by the golden model on the same later test blocks. The curve is flat: median improvement over chance (IoC) is about zero at every stage, only 1 of 76 patient-stage results is above chance, and even `ps` is at chance for all 12 patients it could be trained for. The user accepted this result on 2026-12-10 (D70). CI (GitHub Actions: `uv sync --locked`, then `make test` on Ubuntu 22.04) runs on every push and pull request; it first passed on 2026-12-07 at `bc23f54`. See [docs/progress.md](docs/progress.md).

## Quick start (host)

You need `git`, `make` and [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 itself.

```bash
make setup   # create .venv from uv.lock and install the pre-commit hooks
make test    # host tests in parallel; tests marked board or vivado are excluded
make help    # every target and the phase that builds it
```

Targets for later phases already exist. Until their phase lands they stop with exit status 3 ("not implemented yet").

Pick a config with `CONFIG=` and override single keys with `SET=`:

```bash
make train CONFIG=configs/experiments/ch8.yaml SET="train.epochs_fp32=5 labels.sop_min=15"
uv run seizure config --config configs/experiments/model_v0.yaml   # print a resolved config and its SHA-256
```

Hardware phases (7–8) need Vivado and Vitis HLS 2022.2 or 2023.1 on Linux, and Phases 9–11 need the PYNQ-Z2 board.

## Data and citations (R14)

Raw data is never committed. Downloads go to `data/raw/`, which is git-ignored. Check each dataset's PhysioNet page for its current licence and citation text before downloading; doing so is a HUMAN step in SPEC.md.

`make data` mirrors CHB-MIT (42.6 GB), verifies every file against PhysioNet's `SHA256SUMS.txt`, and builds the timelines, window tables, folds and `reports/phase1_data.md`. A re-run downloads nothing. To keep the data elsewhere, point the `paths` keys at it with an experiment file, as `configs/experiments/external_data.yaml` does for an external drive: `make data CONFIG=configs/experiments/external_data.yaml`.

**CHB-MIT Scalp EEG Database** (PhysioNet, Open Data Commons Attribution License v1.0)

- Guttag, J. (2010). *CHB-MIT Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C2K01R
- Shoeb, A. (2009). *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment.* PhD thesis, Massachusetts Institute of Technology.

**Siena Scalp EEG Database** (PhysioNet, Creative Commons Attribution 4.0)

- Detti, P. (2020). *Siena Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/5d4a-j060
- Detti, P., Vatti, G., & Zabalo Manrique de Lara, G. (2020). EEG Synchronization Analysis for Seizure Prediction: A Study on Data of Noninvasive Recordings. *Processes*, 8(7), 846. https://doi.org/10.3390/pr8070846

**PhysioNet**

- Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., Mietus, J. E., Moody, G. B., Peng, C.-K., & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220.

## Safety (R16)

Never connect electrodes on a person to the FPGA board, the PC or anything mains-powered. Live EEG is outside this project. Any such experiment needs an explicit decision, a battery-powered amplifier with a wireless link, and ethics approval.
