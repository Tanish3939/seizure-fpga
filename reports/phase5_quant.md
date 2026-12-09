# Phase 5: Quantisation, export and golden vectors

*Research demonstrator, not a medical device.*

Variant v1 on 8 channels (FP1-F7, F7-T7, T7-P7, P7-O1, FP2-F8, F8-T8, T8-P8, P8-O2). INT8 run: config sha256 `24f45056ff9e`, git commit `ee7cf11e73f0`, seed 1234; INT4 run: config sha256 `b0d056bd79cf`, git commit `ee7cf11e73f0`. FP32 numbers are Phase 4's (git commit `75ca98cbcf1d`). Results: `results/ch8/qat/v1/w8a8/results.json`, `results/ch8/qat/v1/w4a4/results.json` and `results/ch8/fp32/v1/results.json`.

Every INT8 number in this report comes from the integer golden model (`golden/cnn_int.py`), which defines the hardware's output; Brevitas only trains the weights (Phase 5 principle). The INT4 model (4-bit weights and activations) exists in software only: its numbers are the Brevitas model's.

## Method

- **Start.** Each fold's FP32 model from Phase 4, BatchNorm folded into the convolutions in float64 (N8).
- **Quantisers (Brevitas 0.13.4).** Input: the integer x8 window as an 8-bit signed tensor of scale 1. Weights: per-tensor power-of-two scale from the largest |w|, narrow range (`Int8WeightPerTensorFixedPoint`). Biases: int32 at scale S_w · S_in (`Int32Bias`). Activations: unsigned, learned per-tensor power-of-two scale, rounded half up (`Uint8ActPerTensorFixedPoint` with half-up rounding). Max-pooling and the rounded global average keep the scale (D52).
- **Calibration.** Activation scales start from one pass over the training windows, unaugmented: the mean per-batch 99.999th percentile, rounded up to a power of two (D53).
- **QAT.** Up to 15 epochs at learning rate 0.0002 (adamw, weight decay 0.0001, batches of 256), with Phase 4's class-balanced sampler and augmentation. Training stops after 10 epochs without a better validation window AUC (Brevitas model), and the best epoch is kept (D54).
- **Export.** Weights `round(w / S_w)` in [-127, 127]; biases `round(b / (S_w · S_in))` as int32; shifts `s_l = log2(S_out / (S_w · S_in))`, integers in [0, 31] (Task 5.4). The FC input scale is conv3's activation scale.
- **Thresholds.** As in Phase 2, chosen on each fold's validation stream (or training-fold interictal scores when validation holds under 1 h) for at most 0.15 false alarms per hour, with each model's own scores: golden integer scores for INT8. Each profile's `default_alert_thresh` is its LOSO fold's threshold rounded down (D56).

## Across patients

| Scheme | Model | Patients | Above chance (p < 0.05) | Median sensitivity | Median FPR/h | Median TiW | Median window AUC | Mean validation AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| loso | FP32 | 16 | 3 | 0.47 | 1.27 (1 without interictal test time) | 63.6% | 0.507 | 0.7763 |
| loso | INT8 | 16 | 2 | 0.58 | 1.27 (1 without interictal test time) | 59.9% | 0.560 | 0.7505 |
| loso | INT4 | 16 | 3 | 0.50 | 1.27 (1 without interictal test time) | 63.4% | 0.552 | 0.7593 |
| chronological | FP32 | 15 | 0 | 1.00 | 0.89 (4 without interictal test time) | 42.7% | 0.588 | 0.7763 |
| chronological | INT8 | 15 | 0 | 1.00 | 0.85 (4 without interictal test time) | 38.2% | 0.565 | 0.7505 |
| chronological | INT4 | 15 | 0 | 1.00 | 0.89 (4 without interictal test time) | 43.3% | 0.672 | 0.7593 |

Validation AUC is the mean over trained folds of the window AUC at the kept epoch; for INT8 and INT4 it is the Brevitas model's (bit-exact with the golden model for INT8, see below). Right after calibration, before any QAT epoch, the mean was 0.7752 for INT8 and 0.7355 for INT4; that state is not a candidate for the kept epoch, so every profile is a QAT model (D54).

## Per patient (leave-one-seizure-out)

Each cell gives FP32 / INT8 / INT4.

| Patient | Seizures | Sensitivity | FPR/h | TiW | p (above chance if < 0.05) | Window AUC |
|---|---:|---:|---:|---:|---:|---:|
| chb01 | 7 | 1.00 / 1.00 / 1.00 | 1.47 / 1.47 / 1.40 | 68.5% / 69.3% / 64.9% | 0.0373* / 0.0407* / 0.0242* | 0.881 / 0.706 / 0.591 |
| chb02 | 3 | 0.33 / 0.33 / 0.33 | 1.39 / 1.32 / 1.36 | 64.0% / 56.7% / 62.4% | 0.925 / 0.88 / 0.917 | 0.518 / 0.545 / 0.552 |
| chb03 | 6 | 0.17 / 0.17 / 0.17 | 0.48 / 0.44 / 0.66 | 28.4% / 27.1% / 36.5% | 0.814 / 0.795 / 0.899 | 0.420 / 0.410 / 0.331 |
| chb04 | 4 | 0.00 / 0.00 / 0.00 | 0.12 / 0.12 / 0.15 | 5.8% / 7.6% / 8.7% | 1 / 1 / 1 | 0.478 / 0.462 / 0.464 |
| chb05 | 5 | 0.60 / 0.80 / 0.80 | 2.09 / 2.09 / 1.95 | 92.8% / 91.0% / 89.9% | 0.991 / 0.879 / 0.855 | 0.248 / 0.269 / 0.279 |
| chb06 | 10 | 0.30 / 0.10 / 0.20 | 0.08 / 0.08 / 0.00 | 6.2% / 3.7% / 2.3% | 0.0128* / 0.268 / 0.0144* | 0.575 / 0.595 / 0.588 |
| chb07 | 3 | 0.67 / 0.67 / 0.67 | 0.84 / 0.92 / 1.04 | 40.0% / 42.6% / 49.0% | 0.281 / 0.314 / 0.4 | 0.507 / 0.686 / 0.647 |
| chb09 | 4 | 0.25 / 0.25 / 0.50 | 0.50 / 0.41 / 0.35 | 28.3% / 23.1% / 22.4% | 0.672 / 0.585 / 0.168 | 0.676 / 0.677 / 0.636 |
| chb10 | 6 | 0.67 / 0.67 / 0.67 | 1.65 / 1.65 / 1.70 | 64.7% / 65.7% / 68.9% | 0.515 / 0.536 / 0.605 | 0.377 / 0.403 / 0.359 |
| chb13 | 5 | 0.00 / 0.00 / 0.00 | 1.27 / 1.27 / 1.27 | 44.5% / 45.3% / 42.2% | 1 / 1 / 1 | 0.294 / 0.422 / 0.386 |
| chb14 | 6 | 0.67 / 0.67 / 0.50 | 2.14 / 2.14 / 2.14 | 69.7% / 69.6% / 71.1% | 0.622 / 0.619 / 0.885 | 0.478 / 0.428 / 0.403 |
| chb17 | 3 | 0.33 / 1.00 / 1.00 | 1.89 / 1.89 / 1.89 | 85.9% / 91.1% / 91.1% | 0.994 / 0.672 / 0.672 | 0.664 / 0.607 / 0.613 |
| chb18 | 4 | 0.75 / 0.50 / 0.50 | 1.72 / 1.72 / 1.60 | 76.1% / 77.6% / 71.4% | 0.659 / 0.931 / 0.878 | 0.483 / 0.560 / 0.535 |
| chb20 | 5 | 0.80 / 0.80 / 0.80 | 0.53 / 0.42 / 0.53 | 36.4% / 31.4% / 35.9% | 0.0372* / 0.0212* / 0.0352* | 0.909 / 0.895 / 0.892 |
| chb21 | 4 | 0.25 / 0.25 / 0.00 | 1.16 / 1.16 / 1.16 | 63.2% / 63.2% / 64.4% | 0.966 / 0.966 / 1 | 0.656 / 0.699 / 0.673 |
| chb23 | 4 | 0.75 / 0.75 / 0.75 | – / – / – | 88.2% / 88.2% / 88.2% | 0.878 / 0.878 / 0.878 | – / – / – |

An asterisk marks a patient above chance (Snyder's test, R4).

## Brevitas and golden agreement

- **Window decision** (N6: `score > default_alert_thresh`, on every LOSO test window): the two models agree on 1,331,586 of 1,331,586 (100.00%). Target: at least 99% (Task 5.6), met.
- **Alarm decision** (the harness's smoothed score above the fold's threshold, same windows): 1,331,586 of 1,331,586 (100.00%).
- **Scores**: the Brevitas score, in integer units, equals the golden score on 2,678,950 of 2,678,950 (100.00%) scored windows (threshold and test rows of every trained fold).

## Exported profiles

79 profiles, one per trained fold, all of which unpack, validate (H4) and match their recorded SHA-256; each is 2,267 words. They are in `results/ch8/profiles/`, named `<case>_fold<i>.bin` with `i` the test block; the profile ID is the patient number × 1000 + `i`.

- **Weights at ±127**: 0.001% of all exported weights; by layer conv1 0.004%, conv2 0.002%, conv3 0.000%, fc 0.040%. With a power-of-two scale `S_w = 2^ceil(log2 max|w|) / 128`, the largest weight maps to between 64 and 127, and only to 127 when max|w| sits just below a power of two.
- **Shifts**: s1 5–7, s2 6–8, s3 6–8; input shifts 2, 3, 4, 5.

| Patient | Fold | Profile ID | Input shift | s1 | s2 | s3 | ±127 share (conv1 / conv2 / conv3 / fc) | Alert threshold | Validation AUC (FP32 / INT8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| chb01 | loso_00 | 1000 | 3 | 5 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -31,225 | 0.928 / 0.916 |
| chb01 | loso_01 | 1001 | 3 | 5 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -31,449 | 0.901 / 0.895 |
| chb01 | loso_02 | 1002 | 3 | 6 | 7 | 6 | 0.22% / 0.00% / 0.00% / 0.00% | -28,438 | 0.900 / 0.892 |
| chb01 | loso_03 | 1003 | 3 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -13,113 | 0.889 / 0.886 |
| chb01 | loso_04 | 1004 | 3 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -16,951 | 0.879 / 0.875 |
| chb01 | loso_05 | 1005 | 3 | 5 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -14,309 | 0.944 / 0.942 |
| chb01 | loso_06 | 1006 | 3 | 6 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -53,762 | 0.996 / 0.996 |
| chb02 | loso_00 | 2000 | 4 | 5 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -162,108 | 0.965 / 0.921 |
| chb02 | loso_01 | 2001 | 3 | 6 | 6 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 8,217 | 0.617 / 0.583 |
| chb02 | loso_02 | 2002 | 3 | 6 | 6 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 4,717 | 0.771 / 0.649 |
| chb03 | loso_00 | 3000 | 4 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 11,562 | 0.883 / 0.850 |
| chb03 | loso_01 | 3001 | 4 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 15,460 | 0.845 / 0.835 |
| chb03 | loso_02 | 3002 | 3 | 7 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 47,787 | 0.818 / 0.819 |
| chb03 | loso_03 | 3003 | 4 | 5 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 53,076 | 0.803 / 0.756 |
| chb03 | loso_04 | 3004 | 4 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 12,675 | 0.738 / 0.723 |
| chb03 | loso_05 | 3005 | 4 | 6 | 7 | 6 | 0.00% / 0.04% / 0.00% / 1.56% | 44,727 | 0.614 / 0.549 |
| chb04 | loso_00 | 4000 | 5 | 5 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 4,849 | 0.566 / 0.582 |
| chb04 | loso_01 | 4001 | 4 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 584 | 0.481 / 0.487 |
| chb04 | loso_02 | 4002 | 5 | 5 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 56,758 | 0.672 / 0.651 |
| chb04 | loso_03 | 4003 | 4 | 6 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 3,137 | 0.784 / 0.751 |
| chb05 | loso_00 | 5000 | 4 | 7 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 2,856 | 0.859 / 0.821 |
| chb05 | loso_01 | 5001 | 4 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 1,217 | 0.885 / 0.848 |
| chb05 | loso_02 | 5002 | 4 | 7 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -3,691 | 0.891 / 0.882 |
| chb05 | loso_03 | 5003 | 4 | 7 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 1,833 | 0.859 / 0.815 |
| chb05 | loso_04 | 5004 | 3 | 7 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -2,199 | 0.942 / 0.932 |
| chb06 | loso_00 | 6000 | 3 | 7 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 11,809 | 0.511 / 0.364 |
| chb06 | loso_01 | 6001 | 3 | 7 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 32,981 | 0.530 / 0.327 |
| chb06 | loso_02 | 6002 | 3 | 7 | 7 | 7 | 0.00% / 0.04% / 0.00% / 0.00% | 30,784 | 0.392 / 0.301 |
| chb06 | loso_03 | 6003 | 3 | 6 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 21,909 | 0.734 / 0.556 |
| chb06 | loso_04 | 6004 | 3 | 6 | 8 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 32,884 | 0.532 / 0.496 |
| chb06 | loso_05 | 6005 | 3 | 6 | 8 | 8 | 0.00% / 0.04% / 0.00% / 0.00% | 21,772 | 0.575 / 0.493 |
| chb06 | loso_06 | 6006 | 3 | 6 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 29,037 | 0.474 / 0.491 |
| chb06 | loso_07 | 6007 | 3 | 6 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 49,394 | 0.463 / 0.454 |
| chb06 | loso_08 | 6008 | 3 | 7 | 6 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 21,135 | 0.585 / 0.572 |
| chb06 | loso_09 | 6009 | 3 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 25,848 | 0.550 / 0.432 |
| chb07 | loso_00 | 7000 | 3 | 7 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -27,631 | 0.914 / 0.896 |
| chb07 | loso_01 | 7001 | 4 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -23,131 | 0.673 / 0.637 |
| chb07 | loso_02 | 7002 | 4 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -11,306 | 0.841 / 0.793 |
| chb09 | loso_00 | 9000 | 4 | 5 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 1,136 | 0.477 / 0.440 |
| chb09 | loso_01 | 9001 | 4 | 5 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 9,589 | 0.496 / 0.485 |
| chb09 | loso_02 | 9002 | 3 | 6 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 28,886 | 0.670 / 0.586 |
| chb09 | loso_03 | 9003 | 4 | 5 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 5,475 | 0.694 / 0.659 |
| chb10 | loso_00 | 10000 | 2 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -152,638 | 0.941 / 0.942 |
| chb10 | loso_01 | 10001 | 3 | 6 | 6 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 13,938 | 0.748 / 0.721 |
| chb10 | loso_02 | 10002 | 3 | 5 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 12,836 | 0.877 / 0.786 |
| chb10 | loso_03 | 10003 | 3 | 5 | 8 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 8,472 | 0.709 / 0.700 |
| chb10 | loso_04 | 10004 | 3 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 9,759 | 0.710 / 0.682 |
| chb10 | loso_05 | 10005 | 3 | 5 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 9,463 | 0.632 / 0.606 |
| chb13 | loso_00 | 13000 | 4 | 6 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 26,019 | 0.995 / 0.995 |
| chb13 | loso_01 | 13001 | 3 | 6 | 6 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | -10,712 | 0.949 / 0.953 |
| chb13 | loso_02 | 13002 | 3 | 7 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 52,710 | 0.708 / 0.680 |
| chb13 | loso_03 | 13003 | 3 | 7 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 85,941 | 0.555 / 0.593 |
| chb13 | loso_04 | 13004 | 3 | 5 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 36,593 | 0.903 / 0.909 |
| chb14 | loso_00 | 14000 | 3 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 22,074 | 0.629 / 0.619 |
| chb14 | loso_01 | 14001 | 3 | 5 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 12,385 | 0.577 / 0.568 |
| chb14 | loso_02 | 14002 | 3 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 13,810 | 0.598 / 0.597 |
| chb14 | loso_03 | 14003 | 3 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 12,822 | 0.619 / 0.621 |
| chb14 | loso_04 | 14004 | 3 | 7 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 7,421 | 0.723 / 0.705 |
| chb14 | loso_05 | 14005 | 3 | 6 | 8 | 6 | 0.11% / 0.00% / 0.00% / 0.00% | -1,406 | 0.702 / 0.698 |
| chb17 | loso_00 | 17000 | 3 | 6 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -41,951 | 0.528 / 0.579 |
| chb17 | loso_01 | 17001 | 3 | 6 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 33,220 | 0.612 / 0.540 |
| chb17 | loso_02 | 17002 | 3 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -99,725 | 1.000 / 1.000 |
| chb18 | loso_00 | 18000 | 3 | 6 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -35,076 | 0.996 / 0.996 |
| chb18 | loso_01 | 18001 | 3 | 5 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 17,101 | 0.997 / 0.997 |
| chb18 | loso_02 | 18002 | 3 | 6 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 11,978 | 0.985 / 0.972 |
| chb18 | loso_03 | 18003 | 3 | 5 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 4,882 | 0.862 / 0.841 |
| chb20 | loso_00 | 20000 | 3 | 7 | 7 | 7 | 0.00% / 0.04% / 0.00% / 1.56% | 80,416 | 0.924 / 0.908 |
| chb20 | loso_01 | 20001 | 3 | 7 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 33,905 | 0.974 / 0.972 |
| chb20 | loso_02 | 20002 | 3 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 38,074 | 0.968 / 0.956 |
| chb20 | loso_03 | 20003 | 3 | 6 | 7 | 8 | 0.00% / 0.00% / 0.00% / 0.00% | 20,970 | 0.933 / 0.904 |
| chb20 | loso_04 | 20004 | 2 | 7 | 8 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -38,826 | 1.000 / 1.000 |
| chb21 | loso_00 | 21000 | 4 | 5 | 8 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -11,817 | 0.980 / 0.974 |
| chb21 | loso_01 | 21001 | 3 | 6 | 8 | 6 | 0.00% / 0.04% / 0.00% / 0.00% | 23,734 | 0.822 / 0.818 |
| chb21 | loso_02 | 21002 | 3 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 26,688 | 0.784 / 0.777 |
| chb21 | loso_03 | 21003 | 3 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | 1,449 | 0.886 / 0.882 |
| chb23 | loso_00 | 23000 | 3 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -1,159 | 0.986 / 0.987 |
| chb23 | loso_01 | 23001 | 3 | 6 | 7 | 6 | 0.00% / 0.00% / 0.00% / 0.00% | -1,662 | 0.993 / 0.992 |
| chb23 | loso_02 | 23002 | 3 | 6 | 6 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | 3,291 | 0.992 / 0.991 |
| chb23 | loso_03 | 23003 | 3 | 6 | 7 | 7 | 0.00% / 0.00% / 0.00% / 0.00% | -2,584 | 0.991 / 0.990 |
