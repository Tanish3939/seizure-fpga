# Siena seizure-list fixtures

`Seizures-list-PN01.txt` and `Seizures-list-PN12.txt` are copied unchanged from the
Siena Scalp EEG Database, version 1.0.0, on PhysioNet
(<https://physionet.org/content/siena-scalp-eeg/1.0.0/>). They are the two annotation
files that `tests/data/test_siena.py` checks by hand (SPEC.md, Task 10.4). Their SHA-256
digests match the release's `SHA256SUMS.txt`:

| File | SHA-256 |
|---|---|
| `Seizures-list-PN01.txt` | `ae2391ca9967e8e5fab20313f421cfa9e57a25fba0f781894026edd992ed916c` |
| `Seizures-list-PN12.txt` | `eeb788827cf12d293d3558f4649a615fb99508eed1dec17d919c8b38c1b64b7f` |

They are text only. No EEG recording is in git (R14, decision D91).

**Licence.** Creative Commons Attribution 4.0 International (CC BY 4.0,
<https://creativecommons.org/licenses/by/4.0/>). No changes were made.

**Credit.**

- Detti, P. (2020). Siena Scalp EEG Database (version 1.0.0). PhysioNet.
  <https://doi.org/10.13026/5d4a-j060>
- Detti, P., Vatti, G., Zabalo Manrique de Lara, G. EEG Synchronization Analysis for
  Seizure Prediction: A Study on Data of Noninvasive Recordings. *Processes* 2020,
  8(7), 846. <https://doi.org/10.3390/pr8070846>
- Goldberger, A., Amaral, L., Glass, L., Hausdorff, J., Ivanov, P. C., Mark, R., Mietus,
  J. E., Moody, G. B., Peng, C. K., Stanley, H. E. PhysioBank, PhysioToolkit, and
  PhysioNet: Components of a new research resource for complex physiologic signals.
  *Circulation* 101(23), e215–e220 (2000).

| File | What it covers |
|---|---|
| `Seizures-list-PN01.txt` | one file name and registration given once, before two seizures; `Start time:` without `Seizure`; a time with colons; a file name (`PN01.edf`) that is not the EDF file's (`PN01-1.edf`); a recording across midnight |
| `Seizures-list-PN12.txt` | a time with mixed separators (`16:13.23`); a seizure without registration lines in a file already listed; trailing spaces; `Seizure end time:` with no space after the colon |
