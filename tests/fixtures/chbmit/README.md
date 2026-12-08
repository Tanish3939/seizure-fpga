# CHB-MIT summary fixtures

Synthetic snippets in the formats of the CHB-MIT `chbNN-summary.txt` files, for
`tests/data/test_chbmit_summary.py` (SPEC.md, Task 1.2). The file names, times and
seizures are made up; no dataset content is copied (R14).

| File | Format it covers |
|---|---|
| `summary_unnumbered.txt` | `Seizure Start Time:` lines, two seizures in one file, an hour of 24, a time after midnight, a repeated channel name |
| `summary_numbered.txt` | `Seizure 1 Start Time:` lines with extra spaces, a single-digit hour, a `16+` file name |
| `summary_channels_changed.txt` | `Channels changed:` blocks, unused `-` slots, unipolar names |
| `summary_no_times.txt` | files with no start or end time (as in chb24) |
| `summary_numbering_slip.txt` | a seizure end numbered like the previous seizure (as in chb09_08) |
