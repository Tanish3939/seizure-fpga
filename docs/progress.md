# Progress

Each phase's task list is copied here when the phase starts and ticked as work lands (CLAUDE.md). A gate passes only by running its command (SPEC.md, Part C). Every pass is logged below with the date, git hash and command.

## Gate log

| Phase | Date | Git hash | Command | Result |
|---|---|---|---|---|
| 0 | 2026-12-07 | `b3e8704` | `make setup && make test` on a fresh `git clone` (macOS arm64) | Passed: 280 tests, exit 0. CI not run yet: the repository has no GitHub remote (HUMAN). |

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
- [ ] CI green: needs the repository pushed to GitHub (HUMAN)
