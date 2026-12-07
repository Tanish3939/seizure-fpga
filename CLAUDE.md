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
