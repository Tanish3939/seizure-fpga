# Single entry point for the project (SPEC.md, "Toolchain and environment").
# Every phase fills in its targets here. A target whose phase has not landed yet
# stops with exit status 3, so a gate can never pass by accident.
#
#   make setup                       # once per clone
#   make test                        # host tests, in parallel
#   make train CONFIG=configs/experiments/ch8.yaml SET="train.epochs_fp32=5" JOBS=8
#   make train-report TRAIN_RUNS="configs/experiments/model_v0.yaml configs/default.yaml"

SHELL := /bin/bash
.DEFAULT_GOAL := help

UV     ?= uv
CONFIG ?= configs/default.yaml
SET    ?=
BOARD  ?=
JOBS   ?=
TRAIN_RUNS ?=

RUN      := $(UV) run --locked
SEIZURE  := $(RUN) seizure
CFG_ARGS  = --config $(CONFIG) $(foreach s,$(SET),--set $(s))
JOBS_ARGS = $(if $(JOBS),--jobs $(JOBS))
NOT_YET   = @echo "make $@: not implemented yet; Phase $(1) builds it (see SPEC.md)." >&2; exit 3

.PHONY: help setup test lint data baseline filter-golden train train-report quant vectors \
        personalize \
        hls-csim hls-cosim ip hls-ip bitstream deploy report

help: ## List targets and the phase that builds each one
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup: ## [Phase 0] Create the uv environment and install the pre-commit hooks
	$(UV) sync --locked
	$(RUN) pre-commit install

test: ## [Phase 0] Run all host tests in parallel (board and vivado markers excluded)
	$(RUN) pytest -n auto --dist loadgroup -m "not board and not vivado"

lint: ## [Phase 0] Ruff lint and format check (the pre-commit hooks run the same)
	$(RUN) ruff check .
	$(RUN) ruff format --check .

data: ## [Phase 1] Download CHB-MIT, build timelines, windows and splits
	$(SEIZURE) download $(CFG_ARGS)
	$(SEIZURE) build-data $(CFG_ARGS)

baseline: ## [Phase 2] Train and evaluate the band-power baseline
	$(SEIZURE) baseline $(CFG_ARGS)

filter-golden: ## [Phase 3] Build filter coefficients and the filtered int16 cache
	$(SEIZURE) filter-golden $(CFG_ARGS)

train: ## [Phase 4] Train FP32 CNNs per patient with leave-one-seizure-out
	$(SEIZURE) train $(CFG_ARGS) $(JOBS_ARGS)

train-report: ## [Phase 4] Choose the variant on validation data, then write the Phase 4 report
	$(SEIZURE) train-report $(CFG_ARGS) $(foreach r,$(TRAIN_RUNS),--run $(r))

quant: ## [Phase 5] Run QAT, export INT8 profiles, write the quantisation report
	$(SEIZURE) quant $(CFG_ARGS) $(JOBS_ARGS)

vectors: ## [Phase 5] Write golden test vectors for HLS and the board
	$(SEIZURE) vectors $(CFG_ARGS)

personalize: ## [Phase 6] Build base and per-patient profiles, write the personalisation report
	$(SEIZURE) personalize $(CFG_ARGS) $(JOBS_ARGS)

hls-csim: ## [Phase 7] HLS C simulation against the golden vectors
	$(call NOT_YET,7)

hls-cosim: ## [Phase 7] HLS RTL co-simulation
	$(call NOT_YET,7)

ip: ## [Phase 7] Export the seizure_accel IP to hw/build/ip/
	$(call NOT_YET,7)

hls-ip: ip ## [Phase 7] Same as ip (Part C of the spec calls it hls-ip)

bitstream: ## [Phase 8] Vivado block design, implementation, .bit and .hwh
	$(call NOT_YET,8)

deploy: ## [Phase 9] Copy board/, the overlay and profiles to the board (BOARD=<ip>)
	$(call NOT_YET,9)

report: ## [Phase 10] Regenerate every report from results files
	$(SEIZURE) report $(CFG_ARGS)
