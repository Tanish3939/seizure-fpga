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

# Phase 7: the seizure_accel IP. Vitis HLS runs only on Linux x86-64 (decisions D1, O1);
# `make hls-host` checks the same C code on any machine with a C++ compiler, against AMD's
# open-source ap_int headers pinned below and two stand-in headers (decisions D72).
HLS_PARAMS      := hw/hls/include/accel_params.h
HLS_TCL_PARAMS  := hw/build/hls_params.tcl
HLS_SOURCES     := $(wildcard hw/hls/src/*.cpp) hw/hls/include/accel_types.h $(HLS_PARAMS)
HLS_TB          := hw/hls/tb/tb_seizure_accel.cpp
HLS_HOST_SHIMS  := hw/hls/tb/host/hls_stream.h hw/hls/tb/host/ap_axi_sdata.h
HLS_SYNTH_STAMP := hw/build/hls_synth.stamp
HOST_TB         := hw/build/host/tb_seizure_accel
AP_TYPES_DIR    := hw/build/ext/HLS_arbitrary_Precision_Types
AP_TYPES_URL    := https://github.com/Xilinx/HLS_arbitrary_Precision_Types.git
AP_TYPES_REV    := 200a9aecaadf471592558540dc5a88256cbf880f
VITIS_HLS       ?= vitis_hls
CXX             ?= c++
# Task 7.9 acceptance: C simulation on the sample and three full sets, co-simulation on the
# sample and one. The full sets are not in git: copy vectors/ from the machine that made them.
CSIM_SETS       ?= vectors/sample vectors/chb06 vectors/chb07 vectors/chb23
COSIM_SETS      ?= vectors/sample vectors/chb07
HOST_SETS       ?= vectors/sample $(filter-out vectors/sample,$(patsubst %/meta.json,%,$(wildcard vectors/*/meta.json)))
HOST_CXXFLAGS   := -std=c++14 -O2 -Wall -Wextra -Wno-unknown-pragmas -Wno-unused-label \
                   -D__AP_INT_SPECIAL_H__ -D__AP_FIXED_SPECIAL_H__ \
                   -isystem hw/hls/tb/host -isystem $(AP_TYPES_DIR)/include -I hw/hls/include
# Vitis HLS runs in hw/build/ so that its logs land there; run_hls.tcl takes the root and
# steps from the environment.
HLS_RUN    = mkdir -p hw/build && cd hw/build && HLS_ROOT="$(CURDIR)" HLS_STEPS="$(1)" \
             HLS_SETS="$(2)" $(VITIS_HLS) -f "$(CURDIR)/hw/hls/run_hls.tcl"
# The testbench's log, then its match counts in <results>/hw/<step>.json for the final
# report (Task 10.5); the recipe keeps the simulation's exit status.
RECORD_SIM = cd "$(CURDIR)" && cat hw/build/$(1).log && $(RUN) python hw/scripts/record_sim.py \
             $(CFG_ARGS) --step $(1) --log hw/build/$(1).log --exit $(2) && exit $(2)
NEED_VITIS = @command -v $(VITIS_HLS) >/dev/null 2>&1 || { echo "make $(or $(MAKECMDGOALS),$@): \
needs Vitis HLS 2022.2 or 2023.1 ($(VITIS_HLS) on PATH), which runs on Linux x86-64 only \
(decisions D1, O1). Here, make hls-host runs the same C code on the vectors." >&2; exit 2; }
NEED_SETS  = @for d in $(1); do test -f "$$d/meta.json" || { echo "make $@: no vector set \
$$d: copy vectors/ from the machine that ran make vectors (only vectors/sample is in git)" >&2; \
exit 2; }; done

# Phase 8: the block design, the bitstream and their gate. Vivado runs on Linux x86-64 only
# (decisions D1, O1), in hw/build/ so that its logs land there. The scripts take the root and
# VIVADO_BOARD_REPO, a folder holding the PYNQ-Z2 board files, from the environment (D82).
# Vivado's reports and the overlay land in hw/build/out/; the overlay is copied to hw/build/,
# where make deploy takes it, only once the gate passes (D83).
VIVADO            ?= vivado
VIVADO_BOARD_REPO ?=
VIVADO_TCL_PARAMS := hw/build/vivado_params.tcl
OVERLAY           := hw/build/seizure_accel.bit hw/build/seizure_accel.hwh \
                     hw/build/seizure_accel.json
VIVADO_RUN  = mkdir -p hw/build && cd hw/build && VIVADO_ROOT="$(CURDIR)" \
              VIVADO_BOARD_REPO="$(if $(VIVADO_BOARD_REPO),$(abspath $(VIVADO_BOARD_REPO)))" \
              $(VIVADO) -mode batch -nojournal -log $(1).log -source "$(CURDIR)/hw/vivado/$(1).tcl"
NEED_VIVADO = @command -v $(VIVADO) >/dev/null 2>&1 || { echo "make $@: needs Vivado 2022.2 or \
2023.1 ($(VIVADO) on PATH), which runs on Linux x86-64 only (decisions D1, O1); \
docs/vivado_cloud_session.md runs it on a rented machine." >&2; exit 2; }

# Phase 9: the board. make deploy copies board/ (with fresh copies of the golden model in
# board/_golden/), the overlay, vector sets, exported streams and any PROFILES to
# <board.user>@$(BOARD):<board.deploy_dir> over SSH with keys (decisions D85).
BOARD_GOLDEN := $(addprefix src/seizure/golden/,arch.py blob.py cnn_int.py filter_fixed.py \
                fixed.py vectors.py) src/seizure/eval/alarms.py
DEPLOY_STAGE := hw/build/deploy
VECTOR_SETS  ?=
STREAMS      ?=
PROFILES     ?=
CASES        ?=
FOLD         ?=

.PHONY: help setup test lint data baseline filter-golden train train-report quant vectors \
        personalize \
        hls-params hls-host hls-csim hls-cosim ip hls-ip bitstream impl-check deploy \
        board-golden export-stream board-compare bench-host siena-data external-test report FORCE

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

hls-params: $(HLS_PARAMS) ## [Phase 7] Regenerate hw/hls/include/accel_params.h from the config

$(HLS_PARAMS): FORCE
	@$(RUN) python hw/scripts/gen_params.py $(CFG_ARGS) --out $@ --tcl $(HLS_TCL_PARAMS) \
		--vivado-tcl $(VIVADO_TCL_PARAMS)

hls-host: $(HOST_TB) ## [Phase 7] Host C check without Vitis: the IP's C code on every local vector set
	./$(HOST_TB) $(HOST_SETS) > hw/build/host.log 2>&1; s=$$?; $(call RECORD_SIM,host,$$s)

$(HOST_TB): $(HLS_SOURCES) $(HLS_TB) $(HLS_HOST_SHIMS) $(AP_TYPES_DIR)/include/ap_int.h
	@test "$$(git -C $(AP_TYPES_DIR) rev-parse HEAD)" = "$(AP_TYPES_REV)" || { \
		echo "make $@: $(AP_TYPES_DIR) is not at commit $(AP_TYPES_REV); delete it and rerun" >&2; \
		exit 2; }
	@mkdir -p $(@D)
	$(CXX) $(HOST_CXXFLAGS) $(filter %.cpp,$^) -o $@

$(AP_TYPES_DIR)/include/ap_int.h:
	@echo "Fetching AMD's ap_int headers (Apache-2.0) at commit $(AP_TYPES_REV)"
	@mkdir -p $(AP_TYPES_DIR)
	git -C $(AP_TYPES_DIR) init -q
	git -C $(AP_TYPES_DIR) fetch -q --depth 1 $(AP_TYPES_URL) $(AP_TYPES_REV)
	git -C $(AP_TYPES_DIR) checkout -q FETCH_HEAD

hls-csim: $(HLS_PARAMS) ## [Phase 7] HLS C simulation against the golden vectors (Linux, Vitis HLS)
	$(NEED_VITIS)
	$(call NEED_SETS,$(CSIM_SETS))
	$(call HLS_RUN,csim,$(CSIM_SETS)) > "$(CURDIR)/hw/build/csim.log" 2>&1; s=$$?; $(call RECORD_SIM,csim,$$s)

hls-cosim: $(HLS_PARAMS) ## [Phase 7] Synthesis, its budget check, then RTL co-simulation (Vitis HLS)
	$(NEED_VITIS)
	$(call NEED_SETS,$(COSIM_SETS))
	@$(MAKE) --no-print-directory $(HLS_SYNTH_STAMP)
	$(RUN) python hw/scripts/check_hls_report.py $(CFG_ARGS)
	$(call HLS_RUN,cosim,$(COSIM_SETS)) > "$(CURDIR)/hw/build/cosim.log" 2>&1; s=$$?; $(call RECORD_SIM,cosim,$$s)

# Synthesis, rerun only when a source, the parameters (so the config) or the script changes.
$(HLS_SYNTH_STAMP): $(HLS_SOURCES) hw/hls/run_hls.tcl
	$(NEED_VITIS)
	$(call HLS_RUN,synth,)
	@touch $@

ip: $(HLS_PARAMS) ## [Phase 7] Export the seizure_accel IP to hw/build/ip/ (Vitis HLS)
	$(NEED_VITIS)
	@$(MAKE) --no-print-directory $(HLS_SYNTH_STAMP)
	$(call HLS_RUN,export,)

hls-ip: ip ## [Phase 7] Same as ip (Part C of the spec calls it hls-ip)

bitstream: $(HLS_PARAMS) ## [Phase 8] Block design, implementation, gate, then .bit and .hwh (Vivado)
	$(NEED_VIVADO)
	@test -f hw/build/ip/component.xml || { echo "make $@: no exported IP in hw/build/ip/: \
run make ip (Phase 7) first" >&2; exit 2; }
	rm -rf hw/build/out $(OVERLAY)
	$(call VIVADO_RUN,build_bd)
	$(call VIVADO_RUN,build_bitstream)
	$(RUN) python hw/scripts/gen_params.py $(CFG_ARGS) --out $(HLS_PARAMS) \
		--overlay-json hw/build/out/seizure_accel.json
	@$(MAKE) --no-print-directory impl-check

impl-check: ## [Phase 8] Gate on hw/build/out/, then copy the overlay to hw/build/ if it passes
	$(RUN) python hw/scripts/check_impl.py $(CFG_ARGS)
	cp hw/build/out/seizure_accel.bit hw/build/out/seizure_accel.hwh \
		hw/build/out/seizure_accel.json hw/build/

board-golden: ## [Phase 9] Copy the golden model into board/_golden/
	cp $(BOARD_GOLDEN) board/_golden/

deploy: board-golden ## [Phase 9] Copy board/, the overlay, vectors and streams to the board (BOARD=<ip>)
	$(SEIZURE) deploy-manifest $(CFG_ARGS) --out $(DEPLOY_STAGE) $(if $(BOARD),--board $(BOARD)) \
	  $(foreach v,$(VECTOR_SETS),--vectors $(v)) $(foreach v,$(STREAMS),--stream $(v)) \
	  $(foreach v,$(PROFILES),--profile $(v))
	bash hw/scripts/deploy.sh push $(DEPLOY_STAGE)/manifest.tsv

export-stream: ## [Phase 9] Write test streams for the board (CASES=chb01,chb02 FOLD=0)
	$(SEIZURE) export-stream $(CFG_ARGS) $(if $(CASES),--cases $(CASES)) $(if $(FOLD),--fold $(FOLD))

board-compare: ## [Phase 9] Pull the board's results (BOARD=<ip>) and compare them with the host's
	$(SEIZURE) board-compare $(CFG_ARGS) $(if $(BOARD),--board $(BOARD))

bench-host: ## [Phase 10] Time the FP32 model on this PC, for reference beside the board's numbers
	$(SEIZURE) bench-host $(CFG_ARGS)

siena-data: ## [Phase 10] Download Siena (20.3 GB) to paths.raw_siena, checked against its SHA256SUMS
	$(SEIZURE) download $(CFG_ARGS) --set data.dataset=siena

external-test: ## [Phase 10] The one Siena test (R7): from the commit tagged frozen-v1, on a clean tree
	$(SEIZURE) external-test $(CFG_ARGS)

report: ## [Phase 10] The final report from results files (CONFIG: the chosen run's), and the Phase 2, 5 and 6 reports
	$(SEIZURE) report $(CFG_ARGS)

FORCE:
