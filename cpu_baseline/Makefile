# The C baseline (SPEC.md, Task 10.1): a plain C99 port of the integer golden model.
#
#   make -C cpu_baseline test     build, then compare every vector set exactly
#   make -C cpu_baseline          build only
#
# On the PYNQ-Z2 (armv7l) it builds with gcc -O3 -mcpu=cortex-a9 -mfpu=neon; elsewhere
# with the system C compiler at -O3. accel_params.h, the variant and number formats the
# IP is built with, comes from hw/hls/include/ (written from the config by
# hw/scripts/gen_params.py); `make deploy` copies it to the same place on the board.
#
# VECTORS is the folder of vector sets; every subfolder with a profile.bin is tested.
# JSON=<file> also writes the counts as JSON.

MACHINE := $(shell uname -m)
ifeq ($(MACHINE),armv7l)
  CC := gcc
  CPU_FLAGS := -mcpu=cortex-a9 -mfpu=neon
endif

OPT     ?= -O3
CFLAGS  += $(OPT) $(CPU_FLAGS) -std=c99 -Wall -Wextra -pedantic
PARAMS  ?= ../hw/hls/include
VECTORS ?= ../vectors
BUILD   ?= build
JSON    ?=

SETS := $(patsubst %/profile.bin,%,$(wildcard $(VECTORS)/*/profile.bin))

.PHONY: all test clean
all: $(BUILD)/cnn_int

$(BUILD)/cnn_int: cnn_int.c $(PARAMS)/accel_params.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -I$(PARAMS) -o $@ cnn_int.c

test: $(BUILD)/cnn_int
	@test -n "$(SETS)" || { echo "no vector sets under $(VECTORS)" >&2; exit 2; }
	$(BUILD)/cnn_int test $(if $(JSON),--json $(JSON)) $(SETS)

clean:
	rm -rf $(BUILD)
