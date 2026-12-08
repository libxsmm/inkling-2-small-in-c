# Inkling-2-Small inference engine (C, OpenMP, AVX-512).
#
#   make            bin/ink2 (native ISA of the build host: build on the node type you run on)
#   make test       kernel + tiny-model tests (no real weights)
#   make clean
#
# BUILD/BIN select output dirs, e.g. make BUILD=build-gnr BIN=bin-gnr on the GNR node.
CC      ?= gcc
BUILD   ?= build
BIN     ?= bin
ARCH    ?= -march=native
PYTHON  ?= /data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin/python3
# -ffp-contract=off: FMA only where the code asks for it, so the bit-exact gates hold
CFLAGS  ?= -O3 $(ARCH) -fopenmp -ffp-contract=off -std=gnu11 -Wall -Wextra -Wno-unused-parameter -g
CPPFLAGS += -Isrc -Ithird_party
LDLIBS  += -fopenmp -lnuma -lm

SRC  := src/gq.c src/gguf.c src/team.c src/model.c
OBJ  := $(SRC:src/%.c=$(BUILD)/%.o)

all: $(BIN)/ink2

$(BUILD)/%.o: src/%.c src/*.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD)/test_%.o: tests/test_%.c src/*.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BIN)/ink2: $(BUILD)/main.o $(OBJ) | $(BIN)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BIN)/test_gq: $(BUILD)/test_gq.o $(OBJ) | $(BIN)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD) $(BIN):
	mkdir -p $@

TINY := tests/fixtures/tiny_v512.gguf
IDS  := 5,17,300,42,7,99,1,250,511,3,64,128,200,13,77,400,2,8,16,32,64,333

$(TINY):
	mkdir -p tests/fixtures && $(PYTHON) tools/ink2_tiny.py $@ --vocab 512

test: $(BIN)/test_gq $(BIN)/ink2 $(TINY)
	$(BIN)/test_gq
	$(PYTHON) tools/ink2_ref.py $(TINY) $(BUILD)/tiny_ref --ids $(IDS) > /dev/null
	OMP_NUM_THREADS=1 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_t1 > /dev/null
	OMP_NUM_THREADS=7 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_t7 > /dev/null
	OMP_NUM_THREADS=7 INK_GROUPS=3 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_g3 > /dev/null
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_t7.all.f32 && echo "thread-count invariance: bit-identical"
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_g3.all.f32 && echo "group-count invariance: bit-identical"
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_t7.all.f32 $(BUILD)/tiny_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -3
	@echo "make test: OK"

clean:
	rm -rf $(BUILD) $(BIN)

.PHONY: all test clean
