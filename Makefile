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

SRC  := src/gq.c src/gguf.c src/team.c src/load.c src/forward.c src/dspark.c src/serve.c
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
TINY2 := tests/fixtures/tiny_e1024.gguf
IDS  := 5,17,300,42,7,99,1,250,511,3,64,128,200,13,77,400,2,8,16,32,64,333
IDS_LONG := $(shell seq -s, 1 330)

$(TINY):
	mkdir -p tests/fixtures && $(PYTHON) tools/ink2_tiny.py $@ --vocab 512

$(TINY2):
	mkdir -p tests/fixtures && $(PYTHON) tools/ink2_tiny.py $@ --vocab 512 --embd 1024 --seed 7

test: $(BIN)/test_gq $(BIN)/ink2 $(TINY) $(TINY2)
	$(BIN)/test_gq
	$(PYTHON) tools/ink2_ref.py $(TINY2) $(BUILD)/tiny2_ref --ids $(IDS) > /dev/null
	OMP_NUM_THREADS=1 $(BIN)/ink2 $(TINY2) --ids $(IDS) --gen 1 --all $(BUILD)/tiny2_t1 > /dev/null
	OMP_NUM_THREADS=5 INK_GROUPS=2 INK_EXPERT_Q8=0 $(BIN)/ink2 $(TINY2) --ids $(IDS) --gen 1 --all $(BUILD)/tiny2_g2 > /dev/null
	cmp $(BUILD)/tiny2_t1.all.f32 $(BUILD)/tiny2_g2.all.f32 && echo "E=1024: thread/group invariance bit-identical"
	OMP_NUM_THREADS=1 INK_TRUNK_Q8=1 INK_EXPERT_Q8=1 $(BIN)/ink2 $(TINY2) --ids $(IDS) --gen 1 --all $(BUILD)/tiny2_q8t1 > /dev/null
	OMP_NUM_THREADS=6 INK_GROUPS=3 INK_TRUNK_Q8=1 INK_EXPERT_Q8=1 $(BIN)/ink2 $(TINY2) --ids $(IDS) --gen 1 --all $(BUILD)/tiny2_q8g3 > /dev/null
	cmp $(BUILD)/tiny2_q8t1.all.f32 $(BUILD)/tiny2_q8g3.all.f32 && echo "int8 trunk+experts: thread/group invariance bit-identical"
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny2_q8g3.all.f32 $(BUILD)/tiny2_ref.all.f32 --vocab 512 | tail -1
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny2_g2.all.f32 $(BUILD)/tiny2_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -1
	$(PYTHON) tools/ink2_ref.py $(TINY) $(BUILD)/tiny_ref --ids $(IDS) > /dev/null
	OMP_NUM_THREADS=1 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_t1 > /dev/null
	OMP_NUM_THREADS=7 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_t7 > /dev/null
	OMP_NUM_THREADS=7 INK_GROUPS=3 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_g3 > /dev/null
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_t7.all.f32 && echo "thread-count invariance: bit-identical"
	cmp $(BUILD)/tiny_t1.all.f32 $(BUILD)/tiny_g3.all.f32 && echo "group-count invariance: bit-identical"
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_t7.all.f32 $(BUILD)/tiny_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -3
	OMP_NUM_THREADS=1 INK_ATT_CHUNK=3 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_c3t1 > /dev/null
	OMP_NUM_THREADS=7 INK_GROUPS=3 INK_ATT_CHUNK=3 $(BIN)/ink2 $(TINY) --ids $(IDS) --gen 1 --all $(BUILD)/tiny_c3g3 > /dev/null
	cmp $(BUILD)/tiny_c3t1.all.f32 $(BUILD)/tiny_c3g3.all.f32 && echo "attention chunks of 3: thread/group invariance bit-identical"
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_c3g3.all.f32 $(BUILD)/tiny_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -1
	OMP_NUM_THREADS=3 INK_ATT_CHUNK=1 $(BIN)/ink2 $(TINY) --ids $(IDS_LONG) --gen 1 --all $(BUILD)/tiny_long_c1t3 > /dev/null
	OMP_NUM_THREADS=7 INK_GROUPS=3 INK_ATT_CHUNK=1 $(BIN)/ink2 $(TINY) --ids $(IDS_LONG) --gen 1 --all $(BUILD)/tiny_long_c1g3 > /dev/null
	OMP_NUM_THREADS=7 INK_ATT_CHUNK=0 $(BIN)/ink2 $(TINY) --ids $(IDS_LONG) --gen 1 --all $(BUILD)/tiny_long_c0 > /dev/null
	cmp $(BUILD)/tiny_long_c1t3.all.f32 $(BUILD)/tiny_long_c1g3.all.f32 && echo "330 positions, widened chunks: thread/group invariance bit-identical"
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_long_c1g3.all.f32 $(BUILD)/tiny_long_c0.all.f32 --vocab 512 --tol-cos 0.99999 | tail -1
	$(PYTHON) tools/ink2_ref.py $(TINY) $(BUILD)/tiny_long_ref --ids $(IDS_LONG) > /dev/null
	$(PYTHON) tools/cmp_logits.py $(BUILD)/tiny_long_c1g3.all.f32 $(BUILD)/tiny_long_ref.all.f32 --vocab 512 --tol-cos 0.99999 | tail -1
	for T in 1 3 8; do OMP_NUM_THREADS=7 INK_GROUPS=3 INK_PREFILL_T=$$T $(BIN)/ink2 $(TINY) --ids $(IDS_LONG) --gen 1 --all $(BUILD)/tiny_long_T$$T > /dev/null || exit 1; done
	cmp $(BUILD)/tiny_long_T1.all.f32 $(BUILD)/tiny_long_T3.all.f32 && cmp $(BUILD)/tiny_long_T1.all.f32 $(BUILD)/tiny_long_T8.all.f32 && echo "multi-token sweeps (T = 1, 3, 8): bit-identical"
	for T in 1 5; do OMP_NUM_THREADS=6 INK_GROUPS=3 INK_TRUNK_Q8=1 INK_EXPERT_Q8=1 INK_PREFILL_T=$$T $(BIN)/ink2 $(TINY2) --ids $(IDS) --gen 1 --all $(BUILD)/tiny2_q8_T$$T > /dev/null || exit 1; done
	cmp $(BUILD)/tiny2_q8_T1.all.f32 $(BUILD)/tiny2_q8_T5.all.f32 && echo "int8, multi-token sweeps (T = 1, 5): bit-identical"
	@echo "make test: OK"

clean:
	rm -rf $(BUILD) $(BIN)

.PHONY: all test clean
