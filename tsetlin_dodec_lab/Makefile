# Portable C99 Makefile for tsetlin_dodec_lab (macOS Apple Silicon/Intel & Linux)
CC     ?= cc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Werror

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT := dylib
  SHLIB_FLAG := -dynamiclib
  ifeq ($(UNAME_M),arm64)
    NEON_FLAGS := -march=armv8.2-a+dotprod
  endif
else
  SHLIB_EXT := so
  SHLIB_FLAG := -shared -fPIC
endif

LIB2I := libquant2i.$(SHLIB_EXT)
BINS  := bench1_kv_sidecar bench2_hodge_tsetlin_so3 bench3_so3_nonlinear_ta bench4_600cell_quant bench5_2i_quant_audit bench7_neon_2i_gemv

.PHONY: all lib run run34 run5 run6 run7 run67 verify clean

all: $(BINS) $(LIB2I)

lib: $(LIB2I)

$(LIB2I): libquant2i.c
	$(CC) $(CFLAGS) $(SHLIB_FLAG) -o $@ $< -lm

bench1_kv_sidecar: bench1_kv_sidecar.c
	$(CC) $(CFLAGS) -o $@ $<

bench2_hodge_tsetlin_so3: bench2_hodge_tsetlin_so3.c
	$(CC) $(CFLAGS) -o $@ $< -lm

bench3_so3_nonlinear_ta: bench3_so3_nonlinear_ta.c
	$(CC) $(CFLAGS) -o $@ $< -lm

bench4_600cell_quant: bench4_600cell_quant.c
	$(CC) $(CFLAGS) -o $@ $< -lm

bench5_2i_quant_audit: bench5_2i_quant_audit.c
	$(CC) $(CFLAGS) -o $@ $< -lm

bench7_neon_2i_gemv: bench7_neon_2i_gemv.c
	$(CC) $(CFLAGS) $(NEON_FLAGS) -pthread -o $@ $< -lm

verify: bench3_so3_nonlinear_ta bench4_600cell_quant bench5_2i_quant_audit bench7_neon_2i_gemv $(LIB2I)
	./bench3_so3_nonlinear_ta --verify
	./bench4_600cell_quant --verify
	./bench5_2i_quant_audit --verify
	python3 bench6_real_weights.py --verify
	./bench7_neon_2i_gemv --verify

run34: bench3_so3_nonlinear_ta bench4_600cell_quant
	./bench3_so3_nonlinear_ta
	./bench4_600cell_quant

run5: bench5_2i_quant_audit
	./bench5_2i_quant_audit

run6: $(LIB2I)
	python3 bench6_real_weights.py

run7: bench7_neon_2i_gemv
	./bench7_neon_2i_gemv

run67: run6 run7

run: all
	./bench1_kv_sidecar
	./bench2_hodge_tsetlin_so3
	./bench3_so3_nonlinear_ta
	./bench4_600cell_quant
	./bench5_2i_quant_audit
	python3 bench6_real_weights.py
	./bench7_neon_2i_gemv

clean:
	rm -f $(BINS) libquant2i.so libquant2i.dylib
