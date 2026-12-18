# Portable C99 Makefile for tsetlin_dodec_lab (macOS Apple Silicon/Intel & Linux)
CC     ?= cc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Werror

BINS := bench1_kv_sidecar bench2_hodge_tsetlin_so3 bench3_so3_nonlinear_ta bench4_600cell_quant bench5_2i_quant_audit

.PHONY: all run run34 run5 verify clean

all: $(BINS)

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

verify: bench3_so3_nonlinear_ta bench4_600cell_quant bench5_2i_quant_audit
	./bench3_so3_nonlinear_ta --verify
	./bench4_600cell_quant --verify
	./bench5_2i_quant_audit --verify

run34: bench3_so3_nonlinear_ta bench4_600cell_quant
	./bench3_so3_nonlinear_ta
	./bench4_600cell_quant

run5: bench5_2i_quant_audit
	./bench5_2i_quant_audit

run: all
	./bench1_kv_sidecar
	./bench2_hodge_tsetlin_so3
	./bench3_so3_nonlinear_ta
	./bench4_600cell_quant
	./bench5_2i_quant_audit

clean:
	rm -f $(BINS)
