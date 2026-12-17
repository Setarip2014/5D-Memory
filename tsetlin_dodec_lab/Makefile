# Portable C99 Makefile for tsetlin_dodec_lab (macOS Apple Silicon/Intel & Linux)
CC     ?= cc
CFLAGS := -O3 -std=c99 -Wall -Wextra -Werror

.PHONY: all run clean

all: bench1_kv_sidecar bench2_hodge_tsetlin_so3

bench1_kv_sidecar: bench1_kv_sidecar.c
	$(CC) $(CFLAGS) -o $@ $<

bench2_hodge_tsetlin_so3: bench2_hodge_tsetlin_so3.c
	$(CC) $(CFLAGS) -o $@ $< -lm

run: all
	./bench1_kv_sidecar
	./bench2_hodge_tsetlin_so3

clean:
	rm -f bench1_kv_sidecar bench2_hodge_tsetlin_so3
