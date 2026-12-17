/*
 * bench1_kv_sidecar.c
 *
 * Pure-C99, zero-dependency, 0-FP-engine empirical benchmark of the
 * "Tsetlin-Dodec associative lattice" pitch vs. real steelman controls on
 * P overlapping "/teach" key-value pairs ("what is my ...?" -> value).
 *
 * Portable across macOS (Apple Silicon / Intel) and Linux:
 *   cc -O3 -std=c99 -Wall -Wextra -Werror -o bench1_kv_sidecar bench1_kv_sidecar.c
 *
 * Tests 5 query regimes at P in {20, 50, 100, 200}:
 *   1. Exact      : verbatim stored question
 *   2. Typo/Shift : apostrophes dropped + 1-char typo in attribute (breaks BPE alignment)
 *   3. Rephrase   : prefix swapped/dropped ("what is my" -> "tell me my" / "whats my" / "my")
 *   4. OW-New     : accuracy on 10% overwritten facts returning the NEW value
 *   5. OW-Keep    : accuracy on untouched 90% facts retaining their ORIGINAL value
 *
 * Note on readout fairness:
 *   - Model 2 (Char3-SimHash 1-NN CAM) stores and retrieves exact answer slots
 *     (billed at 64 B/slot = 32 B 256-bit key + 32 B raw answer buffer).
 *   - Models 1, 3, 4, 5 decode to a closed-set value ID (easier than open-ended
 *     multi-token LM decoding) and still use >= as much RAM as Model 2.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

#define MAX_P      200
#define MAX_VALS   240
#define MAX_STR    96
#define MAX_TOKS   16

/* -------------------------------------------------------------------------
 * Portable 0-FP integer helpers
 * ------------------------------------------------------------------------- */
static inline int popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (int)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static inline uint64_t fnv1a_bytes(const char *s, size_t n, uint64_t seed) {
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return splitmix64(h);
}

static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int hamming256(const uint64_t a[4], const uint64_t b[4]) {
    return popcnt64(a[0] ^ b[0]) + popcnt64(a[1] ^ b[1])
         + popcnt64(a[2] ^ b[2]) + popcnt64(a[3] ^ b[3]);
}

/* -------------------------------------------------------------------------
 * Dataset: 210 realistic, heavily overlapping "what is my ...?" pairs
 * ------------------------------------------------------------------------- */
typedef struct {
    char q_exact[MAX_STR];
    char q_typo[MAX_STR];
    char q_reph[MAX_STR];
    int  val_id;
    int  new_val_id;
    int  overwritten;
} Pair;

static const char *OWNERS[] = {
    "oldest brother's", "youngest sister's", "best friend's", "mom's", "dad's",
    "uncle's", "aunt's", "neighbor's", "coach's", "boss's",
    "cousin's", "teacher's", "grandma's", "grandpa's"
};
static const char *SLOTS[] = {
    "dog's name", "cat's name", "favorite food", "favorite color", "car model",
    "bike brand", "hometown", "birthday", "coffee order", "lucky number",
    "hobby", "job title", "phone code", "guitar brand", "favorite book"
};

static void make_typo(const char *src, char *dst, int idx) {
    /* Strip apostrophes, then inject 1-char typo (drop or swap) inside the last word-pair */
    char tmp[MAX_STR];
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 1 < MAX_STR; i++) {
        if (src[i] == '\'') continue;
        tmp[j++] = src[i];
    }
    tmp[j] = '\0';
    /* Target a position ~65% into the string (inside the distinguishing slot) */
    size_t pos = (j * 2) / 3;
    while (pos + 2 < j && !isalpha((unsigned char)tmp[pos])) pos++;
    if (pos + 2 < j && isalpha((unsigned char)tmp[pos]) && isalpha((unsigned char)tmp[pos + 1])) {
        if ((idx & 1) == 0) {
            /* Swap two adjacent characters */
            char c = tmp[pos];
            tmp[pos] = tmp[pos + 1];
            tmp[pos + 1] = c;
        } else {
            /* Drop one character (shifts BPE boundaries) */
            memmove(tmp + pos, tmp + pos + 1, j - pos);
        }
    }
    memcpy(dst, tmp, j + 1);
}

static void build_dataset(Pair *pairs, int P) {
    int n_own = (int)(sizeof(OWNERS) / sizeof(OWNERS[0]));
    int n_slt = (int)(sizeof(SLOTS) / sizeof(SLOTS[0]));
    int k = 0;
    for (int o = 0; o < n_own && k < P; o++) {
        for (int s = 0; s < n_slt && k < P; s++) {
            snprintf(pairs[k].q_exact, MAX_STR, "what is my %s %s?", OWNERS[o], SLOTS[s]);
            make_typo(pairs[k].q_exact, pairs[k].q_typo, k);
            const char *pfx = (k % 3 == 0) ? "tell me my" : ((k % 3 == 1) ? "whats my" : "my");
            snprintf(pairs[k].q_reph, MAX_STR, "%s %s %s", pfx, OWNERS[o], SLOTS[s]);
            pairs[k].val_id = k;
            pairs[k].new_val_id = -1;
            pairs[k].overwritten = 0;
            k++;
        }
    }
    int n_ow = P / 10;
    if (n_ow < 2) n_ow = 2;
    if (n_ow > MAX_VALS - P) n_ow = MAX_VALS - P;
    for (int i = 0; i < n_ow; i++) {
        int idx = (i * P) / n_ow;
        pairs[idx].overwritten = 1;
        pairs[idx].new_val_id = P + i;
    }
}

/* -------------------------------------------------------------------------
 * Pure-integer text encoders (zero hand-coded stopword lists, zero FP)
 * ------------------------------------------------------------------------- */
static void normalize_lower(const char *s, char *out, size_t cap) {
    size_t j = 0;
    for (size_t i = 0; s[i] && j + 1 < cap; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalnum(c) || c == '\'' || c == ' ') {
            out[j++] = (char)tolower(c);
        }
    }
    out[j] = '\0';
}

static int tokenize_words(const char *s, uint64_t *toks, int max_toks) {
    char buf[MAX_STR];
    normalize_lower(s, buf, sizeof(buf));
    int n = 0;
    size_t i = 0;
    while (buf[i] && n < max_toks) {
        while (buf[i] == ' ') i++;
        if (!buf[i]) break;
        size_t st = i;
        while (buf[i] && buf[i] != ' ') i++;
        toks[n++] = fnv1a_bytes(buf + st, i - st, 0x123456789ABCDEF0ULL);
    }
    return n;
}

/* Alignment-free 256-bit char 3-gram bipolar SimHash (zero stopword lists!) */
static void encode_char3_simhash256(const char *s, uint64_t out[4], uint64_t seed) {
    char buf[MAX_STR + 4];
    char norm[MAX_STR];
    normalize_lower(s, norm, sizeof(norm));
    snprintf(buf, sizeof(buf), " %s ", norm);
    size_t len = strlen(buf);
    int16_t acc[256];
    memset(acc, 0, sizeof(acc));
    for (size_t i = 0; i + 3 <= len; i++) {
        uint64_t h0 = fnv1a_bytes(buf + i, 3, seed ^ 0xA0ULL);
        uint64_t h1 = splitmix64(h0 ^ 0xB1ULL);
        uint64_t h2 = splitmix64(h1 ^ 0xC2ULL);
        uint64_t h3 = splitmix64(h2 ^ 0xD3ULL);
        uint64_t hw[4] = {h0, h1, h2, h3};
        for (int w = 0; w < 4; w++) {
            uint64_t m = hw[w];
            for (int b = 0; b < 64; b++) {
                acc[w * 64 + b] += (int16_t)(((m >> b) & 1ULL) ? 1 : -1);
            }
        }
    }
    for (int w = 0; w < 4; w++) {
        uint64_t v = 0;
        for (int b = 0; b < 64; b++) {
            if (acc[w * 64 + b] >= 0) v |= (1ULL << b);
        }
        out[w] = v;
    }
}

/* Literally-pitched 64-bit token-pair XNOR binding encoder */
static uint64_t encode_token_xnor64(const char *s, uint64_t seed) {
    uint64_t toks[MAX_TOKS];
    int n = tokenize_words(s, toks, MAX_TOKS);
    if (n == 0) return seed;
    int16_t acc[64];
    memset(acc, 0, sizeof(acc));
    for (int i = 0; i + 1 < n; i++) {
        uint64_t a = splitmix64(toks[i] ^ seed);
        uint64_t b = splitmix64(toks[i + 1] ^ seed ^ 0x5555555555555555ULL);
        uint64_t bound = ~(a ^ b); /* exact bipolar XNOR */
        for (int bit = 0; bit < 64; bit++) {
            acc[bit] += (int16_t)(((bound >> bit) & 1ULL) ? 1 : -1);
        }
    }
    uint64_t out = 0;
    for (int bit = 0; bit < 64; bit++) {
        if (acc[bit] >= 0) out |= (1ULL << bit);
    }
    return out;
}

/* =========================================================================
 * MODEL 1a / 1b: Shared-Weight Linear Readout (SemFreq-style online update)
 * ========================================================================= */
#define LIN_DIM 256
typedef struct {
    int16_t W[MAX_VALS][LIN_DIM];
    int32_t b[MAX_VALS];
    int     suffix_only;
    int     n_vals;
} SharedLinear;

static void lin_init(SharedLinear *m, int suffix_only, int n_vals) {
    memset(m, 0, sizeof(*m));
    m->suffix_only = suffix_only;
    m->n_vals = n_vals;
}

static size_t lin_bytes(const SharedLinear *m) {
    return (size_t)m->n_vals * (LIN_DIM * sizeof(int16_t) + sizeof(int32_t));
}

static int lin_extract_feats(const SharedLinear *m, const char *q, int *idx, int cap) {
    int n = 0;
    /* Shared "CP-1:" separator token always active (exact CP-2 trigger) */
    idx[n++] = 0;
    idx[n++] = 1;
    if (m->suffix_only) {
        /* CP-2 H0-H3 / shallow SemFreq only sees t-1, t-2, t-3 right before answer */
        uint64_t toks[MAX_TOKS];
        int nt = tokenize_words(q, toks, MAX_TOKS);
        if (nt > 0 && n < cap) idx[n++] = 2 + (int)(toks[nt - 1] % (LIN_DIM - 2));
        if (nt > 1 && n < cap) idx[n++] = 2 + (int)(toks[nt - 2] % (LIN_DIM - 2));
        return n;
    }
    uint64_t toks[MAX_TOKS];
    int nt = tokenize_words(q, toks, MAX_TOKS);
    for (int i = 0; i < nt && n < cap; i++) {
        idx[n++] = 2 + (int)(toks[i] % (LIN_DIM - 2));
    }
    return n;
}

static int lin_query(const SharedLinear *m, const char *q) {
    int idx[32];
    int nf = lin_extract_feats(m, q, idx, 32);
    int best_c = 0;
    int32_t best_s = INT32_MIN;
    for (int c = 0; c < m->n_vals; c++) {
        int32_t s = m->b[c];
        for (int i = 0; i < nf; i++) s += m->W[c][idx[i]];
        if (s > best_s) { best_s = s; best_c = c; }
    }
    return best_c;
}

static void lin_write(SharedLinear *m, const char *q, int y) {
    int idx[32];
    int nf = lin_extract_feats(m, q, idx, 32);
    /* 5 online perceptron/SGD passes (matches CP-2 /teach passes=5) */
    for (int pass = 0; pass < 5; pass++) {
        int pred = lin_query(m, q);
        if (pred != y) {
            m->b[y] += 16;
            m->b[pred] -= 16;
            for (int i = 0; i < nf; i++) {
                m->W[y][idx[i]] = (int16_t)clamp_i32(m->W[y][idx[i]] + 16, -2048, 2048);
                m->W[pred][idx[i]] = (int16_t)clamp_i32(m->W[pred][idx[i]] - 16, -2048, 2048);
            }
        }
    }
}

/* =========================================================================
 * MODEL 2: 256-bit Char3-SimHash POPCNT 1-NN CAM (Steelman!)
 * ========================================================================= */
typedef struct {
    uint64_t key[MAX_P][4];
    int      val[MAX_P];
    int      count;
    uint64_t seed;
} SimHashCAM;

static void cam_init(SimHashCAM *m, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->seed = seed;
}

static size_t cam_bytes(const SimHashCAM *m) {
    /* 32 B 256-bit key + 32 B raw answer string slot = 64 B/slot */
    return (size_t)m->count * 64u;
}

static void cam_write(SimHashCAM *m, const char *q, int y) {
    uint64_t k[4];
    encode_char3_simhash256(q, k, m->seed);
    /* Overwrite in-place if very close existing key (Hamming <= 20 / 256) */
    int best_i = -1, best_d = 21;
    for (int i = 0; i < m->count; i++) {
        int d = hamming256(k, m->key[i]);
        if (d < best_d) { best_d = d; best_i = i; }
    }
    if (best_i >= 0) {
        m->val[best_i] = y;
        memcpy(m->key[best_i], k, sizeof(k));
        return;
    }
    if (m->count < MAX_P) {
        memcpy(m->key[m->count], k, sizeof(k));
        m->val[m->count] = y;
        m->count++;
    }
}

static int cam_query(const SimHashCAM *m, const char *q) {
    uint64_t k[4];
    encode_char3_simhash256(q, k, m->seed);
    int best_i = 0, best_d = 1000;
    for (int i = 0; i < m->count; i++) {
        int d = hamming256(k, m->key[i]);
        if (d <= best_d) { best_d = d; best_i = i; }
    }
    return m->val[best_i];
}

/* =========================================================================
 * MODEL 3: Bipolar XOR + Delta-Rule (v30-style, undecayed, 8 x 64x64 int16)
 * ========================================================================= */
#define DM_H 8
#define DM_D 64
typedef struct {
    int32_t  S[DM_H][DM_D][DM_D]; /* Q8 fixed-point; billed as int16 = 64 KB */
    uint64_t val_cb[MAX_VALS][DM_H];
    int      n_vals;
    uint64_t seed;
} DeltaMemKV;

static void dm_init(DeltaMemKV *m, int n_vals, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->n_vals = n_vals;
    m->seed = seed;
    for (int v = 0; v < n_vals; v++) {
        for (int h = 0; h < DM_H; h++) {
            m->val_cb[v][h] = splitmix64(seed ^ ((uint64_t)v * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)h * 0xD1B54A32D192ED03ULL));
        }
    }
}

static size_t dm_bytes(void) {
    return (size_t)DM_H * DM_D * DM_D * sizeof(int16_t); /* 64 KB */
}

static inline uint64_t rotl64(uint64_t x, int r) {
    r &= 63;
    return r ? ((x << r) | (x >> (64 - r))) : x;
}

static void dm_keys(const DeltaMemKV *m, const char *q, uint64_t kh[DM_H]) {
    uint64_t sh[4];
    encode_char3_simhash256(q, sh, m->seed);
    for (int h = 0; h < DM_H; h++) {
        kh[h] = rotl64(sh[h & 3], h * 7 + 3) ^ rotl64(sh[(h + 1) & 3], h * 11 + 5);
    }
}

static void dm_write(DeltaMemKV *m, const char *q, int y) {
    uint64_t kh[DM_H];
    dm_keys(m, q, kh);
    for (int h = 0; h < DM_H; h++) {
        uint64_t k = kh[h];
        uint64_t v = m->val_cb[y][h];
        for (int r = 0; r < DM_D; r++) {
            int32_t dot = 0;
            for (int c = 0; c < DM_D; c++) {
                dot += ((k >> c) & 1ULL) ? m->S[h][r][c] : -m->S[h][r][c];
            }
            int32_t pred = dot >> 6; /* divide by DM_D = 64 */
            int32_t targ = ((v >> r) & 1ULL) ? 256 : -256;
            int32_t err = targ - pred;
            /* beta = 1 exact projection: S[r][c] += err * k[c] */
            for (int c = 0; c < DM_D; c++) {
                m->S[h][r][c] = clamp_i32(m->S[h][r][c] + (((k >> c) & 1ULL) ? err : -err), -32767, 32767);
            }
        }
    }
}

static int dm_query(const DeltaMemKV *m, const char *q) {
    uint64_t kh[DM_H];
    dm_keys(m, q, kh);
    uint64_t rec[DM_H];
    for (int h = 0; h < DM_H; h++) {
        uint64_t k = kh[h];
        uint64_t out = 0;
        for (int r = 0; r < DM_D; r++) {
            int32_t dot = 0;
            for (int c = 0; c < DM_D; c++) {
                dot += ((k >> c) & 1ULL) ? m->S[h][r][c] : -m->S[h][r][c];
            }
            if (dot >= 0) out |= (1ULL << r);
        }
        rec[h] = out;
    }
    int best_v = 0, best_d = 100000;
    for (int v = 0; v < m->n_vals; v++) {
        int d = 0;
        for (int h = 0; h < DM_H; h++) d += popcnt64(rec[h] ^ m->val_cb[v][h]);
        if (d < best_d) { best_d = d; best_v = v; }
    }
    return best_v;
}

/* =========================================================================
 * MODEL 4a / 4b: Flat Tsetlin-Clause KV (L<=2 vs L<=5, surprise-gated TA)
 * ========================================================================= */
#define TM_C   512
#define TM_LIT 512 /* 256 pos + 256 neg */
typedef struct {
    int8_t   ta[TM_C][TM_LIT]; /* >0 = Include, <=0 = Exclude */
    int8_t   W[TM_C][MAX_VALS];
    int      l_max;
    int      n_vals;
    uint64_t seed;
    uint64_t rng;
} FlatTMKV;

static void tm_init(FlatTMKV *m, int l_max, int n_vals, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->l_max = l_max;
    m->n_vals = n_vals;
    m->seed = seed;
    m->rng = splitmix64(seed ^ 0x777ULL);
    /* Initialize TAs near exclude boundary with fixed random l_max literals included */
    for (int c = 0; c < TM_C; c++) {
        for (int l = 0; l < TM_LIT; l++) m->ta[c][l] = -10;
        for (int k = 0; k < l_max; k++) {
            int l = (int)(xs64(&m->rng) % TM_LIT);
            m->ta[c][l] = 4;
        }
    }
}

static size_t tm_bytes(const FlatTMKV *m) {
    return (size_t)TM_C * ((size_t)m->l_max * sizeof(uint16_t) + (size_t)m->n_vals * sizeof(int8_t));
}

static void tm_eval_clauses(const FlatTMKV *m, const uint64_t sh[4], uint8_t fire[TM_C]) {
    for (int c = 0; c < TM_C; c++) {
        int ok = 1, inc = 0;
        for (int l = 0; l < TM_LIT; l++) {
            if (m->ta[c][l] > 0) {
                inc++;
                int b = l & 255;
                int bit = (int)((sh[b >> 6] >> (b & 63)) & 1ULL);
                int lit_val = (l < 256) ? bit : (1 - bit);
                if (!lit_val) { ok = 0; break; }
            }
        }
        fire[c] = (uint8_t)(ok && inc > 0);
    }
}

static int tm_query_sh(const FlatTMKV *m, const uint64_t sh[4], uint8_t fire[TM_C]) {
    tm_eval_clauses(m, sh, fire);
    int best_v = 0;
    int32_t best_s = INT32_MIN;
    for (int v = 0; v < m->n_vals; v++) {
        int32_t s = 0;
        for (int c = 0; c < TM_C; c++) {
            if (fire[c]) s += m->W[c][v];
        }
        if (s > best_s) { best_s = s; best_v = v; }
    }
    return best_v;
}

static int tm_query(const FlatTMKV *m, const char *q) {
    uint64_t sh[4];
    uint8_t fire[TM_C];
    encode_char3_simhash256(q, sh, m->seed);
    return tm_query_sh(m, sh, fire);
}

static void tm_write(FlatTMKV *m, const char *q, int y) {
    uint64_t sh[4];
    uint8_t fire[TM_C];
    encode_char3_simhash256(q, sh, m->seed);
    for (int pass = 0; pass < 5; pass++) {
        int pred = tm_query_sh(m, sh, fire);
        if (pred == y && pass > 0) break; /* surprise gate: skip if already predicted! */
        for (int c = 0; c < TM_C; c++) {
            if (fire[c]) {
                m->W[c][y] = (int8_t)clamp_i32(m->W[c][y] + 4, -127, 127);
                if (pred != y) {
                    m->W[c][pred] = (int8_t)clamp_i32(m->W[c][pred] - 4, -127, 127);
                }
                /* Type Ia/Ib sparse TA update */
                int inc = 0;
                for (int l = 0; l < TM_LIT; l++) if (m->ta[c][l] > 0) inc++;
                if (inc < m->l_max && (xs64(&m->rng) & 3ULL) == 0) {
                    int b = (int)(xs64(&m->rng) & 255ULL);
                    int bit = (int)((sh[b >> 6] >> (b & 63)) & 1ULL);
                    int l = bit ? b : (b + 256);
                    m->ta[c][l] = (int8_t)clamp_i32(m->ta[c][l] + 2, -64, 64);
                }
            } else if ((xs64(&m->rng) & 15ULL) == 0) {
                /* Type Ib: forget 1 included false literal on a non-firing clause */
                for (int l = 0; l < TM_LIT; l++) {
                    if (m->ta[c][l] > 0) {
                        int b = l & 255;
                        int bit = (int)((sh[b >> 6] >> (b & 63)) & 1ULL);
                        int lit_val = (l < 256) ? bit : (1 - bit);
                        if (!lit_val) {
                            m->ta[c][l] = (int8_t)clamp_i32(m->ta[c][l] - 2, -64, 64);
                            break;
                        }
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * MODEL 5a / 5b: Tsetlin-Dodec 5D Lattice (as pitched vs. steelmanned)
 *   - Exact 20-vertex, 12-pentagonal-face dodecahedron topology
 *   - 256-node 4x4x4x4 grid (or 5D-like) storing uint64_t[1] or [4] states
 *   - 5a: 12 pentagonal face 5-edge XNOR signatures (fixed random anchors, 64b)
 *   - 5b: flat 256-bit char3-SimHash top-k Kanerva SDM routing (no dodec faces)
 *   - POPCNT surprise gate + bitwise majority-vote readout
 * ========================================================================= */
static const int DODEC_FACES[12][5] = {
    {13,  4,  8,  0, 12}, { 5, 15, 14,  1,  9}, { 6, 13, 12,  2, 10},
    {15,  7, 11,  3, 14}, { 2, 12,  0, 16, 17}, {19, 18,  4, 13,  6},
    { 1, 14,  3, 17, 16}, {18, 19,  7, 15,  5}, { 8,  9,  1, 16,  0},
    {11, 10,  2, 17,  3}, { 4, 18,  5,  9,  8}, { 7, 19,  6, 10, 11}
};

#define TD_NODES 256
#define TD_K     8   /* sparse top-k neighborhood size for steelmanned variant */
typedef struct {
    uint64_t proto[TD_NODES][4];
    int16_t  mem[TD_NODES][64];   /* majority-vote bipolar accumulator per node */
    uint64_t val_cb[MAX_VALS];
    int      steelmanned;         /* 0 = pitched 64b token-XNOR + dodec faces; 1 = flat 256b char3 Kanerva top-k */
    int      n_vals;
    uint64_t seed;
} TsetlinDodecKV;

static void td_init(TsetlinDodecKV *m, int steelmanned, int n_vals, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->steelmanned = steelmanned;
    m->n_vals = n_vals;
    m->seed = seed;
    for (int n = 0; n < TD_NODES; n++) {
        for (int w = 0; w < 4; w++) {
            m->proto[n][w] = splitmix64(seed ^ ((uint64_t)n * 0x100000001B3ULL) ^ ((uint64_t)w * 0x9E3779B97F4A7C15ULL));
        }
    }
    for (int v = 0; v < n_vals; v++) {
        m->val_cb[v] = splitmix64(seed ^ 0xCAFEBABEULL ^ ((uint64_t)v * 0xBF58476D1CE4E5B9ULL));
    }
}

static size_t td_bytes(const TsetlinDodecKV *m) {
    size_t p_b = (size_t)TD_NODES * (m->steelmanned ? 32u : 8u);
    size_t m_b = (size_t)TD_NODES * 64u * sizeof(int16_t); /* 32 KB */
    return p_b + m_b;
}

static int td_route(const TsetlinDodecKV *m, const uint64_t sh[4], uint64_t x64, int active[TD_NODES]) {
    int na = 0;
    if (!m->steelmanned) {
        /* 12 pentagonal face 5-way AND clause activation over 20 dodecahedron vertices */
        uint32_t vbits = (uint32_t)(x64 & 0xFFFFFu);
        for (int f = 0; f < 12; f++) {
            /* Match face mask + XNOR edge signature against each node's 20-bit face anchor */
            for (int r = 0; r < TD_NODES / 12; r++) {
                int nd = f * (TD_NODES / 12) + r;
                uint32_t pbits = (uint32_t)(m->proto[nd][0] & 0xFFFFFu);
                int ok = 1;
                for (int k = 0; k < 5; k++) {
                    int vi = DODEC_FACES[f][k];
                    int vj = DODEC_FACES[f][(k + 1) % 5];
                    int edge_x = !(((vbits >> vi) ^ (vbits >> vj)) & 1u);
                    int edge_p = !(((pbits >> vi) ^ (pbits >> vj)) & 1u);
                    if (edge_x != edge_p) { ok = 0; break; }
                }
                if (ok) active[na++] = nd;
            }
        }
        return na;
    }
    /* Steelmanned: 256-bit char3-SimHash top-k sparse neighborhood routing (Kanerva SDM style) */
    int best_d[TD_K];
    int best_n[TD_K];
    for (int i = 0; i < TD_K; i++) { best_d[i] = 10000; best_n[i] = i; }
    for (int nd = 0; nd < TD_NODES; nd++) {
        int d = hamming256(sh, m->proto[nd]);
        if (d < best_d[TD_K - 1]) {
            int pos = TD_K - 1;
            while (pos > 0 && d < best_d[pos - 1]) {
                best_d[pos] = best_d[pos - 1];
                best_n[pos] = best_n[pos - 1];
                pos--;
            }
            best_d[pos] = d;
            best_n[pos] = nd;
        }
    }
    for (int i = 0; i < TD_K; i++) active[na++] = best_n[i];
    return na;
}

static uint64_t td_read_vec(const TsetlinDodecKV *m, const int active[TD_NODES], int na) {
    int32_t sum[64];
    memset(sum, 0, sizeof(sum));
    for (int i = 0; i < na; i++) {
        int nd = active[i];
        for (int b = 0; b < 64; b++) sum[b] += m->mem[nd][b];
    }
    uint64_t out = 0;
    for (int b = 0; b < 64; b++) if (sum[b] >= 0) out |= (1ULL << b);
    return out;
}

static void td_write(TsetlinDodecKV *m, const char *q, int y) {
    uint64_t sh[4] = {0, 0, 0, 0};
    uint64_t x64 = 0;
    if (m->steelmanned) encode_char3_simhash256(q, sh, m->seed);
    else                x64 = encode_token_xnor64(q, m->seed);
    int active[TD_NODES];
    int na = td_route(m, sh, x64, active);
    uint64_t pred = td_read_vec(m, active, na);
    uint64_t targ = m->val_cb[y];
    int surprise = popcnt64(pred ^ targ);
    if (surprise == 0 || na == 0) return; /* POPCNT surprise gate */
    for (int i = 0; i < na; i++) {
        int nd = active[i];
        for (int b = 0; b < 64; b++) {
            int tb = (int)((targ >> b) & 1ULL) ? 1 : -1;
            int pb = (int)((pred >> b) & 1ULL) ? 1 : -1;
            int step = (tb != pb) ? 4 : 1; /* stronger update on surprised bits */
            m->mem[nd][b] = (int16_t)clamp_i32(m->mem[nd][b] + tb * step, -127, 127);
        }
    }
}

static int td_query(const TsetlinDodecKV *m, const char *q) {
    uint64_t sh[4] = {0, 0, 0, 0};
    uint64_t x64 = 0;
    if (m->steelmanned) encode_char3_simhash256(q, sh, m->seed);
    else                x64 = encode_token_xnor64(q, m->seed);
    int active[TD_NODES];
    int na = td_route(m, sh, x64, active);
    uint64_t rec = td_read_vec(m, active, na);
    int best_v = 0, best_d = 1000;
    for (int v = 0; v < m->n_vals; v++) {
        int d = popcnt64(rec ^ m->val_cb[v]);
        if (d < best_d) { best_d = d; best_v = v; }
    }
    return best_v;
}

/* -------------------------------------------------------------------------
 * Benchmark runner (3 seeds)
 * ------------------------------------------------------------------------- */
typedef struct {
    double exact, typo, reph, ow_new, ow_keep;
    double us_w, us_q;
    double kb;
} Res;

static void eval_P(int P) {
    static Pair pairs[MAX_P];
    build_dataset(pairs, P);
    int n_ow = 0;
    for (int i = 0; i < P; i++) if (pairs[i].overwritten) n_ow++;
    int n_vals = P + n_ow;

    const char *names[8] = {
        "1a. Shared-Linear (CP-2 suffix)",
        "1b. Shared-Linear (full-Q bow)",
        "2.  Char3-SimHash 256b 1-NN CAM",
        "3.  Bipolar XOR + Delta (v30, 64KB)",
        "4a. Flat Tsetlin-KV (L<=2, 256b)",
        "4b. Flat Tsetlin-KV (L<=5, 256b)",
        "5a. Tsetlin-Dodec 64b (as pitched)",
        "5b. Flat Kanerva SDM 256b (top-k)"
    };
    Res acc[8];
    memset(acc, 0, sizeof(acc));
    const uint64_t seeds[3] = {42ULL, 108ULL, 777ULL};

    SharedLinear *sl = (SharedLinear *)malloc(sizeof(SharedLinear));
    SimHashCAM   *cm = (SimHashCAM *)malloc(sizeof(SimHashCAM));
    DeltaMemKV   *dm = (DeltaMemKV *)malloc(sizeof(DeltaMemKV));
    FlatTMKV     *tm = (FlatTMKV *)malloc(sizeof(FlatTMKV));
    TsetlinDodecKV *td = (TsetlinDodecKV *)malloc(sizeof(TsetlinDodecKV));

    for (int mi = 0; mi < 8; mi++) {
        for (int si = 0; si < 3; si++) {
            uint64_t sd = seeds[si];
            if (mi == 0) lin_init(sl, 1, n_vals);
            else if (mi == 1) lin_init(sl, 0, n_vals);
            else if (mi == 2) cam_init(cm, sd);
            else if (mi == 3) dm_init(dm, n_vals, sd);
            else if (mi == 4) tm_init(tm, 2, n_vals, sd);
            else if (mi == 5) tm_init(tm, 5, n_vals, sd);
            else if (mi == 6) td_init(td, 0, n_vals, sd);
            else td_init(td, 1, n_vals, sd);

            uint64_t t0 = now_ns();
            for (int i = 0; i < P; i++) {
                const char *q = pairs[i].q_exact;
                int y = pairs[i].val_id;
                if (mi <= 1) lin_write(sl, q, y);
                else if (mi == 2) cam_write(cm, q, y);
                else if (mi == 3) dm_write(dm, q, y);
                else if (mi <= 5) tm_write(tm, q, y);
                else td_write(td, q, y);
            }
            uint64_t t1 = now_ns();
            acc[mi].us_w += (double)(t1 - t0) / (1000.0 * P);

            int ok_e = 0, ok_t = 0, ok_r = 0;
            uint64_t q0 = now_ns();
            for (int i = 0; i < P; i++) {
                int pe, pt, pr;
                if (mi <= 1) { pe = lin_query(sl, pairs[i].q_exact); pt = lin_query(sl, pairs[i].q_typo); pr = lin_query(sl, pairs[i].q_reph); }
                else if (mi == 2) { pe = cam_query(cm, pairs[i].q_exact); pt = cam_query(cm, pairs[i].q_typo); pr = cam_query(cm, pairs[i].q_reph); }
                else if (mi == 3) { pe = dm_query(dm, pairs[i].q_exact); pt = dm_query(dm, pairs[i].q_typo); pr = dm_query(dm, pairs[i].q_reph); }
                else if (mi <= 5) { pe = tm_query(tm, pairs[i].q_exact); pt = tm_query(tm, pairs[i].q_typo); pr = tm_query(tm, pairs[i].q_reph); }
                else { pe = td_query(td, pairs[i].q_exact); pt = td_query(td, pairs[i].q_typo); pr = td_query(td, pairs[i].q_reph); }
                if (pe == pairs[i].val_id) ok_e++;
                if (pt == pairs[i].val_id) ok_t++;
                if (pr == pairs[i].val_id) ok_r++;
            }
            uint64_t q1 = now_ns();
            acc[mi].us_q += (double)(q1 - q0) / (1000.0 * 3.0 * P);
            acc[mi].exact += 100.0 * ok_e / P;
            acc[mi].typo  += 100.0 * ok_t / P;
            acc[mi].reph  += 100.0 * ok_r / P;

            /* Overwrite 10% of facts with brand-new values */
            for (int i = 0; i < P; i++) {
                if (!pairs[i].overwritten) continue;
                const char *q = pairs[i].q_exact;
                int y = pairs[i].new_val_id;
                if (mi <= 1) lin_write(sl, q, y);
                else if (mi == 2) cam_write(cm, q, y);
                else if (mi == 3) dm_write(dm, q, y);
                else if (mi <= 5) tm_write(tm, q, y);
                else td_write(td, q, y);
            }
            int ok_new = 0, ok_keep = 0, tot_keep = P - n_ow;
            for (int i = 0; i < P; i++) {
                int pe;
                if (mi <= 1) pe = lin_query(sl, pairs[i].q_exact);
                else if (mi == 2) pe = cam_query(cm, pairs[i].q_exact);
                else if (mi == 3) pe = dm_query(dm, pairs[i].q_exact);
                else if (mi <= 5) pe = tm_query(tm, pairs[i].q_exact);
                else pe = td_query(td, pairs[i].q_exact);
                if (pairs[i].overwritten) { if (pe == pairs[i].new_val_id) ok_new++; }
                else                      { if (pe == pairs[i].val_id) ok_keep++; }
            }
            acc[mi].ow_new  += 100.0 * ok_new / n_ow;
            acc[mi].ow_keep += 100.0 * ok_keep / tot_keep;

            size_t b = 0;
            if (mi <= 1) b = lin_bytes(sl);
            else if (mi == 2) b = cam_bytes(cm);
            else if (mi == 3) b = dm_bytes();
            else if (mi <= 5) b = tm_bytes(tm);
            else b = td_bytes(td);
            acc[mi].kb = (double)b / 1024.0;
        }
    }

    printf("\n=== P = %d overlapping \"what is my ...?\" pairs (10%% overwrite, 3-seed mean) ===\n", P);
    printf("%-36s | %6s | %6s | %6s | %6s | %6s | %7s | %7s | %7s\n",
           "Model", "KB", "Exact", "Typo", "Rephr", "OW-New", "OW-Keep", "us/wr", "us/qry");
    printf("-------------------------------------------------------------------------------------------------------------\n");
    for (int mi = 0; mi < 8; mi++) {
        Res *r = &acc[mi];
        printf("%-36s | %5.1fK | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %6.1f%% | %7.2f | %7.2f\n",
               names[mi], r->kb, r->exact / 3.0, r->typo / 3.0, r->reph / 3.0,
               r->ow_new / 3.0, r->ow_keep / 3.0, r->us_w / 3.0, r->us_q / 3.0);
    }

    free(sl); free(cm); free(dm); free(tm); free(td);
}

int main(void) {
    printf("BENCH 1: 100-Pair Overlapping + Typo KV Sidecar Kill-Test (Pure C99, 0-FP engine, 0 deps)\n");
    int Ps[4] = {20, 50, 100, 200};
    for (int i = 0; i < 4; i++) eval_P(Ps[i]);
    return 0;
}
