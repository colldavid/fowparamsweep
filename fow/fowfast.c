/* Compiled core of the FoW belief tracker: branch every candidate board by
 * every opponent pseudo-legal move, reject children inconsistent with the
 * observation, deduplicate. Mirrors fow/belief.py's pure-Python reference
 * exactly (tests assert set equality on random positions).
 *
 * Record layout (66 bytes): placement[64] (FEN letters, '-' empty, a1..h8),
 * castling bits (1=K h1, 2=Q a1, 4=k h8, 8=q a8), ep square (255 = none).
 * The side to move is shared by all records and passed separately.
 *
 * Build:  gcc -O2 -shared -o _fowfast.dll fowfast.c      (Windows / MinGW)
 *         cc  -O2 -shared -fPIC -o _fowfast.so fowfast.c  (POSIX)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define REC 66
#define EMPTY '-'
#define EP_NONE 255

typedef struct {
    uint8_t *out;      /* records (all unique children, or the reservoir) */
    int n, cap;
    uint32_t *table;   /* open addressing over `keys`, 0 = empty, else index+1 */
    uint32_t tmask;
    int tcount;
    /* reservoir mode (limit > 0): `keys` holds every unique child for dedup,
     * `out` holds a uniform sample of at most `limit` of them (Algorithm R) */
    int limit;
    uint8_t *keys; int kn, kcap;
    uint64_t rng;
    int total;         /* unique children seen */
} Set;

static inline uint64_t next_rand(uint64_t *s) {       /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint64_t hash66(const uint8_t *r) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < REC; i++) { h ^= r[i]; h *= 1099511628211ULL; }
    h ^= h >> 32; h *= 0x9E3779B97F4A7C15ULL; h ^= h >> 29;
    return h;
}

static int set_init(Set *s, int cap_hint, int limit, uint64_t seed) {
    memset(s, 0, sizeof(*s));
    s->limit = limit; s->rng = seed ^ 0xD1B54A32D192ED03ULL;
    s->kcap = cap_hint < 1024 ? 1024 : cap_hint;
    s->keys = (uint8_t *)malloc((size_t)s->kcap * REC);
    if (limit > 0) {
        s->cap = limit;
        s->out = (uint8_t *)malloc((size_t)s->cap * REC);
    } else {
        s->cap = s->kcap; s->out = s->keys;   /* same buffer: every key is output */
    }
    uint32_t t = 2048; while (t < (uint32_t)s->kcap * 2) t <<= 1;
    s->table = (uint32_t *)calloc(t, sizeof(uint32_t));
    s->tmask = t - 1;
    return s->keys && s->out && s->table;
}

static int set_grow_table(Set *s) {
    uint32_t nt = (s->tmask + 1) * 2;
    uint32_t *tab = (uint32_t *)calloc(nt, sizeof(uint32_t));
    if (!tab) return 0;
    for (int i = 0; i < s->kn; i++) {
        uint32_t h = (uint32_t)hash66(s->keys + (size_t)i * REC) & (nt - 1);
        while (tab[h]) h = (h + 1) & (nt - 1);
        tab[h] = (uint32_t)i + 1;
    }
    free(s->table); s->table = tab; s->tmask = nt - 1;
    return 1;
}

/* insert if absent; returns 1 inserted, 0 duplicate, -1 out of memory */
static int set_add(Set *s, const uint8_t *r) {
    uint32_t h = (uint32_t)hash66(r) & s->tmask;
    while (s->table[h]) {
        if (memcmp(s->keys + (size_t)(s->table[h] - 1) * REC, r, REC) == 0) return 0;
        h = (h + 1) & s->tmask;
    }
    if (s->kn == s->kcap) {
        int nc = s->kcap * 2;
        uint8_t *o = (uint8_t *)realloc(s->keys, (size_t)nc * REC);
        if (!o) return -1;
        if (s->limit <= 0) s->out = o;
        s->keys = o; s->kcap = nc;
        if (s->limit <= 0) s->cap = nc;
    }
    memcpy(s->keys + (size_t)s->kn * REC, r, REC);
    s->table[h] = (uint32_t)s->kn + 1;
    s->kn++; s->tcount++;
    if ((uint32_t)s->tcount * 2 > s->tmask) { if (!set_grow_table(s)) return -1; }
    s->total++;
    if (s->limit <= 0) { s->n = s->kn; return 1; }
    /* reservoir sampling over the stream of unique children */
    if (s->n < s->limit) {
        memcpy(s->out + (size_t)s->n * REC, r, REC);
        s->n++;
    } else {
        uint64_t j = next_rand(&s->rng) % (uint64_t)s->total;
        if (j < (uint64_t)s->limit) memcpy(s->out + j * REC, r, REC);
    }
    return 1;
}

static inline int is_upper(uint8_t c) { return c >= 'A' && c <= 'Z'; }
static inline int is_lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
static inline uint8_t corner_bit(int sq) {
    switch (sq) { case 7: return 1; case 0: return 2; case 63: return 4; case 56: return 8; default: return 0; }
}

typedef struct {
    const uint8_t *pl; uint8_t cr, ep;
    int white;             /* mover is white */
    const uint8_t *obs;    /* observer's observation after the move, or NULL */
    int own_upper;         /* observer's pieces are uppercase */
    Set *set;
    int err;
} Ctx;

static inline int is_own(const Ctx *c, uint8_t ch) {
    return c->own_upper ? is_upper(ch) : is_lower(ch);
}

static void emit(Ctx *c, int fr, int to, uint8_t promo) {
    const uint8_t *pl = c->pl;
    uint8_t pc = pl[fr], captured = pl[to];
    int white = c->white;
    int is_pawn = (pc == 'P' || pc == 'p');
    int is_king = (pc == 'K' || pc == 'k');
    int ep_cap = is_pawn && ((fr & 7) != (to & 7)) && captured == EMPTY;
    uint8_t sym = promo ? promo : pc;
    if (c->obs) {
        const uint8_t *obs = c->obs;
        uint8_t c_to = obs[to];
        if (c_to == EMPTY) return;
        if (is_own(c, c_to)) return;
        if (c_to != '?' && c_to != sym) return;
        if (obs[fr] != '?' && obs[fr] != EMPTY) return;
        if (ep_cap && is_own(c, obs[white ? to - 8 : to + 8])) return;
    }
    uint8_t out[REC];
    memcpy(out, pl, 64);
    if (ep_cap) out[white ? to - 8 : to + 8] = EMPTY;
    if (is_king && abs((fr & 7) - (to & 7)) > 1) {
        int rf, rt;
        if (to > fr) { rf = fr + 3; rt = fr + 1; } else { rf = fr - 4; rt = fr - 1; }
        out[rt] = out[rf]; out[rf] = EMPTY;
    }
    out[to] = sym; out[fr] = EMPTY;
    uint8_t ncr = c->cr;
    if (is_king) ncr &= white ? (uint8_t)~3 : (uint8_t)~12;
    if (captured == 'K') ncr &= (uint8_t)~3;
    if (captured == 'k') ncr &= (uint8_t)~12;
    ncr &= (uint8_t)~corner_bit(fr);
    ncr &= (uint8_t)~corner_bit(to);
    uint8_t nep = EP_NONE;
    if (is_pawn && abs(to - fr) == 16) {
        uint8_t opp = white ? 'p' : 'P';
        int f = to & 7;
        if ((f > 0 && out[to - 1] == opp) || (f < 7 && out[to + 1] == opp)) nep = (uint8_t)((fr + to) / 2);
    }
    out[64] = ncr; out[65] = nep;
    if (c->obs) {
        const uint8_t *obs = c->obs;
        for (int sq = 0; sq < 64; sq++) {
            uint8_t o = obs[sq];
            if (o == '?') { if (is_own(c, out[sq])) return; }
            else if (out[sq] != o) return;
        }
    }
    if (set_add(c->set, out) < 0) c->err = 1;
}

static void emit_pawn(Ctx *c, int fr, int to, int promo_rank) {
    if ((to >> 3) == promo_rank) {
        const char *pr = c->white ? "QRBN" : "qrbn";
        for (int i = 0; i < 4; i++) emit(c, fr, to, (uint8_t)pr[i]);
    } else emit(c, fr, to, 0);
}

static const int KN[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
static const int KG[8][2] = {{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1},{0,-1},{1,-1}};
static const int BD[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
static const int RD[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};

static void rays(Ctx *c, int fr, const int d[][2], int nd) {
    const uint8_t *pl = c->pl;
    int f0 = fr & 7, r0 = fr >> 3;
    for (int i = 0; i < nd; i++) {
        int f = f0 + d[i][0], r = r0 + d[i][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int to = r * 8 + f;
            uint8_t t = pl[to];
            if (t == EMPTY) emit(c, fr, to, 0);
            else { if (is_upper(t) != c->white) emit(c, fr, to, 0); break; }
            f += d[i][0]; r += d[i][1];
        }
    }
}

static void gen(Ctx *c) {
    const uint8_t *pl = c->pl;
    int white = c->white;
    for (int fr = 0; fr < 64 && !c->err; fr++) {
        uint8_t pc = pl[fr];
        if (pc == EMPTY || is_upper(pc) != white) continue;
        int f0 = fr & 7, r0 = fr >> 3;
        switch (pc | 0x20) {
        case 'p': {
            int dir = white ? 8 : -8, start = white ? 1 : 6, promo = white ? 7 : 0;
            int t = fr + dir;
            if (t >= 0 && t < 64 && pl[t] == EMPTY) {
                emit_pawn(c, fr, t, promo);
                if (r0 == start && pl[t + dir] == EMPTY) emit(c, fr, t + dir, 0);
            }
            for (int df = -1; df <= 1; df += 2) {
                int f = f0 + df;
                if (f < 0 || f > 7) continue;
                int tt = fr + dir + df;
                if (tt < 0 || tt > 63) continue;
                uint8_t v = pl[tt];
                if (v != EMPTY) { if (is_upper(v) != white) emit_pawn(c, fr, tt, promo); }
                else if (tt == c->ep && r0 == (white ? 4 : 3)) emit(c, fr, tt, 0);
            }
            break; }
        case 'n':
            for (int i = 0; i < 8; i++) {
                int f = f0 + KN[i][0], r = r0 + KN[i][1];
                if (f < 0 || f > 7 || r < 0 || r > 7) continue;
                int to = r * 8 + f; uint8_t t = pl[to];
                if (t == EMPTY || is_upper(t) != white) emit(c, fr, to, 0);
            }
            break;
        case 'b': rays(c, fr, BD, 4); break;
        case 'r': rays(c, fr, RD, 4); break;
        case 'q': rays(c, fr, BD, 4); rays(c, fr, RD, 4); break;
        case 'k':
            for (int i = 0; i < 8; i++) {
                int f = f0 + KG[i][0], r = r0 + KG[i][1];
                if (f < 0 || f > 7 || r < 0 || r > 7) continue;
                int to = r * 8 + f; uint8_t t = pl[to];
                if (t == EMPTY || is_upper(t) != white) emit(c, fr, to, 0);
            }
            if (white) {
                if ((c->cr & 1) && pl[4] == 'K' && pl[7] == 'R' && pl[5] == EMPTY && pl[6] == EMPTY) emit(c, 4, 6, 0);
                if ((c->cr & 2) && pl[4] == 'K' && pl[0] == 'R' && pl[1] == EMPTY && pl[2] == EMPTY && pl[3] == EMPTY) emit(c, 4, 2, 0);
            } else {
                if ((c->cr & 4) && pl[60] == 'k' && pl[63] == 'r' && pl[61] == EMPTY && pl[62] == EMPTY) emit(c, 60, 62, 0);
                if ((c->cr & 8) && pl[60] == 'k' && pl[56] == 'r' && pl[57] == EMPTY && pl[58] == EMPTY && pl[59] == EMPTY) emit(c, 60, 58, 0);
            }
            break;
        }
    }
}

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* parents: n records with `mover_white` to move. obs: the observer's
 * 64-char observation after the move (observer = the other side), or NULL
 * for unpruned expansion. limit > 0: return a uniform random sample of at
 * most `limit` unique children (seeded reservoir sampling) instead of all of
 * them. Stores the number of unique children seen in *total, a malloc'd
 * buffer of the returned records in *out (free with fow_free), and returns
 * how many were returned; -1 on allocation failure. */
EXPORT int fow_expand(const uint8_t *parents, int n, int mover_white,
                      const uint8_t *obs, int limit, uint64_t seed,
                      uint8_t **out, int *total) {
    Set s;
    if (!set_init(&s, n * 8, limit, seed)) return -1;
    Ctx c; c.white = mover_white; c.obs = obs; c.own_upper = !mover_white; c.set = &s; c.err = 0;
    for (int i = 0; i < n && !c.err; i++) {
        const uint8_t *r = parents + (size_t)i * REC;
        c.pl = r; c.cr = r[64]; c.ep = r[65];
        gen(&c);
    }
    free(s.table);
    if (limit > 0) free(s.keys);
    if (c.err) { free(s.out); return -1; }
    *out = s.out;
    *total = s.total;
    return s.n;
}

EXPORT void fow_free(uint8_t *p) { free(p); }
