// tcm: context-mixing text compressor (from scratch), stage 1.
//
//   tcm c in out      compress
//   tcm d in out      decompress
//
// Every bit is predicted from several models, their predictions are mixed by
// an online-trained gated linear network in the logistic domain, refined by
// two adaptive probability maps, and coded with a binary arithmetic coder.
// Models:
//   * orders 0-6: the last n bytes, hashed with the bits of the current byte
//   * word: the current word (letters, case-folded) and the previous word
//   * match: the longest recent repeat of the last bytes predicts the next bit
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tcm {

// ---------------- logistic helpers (12-bit probabilities) ----------------
static int squash_t[4096];
static short stretch_t[4096];
static void init_tables() {
    for (int i = 0; i < 4096; ++i) squash_t[i] = int(4096.0 / (1.0 + std::exp(-(i - 2048) / 256.0)));
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
        const int v = squash_t[x + 2048];
        for (int j = pi; j <= v && j < 4096; ++j) stretch_t[j] = short(x);
        pi = v + 1;
    }
    for (int j = pi; j < 4096; ++j) stretch_t[j] = 2047;
}
static inline int squash(int d) { return d > 2047 ? 4095 : d < -2047 ? 1 : std::max(1, std::min(4095, squash_t[d + 2048])); }
static inline int stretch(int p) { return stretch_t[p]; }

// ---------------- adaptive probability with count-based rate ----------------
// 32 bits: high 22 bits probability of 1, low 10 bits count
struct Slot {
    uint32_t v = (1u << 31) | 0;
};
static int recip[1024];
static inline int slot_p(uint32_t v) { return int(v >> 20); }  // 12-bit
static inline void slot_update(uint32_t& v, int bit, int limit) {
    const int n = int(v & 1023);
    const int p = int(v >> 10);  // 22-bit
    const int target = bit ? (1 << 22) - 1 : 0;
    const int np = p + int((int64_t(target - p) * recip[n]) >> 16);
    v = (uint32_t(np) << 10) | uint32_t(n < limit ? n + 1 : limit);
}

// ---------------- arithmetic coder ----------------
struct Encoder {
    uint32_t x1 = 0, x2 = 0xFFFFFFFFu;
    std::vector<uint8_t>& out;
    explicit Encoder(std::vector<uint8_t>& o) : out(o) {}
    void code(int bit, int p12) {  // p12 = P(bit==1)
        const uint32_t xmid = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p12)) >> 12);
        if (bit) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xFF000000u) == 0) {
            out.push_back(uint8_t(x2 >> 24));
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
        }
    }
    void flush() { for (int i = 0; i < 4; ++i) { out.push_back(uint8_t(x1 >> 24)); x1 <<= 8; } }
};
struct Decoder {
    uint32_t x1 = 0, x2 = 0xFFFFFFFFu, x = 0;
    const uint8_t* p;
    const uint8_t* end;
    Decoder(const uint8_t* b, const uint8_t* e) : p(b), end(e) { for (int i = 0; i < 4; ++i) x = (x << 8) | next(); }
    uint32_t next() { return p < end ? *p++ : 0; }
    int code(int p12) {
        const uint32_t xmid = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p12)) >> 12);
        const int bit = x <= xmid;
        if (bit) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xFF000000u) == 0) {
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
            x = (x << 8) | next();
        }
        return bit;
    }
};

// ---------------- mixer ----------------
struct Mixer {
    int n, nsets;
    std::vector<int> w;   // weights, 16.16
    std::vector<int> x;   // inputs (stretched)
    int nx = 0, set = 0, pr = 2048;
    Mixer(int inputs, int sets) : n(inputs), nsets(sets), w(size_t(inputs) * sets, (1 << 16) / 4), x(inputs) {}
    void add(int v) { x[nx++] = v; }
    int mix(int s) {
        set = s;
        const int* ww = &w[size_t(set) * n];
        int64_t dot = 0;
        for (int i = 0; i < nx; ++i) dot += int64_t(x[i]) * ww[i];
        pr = squash(int(dot >> 16));
        return pr;
    }
    void update(int bit, int lr) {
        const int err = ((bit << 12) - pr) * lr;
        int* ww = &w[size_t(set) * n];
        for (int i = 0; i < nx; ++i) ww[i] += (x[i] * err + 0x8000) >> 16;
        nx = 0;
    }
};

// ---------------- APM (adaptive probability map / SSE) ----------------
struct APM {
    std::vector<uint16_t> t;  // 33 buckets per context
    int idx = 0;
    explicit APM(int n) : t(size_t(n) * 33) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < 33; ++j) t[size_t(i) * 33 + j] = uint16_t(squash((j - 16) * 128) * 16);
    }
    int pp(int pr, int cx, int rate = 7) {
        (void)rate;
        const int s = stretch(pr) + 2048;  // 0..4095
        const int lo = s >> 7, w = s & 127;
        idx = cx * 33 + lo;
        return (t[idx] * (128 - w) + t[idx + 1] * w) >> 11;
    }
    void update(int bit, int rate = 7) {
        const int g = (bit << 16) + (bit << rate) - bit - bit;
        t[idx] += (g - t[idx]) >> rate;
        t[idx + 1] += (g - t[idx + 1]) >> rate;
    }
};

// ---------------- the predictor ----------------
constexpr int NORD = 7;            // orders 0..6
constexpr int NEXTRA = 4;          // word alone, sparse (byte 2), sparse (bytes 2-3), column
constexpr int TBITS = 24;          // 16M slots per table

struct Predictor {
    std::vector<uint32_t> tbl[NORD + 1 + NEXTRA];   // orders 0..6, word+prev word, extras
    std::vector<uint16_t> fast[NORD + 1 + NEXTRA];  // fast-adapting probability per slot (16-bit)
    std::vector<uint32_t> run;             // match-model confidence map
    static constexpr int NT = NORD + 1 + NEXTRA;
    uint32_t idx[NT] = {0};
    uint32_t hctx[NT] = {0};
    uint32_t col = 0, last_nl = 0;
    std::vector<uint8_t> hist;
    std::vector<uint32_t> mtab;            // hash of last MINLEN bytes -> position
    uint32_t mptr = 0, mlen = 0;
    int mbit = 0;
    uint32_t c4 = 0, word = 0, word1 = 0;
    int c0 = 1, bitpos = 0;
    Mixer mx, mx2, mfinal;
    APM a1, a2;
    int pr = 2048, pmix = 2048;
    static constexpr int MINLEN = 7;

    Predictor() : run(64 * 2, 1u << 31), mtab(1u << 22), mx(2 * NT + 2, 256 * 3), mx2(2 * NT + 2, 256 * 256), mfinal(3, 256), a1(256), a2(65536) {
        for (auto& t : tbl) t.assign(1u << TBITS, 1u << 31);
        for (auto& t : fast) t.assign(1u << TBITS, 32768);
        hist.reserve(1 << 20);
        compute_idx();
    }

    static inline uint32_t h32(uint32_t a, uint32_t b) {
        uint32_t h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
        h ^= h >> 15;
        h *= 0xC2B2AE3Du;
        return h ^ (h >> 13);
    }

    void compute_idx() {
        for (int i = 0; i < NT; ++i) idx[i] = h32(hctx[i], uint32_t(c0) * 0x2545F491u + uint32_t(i)) >> (32 - TBITS);
    }

    int predict() {
        for (int i = 0; i < NT; ++i) {
            const int s = stretch(slot_p(tbl[i][idx[i]]));
            const int f = stretch(std::max(1, std::min(4095, int(fast[i][idx[i]] >> 4))));
            mx.add(s); mx2.add(s); mx.add(f); mx2.add(f);
        }
        // match model
        int mconf = 0;
        if (mlen > 0) {
            const int expected = (hist[mptr] >> (7 - bitpos)) & 1;
            mbit = expected;
            const int l = int(std::min<uint32_t>(mlen, 31));
            const int p = slot_p(run[size_t(l) * 2 + expected]);
            mconf = expected ? stretch(p) : -stretch(p);
            (void)l;
        }
        mx.add(mconf);
        mx.add(256);
        mx2.add(mconf);
        mx2.add(256);
        const int mlb = mlen == 0 ? 0 : mlen < 16 ? 1 : 2;
        const int q1 = mx.mix(c0 + 256 * mlb);
        const int q2 = mx2.mix(c0 | int(c4 & 0xFF) << 8);
        mfinal.add(stretch(q1));
        mfinal.add(stretch(q2));
        mfinal.add(256);
        pmix = mfinal.mix(c0);
        const int p1 = a1.pp(pmix, c0);
        const int p2 = a2.pp(pmix, int((c0 | (c4 & 0xFF) << 8) & 0xFFFF));
        pr = (pmix + p1 + 2 * p2 + 2) >> 2;
        pr = std::max(1, std::min(4095, pr));
        return pr;
    }

    void update(int bit) {
        for (int i = 0; i < NT; ++i) {
            slot_update(tbl[i][idx[i]], bit, i < 2 ? 1000 : 250);
            uint16_t& q = fast[i][idx[i]];
            q = uint16_t(int(q) + (((bit ? 65535 : 0) - int(q)) >> 3));
        }
        if (mlen > 0) {
            const int l = int(std::min<uint32_t>(mlen, 31));
            slot_update(run[size_t(l) * 2 + mbit], bit == mbit, 1000);
            if (bit != mbit) mlen = 0;
        }
        mx.update(bit, 7);
        mx2.update(bit, 7);
        mfinal.update(bit, 2);
        a1.update(bit);
        a2.update(bit);

        c0 = (c0 << 1) | bit;
        ++bitpos;
        if (bitpos == 8) {
            const uint8_t c = uint8_t(c0 & 255);
            hist.push_back(c);
            c4 = (c4 << 8) | c;
            c0 = 1;
            bitpos = 0;
            // word context: letters, case-folded
            const int lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
            if ((lc >= 'a' && lc <= 'z') || c >= 128) word = (word + uint32_t(lc) + 1) * 0x2F0F3A3u;
            else if (word) { word1 = word; word = 0; }
            // context hashes
            uint32_t h = 0;
            hctx[0] = 0;
            for (int i = 1; i < NORD; ++i) {
                const size_t n = hist.size();
                h = h32(h, n >= size_t(i) ? hist[n - size_t(i)] : 0) + uint32_t(i);
                hctx[i] = h;
            }
            hctx[NORD] = h32(word + 0x1234567u, word1);
            const size_t hn = hist.size();
            if (c == '\n') { last_nl = uint32_t(hn); }
            col = uint32_t(hn) - last_nl;
            hctx[NORD + 1] = h32(word + 0x7654321u, 0);
            hctx[NORD + 2] = h32(0xABCD0000u | ((c4 >> 8) & 0xFF), 1);
            hctx[NORD + 3] = h32(0x12340000u | ((c4 >> 8) & 0xFFFF), 2);
            hctx[NORD + 4] = h32(std::min<uint32_t>(col, 255) << 8 | c, 3);
            // match model
            const size_t n = hist.size();
            if (mlen > 0) {
                ++mptr;
                ++mlen;
                if (mptr >= n) mlen = 0;
            }
            if (n >= MINLEN) {
                uint32_t mh = 0;
                for (size_t k = n - MINLEN; k < n; ++k) mh = (mh + hist[k] + 1) * 0x6F4F2A35u;
                mh >>= 10;
                if (mlen == 0) {
                    const uint32_t cand = mtab[mh];
                    if (cand > 0 && cand < n) {
                        uint32_t l = 0;
                        while (l < 64 && l < cand && hist[cand - 1 - l] == hist[n - 1 - l]) ++l;
                        if (l >= MINLEN) { mlen = l; mptr = cand; }
                    }
                }
                mtab[mh] = uint32_t(n);
            }
        }
        compute_idx();
    }
};

}  // namespace tcm

int main(int argc, char** argv) {
    using namespace tcm;
    if (argc < 4) { std::fprintf(stderr, "usage: tcm c|d in out\n"); return 2; }
    init_tables();
    for (int i = 0; i < 1024; ++i) recip[i] = int(65536.0 / (i + 1.5));
    FILE* f = std::fopen(argv[2], "rb");
    if (!f) { std::perror(argv[2]); return 1; }
    std::vector<uint8_t> in;
    {
        uint8_t buf[1 << 16];
        size_t r;
        while ((r = std::fread(buf, 1, sizeof buf, f)) > 0) in.insert(in.end(), buf, buf + r);
        std::fclose(f);
    }
    std::vector<uint8_t> out;
    Predictor* P = new Predictor();
    if (argv[1][0] == 'c') {
        const uint64_t n = in.size();
        for (int i = 0; i < 8; ++i) out.push_back(uint8_t(n >> (8 * i)));
        Encoder e(out);
        for (uint8_t c : in)
            for (int b = 7; b >= 0; --b) {
                const int bit = (c >> b) & 1;
                e.code(bit, P->predict());
                P->update(bit);
            }
        e.flush();
    } else {
        if (in.size() < 8) return 1;
        uint64_t n = 0;
        for (int i = 0; i < 8; ++i) n |= uint64_t(in[i]) << (8 * i);
        Decoder d(in.data() + 8, in.data() + in.size());
        out.reserve(n);
        for (uint64_t k = 0; k < n; ++k) {
            int c = 0;
            for (int b = 0; b < 8; ++b) {
                const int bit = d.code(P->predict());
                P->update(bit);
                c = (c << 1) | bit;
            }
            out.push_back(uint8_t(c));
        }
    }
    delete P;
    FILE* o = std::fopen(argv[3], "wb");
    std::fwrite(out.data(), 1, out.size(), o);
    std::fclose(o);
    std::fprintf(stderr, "%zu -> %zu\n", in.size(), out.size());
    return 0;
}
