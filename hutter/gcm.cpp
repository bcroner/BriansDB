// gcm: Brian Croner's two-phase grammar compression (MS thesis, CSUF 2012)
// with a profitability check after every iteration, and context-model
// arithmetic coding of the disambiguation bits and the final symbol list.
//
// Iteration = phase 1 (sequence transformations: most frequent adjacent pair
// yz -> new symbol w) + phase 2 (selection transformations: two rarest
// symbols y, z -> new symbol w, one disambiguation bit per occurrence) until
// the alphabet is half what it was. After each iteration the exact coded size
// is computed; if it is not smaller than before the iteration, the iteration
// is undone and compression stops.
//
// Decoding undoes iterations last to first. A disambiguation bit is coded
// while the whole list at that level is known, so its context uses symbols
// on both sides (left ones already resolved, right ones not yet).
//
// usage: gcm c in out [cutoff=6]   |   gcm d in out
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using Bytes = std::vector<uint8_t>;
static const u32 SENT = 0xFFFFFFFFu;

static Bytes rd(const char* p) {
    FILE* f = std::fopen(p, "rb");
    if (!f) { std::perror(p); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    Bytes d(static_cast<size_t>(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (!d.empty() && std::fread(d.data(), 1, d.size(), f) != d.size()) std::exit(1);
    std::fclose(f);
    return d;
}
static void wr(const char* p, const Bytes& d) { FILE* f = std::fopen(p, "wb"); std::fwrite(d.data(), 1, d.size(), f); std::fclose(f); }

// ---------------------------------------------------------------- logistic
static int g_stretch[4096];
static int squash(int d) {
    if (d > 2047) d = 2047;
    if (d < -2047) d = -2047;
    return int(4096.0 / (1.0 + std::exp(-d / 256.0)));
}
static void init_tables() {
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
        const int v = squash(x);
        for (int j = pi; j <= v && j < 4096; ++j) g_stretch[j] = x;
        pi = v + 1;
    }
    for (int j = pi; j < 4096; ++j) g_stretch[j] = 2047;
}
static inline int stretch(int p) { return g_stretch[p]; }
static inline u32 hmix(u32 a, u32 b) {
    u32 h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15; h *= 0xC2B2AE3Du; return h ^ (h >> 13);
}

// ---------------------------------------------------------------- model
// NC hashed contexts -> adaptive probabilities -> gated linear mixer -> APM.
struct Model {
    int NC, TB, NS;
    std::vector<uint16_t> pr;
    std::vector<uint8_t> cnt;
    std::vector<int> w;
    std::vector<uint16_t> apm;
    u32 idx[16];
    int st[16], ns = 0, pm = 2048, pa = 2048, ai = 0, pfinal = 2048;
    Model(int nc, int tb, int nsets) : NC(nc), TB(tb), NS(nsets) { reset(); }
    void reset() {
        pr.assign(size_t(NC) << TB, 32768);
        cnt.assign(size_t(NC) << TB, 0);
        w.assign(size_t(NS) * size_t(NC + 1), 65536 / 3);
        apm.assign(size_t(1024) * 33, 0);
        for (int c = 0; c < 1024; ++c) for (int j = 0; j < 33; ++j) apm[size_t(c) * 33 + size_t(j)] = uint16_t(squash((j - 16) * 128) * 16);
    }
    // h: NC context hashes; set: mixer weight set; actx: APM context (10 bits)
    int p(const u32* h, int set, int actx) {
        ns = set % NS;
        long long dot = 0;
        const int* ww = &w[size_t(ns) * size_t(NC + 1)];
        for (int i = 0; i < NC; ++i) {
            idx[i] = (u32(i) << TB) | (h[i] >> (32 - TB));
            st[i] = stretch(pr[idx[i]] >> 4);
            dot += (long long)st[i] * ww[i];
        }
        st[NC] = 256;
        dot += 256LL * ww[NC];
        pm = squash(int(dot >> 16));
        pm = std::max(1, std::min(4095, pm));
        // APM
        const int s = stretch(pm) + 2048;   // 0..4095
        const int lo = s >> 7, wt = s & 127;
        ai = (actx & 1023) * 33 + lo;
        pa = (apm[size_t(ai)] * (128 - wt) + apm[size_t(ai) + 1] * wt) >> 11;
        apm_wt = wt;
        pfinal = std::max(1, std::min(4095, (pm + 3 * pa) >> 2));
        return pfinal;
    }
    int apm_wt = 0;
    void update(int bit) {
        const int err = ((bit << 12) - pm) * 6;
        int* ww = &w[size_t(ns) * size_t(NC + 1)];
        for (int i = 0; i <= NC; ++i) ww[i] += (st[i] * err + 0x8000) >> 16;
        for (int i = 0; i < NC; ++i) {
            uint8_t& n = cnt[idx[i]];
            uint16_t& q = pr[idx[i]];
            const int target = bit ? 65535 : 0;
            q = uint16_t(int(q) + (target - int(q)) / (int(n) + 2));
            if (n < 60) ++n;
        }
        const int target = bit ? 65535 : 0;
        uint16_t& a0 = apm[size_t(ai)];
        uint16_t& a1 = apm[size_t(ai) + 1];
        a0 = uint16_t(int(a0) + ((target - int(a0)) * (128 - apm_wt) >> 13));
        a1 = uint16_t(int(a1) + ((target - int(a1)) * apm_wt >> 13));
    }
};

// ---------------------------------------------------------------- coder
// mode 0: measure cost, 1: encode, 2: decode
struct Coder {
    int mode = 0;
    double cost = 0;
    u32 x1 = 0, x2 = 0xFFFFFFFFu, x = 0;
    Bytes out;
    const Bytes* in = nullptr;
    size_t ip = 0;
    void start_decode(const Bytes* b, size_t at) {
        in = b; ip = at; mode = 2;
        for (int i = 0; i < 4; ++i) x = (x << 8) | next();
    }
    u32 next() { return ip < in->size() ? (*in)[ip++] : 0; }
    // p = P(bit = 1), 12 bits
    int code(int bit, int p) {
        if (mode == 0) { cost -= std::log2((bit ? p : 4096 - p) / 4096.0); return bit; }
        const u32 xmid = x1 + u32((u64(x2 - x1) * u32(p)) >> 12);
        if (mode == 2) bit = x <= xmid;
        if (bit) x2 = xmid; else x1 = xmid + 1;
        while (((x1 ^ x2) & 0xFF000000u) == 0) {
            if (mode == 1) out.push_back(uint8_t(x2 >> 24));
            x1 <<= 8; x2 = (x2 << 8) | 255;
            if (mode == 2) x = (x << 8) | next();
        }
        return bit;
    }
    void flush() { if (mode == 1) for (int i = 0; i < 4; ++i) { out.push_back(uint8_t(x1 >> 24)); x1 <<= 8; } }
};

// ---------------------------------------------------------------- bit io for tables
struct BitW { Bytes b; u64 n = 0; void put(u64 v, int wdt) { for (int i = wdt - 1; i >= 0; --i) { if ((n & 7) == 0) b.push_back(0); if ((v >> i) & 1) b.back() |= uint8_t(0x80 >> (n & 7)); ++n; } } };
struct BitR { const Bytes& b; u64 n = 0; explicit BitR(const Bytes& x) : b(x) {} u64 get(int wdt) { u64 v = 0; for (int i = 0; i < wdt; ++i) { v = (v << 1) | ((b[n >> 3] >> (7 - (n & 7))) & 1); ++n; } return v; } };
static int bits_for(u64 x) { int k = 1; while ((u64(1) << k) <= x) ++k; return k; }   // bits to hold 0..x

// ---------------------------------------------------------------- grammar
struct Round { u32 lo; std::vector<std::pair<u32, u32>> pairs; std::vector<uint8_t> bits; };
struct Iter { std::vector<Round> seq, sel; };

// Selection-bit model: contexts around occurrence i of w
static void sel_ctx(const std::vector<u32>& S, size_t i, u32 w, u32* h) {
    const size_t n = S.size();
    const u32 a = i > 0 ? S[i - 1] : SENT, a2 = i > 1 ? S[i - 2] : SENT, a3 = i > 2 ? S[i - 3] : SENT;
    const u32 b = i + 1 < n ? S[i + 1] : SENT, b2 = i + 2 < n ? S[i + 2] : SENT;
    h[0] = hmix(w, 1);
    h[1] = hmix(hmix(w, a), 2);
    h[2] = hmix(hmix(w, b), 3);
    h[3] = hmix(hmix(hmix(w, a), b), 4);
    h[4] = hmix(hmix(hmix(w, a2), a), 5);
    h[5] = hmix(hmix(hmix(w, b), b2), 6);
    h[6] = hmix(hmix(hmix(hmix(hmix(w, a2), a), b), b2), 7);
    h[7] = hmix(hmix(hmix(hmix(w, a3), a2), a), 8);
}
static const int SEL_NC = 8;

// Undo one selection round on S, coding its bits. bits: source (mode 0/1) or ignored (mode 2).
static void undo_sel(std::vector<u32>& S, const Round& R, Model& M, Coder& C) {
    const u32 lo = R.lo, hi = R.lo + u32(R.pairs.size());
    size_t k = 0;
    u32 h[SEL_NC];
    for (size_t i = 0; i < S.size(); ++i) {
        const u32 w = S[i];
        if (w < lo || w >= hi) continue;
        sel_ctx(S, i, w, h);
        const int p = M.p(h, int(w & 255), int(hmix(w, 9) >> 22));
        int bit = C.mode == 2 ? 0 : R.bits[k];
        bit = C.code(bit, p);
        M.update(bit);
        ++k;
        S[i] = bit ? R.pairs[w - lo].second : R.pairs[w - lo].first;
    }
}
static void undo_seq(std::vector<u32>& S, const Round& R) {
    const u32 lo = R.lo, hi = R.lo + u32(R.pairs.size());
    std::vector<u32> T;
    T.reserve(S.size() + S.size() / 2);
    for (u32 s : S) {
        if (s >= lo && s < hi) { T.push_back(R.pairs[s - lo].first); T.push_back(R.pairs[s - lo].second); }
        else T.push_back(s);
    }
    S.swap(T);
}

// Top list: dense ids, coded bit by bit with order 0-3 symbol contexts
static const int TOP_NC = 5;
static void code_top(std::vector<u32>& D, size_t n, int nb, Model& M, Coder& C) {
    if (C.mode == 2) D.assign(n, 0);
    u32 h[TOP_NC];
    for (size_t i = 0; i < n; ++i) {
        const u32 p1 = i > 0 ? D[i - 1] : SENT, p2 = i > 1 ? D[i - 2] : SENT, p3 = i > 2 ? D[i - 3] : SENT, p4 = i > 3 ? D[i - 4] : SENT;
        const u32 c1 = hmix(p1, 11), c2 = hmix(c1, p2), c3 = hmix(c2, p3), c4 = hmix(c3, p4);
        u32 node = 1, v = 0;
        for (int j = nb - 1; j >= 0; --j) {
            h[0] = hmix(node, 21); h[1] = hmix(c1, node); h[2] = hmix(c2, node); h[3] = hmix(c3, node); h[4] = hmix(c4, node);
            const int p = M.p(h, nb - 1 - j, int(hmix(c1, node) >> 22));
            int bit = C.mode == 2 ? 0 : int((D[i] >> j) & 1);
            bit = C.code(bit, p);
            M.update(bit);
            node = (node << 1) | u32(bit);
            v = (v << 1) | u32(bit);
        }
        if (C.mode == 2) D[i] = v;
    }
}

struct TopInfo { std::vector<u32> ids; std::vector<u32> dense; int nb; };
static TopInfo make_top(const std::vector<u32>& L) {
    TopInfo t;
    t.ids = L;
    std::sort(t.ids.begin(), t.ids.end());
    t.ids.erase(std::unique(t.ids.begin(), t.ids.end()), t.ids.end());
    std::unordered_map<u32, u32> m;
    for (size_t i = 0; i < t.ids.size(); ++i) m[t.ids[i]] = u32(i);
    t.dense.resize(L.size());
    for (size_t i = 0; i < L.size(); ++i) t.dense[i] = m[L[i]];
    t.nb = bits_for(t.ids.empty() ? 0 : t.ids.size() - 1);
    return t;
}

// Table bits for one iteration (rule pairs etc.)
static double table_bits(const Iter& it, u32 id_before) {
    double b = 48;   // round counts
    u32 id = id_before;
    for (auto* v : {&it.seq, &it.sel}) for (auto& r : *v) { b += 24; for (size_t k = 0; k < r.pairs.size(); ++k) { b += 2 * bits_for(id - 1); } id += u32(r.pairs.size()); }
    return b;
}
static double top_bits(const std::vector<u32>& L, u32 next_id) {
    TopInfo t = make_top(L);
    Model M(TOP_NC, 22, 32);
    Coder C; C.mode = 0;
    std::vector<u32> D = t.dense;
    code_top(D, D.size(), t.nb, M, C);
    return C.cost + 64 + double(t.ids.size()) * bits_for(next_id - 1);
}
static double sel_bits(std::vector<u32> S, const Iter& it) {
    Model M(SEL_NC, 22, 256);
    Coder C; C.mode = 0;
    for (size_t r = it.sel.size(); r-- > 0;) undo_sel(S, it.sel[r], M, C);
    return C.cost;
}

// ---------------------------------------------------------------- phases
static void phase_seq(std::vector<u32>& L, u32& next_id, Iter& it, int cutoff) {
    std::unordered_map<u64, u32> cnt;
    while (true) {
        cnt.clear();
        cnt.reserve(L.size() / 2);
        for (size_t i = 0; i + 1 < L.size(); ++i) ++cnt[(u64(L[i]) << 32) | L[i + 1]];
        std::vector<std::pair<u32, u64>> top;
        for (auto& kv : cnt) if (kv.second >= u32(cutoff)) top.push_back({kv.second, kv.first});
        if (top.empty()) break;
        std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        // take the most frequent pairs that share no symbol (one round)
        const size_t K = std::max<size_t>(64, top.size() / 8);
        std::unordered_map<u32, int> busy;
        Round R; R.lo = next_id;
        std::unordered_map<u64, u32> pick;
        for (auto& t : top) {
            if (R.pairs.size() >= K) break;
            const u32 a = u32(t.second >> 32), b = u32(t.second);
            if (busy.count(a) || busy.count(b)) continue;
            busy[a] = 1; busy[b] = 1;
            pick[t.second] = next_id + u32(R.pairs.size());
            R.pairs.push_back({a, b});
        }
        size_t j = 0;
        for (size_t i = 0; i < L.size();) {
            if (i + 1 < L.size()) {
                auto f = pick.find((u64(L[i]) << 32) | L[i + 1]);
                if (f != pick.end()) { L[j++] = f->second; i += 2; continue; }
            }
            L[j++] = L[i++];
        }
        L.resize(j);
        next_id += u32(R.pairs.size());
        it.seq.push_back(std::move(R));
    }
}

static size_t alphabet(const std::vector<u32>& L) {
    std::vector<u32> v = L;
    std::sort(v.begin(), v.end());
    return size_t(std::unique(v.begin(), v.end()) - v.begin());
}

static void phase_sel(std::vector<u32>& L, u32& next_id, Iter& it) {
    std::unordered_map<u32, u32> f;
    for (u32 s : L) ++f[s];
    const size_t E0 = f.size(), target = std::max<size_t>(2, E0 / 2);
    while (f.size() > target) {
        std::vector<std::pair<u32, u32>> v(f.begin(), f.end());   // (sym, freq)
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second != b.second ? a.second < b.second : a.first < b.first; });
        const size_t need = f.size() - target;
        const size_t rr = std::min(need, std::max<size_t>(1, need / 4));
        Round R; R.lo = next_id;
        std::unordered_map<u32, std::pair<u32, uint8_t>> m;   // sym -> (w, bit)
        for (size_t k = 0; k < rr; ++k) {
            const u32 y = v[2 * k].first, z = v[2 * k + 1].first, w = next_id + u32(k);
            R.pairs.push_back({y, z});
            m[y] = {w, 0}; m[z] = {w, 1};
        }
        for (auto& s : L) {
            auto q = m.find(s);
            if (q != m.end()) { R.bits.push_back(q->second.second); s = q->second.first; }
        }
        for (size_t k = 0; k < rr; ++k) {
            const u32 y = R.pairs[k].first, z = R.pairs[k].second;
            f[next_id + u32(k)] = f[y] + f[z];
            f.erase(y); f.erase(z);
        }
        next_id += u32(rr);
        it.sel.push_back(std::move(R));
    }
}

// ---------------------------------------------------------------- container
static Bytes write_archive(size_t n0, const std::vector<Iter>& its, const std::vector<u32>& L, u32 next_id) {
    BitW W;
    W.put(n0, 40);
    W.put(its.size(), 16);
    u32 id = 256;
    for (auto& it : its) {
        for (auto* v : {&it.seq, &it.sel}) {
            W.put(v->size(), 24);
            for (auto& r : *v) {
                W.put(r.pairs.size(), 24);
                const int wd = bits_for(id - 1);
                for (auto& p : r.pairs) { W.put(p.first, wd); W.put(p.second, wd); }
                id += u32(r.pairs.size());
            }
        }
    }
    TopInfo t = make_top(L);
    W.put(L.size(), 40);
    W.put(t.ids.size(), 32);
    const int wd = bits_for(next_id - 1);
    for (u32 x : t.ids) W.put(x, wd);
    Bytes out = W.b;
    // arithmetic-coded part
    Coder C; C.mode = 1;
    {
        Model M(TOP_NC, 22, 32);
        std::vector<u32> D = t.dense;
        code_top(D, D.size(), t.nb, M, C);
    }
    std::vector<u32> S = L;
    for (size_t k = its.size(); k-- > 0;) {
        Model M(SEL_NC, 22, 256);
        for (size_t r = its[k].sel.size(); r-- > 0;) undo_sel(S, its[k].sel[r], M, C);
        for (size_t r = its[k].seq.size(); r-- > 0;) undo_seq(S, its[k].seq[r]);
    }
    C.flush();
    const u64 hdr = out.size();
    Bytes res;
    for (int i = 0; i < 5; ++i) res.push_back(uint8_t(hdr >> (8 * i)));
    res.insert(res.end(), out.begin(), out.end());
    res.insert(res.end(), C.out.begin(), C.out.end());
    // sanity: S must be the input
    (void)n0;
    return res;
}

static Bytes decompress(const Bytes& a) {
    u64 hdr = 0;
    for (int i = 0; i < 5; ++i) hdr |= u64(a[size_t(i)]) << (8 * i);
    Bytes tb(a.begin() + 5, a.begin() + 5 + long(hdr));
    BitR R(tb);
    const size_t n0 = size_t(R.get(40));
    const size_t K = size_t(R.get(16));
    std::vector<Iter> its(K);
    u32 id = 256;
    for (auto& it : its) {
        for (auto* v : {&it.seq, &it.sel}) {
            const size_t nr = size_t(R.get(24));
            v->resize(nr);
            for (auto& r : *v) {
                const size_t np = size_t(R.get(24));
                const int wd = bits_for(id - 1);
                r.lo = id;
                r.pairs.resize(np);
                for (auto& p : r.pairs) { p.first = u32(R.get(wd)); p.second = u32(R.get(wd)); }
                id += u32(np);
            }
        }
    }
    const size_t n = size_t(R.get(40));
    const size_t E = size_t(R.get(32));
    const int wd = bits_for(id - 1);
    std::vector<u32> ids(E);
    for (auto& x : ids) x = u32(R.get(wd));
    Coder C;
    C.start_decode(&a, 5 + size_t(hdr));
    std::vector<u32> D;
    {
        Model M(TOP_NC, 22, 32);
        code_top(D, n, bits_for(E ? E - 1 : 0), M, C);
    }
    std::vector<u32> S(n);
    for (size_t i = 0; i < n; ++i) S[i] = ids[D[i]];
    for (size_t k = its.size(); k-- > 0;) {
        Model M(SEL_NC, 22, 256);
        for (size_t r = its[k].sel.size(); r-- > 0;) undo_sel(S, its[k].sel[r], M, C);
        for (size_t r = its[k].seq.size(); r-- > 0;) undo_seq(S, its[k].seq[r]);
    }
    Bytes out(n0);
    for (size_t i = 0; i < n0 && i < S.size(); ++i) out[i] = uint8_t(S[i]);
    return out;
}

int main(int argc, char** argv) {
    init_tables();
    if (argc < 4) { std::fprintf(stderr, "gcm c|d in out [cutoff=6]\n"); return 1; }
    const std::string mode = argv[1];
    if (mode == "d") { wr(argv[3], decompress(rd(argv[2]))); return 0; }
    const int cutoff = argc > 4 ? std::atoi(argv[4]) : 6;
    const Bytes in = rd(argv[2]);
    std::vector<u32> L(in.begin(), in.end());
    u32 next_id = 256;
    std::vector<Iter> its;
    double fixed = 0;   // tables + selection bits of kept iterations
    double best = top_bits(L, next_id) + 128;
    std::printf("iteration 0: %zu symbols, alphabet %zu, coded size %.0f bytes\n", L.size(), alphabet(L), best / 8);
    for (int k = 1;; ++k) {
        std::vector<u32> L0 = L;
        const u32 id0 = next_id;
        Iter it;
        phase_seq(L, next_id, it, cutoff);
        const size_t after_seq = L.size(), E1 = alphabet(L);
        phase_sel(L, next_id, it);
        const double tb = table_bits(it, id0), sb = sel_bits(L, it), top = top_bits(L, next_id);
        const double total = fixed + tb + sb + top + 128;
        size_t nseq = 0, nsel = 0, nbits = 0;
        for (auto& r : it.seq) nseq += r.pairs.size();
        for (auto& r : it.sel) { nsel += r.pairs.size(); nbits += r.bits.size(); }
        std::printf("iteration %d: %zu sequence rules -> %zu symbols, alphabet %zu; %zu selection rules -> alphabet %zu, %zu disambiguation bits coded in %.0f bytes (%.3f bits each); tables %.0f bytes; symbol list %.0f bytes; total %.0f bytes (%s)\n",
                    k, nseq, after_seq, E1, nsel, alphabet(L), nbits, sb / 8, nbits ? sb / double(nbits) : 0.0, tb / 8, top / 8, total / 8,
                    total < best ? "smaller: keep" : "not smaller: undo and stop");
        std::fflush(stdout);
        if (total >= best || (nseq == 0 && nsel == 0)) { L.swap(L0); next_id = id0; break; }
        best = total;
        fixed += tb + sb;
        its.push_back(std::move(it));
    }
    const Bytes a = write_archive(in.size(), its, L, next_id);
    wr(argv[3], a);
    const Bytes back = decompress(a);
    std::printf("kept %zu iteration(s); archive %zu bytes = %.2f%% of %zu; decodes exactly: %s\n", its.size(), a.size(), 100.0 * double(a.size()) / double(in.size()), in.size(), back == in ? "yes" : "NO");
    return back == in ? 0 : 2;
}
