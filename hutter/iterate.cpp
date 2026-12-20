// Brian Croner's iterated nibble-dictionary + IGDC scheme.
// Step 1: each 4 input bits become the 8-bit group 0a0b0c0d. The 12 most
// common groups are replaced by the 12 unused 4-bit codes (2,3,6,..,15),
// most common first. Variant A keeps the other groups as 8 bits; variant B
// gives them the 4 remaining codes (0,1,4,5), so every group becomes 4 bits.
// Step 2: IGDC compresses the result. Repeat while the output gets smaller
// than the uncompressed data; a trailing byte holds the iteration count.
#include "igdc.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;

static Bytes rd(const char* p) {
    FILE* f = std::fopen(p, "rb");
    if (!f) { std::perror(p); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    Bytes d(static_cast<size_t>(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(d.data(), 1, d.size(), f) != d.size()) std::exit(1);
    std::fclose(f);
    return d;
}

static const int WORDS[12] = {2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
static const int RAW[4] = {0, 1, 4, 5};
static int g_variant = 'A';

static void put64(Bytes& o, uint64_t v) { for (int i = 0; i < 8; ++i) o.push_back(uint8_t(v >> (8 * i))); }
static uint64_t get64(const Bytes& b, size_t at) { uint64_t v = 0; for (int i = 0; i < 8; ++i) v |= uint64_t(b[at + size_t(i)]) << (8 * i); return v; }

// Input: bytes (bits MSB first). Output: header + packed bits.
static Bytes step1(const Bytes& in) {
    const uint64_t L = uint64_t(in.size()) * 8;
    const uint64_t G = (L + 3) / 4;
    auto nib = [&](uint64_t g) {   // 4 bits of group g; the final group is left-padded with zeros
        int v = 0;
        const uint64_t start = g * 4, end = std::min<uint64_t>(start + 4, L);
        for (uint64_t i = start; i < end; ++i) v = (v << 1) | ((in[i >> 3] >> (7 - (i & 7))) & 1);
        return v;
    };
    uint64_t cnt[16] = {0};
    for (uint64_t g = 0; g < G; ++g) ++cnt[nib(g)];
    int order[16];
    for (int i = 0; i < 16; ++i) order[i] = i;
    std::stable_sort(order, order + 16, [&](int a, int b) { return cnt[a] > cnt[b]; });
    int code[16], width[16];
    for (int r = 0; r < 16; ++r) {
        const int v = order[r];
        if (r < 12) { code[v] = WORDS[r]; width[v] = 4; }
        else if (g_variant == 'B') { code[v] = RAW[r - 12]; width[v] = 4; }
        else {   // two 4-bit halves 0a0b 0c0d
            const int a = (v >> 3) & 1, b = (v >> 2) & 1, c = (v >> 1) & 1, d = v & 1;
            code[v] = (((a << 2) | b) << 4) | ((c << 2) | d);
            width[v] = 8;
        }
    }
    Bytes out;
    put64(out, L);
    for (int r = 0; r < 12; ++r) out.push_back(uint8_t(order[r]));
    if (g_variant == 'B') for (int r = 12; r < 16; ++r) out.push_back(uint8_t(order[r]));
    const size_t hdr = out.size() + 8;
    Bytes bits;
    uint64_t nb = 0;
    auto putbits = [&](int v, int w) {
        for (int i = w - 1; i >= 0; --i) { if ((nb & 7) == 0) bits.push_back(0); if ((v >> i) & 1) bits.back() |= uint8_t(0x80 >> (nb & 7)); ++nb; }
    };
    for (uint64_t g = 0; g < G; ++g) { const int v = nib(g); putbits(code[v], width[v]); }
    put64(out, nb);
    (void)hdr;
    out.insert(out.end(), bits.begin(), bits.end());
    return out;
}

static Bytes unstep1(const Bytes& b) {
    size_t at = 0;
    const uint64_t L = get64(b, at); at += 8;
    int order[16];
    const int nord = g_variant == 'B' ? 16 : 12;
    for (int r = 0; r < nord; ++r) order[r] = b[at++];
    const uint64_t nb = get64(b, at); at += 8;
    int dec[16];
    for (int i = 0; i < 16; ++i) dec[i] = -1;
    for (int r = 0; r < 12; ++r) dec[WORDS[r]] = order[r];
    if (g_variant == 'B') for (int r = 0; r < 4; ++r) dec[RAW[r]] = order[12 + r];
    uint64_t p = 0;
    auto get = [&](int w) { int v = 0; for (int i = 0; i < w; ++i) { v = (v << 1) | ((b[at + (p >> 3)] >> (7 - (p & 7))) & 1); ++p; } return v; };
    Bytes out(size_t((L + 7) / 8), 0);
    uint64_t pos = 0;
    const uint64_t G = (L + 3) / 4;
    for (uint64_t g = 0; g < G && p < nb; ++g) {
        int v;
        const int h = get(4);
        if (dec[h] >= 0) v = dec[h];
        else {   // two halves 0a0b 0c0d
            const int h2 = get(4);
            v = (((h >> 2) & 1) << 3) | ((h & 1) << 2) | (((h2 >> 2) & 1) << 1) | (h2 & 1);
        }
        const int w = int(std::min<uint64_t>(4, L - g * 4));
        for (int i = w - 1; i >= 0; --i) { if ((v >> i) & 1) out[pos >> 3] |= uint8_t(0x80 >> (pos & 7)); ++pos; }
    }
    return out;
}

// Variant C (latest description): 11 words (2,3,6,7,8,9,A,B,C,D,E), 0xF pads
// an odd number of nibbles, and D2 is inverted if it has more 0s than 1s.
// Header byte 0: inversion flag; bytes 1..6: the 11 dictionary entries.
static const int WORDS11[11] = {2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14};
static uint64_t g_ones = 0, g_bits = 0;
static Bytes step1C(const Bytes& in) {
    uint64_t cnt[16] = {0};
    for (uint8_t c : in) { ++cnt[c >> 4]; ++cnt[c & 15]; }
    int order[16];
    for (int i = 0; i < 16; ++i) order[i] = i;
    std::stable_sort(order, order + 16, [&](int a, int b) { return cnt[a] > cnt[b]; });
    int word[16];
    for (int i = 0; i < 16; ++i) word[i] = -1;
    for (int r = 0; r < 11; ++r) word[order[r]] = WORDS11[r];
    std::vector<uint8_t> nib;
    nib.reserve(in.size() * 3);
    auto emit = [&](int v) {
        if (word[v] >= 0) nib.push_back(uint8_t(word[v]));
        else { nib.push_back(uint8_t((((v >> 3) & 1) << 2) | ((v >> 2) & 1))); nib.push_back(uint8_t((((v >> 1) & 1) << 2) | (v & 1))); }
    };
    for (uint8_t c : in) { emit(c >> 4); emit(c & 15); }
    if (nib.size() & 1) nib.push_back(15);
    Bytes body(nib.size() / 2);
    uint64_t ones = 0;
    for (size_t i = 0; i < body.size(); ++i) { body[i] = uint8_t(nib[2 * i] << 4 | nib[2 * i + 1]); ones += uint64_t(__builtin_popcount(body[i])); }
    const uint64_t bits = uint64_t(body.size()) * 8;
    const bool inv = ones * 2 < bits;   // more 0s than 1s: invert
    if (inv) { for (auto& b : body) b = uint8_t(~b); ones = bits - ones; }
    g_ones = ones; g_bits = bits;
    Bytes out;
    out.push_back(inv ? 1 : 0);
    for (int r = 0; r < 11; r += 2) out.push_back(uint8_t(order[r] << 4 | (r + 1 < 11 ? order[r + 1] : 0)));
    out.insert(out.end(), body.begin(), body.end());
    return out;
}
static Bytes unstep1C(const Bytes& b) {
    const bool inv = b[0] != 0;
    int dec[16];
    for (int i = 0; i < 16; ++i) dec[i] = -1;
    for (int r = 0; r < 11; ++r) { const uint8_t x = b[1 + size_t(r / 2)]; dec[WORDS11[r]] = (r & 1) ? (x & 15) : (x >> 4); }
    std::vector<uint8_t> nib;
    for (size_t i = 7; i < b.size(); ++i) { const uint8_t x = inv ? uint8_t(~b[i]) : b[i]; nib.push_back(x >> 4); nib.push_back(x & 15); }
    if (!nib.empty() && nib.back() == 15) nib.pop_back();
    std::vector<uint8_t> v4;
    for (size_t i = 0; i < nib.size();) {
        if (dec[nib[i]] >= 0) { v4.push_back(uint8_t(dec[nib[i]])); ++i; }
        else { const int h = nib[i], h2 = nib[i + 1]; v4.push_back(uint8_t((((h >> 2) & 1) << 3) | ((h & 1) << 2) | (((h2 >> 2) & 1) << 1) | (h2 & 1))); i += 2; }
    }
    Bytes out(v4.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = uint8_t(v4[2 * i] << 4 | v4[2 * i + 1]);
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "iterate input A|B generic|enwik\n"); return 1; }
    g_variant = argv[2][0];
    const auto type = std::string(argv[3]) == "enwik" ? igdc::StreamType::TextEnwik : igdc::StreamType::GenericBinary;
    const Bytes orig = rd(argv[1]);
    std::printf("variant %c, IGDC %s, input %zu bytes; plain IGDC on input: %zu\n", g_variant, argv[3], orig.size(), igdc::compress(orig, type).size());
    Bytes d = orig;
    int k = 0;
    while (k < 255) {
        const Bytes d2 = g_variant == 'C' ? step1C(d) : step1(d);
        const Bytes d3 = igdc::compress(d2, type);
        std::printf("  iteration %d: data %zu -> step 1 %zu (%.3fx, %.1f%% ones after inversion) -> IGDC %zu (%.2f%% of the original input)\n",
                    k + 1, d.size(), d2.size(), double(d2.size()) / double(d.size()), g_variant == 'C' ? 100.0 * double(g_ones) / double(g_bits) : 0.0, d3.size(), 100.0 * double(d3.size() + 1) / double(orig.size()));
        if (d3.size() + 1 >= d.size() + 1) break;   // D3' not smaller than D0': stop
        d = d3;
        ++k;
    }
    Bytes out = d;
    out.push_back(uint8_t(k));
    // decode and verify
    Bytes x(out.begin(), out.end() - 1);
    for (int i = 0; i < out.back(); ++i) x = g_variant == 'C' ? unstep1C(igdc::decompress(x)) : unstep1(igdc::decompress(x));
    std::printf("  stopped after %d kept iteration(s): output %zu bytes = %.2f%% of the input; decodes exactly: %s\n",
                k, out.size(), 100.0 * double(out.size()) / double(orig.size()), x == orig ? "yes" : "NO");
    return x == orig ? 0 : 2;
}
