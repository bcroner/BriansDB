// Online byte-level LSTM for tcm.
//
// Predicts a distribution over the next byte from the bytes seen so far.
// Trained while compressing: every T bytes it backpropagates through the
// last T steps (truncated BPTT) and takes one Adam step. Compressor and
// decompressor run the same arithmetic in the same order, so predictions
// match exactly when both use the same binary.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>   // Apple silicon and other 64-bit ARM
#endif

namespace lstm {

static inline float dot(const float* a, const float* b, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    float s = _mm_cvtss_f32(h);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#elif defined(__ARM_NEON)
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

// y += a * x
static inline void axpy(float* y, float a, const float* x, int n) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
#elif defined(__ARM_NEON)
    const float32x4_t va = vdupq_n_f32(a);
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    for (; i < n; ++i) y[i] += a * x[i];
#else
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
#endif
}

static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct Adam {
    std::vector<float> m, v;
    void init(size_t n) { m.assign(n, 0); v.assign(n, 0); }
    void step(float* w, float* g, size_t n, float lr, float b1, float b2, float c1, float c2, size_t off = 0) {
        float* m = this->m.data() + off;
        float* v = this->v.data() + off;
        size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256 vb1 = _mm256_set1_ps(b1), vb1c = _mm256_set1_ps(1 - b1), vb2 = _mm256_set1_ps(b2), vb2c = _mm256_set1_ps(1 - b2);
        const __m256 vlo = _mm256_set1_ps(-4.0f), vhi = _mm256_set1_ps(4.0f), vc1 = _mm256_set1_ps(lr * c1), vc2 = _mm256_set1_ps(c2);
        const __m256 veps = _mm256_set1_ps(1e-6f), vz = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const __m256 gi = _mm256_min_ps(vhi, _mm256_max_ps(vlo, _mm256_loadu_ps(g + i)));
            const __m256 mi = _mm256_add_ps(_mm256_mul_ps(vb1, _mm256_loadu_ps(&m[i])), _mm256_mul_ps(vb1c, gi));
            const __m256 vi = _mm256_add_ps(_mm256_mul_ps(vb2, _mm256_loadu_ps(&v[i])), _mm256_mul_ps(vb2c, _mm256_mul_ps(gi, gi)));
            _mm256_storeu_ps(&m[i], mi);
            _mm256_storeu_ps(&v[i], vi);
            const __m256 den = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(vi, vc2)), veps);
            _mm256_storeu_ps(w + i, _mm256_sub_ps(_mm256_loadu_ps(w + i), _mm256_div_ps(_mm256_mul_ps(vc1, mi), den)));
            _mm256_storeu_ps(g + i, vz);
        }
#endif
        for (; i < n; ++i) {
            float gi = std::max(-4.0f, std::min(4.0f, g[i]));
            m[i] = b1 * m[i] + (1 - b1) * gi;
            v[i] = b2 * v[i] + (1 - b2) * gi * gi;
            w[i] -= lr * (m[i] * c1) / (std::sqrt(v[i] * c2) + 1e-6f);
            g[i] = 0;
        }
    }
};

class Model {
public:
    // cells per layer, layers, BPTT horizon, Adam learning rate
    Model(int cells, int layers, int horizon, float lr, uint64_t seed = 1)
        : N(cells), L(layers), T(horizon), lr_(lr), rng_(seed) {
        Ls.resize(size_t(L));
        for (int l = 0; l < L; ++l) {
            Layer& y = Ls[size_t(l)];
            y.D = (l > 0 ? N : 0) + N;
            y.W.resize(size_t(4 * N) * size_t(y.D));
            y.U.resize(size_t(256) * size_t(4 * N));
            y.b.assign(size_t(4 * N), 0);
            const float r = 1.0f / std::sqrt(float(y.D + 1));
            for (auto& w : y.W) w = r * uni();
            for (auto& w : y.U) w = 0.5f * uni();
            for (int j = 0; j < N; ++j) y.b[size_t(N + j)] = 1.0f;   // forget gate bias
            y.gW.assign(y.W.size(), 0); y.gU.assign(y.U.size(), 0); y.gb.assign(y.b.size(), 0);
            y.aW.init(y.W.size()); y.aU.init(y.U.size()); y.ab.init(y.b.size());
            y.h.assign(size_t(N), 0); y.c.assign(size_t(N), 0);
            y.sx.resize(size_t(T) * size_t(y.D));
            y.sg.resize(size_t(T) * size_t(4 * N));
            y.sc.resize(size_t(T) * size_t(N));
            y.scp.resize(size_t(T) * size_t(N));
            y.sh.resize(size_t(T) * size_t(N));
            y.dh.resize(size_t(N)); y.dhn.assign(size_t(N), 0); y.dcn.assign(size_t(N), 0);
            y.dz.resize(size_t(4 * N)); y.dx.resize(size_t(y.D));
        }
        H = L * N;
        Wo.resize(size_t(256) * size_t(H));
        bo.assign(256, 0);
        const float r = 1.0f / std::sqrt(float(H));
        for (auto& w : Wo) w = r * uni();
        gWo.assign(Wo.size(), 0); gbo.assign(256, 0);
        aWo.init(Wo.size()); abo.init(256);
        hcat.assign(size_t(H), 0);
        sp.resize(size_t(T) * 256);
        shc.resize(size_t(T) * size_t(H));
        sin_.resize(size_t(T));
        stgt.resize(size_t(T));
        dlog.resize(256);
        for (int k = 0; k < 256; ++k) p_[k] = 1.0f / 256;
        cum_from_p();
    }

    // Called once per byte with the byte just coded.
    void update(uint8_t c) {
        if (have_step_) {
            stgt[size_t(t_)] = c;
            if (++t_ == T) { train(); t_ = 0; }
        }
        step(c);
        have_step_ = true;
    }

    // Probability (12-bit, 1..4095) that the next bit is 1, given the bits of
    // the current byte seen so far (c0 = 1 followed by those bits).
    int p_bit(int c0, int bitpos) const {
        const int v = c0 - (1 << bitpos);
        const int w = 8 - bitpos;
        const int lo = v << w, hi = (v + 1) << w, mid = (lo + hi) >> 1;
        const double tot = cum_[hi] - cum_[lo], one = cum_[hi] - cum_[mid];
        int p = int(4096.0 * one / (tot > 1e-30 ? tot : 1e-30));
        return std::max(1, std::min(4095, p));
    }
    // Probability of the most likely next byte, as a confidence signal.
    float top() const { return top_; }
    int top_byte() const { return top_byte_; }

private:
    struct Layer {
        int D;
        std::vector<float> W, U, b, gW, gU, gb;
        Adam aW, aU, ab;
        std::vector<float> h, c;
        std::vector<float> sx, sg, sc, scp, sh;   // per step: input, gates, cell, prev cell, hidden
        std::vector<float> dh, dhn, dcn, dz, dx;
    };

    float uni() { rng_ = rng_ * 6364136223846793005ull + 1442695040888963407ull; return float(int64_t(rng_ >> 40) - (1ll << 23)) / float(1 << 23); }

    void step(uint8_t c) {
        sin_[size_t(t_)] = c;
        for (int l = 0; l < L; ++l) {
            Layer& y = Ls[size_t(l)];
            float* x = &y.sx[size_t(t_) * size_t(y.D)];
            int k = 0;
            if (l > 0) { std::memcpy(x, Ls[size_t(l - 1)].h.data(), sizeof(float) * size_t(N)); k = N; }
            std::memcpy(x + k, y.h.data(), sizeof(float) * size_t(N));
            float* g = &y.sg[size_t(t_) * size_t(4 * N)];
            const float* u = &y.U[size_t(c) * size_t(4 * N)];
            for (int r = 0; r < 4 * N; ++r) g[r] = y.b[size_t(r)] + u[r] + dot(&y.W[size_t(r) * size_t(y.D)], x, y.D);
            float* cp = &y.scp[size_t(t_) * size_t(N)];
            float* cc = &y.sc[size_t(t_) * size_t(N)];
            float* hh = &y.sh[size_t(t_) * size_t(N)];
            for (int j = 0; j < N; ++j) {
                const float ig = sigm(g[j]), fg = sigm(g[N + j]), og = sigm(g[2 * N + j]), gg = std::tanh(g[3 * N + j]);
                g[j] = ig; g[N + j] = fg; g[2 * N + j] = og; g[3 * N + j] = gg;
                cp[j] = y.c[size_t(j)];
                float cn = fg * y.c[size_t(j)] + ig * gg;
                cn = std::max(-30.0f, std::min(30.0f, cn));
                y.c[size_t(j)] = cn; cc[j] = cn;
                const float hv = og * std::tanh(cn);
                y.h[size_t(j)] = hv; hh[j] = hv;
            }
            std::memcpy(&hcat[size_t(l) * size_t(N)], y.h.data(), sizeof(float) * size_t(N));
        }
        std::memcpy(&shc[size_t(t_) * size_t(H)], hcat.data(), sizeof(float) * size_t(H));
        float mx = -1e30f;
        float z[256];
        for (int k = 0; k < 256; ++k) { z[k] = bo[size_t(k)] + dot(&Wo[size_t(k) * size_t(H)], hcat.data(), H); mx = std::max(mx, z[k]); }
        float s = 0;
        for (int k = 0; k < 256; ++k) { z[k] = std::exp(z[k] - mx); s += z[k]; }
        const float inv = 1.0f / s;
        float* ps = &sp[size_t(t_) * 256];
        for (int k = 0; k < 256; ++k) { p_[k] = z[k] * inv; ps[k] = p_[k]; }
        cum_from_p();
    }

    void cum_from_p() {
        cum_[0] = 0;
        top_ = 0; top_byte_ = 0;
        for (int k = 0; k < 256; ++k) {
            cum_[k + 1] = cum_[k] + double(p_[k]);
            if (p_[k] > top_) { top_ = p_[k]; top_byte_ = k; }
        }
    }

    void train() {
        for (int t = 0; t < T; ++t) used_[sin_[size_t(t)]] = 1;
        for (auto& y : Ls) { std::fill(y.dhn.begin(), y.dhn.end(), 0.0f); std::fill(y.dcn.begin(), y.dcn.end(), 0.0f); }
        for (int t = T - 1; t >= 0; --t) {
            const float* ps = &sp[size_t(t) * 256];
            const float* hc = &shc[size_t(t) * size_t(H)];
            for (int k = 0; k < 256; ++k) dlog[size_t(k)] = ps[k];
            dlog[stgt[size_t(t)]] -= 1.0f;
            for (int l = 0; l < L; ++l) std::memcpy(Ls[size_t(l)].dh.data(), Ls[size_t(l)].dhn.data(), sizeof(float) * size_t(N));
            for (int k = 0; k < 256; ++k) {
                const float d = dlog[size_t(k)];
                gbo[size_t(k)] += d;
                if (d > -1e-6f && d < 1e-6f) continue;
                float* wr = &Wo[size_t(k) * size_t(H)];
                axpy(&gWo[size_t(k) * size_t(H)], d, hc, H);
                for (int l = 0; l < L; ++l) axpy(Ls[size_t(l)].dh.data(), d, wr + size_t(l) * size_t(N), N);
            }
            for (int l = L - 1; l >= 0; --l) {
                Layer& y = Ls[size_t(l)];
                const float* g = &y.sg[size_t(t) * size_t(4 * N)];
                const float* cc = &y.sc[size_t(t) * size_t(N)];
                const float* cp = &y.scp[size_t(t) * size_t(N)];
                const float* x = &y.sx[size_t(t) * size_t(y.D)];
                for (int j = 0; j < N; ++j) {
                    const float ig = g[j], fg = g[N + j], og = g[2 * N + j], gg = g[3 * N + j];
                    const float tc = std::tanh(cc[j]);
                    const float dhv = y.dh[size_t(j)];
                    const float dc = dhv * og * (1 - tc * tc) + y.dcn[size_t(j)];
                    y.dz[size_t(j)] = dc * gg * ig * (1 - ig);
                    y.dz[size_t(N + j)] = dc * cp[j] * fg * (1 - fg);
                    y.dz[size_t(2 * N + j)] = dhv * tc * og * (1 - og);
                    y.dz[size_t(3 * N + j)] = dc * ig * (1 - gg * gg);
                    y.dcn[size_t(j)] = dc * fg;
                }
                std::fill(y.dx.begin(), y.dx.end(), 0.0f);
                float* gu = &y.gU[size_t(sin_[size_t(t)]) * size_t(4 * N)];
                for (int r = 0; r < 4 * N; ++r) {
                    const float d = y.dz[size_t(r)];
                    y.gb[size_t(r)] += d;
                    gu[r] += d;
                    axpy(&y.gW[size_t(r) * size_t(y.D)], d, x, y.D);
                    axpy(y.dx.data(), d, &y.W[size_t(r) * size_t(y.D)], y.D);
                }
                int k = 0;
                if (l > 0) { axpy(Ls[size_t(l - 1)].dh.data(), 1.0f, y.dx.data(), N); k = N; }
                std::memcpy(y.dhn.data(), y.dx.data() + k, sizeof(float) * size_t(N));
            }
        }
        ++nsteps_;
        const float b1 = 0.9f, b2 = 0.9999f;
        const float c1 = 1.0f / (1.0f - std::pow(b1, float(nsteps_)));
        const float c2 = 1.0f / (1.0f - std::pow(b2, float(std::min<uint64_t>(nsteps_, 100000))));
        const float lr = lr_;
        for (auto& y : Ls) {
            y.aW.step(y.W.data(), y.gW.data(), y.W.size(), lr, b1, b2, c1, c2);
            for (int r = 0; r < 256; ++r) if (used_[r]) {
                const size_t o = size_t(r) * size_t(4 * N);
                y.aU.step(y.U.data() + o, y.gU.data() + o, size_t(4 * N), lr, b1, b2, c1, c2, o);
            }
            y.ab.step(y.b.data(), y.gb.data(), y.b.size(), lr, b1, b2, c1, c2);
        }
        std::memset(used_, 0, sizeof used_);
        aWo.step(Wo.data(), gWo.data(), Wo.size(), lr, b1, b2, c1, c2);
        abo.step(bo.data(), gbo.data(), bo.size(), lr, b1, b2, c1, c2);
    }

    int N, L, T, H = 0;
    float lr_;
    uint64_t rng_;
    std::vector<Layer> Ls;
    std::vector<float> Wo, bo, gWo, gbo, hcat, sp, shc, dlog;
    Adam aWo, abo;
    std::vector<uint8_t> sin_, stgt;
    float p_[256];
    uint8_t used_[256] = {0};
    double cum_[257];
    float top_ = 0;
    int top_byte_ = 0;
    int t_ = 0;
    bool have_step_ = false;
    uint64_t nsteps_ = 0;
};

}  // namespace lstm
