#pragma once
// RZN-GD: Brian Croner's integral artificial neural network (RZNAI_AGI)
// trained by gradient descent during compression.
//
// Kept from RZNAI_AGI:
//   * signed integer weights (here 32-bit fixed point, 16 fractional bits);
//   * sparse connections: each source targets FANOUT neurons of the next layer,
//     never the same one twice;
//   * half of the sources send positive weights, half negative (every input is
//     given to both halves, so each input can push either way);
//   * a neuron fires when the sum arriving at it is >= 0;
//   * a connection whose weight reaches 0 is rewired to a different neuron of
//     the next layer with a fresh small weight of its half's sign;
//   * periodic weight decay every DECAY_CYCLES cycles.
// Adjusted so that gradient descent can train it:
//   * a firing neuron passes its sum to the next layer (integer ReLU) rather
//     than a bare 1, so the output depends smoothly on the weights;
//   * the reward/disincentive steps become gradient steps on the coding loss
//     (cross-entropy of the predicted bit): the output error is propagated
//     back through the firing neurons;
//   * a weight that the gradient pushes past zero is rewired (the sign of a
//     connection is fixed by its half, so it cannot change sign in place);
//   * decay shrinks weights by 1/256 instead of halving them.
// The network outputs a logit in the stretch domain (12-bit probabilities).
#include <algorithm>
#include <cstdint>
#include <vector>

namespace rzngd {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 11); }
};

// Fixed point: inputs x in stretch units (1/256 of a logit), weights and
// activations with 16 fractional bits, the output logit in stretch units.
class Net {
public:
    static constexpr int FANOUT = 12;
    static constexpr int FRAC = 16;
    static constexpr uint32_t DECAY_CYCLES = 1u << 20;

    // ls_in / ls_out: learning rates as right shifts (rate = 2^-ls)
    Net(int n_in, int hidden, uint64_t seed, int ls_in, int ls_out)
        : rng_(seed), n_in_(n_in), n_src_(2 * n_in), h_(hidden), ls_in_(ls_in), ls_out_(ls_out),
          w_(size_t(n_src_) * FANOUT), tgt_(size_t(n_src_) * FANOUT), sum_(size_t(hidden)), act_(size_t(hidden)),
          wo_(size_t(hidden)), x_(size_t(n_in)), delta_(size_t(hidden)) {
        for (int i = 0; i < n_src_; ++i) {
            const int s = sign_of(i);
            for (int k = 0; k < FANOUT; ++k) {
                int t;
                do t = int(rng_.next() % uint32_t(h_)); while (has(i, k, t));
                tgt_[idx(i, k)] = t;
                // magnitude 0.01 .. 0.05
                w_[idx(i, k)] = s * int32_t(655 + rng_.next() % 2622);
            }
        }
        for (int j = 0; j < h_; ++j) wo_[size_t(j)] = (j < h_ / 2 ? 1 : -1) * 64;  // ~0.001: starts undecided
    }

    int forward(const int* x) {
        for (int i = 0; i < n_in_; ++i) x_[size_t(i)] = x[i];
        std::fill(sum_.begin(), sum_.end(), 0);
        for (int i = 0; i < n_src_; ++i) {
            const int64_t v = src_val(i);
            if (v == 0) continue;
            for (int k = 0; k < FANOUT; ++k) sum_[size_t(tgt_[idx(i, k)])] += v * w_[idx(i, k)];   // 24 fractional bits
        }
        int64_t z = 0;
        for (int j = 0; j < h_; ++j) {
            int64_t a = sum_[size_t(j)] >= 0 ? (sum_[size_t(j)] >> 8) : 0;    // fires when >= 0; 16 fractional bits
            if (a > (int64_t(64) << FRAC)) a = int64_t(64) << FRAC;
            act_[size_t(j)] = int32_t(a);
            z += a * wo_[size_t(j)];                                          // 32 fractional bits
        }
        z_ = int(std::max<int64_t>(-2047, std::min<int64_t>(2047, z >> 24)));   // stretch units (8 fractional bits)
        return z_;
    }

    // g = (bit << 12) - p12: error of the network's own prediction
    void learn(int g) {
        for (int j = 0; j < h_; ++j) {
            const int64_t a = act_[size_t(j)];
            delta_[size_t(j)] = sum_[size_t(j)] >= 0 ? (int64_t(g) * wo_[size_t(j)]) >> 12 : 0;   // 16 frac
            if (a == 0) continue;
            const int s = j < h_ / 2 ? 1 : -1;
            int64_t nw = wo_[size_t(j)] + ((int64_t(g) * a) >> (12 + ls_out_));
            if (nw * s <= 0) nw = s * 16;                                     // sign is fixed by the half: restart small
            wo_[size_t(j)] = int32_t(std::max<int64_t>(-(1ll << 22), std::min<int64_t>(1ll << 22, nw)));
        }
        for (int i = 0; i < n_src_; ++i) {
            const int64_t v = src_val(i);
            if (v == 0) continue;
            const int s = sign_of(i);
            for (int k = 0; k < FANOUT; ++k) {
                const size_t e = idx(i, k);
                const int64_t d = delta_[size_t(tgt_[e])];
                if (d == 0) continue;
                int64_t nw = int64_t(w_[e]) + ((d * v) >> (8 + ls_in_));
                if (nw * s <= 0) {   // gradient pushed it past zero: rewire to another neuron
                    int t, tries = 0;
                    do t = int(rng_.next() % uint32_t(h_)); while (has(i, FANOUT, t) && ++tries < 16);
                    if (tries < 16) tgt_[e] = t;
                    nw = s * 655;
                }
                w_[e] = int32_t(std::max<int64_t>(-(1ll << 22), std::min<int64_t>(1ll << 22, nw)));
            }
        }
        if (++cycles_ % DECAY_CYCLES == 0) {
            for (auto& w : w_) { const int32_t s = w > 0 ? 1 : -1; w -= w >> 8; if (w == 0) w = s; }
            for (auto& w : wo_) { const int32_t s = w > 0 ? 1 : -1; w -= w >> 8; if (w == 0) w = s; }
        }
    }

private:
    size_t idx(int i, int k) const { return size_t(i) * FANOUT + size_t(k); }
    int sign_of(int i) const { return i < n_in_ ? 1 : -1; }
    int64_t src_val(int i) const { return x_[size_t(i < n_in_ ? i : i - n_in_)]; }
    bool has(int i, int upto, int t) const {
        for (int k = 0; k < upto; ++k) if (tgt_[idx(i, k)] == t) return true;
        return false;
    }

    Rng rng_;
    int n_in_, n_src_, h_, ls_in_, ls_out_;
    std::vector<int32_t> w_, tgt_;
    std::vector<int64_t> sum_;
    std::vector<int32_t> act_, wo_;
    std::vector<int32_t> x_;
    std::vector<int64_t> delta_;
    int z_ = 0;
    uint64_t cycles_ = 0;
};

// Variant with local training: every hidden neuron predicts the bit from its
// own sparse inputs and is trained on its own error (gradient of its own coding
// loss); the output neuron mixes the hidden predictions and is trained on the
// final error. Signs, sparsity, rewiring and decay as above.
class LocalNet {
public:
    static constexpr int FANOUT = 12;
    static constexpr uint32_t DECAY_CYCLES = 1u << 20;

    LocalNet(int n_in, int hidden, uint64_t seed, int ls_in, int ls_out)
        : rng_(seed), n_in_(n_in), n_src_(2 * n_in), h_(hidden), ls_in_(ls_in), ls_out_(ls_out),
          w_(size_t(n_src_) * FANOUT), tgt_(size_t(n_src_) * FANOUT), sum_(size_t(hidden)), st_(size_t(hidden)),
          ph_(size_t(hidden)), wo_(size_t(hidden)), x_(size_t(n_in)) {
        for (int i = 0; i < n_src_; ++i) {
            const int s = i < n_in_ ? 1 : -1;
            for (int k = 0; k < FANOUT; ++k) {
                int t;
                do t = int(rng_.next() % uint32_t(h_)); while (has(i, k, t));
                tgt_[idx(i, k)] = t;
                w_[idx(i, k)] = s * int32_t(1 + rng_.next() % 4096);       // up to 1/16 (16 fractional bits)
            }
        }
        for (int j = 0; j < h_; ++j) wo_[size_t(j)] = (j < h_ / 2 ? 1 : -1) * (65536 / h_);
    }

    int forward(const int* x) {
        for (int i = 0; i < n_in_; ++i) x_[size_t(i)] = x[i];
        std::fill(sum_.begin(), sum_.end(), 0);
        for (int i = 0; i < n_src_; ++i) {
            const int64_t v = x_[size_t(i < n_in_ ? i : i - n_in_)];
            if (v == 0) continue;
            for (int k = 0; k < FANOUT; ++k) sum_[size_t(tgt_[idx(i, k)])] += v * w_[idx(i, k)];
        }
        int64_t z = 0;
        for (int j = 0; j < h_; ++j) {
            const int st = int(std::max<int64_t>(-2047, std::min<int64_t>(2047, sum_[size_t(j)] >> 16)));
            st_[size_t(j)] = st;
            ph_[size_t(j)] = sq_(st);
            z += int64_t(st) * wo_[size_t(j)];
        }
        z_ = int(std::max<int64_t>(-2047, std::min<int64_t>(2047, z >> 16)));
        return z_;
    }

    // bit: the coded bit; p_out: the network's output probability (12-bit)
    void learn(int bit, int p_out) {
        const int go = (bit << 12) - p_out;
        for (int j = 0; j < h_; ++j) {   // output neuron
            const int s = j < h_ / 2 ? 1 : -1;
            int64_t nw = wo_[size_t(j)] + ((int64_t(go) * st_[size_t(j)]) >> ls_out_);
            if (nw * s <= 0) nw = s * 64;
            wo_[size_t(j)] = int32_t(std::max<int64_t>(-(1 << 22), std::min<int64_t>(1 << 22, nw)));
        }
        for (int i = 0; i < n_src_; ++i) {   // hidden neurons, each on its own error
            const int64_t v = x_[size_t(i < n_in_ ? i : i - n_in_)];
            if (v == 0) continue;
            const int s = i < n_in_ ? 1 : -1;
            for (int k = 0; k < FANOUT; ++k) {
                const size_t e = idx(i, k);
                const int gh = (bit << 12) - ph_[size_t(tgt_[e])];
                int64_t nw = int64_t(w_[e]) + ((int64_t(gh) * v) >> ls_in_);
                if (nw * s <= 0) {   // pushed past zero: rewire
                    int t, tries = 0;
                    do t = int(rng_.next() % uint32_t(h_)); while (has(i, FANOUT, t) && ++tries < 16);
                    if (tries < 16) tgt_[e] = t;
                    nw = s * 256;
                }
                w_[e] = int32_t(std::max<int64_t>(-(1 << 22), std::min<int64_t>(1 << 22, nw)));
            }
        }
        if (++cycles_ % DECAY_CYCLES == 0) {
            for (auto& w : w_) { const int32_t s = w > 0 ? 1 : -1; w -= w >> 8; if (w == 0) w = s; }
        }
    }

    void set_squash(int (*f)(int)) { sq_ = f; }

private:
    size_t idx(int i, int k) const { return size_t(i) * FANOUT + size_t(k); }
    bool has(int i, int upto, int t) const {
        for (int k = 0; k < upto; ++k) if (tgt_[idx(i, k)] == t) return true;
        return false;
    }
    Rng rng_;
    int n_in_, n_src_, h_, ls_in_, ls_out_;
    std::vector<int32_t> w_, tgt_;
    std::vector<int64_t> sum_;
    std::vector<int32_t> st_, ph_, wo_, x_;
    int (*sq_)(int) = nullptr;
    int z_ = 0;
    uint64_t cycles_ = 0;
};

}  // namespace rzngd
