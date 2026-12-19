#pragma once
// RZN: Brian Croner's integral artificial neural network (github.com/bcroner/RZNAI_AGI),
// adapted as a bit-prediction model for tcm.
//
// As in the RZNAI_AGI specification:
//   * weights are signed integers; half of each layer's neurons send positive
//     values to the next layer, half send negative values;
//   * connections are sparse: each input bit or neuron targets FANOUT neurons
//     of the next layer, never the same one twice;
//   * a neuron fires when the sum of the weights arriving from firing inputs /
//     neurons of the previous layer is >= 0;
//   * reward (prediction right): every firing unit's outgoing weights grow in
//     magnitude by INC (positive +INC, negative -INC);
//   * disincentive (prediction wrong): they shrink toward zero by INC;
//   * a weight that reaches 0 is rewired to a different neuron of the next layer
//     with a fresh nonzero weight;
//   * every DECAY_CYCLES cycles all weights are halved (magnitude >> 1).
//
// For compression the "action" is the predicted bit: the output neuron's sum
// z >= 0 predicts 1. The model gives the mixer two inputs: z (scaled) and the
// prediction of an adaptive table indexed by the last layer's firing pattern.
#include <algorithm>
#include <cstdint>
#include <vector>

#ifndef RZN_CREDIT
#define RZN_CREDIT 0
#endif

namespace rzn {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return uint32_t(s >> 11);
    }
};

struct Layer {
    int n_src, n_dst, fan;
    std::vector<int32_t> w;    // n_src * fan, sign fixed by the source's half
    std::vector<int32_t> tgt;  // n_src * fan
};

class Net {
public:
    static constexpr int FANOUT = 8;
    static constexpr int INC = 1;
    static constexpr uint32_t DECAY_CYCLES = 1u << 20;

    Net(int n_in, int hidden, int layers, uint64_t seed) : rng_(seed), n_in_(n_in), h_(hidden) {
        int src = n_in;
        for (int l = 0; l < layers; ++l) {
            layers_.push_back(make(src, hidden, positive_half(src, l == 0)));
            src = hidden;
        }
        fire_.assign(layers, std::vector<uint8_t>(size_t(hidden), 0));
        out_w_.resize(size_t(hidden));
        for (int j = 0; j < hidden; ++j) out_w_[size_t(j)] = j < hidden / 2 ? 1 + int(rng_.next() % 4) : -(1 + int(rng_.next() % 4));
        sums_.resize(size_t(hidden));
    }

    // inputs: n_in bits. Returns the output sum z.
    int forward(const std::vector<uint8_t>& in) {
        in_ = in;
        const std::vector<uint8_t>* src = &in_;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Layer& L = layers_[l];
            std::fill(sums_.begin(), sums_.end(), 0);
            for (int i = 0; i < L.n_src; ++i)
                if ((*src)[size_t(i)])
                    for (int k = 0; k < L.fan; ++k) sums_[size_t(L.tgt[size_t(i) * L.fan + k])] += L.w[size_t(i) * L.fan + k];
            for (int j = 0; j < h_; ++j) fire_[l][size_t(j)] = sums_[size_t(j)] >= 0;
            src = &fire_[l];
        }
        z_ = 0;
        for (int j = 0; j < h_; ++j) if (fire_.back()[size_t(j)]) z_ += out_w_[size_t(j)];
        return z_;
    }

    // firing pattern of the last layer, hashed
    uint32_t pattern_hash() const {
        uint32_t h = 0x811C9DC5u;
        for (int j = 0; j < h_; ++j) h = (h ^ fire_.back()[size_t(j)]) * 0x01000193u;
        return h;
    }

    void learn(int bit) {
        const bool reward = (z_ >= 0) == (bit != 0);
        const std::vector<uint8_t>* src = &in_;
        for (size_t l = 0; l < layers_.size(); ++l) {
            Layer& L = layers_[l];
            for (int i = 0; i < L.n_src; ++i) {
                if (!(*src)[size_t(i)]) continue;
                for (int k = 0; k < L.fan; ++k) adjust(L, size_t(i) * L.fan + k, i, reward);
            }
            src = &fire_[l];
        }
        for (int j = 0; j < h_; ++j) {
            if (!fire_.back()[size_t(j)]) continue;
            int32_t& w = out_w_[size_t(j)];
            const int s = w > 0 ? 1 : -1;
#if RZN_CREDIT
            // variant: credit by agreement with the correct bit (not in the original rule)
            const bool agrees = (s > 0) == (bit != 0);
            w += agrees ? s * INC : -s * INC;
            (void)reward;
#else
            w += reward ? s * INC : -s * INC;
#endif
            if (w == 0) w = s;  // the output neuron has one target: keep it, restart its weight
        }
        if (++cycles_ % DECAY_CYCLES == 0) decay();
    }

private:
    static std::vector<int> positive_half(int src, bool) { return std::vector<int>(size_t(src)); }

    Layer make(int src, int dst, const std::vector<int>&) {
        Layer L{src, dst, std::min(FANOUT, dst), {}, {}};
        L.w.resize(size_t(src) * L.fan);
        L.tgt.resize(size_t(src) * L.fan);
        for (int i = 0; i < src; ++i) {
            const int sign = i < src / 2 ? 1 : -1;
            for (int k = 0; k < L.fan; ++k) {
                int t;
                do t = int(rng_.next() % uint32_t(dst)); while (has_target(L, i, k, t));
                L.tgt[size_t(i) * L.fan + k] = t;
                L.w[size_t(i) * L.fan + k] = sign * (1 + int(rng_.next() % 4));
            }
        }
        return L;
    }

    static bool has_target(const Layer& L, int i, int upto, int t) {
        for (int k = 0; k < upto; ++k) if (L.tgt[size_t(i) * L.fan + k] == t) return true;
        return false;
    }

    void adjust(Layer& L, size_t e, int i, bool reward) {
        int32_t& w = L.w[e];
        const int s = i < L.n_src / 2 ? 1 : -1;
        w += reward ? s * INC : -s * INC;
        if (w == 0) {  // rewire to a different neuron of the next layer
            const int k = int(e % size_t(L.fan));
            int t;
            int tries = 0;
            do t = int(rng_.next() % uint32_t(L.n_dst)); while (has_target(L, i, L.fan, t) && ++tries < 16);
            if (tries < 16) L.tgt[e] = t;
            (void)k;
            w = s;
        }
    }

    void decay() {
        for (auto& L : layers_)
            for (auto& w : L.w) { const int s = w > 0 ? 1 : -1; w = s * std::max(1, std::abs(w) >> 1); }
        for (auto& w : out_w_) { const int s = w > 0 ? 1 : -1; w = s * std::max(1, std::abs(w) >> 1); }
    }

    Rng rng_;
    int n_in_, h_;
    std::vector<Layer> layers_;
    std::vector<std::vector<uint8_t>> fire_;
    std::vector<int32_t> out_w_;
    std::vector<int32_t> sums_;
    std::vector<uint8_t> in_;
    int z_ = 0;
    uint64_t cycles_ = 0;
};

}  // namespace rzn
