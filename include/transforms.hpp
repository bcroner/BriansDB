#pragma once

#include "igdc.hpp"
#include "enwik_transform.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace igdc {

inline std::vector<uint8_t> forward_db_transform(std::span<const uint8_t> input, size_t stride = 32) {
    if (input.size() < stride * 2) {
        return std::vector<uint8_t>(input.begin(), input.end());
    }
    const size_t rows = input.size() / stride;
    const size_t aligned_bytes = rows * stride;
    std::vector<uint8_t> out(input.size());

    for (size_t col = 0; col < stride; ++col) {
        uint8_t prev = 0;
        for (size_t row = 0; row < rows; ++row) {
            const uint8_t val = input[row * stride + col];
            out[col * rows + row] = static_cast<uint8_t>(val - prev);
            prev = val;
        }
    }
    for (size_t i = aligned_bytes; i < input.size(); ++i) {
        out[i] = input[i];
    }
    return out;
}

inline std::vector<uint8_t> inverse_db_transform(std::span<const uint8_t> input, size_t stride = 32) {
    if (input.size() < stride * 2) {
        return std::vector<uint8_t>(input.begin(), input.end());
    }
    const size_t rows = input.size() / stride;
    const size_t aligned_bytes = rows * stride;
    std::vector<uint8_t> out(input.size());

    for (size_t col = 0; col < stride; ++col) {
        uint8_t acc = 0;
        for (size_t row = 0; row < rows; ++row) {
            acc = static_cast<uint8_t>(acc + input[col * rows + row]);
            out[row * stride + col] = acc;
        }
    }
    for (size_t i = aligned_bytes; i < input.size(); ++i) {
        out[i] = input[i];
    }
    return out;
}

inline std::vector<uint8_t> forward_video4k_transform(std::span<const uint8_t> rgb) {
    const size_t pixels = rgb.size() / 3;
    if (pixels == 0) {
        return std::vector<uint8_t>(rgb.begin(), rgb.end());
    }

    std::vector<uint8_t> out(rgb.size());
    uint8_t* y_plane  = out.data();
    uint8_t* co_plane = out.data() + pixels;
    uint8_t* cg_plane = out.data() + (2 * pixels);

    uint8_t prev_y = 0, prev_co = 0, prev_cg = 0;
    for (size_t i = 0; i < pixels; ++i) {
        const int r = rgb[i * 3 + 0];
        const int g = rgb[i * 3 + 1];
        const int b = rgb[i * 3 + 2];

        const uint8_t co = static_cast<uint8_t>(r - b);
        const int t = b + (static_cast<int8_t>(co) >> 1);
        const uint8_t cg = static_cast<uint8_t>(g - t);
        const uint8_t y  = static_cast<uint8_t>(t + (static_cast<int8_t>(cg) >> 1));

        y_plane[i]  = static_cast<uint8_t>(y - prev_y);
        co_plane[i] = static_cast<uint8_t>(co - prev_co);
        cg_plane[i] = static_cast<uint8_t>(cg - prev_cg);

        prev_y = y;
        prev_co = co;
        prev_cg = cg;
    }

    for (size_t i = pixels * 3; i < rgb.size(); ++i) {
        out[i] = rgb[i];
    }
    return out;
}

inline std::vector<uint8_t> inverse_video4k_transform(std::span<const uint8_t> planar) {
    const size_t pixels = planar.size() / 3;
    if (pixels == 0) {
        return std::vector<uint8_t>(planar.begin(), planar.end());
    }

    std::vector<uint8_t> rgb(planar.size());
    const uint8_t* y_plane  = planar.data();
    const uint8_t* co_plane = planar.data() + pixels;
    const uint8_t* cg_plane = planar.data() + (2 * pixels);

    uint8_t y = 0, co = 0, cg = 0;
    for (size_t i = 0; i < pixels; ++i) {
        y  = static_cast<uint8_t>(y + y_plane[i]);
        co = static_cast<uint8_t>(co + co_plane[i]);
        cg = static_cast<uint8_t>(cg + cg_plane[i]);

        const int t = static_cast<int>(y) - (static_cast<int8_t>(cg) >> 1);
        const uint8_t g = static_cast<uint8_t>(cg + t);
        const uint8_t b = static_cast<uint8_t>(t - (static_cast<int8_t>(co) >> 1));
        const uint8_t r = static_cast<uint8_t>(co + b);

        rgb[i * 3 + 0] = r;
        rgb[i * 3 + 1] = g;
        rgb[i * 3 + 2] = b;
    }

    for (size_t i = pixels * 3; i < planar.size(); ++i) {
        rgb[i] = planar[i];
    }
    return rgb;
}

inline std::vector<uint8_t> apply_forward_transform(std::span<const uint8_t> input, StreamType type) {
    switch (type) {
        case StreamType::Database:
            return forward_db_transform(input);
        case StreamType::Video4K:
            return forward_video4k_transform(input);
        case StreamType::TextEnwik:
            return forward_enwik_transform(input);
        case StreamType::Text:
            return forward_text_transform(input);
        default:
            return std::vector<uint8_t>(input.begin(), input.end());
    }
}

inline std::vector<uint8_t> apply_inverse_transform(std::span<const uint8_t> input, StreamType type) {
    switch (type) {
        case StreamType::Database:
            return inverse_db_transform(input);
        case StreamType::Video4K:
            return inverse_video4k_transform(input);
        case StreamType::TextEnwik:
            return inverse_enwik_transform(input);
        case StreamType::Text:
            return inverse_text_transform(input);
        default:
            return std::vector<uint8_t>(input.begin(), input.end());
    }
}

} // namespace igdc
