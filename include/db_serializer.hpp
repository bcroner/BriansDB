#pragma once

#include "igdc.hpp"
#include "sparse_bit_table.hpp"
#include "triangle_codec.hpp"
#include "tetra_codec.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace igdc::db_io {

template <typename T>
inline void write_pod(std::ofstream& out, const T& val) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
inline T read_pod(std::ifstream& in) {
    T val{};
    if (!in.read(reinterpret_cast<char*>(&val), sizeof(T))) {
        throw std::runtime_error("Unexpected EOF reading .bdb database file");
    }
    return val;
}

inline void write_blob(std::ofstream& out, std::span<const uint8_t> data) {
    const uint32_t sz = static_cast<uint32_t>(data.size());
    write_pod(out, sz);
    if (sz > 0) {
        out.write(reinterpret_cast<const char*>(data.data()), sz);
    }
}

inline std::vector<uint8_t> read_blob(std::ifstream& in) {
    const uint32_t sz = read_pod<uint32_t>(in);
    std::vector<uint8_t> buf(sz);
    if (sz > 0 && !in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("Truncated blob in .bdb database file");
    }
    return buf;
}

inline void write_tri_archive(std::ofstream& out, const TriangleImageArchive& arch) {
    write_pod(out, arch.orig_width);
    write_pod(out, arch.orig_height);
    write_pod(out, arch.frame_count);
    const size_t raw_bytes = arch.triangles.size() * sizeof(RightTriangle45);
    const auto* ptr = reinterpret_cast<const uint8_t*>(arch.triangles.data());
    write_blob(out, igdc::compress(std::span<const uint8_t>(ptr, raw_bytes), StreamType::Database));
}

inline TriangleImageArchive read_tri_archive(std::ifstream& in) {
    TriangleImageArchive arch;
    arch.orig_width = read_pod<uint32_t>(in);
    arch.orig_height = read_pod<uint32_t>(in);
    arch.frame_count = read_pod<uint16_t>(in);
    std::vector<uint8_t> raw = igdc::decompress(read_blob(in));
    arch.triangles.resize(raw.size() / sizeof(RightTriangle45));
    if (!raw.empty()) {
        std::memcpy(arch.triangles.data(), raw.data(), raw.size());
    }
    return arch;
}

inline void write_tetra_archive(std::ofstream& out, const TetraSceneArchive& arch) {
    write_pod(out, arch.orig_x);
    write_pod(out, arch.orig_y);
    write_pod(out, arch.orig_z);
    write_pod(out, arch.frame_count);
    const size_t raw_bytes = arch.tetras.size() * sizeof(RegularTetrahedron3D);
    const auto* ptr = reinterpret_cast<const uint8_t*>(arch.tetras.data());
    write_blob(out, igdc::compress(std::span<const uint8_t>(ptr, raw_bytes), StreamType::Database));
}

inline TetraSceneArchive read_tetra_archive(std::ifstream& in) {
    TetraSceneArchive arch;
    arch.orig_x = read_pod<uint32_t>(in);
    arch.orig_y = read_pod<uint32_t>(in);
    arch.orig_z = read_pod<uint32_t>(in);
    arch.frame_count = read_pod<uint16_t>(in);
    std::vector<uint8_t> raw = igdc::decompress(read_blob(in));
    arch.tetras.resize(raw.size() / sizeof(RegularTetrahedron3D));
    if (!raw.empty()) {
        std::memcpy(arch.tetras.data(), raw.data(), raw.size());
    }
    return arch;
}

} // namespace igdc::db_io
