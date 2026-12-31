#pragma once

#include "igdc.hpp"
#include "sparse_bit_table.hpp"
#include "triangle_codec.hpp"
#include "tetra_codec.hpp"
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <istream>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace igdc::db_io {

template <typename T>
inline void write_pod(std::ostream& out, const T& val) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
inline T read_pod(std::istream& in) {
    T val{};
    if (!in.read(reinterpret_cast<char*>(&val), sizeof(T))) {
        throw std::runtime_error("Unexpected EOF reading .bdb database file");
    }
    return val;
}

// uint32 size, then the bytes. A blob of 4 GiB or more has the marker
// 0xFFFFFFFF as its size and the real size after it as a uint64.
inline void write_blob(std::ostream& out, std::span<const uint8_t> data) {
    constexpr uint32_t kBig = 0xFFFFFFFFU;
    if (data.size() >= kBig) {
        write_pod(out, kBig);
        write_pod(out, static_cast<uint64_t>(data.size()));
    } else {
        write_pod(out, static_cast<uint32_t>(data.size()));
    }
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
}

// Reads n bytes, growing the buffer as they arrive, so that a damaged size
// field cannot ask for more memory than the file holds.
inline std::vector<uint8_t> read_bytes(std::istream& in, uint64_t n) {
    std::vector<uint8_t> buf;
    while (buf.size() < n) {
        const size_t at = buf.size();
        const size_t step = static_cast<size_t>(std::min<uint64_t>(n - at, std::max<size_t>(size_t(1) << 20, at)));
        buf.resize(at + step);
        if (!in.read(reinterpret_cast<char*>(buf.data() + at), static_cast<std::streamsize>(step))) {
            throw std::runtime_error("Truncated blob in .bdb database file");
        }
    }
    return buf;
}

inline std::vector<uint8_t> read_blob(std::istream& in) {
    uint64_t sz = read_pod<uint32_t>(in);
    if (sz == 0xFFFFFFFFU) sz = read_pod<uint64_t>(in);
    return read_bytes(in, sz);
}

inline void write_tri_archive(std::ostream& out, const TriangleImageArchive& arch) {
    write_pod(out, arch.orig_width);
    write_pod(out, arch.orig_height);
    write_pod(out, arch.frame_count);
    const size_t raw_bytes = arch.triangles.size() * sizeof(RightTriangle45);
    const auto* ptr = reinterpret_cast<const uint8_t*>(arch.triangles.data());
    write_blob(out, igdc::compress(std::span<const uint8_t>(ptr, raw_bytes), StreamType::Database));
}

inline TriangleImageArchive read_tri_archive(std::istream& in) {
    TriangleImageArchive arch;
    arch.orig_width = read_pod<uint32_t>(in);
    arch.orig_height = read_pod<uint32_t>(in);
    arch.frame_count = read_pod<uint16_t>(in);
    std::vector<uint8_t> raw = igdc::decompress(read_blob(in));
    if (raw.size() % sizeof(RightTriangle45) != 0) throw std::runtime_error("Bad triangle index in .bdb database file");
    arch.triangles.resize(raw.size() / sizeof(RightTriangle45));
    if (!raw.empty()) {
        std::memcpy(static_cast<void*>(arch.triangles.data()), raw.data(), raw.size());
    }
    return arch;
}

inline void write_tetra_archive(std::ostream& out, const TetraSceneArchive& arch) {
    write_pod(out, arch.orig_x);
    write_pod(out, arch.orig_y);
    write_pod(out, arch.orig_z);
    write_pod(out, arch.frame_count);
    const size_t raw_bytes = arch.tetras.size() * sizeof(RegularTetrahedron3D);
    const auto* ptr = reinterpret_cast<const uint8_t*>(arch.tetras.data());
    write_blob(out, igdc::compress(std::span<const uint8_t>(ptr, raw_bytes), StreamType::Database));
}

inline TetraSceneArchive read_tetra_archive(std::istream& in) {
    TetraSceneArchive arch;
    arch.orig_x = read_pod<uint32_t>(in);
    arch.orig_y = read_pod<uint32_t>(in);
    arch.orig_z = read_pod<uint32_t>(in);
    arch.frame_count = read_pod<uint16_t>(in);
    std::vector<uint8_t> raw = igdc::decompress(read_blob(in));
    if (raw.size() % sizeof(RegularTetrahedron3D) != 0) throw std::runtime_error("Bad tetrahedron index in .bdb database file");
    arch.tetras.resize(raw.size() / sizeof(RegularTetrahedron3D));
    if (!raw.empty()) {
        std::memcpy(static_cast<void*>(arch.tetras.data()), raw.data(), raw.size());
    }
    return arch;
}

} // namespace igdc::db_io
