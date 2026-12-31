#pragma once
// Durable file primitives shared by the .bdb container and the SQL journal:
// CRC-32, a checksumming output buffer, flush-to-disk, atomic replacement and
// a one-process lock.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace igdc::file_io {

inline uint32_t crc32(const void* data, size_t n, uint32_t crc = 0) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1U) ? 0xEDB88320U ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
    return ~crc;
}

// Passes everything on to another buffer and keeps the CRC of what went through.
class CrcBuf : public std::streambuf {
public:
    explicit CrcBuf(std::streambuf* dst) : dst_(dst) {}
    uint32_t crc() const { return crc_; }

protected:
    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
        const char c = traits_type::to_char_type(ch);
        return xsputn(&c, 1) == 1 ? ch : traits_type::eof();
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        const std::streamsize done = dst_->sputn(s, n);
        if (done > 0) crc_ = crc32(s, static_cast<size_t>(done), crc_);
        return done;
    }
    int sync() override { return dst_->pubsync(); }

private:
    std::streambuf* dst_;
    uint32_t crc_ = 0;
};

// Forces a file's contents to the disk.
inline void sync_file(const std::string& path) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot flush file: " + path);
    const BOOL ok = FlushFileBuffers(h);
    CloseHandle(h);
    if (!ok) throw std::runtime_error("Cannot flush file: " + path);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot flush file: " + path);
#ifdef F_FULLFSYNC   // macOS: fsync alone does not reach the platter
    const int rc = ::fcntl(fd, F_FULLFSYNC) == 0 ? 0 : ::fsync(fd);
#else
    const int rc = ::fsync(fd);
#endif
    ::close(fd);
    if (rc != 0) throw std::runtime_error("Cannot flush file: " + path);
#endif
}

// Makes a rename or removal in the file's folder durable. Best effort: some
// file systems do not allow flushing a folder.
inline void sync_parent(const std::string& path) {
#ifndef _WIN32
    std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (dir.empty()) dir = ".";
    const int fd = ::open(dir.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::fsync(fd);
        ::close(fd);
    }
#else
    (void)path;
#endif
}

// Puts `tmp` in the place of `path` in one step, so that a crash leaves either
// the old file or the new one, never a mixture.
inline void replace_file(const std::string& tmp, const std::string& path) {
    sync_file(tmp);
#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Cannot replace file: " + path);
#else
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) throw std::runtime_error("Cannot replace file: " + path + " (" + ec.message() + ")");
#endif
    sync_parent(path);
}

// Holds "<path>.lock" for one process at a time. The operating system releases
// it if the process dies, so a leftover lock file never blocks anyone.
class FileLock {
public:
    FileLock() = default;
    explicit FileLock(const std::string& target) : path_(target + ".lock") {
#ifdef _WIN32
        h_ = CreateFileA(path_.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            if (GetLastError() == ERROR_SHARING_VIOLATION)
                throw std::runtime_error("Database is open in another process: " + target);
            throw std::runtime_error("Cannot create lock file: " + path_);
        }
#else
        for (;;) {
            fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (fd_ < 0) throw std::runtime_error("Cannot create lock file: " + path_);
            if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
                const bool busy = errno == EWOULDBLOCK;
                ::close(fd_);
                fd_ = -1;
                throw std::runtime_error((busy ? "Database is open in another process: " : "Cannot lock database: ") + target);
            }
            // The previous holder may have removed the file between open and flock.
            struct stat a{}, b{};
            if (::fstat(fd_, &a) == 0 && ::stat(path_.c_str(), &b) == 0 && a.st_ino == b.st_ino && a.st_dev == b.st_dev) return;
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    ~FileLock() { release(); }

    void release() noexcept {
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) {
            ::unlink(path_.c_str());
            ::close(fd_);
        }
        fd_ = -1;
#endif
    }

private:
    std::string path_;
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

} // namespace igdc::file_io
