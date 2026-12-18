# BriansDB

**High-Throughput Lossless Data Compression & Unified Storage Engine Powered by IGDC**

BriansDB is a C++20 database and lossless compression engine built around **IGDC (I'm Going To Disneyland Compression)**. It unifies structured relational data, geometric spatial indices, raw text corpora, and high-resolution 4K video streams into a single, compact `.bdb` binary container.

---

## Core Architecture & Features

* **IGDC Lossless Compression Engine:** Custom C++20 entropy and structural compression algorithm engineered for high compression ratios and multi-core throughput without data loss.
* **Sparse 1-Bit Table Architecture:** Ultra-compact bitmap indexing and column representation for rapid bitwise querying and minimal memory overhead.
* **Persistent `.bdb` Disk Serialization (`save_db` / `load_db`):** Single-file binary storage format encapsulating sparse 1-bit tables, video GOP blocks, geometric search indices, and compressed payloads with fast memory-mapped/streamed I/O.
* **High-Resolution 4K Video Storage (180-Frame GOPs):** Native ingestion, compression, and random-access playback/extraction of 4K video structured into 180-frame Groups of Pictures (GOPs).
* **Geometric Search Indices:** Built-in spatial indexing for fast multi-dimensional lookups alongside relational and media records.
* **Hutter Prize (`--enwik`) Text Preprocessor:** Dedicated text/Wikipedia preprocessing pipeline designed to benchmark IGDC against `enwik8` / `enwik9` compression standards.
* **Cross-Repository Integration:** Designed for modular C++20 integration with companion engines (including `BDECAD` and `SLAM`).

---

## Repository Structure

```text
BriansDB/
├── include/               # Public C++20 headers (IGDC codec, .bdb format, sparse bitmaps, spatial index)
├── src/                   # Core implementation files
│   ├── main.cpp           # CLI entrypoint & benchmark runner
│   ├── igdc.cpp           # IGDC lossless compression / decompression engine
│   ├── storage.cpp        # Persistent .bdb disk serialization (save_db / load_db)
│   ├── sparse_table.cpp   # Sparse 1-bit table structures & query operators
│   ├── video_gop.cpp      # 4K 180-frame GOP encoder/decoder & container framing
│   ├── geo_index.cpp      # Geometric search index implementation
│   └── enwik_prep.cpp     # --enwik text/Wikipedia preprocessor
├── tests/                 # Round-trip lossless verification & benchmark suites
├── CMakeLists.txt         # C++20 build configuration
└── README.md
```

---

## Building from Source

### Prerequisites
* **Compiler:** C++20-compliant compiler (`GCC 11+`, `Clang 14+`, or `MSVC 2022+`)
* **Build System:** `CMake 3.20+` (or direct `g++` / `clang++` compilation)

### Build Instructions

```bash
git clone https://github.com
cd BriansDB
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
cmake --build . -j
```

*(Alternatively, compile directly via CLI:)*
```bash
g++ -std=c++20 -O3 -march=native -pthread src/*.cpp -Iinclude -o briansdb
```

---

## Quick Start & CLI Usage

### 1. Compress & Serialize a Database Container (`.bdb`)
```bash
./briansdb --save output.bdb --input <dataset_or_media_path>
```

### 2. Load & Verify a `.bdb` Container
```bash
./briansdb --load output.bdb --verify
```

### 3. Ingest & Compress 4K Video (180-Frame GOPs)
```bash
./briansdb --video-in raw_4k_stream.y4m --save video_archive.bdb
```

### 4. Run the Hutter Prize (`--enwik`) Benchmark Pipeline
```bash
./briansdb --enwik enwik8 --save enwik8.bdb
```

---

## Intellectual Property & Licensing

* **Patent Status:** Patent Pending (USPTO). Certain compression methods, sparse indexing structures, and unified storage architectures implemented in this repository are the subject of pending utility patent applications.
* **License:** Copyright © Brian Croner / Brians Software. All rights reserved unless explicitly licensed otherwise in `LICENSE`.
