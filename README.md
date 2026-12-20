# BriansDB

**Hierarchical Dyadic Block-Swapping Lossless Compression (`IGDC`) & Unified Geometric-Indexed Multimodal Database**

BriansDB is a header-rich C++20 compression engine and multimodal database built around **IGDC (I'm Going To Disneyland Compression)**. It compresses arbitrary binary streams, columnar database records, 4K video GOPs, and XML/text corpora (`enwik`) without storing the sorted bit vector, and unifies 2D images, 2D video, 3D volumes, and 4D spatiotemporal scenes inside a single `.bdb` (`BDB1`) binary container with cross-modal geometric search.

---

## Core Architecture & Features

* **IGDC Hierarchical Dyadic Block-Swapping Codec (`igdc.hpp`, `igdc.cpp`, `bit_ops.hpp`, `bit_vector.hpp`):**
  * Pads input bit vectors with trailing `1`-bits up to \(L = 2^N\) and partitions indices into a canonical zero-zone \([0, Z)\) and one-zone \([Z, L)\).
  * Evaluates adjacent dyadic block swaps across scales \(k = N-1 \dots 1\) in O(1) using `PrefixPopcount`, comparing bit-cost-normalized gains across adjacent levels before descending to level k=0 single-bit swaps.
  * Discards the sorted bit vector entirely; decompression initializes Z leading `0`-bits and L-Z trailing `1`-bits and replays swaps in reverse chronological order.
* **Adaptive Swap Bitstream Entropy Coder (`swap_codec.hpp`):**
  * Compares fixed-width bit-packed swap indices against first-order delta + RLE + ZigZag + Elias-Gamma entropy coding, automatically selecting the smaller payload (`flags & 0x02`).
* **Reversible Domain Pre-Transforms (`transforms.hpp`, `enwik_transform.hpp`):**
  * `--db` (`StreamType::Database`): Column-major transposition + modular vertical delta differencing.
  * `--video4k` (`StreamType::Video4K`): Lossless integer **YCoCg-R** color lifting + planar spatial delta differencing.
  * `--enwik` (`StreamType::TextEnwik`): 32-token XML structural dictionary (`0x80` base, `0xFF` escape) → 64 KB block-wise Burrows-Wheeler Transform + Move-To-Front → 8-plane bit de-interleaving. Kept so existing archives decode.
  * `--text` (`StreamType::Text`): the same front end with 16 MiB BWT blocks; the block size is stored in the archive.
  * `--text-cm` (`StreamType::TextCM`, `text_cm.hpp`): the same front end, with the Move-To-Front ranks coded by a context model (run of zeros, previous ranks; mixer, APM) and a binary arithmetic coder instead of the bit-plane IGDC coder.

  First 10 MB of enwik9 (XML entities `&quot; &lt; &gt; &amp;` as single bytes, 9,851,698 bytes):

  | mode | size | round trip |
  |---|---|---|
  | `--enwik` (64 KB blocks) | 3,627,407 (36.8%) | 11 s |
  | `--text` (16 MiB blocks) | 2,679,558 (27.2%) | 26 s |
  | `--text-cm` | 2,485,814 (25.2%) | 32 s |
  | bzip2 -9 / xz -9e, for comparison | 2,906,117 / 2,714,456 | |
* **Zone-Segregated Sparse 1-Bit Table (`sparse_bit_table.hpp`):**
  * Partitions a power-of-two array of capacity C into \([0, C/2)\) for `0`-bits and \([C/2, C)\) for `1`-bits using multiplicative Fibonacci hashing (`pk * 2654435761U`) and bounded linear probing, with direct `IGDC` archive export/import.
* **180-Frame Lossless Video GOP Engine (`video_gop_codec.hpp`):**
  * Encodes up to 180 RGB24 frames (3 seconds at 60 fps) as a reversible YCoCg-R I-frame followed by sparse `ChangedPixelDelta` S-frames (`pixel_index, dy, du, dv`), all compressed via `IGDC`.
* **Multimodal `.bdb` Database & Cross-Modal Geometric Search (`media_db.hpp`, `media_search.hpp`, `triangle_codec.hpp`, `tetra_codec.hpp`, `tetra_math.hpp`, `db_serializer.hpp`):**
  * Stores `Image2D`, `Video2D`, `Scene3D`, and `Scene4D` assets with dual lossless bit-plane/GOP storage and lossy 2D right-triangle (`RightTriangle45`) or 3D/4D regular tetrahedron (`RegularTetrahedron3D`) search meshes.
  * Supports sliding-window spatiotemporal queries (`search_2d`, `search_3d4d`) and exact 4D bounding-box sub-clip extraction (`extract_clip_igdc`).

---

## Repository Structure

```text
BriansDB/
├── include/
│   ├── igdc.hpp               # Public StreamType enum, ArchiveHeader, compress/decompress API
│   ├── bit_vector.hpp         # Power-of-2 1-padding & BitStats preparation
│   ├── bit_ops.hpp            # PrefixPopcount, active bounds, dyadic block swaps & gain eval
│   ├── swap_codec.hpp         # BitWriter/BitReader, ZigZag, Elias-Gamma & RLE-delta swap coder
│   ├── transforms.hpp         # Forward/inverse Database & Video4K (YCoCg-R) transforms
│   ├── enwik_transform.hpp    # XML tokenizer, BWT+MTF (64 KB or stored block size) & bit-plane transform
│   ├── text_cm.hpp            # context-model coder for the text mode's MTF ranks (--text-cm)
│   ├── sparse_bit_table.hpp   # Zone-segregated Fibonacci-probed 1-bit table + IGDC I/O
│   ├── video_gop_codec.hpp    # 180-frame I-frame + sparse ChangedPixelDelta S-frame GOP codec
│   ├── triangle_codec.hpp     # Lossy 2D 45-degree right-triangle mesh encoder/renderer/matcher
│   ├── tetra_math.hpp         # 3D Euler rotation, AABB culling & tetrahedral point containment
│   ├── tetra_codec.hpp        # Lossy 3D/4D regular tetrahedron scene encoder & matcher
│   ├── media_search.hpp       # Sliding-window spatiotemporal 2D & 3D/4D search helpers
│   ├── db_serializer.hpp      # Binary POD/blob & compressed geometric archive .bdb I/O
│   └── media_db.hpp           # MultimodalDB class (insert, search, extract_clip_igdc, save/load)
├── src/
│   ├── igdc.cpp               # Core IGDC hierarchical compression & decompression implementation
│   └── main.cpp               # CLI entrypoint (c, d, b, demo-media)
└── README.md
```

---

## Building from Source

Requires a C++20 compiler (`GCC 11+`, `Clang 14+`, or `MSVC 2022+`) for `<bit>` (`std::countr_zero`, `std::countl_zero`, `std::popcount`, `std::bit_ceil`) and `std::span`:

```bash
g++ -std=c++20 -O3 -march=native src/main.cpp src/igdc.cpp -Iinclude -o igdc
```

---

## CLI Usage

```text
Usage:
  igdc c <input_file> <output.igdc> [--db|--video4k|--enwik|--text|--text-cm|--image]
  igdc d <input.igdc> <output_file>
  igdc b <input_file> [--db|--video4k|--enwik|--text|--text-cm|--image]
  igdc demo-media
```

### Examples

* **Compress a file (`c`):**
  ```bash
  ./igdc c dataset.bin dataset.igdc --db
  ./igdc c frame_4k.rgb frame_4k.igdc --video4k
  ./igdc c enwik8 enwik8.igdc --enwik
  ```
* **Decompress an archive (`d`):**
  ```bash
  ./igdc d dataset.igdc dataset_restored.bin
  ```
* **Benchmark & verify 100% lossless round-trip (`b`):**
  ```bash
  ./igdc b enwik8 --enwik
  ```
* **Run the Multimodal `.bdb` database, cross-modal search & 4D clip extraction demo (`demo-media`):**
  ```bash
  ./igdc demo-media
  ```

---

## Intellectual Property & Licensing

* **Patent Status:** Patent Pending (USPTO). The hierarchical dyadic block-swapping compression codec (`IGDC`), zone-segregated sparse 1-bit table, sparse-delta video GOP framing, and unified geometric-indexed `.bdb` database architecture are the subject of pending utility patent filings.
* **License:** Copyright © Brian Croner / Brians Software. All rights reserved.
