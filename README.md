# BriansDB

**Hierarchical Dyadic Block-Swapping Lossless Compression (`IGDC`) & Unified Geometric-Indexed Multimodal Database**

BriansDB is a header-rich C++20 compression engine and multimodal database built around **IGDC (I'm Going To Disneyland Compression)**. It compresses arbitrary binary streams, columnar database records, 4K video GOPs, and XML/text corpora (`enwik`) without storing the sorted bit vector, and unifies 2D images, 2D video, 3D volumes, and 4D spatiotemporal scenes inside a single `.bdb` (`BDB1`) binary container with cross-modal geometric search.

---

## Core Architecture & Features

* **IGDC Hierarchical Dyadic Block-Swapping Codec (`igdc.hpp`, `igdc_engine.cpp`, `bit_ops.hpp`, `bit_vector.hpp`):**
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
  * `--text-whole` (`StreamType::TextCMWhole`, `text_cm_whole.hpp`): `--text-cm` with the whole input as one BWT block, sorted by libsais (`third_party/libsais`, Apache-2.0) in linear time at about 5 bytes per input byte. If one block would exceed the memory budget (default 5 GB of sort memory), the input is split into the fewest equal blocks that fit (for example two 500 MB blocks).

  All of enwik9 (1,000,000,000 bytes) as one block: **176,457,263 bytes (17.6%)**; compress 518 s at 5.95 GB peak memory, decompress 563 s at 5.15 GB, round trip exact. That is under the Hutter Prize's 10 GB, so no split was needed.

  For comparison, the context-mixing coder in `hutter/` (no LSTM, one stream over the whole file): **154,196,364 bytes (15.4%)**, round trip exact; see `hutter/README.md`.
* **Zone-Segregated Sparse 1-Bit Table (`sparse_bit_table.hpp`):**
  * Partitions a power-of-two array of capacity C into \([0, C/2)\) for `0`-bits and \([C/2, C)\) for `1`-bits using multiplicative Fibonacci hashing (`pk * 2654435761U`) and bounded linear probing, with direct `IGDC` archive export/import.
* **180-Frame Lossless Video GOP Engine (`video_gop_codec.hpp`):**
  * Encodes up to 180 RGB24 frames (3 seconds at 60 fps) as a reversible YCoCg-R I-frame followed by sparse `ChangedPixelDelta` S-frames (`pixel_index, dy, du, dv`), all compressed via `IGDC`.
* **Multimodal `.bdb` Database & Cross-Modal Geometric Search (`media_db.hpp`, `media_search.hpp`, `triangle_codec.hpp`, `tetra_codec.hpp`, `tetra_math.hpp`, `db_serializer.hpp`):**
  * Stores `Image2D`, `Video2D`, `Scene3D`, and `Scene4D` assets with dual lossless bit-plane/GOP storage and lossy 2D right-triangle (`RightTriangle45`) or 3D/4D regular tetrahedron (`RegularTetrahedron3D`) search meshes.
  * Supports sliding-window spatiotemporal queries (`search_2d`, `search_3d4d`) and exact 4D bounding-box sub-clip extraction (`extract_clip_igdc`).

---


## SQL database

SQL tables and media records live in the same `.bdb` file. Joins, grouping,
subqueries, transactions, ordered and spatial (R-tree) indexes, CSV import and
export; tables are stored in columns compressed with IGDC. A checksummed journal
brings back every finished statement after a crash.

```bash
igdc sql park.bdb "CREATE TABLE rides (id INT64 PRIMARY KEY, name TEXT, area BBOX);
                   INSERT INTO rides VALUES (1, 'Matterhorn', BBOX(0,0,0, 40,40,45));
                   IMPORT IMAGE 'matterhorn.ppm' AS 'Matterhorn';
                   SELECT r.id, m.width, m.height FROM rides r JOIN media m ON m.label = r.name"
```

The language, file safety and limits are in [docs/SQL.md](docs/SQL.md).

## Maximum-compression and live modes (images, video, 3D/4D)

Two modes for every kind of media, lossless in both:

* **Maximum compression** (archival): the existing predictors (MED, blended,
  cross-channel, spatio-temporal, motion-compensated; Lorenzo over x, y, z
  and time for volumes) feed a context-model coder (`residual_cm.hpp`, on the
  shared `cm_core.hpp`) instead of the 8 IGDC bit planes. Contexts: the
  neighbours' errors and activity, the previous frame's errors, the errors one
  slice down (volumes), and G / luma errors for the colour planes. A video
  plane keeps learning from frame to frame.
  Image `--image-max`; video `video::encode(..., cm = true)` ("IGDX" streams,
  IGDP flag bit 1); volumes `volume_codec.hpp` ("IGDS").
* **Live** (`live_kernel.h`, `live_codec.hpp`): planes cut into independent
  16-row stripes coded in parallel; MED or temporal prediction per 16x16
  block; adaptive Golomb-Rice codes with 16 contexts and a run mode for still
  areas. Integer adds, shifts and compares only (no multiply, divide or
  floating point), in plain C so the same kernel runs bare-metal on
  BriansRISCV. Image `--image-live`; video "IGDL"; volumes "IGDK" (each slice
  predicted from the slice below).

| test data | current IGDC | maximum | live | references |
|---|---|---|---|---|
| 4K frame, RGB (24.9 MB) | 1,408,200 | **1,253,676** | 1,788,183 | JPEG XL 1,386,802; PNG 3,957,764 |
| HD frame, RGB (6.2 MB) | 1,376,837 | **1,257,838** | 1,638,785 | JPEG XL 1,240,382; PNG 3,127,254 |
| 8 frames 4K60, YUV 4:2:0 (99.5 MB) | 5,207,656 (5.23%) | **4,698,443 (4.72%)** | 6,907,633 (6.94%) | x264 lossless 4,584,167; FFV1 8,099,927 |
| 4D RGBA 480x272x8 x 4 (16.7 MB) | 14,737,325 (generic) | **1,394,240 (8.3%)** | 1,848,479 (11.1%) | xz -9 2,205,056 |
| 3D field 128x128x64 x 4, noisy (4.2 MB) | 3,788,481 (generic) | **1,795,148 (42.8%)** | 2,127,464 (50.7%) | xz -9 2,293,148 |

Speed on this development machine (x86-64, one core): 8 frames 4K, maximum
59 s to encode and 35 s to decode; live 1.06 s and 0.66 s (12 fps decode on
one core, 18 fps on two).

### Using the modes

Command line:

    igdc c frame.ppm frame.igdc --image-max            # or --image-live
    igdc vc clip.yuv clip.igv 3840 2160 --max          # raw YUV 4:2:0; --live, --standard, --nomotion
    igdc vd clip.igv clip.yuv
    igdc sc scene.raw scene.igs 480 272 8 4 4          # width height depth frames channels; --live
    igdc sd scene.igs scene.raw

Media database: `MultimodalDB::set_storage_mode(StorageMode::Max | Live |
Standard)` picks how new records keep their lossless data (default `Max`).
Max stores images and video with the context-model coder and 3D/4D scenes
with the volume codec; Live stores every kind with the live codec; Standard
is the earlier behaviour (bit tables for images and scenes). Records already
in a `.bdb` keep their format, and a database may mix them. A 4D scene of
480x272x8 voxels x 4 frames x RGBA (16.7 MB) takes 14,082,611 bytes of
`.bdb` in Standard, 1,571,528 in Max and 2,025,767 in Live.

### Live mode on BriansRISCV (RTL simulation, `tests/riscv/`)

The kernel runs bare-metal on the 4-core BriansRISCV cluster (rv64im), every
retired instruction checked against the reference ISS, one stripe per core:

| phase, per sample per core | cycles | instructions | IPC |
|---|---|---|---|
| decode, temporal frame | 25.9 | 43.9 | 1.69 |
| decode, first frame | 32.0 | 58.5 | 1.82 |
| encode, temporal frame | 72.1 | 100.2 | 1.39 |
| encode, first frame | 35.9 | 65.2 | 1.81 |

At the 500 MHz of the ASIC configuration (2 ns clock period; not yet
synthesized), 4 cores decode 77 million samples a second: 6.2 fps for 4K
4:2:0 and 25 fps for 1080p; encoding reaches 2.2 fps at 4K. 4K at 59.94 fps
needs 746 million samples a second, 9.6 times more. The RAM in the simulation
answers without the latency of a real memory, and the test fits in the L1
caches, so real frames will be slower. Closing the gap needs custom
instructions for the per-sample steps (prediction and context, Golomb-Rice
decode), more cores or a higher clock, or a hardware pipeline. The BriansArch
fabric, as built, loads each 256-gate program with 512 bus beats (16 KB) and
4,096 data bits, so it cannot carry pixel data at video rates.

## Repository Structure

```text
BriansDB/
├── include/
│   ├── igdc.hpp               # Public StreamType enum, ArchiveHeader, compress/decompress API
│   ├── bit_vector.hpp, bit_ops.hpp, swap_codec.hpp, fixup_coder.hpp   # the IGDC core
│   ├── transforms.hpp, enwik_transform.hpp   # reversible transforms: tables, video tiles, text
│   ├── cm_core.hpp            # context mixing shared by the text and pixel coders
│   ├── text_cm.hpp, text_cm_whole.hpp        # --text-cm, --text-whole
│   ├── image_codec.hpp, residual_cm.hpp      # images: --image, --image-max
│   ├── video_lossless.hpp, video_gop_codec.hpp   # video, and the earlier GOP format (read only)
│   ├── volume_codec.hpp       # 3D/4D volumes
│   ├── live_codec.hpp, live_kernel.h         # live mode
│   ├── triangle_codec.hpp, tetra_codec.hpp, tetra_math.hpp, shape_match.hpp, media_search.hpp   # search
│   ├── sparse_bit_table.hpp   # zone-segregated Fibonacci-probed 1-bit table
│   ├── db_serializer.hpp, file_io.hpp        # .bdb parts; checksums, atomic replacement, locking
│   ├── media_db.hpp           # MultimodalDB: media records and the .bdb container
│   ├── sql_value.hpp, sql_parser.hpp, sql_table.hpp, sql_engine.hpp   # SQL
│   ├── database.hpp           # Database: SQL tables and media in one file, with a journal
│   └── sql_cli.hpp            # the igdc sql shell
├── src/                       # igdc_engine.cpp (compress/decompress), main.cpp (command line)
├── tests/                     # ctest suites; riscv/ runs the live kernel on BriansRISCV
├── hutter/                    # enwik9 experiments
├── docs/SQL.md
└── third_party/libsais/
```

---

## Building from Source

Requires a C++20 compiler (`GCC 11+`, `Clang 14+`, or `MSVC 2022+`) for `<bit>` (`std::countr_zero`, `std::countl_zero`, `std::popcount`, `std::bit_ceil`) and `std::span`:

```bash
cmake -B build
cmake --build build -j
ctest --test-dir build --output-on-failure      # about a minute and a half
```

The program is `build/igdc` (`build\Release\igdc.exe` with Visual Studio). It is
tuned for the machine it is built on; add `-DIGDC_NATIVE=OFF` for a copy to share.

---

## CLI Usage

```text
Usage:
  igdc c <input_file> <output.igdc> [--db|--video4k|--enwik|--text|--text-cm|--text-whole|--image|--image-max|--image-live]
  igdc d <input.igdc> <output_file>
  igdc b <input_file> [same options as c]
  igdc vc <in.yuv> <out> <width> <height> [--max|--live|--standard] [--nomotion]
  igdc vd <in> <out.yuv>
  igdc sc <in.raw> <out> <width> <height> <depth> <frames> <channels> [--max|--live]
  igdc sd <in> <out.raw>
  igdc sql <file.bdb> [--csv] ["<statements>"]
  igdc demo-media
```

### Examples

* **Compress a file (`c`):**
  ```bash
  build/igdc c dataset.bin dataset.igdc --db
  build/igdc c frame_4k.rgb frame_4k.igdc --video4k
  build/igdc c enwik8 enwik8.igdc --enwik
  ```
* **Decompress an archive (`d`):**
  ```bash
  build/igdc d dataset.igdc dataset_restored.bin
  ```
* **Benchmark & verify 100% lossless round-trip (`b`):**
  ```bash
  build/igdc b enwik8 --enwik
  ```
* **Run the Multimodal `.bdb` database, cross-modal search & 4D clip extraction demo (`demo-media`):**
  ```bash
  build/igdc demo-media
  ```

---

## Intellectual Property & Licensing

* **Patent Status:** Patent Pending (USPTO). The hierarchical dyadic block-swapping compression codec (`IGDC`), zone-segregated sparse 1-bit table, sparse-delta video GOP framing, and unified geometric-indexed `.bdb` database architecture are the subject of pending utility patent filings.
* **License:** Copyright © Brian Croner / Brians Software. All rights reserved.
