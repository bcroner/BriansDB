# BriansDB / IGDC fixes (archive format version 2)

## SQL database in the .bdb file

* `igdc sql <file.bdb>` and `briansdb::Database` (`include/database.hpp`): SQL
  tables saved in the same file as the media records. The earlier SQL engine kept
  its tables in memory only. Language and limits: `docs/SQL.md`.
* Engine (`sql_parser.hpp`, `sql_engine.hpp`): UPDATE, DELETE, DROP, ALTER, NULL,
  keys, defaults, transactions, joins, grouping, subqueries, ORDER BY, CSV, and
  a real parser. The old one split text at the first operator it found, so
  `WHERE title = 'a<=b'` was misread, and it had no AND or OR.
* Indexes (`sql_table.hpp`): ordered, unique, and a packed R-tree for BBOX columns.
* Storage: columns in chunks of 65,536 rows, split into byte planes and compressed
  with IGDC; `Table::from_columnar_igdc` reads back what
  `compress_columnar_igdc` writes (nothing could read it before).
* Journal: every finished statement is on the disk before `execute` returns.
* Media in SQL: the `media` table, `SIMILAR(id, n)`, IMPORT, EXPORT, DROP MEDIA.

## .bdb container

* Sections after the media records, and a CRC-32 of the whole file. Earlier files
  load; earlier programs read the media records of new files.
* `save_db` writes beside the old file and replaces it in one step. Before, a
  crash or a full disk during a save destroyed the database, and write errors
  went unreported.
* `load_db` leaves the database in memory alone when the file is bad.
* Records of 4 GiB and more no longer have their size cut to 32 bits.

## Bugs fixed

* **Damaged archives could crash the program** (reads outside the buffers, found
  by feeding changed archives to an AddressSanitizer build): text modes 3, 5
  and 6 with a bad BWT index or length, swap and fix-up lists with false counts,
  bit tables, the old GOP video format, and volume headers whose size overflowed. All
  now raise an error. The formats are unchanged.
* **The continuous-integration file was not valid YAML**, so
  every recent run failed before it began. It now also runs on every branch.
* The code did not build with Visual C++ (`__builtin_clzll` in `fixup_coder.hpp`).
* **The SQL test checked nothing**: it used `assert`, which a Release build
  removes, and was not registered with ctest.
* An unknown option or command is an error; an unknown option used to compress in
  generic mode without saying so.

Tests: `test_sql_engine`, `database_test` (the journal cut and changed at every
byte), and `sql_vs_sqlite` (random statements compared with SQLite).

## Whole-input text mode; enwik9 as one block

* `include/text_cm_whole.hpp`, `igdc c ... --text-whole` (stream type 9): the
  TextCM pipeline with one BWT over the whole input, sorted and inverted by
  libsais (`third_party/libsais`, Apache-2.0, v2.12.3). Falls back to the
  fewest equal blocks that fit the memory budget. Rank-coder tables grow to
  2^24 slots for large inputs. Older archive types are unchanged.
* enwik9 in one 1 GB block: 176,457,263 bytes, 518 s / 563 s, 5.95 GB peak.
* `tests/roundtrip_test.cpp`: the new type on every pattern, and a forced
  split into three blocks.
* `hutter/tcm.cpp`: table sizes set at build time (`-DTCM_TBITS=26
  -DTCM_MBITS=24` for enwik9: 2^26-slot context tables, 6.4 GiB, and a
  16M-entry match table). `hutter/gcm.cpp` (the grammar compressor with a
  profitability check) and `hutter/iterate.cpp` (the iterated
  nibble-dictionary experiment) are added.

## Maximum-compression and live modes for images, video and 3D/4D

* `include/cm_core.hpp`: the context-mixing core shared by the text and pixel
  coders (`text_cm.hpp` now uses it; its archives are byte-identical).
* `include/residual_cm.hpp`: context-model coder for prediction errors.
  Images: `--image-max` (archive flags 5 and 6). Video: `encode(..., cm)`
  writes "IGDX" (planar) or sets IGDP flag bit 1. Old archives still decode.
* `include/volume_codec.hpp` ("IGDS"): lossless 3D/4D volumes, maximum mode,
  with Lorenzo predictors over x, y, z and time.
* `include/live_kernel.h`, `include/live_codec.hpp`: live mode for images
  (`--image-live`, stream type 8), video ("IGDL") and volumes ("IGDK").
  Integer-only C kernel, independent stripes coded in parallel.
* `tests/riscv/`: the live kernel bare-metal on the BriansRISCV cluster,
  with cycle and instruction counts.
* Tests: image, video and volume tests cover every mode (282, 120 and 1,296
  cases); the round-trip test covers the new text and stream types.
* Wired in: `igdc vc`/`vd` (raw YUV 4:2:0 video) and `igdc sc`/`sd` (volumes)
  in maximum, live or standard mode. The media database has a storage mode
  (`StorageMode::Max` by default, `Live`, `Standard`); scenes are no longer
  kept as raw bit tables. Clip extraction reads every stream format, old ones
  included. The database test covers each mode and a database mixing them.

## Text modes with large blocks and a context-model coder

* `--text` (stream type 5): the text front end now takes its BWT block size as a
  parameter and stores it in the archive (default 16 MiB, was a fixed 64 KB).
  On the first 10 MB of enwik9: 3,627,407 -> 2,679,558 bytes.
* `--text-cm` (stream type 6, `include/text_cm.hpp`): same front end; the
  Move-To-Front ranks are coded by a context model and arithmetic coder instead
  of the bit-plane IGDC coder: 2,485,814 bytes (25.2%).
* `--enwik` (type 3) is unchanged, so archives made before this change still
  decode. Round-trip tests cover all three text types.

## Bugs fixed

1. **Compressor never finished on most inputs** (`include/bit_ops.hpp`, `evaluate_swap_gain_fast`).
   The old gain formula did not match what a swap actually does when the block pair
   straddles the zero/one boundary, so the encoder swapped the same blocks back and forth
   forever (226 of 256 single-byte inputs hung). The gain is now the exact drop in the
   number of 1-bits inside the zero zone. That count is a non-negative integer and every
   accepted swap lowers it, so the loop always terminates.

2. **Wrong output after decompression** (`src/igdc_engine.cpp`, final pass).
   The old final pass recorded a chain of adjacent bit swaps but updated the encoder's
   bits with one direct swap; the two only agree when every bit in between is 1, so the
   decoder rebuilt different data. The final pass is now a fix-up list: the positions of
   the 1-bits still in the zero zone and of the 0-bits still in the one zone. Exchanging
   them pairwise finishes the sort exactly, and the decoder undoes it exactly. Each list
   is stored as Elias-gamma gaps or as a bitmap, whichever is smaller.

3. **Text mode (`--enwik`) could not decode** (`src/igdc_engine.cpp`).
   The decoder sized the transformed buffer with the original file size, but the
   tokenize + BWT + bit-plane transform changes the length. The archive now stores the
   transformed size.

4. **BWT stalled on repetitive text** (`include/enwik_transform.hpp`).
   Sorting rotations by comparing whole blocks byte by byte is quadratic on repetitive
   data. Replaced with prefix doubling (`sort_rotations`); the output is identical.

5. **4D search could not match frames after the first** (`include/tetra_codec.hpp`).
   The tetrahedron budget was spent on frame 0 before later frames were visited, so a
   4D query found nothing to compare in frame 1 and did not rank itself first. The
   budget is now split evenly across frames.

## Other changes

- **Cost check in the swap phase:** a block swap is kept only when the misplaced pairs it
  removes would cost more to list in the fix-up phase than the swap costs to record.
- **Stored mode:** if compression would not save space, the archive stores the input as is,
  so output is never more than 23 bytes larger than the input.
- **Decoder validation:** truncated or inconsistent archives raise an error instead of
  reading out of bounds.
- `ArchiveHeader::version` is now 2. Version-1 archives are not readable (they were not
  reliably decodable anyway).

## Tests (`tests/`)

    g++ -std=c++20 -O2 -Iinclude tests/roundtrip_test.cpp src/igdc_engine.cpp -o roundtrip_test && ./roundtrip_test
    g++ -std=c++20 -O2 -Iinclude tests/media_db_test.cpp  src/igdc_engine.cpp -o media_db_test  && ./media_db_test

- `roundtrip_test`: every 0-, 1- and 2-byte input in all four stream types, plus random,
  constant, markup-text, sparse and ramp data up to 70,000 bytes (263,604 cases, all lossless).
- `media_db_test`: `.bdb` save and reload, full-extent clips of image, video, 3D and 4D
  records decompress bit-identical to the originals, and each query ranks itself first.

## Consistent shape ordering in search (`include/shape_match.hpp`)

`compare_triangle_indices` and `compare_tetra_indices` used to compare the i-th shape of
the query with the i-th shape of the candidate, so the score depended on the order in
which the encoder emitted shapes, and a small shift in content misaligned the lists.
Both now call `match_shapes`:

1. Each list is put in a canonical order (largest shapes first, then position,
   orientation, color, frame) and its 16 most significant shapes are kept. The stored
   lists are untouched, because rendering paints them in emission order.
2. Shapes are matched one-to-one, most similar pair first (deterministic tie-breaks).
   The per-pair similarity formula is unchanged.
3. The score is the matched similarity divided by the larger list size, so missing
   shapes count against the match. Identical lists still score 1.

`tests/search_order_test.cpp` checks this. Across 8 random seeds:

| | before | after |
|---|---|---|
| self-match score after shuffling the shape list | 0.64-0.78 | 1.000 |
| 2D scene shifted 1-3 px finds the original first | 245/400 (61%) | 364/400 (91%) |
| 3D scene shifted 1-2 voxels finds the original first | 186/192 | 190/192 |

    g++ -std=c++20 -O2 -Iinclude tests/search_order_test.cpp src/igdc_engine.cpp -o search_order_test && ./search_order_test

## Image mode (`--image`, `include/image_codec.hpp`)

Lossless 8-bit grayscale and RGB images, given as binary PGM (P5) or PPM (P6):

1. RGB is decorrelated reversibly to G, R-G, B-G.
2. Each pixel is predicted from its left, upper and upper-left neighbours (the
   median edge detector from JPEG-LS), and the prediction error is mapped so
   small errors become small numbers.
3. The errors of each channel are split into 8 bit planes, and the IGDC core
   sorts each plane on its own, since each plane has its own 0/1 balance.
   Each plane is given the image width and the higher planes of the same pixels
   as context for the fix-up coder below.

Prediction: for each channel the encoder tries two predictors and keeps the one
that compresses smaller (one byte per channel records the choice):

- MED, the median edge detector from JPEG-LS.
- Blended: 11 simple rules (left, up, up-right, up-left, the plane through
  three neighbours, two averages, two slope continuations, and others), each
  weighted by the inverse square of its recent error on the four
  already-decoded neighbours. Integer arithmetic only.

On the test photos, green always picks blending and the two colour-difference
channels always pick MED.

Cross-channel prediction (RGB, archive flag 4): channels are coded in the order
G, R, B. Besides coding R-G and B-G, the encoder can code R or B directly, with
the prediction corrected by k/4 times the prediction error of G, of R, or of their
average at the same pixel (k = 1..8). It ranks all 2 + 2x8 options for R and
2 + 2x8x3 for B by a quick entropy estimate, fully encodes the best 3 and keeps
the smallest. One byte per channel records the choice. On the test photos:
astronaut uses 0.75 x G for R and 1.75 x the G/R average for B; coffee uses
0.75 x G and 1.0 x G; rocket keeps R-G and B-G. Letting the blend weigh the
correction per pixel (each rule plus a corrected twin) was tried and came out
slightly larger (1,340 vs 1,336 KB), so it is not used.

    igdc c photo.ppm photo.igdc --image

## Adaptive fix-up coder (archive flag 16, `include/fixup_coder.hpp`)

On images, nearly all of an archive's bytes were the fix-up lists (the block
swaps recorded 3 to 9 swaps per plane). The lists can now be coded with a binary
arithmetic coder: every position of the swapped bit vector is coded as
"misplaced or not", predicted from bits the decoder already has (zone, the
previous bits, the bits one and two rows above when a row length is known, and
side information when given). Two context models are mixed online. The encoder
keeps whichever is smaller: this or the gap/bitmap lists. Archives without
flag 16 decode exactly as before.

`igdc::CodingHint` (row length, side information) passes the context to
`compress` and `decompress`; image mode uses it.

Six standard test photos (3,039 KB raw):

| photo | raw | MED, lists | + adaptive coder | + blended prediction | + cross-channel | PNG | WebP lossless |
|---|---|---|---|---|---|---|---|
| camera | 256 KB | 140 KB | 125 KB | 123 KB | 123 KB | 136 KB | 120 KB |
| astronaut | 768 KB | 398 KB | 355 KB | 349 KB | 341 KB | 412 KB | 318 KB |
| coffee | 703 KB | 400 KB | 359 KB | 350 KB | 348 KB | 431 KB | 328 KB |
| brick | 256 KB | 109 KB | 92 KB | 90 KB | 90 KB | 104 KB | 94 KB |
| gravel | 256 KB | 194 KB | 183 KB | 177 KB | 177 KB | 188 KB | 183 KB |
| rocket | 800 KB | 325 KB | 258 KB | 256 KB | 256 KB | 295 KB | 241 KB |
| total | 3,039 KB | 1,566 KB | 1,374 KB | 1,345 KB | 1,336 KB | 1,568 KB | 1,286 KB |

Colour photos now take about 1.5-2 s to compress (the encoder tries many
cross-channel settings); decompression is unchanged.

Other data (generic mode, 1 MB files): independent bits with 10% ones went from
643,590 to 494,017 bytes (order-0 limit 491,777; xz 508,240). 10 MB of English
text in `--enwik` mode went from 2,824,680 to 2,336,268 bytes (gzip 2,081,301).
Random and long-range-repetitive data are unchanged.

Tests: `tests/image_test.cpp` (94 images and edge cases) plus the existing suites.

    g++ -std=c++20 -O2 -Iinclude tests/image_test.cpp src/igdc_engine.cpp -o image_test && ./image_test

## Lossless video (`include/video_lossless.hpp`)

Planar YUV 4:2:0 frames (the layout decoded camera and streaming video uses).
Each plane of each frame is coded like an image channel: predict each sample,
map the errors, split into bit planes, code each with the IGDC core and the
adaptive fix-up coder. Per plane and frame, the encoder picks the prediction
with the lowest estimated cost (one byte):

- MED or blended spatial prediction (as for images);
- blended spatio-temporal prediction: the 11 spatial rules plus 8 rules from
  earlier frames (same position; previous frame plus the change seen at the
  left, upper and gradient neighbours; average of the last two frames). Rule
  weights use recent error at the four decoded neighbours and, at the same
  position, in the previous frame;
- the same on a motion-compensated previous frame (16x16 luma blocks, +-8
  pixels, vectors stored per frame).

From the second frame on, the fix-up coder also gets the previous frame's error
class at the same sample as context (images are unaffected: they pass none).

First 20 frames of each test clip, decoded to YUV 4:2:0, all bit-identical after decoding:

| clip | raw | IGDC video | FFV1 | x264 lossless (veryslow) | x265 lossless (slow) |
|---|---|---|---|---|---|
| 1080x1920, 24 fps | 62.2 MB | 11.56 MB | 11.78 MB | 10.82 MB | 12.15 MB |
| 1080x1920, 30 fps | 62.2 MB | 15.16 MB | 20.18 MB | 14.39 MB | 14.12 MB |
| 3840x2160, 60 fps | 248.8 MB | 13.44 MB | 27.98 MB | 10.65 MB | 11.09 MB |

IGDC beats FFV1 on all three and x265 on the first. Speed is the weak point:
about 2.5 s per 1080p frame to encode and 1.5 s to decode (one core), against
under a second for the whole clip with FFV1. Tried without gain: 8x8 motion
blocks, a +-16 search range.

    video_bench clip.yuv 1080 1920 20      (from tests/video_bench.cpp)
    ffmpeg -i clip.mp4 -frames:v 20 -f rawvideo -pix_fmt yuv420p clip.yuv

Tests: `tests/video_test.cpp` (48 synthetic clips, odd sizes, with and without motion).

## Media database stores video with IGDC video (`include/media_db.hpp`)

- `Video2D` records are now stored losslessly with IGDC video, all frames, any
  channel count (`video::encode_interleaved`, stream tag "IGDP"). With 3 or more
  channels, R, G, B are coded as G, R-G, B-G at full resolution, which is exactly
  reversible. The triangle search index is unchanged (RGB, first 180 frames).
- **Bug fixed:** the old video path kept only the first 180 frames, so a clip
  reaching past frame 180 read beyond the stored frames (AddressSanitizer:
  heap-buffer-overflow in `extract_clip_igdc`). New records keep every frame;
  for records saved by older versions, such a clip now raises an error.
- Old `.bdb` files still load and decode: their video blobs are recognised by
  not starting with "IGDP" and go through the original GOP decoder.
- Grayscale, RGBA and other non-RGB videos used to fall back to the generic
  per-bit tables; they now use IGDC video too.

20 real frames (test clip 1 scaled to 270x480, RGB), stored size:

| | size | of raw |
|---|---|---|
| raw | 7.78 MB | 100% |
| old GOP codec | 10.23 MB | 131.5% (larger than raw: every changed pixel costs 7 bytes, and in real video almost every pixel changes a little) |
| IGDC video | 2.14 MB | 27.5% |

Tests (`tests/media_db_test.cpp`): a 200-frame video read in full and as a
partial clip past frame 180, grayscale and RGBA videos, save and reload. A
`.bdb` written by the previous version was checked to load and decode
bit-identically.
