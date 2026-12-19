# BriansDB / IGDC fixes (archive format version 2)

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
