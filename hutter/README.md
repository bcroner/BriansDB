# tcm: a context-mixing text compressor written from scratch for the Hutter Prize

Goal: compress enwik9 (1 GB of Wikipedia XML) under the Hutter Prize limits
(about 50 hours on one core, under 10 GB RAM, no GPU). Record to beat:
100,424,672 bytes total (fx2-cmix-T, 24 Jul 2026); a prize needs under
99,420,425 bytes including the decompressor.

    g++ -O2 -march=native -std=c++17 tcm.cpp -o tcm
    ./tcm c input output     # compress
    ./tcm d input output     # decompress

## How it works (stage 1)

Each bit is predicted from many models; a gated linear network mixes their
predictions in the logistic domain; two adaptive probability maps refine the
result; a binary arithmetic coder codes the bit.

- Orders 0-6 (the last n bytes) plus the bits of the current byte, hashed into
  16M-slot tables. Each slot holds a carefully adapting probability (rate set by
  how often the slot was seen) and a fast-adapting one; both go to the mixer.
- Word models: current word with the previous word, and the current word alone
  (letters, case-folded).
- Sparse contexts (the byte two back; bytes two and three back) and a column
  context (position in the line with the last byte).
- Match model: finds the most recent repeat of the last 7+ bytes and predicts
  the byte that followed, weighted by the match length.
- Two mixers (weights selected by partial byte and match length; by partial
  byte and previous byte) and a final mixer combining them.

## Progress on a 10 MB English text sample (documentation, not Wikipedia)

| version | size | vs xz -9e (1,107,008) |
|---|---|---|
| orders 0-6, word, match, one mixer | 936,767 | -15.4% |
| + sparse/word/column contexts, second mixer | 892,494 | -19.4% |
| + 16M-slot tables | 876,048 | -20.9% |
| + fast-adapting probability per context | 812,202 | -26.6% |

## On the real data (enwik9 checked: md5 e206c3450ac99950df65bf70ef61a12d)

| file | tcm | xz -9e | gzip -9 |
|---|---|---|---|
| first 10 MB of enwik9 | 2,132,403 (21.3%) | 2,720,256 | 3,685,296 |
| enwik8 (first 100 MB) | 19,935,295 (19.9%) | 24,831,648 | |

enwik8: compress 573 s, decompress 513 s, 1.5 GB RAM, round trip exact.
At that speed enwik9 takes about 1.6 hours each way, so about 30 times more
computation per byte fits in the prize's 50-hour budget.

Target: under 99,420,425 bytes for enwik9 including the decompressor, i.e.
under about 9.9% of the input.

Next: Wikipedia-specific preprocessing (word dictionary, capitalization flags,
markup and entity handling), then heavier models using the time budget.
