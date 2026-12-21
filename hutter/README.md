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

### All of enwik9, one stream, round trip verified

tcm without the LSTM, with 2^26-slot context tables and a 16M-entry match
table (`-DLSTM=0 -DTCM_TBITS=26 -DTCM_MBITS=24`), on the entity-transformed
enwik9 (980,080,307 bytes; the transform is reversible because bytes 1-4
never occur in enwik9):

| | |
|---|---|
| compressed | **154,196,364 bytes (15.4% of 1,000,000,000)** |
| compress | 17,669 s (4.9 h), peak 8.5 GiB |
| decompress | 19,040 s (5.3 h), peak 8.5 GiB |
| round trip | exact (decompressed output identical to the input, which reverses to enwik9's md5) |

Both runs fit the prize's 10 GB of memory. One 2-core cloud machine; the LSTM
version (`enwik9_lstm.sh`) runs about 6 times slower and is not in this table.

## Round 2 (first 10 MB of enwik9, measured one change at a time)

| change | size |
|---|---|
| stage 1 model | 2,132,403 |
| preprocessing: entities `&quot; &lt; &gt; &amp;` as single bytes (`wpre.py`) | 2,131,230 |
| preprocessing: + capitalization flags | 2,133,219 (worse; not used) |
| preprocessing: + 9,224-word dictionary | 2,129,173 + 33,972 dictionary (worse overall; not used) |
| model: three-word context, markup-state context ([[link]], {{template}}, <tag>, kind of line), orders 8 and 12, previous word + 2 bytes, markup-state mixer | 2,091,891 |
| model: fast probability adapts in one step (shift 1), confidence input from slot counts, third probability map, count limit 500 | **2,057,820** |
| RZN integral neural network (`rzn.hpp`, `-DRZN=1`), rule as specified | 2 MB test: 447,407 vs 447,003 without (worse) |
| RZN with output credit by agreement (`-DRZN_CREDIT=1`) | 2 MB: 446,666 (better); 10 MB: 2,059,274 (worse), 4.6x slower; off |

The RZN network learns (its own sign prediction is right 59.5% of the time
against 48.4% for repeating the last bit), but the other models already
capture what it finds. Its reward rule strengthens every firing neuron when
the prediction is right, including neurons that pushed the wrong way, so it
cannot single out the useful ones.

### Online LSTM (`lstm.hpp`, on by default; `-DLSTM=0` to turn off)

A byte-level LSTM (2 layers of 96 cells; every layer sees the previous byte)
predicts a distribution over the next byte. It is turned into a probability
for each bit by summing the bytes that match the bits seen so far. It is
trained while compressing: every 20 bytes it backpropagates through the last 20
steps and takes one Adam step (rate 0.004). Its prediction goes to the three
mixers (alone and scaled by its confidence) and to the final mixer.

| variant | size |
|---|---|
| 1 MB, without | 230,246 |
| 1 MB, LSTM 2x96, rate 0.006 | 227,180 |
| 10 MB slice, LSTM 2x96, rate 0.006 | 2,028,106 (round trip exact) |
| 10 MB slice, + mixer weights selected by LSTM confidence | 2,033,553 (worse; off) |
| 10 MB slice, LSTM 2x96, rate 0.004 (default) | **2,026,991**, 1.5% smaller than 2,057,820 |

LSTM on its own over 1 MB, in bits per byte: 1x128 cells 2.536, 1x200 cells
2.426, 2x96 cells 2.381. Speed: about 1,000 s per 10 MB with two runs sharing
the machine (88 s without the LSTM). Updating only the embedding rows that
were used, and vectorizing Adam, made it 6 times faster.

### RZN trained by gradient descent (`rzn_gd.hpp`, `-DRZNGD=1`)

The RZN network is used as a second-layer mixer. Its inputs are every
model's prediction, the three mixer outputs and the bit position. Its output
logit goes into the final mixer as a fifth input. Kept from RZN: integer weights,
sparse links (12 per source), each input fed to a positive half and a
negative half whose signs never flip, rewiring a link to a new neuron when
its weight is pushed past zero, and periodic decay. Changed: weights move by
gradient steps on the coding loss instead of fixed reward and disincentive
steps, and decay is 1/256 every 2^20 bits instead of halving.

| variant (10 MB slice unless noted) | size |
|---|---|
| backpropagation through firing neurons (`Net`) | 0.5 MB: 120,167 to 120,576 vs 120,038 without (worse at every rate tried) |
| each neuron trained on its own prediction error, output mixes them (`LocalNet`, default) | 0.5 MB: 118,959 (0.9% smaller) |
| `LocalNet`, 64 neurons, rates 2^-16 / 2^-14 | **2,053,275** vs 2,057,820 (0.22% smaller); round trip exact |
| `LocalNet`, 256 neurons | 2,055,155 |

Training each neuron on its own error works where backpropagation does not:
with backpropagation, the output weights keep driving the hidden layer to
saturation. The gain is largest early in the file and shrinks as the linear
mixers adapt. It costs about 5 to 6 times the run time (531 s vs 88 s for
10 MB), which is still under the prize limit for enwik9.

Round 2 on enwik8 (entities transformed, 98,117,386 bytes in):
**19,183,000 bytes**, against 19,935,295 for stage 1 (3.8% smaller).
Compress 1,228 s, decompress 1,205 s, about 2 GB RAM; round trip exact back
to the original enwik8.

The capitalization and dictionary transforms help compressors whose models
are built around them; this model already folds case in its word contexts
and finds long repeats with its match model.
