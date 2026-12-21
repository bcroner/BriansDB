#!/bin/bash
# Compress and decompress all of enwik9 with tcm and its LSTM, then check the
# round trip. Works on macOS (Apple silicon) and Linux.
#
#   caffeinate -i ./enwik9_lstm.sh          # macOS: keeps the Mac awake
#
# Work files (about 3.5 GB) go in $WORK (default ~/enwik9_run), not the repo.
# Memory: about 9 GB. Time: about a day each way, depending on the machine.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${WORK:-$HOME/enwik9_run}"
mkdir -p "$WORK"
cd "$WORK"

md5of() { if command -v md5 >/dev/null; then md5 -q "$1"; else md5sum "$1" | cut -d' ' -f1; fi; }
timed() { if [ "$(uname)" = Darwin ]; then /usr/bin/time -l "$@"; else /usr/bin/time -v "$@"; fi; }

# 1. enwik9 (1,000,000,000 bytes)
if [ ! -f enwik9 ]; then
    curl -L -o enwik9.zip https://mattmahoney.net/dc/enwik9.zip
    unzip -o enwik9.zip
fi
[ "$(md5of enwik9)" = e206c3450ac99950df65bf70ef61a12d ] || { echo "enwik9 checksum wrong"; exit 1; }

# 2. build: 2^26-slot context tables, 16M-entry match table, LSTM on
c++ -O3 -std=c++17 -DTCM_TBITS=26 -DTCM_MBITS=24 "$HERE/tcm.cpp" -o tcm_lstm

# 3. XML entities as single bytes (reversible: bytes 1-4 never occur in enwik9)
python3 - <<'EOF'
d = open('enwik9', 'rb').read()
for k, v in [(b'&quot;', 1), (b'&lt;', 2), (b'&gt;', 3), (b'&amp;', 4)]:
    d = d.replace(k, bytes([v]))
open('e9.ent', 'wb').write(d)
EOF

# 4. compress, 5. decompress
echo "compressing (started $(date))"
timed ./tcm_lstm c e9.ent e9.lstm.t 2> compress_time.txt
ls -l e9.lstm.t
echo "decompressing (started $(date))"
timed ./tcm_lstm d e9.lstm.t e9.lstm.out 2> decompress_time.txt

# 6. check: back through the entity transform to the original enwik9
python3 - <<'EOF'
d = open('e9.lstm.out', 'rb').read()
for k, v in [(b'&quot;', 1), (b'&lt;', 2), (b'&gt;', 3), (b'&amp;', 4)]:
    d = d.replace(bytes([v]), k)
open('enwik9.out', 'wb').write(d)
EOF
if cmp -s enwik9 enwik9.out; then
    echo "ROUND TRIP EXACT. Compressed size: $(wc -c < e9.lstm.t | tr -d ' ') bytes (finished $(date))"
else
    echo "ROUND TRIP FAILED"; exit 1
fi
