#!/usr/bin/env python3
"""Prototype of the reversible Wikipedia preprocessing for tcm.

    wpre.py build-dict <text> <dict> [n]   choose the n most useful words
    wpre.py enc <dict> <in> <out>          transform
    wpre.py dec <dict> <in> <out>          undo

Uses only byte values that never occur in enwik9:
  entities  &quot; &lt; &gt; &amp;  ->  0x01 0x02 0x03 0x04
  0x05  capitalize the next word (first letter upper case)
  0x06  upper-case the next word
  dictionary codes: 1 byte from ONE (most frequent words) or a prefix byte from
  PRE followed by any byte (256 words per prefix)
"""
import re
import sys
from collections import Counter

ENT = {b'&quot;': 1, b'&lt;': 2, b'&gt;': 3, b'&amp;': 4}
CAP, ALLCAP = 5, 6
UNUSED = [0, 7, 8, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F] + list(range(0x10, 0x20)) + \
         [0x7F, 0xC0, 0xC1, 0xDD, 0xDF] + list(range(0xF1, 0x100))
ONE = UNUSED[:8]          # 8 one-byte codes
PRE = UNUSED[8:]          # 36 prefixes x 256 = 9216 two-byte codes
WORD = re.compile(rb'[A-Za-z]+')


def case_fold(data):
    out = bytearray()
    pos = 0
    for m in WORD.finditer(data):
        out += data[pos:m.start()]
        w = m.group()
        if len(w) > 1 and w.isupper():
            out.append(ALLCAP); out += w.lower()
        elif w[:1].isupper() and (len(w) == 1 or w[1:].islower()):
            out.append(CAP); out += w.lower()
        else:
            out += w
        pos = m.end()
    out += data[pos:]
    return bytes(out)


def entities(data):
    for k, v in ENT.items():
        data = data.replace(k, bytes([v]))
    return data


def build_dict(path, dpath, n=8 + 36 * 256):
    data = case_fold(entities(open(path, 'rb').read()))
    cnt = Counter(re.findall(rb'[a-z]+', data))
    # rank by bytes saved: one-byte codes for the top 8, two-byte codes after
    cand = sorted(((c * (len(w) - 2), w) for w, c in cnt.items() if len(w) >= 3), reverse=True)[:n]
    words = [w for _, w in cand]
    words.sort(key=lambda w: -cnt[w])            # most frequent first get 1-byte codes
    open(dpath, 'wb').write(b'\n'.join(words) + b'\n')


def load_dict(dpath):
    words = open(dpath, 'rb').read().split(b'\n')[:-1]
    codes = {}
    table = {}
    for i, w in enumerate(words):
        if i < len(ONE):
            c = bytes([ONE[i]])
        else:
            j = i - len(ONE)
            c = bytes([PRE[j // 256], j % 256])
        codes[w] = c
        table[c] = w
    return codes, table


def enc(dpath, src, dst):
    codes, _ = load_dict(dpath)
    data = case_fold(entities(open(src, 'rb').read()))
    lw = re.compile(rb'[a-z]+')
    out = lw.sub(lambda m: codes.get(m.group(), m.group()), data)
    open(dst, 'wb').write(out)


def dec(dpath, src, dst):
    _, table = load_dict(dpath)
    data = open(src, 'rb').read()
    one = set(ONE)
    pre = set(PRE)
    # 1. expand dictionary codes
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b in one:
            out += table[bytes([b])]; i += 1
        elif b in pre:
            out += table[data[i:i + 2]]; i += 2
        else:
            out.append(b); i += 1
    data = bytes(out)
    # 2. undo case folding
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == CAP or b == ALLCAP:
            m = WORD.match(data, i + 1)
            w = m.group()
            out += w.upper() if b == ALLCAP else w[:1].upper() + w[1:]
            i = m.end()
        else:
            out.append(b); i += 1
    data = bytes(out)
    # 3. entities
    for k, v in ENT.items():
        data = data.replace(bytes([v]), k)
    open(dst, 'wb').write(data)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build-dict':
        build_dict(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:5]))
    elif cmd == 'enc':
        enc(*sys.argv[2:5])
    elif cmd == 'dec':
        dec(*sys.argv[2:5])
