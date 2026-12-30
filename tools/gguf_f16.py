#!/usr/bin/env python3
"""gguf_f16.py - a GGUF whose 8-bit float tensors (F8_E4M3) stand in it as F16, every value exactly the same.
   tools/gguf_f16.py <in.gguf> <out.gguf>
Ollama (0.40.23 to 0.40.26) runs F8_E4M3, but its check of the file's header does not know the type and refuses the file. All other
tensors are copied byte by byte. No packages needed. The output appears under its name only once it is whole."""
import os, shutil, struct, sys

F16, F8 = 1, 43
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}      # of GGUF's value types; 8: text, 9: a list


def e4m3(b):
    s, e, m = -1.0 if b & 128 else 1.0, (b >> 3) & 15, b & 7
    if b & 127 == 127:
        return float("nan")
    return s * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


PAIRS = [struct.pack("<e", e4m3(b)) for b in range(256)]
LOW, HIGH = bytes(p[0] for p in PAIRS), bytes(p[1] for p in PAIRS)


def widen(x):
    out = bytearray(2 * len(x))
    out[0::2], out[1::2] = x.translate(LOW), x.translate(HIGH)
    return out


def number(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]


def skip(f, t):
    if t == 8:
        f.seek(number(f, "Q"), 1)
    elif t == 9:
        of, n = number(f, "I"), number(f, "Q")
        if of in SIZES:
            f.seek(n * SIZES[of], 1)
        else:
            for _ in range(n):
                skip(f, of)
    else:
        f.seek(SIZES[t], 1)


def main(src, dst):
    size = os.path.getsize(src)
    with open(src, "rb") as f:
        if f.read(4) != b"GGUF" or number(f, "I") != 3:
            sys.exit("%s: not a GGUF of version 3" % src)
        count, pairs, align = number(f, "Q"), number(f, "Q"), 32
        for _ in range(pairs):
            key, t = f.read(number(f, "Q")), number(f, "I")
            if key == b"general.alignment":
                align = number(f, "I")
            else:
                skip(f, t)
        meta = f.tell()
        tensors = []
        for _ in range(count):
            name = f.read(number(f, "Q"))
            shape = [number(f, "Q") for _ in range(number(f, "I"))]
            tensors.append([name, shape, number(f, "I"), number(f, "Q")])
        up = lambda n: (n + align - 1) // align * align
        data = up(f.tell())
        order = sorted(tensors, key=lambda t: t[3])
        ends = [t[3] for t in order[1:]] + [size - data]
        at, plan = 0, {}
        for t, end in zip(order, ends):
            n = end - t[3]      # with its padding
            if t[2] == F8:
                n = 1
                for d in t[1]:
                    n *= d
            plan[t[0]] = (at, n)
            at = up(at + n * (2 if t[2] == F8 else 1))
        wide = [t for t in tensors if t[2] == F8]
        if not wide:
            sys.exit("%s: no F8_E4M3 in it, it can be used as it is" % src)
        head = b"".join(struct.pack("<Q", len(n)) + n + struct.pack("<I%dQIQ" % len(s), len(s), *s, F16 if t == F8 else t, plan[n][0]) for n, s, t, _ in tensors)
        need, free = up(meta + len(head)) + at, shutil.disk_usage(os.path.dirname(os.path.abspath(dst))).free
        print("%d of %d tensors to F16; %.1f GB, %.1f GB are free" % (len(wide), count, need / 1e9, free / 1e9), flush=True)
        if free < need + 10e9:
            sys.exit("not enough room for %s (10 GB are to stay free)" % dst)
        part = dst + ".part"
        with open(part, "wb") as o:
            f.seek(0)
            o.write(f.read(meta) + head)
            start = up(o.tell())
            for t in order:
                pos, left = plan[t[0]]
                o.write(b"\0" * (start + pos - o.tell()))
                f.seek(data + t[3])
                while left:
                    x = f.read(min(left, 1 << 25))
                    if not x:
                        sys.exit("%s ends too early" % src)
                    o.write(widen(x) if t[2] == F8 else x)
                    left -= len(x)
            o.write(b"\0" * (start + at - o.tell()))
            o.flush()
            os.fsync(o.fileno())
    os.replace(part, dst)
    print("written: %s" % dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
