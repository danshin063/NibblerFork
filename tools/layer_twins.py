"""Are the experts of layer L + 16 copies of those of layer L? (Flash-Next: layers 8-23 and 24-39 choose the same expert numbers for 40-72 % of a
token's choices, by chance it would be 2 %: experts.trace of report 20261223-073750.) Equal bytes would let one block on the card serve both.
Reads a few experts of each pair and every small tensor. Usage: python3 -I layer_twins.py <checkpoint dir> [distance = 16]"""
import json, re, struct, sys
from pathlib import Path

root, D = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 16
one = root / 'model.safetensors'
index = root / 'model.safetensors.index.json'
shards = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else [one.name]
where = {}
for s in shards:
    with open(root / s, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        for name, t in json.loads(f.read(n)).items():
            m = re.search(r'(?:^|\.)layers\.(\d+)\.(.+)$', name)
            if m and 'visual' not in name and 'mtp' not in name:
                a, b = t['data_offsets']
                where[int(m[1]), m[2]] = (s, 8 + n + a, b - a, t['dtype'])


def read(key, most=1 << 22):
    s, at, size, _ = where[key]
    with open(root / s, 'rb') as f:
        f.seek(at)
        return f.read(min(size, most))


def alike(a, b):
    """Part of the bytes that are equal."""
    n = min(len(a), len(b))
    return (int.from_bytes(a[:n], 'little') ^ int.from_bytes(b[:n], 'little')).to_bytes(n, 'little').count(0) / max(n, 1)


layers = 1 + max(l for l, _ in where)
EXPERTS = (0, 1, 77, 200, 311, 510)
print(f'{layers} layers; part of equal bytes, layer L against L + {D}; "other" is expert e against e + 1 of L + {D}: what chance gives')
same = total = 0
for l in range(layers - D):
    part = {}
    for (x, name) in [k for k in where if k[0] == l and (l + D, k[1]) in where]:
        m = re.search(r'experts\.(\d+)\.(.+)$', name)
        if m and int(m[1]) not in EXPERTS:
            continue
        a = read((l, name))
        b = read((l + D, name))
        kind = 'expert ' + m[2] if m else name
        part.setdefault(kind, []).append((alike(a, b), len(a), a == b))
        if m:
            total += 1
            same += a == b
            o = name.replace(f'experts.{m[1]}.', f'experts.{int(m[1]) + 1}.')
            if len(a) > 4096 and (l + D, o) in where:
                part.setdefault('other ' + m[2], []).append((alike(a, read((l + D, o))), len(a), False))
    big = {k: v for k, v in part.items() if v[0][1] > 4096}
    equal = [k for k, v in part.items() if all(x[2] for x in v) and v[0][1] > 64]
    ex = ', '.join(f'{k[7:] if k.startswith("expert ") else k} {sum(x[0] for x in v) / len(v):.3f}' for k, v in sorted(big.items()) if k.startswith(('expert ', 'other ')))
    print(f'layer {l:2d} - {l + D:2d}: {ex}; tensors wholly equal: {", ".join(equal) or "none"}')
print(f'RESULT expert tensors looked at: {total}, wholly equal: {same}')
