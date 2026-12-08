"""Software inversion codes on real data: how far can they cut bit toggles, counting the flag overhead?
python -I toggle/inv_codes.py <Qwen3-8B snapshot dir> <out.json>

Wire model (results/toggle_e2.md, toggle_d1.md): the same byte lane of consecutive 32 B sectors in address order shares
wires. Per byte, k = bits that differ from the previous sector's byte (as stored).
  chip toggles  = k                      (the HBM rail follows stored bit changes)
  wire toggles  = min(k, 9 - k)          (GPU side, if the hardware applies DBI-AC per byte)
Codes (applied to the stored data; flags are stored as extra bytes and their own toggles are counted):
  none        stored as is
  byte        invert each byte if k > 4 vs the previous stored sector; 1 flag bit per byte (+12.5 % bytes)
  half        invert each 16-bit half-word if > 8 of its 16 bits differ; 1 flag per 2 bytes (+6.25 %)
  word        per 32-bit word, > 16 of 32; 1 flag per 4 bytes (+3.1 %)
  sector      per 32 B sector, > 128 of 256; 1 flag per sector (+0.4 %)
  free        'byte' without flags: the bound no real code reaches
Flags: packed 8 per byte in a separate stream in the same order; their toggles use the same 32 B-sector wire model."""
import sys, os, json, glob, struct
import numpy as np

SNAP, OUT = sys.argv[1], sys.argv[2]
ROWS = 512
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
WIRE = np.minimum(POP, 9 - POP).astype(np.uint8)

def tensors():
    for f in sorted(glob.glob(os.path.join(SNAP, '*.safetensors'))):
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]; hdr = json.loads(fh.read(n)); base = 8 + n
        mm = np.memmap(f, dtype=np.uint8, mode='r')
        for name, d in hdr.items():
            if name == '__metadata__' or d['dtype'] != 'BF16' or len(d['shape']) != 2: continue
            a, b = d['data_offsets']
            yield name, mm[base + a: base + b].view(np.uint16).reshape(d['shape'])

def stats(sec):
    """sec: [n, 32] uint8 stored sectors. Returns (chip toggles, wire toggles) per payload byte per sector step."""
    x = sec[1:] ^ sec[:-1]
    return POP[x].mean(), WIRE[x].mean()

def encode(sec, g):
    """Sequential inversion per group of g bytes (g = 1, 2, 4, 32): invert the group if more than half its bits differ
    from the previous stored sector. Returns stored sectors and the flag bits [n, 32/g]."""
    n = sec.shape[0]; out = np.empty_like(sec); flags = np.zeros((n, 32 // g), dtype=np.uint8)
    out[0] = sec[0]; prev = sec[0].copy()
    for i in range(1, n):
        v = sec[i]; d = POP[v ^ prev].reshape(-1, g).sum(1)
        f = d > 4 * g; flags[i] = f
        m = np.repeat(f, g).astype(np.uint8) * 0xFF
        prev = v ^ m; out[i] = prev
    return out, flags

def flagcost(flags):
    """Pack the flag stream into bytes, lay it out in 32 B sectors, and return (bytes, chip toggles, wire toggles)."""
    b = np.packbits(flags.ravel()); n = b.size // 32 * 32
    if n < 64: return b.size, 0.0, 0.0
    s = b[:n].reshape(-1, 32); x = s[1:] ^ s[:-1]
    return b.size, float(POP[x].sum()) * b.size / n, float(WIRE[x].sum()) * b.size / n

def run(sec):
    n = sec.shape[0]; payload = n * 32; r = {}
    c, w = stats(sec); r['none'] = dict(chip=c, wire=w, overhead=0.0)
    for name, g in (('byte', 1), ('half', 2), ('word', 4), ('sector', 32)):
        st, fl = encode(sec, g); c, w = stats(st)
        fb, fc, fw = flagcost(fl)
        steps = (n - 1) * 32
        r[name] = dict(chip=(c * steps + fc) / steps, wire=(w * steps + fw) / steps, overhead=fb / payload)
        if g == 1: r['free'] = dict(chip=c, wire=w, overhead=0.0)
    return r

rng = np.random.default_rng(0)
res = {}
res['random'] = run(rng.integers(0, 256, size=(20000, 32), dtype=np.uint8))
mats = []
for name, w in tensors():
    if not any(l in name for l in ('layers.0.', 'layers.17.', 'layers.35.')) or 'proj' not in name: continue
    sec = np.array(w[:ROWS]).view(np.uint8).reshape(-1, 32)[:20000]
    mats.append(run(sec)); print(name, {k: round(v['chip'], 3) for k, v in mats[-1].items()}, flush=True)
res['qwen3_8b_bf16'] = {k: {m: float(np.mean([x[k][m] for x in mats])) for m in ('chip', 'wire', 'overhead')} for k in mats[0]}
fp8 = '/scratch/garv901/b200pl/data/e4_weights'
for f in sorted(glob.glob(os.path.join(fp8, '*fp8*')))[:2]:
    a = np.fromfile(f, dtype=np.uint8, count=32 * 20000)
    if a.size == 32 * 20000: res[os.path.basename(f)] = run(a.reshape(-1, 32))
print()
print('| data | code | bytes overhead | chip toggles per byte (k) | GPU wire toggles per byte, min(k, 9-k) | chip vs none | wire vs none |')
print('|---|---|---|---|---|---|---|')
for d, r in res.items():
    for k, v in r.items():
        print(f'| {d} | {k} | {100*v["overhead"]:.1f} % | {v["chip"]:.3f} | {v["wire"]:.3f} | '
              f'{100*(v["chip"]/r["none"]["chip"]-1):+.1f} % | {100*(v["wire"]/r["none"]["wire"]-1):+.1f} % |')
json.dump(res, open(OUT, 'w'), indent=1, default=float)
