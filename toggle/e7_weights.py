"""E7: sector toggle rate of real Qwen3-8B bf16 weights, in stored order and after model-preserving reorderings.
python -I toggle/e7_weights.py <model snapshot dir> <out.json>

toggle rate = mean fraction of bits that differ between consecutive 32-byte sectors in memory order (the quantity HBM
power follows in results/toggle.md). Variants per matrix (rows are contiguous in memory, row-major [out, in]):
  stored        the checkpoint as is
  perm_in_norm  columns (input dim) sorted by column L2 norm. Model-preserving if the producer of that input dim is
                permuted too: the hidden dim (residual stream, with RMSNorm weights) for q/k/v/gate/up, or the MLP
                intermediate dim for down_proj (gate/up rows permuted to match).
  perm_in_rand  columns randomly permuted (control)
  perm_in_sign  columns sorted by the sign-and-exponent pattern of the column (lexicographic on the top byte of a
                few sample rows), to put similar columns 16 apart
  sorted_rows   every row sorted by bit pattern (NOT model-preserving; a rough lower bound for any reordering)
  fp8_rowscale  e4m3 quantization with one scale per row (fewer bytes; shows toggle rate per byte for fp8)
Reads the safetensors files directly (JSON header + raw bytes); the files are data, nothing is executed."""
import sys, os, json, glob, struct
import numpy as np

SNAP, OUT = sys.argv[1], sys.argv[2]
ROWS = 1024   # rows sampled per matrix (contiguous from the start)

def tensors():
    for f in sorted(glob.glob(os.path.join(SNAP, '*.safetensors'))):
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]; hdr = json.loads(fh.read(n)); base = 8 + n
        mm = np.memmap(f, dtype=np.uint8, mode='r')
        for name, d in hdr.items():
            if name == '__metadata__' or d['dtype'] != 'BF16' or len(d['shape']) != 2: continue
            a, b = d['data_offsets']
            yield name, d['shape'], mm[base + a: base + b].view(np.uint16).reshape(d['shape'])

def tog32(u16):
    """u16: 2-D uint16 array (row-major memory order). Fraction of bits differing between consecutive 32 B sectors."""
    b = np.ascontiguousarray(u16).view(np.uint8).ravel()
    n = b.size // 32 * 32; s = b[:n].reshape(-1, 32)
    return float(np.bitwise_count(s[1:] ^ s[:-1]).sum()) / (8.0 * 32 * (s.shape[0] - 1))

def bf16_to_f32(u16): return (u16.astype(np.uint32) << 16).view(np.float32)

E4M3_MAX = 448.0
def to_e4m3_bytes(x):
    """Round float32 to e4m3fn bit patterns (sign, 4 exp bits bias 7, 3 mantissa bits); saturating; no NaN output."""
    s = (x < 0).astype(np.uint8) << 7; a = np.minimum(np.abs(x), E4M3_MAX)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -9))).astype(np.int32); e = np.clip(e, -6, 8)
    m = np.round(a / 2.0 ** e * 8).astype(np.int32)              # 8..16 for normals, < 8 for subnormals at e=-6
    over = m >= 16; e = np.where(over, e + 1, e); m = np.where(over, m // 2, m)
    norm = (m >= 8) & (e >= -6)
    eb = np.where(norm, e + 7, 0); mb = np.where(norm, m - 8, m)
    big = (eb > 15) | ((eb == 15) & (mb > 6)); eb = np.where(big, 15, eb); mb = np.where(big, 6, mb)
    return (s | (eb.astype(np.uint8) << 3) | mb.astype(np.uint8)).astype(np.uint8)

def tog32_bytes(b2d):
    b = np.ascontiguousarray(b2d).ravel(); n = b.size // 32 * 32; s = b[:n].reshape(-1, 32)
    return float(np.bitwise_count(s[1:] ^ s[:-1]).sum()) / (8.0 * 32 * (s.shape[0] - 1))

rng = np.random.default_rng(0)
LAYERS = ('layers.0.', 'layers.17.', 'layers.35.')
res = []
for name, shape, w in tensors():
    if not any(l in name for l in LAYERS) or 'proj' not in name: continue
    x = np.array(w[:ROWS])                                       # uint16 [ROWS, in]
    f = bf16_to_f32(x)
    r = {'name': name, 'shape': shape}
    r['stored'] = tog32(x)
    r['perm_in_rand'] = tog32(x[:, rng.permutation(x.shape[1])])
    r['perm_in_norm'] = tog32(x[:, np.argsort(np.linalg.norm(f, axis=0))])
    top = (x[:8] >> 8).astype(np.uint8).T                          # [in, 8] top bytes of 8 sample rows
    r['perm_in_sign'] = tog32(x[:, np.lexsort(top.T[::-1])])
    r['sorted_rows'] = tog32(np.sort(x.view(np.int16) ^ np.int16(0), axis=1).view(np.uint16))   # value-sorted proxy
    sc = np.abs(f).max(axis=1, keepdims=True) / E4M3_MAX; sc[sc == 0] = 1
    r['fp8_rowscale'] = tog32_bytes(to_e4m3_bytes(f / sc))
    hi = np.bitwise_count(((x[:, 16:] ^ x[:, :-16]) >> 8).astype(np.uint16)).mean() / 8
    lo = np.bitwise_count(((x[:, 16:] ^ x[:, :-16]) & 0xFF).astype(np.uint16)).mean() / 8
    r['hi_byte_toggle'], r['lo_byte_toggle'] = float(hi), float(lo)
    res.append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

keys = ['stored', 'perm_in_rand', 'perm_in_norm', 'perm_in_sign', 'sorted_rows', 'fp8_rowscale', 'hi_byte_toggle', 'lo_byte_toggle']
summ = {k: float(np.mean([r[k] for r in res])) for k in keys}
print('\nmean over', len(res), 'matrices:', {k: round(v, 4) for k, v in summ.items()})
json.dump({'per_matrix': res, 'mean': summ, 'rows_sampled': ROWS, 'layers': LAYERS}, open(OUT, 'w'), indent=1)
