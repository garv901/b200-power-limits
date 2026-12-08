"""E4: build the weight files for the real-weight GEMV tests (CPU only).
python -I toggle/e4/prep_weights.py <out dir>

Writes raw byte files (no headers):
  bf16_8g.bin      8 GiB of Qwen3-8B linear weights (q/k/v/o/gate/up/down proj of the layers, in file order), raw bf16
  bf16_4g.bin      the first 4 GiB of bf16_8g.bin
  fp8_own.bin      4 GiB: the same weights quantized to fp8 e4m3, one fp32 scale per 128 values (amax / 448)
  fp8_own.scale    fp32 scales of fp8_own.bin
  fp4_own.bin      4 GiB: the same weights quantized to fp4 e2m1 (MXFP4-like: one power-of-two scale per 32 values),
                   two values per byte, low nibble first; the 6.9 G weights wrap to fill 8 G values
  fp4_own.scale    fp32 scales (powers of two) of fp4_own.bin
  fp8_qwen.bin     4 GiB of the F8_E4M3 weight tensors of Qwen3-30B-A3B-FP8 as shipped (block-quantized by Qwen)
And stats.json: fraction of 1 bits, toggle rate between consecutive 4 B words and between the same bits of
consecutive 32 B sectors (on 64 MiB samples)."""
import sys, os, json, glob, struct
import numpy as np, ml_dtypes

O = sys.argv[1]; os.makedirs(O, exist_ok=True)
HUB = '/scratch/hf/hub'
G = 1 << 30
LIN = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')

def tensors(model, want):
    """Yield (name, dtype string, memmap of raw bytes) for the tensors of a safetensors checkpoint, in file order."""
    for f in sorted(glob.glob(f'{HUB}/models--{model}/snapshots/*/model-*.safetensors')):
        with open(f, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]; hdr = json.loads(fh.read(n))
        mm = np.memmap(f, dtype=np.uint8, mode='r')
        items = sorted(((k, v) for k, v in hdr.items() if k != '__metadata__'), key=lambda kv: kv[1]['data_offsets'][0])
        for k, v in items:
            if want(k, v):
                a, b = v['data_offsets']; yield k, v['dtype'], mm[8 + n + a: 8 + n + b]

def collect(model, want, nbytes):
    out = np.empty(nbytes, np.uint8); o = 0
    while o < nbytes:   # wrap around if the model has fewer bytes
        for k, dt, raw in tensors(model, want):
            m = min(len(raw), nbytes - o); out[o:o + m] = raw[:m]; o += m
            if o >= nbytes: break
    return out

def stats(b):
    s = b[:64 << 20]; w = s.view(np.uint32)
    pc = lambda x: np.unpackbits(x.view(np.uint8)).mean()
    sec = s.reshape(-1, 32)
    return dict(ones=float(pc(s)), tog4=float(pc(w[1:] ^ w[:-1])), tog32=float(pc(sec[1:] ^ sec[:-1])))

S = {}
is_lin = lambda k, v: v['dtype'] == 'BF16' and k.endswith('.weight') and any(p in k for p in LIN)
p = f'{O}/bf16_8g.bin'
if not os.path.exists(p):
    bf = collect('Qwen--Qwen3-8B', is_lin, 8 * G); bf.tofile(p)
bf = np.fromfile(p, np.uint8); S['bf16'] = stats(bf)
if not os.path.exists(f'{O}/bf16_4g.bin'): bf[:4 * G].tofile(f'{O}/bf16_4g.bin')
v16 = bf.view(np.uint16)   # 4 G bf16 values

def chunks(nvals, step=1 << 26):
    for i in range(0, nvals, step): yield i, min(step, nvals - i)
def as_f32(i, m):
    j = np.arange(i, i + m) % len(v16)
    return (v16[j].astype(np.uint32) << 16).view(np.float32)

if not os.path.exists(f'{O}/fp8_own.bin'):
    n8 = 4 * G; q = np.empty(n8, np.uint8); sc = np.empty(n8 // 128, np.float32)
    for i, m in chunks(n8):
        x = as_f32(i, m).reshape(-1, 128); s = np.abs(x).max(1) / 448.0; s[s == 0] = 1.0
        q[i:i + m] = (x / s[:, None]).astype(ml_dtypes.float8_e4m3fn).view(np.uint8).ravel(); sc[i // 128:(i + m) // 128] = s
    q.tofile(f'{O}/fp8_own.bin'); sc.tofile(f'{O}/fp8_own.scale')
S['fp8_own'] = stats(np.fromfile(f'{O}/fp8_own.bin', np.uint8, count=64 << 20))

if not os.path.exists(f'{O}/fp4_own.bin'):
    n4 = 8 * G; q = np.empty(n4 // 2, np.uint8); sc = np.empty(n4 // 32, np.float32)
    for i, m in chunks(n4):
        x = as_f32(i, m).reshape(-1, 32); a = np.abs(x).max(1); a[a == 0] = 1.0
        s = np.exp2(np.ceil(np.log2(a / 6.0))).astype(np.float32)
        c = (x / s[:, None]).astype(ml_dtypes.float4_e2m1fn).view(np.uint8).ravel() & 0xF
        q[i // 2:(i + m) // 2] = c[0::2] | (c[1::2] << 4); sc[i // 32:(i + m) // 32] = s
    q.tofile(f'{O}/fp4_own.bin'); sc.tofile(f'{O}/fp4_own.scale')
S['fp4_own'] = stats(np.fromfile(f'{O}/fp4_own.bin', np.uint8, count=64 << 20))

if not os.path.exists(f'{O}/fp8_qwen.bin'):
    collect('Qwen--Qwen3-30B-A3B-FP8', lambda k, v: v['dtype'] == 'F8_E4M3', 4 * G).tofile(f'{O}/fp8_qwen.bin')
S['fp8_qwen'] = stats(np.fromfile(f'{O}/fp8_qwen.bin', np.uint8, count=64 << 20))
rnd = np.random.default_rng(1).integers(0, 256, 64 << 20, dtype=np.uint8); S['random_bytes'] = stats(rnd)
json.dump(S, open(f'{O}/stats.json', 'w'), indent=1); print(json.dumps(S, indent=1))
