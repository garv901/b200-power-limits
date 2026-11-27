#!/usr/bin/env python3
"""Streaming download + MP8 conversion of deepseek-ai/DeepSeek-V4-Pro (2026-11-26).

Why: the Lor gpu VM caps the disk at 512 GB, so the 865 GB HF checkpoint cannot be stored. Each HF shard is downloaded
to /work/dl, converted with exactly the transforms of the reference inference/convert.py (fp4 experts kept as
float4_e2m1fn_x2; wo_a dequantized to bf16; names/sharding from convert.py's mapping; verified bit-identical to convert.py
on shard 00012 on cayenne), written as OUT/r{rank}/{shard}.safetensors (one file per HF shard per rank), then deleted.
wo_a weight and scale are always in the same HF shard (checked on the index), so per-shard conversion is exact.
capture.py loads every OUT/r{rank}/*.safetensors (instead of the single model{r}-mp8.safetensors of convert.py).
  cd /work/ref/inference && python convert_stream.py --out /dev/shm/v4conv --workers 8
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from safetensors.torch import safe_open, save_file

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_ranks import rename  # noqa: E402  (identical renaming to convert.py)

REPO, REV = 'deepseek-ai/DeepSeek-V4-Pro', 'b5968e9190ef611bbf34a7229255be88a0e937c1'
MP, NE = 8, 384


def convert_shard_rank(f, i):
    """Rank i's converted tensors from one open HF shard (safe_open handle): convert.py's transforms, one rank."""
    nle = NE // MP
    sd = {}
    for orig in f.keys():
        name, dim = rename(orig)
        if name is None:
            continue
        if 'experts' in name and 'shared_experts' not in name:
            idx = int(name.split('.')[-3])
            if idx < i * nle or idx >= (i + 1) * nle:
                continue
            sd[name] = f.get_tensor(orig)
        elif dim is not None:
            param = f.get_tensor(orig)
            assert param.size(dim) % MP == 0
            sh = param.size(dim) // MP
            sd[name] = param.narrow(dim, i * sh, sh).contiguous()
        else:
            sd[name] = f.get_tensor(orig)
    for name in list(sd.keys()):
        if name.endswith('wo_a.weight'):
            w = sd[name]
            s = sd.pop(name.replace('weight', 'scale'))
            w = w.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() * s[:, None, :, None].float()
            sd[name] = w.flatten(2, 3).flatten(0, 1).bfloat16()
        elif 'experts' in name and sd[name].dtype == torch.int8:
            sd[name] = sd[name].view(torch.float4_e2m1fn_x2)
    return sd


def convert_file(fp, out, shard):
    n = 0
    with safe_open(fp, framework='pt', device='cpu') as f:
        for i in range(MP):
            sd = convert_shard_rank(f, i)
            os.makedirs(f'{out}/r{i}', exist_ok=True)
            if sd:
                save_file(sd, f'{out}/r{i}/{shard}.tmp')
                os.rename(f'{out}/r{i}/{shard}.tmp', f'{out}/r{i}/{shard}')
            n += len(sd)
    return n


def work(fn, out, dl):
    from huggingface_hub import hf_hub_download
    if all(os.path.exists(f'{out}/r{i}/{fn}') for i in range(MP)):
        return fn, 'skip', 0, 0
    t0 = time.time()
    for k in range(5):
        try:
            p = hf_hub_download(REPO, fn, revision=REV, local_dir=dl)
            break
        except Exception as e:  # retry transient network errors
            print('retry', fn, e, flush=True); time.sleep(10)
    t1 = time.time()
    torch.set_num_threads(4)
    n = convert_file(p, out, fn)
    os.remove(p)
    return fn, n, t1 - t0, time.time() - t1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/dev/shm/v4conv')
    ap.add_argument('--dl', default='/work/dl')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    idx = json.load(open(hf_hub_download(REPO, 'model.safetensors.index.json', revision=REV, local_dir=a.dl)))
    files = sorted(set(idx['weight_map'].values()))
    print(len(files), 'shards', flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, fn, a.out, a.dl) for fn in files]
        for k, fu in enumerate(as_completed(futs)):
            fn, n, td, tc = fu.result()
            print(f'{time.time() - t0:7.0f}s [{k + 1}/{len(files)}] {fn} tensors={n} dl={td:.0f}s conv={tc:.0f}s', flush=True)
    # tokenizer files next to the weights, as convert.py does
    for fn in ['tokenizer.json', 'tokenizer_config.json']:
        os.replace(hf_hub_download(REPO, fn, revision=REV, local_dir=a.dl), f'{a.out}/{fn}')
    n = sum(len(os.listdir(f'{a.out}/r{i}')) for i in range(MP))
    print('done', n, 'files', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
