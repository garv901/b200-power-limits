#!/usr/bin/env python3
"""Download the raw deepseek-ai/DeepSeek-V4-Pro HF checkpoint into RAM (/dev/shm/hf, flat, original file names), 2026-11-26.
The VM disk is 512 GB, so each shard is downloaded to /work/dl and then moved to /dev/shm/hf. No converted copy is kept:
capture.py converts each rank's part on the fly while loading (convert_stream.convert_shard_rank == reference convert.py).
  python download_hf.py --out /dev/shm/hf --workers 20
"""
import argparse, json, os, shutil, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import hf_hub_download

REPO, REV = 'deepseek-ai/DeepSeek-V4-Pro', 'b5968e9190ef611bbf34a7229255be88a0e937c1'


def get(fn, out, dl):
    if os.path.exists(f'{out}/{fn}'):
        return fn, 'skip'
    for k in range(10):
        try:
            p = hf_hub_download(REPO, fn, revision=REV, local_dir=dl)
            break
        except Exception as e:
            print('retry', fn, e, flush=True); time.sleep(15)
    shutil.move(p, f'{out}/{fn}.tmp')
    os.rename(f'{out}/{fn}.tmp', f'{out}/{fn}')
    return fn, 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/dev/shm/hf')
    ap.add_argument('--dl', default='/work/dl')
    ap.add_argument('--workers', type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = ['model.safetensors.index.json', 'config.json', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json']
    for fn in meta:
        get(fn, a.out, a.dl)
    files = sorted(set(json.load(open(f'{a.out}/model.safetensors.index.json'))['weight_map'].values()))
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(get, fn, a.out, a.dl) for fn in files]
        for k, fu in enumerate(as_completed(futs)):
            fn, st = fu.result()
            print(f'{time.time() - t0:7.0f}s [{k + 1}/{len(files)}] {fn} {st}', flush=True)
    print('done', len(files), 'shards', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
