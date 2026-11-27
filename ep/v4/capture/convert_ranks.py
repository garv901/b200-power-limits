#!/usr/bin/env python3
"""Memory-bounded variant of DeepSeek inference/convert.py (2026-11-26): same name mapping, sharding and fp4 handling,
but converts only the ranks given by --ranks and reads only the tensors those ranks need (convert.py keeps all 8 rank
state dicts, i.e. the whole ~865 GB checkpoint, in RAM at once). Run several processes in parallel, e.g. one per rank.
  cd /work/ref/inference && python /work/capture/convert_ranks.py --hf-ckpt-path /work/hf --save-path /work/v4conv \
      --n-experts 384 --model-parallel 8 --ranks 0 [--expert-dtype fp4 is the default behaviour: int8 -> float4_e2m1fn_x2]
"""
import os, shutil, sys
from argparse import ArgumentParser
from glob import glob

import torch
from safetensors.torch import safe_open, save_file

sys.path.insert(0, os.getcwd())
from convert import mapping  # noqa: E402  (reference convert.py in cwd)


def rename(name):
    """Identical to the renaming in convert.py main()."""
    if name.startswith("model."):
        name = name[len("model."):]
    if name.startswith("mtp.") and ("emb" in name or name.endswith("head.weight")):
        return None, None
    name = name.replace("self_attn", "attn")
    name = name.replace("mlp", "ffn")
    name = name.replace("weight_scale_inv", "scale")
    name = name.replace("e_score_correction_bias", "bias")
    if any(x in name for x in ["hc", "attn_sink", "tie2eid", "ape"]):
        key = name.split(".")[-1]
    else:
        key = name.split(".")[-2]
    if key in mapping:
        new_key, dim = mapping[key]
    else:
        new_key, dim = key, None
    return name.replace(key, new_key), dim


def main(hf, save, n_experts, mp, ranks, expert_dtype):
    torch.set_num_threads(8)
    nle = n_experts // mp
    for i in ranks:
        sd = {}
        for fp in sorted(glob(os.path.join(hf, "*.safetensors"))):
            with safe_open(fp, framework="pt", device="cpu") as f:
                for orig in f.keys():
                    name, dim = rename(orig)
                    if name is None:
                        continue
                    if "experts" in name and "shared_experts" not in name:
                        idx = int(name.split(".")[-3])
                        if idx < i * nle or idx >= (i + 1) * nle:
                            continue
                        sd[name] = f.get_tensor(orig)
                    elif dim is not None:
                        param = f.get_tensor(orig)
                        assert param.size(dim) % mp == 0
                        sh = param.size(dim) // mp
                        sd[name] = param.narrow(dim, i * sh, sh).contiguous()
                    else:
                        sd[name] = f.get_tensor(orig)
        for name in list(sd.keys()):
            if name.endswith("wo_a.weight"):
                weight = sd[name]
                scale = sd.pop(name.replace("weight", "scale"))
                weight = weight.unflatten(0, (-1, 128)).unflatten(-1, (-1, 128)).float() * scale[:, None, :, None].float()
                sd[name] = weight.flatten(2, 3).flatten(0, 1).bfloat16()
            elif "experts" in name and sd[name].dtype == torch.int8:
                assert expert_dtype != "fp8", "fp8 experts not supported here"
                sd[name] = sd[name].view(torch.float4_e2m1fn_x2)
        os.makedirs(save, exist_ok=True)
        save_file(sd, os.path.join(save, f"model{i}-mp{mp}.safetensors"))
        print("saved rank", i, len(sd), "tensors", flush=True)
        del sd
    for file in ["tokenizer.json", "tokenizer_config.json"]:
        if os.path.exists(os.path.join(hf, file)):
            shutil.copyfile(os.path.join(hf, file), os.path.join(save, file))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--hf-ckpt-path", required=True)
    p.add_argument("--save-path", required=True)
    p.add_argument("--n-experts", type=int, required=True)
    p.add_argument("--model-parallel", type=int, required=True)
    p.add_argument("--ranks", required=True)
    p.add_argument("--expert-dtype", default=None)
    a = p.parse_args()
    main(a.hf_ckpt_path, a.save_path, a.n_experts, a.model_parallel, [int(x) for x in a.ranks.split(",")], a.expert_dtype)
