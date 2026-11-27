#!/usr/bin/env python3
"""Capture a DeepSeek-V4-Pro prefill trace with the reference inference code (2026-11-26).

Run from the reference inference dir (so `import model` resolves to DeepSeek's model.py, unmodified):
  cd /work/ref/inference && torchrun --nproc-per-node 8 /work/capture/capture.py \
      --ckpt-path /work/v4conv --config config.json --tokens /work/capture/token_ids.pt --out /work/trace

Model parallel 8 (the reference's only mode: TP attention / vocab, experts split 48 per rank, all-reduce), one prompt
per forward (bsz 1, start_pos 0, 16384 tokens). Activations after every all-reduce are replicated on all ranks, so rank
l % world saves layer l. Capture uses forward hooks only (no edits to model.py):
  attn_in   = input x of Attention.forward      (after hc_pre + attn_norm)          (S, 7168) bf16
  moe_in    = input x of MoE.forward            (after hc_pre + ffn_norm)           (S, 7168) bf16
  topk_idx  = Gate.forward indices (score top-6 after bias, or tid2eid[token] for hash layers 0-2)  (S, 6) int32
  topk_w    = Gate.forward weights (original scores gathered, normalised, * route_scale)           (S, 6) float32
  idx_topk  = Indexer.forward output with the offset removed: out - offset where out != -1, else -1  (S, 1024) int32
              (= index_score.topk(1024) over compressed positions of this prompt, -1 where position >= (t+1)//4;
               order = descending score, as returned by torch.topk; window indices are NOT included)
Per-prompt parts go to OUT/parts/L{l:02d}_p{p}.pt, then are merged to OUT/L{l:02d}.pt (prompt-major, 8*16384 rows).
Final-layer sanity: full-sequence logits (vocab-parallel head), top-1 next-token accuracy and mean NLL per prompt.
"""
import argparse, json, os, sys, time

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
import model as M  # noqa: E402  (DeepSeek reference model.py from cwd, or a test stub dir earlier on sys.path)


def log(*a):
    if dist.get_rank() == 0:
        print(time.strftime('%H:%M:%S'), *a, flush=True)


class Capture:
    def __init__(self, model, world, rank, seq):
        self.world, self.rank, self.seq = world, rank, seq
        self.cur = {}      # layer -> dict of CPU tensors for the current prompt (owned layers only)
        self.stats = {}    # final-head sanity for the current prompt
        self.input_ids = None
        for l, blk in enumerate(model.layers):
            own = (l % world) == rank
            blk.attn.register_forward_pre_hook(self._pre(l, 'attn_in', own))
            blk.ffn.register_forward_pre_hook(self._pre(l, 'moe_in', own))
            blk.ffn.gate.register_forward_hook(self._gate(l, own))
            if blk.attn.compress_ratio == 4:
                blk.attn.indexer.register_forward_hook(self._indexer(l, own))
        model.head.register_forward_pre_hook(self._head)

    def _d(self, l):
        return self.cur.setdefault(l, {})

    def _pre(self, l, name, own):
        def hook(mod, args):
            if own:
                x = args[0]
                self._d(l)[name] = x.reshape(-1, x.size(-1)).to(torch.bfloat16).cpu()
        return hook

    def _gate(self, l, own):
        def hook(mod, args, out):
            if own:
                w, idx = out
                self._d(l)['topk_w'] = w.float().cpu()
                self._d(l)['topk_idx'] = idx.to(torch.int32).cpu()
        return hook

    def _indexer(self, l, own):
        def hook(mod, args, out):
            if own:
                offset = args[3]
                assert out.size(0) == 1
                raw = torch.where(out < 0, -1, out - offset)
                self._d(l)['idx_topk'] = raw[0].to(torch.int32).cpu()
        return hook

    @torch.inference_mode()
    def _head(self, head, args):
        h, hc_fn, hc_scale, hc_base, norm = args
        x = norm(head.hc_head(h, hc_fn, hc_scale, hc_base))[0]          # (S, dim)
        tgt = self.input_ids[0, 1:]
        S = x.size(0)
        lo = self.rank * head.part_vocab_size
        preds, nll, n_ok = [], 0.0, 0
        for s in range(0, S - 1, 2048):
            e = min(s + 2048, S - 1)
            lg = F.linear(x[s:e].float(), head.weight)                    # (c, V/world) fp32
            m, a = lg.max(-1)
            lse = torch.logsumexp(lg, -1)
            t = tgt[s:e].long() - lo
            inr = (t >= 0) & (t < head.part_vocab_size)
            tl = torch.where(inr, lg.gather(1, t.clamp(0, head.part_vocab_size - 1)[:, None])[:, 0],
                             torch.full_like(m, float('-inf')))
            if self.world > 1:
                ms = [torch.empty_like(m) for _ in range(self.world)]
                as_ = [torch.empty_like(a) for _ in range(self.world)]
                ls = [torch.empty_like(lse) for _ in range(self.world)]
                dist.all_gather(ms, m); dist.all_gather(as_, a + lo); dist.all_gather(ls, lse)
                dist.all_reduce(tl, op=dist.ReduceOp.MAX)
                ms, as_, ls = torch.stack(ms), torch.stack(as_), torch.stack(ls)
                pred = as_.gather(0, ms.argmax(0)[None])[0]
                glse = torch.logsumexp(ls, 0)
            else:
                pred, glse = a, lse
            preds.append(pred)
            nll += (glse - tl).sum().item()
            n_ok += (pred == tgt[s:e].long()).sum().item()
        self.stats = dict(top1_acc=n_ok / (S - 1), mean_nll=nll / (S - 1), preds=torch.cat(preds).to(torch.int32).cpu())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt-path', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seq', type=int, default=16384)
    ap.add_argument('--prompts', default='')          # e.g. "0,1" to (re)run a subset; default all
    ap.add_argument('--no-merge', action='store_true')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--test-init', action='store_true')  # CPU logic test: random weights instead of a checkpoint
    a = ap.parse_args()

    world = int(os.getenv('WORLD_SIZE', '1')); rank = int(os.getenv('RANK', '0')); lrank = int(os.getenv('LOCAL_RANK', '0'))
    dist.init_process_group('nccl' if a.device == 'cuda' else 'gloo')
    if a.device == 'cuda':
        torch.cuda.set_device(lrank)
        torch.cuda.memory._set_allocator_settings('expandable_segments:True')
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    torch.manual_seed(0)
    cfg = json.load(open(a.config))
    args = M.ModelArgs(**cfg)
    args.max_batch_size = 1
    args.max_seq_len = a.seq
    t0 = time.time()
    with torch.device(a.device):
        model = M.Transformer(args)
    if a.test_init:
        g = torch.Generator().manual_seed(1)
        for n, p in model.named_parameters():
            with torch.no_grad():
                if p.dtype == torch.int32:
                    p.copy_(torch.randint(0, args.n_routed_experts, p.shape, generator=g))
                elif n.endswith('norm.weight'):
                    p.fill_(1.0)
                else:
                    p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p.dtype))
    else:
        from safetensors.torch import load_model
        single = os.path.join(a.ckpt_path, f'model{rank}-mp{world}.safetensors')
        if os.path.exists(single):      # layout of the reference convert.py
            load_model(model, single, strict=False)
        else:
            import glob
            from safetensors import safe_open
            from safetensors.torch import load_file
            sd = model.state_dict()
            seen = set()
            if os.path.exists(os.path.join(a.ckpt_path, 'model.safetensors.index.json')):
                # raw HF checkpoint: convert this rank's part on the fly with convert_stream.convert_shard_rank,
                # which is bit-identical to the reference convert.py (tested on shard 00012, all 8 ranks)
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                from convert_stream import convert_shard_rank
                files = sorted(glob.glob(os.path.join(a.ckpt_path, 'model-*.safetensors')))

                def gen():
                    for fp in files:
                        with safe_open(fp, framework='pt', device='cpu') as f:
                            yield convert_shard_rank(f, rank)
            else:                       # layout of convert_stream.py: CKPT/r{rank}/<hf shard name>
                files = sorted(glob.glob(os.path.join(a.ckpt_path, f'r{rank}', '*.safetensors')))

                def gen():
                    for fp in files:
                        yield load_file(fp)
            assert len(files) == 64, len(files)
            unused = []
            for part in gen():
                for k, v in part.items():
                    if k in sd:
                        assert sd[k].shape == v.shape, (k, sd[k].shape, v.shape)
                        sd[k].copy_(v); seen.add(k)
                    else:
                        unused.append(k)
            ptrs = {sd[k].data_ptr() for k in seen}
            missing = [k for k in sd if k not in seen and sd[k].data_ptr() not in ptrs]   # ignore aliases (mtp.embed/head)
            log(f'loaded {len(seen)} tensors; missing {len(missing)} {missing[:8]}; unused {len(unused)} {unused[:8]}')
            assert not missing, missing
    torch.set_default_device(a.device)
    t_load = time.time() - t0
    log(f'model loaded in {t_load:.0f}s')

    tokens = torch.load(a.tokens).view(-1, a.seq)
    n = tokens.size(0)
    todo = [int(p) for p in a.prompts.split(',')] if a.prompts else list(range(n))
    cap = Capture(model, world, rank, a.seq)
    os.makedirs(os.path.join(a.out, 'parts'), exist_ok=True)
    stats_path = os.path.join(a.out, 'parts', 'head_stats.json')
    allstats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    n_layers = len(model.layers)
    times = {}
    for p in todo:
        ids = tokens[p:p + 1].to(a.device).long()
        cap.input_ids = ids
        cap.cur = {}
        if a.device == 'cuda':
            torch.cuda.synchronize()
        dist.barrier()
        t1 = time.time()
        model(ids, 0)
        if a.device == 'cuda':
            torch.cuda.synchronize()
        t_fwd = time.time() - t1
        for l, d in cap.cur.items():
            torch.save(d, os.path.join(a.out, 'parts', f'L{l:02d}_p{p}.pt'))
        dist.barrier()
        t_all = time.time() - t1
        st = cap.stats
        if rank == 0:
            torch.save(st.pop('preds'), os.path.join(a.out, 'parts', f'preds_p{p}.pt'))
            allstats[str(p)] = dict(st, fwd_s=t_fwd, fwd_save_s=t_all)
            json.dump(allstats, open(stats_path, 'w'), indent=1)
        else:
            st.pop('preds')
        log(f'prompt {p}: fwd {t_fwd:.1f}s (+save {t_all - t_fwd:.1f}s) top1 {st["top1_acc"]:.4f} nll {st["mean_nll"]:.4f}'
            + (f' peak_mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' if a.device == 'cuda' else ''))
    del model
    if a.device == 'cuda':
        torch.cuda.empty_cache()
    if a.no_merge:
        dist.destroy_process_group(); return

    # merge: rank r merges layers l % world == r
    dist.barrier()
    t2 = time.time()
    for l in range(rank, n_layers, world):
        parts = [torch.load(os.path.join(a.out, 'parts', f'L{l:02d}_p{p}.pt')) for p in range(n)]
        merged = {k: torch.cat([d[k] for d in parts]) for k in parts[0]}
        for k, v in merged.items():
            assert v.size(0) == n * a.seq, (l, k, v.shape)
        torch.save(merged, os.path.join(a.out, f'L{l:02d}.pt.tmp'))
        os.rename(os.path.join(a.out, f'L{l:02d}.pt.tmp'), os.path.join(a.out, f'L{l:02d}.pt'))
        del parts, merged
        for p in range(n):   # free disk as we go (VM disk is 512 GB)
            os.remove(os.path.join(a.out, 'parts', f'L{l:02d}_p{p}.pt'))
    dist.barrier()
    if rank == 0:
        torch.save(tokens.reshape(-1).to(torch.int32), os.path.join(a.out, 'token_ids.pt'))
        preds = torch.stack([torch.load(os.path.join(a.out, 'parts', f'preds_p{p}.pt')) for p in range(n)])
        torch.save(preds, os.path.join(a.out, 'preds_top1.pt'))
        allstats = json.load(open(stats_path))
        meta = dict(seq_len=a.seq, n_seqs=n, tokens=n * a.seq,
                    source='DeepSeek reference inference (deepseek-ai/DeepSeek-V4-Pro inference/model.py, MP%d, fp4 experts), '
                           'prefill bsz 1 per prompt, start_pos 0; prompts: see prompts.json' % world,
                    compress_ratios=list(args.compress_ratios[:n_layers]), n_hash_layers=args.n_hash_layers,
                    n_layers=n_layers, dim=args.dim, n_routed_experts=args.n_routed_experts, topk=args.n_activated_experts,
                    index_topk=args.index_topk,
                    fields=dict(attn_in='(T,dim) bf16 input x of Attention.forward (after hc_pre + attn_norm)',
                                moe_in='(T,dim) bf16 input x of MoE.forward (after hc_pre + ffn_norm)',
                                topk_idx='(T,6) int32 Gate indices (tid2eid[token] for hash layers)',
                                topk_w='(T,6) float32 Gate weights (normalised, * route_scale)',
                                idx_topk='(T,1024) int32 ratio-4 layers only: Indexer topk over compressed positions '
                                         'of the prompt (no window part, no offset), descending score order, -1 invalid'),
                    head_stats={k: allstats[k] for k in sorted(allstats, key=int)},
                    top1_acc_mean=sum(allstats[str(p)]['top1_acc'] for p in range(n)) / n,
                    load_s=t_load, merge_s=time.time() - t2)
        json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
        log('merge done', f'{time.time() - t2:.0f}s')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
