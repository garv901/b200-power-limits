"""NCCL all-reduce stress over NVLink: the TP harness's all-reduce size (v4pro: 65536 x 7168 bf16 = 0.94 GB),
back to back for --seconds. Prints the bus bandwidth every ~5 s. torchrun --nproc-per-node=N."""
import argparse, os, time
import torch
import torch.distributed as dist


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokens', type=int, default=65536)
    p.add_argument('--hidden', type=int, default=7168)
    p.add_argument('--seconds', type=float, default=30)
    a = p.parse_args()
    lr = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(lr)
    dist.init_process_group('nccl', device_id=torch.device('cuda', lr))
    r, n = dist.get_rank(), dist.get_world_size()
    x = torch.randn(a.tokens, a.hidden, dtype=torch.bfloat16, device='cuda')
    nbytes = x.numel() * 2
    for _ in range(3):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    t0 = t_rep = time.time(); k = k_rep = 0
    while True:
        dist.all_reduce(x); x.mul_(1.0 / n); k += 1
        if k % 20 == 0:
            torch.cuda.synchronize()
            now = time.time()
            if r == 0 and now - t_rep > 5:
                bw = (k - k_rep) * nbytes * 2 * (n - 1) / n / (now - t_rep) / 1e9
                print(f'[{time.strftime("%H:%M:%S")}] allreduce {nbytes / 1e9:.2f} GB x {k - k_rep}: busbw {bw:.0f} GB/s', flush=True)
                t_rep, k_rep = now, k
            stop = torch.tensor([now - t0 > a.seconds], device='cuda', dtype=torch.int)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                break
    assert torch.isfinite(x).all()
    if r == 0:
        print(f'ok {k} all-reduces in {time.time() - t0:.0f} s', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
