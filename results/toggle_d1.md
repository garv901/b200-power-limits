# D1: where is the DBI-like cost? (job 28428, boards 1B / 52 / 61, 2026-12-08)

E2 found that GPU-side power (board minus HBM rail) peaks when 4 bits per byte flip and falls after, like data bus
inversion (DBI-AC: a byte is sent inverted when more than 4 of its bits would change, so wires toggle min(k, 9-k)
times). D1 repeats the flip-k sweep (fkK minus the constant ckK, K = 1..8, 2 passes) on paths that skip parts of the
chip. Code: `toggle/bitpat.cu` (ops `pf`, `smem`, `dsmem` new), `toggle/d1_job.sh`, `toggle/d1_analyze.py`.
Full tables: `results/toggle_d1_tables.md`.

![paths](fig/toggle_d1/d1_paths.png)

| path | what it covers | GPU side: W per DBI wire flip | rmse DBI fit / line in k | verdict |
|---|---|---|---|---|
| read (HBM -> SM) | all stages | 25.0 | 7.2 / 28.8 | DBI-like (range 104 W) |
| pf (HBM -> L2 only, SMs idle) | HBM link, memory controller, L2 fill | 10.7 | 3.4 / 12.4 | **DBI-like** (range 41 W) |
| readl2 (L2 -> SM, no HBM) | L2 read, crossbar to the SMs | 8.5 | 3.7 / 10.2 | **DBI-like** (range 33 W) |
| dsmem (partner SM's shared memory) | SM-to-SM network | 1.7 | 1.7 / 2.5 | small, rises with k (range 14 W) |
| smem (own shared memory) | inside the SM | -1.8 | 4.6 / 5.1 | flat |
| p2pr (NVLink read) | NVLink, both ends | 5.4 (peer 4.4) | 4.2 / 7.4 | weak peak at k = 4, noisy |
| h2d (PCIe) | PCIe | -1.0 | 1.9 / 2.2 | flat (scrambled link) |

The HBM rail is linear in k on every path that reaches HBM (4.2-4.3 W per bit), with no DBI term.

- **The DBI-like cost is in two places, not one:** the memory side (HBM link, memory controller, L2 fill: pf) and
  the L2-to-SM crossbar (readl2). Their sum (10.7 + 8.5 = 19 W, or about 21 W with readl2 scaled from 5.7 to
  6.9 TB/s) is most of the read path's 25 W. So the on-chip L2-to-SM path behaves as if it codes bytes like DBI
  too, or has a cost with the same shape.
- **The HBM chips are not DBI-coded on the inside**, as in E2: their rail follows every changed bit.
- **Inside the SM the cost is about 1s, not toggles.** For smem, flipping and constant patterns cost the same.
  Constant data costs more with more 1 bits per byte: ck1..ck8 = +6, 13, 19, 32, 32, 37, 49, 48 W over zero
  (dsmem +5..+17 W). This is the "1s cost" the base study saw on the GPU side (+30-50 W). It is the only place
  where the tweet's "count of 1s" effect shows. Caveat: the smem test reads with a 32 B shift on odd steps; a
  layout that toggles the bank side was not possible with 32 B sector patterns, so bank-side toggles are not tested.
- NVLink peaks weakly at k = 4 (GPU 0 side and peer), but the range is small (27 W) and noisy. PCIe is flat.
- Two samples were NVML glitches of a second kind and were dropped (readl2 and h2d ck1, pass 1): energy-counter
  power 110-180 W above the mean of the 10 ms samples, with the sampler stalled (n = 140 and 47 of ~290). Rule in
  `d1_analyze.py`: drop if board > 1100 W, or energy and sample means differ by > 60 W, or by > 25 W with n < 230.
