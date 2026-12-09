# Can software data inversion keep kernels off the power cap? (2026-12-08)

Question: since data toggles cost up to ~265 W at HBM-read rates and push memory-heavy kernels onto the 1000 W cap,
can we store data in an inverted form so that it toggles less, and get the SM clock back?
Two parts: what codes can do on real data (CPU, `toggle/inv_codes.py`), and what the best possible case buys on the
GPU (job 28428, patterns `r50i` and `bf16i` in `toggle/bitpat.cu`).

## 1. Codes on real data (CPU)

Wire model from E2/D1: the same byte of consecutive 32 B sectors shares wires. Chip toggles = k bits changed per
byte (the HBM rail); GPU wire toggles = min(k, 9-k) (hardware DBI). Codes invert a group when more than half its bits
would change vs the previous stored sector and store one flag bit per group; flag bytes and their toggles count.
First 20000 sectors of 21 Qwen3-8B projection matrices (layers 0, 17, 35), random bytes, and fp8 weights from E4.

| data | code | extra bytes | chip toggles per byte | GPU wire toggles per byte | chip vs none | wire vs none |
|---|---|---|---|---|---|---|
| random | none | 0 | 4.00 | 3.27 | | |
| random | flag per byte | 12.5 % | 3.37 | 3.30 | -16 % | **+1 %** |
| random | flag per 16 / 32 bits | 6.2 / 3.1 % | 3.45 / 3.56 | 3.24 / 3.21 | -14 / -11 % | -1 / -2 % |
| random | flag per 32 B sector | 0.4 % | 3.82 | 3.23 | -5 % | -1 % |
| random | free (no flags, bound) | 0 | 2.91 | 2.91 | -27 % | -11 % |
| Qwen3-8B bf16 | none | 0 | 2.85 | 2.49 | | |
| Qwen3-8B bf16 | flag per byte | 12.5 % | 2.54 | 2.54 | -11 % | **+2 %** |
| Qwen3-8B bf16 | flag per 16 / 32 bits | 6.2 / 3.1 % | 2.95 / 2.93 | 2.66 / 2.58 | +4 / +3 % | +7 / +4 % |
| Qwen3-8B bf16 | free (bound) | 0 | 2.31 | 2.31 | -19 % | -7 % |
| fp8 weights (E4) | flag per byte | 12.5 % | 3.22 | 3.18 | -1 % | **+6 %** |
| fp8 weights (E4) | free (bound) | 0 | 2.81 | 2.81 | -14 % | -6 % |

**Real codes do not cut the GPU wire toggles**, which carry most of the data-dependent power: the hardware's DBI
already does that job, so the flags only add toggles. They cut toggles inside the HBM chips (the smaller part,
4.3 W per bit-per-byte) by 11-16 %, for 12.5 % more bytes. That is a net loss.

## 2. The best possible case, measured (job 28428)

`r50i` / `bf16i`: random and bf16 data after free per-byte inversion (no flags stored; measured sector toggle rate
0.363 vs 0.500 and 0.294 vs 0.361). This is an upper bound no real code reaches.

| path | data | board W saved | share of the data cost (vs zero data) | SM clock |
|---|---|---|---|---|
| HBM read (at the cap) | random | 14.6 | 5.5 % | 1732 -> 1746 MHz |
| HBM read (at the cap) | bf16 | 15.9 | 6.0 % | 1833 -> 1848 MHz |
| HBM -> L2 (prefetch) | random / bf16 | 2.1 / 1.5 | 1.5 / 1.4 % | 1965 |
| L2 -> SM | random / bf16 | 9.4 / -0.2 | 8.8 / -0.3 % | 1965 |
| SM-local, SM-to-SM, NVLink, PCIe | random / bf16 | -0.2 to 7.5 | 0-12 % of small costs | 1965 |

Bandwidth is unchanged in every cell. **Even free inversion gives back about 15 MHz (0.8 %) of SM clock on an
HBM read at the cap**, and 6 % of the data cost. A real code (flags, +12.5 % bytes, decode work) gives back less
than nothing. The CPU model predicted about 19 W for the read path, and the measurement agrees.

## 3. What can mitigate the cap regression (from E1-E8, D1)

Ranked by measured size. "Data cost" = random minus zero data on an HBM read: about 265 W board, 60 W of it in the
HBM chips, the rest on the GPU side (E5: memory side about 80 W, L2-to-SM delivery 100-120 W).

1. **Check whether the cap costs throughput at all.** For memory-bound kernels it does not: bf16/fp8 decode sits on
   the cap with the SM clock at 1800-1866 MHz but tokens/s within 2 % (E4). There the cost is energy (+33 % per
   token vs zero data), not speed. The cap costs throughput for compute-bound kernels and for co-location.
2. **Move fewer physical bytes.** Compression cuts HBM-rail power in step with the bytes it removes (E3: 4.75 pJ
   per physical bit), but only for data it compresses: zero lines, constants, low-entropy bytes. Weights and fp8
   data do not compress. KV-cache padding, masks and sparse activations might.
3. **Quantize.** fp8 moves half the bytes; its toggles per byte are higher (0.41-0.43 vs 0.36), so toggle energy
   per weight is about 59 % of bf16 (E7).
4. **Deliver fewer bytes from L2 to the SMs.** That stage is the largest single share (E5) and also DBI-like (D1).
   More reuse in registers or shared memory per byte delivered (larger tiles, batching) cuts it; L2 hits do not
   (an L2-only re-read still costs +106 W for random data).
5. **Schedule around it.** Under co-location, real weights cost the MMA+GEMV pair 3-5 points of gain vs zero
   weights (E4). Pairing compute with phases that move less data, or splitting SMs (schedule studies), is the
   lever there.
6. **Software inversion: no.** At most 6 % of the data cost even for free, and a net loss with real flags.
