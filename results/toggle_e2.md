# E2: is there data bus inversion (DBI) on the HBM link? (job 28421, board 1B, 2026-12-08)

Patterns (`toggle/bitpat.cu`): `fkK` flips the low K bits of every byte at each 32 B sector boundary (sectors
alternate between 0x00 and a K-bit mask); `ckK` holds the same mask constant (same bits, no toggles). `lnN` flips
all 8 bits in only the first N bytes of each sector; `ln8s`/`ln16s` flip 8 or 16 bytes spread out (every 4th or
every 2nd byte). Read and write at full HBM rate, 3 passes. Full tables: `results/toggle_e2368_tables.md`.
Figures: `results/fig/toggle_e2368/e2_flip_k.png`, `e2_lanes.png`. Analysis: `python -I toggle/e2368_analyze.py
28421 results/fig/toggle_e2368`.

![flip k](fig/toggle_e2368/e2_flip_k.png)

## Result: the GPU side behaves as if the link uses DBI; the HBM rail does not

DBI (the paper's mechanism) sends a byte inverted when more than half of its bits would flip, plus one flag
wire. With DBI, the wires toggle min(k, 9-k) times per byte (k bits, or 8-k bits plus the flag), so the cost peaks
at k = 4-5 and falls after. Without DBI it rises with k.

| fit (flipping minus constant, W) | a | per bit flipped (k) | per DBI-coded wire flip, min(k, 9-k) | rmse | rmse of a straight line in k |
|---|---|---|---|---|---|
| read, GPU side (board - HBM rail) | 0.9 | 3.6 | **28.5** | 3.9 | 32.1 |
| write, GPU side | 10.4 | 9.1 | **29.2** | 7.2 | 33.4 |
| read, HBM rail | 1.3 | 4.3 | 0.9 | 0.6 | 1.2 |
| write, HBM rail | 3.1 | 2.3 | 0.3 | 0.5 | 0.6 |

- On the GPU side, flipping 4 bits per byte costs the most (read +136 W, write +169 W) and flipping all 8 costs
  less than half of that (read +59 W). The DBI wire count explains it to within 4-7 W; a line in k does not
  (32-33 W error). Flipping all 8 bits per byte on this side costs about the same as flipping 2.
- The HBM rail rises with every bit (read 4.3 W, write 2.3 W per bit per byte) and has no DBI term. If the HBM
  stacks decode DBI at their pins, everything behind the pins (the DRAM's internal data path, which the rail
  mostly measures) sees the real data and its k toggles.
- So most of the data-dependent power (the GPU side, which also holds the bigger share: random minus zero is about
  +250 W board but +60 W rail) is in the GPU-side interface, and that part is DBI-coded.
- This is the paper's subject seen from the outside: random data (k about 4 per byte) is the worst case on the
  DBI-coded wires, and patterns that flip most bits (k = 7-8) are cheap there.
- Not settled: the DBI-like coding could be on an on-chip bus rather than the HBM PHY. A test that tells them
  apart: the same fk sweep from L2 only (`readl2`), which never reaches the PHY.

## Lanes: the HBM rail counts flipping bytes; the GPU side cares where they are

| op | byte lanes flipping (of 32) | board W vs zero | HBM W vs zero |
|---|---|---|---|
| read | 1 / 4 / 8 / 16 / 32 | +28 / +45 / +73 / +100 / +149 | +7.5 / +11.9 / +18.0 / +28.5 / +36.6 |
| read | 8 spread / 16 spread | +125 / +203 | +14.5 / +20.4 |
| write | 1 / 4 / 8 / 16 / 32 | +21 / +29 / +122 / +86 / +177 | +2.4 / +4.2 / +5.9 / +0.5 / +21.3 |
| write | 8 spread / 16 spread | +112 / +222 | +6.8 / +12.7 |

- Read, HBM rail: rises with lane count but is concave: one flipping byte of 32 already costs 7.5 W, 20 % of all 32.
- Spreading the same number of flipping bytes (every 4th or 2nd byte instead of the first 8 or 16) costs about
  twice as much on the board (+125 vs +73 W, +203 vs +100 W) and a bit less on the HBM rail. Spread bytes put a
  toggle into every 4-byte word, so every 32-bit lane of the on-chip data path toggles (a hypothesis; not tested).
- Write lane data is noisy (ln16 +0.5 W HBM but ln8 +5.9 W); trust only the read rows.
- One sample (write fk7, pass 1: board 1474 W, HBM rail 15 W) is an NVML glitch and was dropped.
