# E6: is NVLink data-dependent, unlike PCIe? (job 28421, boards 1B -> 52, 2026-12-08)

Two ops between GPU 0 and GPU 1 of the job (`toggle/bitpat.cu`): `p2pw` = `cudaMemcpyPeerAsync` of 1 GiB from GPU 0
HBM to GPU 1 HBM; `p2pr` = the `rd` kernel on GPU 0 reading GPU 1 memory. Both run at 780 GB/s for every pattern.
`peer_w` = GPU 1 board power from its energy counter. 2 passes. Full table: `results/toggle_e2368_tables.md`.

| pattern | p2pw: GPU 0 / GPU 1 board W | sum vs zero | p2pr: GPU 0 / GPU 1 board W | sum vs zero |
|---|---|---|---|---|
| zero | 328 / 319 | 0 | 287 / 351 | 0 |
| ones | 343 / 328 | +24 | 293 / 366 | +21 |
| c55 | 333 / 331 | +17 | 294 / 357 | +14 |
| alt32 | 376 / 360 | +88 | 299 / 370 | +31 |
| r12 | 352 / 343 | +47 | 305 / 375 | +42 |
| r88 | 357 / 339 | +49 | 314 / 378 | +54 |
| bf16n | 364 / 350 | +66 | 313 / 382 | +57 |
| r50 | 373 / 356 | +81 | 318 / 390 | +70 |

- **NVLink copies are data-dependent** (random +70 to +81 W over the two boards; PCIe was within ±4 W at 56 GB/s).
  Per byte moved, that is about 100 pJ/B, roughly 3x the board cost of an HBM read of random data (36 pJ/B).
- **Most of it is the HBM traffic at the two ends, not the link.** From the base study, random-minus-zero costs
  36 pJ/B for an HBM read and 45 pJ/B for an HBM write. A p2pw copy does one of each: 63 W at 780 GB/s, against
  81 W measured. That leaves at most about 18 W for the link, the NVLink switch path and the copy engine. In p2pr,
  GPU 0 reads no local HBM (its HBM rail stays at 14 W for every pattern), yet it still pays +31 W for random
  data. That is the NVLink receive side plus GPU 0's on-chip data path.
- The cost of 1s: ones costs 7-10 W more than c55 (same toggles, twice the 1s) over two boards, a small cost like
  the base study's.
- Not explained: alt32 is as expensive as random in p2pw (+88 W) but less than half of it in p2pr (+31 W).
- So the tweet's PCIe claim has no counterpart on NVLink either: data on these links costs what it costs at the
  HBM and on-chip ends.
