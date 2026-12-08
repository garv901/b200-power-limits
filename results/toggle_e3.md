# E3: what the Blackwell compressor compresses, and what it saves (job 28421, board 52, 2026-12-08)

Plain (`cudaMalloc`) vs compressible (`cuMemCreate` with `CU_MEM_ALLOCATION_COMP_GENERIC`, `COMP=1`) 8 GiB buffers.
New patterns: `zlNN` = NN % of 128 B lines all zero, the rest random (lines picked at random); `lbN` = every byte
random in its low N bits only. DRAM bytes from Nsight Compute (`dram__bytes_read.sum` / `dram__bytes_write.sum`, one
launch per cell with `ONESHOT=1`), divided by the logical 8 GiB. No compression counters were exposed
(`--query-metrics` lists none). Full table: `results/toggle_e2368_tables.md`.

| op | pattern | plain TB/s | comp TB/s | DRAM bytes / logical | comp HBM W (plain) | comp board W (plain) |
|---|---|---|---|---|---|---|
| read | zero | 6.92 | **15.90** | 0.008 | 23 (252) | 639 (755) |
| read | zl25 / zl50 / zl75 / zl90 | 6.9 | 7.99 / 9.33 / 11.32 / 13.51 | 0.758 / 0.508 / 0.258 / 0.108 | 289 / 245 / 172 / 108 | 991 / 997 / 894 / 782 |
| read | lb1 / lb2 | 6.92 | 9.29 / 9.29 | 0.508 / 0.508 | 231 / 239 | 893 / 957 |
| read | lb4 / lb6 | 6.9 | 6.90 / 6.87 | 1.008 | 289 / 305 | 958 / 995 |
| read | c55 / alt32 | 6.92 | 9.80 / 9.69 | 0.258 | 143 / 146 | 710 / 748 |
| read | bf16n / r50 | 6.9 | 6.87 / 6.82 | 1.008 | 299 / 313 | 995 / 995 |
| write | zero | 5.17 | 6.55 | 0.001 | 17 (172) | 569 (756) |
| write | zl50 / zl90 | 5.17 | 6.33 / 6.55 | 0.502 / 0.102 | 148 / 54 | 989 / 688 |
| write | lb1 / lb2 | 5.17 | 5.12 / 5.11 | 0.50 | 160 / 164 | 785 / 845 |
| write | lb4, lb6, bf16n, r50 | 5.06-5.17 | **3.94** | 0.99 | 199-208 | 850-973 |

**What it compresses:**
- **Ratios are fixed steps, not entropy-adaptive.** All-zero lines go to about nothing (0.8 % of the bytes
  remain, likely metadata). Lines of a repeated constant or constant 32 B sectors (c55, alt32) go 4:1. Bytes that
  use only their low 1-2 bits go 2:1, even lb1, which has 1 bit of entropy per byte and could pack 8:1. Bytes with
  4 or more random bits per byte, bf16 and random do not compress.
- **The decision is per 128 B line or finer.** With randomly placed zero lines, DRAM bytes = 1 - (zero fraction) +
  0.008 exactly, for 25 to 90 %. A coarser unit would almost never be all-zero at these mixes.
- **Incompressible data pays 0.8 % extra DRAM reads and loses 24 % of write bandwidth** (3.94 vs 5.1-5.2 TB/s; zl25
  4.32). Reads of incompressible data run at plain speed.

**What it saves:**
- **The HBM rail follows physical bytes.** A line through the comp read cells (zl25-zl90, r50) gives 4.75 pJ per
  physical bit read (writes 6.1), with a 58 W intercept. That is close to the plain-memory cost per bit, so
  compression saves HBM energy in proportion to the bytes it removes, and for nothing else.
- **The board does not save the same way.** A faster logical rate moves the work on chip. zl25 and zl50 run at
  the 1000 W cap even with compression (991-997 W), because they read 8-9.3 TB/s logical. 4:1 and 2:1 lines
  decode at about 9.3-9.8 TB/s logical; zero lines are much faster (15.9 TB/s).
- **Relation to the base study:** compression is a much bigger lever than data toggles for data that it can
  compress (zero read: HBM rail 252 to 23 W), but real bf16 weights and fp8 data (E7: toggle rates 0.36-0.43, close
  to random) are not compressible by it. The only cell where the toggle story and compression meet is c55 vs alt32:
  plain c55 is 97 W cheaper than alt32 on the board; after 4:1 compression the gap shrinks to 38 W (710 vs 748 W).
- One sample (comp read c55, pass 0: board 1262 W, HBM rail 17 W) is an NVML glitch and was dropped.
