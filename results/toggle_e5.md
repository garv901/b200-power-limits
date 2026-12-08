# E5: where does the random-data power of an HBM read go? (job 28420, 2026-12-08)

Plan: plans/bit_toggle.md. Code `toggle/e5/e5.cu`, job `toggle/e5/job.sh`, analysis `toggle/e5/analyze.py`.
Data in `/scratch/garv901/b200pl/data/e5_28420`. Two boards (61, DF), 3 passes each (forward, reverse, forward),
5 s cells with the first 1.5 s dropped, so each cell has 6 windows. Patterns: zero, alt32, bf16n, r50 (fill code
from toggle/bitpat.cu).

## Paths

| path | what reaches where | DRAM bytes per launch (ncu) |
|---|---|---|
| pf | `cp.async.bulk.prefetch.L2` per 64 KiB chunk; one 16 B load per chunk paces it. Data stops in L2 | 2.40 GB of 8.59 (most prefetches are dropped or still in flight when the kernel ends; the timed "24 TB/s" is not DRAM traffic. Real DRAM rate about 6.8 TB/s) |
| tma | `cp.async.bulk` HBM -> shared memory, 4 x 32 KiB ring, 1 block/SM. No thread reads the data | 8.59 GB |
| ldg | `ld.global.cs` + XOR, 4 x 148 blocks x 1024 threads (as toggle/bitpat read) | 8.59 GB |
| ldgN | the same on N SMs (one 1024-thread block per SM, 4 loads in flight) | 8.59 GB (N = 37, 148 checked) |
| l2 | 24 MiB L2-resident buffer re-read with ldg (no HBM) | n/a |

## Results (mean of 2 boards x 3 passes)

![stage split](fig/toggle_e5/stage_split.png)

| path | GB/s r50 | board W zero | board W r50 | r50 - zero board | r50 - zero HBM rail | SM MHz r50 | at cap? |
|---|---|---|---|---|---|---|---|
| pf (HBM -> L2) | about 6800 (DRAM) | 718 | 863 | **+145** | +65 | 1965 | no |
| tma (HBM -> smem) | 7363 | 730 | 995 | +266 | +71 | 1718 | yes (0x4) |
| ldg (HBM -> regs) | 6814 | 761 | 1000 | +239 | +62 | 1686 | yes |
| ldg148 | 7265 | 781 | 996 | +215 | +69 | 1592 | yes |
| ldg74 | 6263 | 714 | 1000 | +286 | +58 | 1855 | yes |
| ldg37 | 3829 | 539 | 741 | +202 | +35 | 1965 | no |
| l2 (L2 -> regs, no HBM) | 6154 | 383 | 484 | +101 | -8 | 1965 | no |

Pair sd of the board difference is 8-34 W. bf16n and r50 draw the same within the cap. alt32 sits about halfway.

## Split of the random-minus-zero cost at about 7 TB/s

| stage | W | how it is measured |
|---|---|---|
| HBM rail (DRAM devices, as NVML's memory scope reports it) | +60 to +70 | HBM rail delta; the same for every path that reads HBM (about 1.15-1.2 pJ/bit), whatever the destination |
| Off the rail, up to L2 (PHY, memory controller, L2 fill) | about +80 | pf board delta (+145) minus HBM rail (+65); the SMs are idle |
| L2 -> SM delivery (L2 read, crossbar, write into smem/L1) | at least +100 to +120 | tma/ldg minus pf, cap-clipped so a lower bound; the L2-only re-read alone costs +101 W at 6.2 TB/s |
| Registers and ALU (LDG + XOR vs TMA into smem) | about 0 | ldg and tma are equal within the cap and noise; tma is if anything higher |

So of the roughly 250 W (more than 250 W if not capped), about a quarter is the HBM devices, a third is the memory
side up to L2, and the largest share (at least 40 %) is moving the data from L2 to the SMs. Register traffic adds
nothing measurable. The SM load path is not the cost; the on-chip fabric is.

SM count: on 37 SMs (3.8 TB/s, under the cap) random data still costs +202 W, 6.6 pJ/bit, against 2.7 pJ/bit for
pf. Per bit delivered to fewer SMs the data cost is higher, not lower. At 74 and 148 SMs the cells are capped, so
their per-bit numbers (5.7 and 3.7 pJ/bit) are clipped. The cap starts to bind between 37 and 74 SMs for random data.

## Caveats

- tma, ldg and ldg74/148 with r50 and bf16n hit the 1000 W cap (reason 0x4, SM clock 1590-1860 MHz), so their
  deltas are lower bounds. pf, ldg37 and l2 do not hit the cap.
- pf moves only 28 % of the buffer per launch per ncu, at a DRAM rate close to the other paths (the HBM rail also
  matches). Its timed GB/s is meaningless, and its 2.7 pJ/bit uses the ncu-scaled rate.
- ncu ran with unlocked clocks (`--clock-control none`); the `once` timings printed under ncu include replay and
  are not used.
- Two boards (61, DF), different from board 9D in results/toggle.md. ldg agrees with 9D within about 10 W (zero 761
  vs 755-759, r50 1000 vs 1008); l2 zero is 11 W higher (383 vs 372), and 9D's l2 r50 cell was an outlier.
