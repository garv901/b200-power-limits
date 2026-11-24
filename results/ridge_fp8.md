# Ridge point for fp8: the power cap with the current ridge kernel (kernel/ridge/ridge.cu, dtype=fp8)

Status: done. The predictions below were written BEFORE any fp8 run. They are reference only. They do not steer the analysis.
Jobs (all on `-p priority`, boards listed per job):
- 25136 (2 GPUs, boards D1, DF, 7 min): A/B of the bf16 kernel (old binary vs rebuilt binary, set ridge_smoke) + fp8 smoke (set ridge_fp8_smoke).
- 25137 (2 GPUs, boards D1, DF, 3 min): fp8 roofline, zero data, n = 96 and 148 (set ridge_fp8_roof).
- 25138 (3 GPUs, boards 52, 61, 9D, 5 min): main run (set ridge_fp8), 2 rounds. No hang in any job.
Board sets differ: the roofline set ran on D1 and DF, the main set on 52, 61 and 9D. The n = 96 anchors come from D1 and DF only.

## Question

How much rate does the power cap cost at the ridge point of an fp8 (e4m3) tensor kernel on a B200? Use the same kernel
(arm opt), the same method and the same data convention as the bf16 study (`results/ridge.md`). Old fp8 ridge numbers came
from a purged kernel. They are not used.

## Predictions (written before the runs; reference only)

All are inferences from the bf16 results and the spec. None is tested.
1. BW (zero data, I = 0) is 7.3-7.4 TB/s. The TMA stream is the same as in bf16.
2. The fp8 tensor peak P is about 2 x the bf16 value: 4.4-4.5 PFLOP/s on 148 SMs. The ridge is then at I = 590-620.
3. With zero data on 96 SMs, opt reaches about 100 % of the fp8 roofline at I >= 640. At I = 128-256 (1-2 MMAs per tile) it is
   below 100 %, as bf16 at I = 128-192 (k = 2-3 MMAs per tile).
4. With urand data on 148 SMs the cap is active, the power is about 1000 W, and the share of the roofline is lowest near the
   ridge (50-65 %).
5. At and above the ridge the rate is the tensor peak at the measured clock (about 100 %), so the loss is the clock cut.

## Kernel change: fp8 path in ridge.cu

Files: `kernel/ridge/ridge.cu` (it uses `make_idesc_fp8` and `umma_fp8_ss_w` of the shared `kernel/ptx.cuh`). Config key `dtype=bf16|fp8` (default bf16).
- Choice: the tile is the same in **bytes**. A tile is 128 rows x 128 B (16 KB), the resident B tile is 256 rows x 128 B, the ring has 12 slots. The MMA is
  `tcgen05.mma.cta_group::1.kind::f8f6f4`, M128 N256, K = 32 elements = 32 bytes (bf16: K16 = 32 bytes), e4m3 inputs, fp32 accumulate.
- Why: the TMA stream, the smem layout, the descriptors (K advance 32 B) and the issue loop stay the same. One MMA still takes 128 tensor cycles at the
  peak rate. So the loop has the same shape as the bf16 loop at the same number of MMAs per tile. The TMA tensor map is unchanged (it copies bytes).
- I counts tensor FLOP per HBM byte. One fp8 MMA is 2 x 128 x 256 x 32 FLOP = 128 FLOP per tile byte, so k = I / 128 MMAs per tile (bf16: I / 64).
  In this file k is the number of MMAs per tile and n is the number of SMs.
  The opt arm needs I % 128 = 0. fp8 supports arms naive and opt only.
- Data (checked: no NaN; e4m3 has no Inf, NaN = 0x7F / 0xFF). `urand`: per byte a random sign, exponent field 6, 3 random mantissa bits (|v| in [0.5, 1), the
  twin of the bf16 urand). `urandx` (fp8 only, extra): full random bytes, NaN codes mapped to 0x7E / 0xFE. `zero`: all zero bytes.
- The numerical result is not read (as in bf16). The fp32 accumulators are not checked. The fp8 MMA rate itself is checked: pure MMA gives 100.0 % of
  16384 FLOP/cycle/SM at the probe clock (table below).

### A/B and SASS (bf16 must not change)

- The old binary is the bf16-only `kernel/ridge/ridge.cu` of PR #1 (`ridge-point`), built with the same Makefile target.
- SASS: normalized per-function diff (addresses and branch targets in the same form, `cuobjdump -sass`) of all 58 bf16 `ridge_kernel` instances, old vs new:
  **0 differences** (MMA loop and producer loop included). The old source rebuilt also matches the old binary. Only `fill_kernel` changed (new argument).
  After the rebase onto main (shared `kernel/ptx.cuh`, `kernel/ridge/host.cuh`): all 66 kernels of the binary have the same SASS as the binary of the fp8
  jobs (25136-25138), and its 52 bf16 `ridge_kernel` instances have the same SASS as the binary of the bf16 jobs (25044-25049). The fp8 build adds 13 fp8 instances.
  The fp8 opt loop differs from the bf16 opt loop only in the MMA opcode (UTCQMMA vs UTCHMMA), the idesc constant (0x8400010 vs 0x8400490) and the branch
  offsets (the fp8 fill code is longer). The loop structure is the same.
- A/B on the GPU (job 25136, boards D1, DF, set ridge_smoke, old vs new binary, same boards, 2 rounds): rate new / old - 1, median over all rows:
  opt -0.05 % (18 rows), naive -0.04 % (22 rows). Round-to-round spread inside one binary is 0.0-0.9 %. The only rows beyond that are the capped zero-data rows at
  I = 320 (-1.4 to -1.6 % on one board; the clock of those rows differs by 1 %, and their round spread is up to 1.1 %). All uncapped rows are within 0.2 %.
  Output: `LM_DATA=<dir> python3 ridge.py ab` (rows of the new binary in `<dir>`, rows of the reference binary in `<dir>/ab_ref/`). Result: no change for bf16 beyond noise.

## fp8 roofline and the no-cap check (zero data, set ridge_fp8_roof, boards D1, DF; smoke 25136)

| n | BW, TB/s | P, TFLOP/s | ridge P / BW | clock at I = inf, MHz | P / (n x 16384 x f) |
|---|---|---|---|---|---|
| 148 | 7.358 / 7.359 | 4463 / 4481 | 606 / 609 | 1840 / 1847 | 100.0 / 100.1 % |
| 96 | 7.012 / 7.020 | 2892 / 2902 | 412 / 413 | 1839 / 1844 | 100.0 / 100.1 % |

(Per board, D1 / DF.) The main set gives BW 7.36 TB/s and P 4481 [4463, 4489] TFLOP/s on boards 52, 61, 9D, so the ridge is I = 609. P is 2.0 x the bf16 value (2241).
P at 148 SMs is not capped (share4 = 0, 1840-1847 MHz). P at 96 SMs equals 96/148 of P at 148 SMs (within 0.2 %).
The BW at 96 SMs is 4.7 % below the BW at 148 SMs (TMA-only stream).

Opt with zero data on 96 SMs (no cap, share4 = 0, 1839-1851 MHz), share of min(I BW96, P96):

| I (k) | 128 (1) | 256 (2) | 384 (3) | 512 (4) | 640 (5) | 768 (6) | 1024 (8) | 1536 (12) |
|---|---|---|---|---|---|---|---|---|
| % of roofline | 93.9 | 93.5 | 93.5 | 100.2 | 100.2 | 100.2 | 100.2 | 100.0 |

The 96-SM ridge is at I = 413. **Opt reaches the fp8 roofline (100.0-100.2 %) at and above the ridge (I >= 512).** Below the ridge (I = 128-384, k = 1-3)
opt loses 6.1-6.5 % by itself with no cap. This matches bf16 at k = 2-3 (93.8-94.4 % at I = 128-192, `results/ridge.md`). So below the ridge a share
below 100 % includes this loop loss. The study uses opt near and above the ridge, where it has no loop loss; below-ridge numbers are marked where they appear.
Zero data on 148 SMs is capped near the ridge (share4 = 1 at I = 512-768, 1620-1793 MHz; 90.7 % of the roofline at I = 640), so it is not a no-cap control there.

## Main table: opt, n = 148, urand (set ridge_fp8, job 25138, boards 52, 61, 9D, 2 rounds)

R = min(I BW, P), BW = 7.36 TB/s, P = 4481 TFLOP/s (zero data, same boards). Median over boards. Full output with ranges: `LM_DATA=<dir> python3 ridge.py fp8` (from `analysis/`).

| I | 128 | 256 | 384 | 512 | 640 | 768 | 1024 | 1280 | 1536 | 2048 | 3072 | 4096 | inf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TFLOP/s | 928 | 1588 | 2042 | 2374 | 2544 | 2707 | 2902 | 3025 | 3102 | 3213 | 3326 | 3372 | 3621 |
| share of R, % | 98.5 | 84.3 | 72.3 | 63.0 | **56.8** | 60.3 | 64.7 | 67.4 | 69.3 | 71.7 | 74.2 | 75.3 | 81.1 |
| share of roofline at row clock, % | 98.5 | 84.3 | 83.9 | 99.8 | 99.4 | 99.9 | 99.9 | 99.9 | 99.9 | 100.0 | 100.0 | 100.0 | 100.1 |
| SM clock, MHz | 1370 | 1158 | 1004 | 982 | 1056 | 1116 | 1202 | 1249 | 1299 | 1333 | 1363 | 1391 | 1492 |
| power, W (`P_W`) | 983 | 1005 | 981 | 982 | 986 | 983 | 1010 | 986 | 1005 | 1007 | 1009 | 984 | 1003 |
| 1 s NVML power, W (`w_max_nvml`) | 997 | 997 | 996 | 997 | 996 | 998 | 998 | 997 | 997 | 998 | 997 | 996 | 994 |
| cap loss vs zero, % | 1.4 | 15.6 | 27.6 | 36.4 | 36.8 | 37.3 | 35.3 | 32.6 | 30.7 | 28.3 | 25.8 | 24.7 | 18.9 |

share4 = 1.0 (cap active) in all urand rows with I > 0. I = 0 (TMA only), urand: 7.36 TB/s (100.0 % of BW) at 1964 MHz, 969 W (`P_W`; 1 s NVML 981 W), share4 = 0.

**Power.** The two power rows are defined in `results/ridge.md` ("What the columns measure"). As in bf16, `P_W` has two modes. Of the 160 capped rows
(share4 >= 0.99) of job 25138, 119 are 0-3 % below the 1 s NVML average (median `P_W` 983 W) and 41 are 3-4 % above it (median 1035 W). The 1 s NVML
average of the capped rows is 989-1007 W (5-95 %: 994-1002 W). So the 1003-1010 W values of `P_W` in the table do not show that the board drew more than
the 1000 W limit, and `P_W` differences of up to about 5 % between columns are not real. Use the 1 s NVML row to compare power.
Zero data on 148 SMs: 99.9 % of R at I = 128-384, 99.1 % at 512, 90.7 % at 640, 97.3 % at 768, 100 % at I >= 1024 (share4 = 1 at I = 384-768).
Extra data `urandx` (full random bytes): share of R 73.2, 55.4, 50.5, 53.4, 57.4 % at I = 256, 512, 640, 768, 1024 and 75.6 % at inf; clock 861 MHz at I = 512,
936 at 640; share of the roofline at the row clock 99.6-100 % at I >= 512. 1 s NVML power 995-1000 W. The data choice moves the clock and the share (min 50.5 % vs 56.8 %).

Figures: `results/fig/ridge/ridge_fp8_roofline.png`, `ridge_fp8_share.png`, `ridge_fp8_clock_power.png` (script `analysis/ridge_fp8_figs.py`).
The power panel of `ridge_fp8_clock_power.png` shows `P_W`, so its points and ranges above 1000 W are the high mode, not power above the limit.

## Outcome

1. **Lowest share of the roofline: 56.8 % at I = 640** (urand, 148 SMs), just above the fp8 ridge (609). With `urandx` it is 50.5 % at I = 640 (extra data type).
   The bf16 minimum was 58.3 % at I = 320 (ridge 304). For fp8 the minimum is next to the ridge too.
2. **At and above the ridge, the loss is all SM-clock cut.** For I >= 512 the rate is 99.4-100.1 % of the roofline at the measured clock. The clock is lowest at
   I = 512 (982 MHz, 53 % of 1847 MHz) and rises to 1492 MHz at I = inf. The 1 s NVML power stays at 994-998 W at all I > 0: the cap is active in every urand row.
3. **Below the ridge the clock cut is not the full loss.** At I = 256 and 384 the rate is 84.3 % and 83.9 % of the roofline at the row clock. At the same number
   of MMAs per tile bf16 gave 84.8 % and 84.0 % (I = 128 and 192). Opt with zero data on 96 SMs loses 6.5 % there with no cap, so the loop explains part of it.
   The rest (about 10 points) has no measured source. This is the same open question as in bf16.
4. **Zero data on 148 SMs is not a no-cap control near the ridge** (capped at I = 384-768). The 96-SM zero-data rows are the no-cap check, and opt reaches 100 % there at I >= 512.
5. n = 96 with urand (boards 52, 61, 9D): share of the roofline at the row clock 99.0-100 % at I = 512-768 (85.5 % at I = 384, below the 96-SM ridge). The cap is active (share4 = 1).
6. Prediction check (the predictions were reference only): BW 7.36 (predicted 7.3-7.4: matches); P 4481 (predicted 4.4-4.5 PFLOP/s: matches), ridge 609 (590-620: matches);
   opt at 100 % on 96 SMs at I >= 640 (it holds from 512); the minimum share 56.8 % (predicted 50-65 %: inside); loss = clock cut at and above the ridge (matches).

Inferences (not tested): the share of an fp8 kernel with other data patterns (real activations) follows the data toggling (urand vs urandx differ by 6 points at the minimum);
the 10-point gap at I = 256-384 has the same source as the bf16 gap below the ridge, because the two curves match at equal MMAs per tile.

## Open issues

- The roofline set (D1, DF) and the main set (52, 61, 9D) ran on different boards. P differs by 0.4 % between boards. The n = 96 anchors are pooled from D1 and DF.
- The accumulators are not read, so fp8 numerical correctness of the MMA is not checked (only its rate and the descriptor validity: no fault, rate = 16384 FLOP/cycle/SM).
- Files: `kernel/ridge/ridge.cu`, `harness/configs.py` (sets ridge_fp8_smoke, ridge_fp8_roof, ridge_fp8),
  `analysis/ridge.py` (ab, fp8smoke, fp8roof, fp8), `analysis/ridge_fp8_figs.py`.
