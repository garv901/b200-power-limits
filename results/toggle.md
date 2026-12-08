# Bit patterns, memory power and the "1s overheat PCIe" claim (set toggle, 2026-12-08)

## The claim

A quote-tweet on the power-capping thread said: *an NVIDIA engineer wrote in 2018 that they could not use
state-of-the-art compression because sending more 1s than 0s overheated PCIe components, so they monitored
component temperature and "sabotaged" the compression engine to lower the entropy of CPU-GPU data.*

The closest source we found is **"A Case for Toggle-Aware Compression for GPU Systems"** (Pekhimenko, Bolotin,
Vijaykumar, Mutlu, Mowry, Keckler; CMU + NVIDIA + UT Austin; HPCA 2016; the CAL 2015 letter came first). It says:

- Compression raises the per-bit entropy of data, so **bit toggles** (0->1 and 1->0 between consecutive
  transfers on a wire) rise by up to 2.2x, and the dynamic energy of on-chip and DRAM buses rises with them.
- The cost is **energy, not heat**. The paper never discusses temperature.
- The fix, "Energy Control", decides per cache line whether to send it compressed or not, using an
  energy x delay model. It does not use temperature monitoring.
- **PCIe and SATA are excluded explicitly:** "Data is typically scrambled using encodings like the 8b/10b
  encoding ... they obscure any difference in bit transitions with compressed or uncompressed data. As a result,
  we do not expect further compression or toggle-rate reduction techniques to apply well to interfaces like SATA
  and PCIe."
- On the 1s-vs-0s point: on GDDR5 the cost goes the other way. GDDR5 is terminated to VDDQ, so **0s** draw
  current, and DBI (data bus inversion) limits the number of 0s.

So the tweet garbles three things: toggles become "1s", energy becomes "overheating", and on-chip/DRAM
interconnect becomes PCIe. The physics underneath is real, so we measured it on B200.

## Setup

`toggle/bitpat.cu`, one B200 (bus 9D, 1000 W cap, no power profile, driver 620.70.06). Jobs 28410 (all ops, 2
passes), 28411 (repeat + compressible memory + 60 s thermal runs) and 28412 (bf16 layouts, 3 passes). Data in
`/scratch/garv901/b200pl/data/toggle_<job>`. Reproduce: `nvcc -O3 -std=c++17 -arch=sm_100a -o toggle/bitpat
toggle/bitpat.cu -lnvidia-ml -lcuda`, then `sbatch ... toggle/job.sh` (and `job2.sh` / `job3.sh`; they call the
binary as bitpat, bitpat2 and bitpat3, which are builds of successive versions of the same source, each adding
patterns or options); analysis `python -I toggle/analyze.py <dir> <kinds>` and `toggle/figs.py`. Each cell runs 5 s and drops the first 1.5 s. Passes run in forward
then reverse order, so linear drift in temperature cancels. Power comes from the NVML energy counter (board) and
from `POWER_AVERAGE` with scope `MEMORY` (the HBM rail; the `INSTANT` field is not served for that scope).

- **Ops:** `read` streams an 8 GiB HBM buffer; `write` streams 8 GiB to HBM from an L2-resident 24 MiB source;
  `copy` copies HBM to HBM; `readl2` reads the 24 MiB source again and again (L2 hits, no HBM); `h2d` and `d2h`
  copy 1 GiB over PCIe Gen5 x16 with pinned host memory.
- **Patterns** (32-bit words): `zero`, `ones`, `c55` (0x55555555); `altK` (all bits flip every K bytes);
  `a55aaK` (0x55.. and 0xAA.. alternate every K bytes); `rP` (random bits, P(bit=1) = P/100). Random data with
  p and 1-p has the **same toggle rate 2p(1-p) but opposite counts of 1s**, so this family separates the two
  costs. `bf16n` is bf16 N(0, 0.02) values, a stand-in for model weights.

## Results

### 1. Toggles cost the power; 1s barely do

![toggle vs ones](fig/toggle/toggle_vs_ones.png)

Fit on the random family, P(p) = a + b*p + c*2p(1-p). Here b is the cost of 1s and c the cost of toggles:

| op (job 28410 / 28411) | board: all-1s minus all-0s | board: random minus zero | HBM rail: 1s | HBM rail: random minus zero |
|---|---|---|---|---|
| HBM copy, 3.0 TB/s (stays under the cap) | +40 / +37 W | +317 / +307 W | +0.6 / +1.0 W | +47 / +48 W |
| HBM read, 6.9 TB/s (hits the cap) | +29 / +50 W | +277 / +265 W | +1.0 / +0.9 W | +55 / +65 W |
| HBM write, 5.1 TB/s (hits the cap) | +28 / +45 W | +268 / +247 W | 0.0 / +0.5 W | +27 / +25 W |
| L2 read, no HBM | +15 W | +135 W | n/a | n/a |

- On the HBM rail, power is symmetric in p (r12 = r88, r06 = r94 within 1 W). **The count of 1s costs nothing
  there; only toggles cost.**
- On the GPU side, 1s cost a little: r88 draws 25-40 W more than r12 at the same toggle rate. All nonzero
  constants (`ones`, `c55`) draw 37-66 W more than `zero`, and `ones` is about equal to `c55`. So this is a
  "zero is cheap" effect, not a per-1 cost. Either way it is about 10x smaller than the toggle cost.
- **Random data on a pure HBM read stream draws 1008 W against 755 W for zeros.** It hits the 1000 W cap: the
  SM clock falls to 1675-1692 MHz and bandwidth drops 1.4 % (6829 vs 6924 GB/s). bf16 weights draw 994-995 W
  (SM clock about 1785 MHz). The thread says throttling "matters less for HBM-bound kernels". That holds for
  bandwidth (HBM has its own clock), but **a weight-streaming kernel runs at the power cap anyway**, so any
  compute in it, and anything co-scheduled with it, runs at a reduced SM clock.
- Energy per bit (board minus idle): HBM read 10.0 pJ/bit for zeros vs 14.7 pJ/bit for random data (+47 %).
  HBM copy: 19.8 vs 32.3 pJ/bit.
- Roughly half of the random-vs-zero read cost is on-chip: L2-only reads show +135 W with no HBM traffic.
  The HBM rail accounts for +47 to +65 W, and the rest is in the PHY, memory controller and fabric.

### 2. The wires toggle at 32-byte granularity

![flip period](fig/toggle/flip_period.png)

All `altK` patterns have 50 % 1s. Flipping every 32 B costs the most on the HBM rail (+38 W on read) and on the
board (+156 W read, +184 W write). Patterns whose 32 B sectors are all identical (`alt4`, `alt16`) are nearly
as cheap as constants on the HBM rail, even though `alt4` flips every bit every 4 bytes. So consecutive 4-byte
words do not share wires. The bits that share a wire are the same bit positions of consecutive **32-byte
sectors**. Toggle-aware layout therefore has to work at sector granularity. Even `alt32` (100 % sector-to-sector
toggles) costs less than random data on the HBM rail. That fits some encoding (DBI-like) on the DRAM interface
that caps worst-case all-bit flips; we have not tested this directly.

### 3. PCIe shows no data dependence

![pcie](fig/toggle/pcie_vs_hbm.png)

Over PCIe Gen5 at 56 GB/s, every pattern is within +-4 W of zero data on the GPU board (noise sd is about 4 W),
for h2d and d2h alike, and bandwidth does not change. This matches the paper: PCIe scrambles data (128b/130b with
a scrambler in Gen3+), so the payload pattern never reaches the wires. Host-side power (CPU memory, root
complex) could not be measured: RAPL is root-only on cayenne. So for PCIe the tweet's claim is false as far as
the GPU can see.

### 4. Heat: HBM runs about 15 C hotter on random data, but power, not heat, limits it

60 s read runs alternating zero / random (4 each, job 28411): HBM temperature reaches 62-65 C for zeros and 79 C
for random data (still rising slowly). The GPU die runs 47-49 vs 54 C. Board power is 760 vs 997 W, with the
SM clock at 1965 vs 1670 MHz. No thermal reason appears in the clock-event reasons. The limiter is the board
power cap.

### 5. Hardware compression: big savings on compressible data, a penalty on incompressible data

Blackwell compressible memory (`cuMemCreate` with `CU_MEM_ALLOCATION_COMP_GENERIC`) holds the same patterns
(job 28411, 2 passes):

| pattern | read GB/s plain -> comp | read board W | read HBM rail W | write GB/s | copy GB/s |
|---|---|---|---|---|---|
| zero | 6928 -> 12864 | 759 -> 629 | 255 -> 67 | 5085 -> 6549 | 3043 -> 6215 |
| alt4k | 6928 -> 15992 | 842 -> 722 | 266 -> 24 | 5084 -> 6548 | 3042 -> 6201 |
| c55 | 6927 -> 9785 | 826 -> 706 | 257 -> 144 | 5085 -> 4551 | 3042 -> 4662 |
| alt32 | 6928 -> 9683 | 915 -> 739 | 293 -> 147 | 5084 -> 4524 | 3042 -> 4704 |
| bf16n | 6878 -> 6855 | 994 -> 1008 | 305 -> 305 | 5060 -> 3767 | 3042 -> 2202 |
| r50 | 6825 -> 6804 | 1011 -> 1051 | 318 -> 316 | 4981 -> 3771 | 3040 -> 2206 |

- For compressible data, reads move fewer HBM bytes, so the HBM rail drops 2-10x and per-logical-byte energy
  drops by about half (alt32 read: 12.8 -> 6.9 pJ/bit).
- For incompressible data (random bytes and **bf16 weights**), compressible memory gives no read benefit and
  costs bandwidth on writes (-24 %) and copies (-27 %). bf16 N(0, 0.02) weights do not compress with the
  generic compressor.
- c55 and alt32 compress well on reads but write slower than plain memory (4.5 vs 5.1 TB/s). Writes of
  patterns that compress only partly pay a cost.
- The paper's claim that compression raises toggles per transferred bit cannot be checked here without
  physical DRAM byte counts (ncu `dram__bytes`); that is a follow-up.

### 6. bf16 weights: byte-plane layout does not help (job 28412, 3 passes)

The idea was to store the same bf16 N(0, 0.02) values as byte planes (high bytes, which carry the sign and
exponent, apart from low bytes, which carry the mantissa), per 4 KiB (`bf16bp`) or per 32 B (`bf16bp32`). That
might lower toggles without changing the information.

| layout | sector toggle rate | read board W | read HBM rail W | write board W | copy board W |
|---|---|---|---|---|---|
| bf16 interleaved (`bf16n`) | 0.361 | 996 | 305 | 1023 | 934 |
| byte planes per 4 KiB | 0.363 | 996 | 307 | 1008 | 957 |
| byte planes per 32 B | 0.361 | 1006 | 311 | 1019 | 941 |
| random (r50) | 0.500 | 996 | 318 | 985 | 1000 |

The toggle rate does not change, so power does not either. Interleaved bf16 already keeps each byte lane on a
high byte or a low byte, and the sector-to-sector toggle rate depends only on the statistics of each lane. A
layout lever would have to change the statistics: for example, order values so that neighbouring sectors hold
similar exponents and signs, or drop low-mantissa entropy (quantize). bf16 weights behave like random data with
p = 0.25 (toggle rate 0.36). They hit the cap on reads and writes. The generic compressor cannot compress them
(see 5).

## What this means for the thread

- The tweet's mechanism is wrong (1s, PCIe, heat), but the effect it gestures at is real and large on B200:
  **data entropy sets HBM-path power**. Random or bf16-weight data costs about +250 W over zeros on a pure HBM
  stream and puts a memory-bound kernel at the 1000 W cap.
- Cost follows **toggles between consecutive 32 B sectors**, not the number of 1s.
- This extends the blog's "random data costs more power" result from the MMA datapath to the memory path. In
  the MMA case, power tracked value entropy, not neighbour toggles (data-fill job 25981). Here the HBM path
  follows sector-to-sector toggles.

## Caveats

- One board (9D), because the second GPU in each allocation was the broken bus-43 card. Jobs 28410, 28411 and
  28412 agree within about 5-15 W on every repeated cell. Other boards differ in absolute power (the blog saw
  about 5 % spread), so repeat on 2-3 boards before quoting numbers in public.
- The read and write cells near p = 0.5 are clipped by the power cap; copy stays under it and gives the clean fit.
- In the L2-read r50 cell (job 28410), HBM rail power rose and bandwidth fell (5247 GB/s). Part of the source
  probably fell out of L2 in that cell, so treat it as an outlier.
- The HBM rail value is NVML's 1 s average, so the 3.5 s windows hold about 3 independent readings.
