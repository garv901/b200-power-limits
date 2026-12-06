# MI300X port (phase 1: single burst, CU count, work after a burst; phase 2: clock domains; phase 3: schedules)

This directory ports the burst experiments of this repository to the AMD Instinct MI300X (gfx942, 304 CUs in 8 XCDs of 38 CUs, 750 W cap, 2100 MHz max shader clock).
The kernel, harness and analysis follow the B200 code. The sections below list what had to change and the MI300X results.
Phase 1 covers the single-burst sets (p1), the CU-count sets (l1), light work after a burst (l3) and GEMV after a burst (gv).
Phase 3 ports the schedule kernel (`schedule.cu`): CU splits with a light co-runner (qk), order after a burst and time chunking (qc).
Phase 2 ports the clock-domain tests (dom2 and cdx): one CU or one XCD of MFMA (dom), and the cross-XCD throttle (cdx). On MI300X the XCD is read from the hardware, so `clock_domains.cu` (which infers the B200 map) has no port; both sets run on `burst.hip`.

## Results

| Result | Set | B200 counterpart |
|---|---|---|
| `results/amd/limits_single_burst.md` | amd_p1 | `results/limits_single_burst.md` |
| `results/amd/thresholds_by_cu_count.md` | amd_l1 | `results/thresholds_by_sm_count.md` |
| `results/amd/light_after_burst.md` | amd_l3 | `results/light_after_burst.md` |
| `results/amd/gemv_after_burst.md` | amd_gv | `results/gemv_after_burst.md` |
| `results/amd/clock_domains.md` | amd_dom | `results/clock_domains.md` |
| `results/amd/cross_xcd_throttle.md` | amd_cdx | `results/cross_domain_throttle.md`, `results/domain_clock_spread.md` |
| `results/amd/schedule_corunner.md` | amd_qk (calibration amd_qs) | `results/schedule_light_corunner.md`, `results/schedule_gemv.md` |
| `results/amd/schedule_order_chunking.md` | amd_qc | `results/schedule_light_corunner.md`, `results/schedule_gemv.md` |

The result files use job 582173 (one GPU) for phase 1, jobs 596089, 596120, 596121 (three GPUs) and 596150-596151 for phase 2, and jobs 589175, 596051-596053, 596084 and 596085 for phase 3 (four GPUs; AMD HPC Fund cluster, partition `mi3001x`). Jobs 582174-582176 ran the phase-1 configs on two more GPUs.

Main differences to B200:

1. **The cap acts at once and lets go at once.** At 304 CUs with random data the clock is ~1210 MHz in the first ms and ~1375 MHz at the end of a 500 ms burst. It does not step down after 40 ms or 400 ms as B200 does.
   The clock is back at ~2080 MHz 1 ms after the burst, so there is no ~100 ms hangover. Light work and GEMV after a burst lose at most 5-8% in the first 10-20 ms.
2. **Strong diminishing returns with CU count.** 152 CUs (half) give 65% of the MFMA speed of 304 CUs with random data (489 against 753 TFLOP/s). The clock falls ~65 MHz per 24 CUs.
3. **Zero data caps too.** With zero data the clock is ~2060 MHz up to ~176 CUs, but from ~200-224 CUs on the PPT counter moves and the clock falls (1790 MHz at 304 CUs).
   Zero data is a no-cap control only at low CU counts.
4. **Placement over XCDs matters.** 152 CUs on 4 XCDs run 17% slower than 152 CUs spread over 8 XCDs, at a lower clock that is not set by the package power. Odd XCDs run 7-85 MHz slower than even XCDs.
   Phase 2 shows why: the XCDs are coupled in pairs (0,1), (2,3), (4,5), (6,7), and filling both XCDs of a pair is slow (XCDs 0-3 are two full pairs); one XCD per pair is as fast as spreading.
5. **HBM streaming alone runs at a low clock** (1.0-1.25 GHz for an 8 GB GEMV or copy), with no cap involved.
6. **Schedules: overlap helps, the cap levers do not.** A CU split with a memory-bound co-runner (copy, HBM / L2 / Infinity Cache GEMV) is 12-24 % faster than the sequence, but zero data gains more, so the gain is overlap, not a higher clock.
   The B200 cap levers give nothing: FMA and pointer-chase co-runners (B200: +6-7 % cap part), order after a burst and time chunking are all within 1 %. A split by whole XCDs is worse than an even split.
7. **Clock domains.** The XCD is the clock domain, and one CU of MFMA changes no clock (B200: one SM slows its domain by ~120 MHz). The cap cut reaches a light XCD only if its pair partner is loaded; whole light pairs keep their clock (B200: chip-wide cut).
   Two limits besides the package cap: one on the loaded XCD pairs (up to -520 MHz with no PPT), and a chip-wide socket thermal limit that odd XCDs set off on hot GPUs.

## Files

| Path | Contents |
|---|---|
| `kernel/burst.hip` | The burst kernel (port of `kernel/burst.cu`). Waves 0-3 issue MFMA, wave 4 is the ruler (FMA chain, logs the clock), waves 5-11 do light work. |
| `kernel/schedule.hip` | The schedule kernel (port of `kernel/schedule.cu`): phases with per-CU quotas or shared pools, two CU groups (`nh=` evenly over the XCDs, or `hx=` whole XCDs), light kinds C, F, P and the GEMVs Y (HBM), Z (L2), X (Infinity Cache). |
| `kernel/common_amd.h` | Host code (port of `kernel/common.cuh`): `gpu_metrics` sampler, device setup, CU identity, config parser. |
| `harness/configs_amd.py` | The config sets `amd_smoke`, `amd_p1`, `amd_l1`, `amd_l3`, `amd_gv` (phase 1), `amd_dom`, `amd_cdx` (phase 2) and `amd_qs`, `amd_qk`, `amd_qc` (phase 3). The seeds (2000-2210) give the configs of the jobs above. |
| `harness/job.sh`, `harness/run.sh` | Slurm entry (one runner per GPU of the node) and per-GPU runner. `RANK_OFFSET` shifts the config rank, so single-GPU jobs can run ranks 1-3. |
| `analysis/smoke_amd.py` | Checks of the smoke set: placement, reset, MFMA speed, probe overhead, each light kind, `clock64` against the ruler. |
| `analysis/amd_results.py` | Tables of the four phase-1 result files (`p1`, `l1`, `l3`, `gv`). Uses `analysis/lmdata.py`. |
| `analysis/clockdom_amd.py` | Tables of the two clock-domain result files (`dom`, `cdx`). |
| `analysis/schedule_smoke_amd.py`, `analysis/schedule_amd.py` | Calibration check of `amd_qs`, and the tables of the two schedule result files (`qk`, `qc`). |

`analysis/lmdata.py` has two small changes for AMD rows: the GPU key is `gpu_id` (host:uuid) when present, and the FLOP per batch is `fl_b` from the row. B200 rows load as before.

## Build and run

On the AMD HPC Fund cluster (ROCm 7.2.0, from the repository root):

```
make amd && make amd-cfg
mkdir -p logs
sbatch -p mi3001x -N 1 -n 16 -t 00:30:00 -o logs/%j.out amd/harness/job.sh amd_smoke
sbatch -p mi3001x -N 1 -n 16 -t 01:00:00 -o logs/%j.out amd/harness/job.sh amd_p1 amd_l1 amd_l3 amd_gv
sbatch -p mi3001x -N 1 -n 16 -t 00:30:00 -o logs/%j.out amd/harness/job.sh amd_dom amd_cdx
sbatch -p mi3001x -N 1 -n 16 -t 00:45:00 -o logs/%j.out amd/harness/job.sh amd_qk amd_qc
```

Other clusters may need an account or QOS (`-A`, `-q`). On an 8-GPU node, `job.sh` runs ranks 0-7; the config files exist for ranks 0-3.
For a single-GPU partition, submit 4 jobs with `RANK_OFFSET=0..3` (`sbatch --export=ALL,RANK_OFFSET=1 ...`) to get the 4 ranks of each set.

Analysis:

```
cd analysis && LM_DATA=../data JOB_AMD_P1=<id> JOB_AMD_L1=<id> JOB_AMD_L3=<id> JOB_AMD_GV=<id> python ../amd/analysis/amd_results.py p1 l1 l3 gv
cd analysis && LM_DATA=../data JOB_AMD_SMOKE=<id> python ../amd/analysis/smoke_amd.py
cd analysis && LM_DATA=../data JOB_AMD_DOM=<id> JOB_AMD_CDX=<id> python ../amd/analysis/clockdom_amd.py dom cdx
cd analysis && LM_DATA=../data JOB_AMD_QK=<id> JOB_AMD_QC=<id> python ../amd/analysis/schedule_amd.py qk qc
```

A set can take a comma-separated job list (for example `JOB_AMD_P1=582173,582174,582175,582176`); cells are then median [min, max] over GPUs.

## What changed from the B200 code

**Clock measurement.** NVIDIA's `%clock64` / `%globaltimer` pair becomes `clock64()` (`s_memtime`, the shader clock) and `wall_clock64()` (fixed 100 MHz, 10 ns).
`init_dev` checks that the wall clock runs at 100 MHz. The smoke set checks that `clock64` counts the shader clock: the ruler FMA rate per us divided by the `clock64` MHz is 0.1171 in every condition (idle, burst, after burst).
`s_getreg(HW_REG_SHADER_CYCLES)` is not supported on gfx942.

**Power and throttle telemetry.** NVML is replaced by `/sys/bus/pci/devices/<bus>/gpu_metrics` (format v1.9, attribute-encoded), read every 1 ms by a host thread.
The NVML 0x4 (SW power cap) reason maps to the `PPT_RESIDENCY_ACC` counter: a sample counts as PPT when the counter moved. Energy comes from `ENERGY_ACC` (15.259 uJ per count).
The firmware averages power and clock over ~100 ms, and the PPT counter keeps moving for 220-310 ms after a burst whose clock recovered in 1 ms. So the PPT flag does not track the fast limiter.
Since phase 2 the sampler also reads the socket thermal, VR thermal, HBM thermal and PROCHOT residency counters (reason bits 0x8, 0x10, 0x20, 0x40; `share_sthm`, `share_vrthm`, `share_hbmthm`, `share_prochot` in the burst rows).
All time courses use the in-kernel clock.

**Placement and identity.** A CU is `XCC_ID * 256 + HW_ID[15:8]`. Block b runs on XCD `b % 8`. The kernel uses 64 KB LDS per block to force one block per CU, and it checks the CU of every block (`placement_errors` in the row).
`nA` CUs are spread evenly over the XCDs (`xcd_cnt` in the row) unless `xcds=` names a subset. The XCD takes the place of the B200 clock domain (B200: 8 GPC-like domains with a board-specific map; MI300X: the XCD id is read from the hardware, so no `LM_DOMS` map is needed).

**MFMA load.** `v_mfma_f32_32x32x8bf16_1k` (16384 FLOP), 4 waves (one per SIMD) with 4 independent accumulators, 64 MFMA per batch (`fl_b` = 1048576 FLOP).
One MFMA wave per SIMD reaches ~89% of the peak issue rate at a fixed clock; a second wave per SIMD would leave no room for the ruler and light waves in one block.
TFLOP/s in the results are measured MFMA batches times `fl_b`, not peak.

**Light work.** The kinds keep their B200 letters where the meaning is the same (C copy, F FMA, M MFMA on fewer CUs, S LDS, P pointer chase, V/U GEMV from HBM).
L and W use a 2 MB working set (L2 is 4 MB per XCD). N and X are new: a 64 MB set that fits the 256 MB Infinity Cache (MALL) but not L2. Loads and stores of the streaming kinds are nontemporal.

**Probe mode.** With the ruler on every CU (`hr=all`), MFMA speed drops ~3% on MI300X. The main sets run the ruler on 8 tracer CUs (`hr=tracer`, one per XCD); `clock64` is still logged on every CU.

**Cluster notes.** The `mi3001x` nodes of the AMD HPC Fund cluster hold one MI300X each and look like virtual machines (hostnames `k002-004-v<n>`); the GPU id in the rows is `host:uuid`.
Two of the four jobs above ran on the same node, so jobs 582173-582176 cover three GPUs.

**Schedule kernel.** `schedule.hip` keeps the block layout of `burst.hip` (waves 0-3 MFMA, wave 4 ruler, waves 5-11 light work) and the phase logic of `schedule.cu`
(a phase ends at its per-CU quota or when its shared pool is empty; group 1 runs `patb`). AMD has no TMA, so the GEMVs use the direct load loops of `burst.hip`.
New: `hx=` gives whole XCDs to group 0, and the X kind (64 MB GEMV in the Infinity Cache). Quota mode is slower than pool mode for Z (1.8x), F and P (1.2x) with no straggler CUs,
so `HQ` / `Q100` come from the pool-mode rows of `amd_qs`, and the main sets use pools.

**Clock-domain options of `burst.hip` (phase 2).** `mper=<c0>.<c1>...<c7>` puts the M phase on the first c_d CUs of each XCD d (one CU: `mper=0.0.0.1.0.0.0.0`).
`cuwin=<a>:<b>` adds `cu_win`, the clock and ruler rate of every running CU over a..b ms, so the clock of single CUs can be compared with the XCD medians of the traces.
