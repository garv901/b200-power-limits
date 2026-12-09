# Bit-toggle follow-up experiments (branch toggle-experiments, started 2026-12-08)

Base study: results/toggle.md (jobs 28410-28412, one board). HBM-path power follows bit toggles between
consecutive 32 B sectors, not the count of 1s; random/bf16 HBM reads hit the 1000 W cap; PCIe is flat.
Expected outcomes below are only a reference for planning; report what the data shows.

| # | Experiment | Question | Cost |
|---|---|---|---|
| E1 | Repeat job 28410/28411 patterns on 3 boards | Do the numbers hold across boards? | 3 GPU x 25 min |
| E2 | Flip k of 8 bits per byte (k=0..8) at the 32 B sector boundary; flip only some byte lanes | DBI-like encoding on HBM? Energy per toggle? Are all lanes equal? | 1 GPU x 20 min |
| E3 | ncu dram__bytes under compressible memory, data with set compressibility | Do compressed bytes toggle more per physical byte? Break-even compressibility | 1 GPU x 25 min |
| E4 | Decode GEMV with real weights (bf16, fp8, fp4) vs zero/random; MMA+GEMV co-location with real weights | Does weight data change throughput, SM clock, and the co-location gain? | 2 GPU x 30 min |
| E5 | Same data through paths that stop at different stages (TMA to L2 only, TMA to smem, LDG to registers; 37/74/148 SMs) | Where does the +250 W go? | 1 GPU x 20 min |
| E6 | NVLink P2P copies and all-reduce with patterns | Is NVLink flat like PCIe? | 2-3 GPU x 15 min |
| E7 | CPU: sector toggle rate of real Qwen weights in stored order vs model-preserving reorderings; GPU only if >10 % drop | A free software lever for decode under the cap? | CPU; maybe 1 GPU x 15 min |
| E8 | 10 min random read, then zeros without a gap; temperatures and power | Leakage-from-heat share of the extra power; any thermal limit? | 1 GPU x 25 min |

Rules: submit with -p priority when it starts now, else main; skip bus 00000000:43 (SKIP_BUS); data in
/scratch/garv901/b200pl/data/<exp>_<job>; results in results/toggle_<exp>.md.

## Status

| # | Jobs | Status | Result file |
|---|---|---|---|
| E1 | 28419 (+ base 28410/28411) | done: every base result holds on 5 boards | results/toggle_e1.md |
| E2 | 28421 | done: GPU-side power follows a DBI wire count, HBM rail does not | results/toggle_e2.md |
| E3 | 28421 | done: fixed compression steps per 128 B line; HBM rail follows physical bytes | results/toggle_e3.md |
| E4 | 28422, 28423 | done: real weights cost like random (+250 W bf16, on the cap, tokens/s unchanged); random fill within 1 pt of real for co-location | results/toggle_e4.md |
| E5 | 28420 | done: L2-to-SM delivery is the biggest share (>= 40 %); HBM chips +60-70 W; registers ~0 | results/toggle_e5.md |
| E6 | 28421 | done: NVLink data-dependent, mostly the HBM ends | results/toggle_e6.md |
| E7 | CPU only | done: null (reordering changes toggles < 0.1 %); GPU step skipped | results/toggle_e7.md |
| E8 | 28421 | done: no throttling in 10 min; cap binds first | results/toggle_e8.md |
| D1 | 28428 | done: DBI-like cost on the memory side (HBM link / L2 fill) and on the L2-to-SM crossbar; HBM chips linear; inside the SM the cost is 1s | results/toggle_d1.md |
| inversion | CPU + 28428 | done: software inversion recovers at most 6 % of the data cost (15 MHz at the cap) even for free; real codes are a net loss | results/toggle_inv.md |
