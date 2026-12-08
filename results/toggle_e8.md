# E8: does toggle-heavy data heat the HBM until it throttles? (job 28421, board 61, 2026-12-08)

`toggle/e2368_job.sh`: HBM read of zero data 120 s, then random data with p = 1/8 (r12, 942 W, just under the
1000 W cap so the cap does not hide a thermal limit) for 600 s, then zero data again for 300 s, with NVML sampled
every 10 ms (`TRACE`). Figure: `results/fig/toggle_e2368/e8_soak.png`.

![soak](fig/toggle_e2368/e8_soak.png)

| phase | window | board W | HBM W | GPU C | HBM C | SM MHz |
|---|---|---|---|---|---|---|
| zero | first 10 s / last 10 s | 759 / 767 | 251 / 262 | 58 / 62 | 70 / 73 | 1965 |
| r12 | first 10 s / last 10 s | 942 / 942 | 286 / 296 | 64 / 63 | 79 / 79 | 1965 |
| zero again | first 10 s / last 10 s | 762 / 765 | 252 / 261 | 59 / 61 | 71 / 72 | 1965 |

- **No throttling in 10 minutes.** The only clock-event reason in the whole trace is 0x0; the SM clock stays at
  1965 MHz. HBM peaks at 83 C. With toggle-heavy data, the 1000 W power cap is the limit (base study), not heat.
- **No lasting cost after the hot phase.** Zero data after it draws 762 W, 3 W above zero data before it.
- **Temperature follows the cooling loop, not the load.** After the hot phase the HBM cools to 67 C and then warms
  back to 79 C at constant power. So the power-vs-temperature slopes in the trace (board about 2 W/C, HBM rail
  about 0.25 W/C) are only rough bounds on leakage.
- Not explained: the HBM rail rises about 10 W over the first minute of each phase, also when temperature barely
  moves (zero again: 252 to 261 W for 71 to 72 C).
- So the tweet's mechanism (data heating a link component until the vendor has to limit it) does not appear on
  B200 HBM in this test: the data-dependent power is real, but the power cap acts on it long before heat does.
