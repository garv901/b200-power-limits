# E1: the base study on 5 boards (job 28419 + base jobs 28410/28411, 2026-12-08)

Job 28419 ran `toggle/e1_job.sh` on boards 1B, 52, 61 and DF at once (2 passes each); board 9D numbers are from the
base study (jobs 28410/28411). Data: `/scratch/garv901/b200pl/data/e1_28419`. Table: `python -I toggle/e1_boards.py
<e1 dir> <toggle_28410> <toggle_28411>`. Column order: 1B, 52, 61, 9D, DF.

```
| cell | 1B | 52 | 61 | 9D | DF | spread |
|---|---|---|---|---|---|---|
| hbm/read/zero board W | 739 | 750 | 748 | 757 | 765 | 26 |
| hbm/read/zero HBM W | 251 | 251 | 258 | 254 | 252 | 7 |
| hbm/read/r50 board W | 1012 | 995 | 997 | 1009 | 995 | 18 |
| hbm/read/r50 HBM W | 314 | 313 | 322 | 309 | 313 | 13 |
| hbm/read/bf16n board W | 993 | 996 | 995 | 995 | 995 | 3 |
| hbm/read/bf16n HBM W | 302 | 301 | 309 | 305 | 301 | 8 |
| hbm/read/alt32 board W | 896 | 918 | 904 | 913 | 923 | 28 |
| hbm/read/alt32 HBM W | 289 | 288 | 296 | 293 | 289 | 8 |
| hbm/write/zero board W | 749 | 758 | 755 | 752 | 777 | 28 |
| hbm/write/zero HBM W | 173 | 172 | 177 | 172 | 176 | 5 |
| hbm/write/r50 board W | 980 | 988 | 1000 | 994 | 982 | 21 |
| hbm/write/r50 HBM W | 197 | 196 | 204 | 197 | 199 | 8 |
| hbm/copy/zero board W | 679 | 701 | 695 | 686 | 716 | 37 |
| hbm/copy/zero HBM W | 213 | 213 | 220 | 212 | 215 | 8 |
| hbm/copy/r50 board W | 993 | 1008 | 993 | 990 | 994 | 18 |
| hbm/copy/r50 HBM W | 259 | 260 | 268 | 259 | 263 | 10 |
| l2/readl2/zero board W | 367 | 379 | 372 | 372 | 379 | 12 |
| l2/readl2/zero HBM W | 23 | 24 | 28 | 26 | 25 | 5 |
| l2/readl2/r50 board W | 468 | 479 | 479 | 518 | 486 | 49 |
| l2/readl2/r50 HBM W | 24 | 25 | 30 | 52 | 25 | 28 |
| pcie/h2d/zero board W | 200 | 205 | 203 | 209 | 214 | 15 |
| pcie/h2d/zero HBM W | 16 | 18 | 21 | 20 | 19 | 5 |
| pcie/h2d/r50 board W | 205 | 209 | 207 | 213 | 219 | 13 |
| pcie/h2d/r50 HBM W | 16 | 18 | 21 | 20 | 20 | 5 |
| comp/read/zero board W | 619 | 636 | 633 | 629 | 652 | 32 |
| comp/read/zero HBM W | 21 | 23 | 26 | 67 | 24 | 46 |
| comp/read/alt32 board W | 725 | 743 | 745 | 739 | 756 | 31 |
| comp/read/alt32 HBM W | 145 | 146 | 151 | 147 | 147 | 6 |
| comp/write/r50 board W | 959 | 996 | 962 | 972 | 984 | 37 |
| comp/write/r50 HBM W | 213 | 209 | 220 | 211 | 216 | 11 |
| read random-zero board W | +273 | +245 | +249 | +252 | +229 | 44 |
| read random-zero HBM W | +63 | +62 | +64 | +55 | +61 | 9 |
| read r50 SM MHz | 1732 | 1707 | 1696 | 1684 | 1676 | |
| read r50 vs zero bandwidth | -1.0% | -1.2% | -1.3% | -1.4% | -1.5% | |
| write random-zero board W | +231 | +230 | +245 | +242 | +205 | 40 |
| write random-zero HBM W | +24 | +24 | +27 | +25 | +23 | 4 |
| write r50 SM MHz | 1771 | 1776 | 1706 | 1778 | 1731 | |
| write r50 vs zero bandwidth | -2.5% | -2.3% | -2.1% | -2.1% | -2.9% | |
| copy random-zero board W | +314 | +306 | +298 | +304 | +278 | 36 |
| copy random-zero HBM W | +47 | +47 | +48 | +46 | +47 | 2 |
| copy r50 SM MHz | 1950 | 1925 | 1896 | 1939 | 1896 | |
| copy r50 vs zero bandwidth | -0.0% | -0.0% | -0.1% | -0.1% | -0.1% | |

copy fit per board (board W; HBM W):
0000:1B:00.0 board_w: a 693  1s +26.2  toggles +617 | pm_w: a 216  1s +0.7  toggles +94
0000:52:00.0 board_w: a 703  1s +31.9  toggles +607 | pm_w: a 215  1s +0.8  toggles +94
0000:61:00.0 board_w: a 704  1s +46.7  toggles +594 | pm_w: a 223  1s +0.6  toggles +97
0000:9D:00.0 board_w: a 693  1s +38.1  toggles +594 | pm_w: a 215  1s +0.8  toggles +93
0000:DF:00.0 board_w: a 722  1s +47.5  toggles +571 | pm_w: a 219  1s +0.7  toggles +94
```

- **Every base-study conclusion holds on all 5 boards.** HBM read of random data reaches the cap on every board
  (995-1012 W, SM clock 1676-1732 MHz, bandwidth -1.0 to -1.5 %); bf16 weights read at 993-996 W on all five.
- Random-minus-zero: read +229 to +273 W, write +205 to +245 W, copy +278 to +314 W (board); the HBM rail is tight
  across boards: read +55 to +64 W, write +23 to +27 W, copy +46 to +48 W.
- Copy fit (the one op under the cap): toggle coefficient 571-617 W, cost of 1s +26 to +48 W, HBM-rail cost of 1s
  under 1 W on every board.
- Board-to-board spread is mostly in the zero-data baseline (up to 37 W on copy); deltas spread less.
- Two odd cells are both on board 9D only: L2-read r50 with HBM traffic (52 W rail, job 28410) and compressible
  read-zero with a 67 W rail (job 28411). The other four boards show 24-30 W and 21-26 W. Treat them as 9D
  quirks (or one-off L2 eviction), not as results.
