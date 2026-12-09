dropped glitch row: readl2 pass 1 ck1 board 545.77 sampled 365.02 n 140
dropped glitch row: h2d pass 1 ck1 board 316.65 sampled 206.48 n 47
| path | GB/s (r50) | board W zero / r50 | power | per bit k (W) | per DBI wire flip (W) | rmse | rmse, line in k | verdict |
|---|---|---|---|---|---|---|---|---|
| read | 6854 | 746 / 1012 | GPU side | +4.4 | +25.0 | 7.2 | 28.8 | DBI-like (range 104 W) |
| read | 6854 | 746 / 1012 | HBM rail | +4.2 | +0.7 | 0.9 | 1.2 | linear in k (range 27 W) |
| pf | 24396 | 711 / 852 | GPU side | -0.1 | +10.7 | 3.4 | 12.4 | DBI-like (range 41 W) |
| pf | 24396 | 711 / 852 | HBM rail | +4.3 | +0.5 | 0.6 | 0.8 | linear in k (range 29 W) |
| readl2 | 5661 | 364 / 471 | GPU side | +0.9 | +8.5 | 3.7 | 10.2 | DBI-like (range 33 W) |
| readl2 | 5661 | 364 / 471 | HBM rail | +0.4 | -0.5 | 0.7 | 0.9 | flat (range 4 W) |
| dsmem | 9153 | 286 / 354 | GPU side | +1.7 | +1.7 | 1.7 | 2.5 | linear in k (range 14 W) |
| dsmem | 9153 | 286 / 354 | HBM rail | -0.0 | +0.0 | 0.0 | 0.0 | flat (range 0 W) |
| smem | 69372 | 356 / 464 | GPU side | -0.1 | -1.8 | 4.6 | 5.1 | linear in k (range 14 W) |
| smem | 69372 | 356 / 464 | HBM rail | -0.0 | +0.0 | 0.0 | 0.0 | flat (range 0 W) |
| p2pr | 763 | 296 / 332 | GPU side | -0.2 | +5.4 | 4.2 | 7.4 | linear in k (range 27 W) |
| p2pr | 763 | 296 / 332 | HBM rail | +0.0 | +0.0 | 0.0 | 0.0 | flat (range 0 W) |
| p2pr | 763 | 296 / 332 | peer board | +0.5 | +4.4 | 4.6 | 6.7 | linear in k (range 26 W) |
| h2d | 56 | 206 / 211 | GPU side | +0.2 | -1.0 | 1.9 | 2.2 | flat (range 6 W) |
| h2d | 56 | 206 / 211 | HBM rail | -0.0 | +0.0 | 0.1 | 0.1 | flat (range 0 W) |

| path | pattern | tog32 | GB/s | board W | GPU side W | HBM rail W | SM MHz | reasons |
|---|---|---|---|---|---|---|---|---|
| read | zero | 0.000 | 6925 | 745.9 | 492.7 | 253.2 | 1965 | 0x0 |
| read | r50 | 0.500 | 6854 | 1012.2 | 697.3 | 314.9 | 1732 | 0x4 |
| read | r50i | 0.363 | 6859 | 997.5 | 685.0 | 312.5 | 1746 | 0x4 |
| read | bf16n | 0.361 | 6896 | 1011.0 | 708.6 | 302.4 | 1833 | 0x4 |
| read | bf16i | 0.294 | 6901 | 995.1 | 693.9 | 301.2 | 1848 | 0x4 |
| read | alt32 | 1.000 | 6926 | 903.5 | 612.3 | 291.1 | 1965 | 0x0 |
| pf | zero | 0.000 | 24393 | 711.0 | 448.3 | 262.7 | 1965 | 0x0 |
| pf | r50 | 0.500 | 24396 | 852.2 | 524.9 | 327.3 | 1965 | 0x0 |
| pf | r50i | 0.363 | 24390 | 850.1 | 525.5 | 324.6 | 1965 | 0x0 |
| pf | bf16n | 0.361 | 24393 | 821.4 | 508.6 | 312.8 | 1965 | 0x0 |
| pf | bf16i | 0.294 | 24391 | 819.9 | 508.5 | 311.4 | 1965 | 0x0 |
| pf | alt32 | 1.000 | 24391 | 767.1 | 467.3 | 299.8 | 1965 | 0x0 |
| readl2 | zero | 0.000 | 5694 | 364.3 | 340.7 | 23.6 | 1965 | 0x0 |
| readl2 | r50 | 0.500 | 5661 | 470.8 | 446.3 | 24.5 | 1965 | 0x0 |
| readl2 | r50i | 0.363 | 5583 | 461.4 | 437.9 | 23.5 | 1965 | 0x0 |
| readl2 | bf16n | 0.361 | 5566 | 446.9 | 422.8 | 24.1 | 1965 | 0x0 |
| readl2 | bf16i | 0.294 | 5700 | 447.2 | 423.7 | 23.4 | 1965 | 0x0 |
| readl2 | alt32 | 1.000 | 5710 | 405.5 | 381.5 | 24.0 | 1965 | 0x0 |
| dsmem | zero | 0.000 | 9154 | 286.0 | 269.7 | 16.3 | 1965 | 0x0 |
| dsmem | r50 | 0.500 | 9153 | 354.3 | 338.1 | 16.1 | 1965 | 0x0 |
| dsmem | r50i | 0.363 | 9153 | 351.7 | 335.5 | 16.1 | 1965 | 0x0 |
| dsmem | bf16n | 0.361 | 9153 | 349.2 | 333.0 | 16.1 | 1965 | 0x0 |
| dsmem | bf16i | 0.294 | 9153 | 341.7 | 325.5 | 16.2 | 1965 | 0x0 |
| dsmem | alt32 | 1.000 | 9152 | 320.6 | 304.4 | 16.2 | 1965 | 0x0 |
| smem | zero | 0.000 | 69461 | 355.6 | 339.4 | 16.2 | 1965 | 0x0 |
| smem | r50 | 0.500 | 69372 | 464.1 | 448.1 | 16.0 | 1965 | 0x0 |
| smem | r50i | 0.363 | 69346 | 463.3 | 447.3 | 16.0 | 1965 | 0x0 |
| smem | bf16n | 0.361 | 69381 | 444.2 | 428.2 | 16.0 | 1965 | 0x0 |
| smem | bf16i | 0.294 | 69389 | 444.5 | 428.4 | 16.1 | 1965 | 0x0 |
| smem | alt32 | 1.000 | 69421 | 405.1 | 389.0 | 16.1 | 1965 | 0x0 |
| p2pr | zero | 0.000 | 763 | 295.8 | 276.5 | 19.3 | 1965 | 0x0 |
| p2pr | r50 | 0.500 | 763 | 332.1 | 312.7 | 19.3 | 1965 | 0x0 |
| p2pr | r50i | 0.363 | 762 | 330.7 | 311.3 | 19.4 | 1965 | 0x0 |
| p2pr | bf16n | 0.361 | 762 | 327.2 | 307.9 | 19.3 | 1965 | 0x0 |
| p2pr | bf16i | 0.294 | 762 | 326.4 | 307.1 | 19.3 | 1965 | 0x0 |
| p2pr | alt32 | 1.000 | 763 | 314.1 | 294.7 | 19.3 | 1965 | 0x0 |
| h2d | zero | 0.000 | 56 | 206.1 | 187.1 | 19.0 | 1965 | 0x0 |
| h2d | r50 | 0.500 | 56 | 210.9 | 191.4 | 19.5 | 1965 | 0x0 |
| h2d | r50i | 0.363 | 56 | 210.4 | 190.9 | 19.5 | 1965 | 0x0 |
| h2d | bf16n | 0.361 | 56 | 210.0 | 190.5 | 19.5 | 1965 | 0x0 |
| h2d | bf16i | 0.294 | 56 | 209.7 | 190.2 | 19.5 | 1965 | 0x0 |
| h2d | alt32 | 1.000 | 56 | 208.7 | 189.4 | 19.3 | 1965 | 0x0 |

free software inversion, saving vs the uncoded data (board W; share of the data cost over zero):
  read    r50   :  +14.6 W board,  +2.4 W HBM rail,   5.5 % of (r50 - zero = 266 W); SM 1732 -> 1746 MHz; GB/s 6854 -> 6859
  read    bf16n :  +15.9 W board,  +1.2 W HBM rail,   6.0 % of (bf16n - zero = 265 W); SM 1833 -> 1848 MHz; GB/s 6896 -> 6901
  pf      r50   :   +2.1 W board,  +2.8 W HBM rail,   1.5 % of (r50 - zero = 141 W); SM 1965 -> 1965 MHz; GB/s 24396 -> 24390
  pf      bf16n :   +1.5 W board,  +1.5 W HBM rail,   1.4 % of (bf16n - zero = 110 W); SM 1965 -> 1965 MHz; GB/s 24393 -> 24391
  readl2  r50   :   +9.4 W board,  +1.0 W HBM rail,   8.8 % of (r50 - zero = 106 W); SM 1965 -> 1965 MHz; GB/s 5661 -> 5583
  readl2  bf16n :   -0.2 W board,  +0.7 W HBM rail,  -0.3 % of (bf16n - zero = 83 W); SM 1965 -> 1965 MHz; GB/s 5566 -> 5700
  dsmem   r50   :   +2.6 W board,  +0.0 W HBM rail,   3.9 % of (r50 - zero = 68 W); SM 1965 -> 1965 MHz; GB/s 9153 -> 9153
  dsmem   bf16n :   +7.5 W board,  -0.0 W HBM rail,  11.8 % of (bf16n - zero = 63 W); SM 1965 -> 1965 MHz; GB/s 9153 -> 9153
  smem    r50   :   +0.8 W board,  -0.0 W HBM rail,   0.7 % of (r50 - zero = 109 W); SM 1965 -> 1965 MHz; GB/s 69372 -> 69346
  smem    bf16n :   -0.2 W board,  -0.0 W HBM rail,  -0.3 % of (bf16n - zero = 89 W); SM 1965 -> 1965 MHz; GB/s 69381 -> 69389
  p2pr    r50   :   +1.4 W board,  -0.0 W HBM rail,   3.8 % of (r50 - zero = 36 W); SM 1965 -> 1965 MHz; GB/s 763 -> 762
  p2pr    bf16n :   +0.8 W board,  -0.0 W HBM rail,   2.6 % of (bf16n - zero = 31 W); SM 1965 -> 1965 MHz; GB/s 762 -> 762
  h2d     r50   :   +0.4 W board,  -0.0 W HBM rail,   nan % of (r50 - zero = 5 W); SM 1965 -> 1965 MHz; GB/s 56 -> 56
  h2d     bf16n :   +0.3 W board,  -0.0 W HBM rail,   nan % of (bf16n - zero = 4 W); SM 1965 -> 1965 MHz; GB/s 56 -> 56

figure results/fig/toggle_d1/d1_paths.png
