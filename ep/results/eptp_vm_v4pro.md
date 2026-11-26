# EP4 vs TP4 under the 1000 W cap: DeepSeek-V4-Pro prefill on a Lor 4x B200 VM (2026-11-26)

VM sbx_01M8CVBT1V922CEVQSF8TKRMVW (4x B200, buses 13/63/73/F3, 1000 W, driver 620.70.06, NVLink 18x53 GB/s),
same software versions as cayenne (ep/vm/setup_vm.sh), script ep/vm/run_vm.sh, data
/scratch/garv901/b200pl/ep-data/vm/vm1.tar. TP random data does not run on cayenne (it crashed that node twice);
on this VM it ran for the whole job without an error.

Setup, both arms: 61 layers, 65536 tokens/pass, FP4 routed experts (DeepGEMM FP8 x FP4), same routing tables,
FlashInfer GQA stand-in attention, no overlap. EP: DeepEP normal-mode dispatch/combine, 96 experts per GPU.
TP: each GPU holds 768 of the 3072 intermediate columns of all 384 experts, 2 NCCL all-reduces of 0.94 GB per layer
(the attention all-reduce now uses AVG; the old SUM overflowed to Inf). 4 blocks rotate the GPU order
(EP straggler = the first GPU), 2 repeats each, EP and TP alternate on the same GPUs.
R = pass time with random data / pass time with zero data (zero data = the uncapped reference, validated in
naive_v4pro.md and job 25650).


## Pass time (ms) and slowdown R = urand / zero, per block (GPU order rotated; EP straggler = first GPU)

| block | straggler GPU | skew | regime | EP zero | EP urand | EP R | TP zero | TP urand | TP R | R_EP / R_TP |
|---|---|---|---|---|---|---|---|---|---|---|
| 0123 | - | none 1.0 | stream | 702.6 | 887.1 | 1.263 | 924.4 | 1136.8 | 1.230 | 1.027 |
| 0123 | - | none 1.0 | rested | 702.9 | 901.4 | 1.282 | 928.2 | 1131.7 | 1.219 | 1.052 |
| 0123 | 00000000:13:00.0 | persistent 1.5 | stream | 892.7 | 1165.3 | 1.305 | 934.2 | 1148.8 | 1.230 | 1.061 |
| 0123 | 00000000:13:00.0 | persistent 1.5 | rested | 894.4 | 1155.4 | 1.292 | 938.1 | 1143.0 | 1.218 | 1.060 |
| 1230 | - | none 1.0 | stream | 702.6 | 888.0 | 1.264 | 925.7 | 1139.6 | 1.231 | 1.027 |
| 1230 | - | none 1.0 | rested | 703.0 | 879.2 | 1.251 | 927.1 | 1132.8 | 1.222 | 1.024 |
| 1230 | 00000000:63:00.0 | persistent 1.5 | stream | 895.3 | 1167.1 | 1.304 | 933.8 | 1150.6 | 1.232 | 1.058 |
| 1230 | 00000000:63:00.0 | persistent 1.5 | rested | 895.3 | 1162.6 | 1.299 | 937.4 | 1142.6 | 1.219 | 1.065 |
| 2301 | - | none 1.0 | stream | 702.8 | 888.4 | 1.264 | 924.8 | 1137.5 | 1.230 | 1.028 |
| 2301 | - | none 1.0 | rested | 703.0 | 883.4 | 1.257 | 927.0 | 1131.3 | 1.220 | 1.030 |
| 2301 | 00000000:73:00.0 | persistent 1.5 | stream | 891.3 | 1158.4 | 1.300 | 935.1 | 1148.2 | 1.228 | 1.058 |
| 2301 | 00000000:73:00.0 | persistent 1.5 | rested | 892.2 | 1141.4 | 1.279 | 938.0 | 1142.5 | 1.218 | 1.050 |
| 3012 | - | none 1.0 | stream | 703.0 | 887.3 | 1.262 | 924.8 | 1138.1 | 1.231 | 1.026 |
| 3012 | - | none 1.0 | rested | 703.7 | 883.3 | 1.255 | 927.7 | 1132.4 | 1.221 | 1.028 |
| 3012 | 00000000:F3:00.0 | persistent 1.5 | stream | 892.9 | 1144.2 | 1.281 | 934.8 | 1147.9 | 1.228 | 1.043 |
| 3012 | 00000000:F3:00.0 | persistent 1.5 | rested | 894.4 | 1135.6 | 1.270 | 936.6 | 1144.5 | 1.222 | 1.039 |

## Summary over blocks: mean [min, max]

| skew | regime | EP zero | EP urand | EP R | TP zero | TP urand | TP R | R_EP - R_TP | EP faster than TP (urand) |
|---|---|---|---|---|---|---|---|---|---|
| none | stream | 703 | 888 | 1.263 [1.262, 1.264] | 925 | 1138 | 1.230 [1.230, 1.231] | 0.033 [0.031, 0.034] | 1.28x |
| none | rested | 703 | 887 | 1.261 [1.251, 1.282] | 928 | 1132 | 1.221 [1.219, 1.222] | 0.041 [0.029, 0.063] | 1.28x |
| persistent | stream | 893 | 1159 | 1.297 [1.281, 1.305] | 934 | 1149 | 1.229 [1.228, 1.232] | 0.068 [0.053, 0.076] | 0.99x |
| persistent | rested | 894 | 1149 | 1.285 [1.270, 1.299] | 938 | 1143 | 1.219 [1.218, 1.222] | 0.066 [0.048, 0.080] | 1.00x |

## Real V4-Pro expert weights (EP, block 0123): real / zero vs urand / zero

- none stream: urand 1.263, real 1.270
- none rested: urand 1.282, real 1.260
- persistent stream: urand 1.305, real 1.318
- persistent rested: urand 1.292, real 1.296

## Stage time per pass (ms), rank 0, block 0123, stream: zero -> urand (ratio)

- EP none: attn 149->189 (1.27), dispatch 43->51 (1.17), experts 430->568 (1.32), combine 80->79 (1.00); total 703->887
- EP persistent: attn 149->194 (1.30), dispatch 50->51 (1.01), experts 604->822 (1.36), combine 90->99 (1.10); total 893->1165
- TP none: attn 149->186 (1.25), attn_ar 136->148 (1.09), permute 71->72 (1.02), experts 370->521 (1.41), unpermute 62->64 (1.03), moe_ar 135->144 (1.07); total 924->1137
- TP persistent: attn 149->186 (1.25), attn_ar 136->148 (1.09), permute 71->72 (1.02), experts 380->534 (1.41), unpermute 62->64 (1.03), moe_ar 136->143 (1.05); total 934->1149

## EP probe block: true SM clock (MHz) per stage, rank 0, stream (probe slows GEMMs; clocks only)

| skew | data | attn | dispatch | experts | combine | experts cycles / zero |
|---|---|---|---|---|---|---|
| none | zero | 1805 | 1965 | 1913 | 1965 | 1.000 |
| none | urand | 1470 | 1941 | 1598 | 1942 | 0.985 |
| persistent | zero | 1804 | 1965 | 1915 | 1965 | 1.000 |
| persistent | urand | 1469 | 1911 | 1565 | 1912 | 0.981 |

## TP probe block: true SM clock (MHz) per stage, rank 0, stream (probe slows GEMMs; clocks only)

| skew | data | attn | attn_ar | permute | experts | unpermute | moe_ar | experts cycles / zero |
|---|---|---|---|---|---|---|---|---|
| none | zero | 1798 | 1965 | 1958 | 1903 | 1946 | 1965 | 1.000 |
| none | urand | 1468 | 1952 | 1949 | 1525 | 1931 | 1952 | 0.978 |
| persistent | zero | 1797 | 1965 | 1958 | 1903 | 1946 | 1965 | 1.000 |
| persistent | urand | 1467 | 1949 | 1949 | 1529 | 1931 | 1950 | 0.978 |

## EP without attention

- none stream: zero 555 ms, urand 687 ms, R 1.238
- none rested: zero 556 ms, urand 685 ms, R 1.232
- persistent stream: zero 747 ms, urand 971 ms, R 1.301
- persistent rested: zero 748 ms, urand 972 ms, R 1.300

## TP without attention

- none stream: zero 776 ms, urand 926 ms, R 1.194
- none rested: zero 779 ms, urand 925 ms, R 1.188
- persistent stream: zero 785 ms, urand 940 ms, R 1.197
- persistent rested: zero 789 ms, urand 938 ms, R 1.189
