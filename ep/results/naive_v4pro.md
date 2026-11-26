# Naive EP4 DeepSeek-V4-Pro prefill under the 1000 W cap (2026-11-26)

Job 25657 (GPUs idx0,2,3,5 = bus 1B, 52, 61, C3), commit b56c8e1. 61 layers x 16384 tokens/GPU (65536/pass),
FP4 routed experts (DeepGEMM FP8 x FP4, recipe_b (1,32), as V4-Pro ships), DeepEP normal mode, no overlap,
FlashInfer GQA stand-in attention. Data: zero (reference), urand (random weights + activations), real
(real V4-Pro layer-30 FP4 expert weights, random activations). 4 blocks rotate the persistent straggler over the 4 GPUs,
2 repeats each; one probe block (true SM clock); one block without attention.

Validity of zero data as the uncapped reference (job 25650, ep/smoke/subcap.py, 1 GPU, v4pro expert GEMMs):
below the cap (24 and 48 SMs) urand and zero take the same time at the same true clock (ratio 0.999-1.019);
at 96/148 SMs urand runs at 1390-1510 vs 1860-1900 MHz and needs 0.97-1.01x the cycles of zero.
In the 4-GPU job the experts and attention need 0.98-0.99x the cycles of zero (probe block). So the slowdown is the clock.


## Pass time (ms, median over passes; max over ranks) and slowdown vs zero, by block

| block (straggler GPU) | skew | regime | zero | urand | real | urand/zero | real/zero |
|---|---|---|---|---|---|---|---|
| rot0123 (-) | none 1.0 | stream | 702.7 | 893.9 | 900.7 | 1.272 | 1.282 |
| rot0123 (-) | none 1.0 | rested | 703.6 | 865.0 | 877.9 | 1.229 | 1.248 |
| rot0123 (00000000:1B:00.0) | persistent 1.5 | stream | 891.5 | 1110.7 | 1115.1 | 1.246 | 1.251 |
| rot0123 (00000000:1B:00.0) | persistent 1.5 | rested | 903.9 | 1105.3 | 1104.4 | 1.223 | 1.222 |
| rot1230 (-) | none 1.0 | stream | 702.9 | 891.7 | 898.3 | 1.269 | 1.278 |
| rot1230 (-) | none 1.0 | rested | 703.7 | 880.8 | 876.5 | 1.252 | 1.246 |
| rot1230 (00000000:52:00.0) | persistent 1.5 | stream | 891.5 | 1181.4 | 1190.0 | 1.325 | 1.335 |
| rot1230 (00000000:52:00.0) | persistent 1.5 | rested | 891.8 | 1148.2 | 1143.8 | 1.288 | 1.283 |
| rot2301 (-) | none 1.0 | stream | 703.2 | 897.2 | 903.4 | 1.276 | 1.285 |
| rot2301 (-) | none 1.0 | rested | 704.2 | 880.0 | 893.4 | 1.250 | 1.269 |
| rot2301 (00000000:61:00.0) | persistent 1.5 | stream | 896.7 | 1127.5 | 1129.1 | 1.257 | 1.259 |
| rot2301 (00000000:61:00.0) | persistent 1.5 | rested | 896.8 | 1121.2 | 1119.9 | 1.250 | 1.249 |
| rot3012 (-) | none 1.0 | stream | 702.6 | 902.6 | 905.8 | 1.285 | 1.289 |
| rot3012 (-) | none 1.0 | rested | 703.8 | 881.0 | 887.1 | 1.252 | 1.260 |
| rot3012 (00000000:C3:00.0) | persistent 1.5 | stream | 891.2 | 1118.5 | 1126.9 | 1.255 | 1.264 |
| rot3012 (00000000:C3:00.0) | persistent 1.5 | rested | 892.3 | 1108.7 | 1114.2 | 1.243 | 1.249 |

## Summary over the 4 blocks (mean, [min, max] of block ratios)

| skew | regime | zero ms | urand ms | urand/zero | real/zero | skew cost zero | skew cost urand |
|---|---|---|---|---|---|---|---|
| none | stream | 702.9 | 896.3 | 1.275 [1.269, 1.285] | 1.283 [1.278, 1.289] | 1.000 | 1.000 |
| none | rested | 703.8 | 876.7 | 1.246 [1.229, 1.252] | 1.256 [1.246, 1.269] | 1.000 | 1.000 |
| persistent | stream | 892.7 | 1134.5 | 1.271 [1.246, 1.325] | 1.277 [1.251, 1.335] | 1.270 | 1.266 |
| persistent | rested | 896.2 | 1120.9 | 1.251 [1.223, 1.288] | 1.250 [1.222, 1.283] | 1.273 | 1.279 |

## Stage times per pass, rank 0 (the straggler under persistent skew), block rot0123, stream

| skew | data | attn | dispatch | experts | combine | sum |
|---|---|---|---|---|---|---|
| none | zero | 149.2 | 43.1 | 429.6 | 80.6 | 702.4 |
| none | urand | 182.2 | 54.4 | 534.9 | 122.3 | 893.8 |
| none | real | 182.3 | 55.4 | 538.1 | 123.7 | 899.5 |
| persistent | zero | 149.3 | 49.8 | 602.5 | 89.7 | 891.2 |
| persistent | urand | 188.7 | 50.7 | 773.6 | 97.3 | 1110.2 |
| persistent | real | 189.3 | 50.6 | 778.0 | 97.4 | 1115.3 |

## Block noattn

| skew | regime | zero | urand | real | urand/zero | real/zero |
|---|---|---|---|---|---|---|
| none | stream | 556.6 | 667.0 | 700.4 | 1.198 | 1.258 |
| none | rested | 557.2 | 664.0 | 665.4 | 1.192 | 1.194 |
| persistent | stream | 746.0 | 913.3 | 918.1 | 1.224 | 1.231 |
| persistent | rested | 747.8 | 908.7 | 910.0 | 1.215 | 1.217 |

## Block probe

True SM clock (MHz) per stage, rank 0, median over passes and layers; cycles ratio = (ms x MHz) data / zero.
The probe slows the GEMMs (it shares one SM), so these times are not the headline times.

| skew | regime | data | attn MHz | dispatch MHz | experts MHz | combine MHz | layer-0 experts MHz | experts cycles / zero | attn cycles / zero |
|---|---|---|---|---|---|---|---|---|---|
| none | stream | zero | 1786 | 1965 | 1905 | 1964 | 1905 | 1.000 | 1.000 |
| none | stream | urand | 1481 | 1957 | 1665 | 1957 | 1666 | 0.991 | 0.986 |
| none | stream | real | 1482 | 1957 | 1661 | 1957 | 1654 | 0.991 | 0.986 |
| none | rested | zero | 1786 | 1965 | 1904 | 1963 | 1902 | 1.000 | 1.000 |
| none | rested | urand | 1483 | 1962 | 1668 | 1964 | 1670 | 0.990 | 0.984 |
| none | rested | real | 1483 | 1963 | 1663 | 1964 | 1657 | 0.990 | 0.985 |
| persistent | stream | zero | 1787 | 1965 | 1907 | 1964 | 1907 | 1.000 | 1.000 |
| persistent | stream | urand | 1482 | 1948 | 1644 | 1950 | 1648 | 0.991 | 0.984 |
| persistent | stream | real | 1481 | 1941 | 1638 | 1942 | 1641 | 0.991 | 0.985 |
| persistent | rested | zero | 1787 | 1965 | 1907 | 1964 | 1906 | 1.000 | 1.000 |
| persistent | rested | urand | 1482 | 1949 | 1644 | 1950 | 1643 | 0.991 | 0.985 |
| persistent | rested | real | 1482 | 1956 | 1642 | 1957 | 1643 | 0.991 | 0.985 |
