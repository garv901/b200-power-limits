dropped glitch row: flip.csv pass 1 write fk7 board 1473.69 HBM 14.88
# E2: flip the low k bits of every byte at each 32 B sector boundary

| op | k | tog32 | board W fk | board W ck | fk - ck board | HBM W fk | HBM W ck | fk - ck HBM | sd HBM fk |
|---|---|---|---|---|---|---|---|---|---|
| read | 1 | 0.125 | 803.4 | 765.9 | +37.6 | 262.5 | 255.8 | +6.8 | 1.3 |
| read | 2 | 0.250 | 854.1 | 776.6 | +77.5 | 267.7 | 256.1 | +11.6 | 1.1 |
| read | 3 | 0.375 | 902.3 | 787.0 | +115.3 | 271.9 | 255.6 | +16.4 | 1.0 |
| read | 4 | 0.500 | 955.3 | 797.2 | +158.0 | 277.9 | 256.1 | +21.8 | 0.4 |
| read | 5 | 0.625 | 952.6 | 800.2 | +152.3 | 282.5 | 256.1 | +26.3 | 0.4 |
| read | 6 | 0.750 | 938.4 | 803.5 | +134.9 | 287.1 | 257.1 | +30.0 | 0.2 |
| read | 7 | 0.875 | 923.1 | 802.5 | +120.6 | 290.7 | 256.1 | +34.6 | 0.5 |
| read | 8 | 1.000 | 900.7 | 806.4 | +94.3 | 289.9 | 254.3 | +35.6 | 0.5 |
fit read HBM rail: P = 1.3 + 4.3 k + 0.9 min(k, 9-k)  rmse 0.6 W (straight line in k: rmse 1.2 W)
fit read GPU side: P = 0.9 + 3.6 k + 28.5 min(k, 9-k)  rmse 3.9 W (straight line in k: rmse 32.1 W)
| write | 1 | 0.125 | 815.7 | 769.4 | +46.3 | 178.8 | 173.1 | +5.7 | 0.6 |
| write | 2 | 0.250 | 870.2 | 771.5 | +98.7 | 181.5 | 173.5 | +8.0 | 0.4 |
| write | 3 | 0.375 | 927.8 | 781.2 | +146.6 | 184.2 | 173.4 | +10.7 | 0.6 |
| write | 4 | 0.500 | 979.7 | 797.4 | +182.3 | 187.6 | 174.0 | +13.6 | 0.4 |
| write | 5 | 0.625 | 967.1 | 793.3 | +173.8 | 188.8 | 173.9 | +14.9 | 1.1 |
| write | 6 | 0.750 | 964.9 | 795.3 | +169.6 | 191.4 | 174.1 | +17.4 | 1.0 |
| write | 7 | 0.875 | 954.8 | 801.7 | +153.1 | 194.4 | 173.8 | +20.7 | 0.5 |
| write | 8 | 1.000 | 926.2 | 791.0 | +135.2 | 193.7 | 172.9 | +20.9 | 0.7 |
fit write HBM rail: P = 3.1 + 2.3 k + 0.3 min(k, 9-k)  rmse 0.5 W (straight line in k: rmse 0.6 W)
fit write GPU side: P = 10.4 + 9.1 k + 29.2 min(k, 9-k)  rmse 7.2 W (straight line in k: rmse 33.4 W)

| op | lanes flipping (of 32) | tog32 | board W vs zero | HBM W vs zero |
|---|---|---|---|---|
| read | 0 | 0.000 | +0.0 | +0.0 |
| read | 1 | 0.031 | +28.1 | +7.5 |
| read | 4 | 0.125 | +45.3 | +11.9 |
| read | 8 | 0.250 | +73.1 | +18.0 |
| read | 8 (spread) | 0.250 | +125.1 | +14.5 |
| read | 16 | 0.500 | +100.3 | +28.5 |
| read | 16 (spread) | 0.500 | +202.5 | +20.4 |
| read | 32 | 1.000 | +148.5 | +36.6 |
| write | 0 | 0.000 | +0.0 | +0.0 |
| write | 1 | 0.031 | +20.9 | +2.4 |
| write | 4 | 0.125 | +29.4 | +4.2 |
| write | 8 | 0.250 | +121.9 | +5.9 |
| write | 8 (spread) | 0.250 | +112.3 | +6.8 |
| write | 16 | 0.500 | +85.5 | +0.5 |
| write | 16 (spread) | 0.500 | +222.1 | +12.7 |
| write | 32 | 1.000 | +176.8 | +21.3 |
dropped glitch row: comp.csv pass 0 read c55 board 1262.31 HBM 16.75

# E3: compressibility sweep, plain vs compressible memory

| op | pattern | plain GB/s | comp GB/s | plain board W | comp board W | plain HBM W | comp HBM W | DRAM bytes / logical (comp) | comp physical GB/s |
|---|---|---|---|---|---|---|---|---|---|
| read | zero | 6921 | 15902 | 755 | 639 | 252 | 23 | 0.008 (plain 1.000) | 125 |
| read | zl25 | 6885 | 7992 | 995 | 991 | 302 | 289 | 0.758 (plain 1.000) | 6056 |
| read | zl50 | 6922 | 9332 | 987 | 997 | 288 | 245 | 0.508 (plain 1.000) | 4739 |
| read | zl75 | 6923 | 11318 | 888 | 894 | 272 | 172 | 0.258 (plain 1.000) | 2920 |
| read | zl90 | 6923 | 13509 | 815 | 782 | 261 | 108 | 0.108 (plain 1.000) | 1458 |
| read | lb1 | 6924 | 9292 | 817 | 893 | 266 | 231 | 0.508 (plain 1.000) | 4719 |
| read | lb2 | 6923 | 9289 | 866 | 957 | 274 | 239 | 0.508 (plain 1.000) | 4718 |
| read | lb4 | 6922 | 6896 | 963 | 958 | 289 | 289 | 1.008 (plain 1.000) | 6951 |
| read | lb6 | 6890 | 6869 | 995 | 995 | 304 | 305 | 1.008 (plain 1.000) | 6923 |
| read | c55 | 6924 | 9795 | 813 | 710 | 254 | 143 | 0.258 (plain 1.000) | 2526 |
| read | alt32 | 6923 | 9689 | 910 | 748 | 288 | 146 | 0.258 (plain 1.000) | 2499 |
| read | bf16n | 6887 | 6868 | 1009 | 995 | 301 | 299 | 1.008 (plain 1.000) | 6922 |
| read | r50 | 6834 | 6818 | 994 | 995 | 313 | 313 | 1.008 (plain 1.000) | 6871 |
| write | zero | 5171 | 6546 | 756 | 569 | 172 | 17 | 0.001 (plain 0.993) | 7 |
| write | zl25 | 5107 | 4319 | 998 | 952 | 193 | 200 | 0.769 (plain 0.993) | 3320 |
| write | zl50 | 5170 | 6333 | 965 | 989 | 188 | 148 | 0.502 (plain 0.993) | 3178 |
| write | zl75 | 5170 | 6545 | 871 | 814 | 181 | 93 | 0.252 (plain 0.993) | 1651 |
| write | zl90 | 5172 | 6546 | 803 | 688 | 176 | 54 | 0.102 (plain 0.993) | 669 |
| write | lb1 | 5173 | 5115 | 809 | 785 | 179 | 160 | 0.498 (plain 0.993) | 2545 |
| write | lb2 | 5173 | 5114 | 865 | 845 | 182 | 164 | 0.496 (plain 0.993) | 2539 |
| write | lb4 | 5174 | 3939 | 944 | 850 | 189 | 199 | 0.994 (plain 0.993) | 3916 |
| write | lb6 | 5109 | 3939 | 988 | 925 | 195 | 205 | 0.993 (plain 0.993) | 3911 |
| write | c55 | 5173 | 5503 | 804 | 722 | 174 | 118 | 0.249 (plain 0.993) | 1372 |
| write | alt32 | 5174 | 5505 | 929 | 772 | 194 | 118 | 0.249 (plain 0.993) | 1373 |
| write | bf16n | 5105 | 3938 | 1009 | 927 | 194 | 204 | 0.994 (plain 0.993) | 3915 |
| write | r50 | 5060 | 3934 | 985 | 973 | 196 | 208 | 0.993 (plain 0.993) | 3906 |
read: comp HBM rail vs physical GB/s over zl25-zl90 + r50: 4.75 pJ/bit, intercept 58 W
write: comp HBM rail vs physical GB/s over zl25-zl90 + r50: 6.06 pJ/bit, intercept 17 W

ncu metrics collected: ['dram__bytes_read.sum', 'dram__bytes_write.sum', 'lts__t_bytes.sum']

# E6: NVLink peer copies (GPU 0 -> GPU 1 memory: p2pw = cudaMemcpyPeer, p2pr = GPU 0 kernel reads GPU 1 memory)

| op | pattern | GB/s | GPU0 board W | GPU1 board W | sum vs zero | GPU0 HBM W |
|---|---|---|---|---|---|---|
| p2pw | zero | 780 | 328.4 | 319.4 | +0.0 | 56.5 |
| p2pw | ones | 780 | 342.9 | 328.4 | +23.6 | 56.8 |
| p2pw | c55 | 780 | 333.3 | 330.9 | +16.5 | 56.7 |
| p2pw | alt32 | 780 | 375.8 | 359.6 | +87.6 | 60.1 |
| p2pw | r12 | 780 | 351.6 | 343.1 | +46.9 | 56.3 |
| p2pw | r88 | 780 | 357.3 | 339.4 | +48.9 | 60.0 |
| p2pw | bf16n | 780 | 363.5 | 349.7 | +65.5 | 61.4 |
| p2pw | r50 | 780 | 373.1 | 355.8 | +81.1 | 63.0 |
| p2pr | zero | 781 | 286.5 | 351.2 | +0.0 | 14.1 |
| p2pr | ones | 781 | 293.0 | 365.8 | +21.1 | 14.1 |
| p2pr | c55 | 781 | 294.0 | 357.2 | +13.5 | 14.1 |
| p2pr | alt32 | 781 | 299.1 | 369.9 | +31.3 | 14.1 |
| p2pr | r12 | 781 | 304.6 | 374.9 | +41.7 | 14.0 |
| p2pr | r88 | 781 | 313.6 | 378.3 | +54.2 | 14.1 |
| p2pr | bf16n | 781 | 312.7 | 382.3 | +57.3 | 14.1 |
| p2pr | r50 | 781 | 317.9 | 389.5 | +69.6 | 14.0 |

# E8: heat soak (read zero 120 s, read r12 600 s, read zero 300 s); clock reasons seen: ['0x0'] 

| phase | window | board W | HBM W | GPU C | HBM C | SM MHz |
|---|---|---|---|---|---|---|
| zero0 | first 10 s | 758.7 | 251.4 | 58.1 | 70.2 | 1965 |
| zero0 | last 10 s | 766.5 | 261.7 | 61.9 | 73.3 | 1965 |
| hot | first 10 s | 942.1 | 285.5 | 63.9 | 79.4 | 1965 |
| hot | last 10 s | 941.9 | 296.1 | 63.0 | 79.1 | 1965 |
| zero1 | first 10 s | 762.0 | 252.1 | 59.0 | 71.0 | 1965 |
| zero1 | last 10 s | 764.8 | 261.3 | 60.5 | 72.4 | 1965 |
hot: board W vs GPU temp slope +2.01 W/C over 61-66 C; HBM W vs HBM temp slope +0.22 W/C over 77-83 C
zero1: board W vs GPU temp slope +1.86 W/C over 60-67 C; HBM W vs HBM temp slope +0.29 W/C over 72-80 C

figures in results/fig/toggle_e2368
