## main

| engine | modeled tok/s, 8B on H100 | measured tok/s, CPU | mean running | peak KV held / live | prompt tokens computed | computed per generated | preemptions |
|:---|---:|---:|---:|---:|---:|---:|---:|
| static batching | 1,448 (1.00x) | 403 (1.00x) | 10 | 30.5k / 13.0k | 42.3k + 17.1k padding | 5.10 | 0 |
| continuous, contiguous KV | 4,698 (3.24x) | 1,086 (2.69x) | 31 | 32.4k / 13.8k | 42.3k | 2.17 | 0 |
| continuous, paged KV | 6,698 (4.63x) | 1,066 (2.65x) | 54 | 32.7k / 31.5k | 43.9k | 2.22 | 9 |
| paged + prefix cache | 8,367 (5.78x) | 1,080 (2.68x) | 66 | 31.2k / 29.3k | 24.5k | 1.68 | 0 |
| paged + prefix cache, eager publish | 9,510 (6.57x) | 1,262 (3.13x) | 69 | 19.2k / 18.3k | 7.0k | 1.19 | 0 |
| paged + group fork | 9,643 (6.66x) | 1,264 (3.14x) | 69 | 19.2k / 18.4k | 5.3k | 1.14 | 0 |

## gather

| bucket slack | KV blocks gathered (per layer) | relative | measured tok/s, CPU |
|:---|---:|---:|---:|
| none (pad to longest) | 0.89M | 1.00 | 940 |
| 1.3 | 0.79M | 0.89 | 1,161 |
| 1.1 | 0.70M | 0.78 | 1,211 |

## group_sweep

| G | prompt tokens per completion | peak KV held | mean running | modeled speedup | CPU speedup |
|:---|---:|---:|---:|---:|---:|
| 1 | 162 → 162 | 32.5k → 32.5k | 49 → 49 | 1.00x | 1.05x |
| 2 | 165 → 82 | 32.7k → 32.0k | 50 → 56 | 1.19x | 1.04x |
| 4 | 159 → 39 | 32.6k → 22.8k | 48 → 57 | 1.33x | 1.11x |
| 8 | 161 → 20 | 32.7k → 18.3k | 50 → 57 | 1.33x | 1.18x |
| 16 | 168 → 10 | 32.7k → 16.3k | 50 → 58 | 1.38x | 1.38x |

## memory_sweep

| KV pool | static | contiguous | paged | paged + fork | fork + prefix cache |
|:---|---:|---:|---:|---:|---:|
| 8k | 480 (3, 0) | 1,692 (10, 0) | 3,374 (22, 87) | 4,017 (27, 176) | 4,948 (32, 229) |
| 16k | 725 (5, 0) | 2,967 (19, 0) | 5,009 (35, 37) | 7,155 (49, 29) | 7,476 (51, 36) |
| 32k | 1,288 (9, 0) | 4,646 (31, 0) | 6,585 (52, 9) | 9,153 (64, 0) | 9,153 (64, 0) |
| 64k | 1,963 (16, 0) | 6,147 (45, 0) | 7,130 (60, 0) | 9,153 (64, 0) | 9,153 (64, 0) |
| 400k | 4,130 (65, 0) | 7,130 (60, 0) | 7,130 (60, 0) | 9,153 (64, 0) | 9,153 (64, 0) |

## dispersion

| sigma | static: share of compute on padding or finished rows | contiguous vs static (modeled) | paged vs static (modeled) | paged vs static (CPU) |
|:---|---:|---:|---:|---:|
| 0.0 | 22% | 1.40x | 2.65x | 1.20x |
| 0.4 | 48% | 2.60x | 2.72x | 2.16x |
| 0.8 | 59% | 2.79x | 3.38x | 1.76x |
| 1.2 | 58% | 2.90x | 3.74x | 2.87x |

## poisson

| load | engine | first token p50 | group done p50 | group done p90 |
|:---|---:|---:|---:|---:|
| 50% | static batching | 6106 ms | 8.04 s | 14.84 s |
| 50% | continuous, contiguous KV | 31 ms | 2.52 s | 3.61 s |
| 50% | continuous, paged KV | 31 ms | 2.54 s | 3.61 s |
| 50% | paged + group fork | 10 ms | 2.25 s | 3.26 s |
| 90% | static batching | 8218 ms | 10.77 s | 18.30 s |
| 90% | continuous, contiguous KV | 142 ms | 2.79 s | 3.88 s |
| 90% | continuous, paged KV | 32 ms | 2.79 s | 4.12 s |
| 90% | paged + group fork | 10 ms | 2.33 s | 3.40 s |
| any | longest completion of each group, run alone |  | 2.14 s | 3.07 s |
