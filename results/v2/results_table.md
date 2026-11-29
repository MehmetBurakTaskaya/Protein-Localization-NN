### HPA, cleaned of homologs of the training data (1473 proteins)

| Model | Exact match | Hit rate | Jaccard | macro-F1 (8 HPA classes) |
|---|---|---|---|---|
| v1: ESM-2 35M, mean | 0.406 ± 0.004 | 0.546 ± 0.002 | 0.473 ± 0.001 | 0.264 ± 0.005 |
| v1: ESM-2 35M, mean + first 30 | 0.408 ± 0.008 | 0.546 ± 0.002 | 0.474 ± 0.004 | 0.275 ± 0.004 |
| v1: ESM-2 35M, attention | 0.407 ± 0.012 | 0.537 ± 0.022 | 0.469 ± 0.017 | 0.258 ± 0.017 |
| v2: 150M, attention (primary) | 0.418 ± 0.013 | 0.559 ± 0.018 | 0.485 ± 0.015 | 0.273 ± 0.015 |
| v2: 150M, mean | 0.408 ± 0.008 | 0.555 ± 0.007 | 0.478 ± 0.008 | 0.262 ± 0.007 |
| v2: 150M, mean + last 10 | 0.397 ± 0.006 | 0.528 ± 0.005 | 0.459 ± 0.005 | 0.261 ± 0.010 |
| v2: 150M, mean, focal loss | 0.418 ± 0.006 | 0.566 ± 0.006 | 0.488 ± 0.006 | 0.269 ± 0.008 |

Paired bootstrap on exact match (2,000 resamples): v2 (c) − v1 (c) +0.011 [-0.003, +0.024]; v2 (c) − v2 (a) +0.010 [-0.003, +0.024].

**Main claim of version 2:** no improvement could be shown.

### HPA, all 1,717 proteins, beside the published values

| Model | Exact match | Jaccard | micro-F1 | macro-F1 |
|---|---|---|---|---|
| v1: ESM-2 35M, attention | 0.419 ± 0.014 | 0.479 ± 0.018 | 0.504 ± 0.021 | 0.282 ± 0.035 |
| v2: 150M, attention (primary) | 0.427 ± 0.010 | 0.492 ± 0.012 | 0.523 ± 0.015 | 0.281 ± 0.012 |
| LAProtT5 (single label, DeepLoc 1.0 data) (published) | 0.45 | 0.52 | 0.56 | 0.43 |
| DeepLoc 2.0, ProtT5 (multi-label) (published) | 0.39 | 0.53 | 0.60 | 0.46 |
| DeepLoc 2.0, ESM-1b (multi-label) (published) | 0.34 | 0.48 | 0.57 | 0.44 |
| DeepLoc 1.0, retrained (single label) (published) | 0.37 | 0.42 | 0.46 | 0.35 |

Exact-match accuracy and per-location MCC are defined without ambiguity. The label set behind the published micro- and macro-F1 is not stated in the paper; here they are computed over the eight HPA columns.

### MCC per location on all HPA proteins

| Model | Cytoplasm | Nucleus | Cell membrane | Mitochondrion | ER | Golgi |
|---|---|---|---|---|---|---|
| v1: ESM-2 35M, attention | 0.22 | 0.37 | 0.26 | 0.42 | 0.12 | 0.18 |
| v2: 150M, attention (primary) | 0.23 | 0.38 | 0.31 | 0.46 | 0.18 | 0.17 |
| LAProtT5 (single label, DeepLoc 1.0 data) (published) | 0.33 | 0.45 | 0.30 | 0.59 | 0.22 | 0.26 |
| DeepLoc 2.0, ProtT5 (multi-label) (published) | 0.36 | 0.44 | 0.36 | 0.56 | 0.17 | 0.31 |
| DeepLoc 2.0, ESM-1b (multi-label) (published) | 0.29 | 0.41 | 0.34 | 0.60 | 0.20 | 0.17 |
| DeepLoc 1.0, retrained (single label) (published) | 0.23 | 0.28 | 0.23 | 0.39 | 0.23 | 0.10 |

### setDeepLoc and setHARD, a second look (both were seen in version 1)

| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |
|---|---|---|---|---|
| v1: ESM-2 35M, attention | 0.771 ± 0.003 | 0.723 ± 0.003 | 0.626 ± 0.013 | 0.571 ± 0.004 |
| v2: 150M, attention (primary) | 0.802 ± 0.004 | 0.761 ± 0.005 | 0.685 ± 0.020 | 0.617 ± 0.007 |
| v2: 150M, mean | 0.792 ± 0.002 | 0.748 ± 0.002 | 0.653 ± 0.011 | 0.616 ± 0.004 |
| v2: 150M, mean + last 10 | 0.778 ± 0.004 | 0.731 ± 0.004 | 0.669 ± 0.012 | 0.584 ± 0.007 |
| v2: 150M, mean, focal loss | 0.792 ± 0.003 | 0.749 ± 0.004 | 0.662 ± 0.004 | 0.607 ± 0.006 |
| DeepLoc 1.0 (published) | 0.7797 | 0.7347 | — | — |
| Light attention, ProtT5 3B (published) | 0.860 | — | — | 0.652 |
