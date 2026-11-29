| Model | setDeepLoc Q10 | Gorodkin | macro-F1 | setHARD Q10 |
|---|---|---|---|---|
| Baseline: logistic regression on 95 sequence features | 0.587 | 0.499 | 0.435 | 0.431 |
| This project: ESM-2 35M, (b) mean + first-30 mean, MLP (3 seeds, mean ± sd) | 0.761 ± 0.005 | 0.710 ± 0.007 | 0.630 ± 0.002 | 0.540 ± 0.010 |
| DeepLoc 1.0 (2017): 16-network ensemble on PSI-BLAST profiles | 0.7797 | 0.7347 | 0.655 (from its Table 5) | — |
| Light attention on ProtT5, 3B parameters (2021), upper reference | 0.860 ± 0.003 | — | — | 0.652 ± 0.006 |

setDeepLoc: 2,773 test proteins of the DeepLoc dataset (official test flag); the light-attention row was measured on 2,768 of them (exact duplicates removed). setHARD: 490 proteins.

Pass marks fixed before training: primary model Q10 >= 0.750 on setDeepLoc: 0.7608, passed; pooling (a) on setHARD within 0.519-0.579 (published 0.549 for the same frozen model and pooling): 0.5653, passed.
