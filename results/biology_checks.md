| | Expectation (written before the results) | Operational test | Result | Held |
|---|---|---|---|---|
| E1 | Nucleus-Cytoplasm confusion is the largest single source of error | Nucleus-Cytoplasm is the largest off-diagonal pair (both directions) | Nucleus / Cytoplasm: 224 | yes |
| E2 | Misclassified secretory-pathway proteins mostly land in another secretory class | share of misclassified secretory-pathway proteins that land in another secretory class > 0.5 | 0.64 | yes |
| E3 | Mitochondrion-Plastid confusion exceeds what class sizes predict | observed Mitochondrion<->Plastid errors / expected from class sizes > 1 | ratio 2.71 (13.7 observed, 5.0 expected) | yes |
| E4 | Golgi, Lysosome/Vacuole and Peroxisome have the lowest F1 | the three lowest F1 are exactly Golgi, Lysosome/Vacuole, Peroxisome | Lysosome/Vacuole 0.235, Peroxisome 0.239, Golgi.apparatus 0.433 | yes |
| E5 | Deleting residues 1-30 hurts Mitochondrion, Plastid, Extracellular and ER most | N-specific loss (sens M30 - sens N30) of each of Mitochondrion, Plastid, Extracellular, ER exceeds that of Nucleus and of Cytoplasm | Mitochondrion +0.460, Plastid +0.434, Extracellular +0.278, Golgi.apparatus +0.209, Endoplasmic.reticulum +0.087, Nucleus +0.072, Cell.membrane +0.049, Lysosome/Vacuole +0.026, Peroxisome +0.022, Cytoplasm -0.058 | yes |
| E6 | Peroxisome loses more from the C-terminal than from the N-terminal deletion | Peroxisome: loss after C30 > loss after N30 | C30 0.033 vs N30 0.078 of 30 | no |
| E7 | Attention concentrates on signal peptides and transit peptides | median attention enrichment in SP, MT and CH regions > 1 | SP 3.25 (n=91), MT 7.44 (n=27), CH 2.97 (n=11) | SP yes, MT yes, CH yes |
| E8 | Per-class F1 rises with class size | Spearman rho of per-class F1 against training class size > 0 | rho 0.60, p 0.067 | yes |
