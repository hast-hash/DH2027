| Values | Method | P@1 | P@3 | P@5 | R@5 | R@10 | MRR | nDCG@10 | AUC | Spearman |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | SBERT only (B) | 0.429 [0.214, 0.714] | 0.429 [0.238, 0.619] | 0.414 [0.286, 0.543] | 0.435 [0.263, 0.630] | 0.629 [0.465, 0.799] | 0.610 [0.435, 0.795] | 0.540 [0.425, 0.655] | 0.654 | 0.233 |
| raw | LLM only (G) | 0.500 [0.214, 0.786] | 0.405 [0.238, 0.571] | 0.357 [0.214, 0.500] | 0.233 [0.135, 0.343] | 0.442 [0.285, 0.597] | 0.628 [0.415, 0.832] | 0.472 [0.311, 0.620] | 0.719 | 0.308 |
| raw | TF-IDF only (T) | 0.429 [0.143, 0.714] | 0.262 [0.119, 0.381] | 0.214 [0.114, 0.314] | 0.134 [0.065, 0.205] | 0.220 [0.106, 0.362] | 0.516 [0.288, 0.729] | 0.248 [0.145, 0.345] | 0.519 | 0.049 |
| raw | Proposed: min(G, max(B, T, C, R)) | 0.500 [0.214, 0.786] | 0.381 [0.214, 0.548] | 0.400 [0.257, 0.543] | 0.291 [0.169, 0.415] | 0.537 [0.365, 0.709] | 0.629 [0.410, 0.827] | 0.497 [0.352, 0.626] | 0.735 | 0.331 |
| hub-corrected | SBERT only (B) | 0.357 [0.143, 0.643] | 0.429 [0.238, 0.619] | 0.386 [0.243, 0.529] | 0.261 [0.169, 0.355] | 0.463 [0.288, 0.630] | 0.534 [0.350, 0.732] | 0.438 [0.292, 0.574] | 0.590 | 0.137 |
| hub-corrected | LLM only (G) | 0.429 [0.143, 0.714] | 0.405 [0.238, 0.571] | 0.343 [0.186, 0.486] | 0.237 [0.101, 0.395] | 0.508 [0.344, 0.677] | 0.569 [0.358, 0.774] | 0.477 [0.313, 0.630] | 0.645 | 0.207 |
| hub-corrected | TF-IDF only (T) | 0.357 [0.143, 0.571] | 0.262 [0.119, 0.405] | 0.243 [0.129, 0.357] | 0.140 [0.072, 0.210] | 0.275 [0.158, 0.409] | 0.480 [0.266, 0.688] | 0.278 [0.162, 0.388] | 0.488 | -0.021 |
| hub-corrected | Proposed: min(G, max(B, T, C, R)) | 0.500 [0.214, 0.786] | 0.429 [0.238, 0.595] | 0.371 [0.229, 0.500] | 0.320 [0.164, 0.505] | 0.479 [0.297, 0.661] | 0.631 [0.423, 0.821] | 0.480 [0.301, 0.652] | 0.649 | 0.214 |

KublaPL dataset: 684 Kubla Khan × Paradise Lost IV pairs (18 query passages × 38 candidates). Relevant = human-annotated influence level ≥ 3 (123 pairs); non-relevant = level 2. P@k, R@k, MRR and nDCG@10 are means over the 14 queries with at least one relevant pair; 95% confidence intervals in brackets are percentile bootstrap intervals over queries (2,000 resamples, seed 0). AUC (level ≥ 3 vs level 2) and Spearman's ρ (with the influence level) are computed over all 684 pairs, without intervals. Hub-corrected: similarities double-centred before percentile ranking.
