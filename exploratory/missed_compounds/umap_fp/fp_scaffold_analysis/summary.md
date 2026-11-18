# Do the 23 NEK3 binding consistent FPs fall into 3 buckets?  (read-only analysis, `fp_scaffold_analysis.py`)

FP set = the 23 of `fig_7.ipynb` (14 in Butina 0.6 cluster 0, 8 in cluster 1, 1 in cluster 21). Morgan r2 2048-bit **Tanimoto SIMILARITY**; MCS = RDKit `rdFMCS`, element-compared atoms, any bond order, ring-matches-ring-only, complete rings only, 10 s timeout per pair (none hit it); MCS fraction = MCS atoms / heavy atoms of the smaller molecule. Hierarchical clustering = average linkage on 1 - similarity.

**Answer: yes, three clear buckets, and they are the 0.6 clusters.** With k = 3 both matrices give exactly the 14 / 8 / 1 split (adjusted Rand index 1.0 against the 0.6 clusters); k = 3 has the best silhouette for both (MCS 0.71, Tanimoto 0.52) and there is a large gap in the tree after the third group (see below). Inside the buckets there is only a small-scale spectrum.

| k | silhouette MCS | ARI MCS | silhouette Tanimoto | ARI Tanimoto |
|---|---|---|---|---|
| 2 | 0.44 | 0.16 | 0.34 | 0.16 |
| 3 | **0.71** | **1.00** | **0.52** | **1.00** |
| 4 | 0.69 | 0.64 | 0.38 | 0.94 |
| 5 | 0.54 | 0.58 | 0.30 | 0.62 |
| 6 | 0.63 | 0.49 | 0.32 | 0.52 |

Tree gaps (last merge heights, distance = 1 - similarity): MCS 0.11, 0.12, 0.16, 0.22 | **0.52, 0.62**; Tanimoto 0.36, 0.38, 0.40, 0.45 | **0.76, 0.84**. The last two merges (joining the three groups) are far above the within-group merges, i.e. a clear 3-group gap.

Within / between similarity (median, min-max):

| pair | MCS fraction | Tanimoto similarity |
|---|---|---|
| within cluster 0 | 0.83 (0.69-1.00) | 0.65 (0.53-0.94) |
| within cluster 1 | 0.92 (0.77-1.00) | 0.63 (0.49-0.86) |
| 0 vs 1 | 0.47 (0.41-0.58) | 0.23 (0.20-0.38) |
| 0 vs 21 | 0.50 (0.29-0.75) | 0.20 (0.13-0.32) |
| 1 vs 21 | 0.25 (0.25-0.29) | 0.09 (0.06-0.12) |

Murcko scaffolds: 13 distinct exact scaffolds (11 generic): 9 in cluster 0, 3 in cluster 1, 1 in cluster 21; **no scaffold is shared between clusters**. Within clusters one scaffold dominates (cluster 0: 6 of 14 share the 4-phenyl-2-(morpholinophenylamino)pyrimidine scaffold, the rest differ only by amide/aryl-amide variants; cluster 1: 6 of 8 share the pyrazolo[1,5-b]pyridazinyl-2-anilinopyrimidine scaffold).

MCS over all FPs of a cluster: cluster 0 = 25 atoms (median 33 heavy atoms): 4-aryl-2-anilinopyrimidine with para-morpholinophenyl; cluster 1 = 24 atoms (median 30): methoxy-pyrazolo[1,5-b]pyridazine linked to a 2-anilinopyrimidine; clusters 0 + 1 together share only a 14-atom MCS (the 2-anilino-4-arylpyrimidine core); all 23 share only a benzene ring (6 atoms). Cluster 21 (1 FP, SMDC_1191216) is a benzamide-biaryl, a different chemotype (Tanimoto to the nearest other FP 0.32).

Spectrum: inside cluster 0 the tree splits at MCS distance 0.22 into 9 + 5 (the amide being on the other side of the central phenyl ring: the 0.4 sub-clusters 0 vs 1), and the 0.4 clustering splits cluster 1 into 7 + 1 (SMDC_1191000, a different aniline); so each bucket has a small spectrum of side-chain variants but a shared core.

Caveats: n = 23, cluster 21 has a single FP (a "bucket" of one); MCS settings (any-bond, complete rings, element match) shape the numbers; average linkage and the silhouette depend on the group sizes (14 / 8 / 1); the FPs were selected by the model rule, so this is the structure of the FPs only, not of the whole clusters.

Files: clustermap_mcs_fraction.png, clustermap_tanimoto_similarity.png (row colours: 0.6 cluster lavender 0 / green 1 / blue 21; 0.4 sub-cluster), fp_grid_clustering_order.png (grid in MCS clustering order, each FP's match to its 0.6 cluster's MCS core highlighted; ID, 0.6 and 0.4 id, pIC50), mcs_fraction_matrix.csv, tanimoto_similarity_matrix.csv, silhouette_ARI_by_k.csv, within_between_similarity.csv, murcko_scaffolds_per_cluster.csv, mcs_per_cluster.csv, fp_table.csv.
