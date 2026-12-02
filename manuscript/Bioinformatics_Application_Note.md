# PepGroove: CPU-Only Rigid-Conformer Groove Docking and Cross-Target Binding Free-Energy Estimation for Protein–Peptide Complexes

**Ankur Singh$^{*}$**  
`[Department, Institution, City, Country]` · ORCID: `[add]` · $^*$Corresponding author: `ankur.singh.res@gmail.com`

---

## Abstract

Estimating how tightly a short peptide binds a protein usually requires either flexible docking that takes minutes to hours per complex, or GPU co-folding models that report structural confidence rather than binding free energies. We present **PepGroove (`v1.14.0`)**, an open-source, CPU-only Python package that combines LIGSITE-style cavity detection, rigid-conformer groove docking of a sequence-built peptide, a HADDOCK-inspired energy function, and a dual-tower ensemble (ESM-2 embeddings with sequence descriptors, plus a 3D contact tower) that estimates $\Delta G^\circ$ across targets. Trained on 1,451 protein–peptide complexes from 283 receptor families, the ensemble reaches an out-of-fold Pearson $r = 0.517$ and $\text{MAE} = 1.01\text{ kcal/mol}$ (training-mean baseline: $1.22$) under receptor-family-grouped cross-validation. On 52 held-out co-crystals released 1993–2019, scoring end-to-end from the peptide sequence gives $r = 0.592$ (95% CI $0.402\text{–}0.748$; receptor-family cluster CI $0.385\text{–}0.745$) and $\text{MAE} = 1.38\text{ kcal/mol}$ (mean-predictor baseline: $1.59$). Ablations show that most of this signal comes from ESM-2 representations and peptide sequence: an ESM-2-only model reaches $r = 0.596$ ($r = 0.513$ in grouped CV), a peptide-only model reaches $r = 0.435$, and permuting receptor ESM-2 plus 3D features lowers external correlation to $r = 0.351 \pm 0.090$ ($p = 0.008$). Site-directed rigid-body docking recovers CAPRI Acceptable-or-better poses for $38.5\%$ ($20/52$) of complexes (median $F_{\text{nat}} = 8.3\%$, median $\text{DockQ} = 0.252$, $53.8\%$ with $\text{DockQ} \ge 0.23$) in $1.3\text{–}8.0\text{ s}$ per peptide on a 20-core CPU—about $6.2\times$ faster than rigid-conformer AutoDock Vina on a seven-complex development set (`mean 3.02 s` vs `18.78 s`), but with lower success (`4/7` vs `6/7`). The model does not reliably rank peptides within a target ($r = 0.153$ external, $\rho = 0.288$ training OOF) and cannot reject composition-matched scrambled decoys ($\text{AUC} = 0.479$) or cross-target mismatches ($\text{AUC} = 0.499$). It is therefore intended as a cross-target potency estimator for plausible binders, not as a binder/non-binder filter.

**Keywords:** protein–peptide docking; binding free energy; ESM-2; cavity detection; SKEMPI; point-mutation scanning

---

## 1. Introduction

Protein–peptide interactions mediate signalling through SH3, PDZ, SH2, WW, 14-3-3, Keap1, MDM2, and BH3-binding grooves and represent an expanding class of therapeutic interfaces (Muttenthaler *et al.*, 2021; London *et al.*, 2010). Public structural and thermodynamic resources, including PDBbind (Liu *et al.*, 2017), PepBDB (Wen *et al.*, 2019), PPB-Affinity (Liu *et al.*, 2024), and SKEMPI 2.0 (Jankauskaitė *et al.*, 2019), support data-driven affinity models, but practical screening of peptides ($5\text{–}35$ residues, roughly $30\text{–}60$ rotatable bonds) on commodity CPUs remains difficult. Small-molecule dockers such as AutoDock Vina (Trott and Olson, 2010; Eberhardt *et al.*, 2021), Vinardo (Quiroga and Villarreal, 2016), and GNINA (McNutt *et al.*, 2021) face a combinatorial torsional search space unless internal peptide degrees of freedom are frozen. Dedicated peptide protocols—including Rosetta FlexPepDock (Raveh *et al.*, 2010), HADDOCK 2.4 (Dominguez *et al.*, 2003; Honorato *et al.*, 2021), AutoDock CrankPep (Zhang and Sanner, 2019), CABS-dock (Kurcinski *et al.*, 2015), and HDOCK (Yan *et al.*, 2020)—refine interfaces in greater detail at substantially higher runtime cost (typically minutes to hours per complex), whereas modern co-folding networks such as AlphaFold-Multimer (Evans *et al.*, 2021), AlphaFold 3 (Abramson *et al.*, 2024), and Boltz-2 (Passaro *et al.*, 2025) typically require GPU hardware (and AlphaFold models report $\text{ipTM}/\text{pLDDT}$ confidence rather than calibrated $\Delta G^\circ$).

PepGroove occupies a narrow niche: a fast, local, CPU-only pipeline that places a sequence-built peptide in a groove and returns a cross-target $\Delta G^\circ$ estimate with uncertainty intervals. We report its performance alongside controls showing what drives its predictions and where it fails.

---

## 2. Methods and Software Architecture

### 2.1 Cavity Detection and Groove Docking
Receptors (local PDB/mmCIF, RCSB PDB, or AlphaFold DB) are cleaned and standardized with Gemmi (Wojdyr, 2022) onto a **`1.8 Å`** Cartesian probe grid (`detect_surface_cavities`). Solvent grid points in the surface shell ($2.5\text{–}6.2\text{ Å}$ from heavy receptor atoms) are evaluated via seven directional rays ($\pm X, \pm Y, \pm Z$ and four diagonals, $9.5\text{ \AA}$ reach, projection threshold $>0.60$) following LIGSITE (Hendlich *et al.*, 1997). Grid points bracketed on opposite directions ($\text{PSP} \ge 2$, falling back to $\text{PSP} \ge 1$ for shallow grooves) are clustered with `DBSCAN` ($\varepsilon = 2.5\text{ \AA}$, `min_samples = 6`) and ranked by a $0\text{–}100$ druggability score combining cavity volume ($0\text{–}40$, saturated at $800\text{ \AA}^3$), mean enclosure depth ($0\text{–}35$), and hydrophobic lining fraction ($0\text{–}25$).

Given a peptide sequence, a canonical conformational prior (`helix`, `sheet`, or `ppii` when proline fraction $\ge 20\%$) is assigned from Chou–Fasman rules (`predict_secondary_structure_propensity`), and an idealized conformer is built with `PeptideBuilder` (Tien *et al.*, 2013), preserving intra-chain disulfides when cysteines are within geometric closure distance. The conformer's principal inertia axis is aligned to the pocket eigenvector by SVD in forward and reverse orientations (`num_rotations = 36`, `num_depths = 6`), sampled under a soft-core steric term ($15.0\cdot(1.80 - r)$ for $r < 1.80\text{ \AA}$) and distance-dependent electrostatics ($\varepsilon(r) = 4r$). Six rigid-body degrees of freedom are minimized with Nelder–Mead simplex, and the top five modes are rescored with the energy function below. Internal peptide torsions are never optimized; this is the primary source of the pose-accuracy ceiling reported in Results.

*Benchmark search-box protocol & blind pocket recall:* In both the $N=52$ external benchmark (`scripts/benchmark_n52_docking_and_scoring.py`) and Table 3 (`scripts/reproduce_table3_capri.py`), docking searched a local box centered at the native crystal peptide centroid (**site-directed groove docking**, not blind Top-1 pocket selection). To quantify blind cavity discovery independently, we evaluated `detect_surface_cavities` across all 52 external receptors without peptide coordinates: the Top-1 LIGSITE centroid fell within $\le 8\text{ \AA}$ ($\le 10\text{ \AA}$) of the native peptide centroid in only **`9.6%` (`15.4%`)** of targets (median centroid offset `20.60 Å`, mean interface-residue recall `0.476`), whereas the Top-5 pockets reached **`25.0%` (`42.3%`)** within `8 Å` (`10 Å`; median offset `10.93 Å`) while covering **`93.1%`** of native receptor interface residues. Blind discovery without prior site knowledge therefore requires multi-pocket scanning (`--blind-docking`).

### 2.2 Energy Function
Poses are scored with a HADDOCK-inspired united-atom potential (`pepgroove/physics_engine.py`):
$$E = 1.0\cdot E_{\text{vdw}} + 0.2\cdot E_{\text{elec}} + 1.0\cdot E_{\text{desolv}} + 0.1\cdot E_{\text{AIR}}$$
$E_{\text{vdw}}$ is a capped 12-6 Lennard-Jones term (pair contributions clipped to $[-2.0, +500.0]\text{ kcal/mol}$, $r_{\text{eff}} = \max(r, 1.0\text{ \AA})$, $C^2$ quintic switch across $9.0\text{–}12.0\text{ \AA}$); $E_{\text{elec}}$ is Coulombic with distance-dependent dielectric $\varepsilon(r) = 4r$ (clipped per pair to $\pm 150\text{ kcal/mol}$); $E_{\text{desolv}}$ multiplies Eisenberg atomic solvation parameters by $\Delta\text{SASA}$ computed on a **96-point Fibonacci sphere** via Shrake–Rupley; and $E_{\text{AIR}}$ is an optional flat-bottom restraint ($3.5\text{ \AA}$ upper bound) toward user- or pocket-supplied receptor residues (`pocket_residues=None` $\Rightarrow E_{\text{AIR}} = 0$ in all external benchmarks, so zero native contact information leaks into scoring). This function omits solvent screening and bond/torsion mechanics and should not be conflated with full CNS/OPLS HADDOCK 2.4 energies. The linear heuristic $\Delta G_{\text{phys}} = \text{clip}(0.0362\cdot E - 6.83, -15, -2)\text{ kcal/mol}$ was fixed from legacy calibration on a 14-complex reference panel sharing 0% PDB overlap with the $N=52$ external test set.

### 2.3 Training Corpus & Assay Noise Floor
The corpus contains $N = 1,451$ complexes (wwPDB release years 1983–2020, median 2007) across 283 `receptor_family` labels: 1,054 entries from PDBbind-CN v2020/PepBDB spanning 52 curated domain-family annotations (Liu *et al.*, 2017; Wen *et al.*, 2019), plus 397 non-immunology heteromeric entries from PPB-Affinity (Liu *et al.*, 2024; TCR/MHC/antibody complexes excluded), whose `receptor_family` tags derive from keyword-rule domain assignment falling back to truncated receptor names. It includes 109 cyclic (`< 2.5 Å` S–S or `< 2.2 Å` head-to-tail) and 39 covalent-contact (`< 2.05 Å` inter-chain) complexes. Labels ($K_d$, $K_i$, or $\text{IC}_{50}$) convert to $\Delta G^\circ = -RT\ln(10)\cdot\text{p}K_d \approx -1.3642\cdot\text{p}K_d\text{ kcal/mol}$ at $298.15\text{ K}$. Mixing heterogeneous assays ($K_d$, $K_i$, $\text{IC}_{50}$) across literature sources imposes an intrinsic error floor: replicate $K_d$ scatter averages $\sim 0.4\text{–}0.5\text{ kcal/mol}$ (Kastritis *et al.*, 2011), while mixing minimally curated $\text{IC}_{50}/K_i$ assays introduces $>0.3$ log-unit ($\sim 0.41\text{ kcal/mol}$) discrepancies on roughly $65\%$ of matched pairs and $>1.0$ log-unit ($1.36\text{ kcal/mol}$) shifts on $27\%$ (Landrum and Riniker, 2024). Across the 1,451 rows, **411 verified heteromeric entries** (`verified_hetero_peptide_3d`) have exact crystallographic 3D descriptors computed directly from cached wwPDB coordinates, while **333 additional `verified_hetero_peptide_3d` entries** and **707 `pdbbind_original` entries** (`1,040` total) pair deterministic sequence descriptors with seeded empirical interface priors (`feature_derivation` tracked in `training_set_source_manifest.csv`).

### 2.4 Dual-Tower Affinity Model
- **Tower A (`71D`, $N = 1,451$):** 37 strictly sequence-intrinsic descriptors (`SEQUENCE_ONLY_FEATURES`: charge, pI, hydrophobic moment, Wimley–White/Eisenberg scales [Wimley and White, 1996; Eisenberg *et al.*, 1982], Boman index, Chou–Fasman propensities, MW, rotatable bonds, conformational entropy; verified to contain **zero** 3D or `haddock_per_mw` terms), $16\text{D} + 16\text{D}$ PCA projections of mean-pooled 320D `facebook/esm2_t6_8M_UR50D` (Lin *et al.*, 2023) peptide and receptor embeddings, and two structural topology flags (`cyclic`, `covalent`). PCA transformers and target-centering scalers are fitted strictly inside each training fold.
- **Tower B (`130D`, $N = 744$):** Appends 59 3D complex descriptors (`96D` minus `37D`: 20 RF-Score element-pair counts [Ballester and Mitchell, 2010] within $d \le 4.0\text{ \AA}$ and $4.0 < d \le 8.0\text{ \AA}$ normalized by peptide heavy-atom count, 10 energy/BSA/contact terms, and 29 ratio/packing descriptors) and trains one `ExtraTreesRegressor` exclusively on `ver3d_mask` (`N = 744`) inside each training fold.

Five Tower A regressors (`RandomForest`, `ExtraTrees`, `CatBoost`, `LightGBM`, residual MLP `DeepAffinityRegressor`) and Tower B (`ver3d_et`) generate strictly outer-fold OOF predictions (with Tower B evaluated on outer-fold 96D vectors for all validation rows). Non-negative `Ridge` (`alpha = 20.0`, `positive=True`, `fit_intercept=False`) learns simplex weights (`LightGBM 29.9%`, `CatBoost 19.4%`, `ExtraTrees 8.2%`, `RandomForest 5.5%`, `MLP 3.1%`, `Tower B 33.8%`), blended with $\Delta G_{\text{phys}}$ using a fixed pre-specified weight `w_phys = 0.25` (selected as a heuristic prior before external benchmarking, rather than tuned on the 52 test complexes).

### 2.5 Point-Mutation Scanning (`optimize-hit`)
Mutant side chains are superimposed onto wild-type backbone (`N, CA, C`) coordinates, a **12-angle $\chi_1$ rotamer scan** ($30^\circ$ steps around $C_\alpha\text{–}C_\beta$ minimizing local steric clash against receptor and neighboring peptide heavy atoms) resolves acute placement overlaps in `mutate_peptide_residue`, and $\Delta\Delta G_{\text{pred}} = \text{clip}(0.15\cdot\Delta E, -6.0, +6.0)\text{ kcal/mol}$.

### 2.6 Evaluation Protocol & Statistical Controls
The held-out set comprises **52 co-crystals** (wwPDB release years 1993–2019, median 2003; **0% PDB-ID overlap** with training or reference panels); it is therefore a zero-overlap held-out benchmark rather than a temporally prospective post-training test. We report: **Cohort 1 ($N = 52$)** all complexes (median max global receptor sequence identity to training: `85.5%`); **Cohort 3 ($N = 46$)** excluding three peptide-sequence overlaps (`1X2R`, `1TW6`, `3FDO`) and three covalent/bicyclic protease outliers (`1SFI`, `1CP3`, `3P8F`; median receptor identity `45.4%`); and **Cohort 4 ($N = 22$)** retaining only receptors strictly $<35\%$ global Needleman–Wunsch identity to every training receptor (min `23.1%`, median `28.1%`, max `34.0%`). Cohort 2 ($N = 49$, excluding only the three protease outliers `1SFI`, `1CP3`, `3P8F`) is reported alongside in `BENCHMARKS.md`. Confidence intervals are computed via 2,000-resample **complex bootstrap** and **receptor-family cluster bootstrap** (`33` biological domain clusters on C1, `31` on C3, `19` on C4). Dependent Pearson correlations are compared via Steiger's $Z$-test with **Holm–Bonferroni correction** (`9` pre-specified pairwise comparisons). All local timings were measured on a dual-socket `Intel Xeon E5-2630 v4 @ 2.20 GHz` (`20` cores, no GPU).

---

## 3. Results

### 3.1 Family-Grouped Cross-Validation
Under outer folds of Nested $5\times 4$ `GroupKFold` across 283 receptor families ($N = 1,451$), the full stacked ML ensemble (`train_ml_model.py`) reaches $r = 0.517$, $\rho = 0.480$, $\text{MAE} = 1.01\text{ kcal/mol}$ ($0.743\text{ p}K_d$), and $\text{RMSE} = 1.35\text{ kcal/mol}$ ($0.992\text{ p}K_d$), compared against the fold-wise training-mean predictor (`-8.71 kcal/mol`: $\text{MAE} = 1.22$, $\text{RMSE} = 1.59\text{ kcal/mol}$).

### 3.2 Held-Out External Evaluation

**Table 1. External evaluation (`N=52`) with 2,000-resample complex and receptor-family cluster 95% bootstrap CIs.**

| Cohort & Mode | $N$ (Clusters) | Pearson $r$ [Complex CI \| Cluster CI] | MAE ($\text{kcal/mol}$) [Complex CI] | Mean-Pred MAE | $\text{AUC}_{<1\mu\text{M}}$ ($n_+$) [Complex CI] | $\text{AUC}_{<100\text{nM}}$ ($n_+$) [Complex CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1 Crystal** | 52 (33) | **0.558** [0.314, 0.732 \| 0.269, 0.746] | 1.38 [1.12, 1.65] | 1.59 | **0.750** (27/52) [0.598, 0.871] | **0.779** (15/52) [0.615, 0.909] |
| **C1 De Novo** | 52 (33) | **0.592** [0.402, 0.748 \| 0.385, 0.745] | 1.38 [1.10, 1.70] | 1.59 | **0.767** (27/52) [0.623, 0.887] | **0.837** (15/52) [0.711, 0.936] |
| **C3 Crystal** | 46 (31) | **0.572** [0.309, 0.744 \| 0.281, 0.758] | **1.22** [1.00, 1.45] | 1.46 | **0.747** (21/46) [0.584, 0.877] | **0.777** (11/46) [0.589, 0.925] |
| **C3 De Novo** | 46 (31) | **0.582** [0.349, 0.746 \| 0.367, 0.735] | **1.20** [0.95, 1.45] | 1.46 | **0.753** (21/46) [0.595, 0.884] | **0.830** (11/46) [0.678, 0.951] |
| **C4 Crystal** | 22 (19) | **0.524** [0.194, 0.755 \| 0.162, 0.795] | **1.16** [0.88, 1.46] | 1.35 | **0.752** (7/22) [0.516, 0.952] | *Omitted ($n_+=2/22$)* |
| **C4 De Novo** | 22 (19) | **0.561** [0.229, 0.789 \| 0.229, 0.789] | **0.94** [0.65, 1.27] | 1.35 | **0.752** (7/22) [0.470, 0.971] | *Omitted ($n_+=2/22$)* |

Cohort 4 contains only $2/22$ binders below $100\text{ nM}$, so sub-$100\text{ nM}$ AUC is omitted for C4. Note that mean-predictor and PepGroove MAE intervals overlap on C1 and C3, whereas end-to-end sequence-based and crystal-pose scoring are statistically indistinguishable (Steiger $p_{\text{raw}} = 0.663$, $p_{\text{Holm}} = 1.0$ on C1; $p_{\text{raw}} = 0.919$, $p_{\text{Holm}} = 1.0$ on C3).

### 3.3 What Drives the Predictions (Grouped-CV & External Ablations)

**Table 2. Feature-block ablations on both external held-out cohorts and 1,451-complex `GroupKFold` CV (`r / MAE` in kcal/mol).**

| Model / Ablation | Grouped CV ($N=1,451$) | C1 ($N=52$) | C3 ($N=46$) | C4 ($N=22$) |
| :--- | :---: | :---: | :---: | :---: |
| **Mean training baseline** | $-0.157$ / $1.22$ | — / $1.59$ | — / $1.46$ | — / $1.35$ |
| **HADDOCK-inspired physics only** | $0.051$ / $1.26$ | $0.388$ / $1.48$ | $0.410$ / $1.29$ | $0.419$ / $1.04$ |
| **37D sequence descriptors only** | $0.409$ / $1.08$ | $0.341$ / $1.52$ | $0.470$ / $1.34$ | $0.526$ / $1.32$ |
| **Peptide-only (37D + peptide ESM-2)** | $0.436$ / $1.06$ | $0.435$ / $1.48$ | $0.490$ / $1.31$ | $0.496$ / $1.31$ |
| **ESM-2 only (32D peptide + receptor PCA)** | $0.513$ / **$1.01$** | **$0.596$** / **$1.34$** | **$0.606$** / **$1.20$** | $0.467$ / $1.24$ |
| **Tower A only (71D, no 3D / no physics)** | $0.505$ / $1.02$ | $0.584$ / $1.36$ | $0.598$ / $1.21$ | $0.522$ / $1.22$ |
| **Tower B only (130D Ver3D ET)** | $0.503$ / $1.04$ | $0.459$ / $1.45$ | $0.453$ / $1.31$ | $0.391$ / $1.30$ |
| **Pure ML stack ($w_{\text{phys}} = 0$)** | **$0.521$** / $1.02$ | $0.568$ / $1.38$ | $0.577$ / $1.24$ | $0.505$ / $1.25$ |
| **Full ensemble ($w_{\text{phys}} = 0.25$), crystal** | $0.441$ / $1.04$ | $0.558$ / $1.38$ | $0.572$ / $1.22$ | $0.524$ / $1.16$ |
| **Full ensemble ($w_{\text{phys}} = 0.25$), de novo** | — | $0.592$ / $1.38$ | $0.582$ / $1.20$ | **$0.561$** / **$0.94$** |

Three mechanistic findings emerge:
1. **ESM-2 & sequence dominance:** Both on `GroupKFold` CV (`N = 1,451`) and on C1/C3 external targets, ESM-2 PCA embeddings alone (`r = 0.513` CV, `0.596` C1, `0.606` C3) match or exceed the full 3D ensemble (Full vs ESM-2-only Steiger $p_{\text{raw}} = 0.366$ C1, $0.495$ C3, $0.583$ C4; all $p_{\text{Holm}} = 1.0$). Notice that blending `w_phys = 0.25` lowers overall `GroupKFold` CV (`r = 0.521 -> 0.441`) across the 1,451 training rows—consistent with `1,040` training entries using prior-imputed HADDOCK values—while improving MAE on homolog-disjoint C4 (`1.25 -> 1.16` crystal, `0.94` de novo).
2. **Moderate receptor conditioning on C1/C3, absent on C4:** In 1,000-permutation tests on the production ensemble, shuffling receptor ESM-2 embeddings lowers C1 $r$ from `0.557` to `0.452 ± 0.040` ($p = 0.003$) and C3 from `0.571` to `0.489 ± 0.041` ($p = 0.020$); shuffling both receptor ESM-2 and 3D/HADDOCK features drops C1 to `0.351 ± 0.090` ($p = 0.008$) and C3 to `0.377 ± 0.093` ($p = 0.016$). On C4 ($N = 22$ `<35%` identity), however, neither permutation test reaches significance (`0.486 ± 0.050, p = 0.237` for Rec-ESM2; `0.301 ± 0.152, p = 0.079` for Rec-ESM2+3D) and the receptor-free 37D model ($r = 0.526$) matches the full crystal model ($r = 0.524$).
3. **PRODIGY v2.5.1 Baseline (Crystal & De Novo):** PRODIGY v2.5.1 (Xue *et al.*, 2016; Vangone and Bonvin, 2015) succeeded on $50/52$ crystal structures (`2PUY` and `2AK5` lacked `< 5.5 Å` standard heavy-atom contacts; mean `3.49 s/complex`) and $50/52$ de novo docked poses. On matched pairs, PRODIGY crystal scoring yields C1 $r = 0.261$ ($[-0.053, 0.513]$, $\text{MAE} = 2.01$) and C3 $r = 0.116$ ($[-0.174, 0.370]$, $\text{MAE} = 1.91$), while PRODIGY on de novo poses yields C1 $r = 0.025$ ($\text{MAE} = 2.81$) and C3 $r = -0.118$ ($\text{MAE} = 2.55$). PepGroove significantly outperforms PRODIGY under Holm-corrected Steiger tests on C3 Crystal ($\Delta r = +0.418, p_{\text{raw}} = 0.0027, p_{\text{Holm}} = 0.0219$), C1 De Novo ($\Delta r = +0.539, p_{\text{raw}} = 0.0043, p_{\text{Holm}} = 0.0304$), and C3 De Novo ($\Delta r = +0.667, p_{\text{raw}} = 0.0019, p_{\text{Holm}} = 0.0171$), though C1 Crystal fails Holm correction ($p_{\text{raw}} = 0.0396, p_{\text{Holm}} = 0.238$), and PRODIGY was parameterized for rigid protein–protein interfaces rather than short flexible peptides.

### 3.4 Docking Accuracy and Speed
Under official CAPRI criteria (Janin *et al.*, 2003: High $F_{\text{nat}} \ge 0.5$ & $L\text{-RMSD}\le 1.0$ or $I\text{-RMSD}\le 1.0$; Medium $F_{\text{nat}} \ge 0.3$ & $L\text{-RMSD}\le 5.0$ or $I\text{-RMSD}\le 2.0$; Acceptable $F_{\text{nat}} \ge 0.1$ & $L\text{-RMSD}\le 10.0$ or $I\text{-RMSD}\le 4.0$, with ordinal residue correspondence when lengths match) and DockQ (Basu and Wallner, 2016), site-directed de novo docking across the 52 external complexes recovers CAPRI Acceptable+ poses for **`38.5%` (`20/52`: `18` Acceptable, `2` Medium)** and $\text{DockQ} \ge 0.23$ for **`53.8%` (`28/52`)**. Median $\text{DockQ}$ is **`0.252`**, median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$, median $I\text{-RMSD} = 3.35\text{ \AA}$, and median $F_{\text{nat}} = 8.3\%$; the median pose falls below the $F_{\text{nat}} \ge 0.10$ CAPRI Acceptable cutoff. Redocking bound crystal backbones yields `40.4%` (`21/52`, median $\text{DockQ} = 0.219$, median $L\text{-RMSD}_{\text{bb}} = 10.32\text{ \AA}$), showing that accuracy is capped primarily by rigid-body/local-orientation search limits and non-canonical conformations.

**Table 3. Live 7-complex development comparison (`scripts/reproduce_table3_capri.py`) on identical de novo `PeptideBuilder` conformers and identical search boxes (`center` = native peptide centroid, `box = clip(span + 12 Å, 20, 30 Å)`, Vina `--exhaustiveness 8 --cpu 8`, 60 s timeout).**

| PDB (Peptide) | PepGroove ($I$-RMSD · $F_{\text{nat}}$ · Tier · Time) | Vina Rigid Conformer | Vina Flexible (60 s cap) |
| :--- | :---: | :---: | :---: |
| **1DKX** (`NRLLLTG`, 7 aa) | 3.26 Å · 26.2% · Acceptable · **7.95 s** | 3.52 Å · 26.2% · Acceptable · 16.28 s | Timeout (>60 s) |
| **1AWR** (`HAGPIA`, 6 aa) | 2.25 Å · 16.7% · Acceptable · **1.64 s** | 2.63 Å · 26.7% · Acceptable · 9.42 s | **0.97 Å · 93.3% · High (\*\*\*)** · 37.61 s |
| **1CKA** (`PPPALPPKK`, 9 aa) | 6.17 Å · 7.1% · Incorrect · **1.47 s** | **1.73 Å · 57.1% · Medium (\*\*)** · 16.12 s | Timeout (>60 s) |
| **1YCR** (`ETFSDLWKLLPEN`, 13 aa) | 4.91 Å · 12.5% · Incorrect · **1.74 s** | 6.05 Å · 10.4% · Incorrect · 50.42 s | Timeout (>60 s) |
| **1BE9** (`KQTSV`, 5 aa) | **2.19 Å · 34.5% · Acceptable** · **1.49 s** | 2.32 Å · 17.2% · Acceptable · 7.76 s | 2.81 Å · 31.0% · Acceptable · 50.86 s |
| **1VJ6** (`YLVTSV`, 6 aa) | 2.53 Å · 20.0% · Acceptable · **1.34 s** | 2.17 Å · 20.0% · Acceptable · 10.95 s | Timeout (>60 s) |
| **1ER8** (`HPFHLLVY`, 8 aa) | 3.21 Å · 4.6% · Incorrect · **5.51 s** | **2.68 Å · 15.4% · Acceptable** · 20.54 s | Timeout (>60 s) |
| **Summary** | **4/7 Acceptable+ · mean 3.02 s** | **6/7 Acceptable+ · mean 18.78 s** | **2/7 finished (5/7 timeout)** |

PepGroove runs $6.2\times$ faster on average (`2.0×–29.0×`) than rigid-conformer AutoDock Vina, but recovers fewer Acceptable+ poses (`4/7` vs `6/7`). Flexible Vina achieves `High (***)` on short 6-mer `1AWR` in `37.61 s` and `Acceptable (*)` on 5-mer `1BE9` in `50.86 s`, yet times out above `60 s` on all five `>= 6–13` aa peptides (`1VJ6` 6-mer, `1DKX`, `1CKA`, `1YCR`, `1ER8`).

### 3.5 Negative Boundary Tests
Two controls define strict usage boundaries for the affinity estimator:
1. **Within-family ranking:** Pooling demeaned predictions across the seven multi-complex external families (`14-3-3`, `Bcl-2`, `Keap1`, `MDM2/MDMX`, `PDZ`, `SH2`, `SH3`; $N = 23$) gives $r = 0.153$ (crystal) and $r = 0.120$ (de novo); in training `GroupKFold` OOF predictions across 91 families with $n \ge 2$ (`n = 1,259`), pooled demeaned correlation is $r = 0.289$, $\rho = 0.288$ (mean per-family $\rho = 0.179$).
2. **Decoys:** Composition-matched sequence-scrambled peptides docked to all 52 receptors score `-8.353` (decoy) vs `-8.317 kcal/mol` (native; Wilcoxon $p = 0.4816$, $\text{AUC} = 0.479$), and pairing native receptors with shifted non-cognate peptides from the same panel gives $\text{AUC} = 0.499$. Trained solely on bound experimental $K_d$ complexes without negative decoys, PepGroove does not separate binders from non-binders.

### 3.6 Point-Mutation Scanning (SKEMPI 2.0)
On all **$N = 55$ single peptide-chain mutations** across the **9 binary protein–peptide complexes** in SKEMPI 2.0 (`1F47`, `1KNE`, `1SMF`, `3EQS`, `3EQY`, `3LNZ`, `3RF3`, `4J2L`, `5XCO`; selected a priori because receptor+peptide map unambiguously 1:1 without TCR-pMHC multi-interface confounding), PepGroove `v1.14.0` (`12-angle χ1` scan + `[-6, +6]` clamp) achieves Pearson **`r = 0.391`** ($p = 0.00318$, complex-cluster 95% CI `[0.200, 0.878]`), Spearman **`ρ = 0.674`** ($p = 1.73 \times 10^{-8}$, cluster CI `[0.500, 0.767]`), `MAE = 1.413 kcal/mol`, and directional sign accuracy **`81.8%` (`45/55`)**. The $\chi_1$ scan and clamp resolve the catastrophic `+357.95 kcal/mol` clash spike observed on unrelaxed `3RF3 AC8K` in `v1.13.0` (`r = 0.016`). On the 46 alanine substitutions (`6` PDBs), correlation improves to **`r = 0.768`** ($p = 4.71 \times 10^{-10}$, cluster CI `[0.469, 0.916]`), **$\rho = 0.715$** (cluster CI `[0.522, 0.817]`), `sign_acc = 84.8%`; on the `N = 14` zero-training-PDB-overlap subset (`3EQS` + `1KNE`), $r = 0.918$ ($p = 3.77 \times 10^{-6}$), $\rho = 0.526$ ($p = 0.0534$, `MAE = 1.376 kcal/mol`). Against trivial controls across $N = 55$, however: (i) predicting the majority class (destabilizing) gives `85.5%` sign accuracy, exceeding `81.8%`; (ii) `-0.025 * ΔBSA` achieves higher linear correlation ($r = 0.651$, $\text{MAE} = 1.179$, cluster CI `[0.451, 0.800]`) with lower rank correlation ($\rho = 0.608$); and (iii) side-chain volume change `0.015 * |ΔV|` (Zamyatnin, 1972) yields $r = 0.572$, $\rho = 0.451$. PepGroove's physics term outperforms both geometric proxies in rank order on alanine scanning ($\rho = 0.715$ vs `0.587` and `0.497`), while residual non-Ala side-chain clashes still cap linear $r$.

---

## 4. Discussion and Limitations

PepGroove shows that a lightweight CPU pipeline provides rough cross-target $\Delta G^\circ$ estimation in seconds per complex, improving on mean-predictor errors by `~0.2 kcal/mol` on held-out targets and outperforming PRODIGY on sequence-disjoint signaling complexes. Equally, our ablation and negative controls prevent overclaiming: (i) global cross-target predictive signal comes overwhelmingly from ESM-2 sequence embeddings (`r = 0.596` C1, `0.513` CV), not 3D atomic coordinates (`0.459` C1); (ii) receptor conditioning holds on C1/C3 (`p = 0.003–0.020`) but vanishes on `<35%` receptor-identity C4 ($p = 0.079\text{–}0.237$); and (iii) crystal and docked poses yield identical global affinity accuracy (`p = 0.663–0.919`). The rigid docking engine's main utility is rapid `~3–8 s` groove placement for downstream filtering and MAE stabilization via physics blending on novel receptors (`1.25 -> 0.94 kcal/mol` de novo C4), rather than high-resolution pose refinement.

**Limitations:**
1. Rigid single-conformer docking caps site-directed CAPRI Acceptable+ recovery at `38.5%` (median $F_{\text{nat}} = 8.3\%$) and trails rigid-conformer AutoDock Vina on the 7-fold test (`4/7` vs `6/7`); blind Top-1 LIGSITE cavity selection recovers only `9.6%` (`<= 8 Å`) of peptide centroids, requiring multi-pocket scanning (`--blind-docking`).
2. Binder-only training fails to reject sequence-scrambled decoys (`AUC = 0.479`) or mismatched targets (`AUC = 0.499`), and shows weak within-family potency ranking ($r = 0.153$ external; $\rho = 0.288$ training OOF). PepGroove must not be used for within-target lead ranking or binder/non-binder classification.
3. C4 ($N = 22$, `19` clusters) has only 2 sub-100 nM positives, and both training (`1983–2020`) and external (`1993–2019`) complexes predate 2021; automated RCSB queries of post-2022 2-polymer entries with BindingDB affinities showed attached small-molecule ligands rather than binary peptide-only $K_d$. Prospective post-2022 evaluation and comparison against GPU peptide-aware predictors such as Boltz-2 remain future work.
4. Rigid cyclic/covalent protease inhibitors (`1SFI`, `1CP3`, `3P8F`) exhibit `2.40–4.80 kcal/mol` under-prediction errors.
5. Heterogeneous training labels ($K_d$, $K_i$, $\text{IC}_{50}$) impose an assay noise ceiling ($\sim 0.4\text{–}1.3\text{ kcal/mol}$).
6. Mutation scanning (`optimize-hit`) is evaluated across $N = 55$ mutations clustered inside only 9 binary SKEMPI complexes without all-atom receptor backbone relaxation or comparison to Rosetta/FoldX $\Delta\Delta G$.

---

## 5. Data and Software Availability

Source code (`v1.14.0`, MIT license) and pre-trained ensemble weights are available at [https://github.com/Your-Random-Variable/amp-screen](https://github.com/Your-Random-Variable/amp-screen) (`pip install pepgroove` / `pip install git+https://github.com/Your-Random-Variable/amp-screen.git`; backwards-compatible `amp_screen` / `amp-screen` aliases preserved; permanent Zenodo archive DOI pending release). Benchmarks and statistical controls are fully reproducible via `scripts/benchmark_n52_docking_and_scoring.py`, `scripts/run_pepgroove_v140_validation.py`, `scripts/reproduce_table3_capri.py`, and `scripts/validate_optimize_hit_skempi.py`. Derived training descriptor tables (`pepgroove/data/pdbbind_peptide_affinity_dataset.csv`) include public wwPDB coordinates (CC0), primary literature binding measurements, and metadata cross-referenced with PDBbind, PepBDB, and PPB-Affinity under their respective academic attribution and non-commercial redistribution terms documented in `DATA_PROVENANCE_AND_LICENSE.md`.

---

## Acknowledgements & Competing Interests

We thank the wwPDB, PDBbind, PepBDB, PPB-Affinity, and SKEMPI 2.0 consortia for public curation. Author: Ankur Singh, `[Department, Institution, City, Country]`, ORCID `[add]`, `ankur.singh.res@gmail.com`. Competing interests: none declared.

---

## References

1. Muttenthaler, M.; King, G. F.; Adams, D. J.; Alewood, P. F. Trends in Peptide Drug Discovery. *Nat. Rev. Drug Discov.* 2021, 20, 309–325.
2. London, N.; Movshovitz-Attias, D.; Schueler-Furman, O. The Structural Basis of Peptide–Protein Binding Strategies. *Structure* 2010, 18, 188–199.
3. Liu, Z.; Su, M.; Han, L.; Liu, J.; Yang, Q.; Li, Y.; Wang, R. Forging the Basis for Developing Protein–Ligand Interaction Scoring Functions. *Acc. Chem. Res.* 2017, 50, 302–309.
4. Wen, Z.; He, J.; Tao, H.; Huang, S.-Y. PepBDB: A Comprehensive Structural Database of Biological Peptide–Protein Interactions. *Bioinformatics* 2019, 35, 175–177.
5. Liu, H.; Chen, P.; Zhai, X.; Huo, K.; Zhou, S.; Han, L.; Fan, G. PPB-Affinity: Protein–Protein Binding Affinity Dataset for AI-Driven Drug Discovery. *Sci. Data* 2024, 11, 1316.
6. Jankauskaitė, J.; Jiménez-García, B.; Dapkūnas, J.; Fernández-Recio, J.; Moal, I. H. SKEMPI 2.0: An Updated Benchmark of Changes in Protein–Protein Binding Energy, Kinetics and Thermodynamics upon Mutation. *Bioinformatics* 2019, 35, 462–469.
7. Trott, O.; Olson, A. J. AutoDock Vina: Improving the Speed and Accuracy of Docking with a New Scoring Function, Efficient Optimization, and Multithreading. *J. Comput. Chem.* 2010, 31, 455–461.
8. Eberhardt, J.; Santos-Martins, D.; Tillack, A. F.; Forli, S. AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. *J. Chem. Inf. Model.* 2021, 61, 3891–3898.
9. Quiroga, R.; Villarreal, M. A. Vinardo: A Scoring Function Based on AutoDock Vina Improves Scoring, Docking, and Virtual Screening. *PLoS One* 2016, 11, e0155183.
10. McNutt, A. T.; Francoeur, P.; Aggarwal, R.; *et al.* GNINA 1.0: Molecular Docking with Deep Learning. *J. Cheminform.* 2021, 13, 43.
11. Raveh, B.; London, N.; Schueler-Furman, O. Sub-Angstrom Modeling of Complexes between Flexible Peptides and Globular Proteins. *Proteins* 2010, 78, 2029–2040.
12. Dominguez, C.; Boelens, R.; Bonvin, A. M. J. J. HADDOCK: A Protein–Protein Docking Approach Based on Biochemical or Biophysical Information. *J. Am. Chem. Soc.* 2003, 125, 1731–1737.
13. Honorato, R. V.; Koukos, P. I.; Jiménez-García, B.; *et al.* Structural Biology in the Clouds: The WeNMR-EOSC Ecosystem. *Front. Mol. Biosci.* 2021, 8, 729513.
14. Zhang, Y.; Sanner, M. F. AutoDock CrankPep: Combining Folding and Docking to Predict Protein–Peptide Complexes. *Bioinformatics* 2019, 35, 5121–5127.
15. Kurcinski, M.; Jamroz, M.; Blaszczyk, M.; Kolinski, A.; Kmiecik, S. CABS-dock Web Server for the Flexible Docking of Peptides to Proteins without Prior Knowledge of the Binding Site. *Nucleic Acids Res.* 2015, 43, W419–W424.
16. Yan, Y.; Tao, H.; He, J.; Huang, S.-Y. The HDOCK Server for Integrated Protein–Protein Docking. *Nat. Protoc.* 2020, 15, 1829–1852.
17. Jumper, J.; Evans, R.; Pritzel, A.; *et al.* Highly Accurate Protein Structure Prediction with AlphaFold. *Nature* 2021, 596, 583–589.
18. Evans, R.; O'Neill, M.; Pritzel, A.; *et al.* Protein Complex Prediction with AlphaFold-Multimer. *bioRxiv* 2021, DOI: `10.1101/2021.10.04.463034`.
19. Abramson, J.; Adler, J.; Dunger, J.; *et al.* Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3. *Nature* 2024, 630, 493–500.
20. Passaro, S.; Corso, G.; Wohlwend, J.; *et al.* Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction. *bioRxiv* 2025, DOI: `10.1101/2025.06.14.659707`.
21. Lin, Z.; Akin, H.; Rao, R.; *et al.* Evolutionary-Scale Prediction of Atomic-Level Protein Structure with a Language Model. *Science* 2023, 379, 1123–1130.
22. Wojdyr, M. GEMMI: A Library for Structural Biology. *J. Open Source Softw.* 2022, 7, 4200.
23. Hendlich, M.; Rippmann, F.; Barnickel, G. LIGSITE: Automatic and Efficient Detection of Potential Small Molecule-Binding Sites in Proteins. *J. Mol. Graph. Model.* 1997, 15, 359–363.
24. Tien, M. Z.; Sydykova, D. K.; Meyer, A. G.; Wilke, C. O. PeptideBuilder: A Simple Python Library to Generate Model Peptides. *PeerJ* 2013, 1, e80.
25. Wimley, W. C.; White, S. H. Experimentally Determined Hydrophobicity Scale for Proteins at Membrane Interfaces. *Nat. Struct. Biol.* 1996, 3, 842–848.
26. Eisenberg, D.; Weiss, R. M.; Terwilliger, T. C. The Helical Hydrophobic Moment: A Measure of the Amphiphilicity of a Helix. *Nature* 1982, 299, 371–374.
27. Ballester, P. J.; Mitchell, J. B. O. A Machine Learning Approach to Predicting Protein–Ligand Binding Affinity with Applications to Molecular Docking. *Bioinformatics* 2010, 26, 1169–1175.
28. Janin, J.; Henrick, K.; Moult, J.; *et al.* CAPRI: A Critical Assessment of PRedicted Interactions. *Proteins* 2003, 52, 2–9.
29. Basu, S.; Wallner, B. DockQ: A Quality Measure for Protein–Protein Docking Models. *PLoS One* 2016, 11, e0161879.
30. Xue, L. C.; Rodrigues, J. P. G. L. M.; Kastritis, P. L.; Bonvin, A. M. J. J.; Vangone, A. PRODIGY: A Web Server for Predicting the Binding Affinity of Protein–Protein Complexes. *Bioinformatics* 2016, 32, 3676–3678.
31. Vangone, A.; Bonvin, A. M. J. J. Contacts-Based Prediction of Binding Affinity in Protein–Protein Complexes. *eLife* 2015, 4, e07454.
32. Kastritis, P. L.; Moal, I. H.; Hwang, H.; *et al.* A Structure-Based Benchmark for Protein–Protein Binding Affinity. *Protein Sci.* 2011, 20, 482–491.
33. Landrum, G. A.; Riniker, S. Combining IC50 or Ki Values from Different Sources Is a Source of Significant Noise. *J. Chem. Inf. Model.* 2024, 64, 1560–1567, DOI: `10.1021/acs.jcim.4c00049`.
34. Zamyatnin, A. A. Protein Volume in Solution. *Prog. Biophys. Mol. Biol.* 1972, 24, 107–123.
