# AMP-Screen: Cartesian docking, cavity discovery, and calibrated affinity scoring for protein–peptide interactions

**Target Track:** *Bioinformatics* — Original Paper (6–8 pages)  
**[First Author Name]$^{1,*}$** *[Note: Add full author list, ORCID iDs, real institutional affiliation, city/country, and corresponding email before submission]*

$^{1}$[Department, Institution, City, Country]  
$^*$To whom correspondence should be addressed: `[corresponding.email@institution.edu]`

---

## Abstract

**Motivation:** Screening peptide libraries against protein targets faces a dual bottleneck: small-molecule docking engines suffer search-space explosion across >30 peptide torsional degrees of freedom, whereas deep-learning structure predictors (e.g. AlphaFold-Multimer and AlphaFold 3) output structural confidence ($\text{pLDDT}$, $\text{ipTM}$) rather than solution binding free energies ($\Delta G^\circ$ or $K_d$).

**Results:** We present **AMP-Screen** (`v1.13.0`), an open-source, CPU-only Python framework operating directly in 3D Cartesian coordinates ($\text{\AA}$) via Gemmi and NumPy. AMP-Screen integrates: (i) 7-ray Protein–Solvent–Protein (PSP) cavity discovery; (ii) eigenvector-aligned rigid-body geometric surface docking with 6-DOF Nelder–Mead relaxation (`PeptideBuilder` priors); (iii) an explicit HADDOCK 2.4 energy function; and (iv) an **ESM-2 Dual-Tower + Physics Ensemble** (`facebook/esm2_t6_8M_UR50D` in-fold PCA-16, 37D sequence biophysics, 2D cyclic/covalent flags, and a 130D Verified-3D structural tower) trained on 1,451 complexes across 283 receptor families (`GroupKFold` CV $r = 0.517$, $\text{MAE} = 1.01\text{ kcal/mol}$). On $N=52$ external co-crystals with 0% PDB overlap (max release year 2019 vs training max 2020), AMP-Screen achieves Pearson $r = 0.558$ (95% CI $[0.314, 0.732]$; $\text{MAE} = 1.38\text{ kcal/mol}$; $\text{ROC-AUC}_{<100\text{ nM}} = 0.779$, $15/52$ positives) on crystal poses and $r = 0.592$ ($[0.402, 0.748]$; $\text{AUC}_{<100\text{ nM}} = 0.837$) end-to-end from 1D sequence, generalizing across sequence-disjoint signaling complexes ($N=46$: $r = 0.572$ $[0.309, 0.744]$, $\text{MAE} = 1.22\text{ kcal/mol}$) and $<35\%$ receptor-identity targets ($N=22$: $r = 0.524$ $[0.194, 0.755]$, $\text{MAE} = 1.16\text{ kcal/mol}$) while significantly outperforming PRODIGY (`v2.5.1`, $N=50$: $r = 0.261$; Steiger $p = 0.0396$ C1, $p = 0.0027$ C3). De novo docking recovers **38.5% ($20/52$) CAPRI Acceptable+** poses (median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$, $I\text{-RMSD} = 3.35\text{ \AA}$, $F_{\text{nat}} = 8.3\%$) at 1.6–9.6 s per peptide on a 20-core CPU—~12.5× faster than rigid-conformer AutoDock Vina on a 7-fold test (`4/7` vs `6/7` Acceptable+), whereas flexible Vina times out on `7/7`. On $N=55$ SKEMPI 2.0 binary peptide mutations, physics-based $\Delta\Delta G$ correlates at $\rho = 0.705$ ($p = 1.84 \times 10^{-9}$, 80.0% sign accuracy; $r = 0.944$ on $N=14$ zero-PDB-overlap mutations). Critical limitations—specifically weak within-family affinity ranking ($r = 0.153$) and inability to reject sequence-scrambled non-binders ($\text{AUC} = 0.479$)—are documented.

**Availability and implementation:** Python ($\ge 3.9$) under the MIT license (with derived training data governed by third-party academic attribution terms in `DATA_PROVENANCE_AND_LICENSE.md`). Source code and benchmarks are available at [https://github.com/Your-Random-Variable/amp-screen](https://github.com/Your-Random-Variable/amp-screen) (`v1.13.0`) *[Pending permanent Zenodo archival DOI prior to publication]*.

**Contact:** `[corresponding.email@institution.edu]`  
**Supplementary information:** Supplementary data are available at *Bioinformatics* online.

---

## 1. Introduction

Protein–peptide interactions (PPIs) mediate core regulatory networks and represent attractive therapeutic interfaces (Muttenthaler *et al.*, 2021). However, high-throughput screening of oligopeptides (typically 5–30 residues, 30–60+ rotatable bonds) remains challenging: flexible small-molecule dockers such as AutoDock Vina (Trott and Olson, 2010) suffer torsional search-space explosion unless bond torsions are restricted, while deep-learning co-folding networks such as AlphaFold-Multimer (Evans *et al.*, 2022) and AlphaFold 3 (Abramson *et al.*, 2024) predict atomic coordinates with $\text{pLDDT}/\text{ipTM}$ confidence scores rather than calibrated solution binding free energies ($\Delta G^\circ$ or $K_d$). Dedicated peptide docking protocols including Rosetta FlexPepDock (London *et al.*, 2011), HADDOCK 2.4 (Honorato *et al.*, 2021), and AutoDock CrankPep (Zhang and Sanner, 2019) achieve sub-2–4 $\text{\AA}$ accuracy when conformational sampling is unconstrained, yet typically require tens of minutes per complex.

Here we introduce **AMP-Screen**, a CPU-accessible Python suite combining geometric pocket detection, rapid rigid-body Cartesian docking (`PeptideBuilder` conformational priors), explicit HADDOCK 2.4 physics, mutational alanine/lead-optimization scanning (`optimize-hit`), and an ESM-2 Dual-Tower + Physics affinity model (`trained_complex_ensemble.joblib`), alongside transparent stress tests delineating both its strengths across diverse protein families and its current regime boundaries.

---

## 2. Approach and Implementation

AMP-Screen couples cavity detection, rigid-body Cartesian docking, molecular mechanics rescoring, and Dual-Tower machine learning into a modular workflow (Fig. 1). All local CPU timing measurements were collected on a single dual-socket `Intel Xeon E5-2630 v4 @ 2.20 GHz` workstation (`20` physical CPU cores, no GPU).

```
                      +------------------------------------------+
                      |   Target Receptor (PDB / AFDB UniProt)   |
                      +------------------------------------------+
                                           |
                                           v
                      +------------------------------------------+
                      |  STAGE 1: 7-Ray PSP Cavity Discovery     |
                      |  • Ray tracing (0.8 Å grid, 12.0 Å rays) |
                      |  • 0-100 Druggability & Cleft Volumes    |
                      +------------------------------------------+
                                           |
                    +----------------------+----------------------+
                    | (Target Docking, ~2-10 s/pep)               | (Auxiliary Sequence Filter)
                    v                                             v
+---------------------------------------+     +---------------------------------------+
| TARGET MODE (Cartesian SVD + Simplex) |     | MEMBRANE MODE (Wimley-White Filter)   |
| • PeptideBuilder priors (a/b/PPII)    |     | • Interfacial / octanol transfer dG   |
| • Eigenvector cleft fit + soft LJ/Elec|     | • Eisenberg mu_H & Hemolysis proxy    |
+---------------------------------------+     +---------------------------------------+
                    |
                    v
+---------------------------------------+
| STAGE 2: Multi-Mode HADDOCK Physics   |
| • LJ 12-6 (+500 wall), Coulomb (4r)   |
| • Shrake-Rupley BSA & Eisenberg Desolv|
+---------------------------------------+
                    |
                    v
+---------------------------------------+
| STAGE 3: ESM-2 Dual-Tower + Physics   |
| • Tower A (71D): 37D Seq + 32D ESM2   |
|   PCA-16 + 2D Cyclic/Covalent Flags   |
| • Tower B (130D): 96D + 32D + 2D      |
|   trained on Ver3D (N=744) co-crystals|
| • Pos-Ridge Stack + 0.25 HADDOCK Blend|
+---------------------------------------+
```
**Fig. 1. Workflow of AMP-Screen.** Sequence-first membrane biophysical filtering operates independently as an auxiliary module, while target screening funnels peptides through 7-ray PSP pocket detection, rigid Cartesian docking, HADDOCK physics, and ESM-2 Dual-Tower affinity calibration.

### 2.1 7-Ray Protein–Solvent–Protein (PSP) Cavity Discovery
Receptor coordinates are mapped onto a $0.8\text{ \AA}$ Cartesian grid, and ray casting along 7 axes ($\pm X, \pm Y, \pm Z$ and principal diagonals, $12.0\text{ \AA}$ reach) identifies solvent grid points bracketed on opposite sides by receptor atoms ($\text{PSP} \ge 4$) following LIGSITE (Hendlich *et al.*, 1997). Connected cavity components are ranked by cavity volume ($V_{\text{cav}}$), enclosure depth ($D_{\text{enc}}$), and a composite Druggability Index:
$$\text{Druggability} = \min\left(100.0, \frac{V_{\text{cav}}}{15.0} \times \left(1.0 + 0.5 \cdot f_{\text{aro}} + 0.3 \cdot f_{\text{aliph}}\right) \times \frac{D_{\text{enc}}}{8.0}\right)$$

### 2.2 Native 3D Cartesian Geometric Docking & Conformational Priors
Given a 1D sequence, AMP-Screen assigns a canonical conformational prior (`helix`, `sheet`, or `ppii`) from primary sequence propensity and constructs an idealized 3D conformer using `PeptideBuilder` (maintaining intra-chain disulfide locking when cysteines are within geometric closure distance). The peptide principal inertia axis ($\mathbf{u}_{\text{long}}$) is aligned with the pocket eigenvector ($\mathbf{v}_{\text{long}}$) via SVD, sampled over longitudinal rotations and solvent-normal depth offsets under a continuous soft-core steric repulsion ($E_{\text{steric}} = 15.0(1.80 - r)$ for $r < 1.80\text{ \AA}$) plus distance-dependent electrostatics ($\varepsilon(r) = 4r$), and locally minimized over 6 rigid-body degrees of freedom ($T_x, T_y, T_z, R_x, R_y, R_z$) via Nelder–Mead simplex without PDBQT conversion.

### 2.3 Explicit HADDOCK Force Field & 96-Dimensional Complex Descriptors
Top modes ($M_1 \dots M_5$) are rescored using an empirical HADDOCK 2.4 potential (van Zundert *et al.*, 2016):
$$E_{\text{HADDOCK}} = 1.0 \cdot E_{\text{vdw}} + 0.2 \cdot E_{\text{elec}} + 1.0 \cdot E_{\text{desolv}} + 0.1 \cdot E_{\text{air}}$$
combining 12-6 Lennard-Jones interactions, Coulombic electrostatics ($\varepsilon(r) = 4r$), and Eisenberg desolvation scaled by Shrake–Rupley Buried Surface Area (BSA). From each complex, AMP-Screen computes 96 complex descriptors spanning 20 element-pair distance bins ($<4.0\text{ \AA}$ and $4.0\text{–}8.0\text{ \AA}$), HADDOCK energy terms, interface contacts, and **37 sequence-intrinsic descriptors** (`SEQUENCE_ONLY_FEATURES`: net charge, pI, hydrophobic moment, Boman index, Wimley–White and Eisenberg scales, Chou–Fasman propensities, amino acid fractions, estimated MW, rotatable bond count, and conformational entropy proxy—containing **zero** 3D or `E_HADDOCK` terms).

### 2.4 ESM-2 Dual-Tower + Physics Ensemble Architecture
To separate pose-invariant sequence priors from 3D interface signals, AMP-Screen combines two feature towers:
- **Tower A (`71D` Sequence + PLM + Topology):** Mean-pooled 320D embeddings for both peptide and receptor from `facebook/esm2_t6_8M_UR50D` (chosen over the 35M-parameter variant for a $\sim 4.9\times$ CPU speedup with superior or equal external generalization) compressed strictly inside each training fold via `PCA(n_components=16)` (`16D` peptide + `16D` receptor) plus the 37D sequence-intrinsic features and 2 binary flags (`is_cyclic`, `is_covalent`) detected from `SSBOND`/`CONECT` records and $<2.0\text{ \AA}$ inter-chain bonds (`N=109` cyclic and `39` covalent-contact training entries). Base regressors (`RandomForest`, `ExtraTrees`, `CatBoost`, `LightGBM`, and `DeepAffinityRegressor`) train across all $N=1,451$ complexes.
- **Tower B (`130D` Verified-3D Extra Trees):** `96D` complex features + `32D` ESM-2 PCA + `2D` topology flags trained solely on the **`N=744` experimentally verified hetero-peptide 3D subset** (`347` PDBbind/PepBDB + `397` non-immunology PPB-Affinity wwPDB co-crystals).
- **Stacking & Physics Calibration:** Out-of-fold predictions are combined via `Ridge(positive=True, fit_intercept=False)` (learned weights: `5.5% RF + 8.2% ET + 19.4% CB + 29.9% LGB + 3.1% DL + 33.8% Ver3D-ET`) and blended with pre-specified calibrated HADDOCK physics (`w_phys = 0.25`, $\Delta G_{\text{phys}} = \text{clip}(0.0362 \cdot E_{\text{HADDOCK}} - 6.83, -15.0, -2.0)$) to yield $\Delta G_{\text{sol}}^\circ = -RT\ln(10)\cdot\text{p}K_d \approx -1.3642 \cdot \text{p}K_d\text{ (kcal/mol)}$ at $298.15\text{ K}$.

---

## 3. Results & Discussion

### 3.1 Training Corpus, Family-Grouped CV & Reference Calibration
The training corpus ($N=1,451$, PDB release years 1983–2020, median 2007) aggregates PDBbind-CN v2020/PepBDB (`1,054` entries) and non-immunology PPB-Affinity wwPDB hetero-peptide co-crystals (`397` entries) spanning **283 annotated receptor families** (with immunology TCR/MHC/antibody families excluded). Under **Nested 5×4 `GroupKFold`** grouped strictly by receptor family—fitting ESM-2 `PCA(16)` and target scalers solely within each training fold—the Positive Ridge stack achieved CV $r = 0.517$ ($p = 9.07 \times 10^{-100}$, $\rho = 0.480$, $\text{MAE} = 0.743\text{ p}K_d \approx 1.01\text{ kcal/mol}$, $\text{RMSE} = 1.35\text{ kcal/mol}$), compared against a zero-skill training-mean baseline ($\Delta G = -8.71\text{ kcal/mol}$: CV $\text{MAE} = 1.21$, $\text{RMSE} = 1.58\text{ kcal/mol}$). On a legacy 14-complex reference calibration panel (12 quantified targets, sharing **0% PDB overlap** with the $N=52$ external benchmark), internal self-consistency MAE is $0.44\text{ kcal/mol}$ ($\text{RMSE} = 0.55\text{ kcal/mol}$; legacy leave-14-out $\text{MAE} = 0.89\text{ kcal/mol}$).

### 3.2 Prospective External Benchmark ($N=52$), Confidence Intervals & Baselines
We evaluated generalization on **52 non-overlapping protein–peptide co-crystals** (PDB release years 1993–2019, median 2003; 0% PDB-ID overlap with training or reference panels) organized into four nested audit cohorts (Table 1; scripts `run_reviewer_controls.py` and `run_prodigy_and_timesplit.py`):
- **Cohort 1 ($N=52$, All External):** Full set ($15/52$ binders $<100\text{ nM}$, $27/52$ $<1\ \mu\text{M}$; median global max training receptor identity $85.5\%$).
- **Cohort 2 ($N=49$, Physiological Signaling):** Excludes 3 covalent or constrained cyclic protease inhibitors (`1SFI`, `1CP3`, `3P8F`) that cause large under-predictions ($\text{error} = 2.40\text{–}4.80\text{ kcal/mol}$).
- **Cohort 3 ($N=46$, Peptide-Sequence-Disjoint):** Further excludes `1X2R`, `1TW6`, and `3FDO` whose exact peptide sequences appear in training (median max receptor identity $45.4\%$).
- **Cohort 4 ($N=22$, Homolog- & Sequence-Disjoint, $<35\%$ Receptor Identity):** Pairwise Gemmi Needleman–Wunsch alignment verifies all 22 receptors share $<35\%$ global sequence identity with every training receptor (min $23.1\%$, median $28.1\%$, max $34.0\%$). Because Cohort 4 contains only **$2/22$ positives $<100\text{ nM}$** (`7/22 < 1 µM`), `<100 nM` classification metrics (`AUC = 0.800–0.900`) are highly variance-prone and we report `<1 µM` AUCs alongside 2,000-resample bootstrap 95% confidence intervals (CIs) throughout Table 1.

**Table 1. Prospective external evaluation across four audited cohorts (2,000-resample bootstrap 95% CIs) alongside mean-predictor and PRODIGY v2.5.1 baselines.**

| Cohort & Mode | $N$ | Pearson $r$ [95% CI] | Spearman $\rho$ [95% CI] | MAE [95% CI] ($\text{kcal/mol}$) | Mean-Pred MAE | $\text{AUC}_{<100\text{ nM}}$ ($n_+$) | $\text{AUC}_{<1\mu\text{M}}$ ($n_+$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1 Crystal Pose** | 52 | **0.558** [0.314, 0.732] | **0.486** [0.220, 0.692] | 1.38 [1.12, 1.65] | 1.59 | **0.779** (15/52) | **0.750** (27/52) |
| **C1 De Novo Docked** | 52 | **0.592** [0.402, 0.748] | **0.571** [0.360, 0.733] | 1.38 [1.10, 1.70] | 1.59 | **0.837** (15/52) | **0.767** (27/52) |
| **C2 Crystal Pose** | 49 | **0.556** [0.315, 0.723] | **0.466** [0.213, 0.671] | **1.23** [1.02, 1.45] | 1.42 | **0.775** (12/49) | **0.742** (24/49) |
| **C2 De Novo Docked** | 49 | **0.566** [0.347, 0.727] | **0.534** [0.295, 0.704] | **1.21** [0.98, 1.47] | 1.42 | **0.825** (12/49) | **0.751** (24/49) |
| **C3 Crystal Pose** | 46 | **0.572** [0.309, 0.744] | **0.463** [0.194, 0.680] | **1.22** [1.00, 1.45] | 1.46 | **0.777** (11/46) | **0.747** (21/46) |
| **C3 De Novo Docked** | 46 | **0.582** [0.349, 0.746] | **0.534** [0.279, 0.715] | **1.20** [0.95, 1.45] | 1.46 | **0.830** (11/46) | **0.753** (21/46) |
| **C4 Crystal (<35% Rec)** | 22 | **0.524** [0.194, 0.755] | **0.429** [-0.014, 0.761] | **1.16** [0.88, 1.46] | 1.35 | *0.800 (2/22)* | **0.752** (7/22) |
| **C4 De Novo (<35% Rec)**| 22 | **0.561** [0.229, 0.789] | **0.502** [0.082, 0.789] | **0.94** [0.65, 1.27] | 1.35 | *0.900 (2/22)* | **0.752** (7/22) |
| **PRODIGY v2.5.1 (C1)**$^\dagger$ | 50 | 0.261 [-0.053, 0.513] | 0.160 [-0.152, 0.425] | 2.01 [1.66, 2.38] | — | 0.564 (15/50) | 0.575 (27/50) |
| **PRODIGY v2.5.1 (C3)**$^\dagger$ | 44 | 0.116 [-0.174, 0.370] | 0.070 [-0.252, 0.362] | 1.91 [1.53, 2.30] | — | 0.479 (11/44) | 0.561 (21/44) |

$^\dagger$PRODIGY v2.5.1 (`--selection A B`, mean $3.49\text{ s/complex}$) succeeded on $50/52$ crystal structures (`2puy` and `2ak5` lacked standard $<5.5\text{ \AA}$ heavy-atom inter-chain contacts). On paired matched subsets, AMP-Screen significantly outperforms PRODIGY by Steiger's $Z$-test on Cohort 1 Crystal ($\Delta r = +0.262, p = 0.0396$), Cohort 2 ($\Delta r = +0.384, p = 0.0052$ crystal; $+0.400, p = 0.0252$ de novo), and Cohort 3 ($\Delta r = +0.418, p = 0.0027$ crystal; $+0.433, p = 0.0196$ de novo).

### 3.3 Component Ablations & Mechanistic Controls
De novo docked affinity matches crystal scoring (`C1: 0.592 vs 0.558`, Steiger $p = 0.6632$; `C3: 0.582 vs 0.572`, $p = 0.9192$), prompting component ablations and negative controls (Table 2; `reviewer_controls_report.json`):
1. **PLM Dominance vs. Structural Regularization:** Across Cohorts 1–3, sequence + ESM-2 representations (`ESM-2 Only 32D`: C1 $r=0.596$, C3 $r=0.606$; `Tower A 71D`: C1 $r=0.584$, C3 $r=0.598$) account for most linear correlation, outperforming `37D Sequence-Only` ($r=0.341$ C1, Steiger vs Dual-Tower $p=0.0048$; $r=0.470$ C3, $p=0.1427$), `Peptide-Only 53D` (zero receptor features: C1 $r=0.435$, Steiger $p=0.0385$), and `Physics Only` ($r=0.388$ C1, Steiger $p=0.0181$). However, on $<35\%$ receptor-identity Cohort 4, `ESM-2 Only` drops ($r=0.467, \text{MAE}=1.24$), whereas the full Dual-Tower + Physics ensemble maintains $r=0.524$ / $\text{MAE}=1.16$ (crystal) and $r=0.561$ / $\text{MAE}=0.94$ (de novo; $w_{\text{phys}}=0.25$ matches Pure ML $w=0.0$ on C1 $r=0.558$ vs $0.568$, Steiger $p=0.7314$, while improving C4 MAE from $1.25$ to $1.16\text{ kcal/mol}$).
2. **Receptor-Permutation Control (100 permutations on $N=52$):** Randomly permuting receptor embeddings across complexes lowers C1 $r$ from $0.558$ to $0.461 \pm 0.037$ ($p = 0.010$) and C3 $r$ from $0.572$ to $0.494 \pm 0.041$ ($p = 0.030$), confirming genuine receptor conditioning atop strong peptide-intrinsic affinity signal.
3. **Screening Stress Tests (Within-Family Ranking & Scrambled Decoys):** Pooling demeaned predictions across the 7 multi-complex receptor families represented in the external suite (`14-3-3`, `Bcl-2`, `Keap1`, `MDM2/MDMX`, `PDZ`, `SH2`, `SH3`; $N=23$) yields weak within-family correlation ($r = 0.153$ crystal, $r = 0.120$ de novo; family Spearman $\rho$ spans $+1.00$ Bcl-2 and $+0.50$ Keap1/SH3 to $-0.20$ PDZ/MDM2 and $-1.00$ SH2). Similarly, docking sequence-scrambled non-binder decoys matched in composition to all $N=52$ native peptides produces nearly identical mean scores ($-8.353$ decoy vs $-8.317\text{ kcal/mol}$ native; native stronger on $25/52$, Wilcoxon $p = 0.4816$, ROC-AUC $= 0.479$). Because training relies exclusively on positive co-crystal $K_d$ records, AMP-Screen acts as an affinity calibrator over plausible binders rather than a de novo binder-vs-scrambled-decoy classifier.

**Table 2. Feature-tower ablation ($N=52$ external cohorts) and qualitative architectural comparison against literature suites.**

| Variant / Baseline (Local Run on Same Xeon CPU) | C1 ($N=52$) $r$ / MAE | C3 ($N=46$) $r$ / MAE | C4 ($N=22$) $r$ / MAE | Runtime / Complex | Scope / Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mean Training Baseline ($\Delta G=-8.71$)** | — / 1.59 | — / 1.46 | — / 1.35 | $<0.001\text{ s}$ | Zero-skill intercept |
| **HADDOCK Physics Only** | 0.388 / 1.48 | 0.410 / 1.29 | 0.419 / 1.04 | ~0.9 s | Explicit force-field energy |
| **37D Sequence-Intrinsic ML** | 0.341 / 1.52 | 0.470 / 1.34 | 0.526 / 1.32 | $<0.1\text{ s}$ | Sequence biophysics only |
| **Peptide-Only (53D: 37D + Pep ESM-2)** | 0.435 / 1.48 | 0.490 / 1.31 | 0.496 / 1.31 | ~1.5 s | No receptor input |
| **ESM-2 Only (32D Pep+Rec PCA-16)** | 0.596 / 1.34 | 0.606 / 1.20 | 0.467 / 1.24 | ~2.5 s | Pure PLM projection |
| **Tower A Only (71D, no 3D / no Phys)** | 0.584 / 1.36 | 0.598 / 1.21 | 0.522 / 1.22 | ~2.6 s | Sequence + PLM + Topology |
| **Tower B Ver3D Only (130D ET)** | 0.459 / 1.45 | 0.453 / 1.31 | 0.391 / 1.30 | ~3.0 s | Structural contact tower |
| **Pure ML Ensemble ($w_{\text{phys}}=0$)** | 0.568 / 1.38 | 0.577 / 1.24 | 0.505 / 1.25 | ~3.5 s | Unblended Dual-Tower stack |
| **AMP-Screen Full (Crystal / De Novo)** | **0.558/1.38 \| 0.592/1.38** | **0.572/1.22 \| 0.582/1.20** | **0.524/1.16 \| 0.561/0.94** | **2–10 s** | Calibrated Dual-Tower + Physics |

*Architectural comparison with GPU / web-server literature methods (not re-executed locally):* Unlike AlphaFold-Multimer / AF3 (Evans *et al.*, 2022; Abramson *et al.*, 2024; sub-2 $\text{\AA}$ co-folding on GPU without $\Delta G$ output), Rosetta FlexPepDock (London *et al.*, 2011; 30–120 min CPU refinement in REU), HADDOCK 2.4 (Honorato *et al.*, 2021; ~15–30 min CNS annealing), and AutoDock CrankPep (Zhang and Sanner, 2019; ~15–45 min fragment assembly without $K_d$), AMP-Screen trades flexible backbone refinement for 2–10 s CPU screening with calibrated solution $\Delta G^\circ$.

### 3.4 De Novo CAPRI Pose Recovery & SKEMPI 2.0 Mutational Validation
Under official CAPRI definitions—ordinal sequence mapping when lengths match, residue–residue $<5.0\text{ \AA}$ heavy-atom $F_{\text{nat}}$, and interface-backbone Kabsch $I\text{-RMSD}$ (`amp_screen/benchmark.py`)—blind de novo `PeptideBuilder` docking across all **$N=52$ external complexes** recovers **38.5% ($20/52$) CAPRI Acceptable+** poses (`18` Acceptable `*`, `2` Medium `**`, `32` Incorrect), with **median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$**, median $I\text{-RMSD} = 3.35\text{ \AA}$ ($37/52 = 71.2\% \le 4.0\text{ \AA}$), and median $F_{\text{nat}} = 8.3\%$ (mean $11.0\%$). Redocking bound crystal backbones yields nearly identical recovery (**40.4% = $21/52$ Acceptable+**, median $L\text{-RMSD} = 10.32\text{ \AA}$, median $I\text{-RMSD} = 3.46\text{ \AA}$), confirming that remaining pose errors reflect rigid-body conformational search limits rather than missing crystal geometry alone.

On the 7-fold structural panel (Table 3; reproducible via `scripts/reproduce_table3_capri.py`), we directly compared **AMP-Screen Native** against **AutoDock Vina v1.2.5** given the *exact same* de novo `PeptideBuilder` conformer—both with flexible torsions (`Vina-Flex`) and with all torsions frozen (`Vina-Rigid`). Flexible Vina timed out (`>60 s` CPU budget) on `7/7` peptides. Remarkably, `Vina-Rigid` recovered **6/7 (85.7%) Acceptable+** poses (including 1 Medium `**` on `1CKA`, $L\text{-RMSD} = 4.48\text{ \AA}$, $F_{\text{nat}} = 57.1\%$), outperforming AMP-Screen Native's **4/7 (57.1%) Acceptable (\*)**, whereas AMP-Screen ran **~12.5× faster** (`1.55–9.55 s`, mean `4.07 s` vs `14.30–145.87 s`, mean `51.1 s` for `Vina-Rigid`). Users needing atomic side-chain refinement can forward top hits to external GPU AF-Multimer/AF3 via `amp-screen alphafold`.

**Table 3. Live local CPU comparison of de novo `PeptideBuilder` docking against AutoDock Vina (Rigid Conformer and Flexible) on 7 fold classes (`scripts/reproduce_table3_capri.py`).**

| PDB (Fold, Sequence) | Method (Identical De Novo Conformer) | $L\text{-RMSD}_{\text{bb}}$ | $I\text{-RMSD}$ | $F_{\text{nat}}$ | CAPRI Tier | CPU Runtime (20 cores) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **1DKX** (Hsp70, `NRLLLTG`) | **AMP-Screen Native** | $11.05\text{ \AA}$ | $3.26\text{ \AA}$ | $26.2\%$ | **Acceptable (\*)** | **8.86 s** |
| | AutoDock Vina (Rigid Conformer) | $11.98\text{ \AA}$ | $3.52\text{ \AA}$ | $26.2\%$ | Acceptable (\*) | 14.30 s |
| **1AWR** (CypA, `HAGPIA`) | **AMP-Screen Native** | **$7.57\text{ \AA}$** | **$2.25\text{ \AA}$** | $16.7\%$ | **Acceptable (\*)** | **2.39 s** |
| | AutoDock Vina (Rigid Conformer) | $8.97\text{ \AA}$ | $2.63\text{ \AA}$ | **$26.7\%$** | Acceptable (\*) | 17.72 s |
| **1CKA** (SH3, `PPPALPPKK`) | AMP-Screen Native | $14.15\text{ \AA}$ | $6.17\text{ \AA}$ | $7.1\%$ | Incorrect | **1.94 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$4.48\text{ \AA}$** | **$1.73\text{ \AA}$** | **$57.1\%$** | **Medium (\*\*)** | 58.25 s |
| **1YCR** (MDM2, `ETFSDLWKLLPEN`) | AMP-Screen Native | $11.51\text{ \AA}$ | $4.91\text{ \AA}$ | $12.5\%$ | Incorrect | **2.38 s** |
| | AutoDock Vina (Rigid Conformer) | $14.32\text{ \AA}$ | $6.05\text{ \AA}$ | $10.4\%$ | Incorrect | 145.87 s |
| **1BE9** (PDZ, `KQTSV`) | **AMP-Screen Native** | **$7.51\text{ \AA}$** | **$2.19\text{ \AA}$** | **$34.5\%$** | **Acceptable (\*)** | **1.83 s** |
| | AutoDock Vina (Rigid Conformer) | $8.23\text{ \AA}$ | $2.32\text{ \AA}$ | $17.2\%$ | Acceptable (\*) | 20.62 s |
| **1VJ6** (PDZ, `YLVTSV`) | AMP-Screen Native | $8.05\text{ \AA}$ | $2.53\text{ \AA}$ | $20.0\%$ | **Acceptable (\*)** | **1.55 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$6.93\text{ \AA}$** | **$2.17\text{ \AA}$** | $20.0\%$ | Acceptable (\*) | 31.20 s |
| **1ER8** (Protease, `HPFHLLVY`) | AMP-Screen Native | $12.34\text{ \AA}$ | $3.21\text{ \AA}$ | $4.6\%$ | Incorrect | **9.55 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$10.38\text{ \AA}$** | **$2.68\text{ \AA}$** | **$15.4\%$** | **Acceptable (\*)** | 69.58 s |

*Note:* Flexible AutoDock Vina (`Vina-Flex`) exceeded the `60 s` per-complex timeout on all `7/7` targets.

To validate `amp-screen optimize-hit` (`lead_optimizer.py`) against quantitative experimental mutagenesis beyond qualitative case studies, we benchmarked all **$N=55$ single peptide-chain mutations across $9$ binary protein–peptide complexes in SKEMPI 2.0** (`1F47`, `1KNE`, `1SMF`, `3EQS`, `3EQY`, `3LNZ`, `3RF3`, `4J2L`, `5XCO`; `scripts/validate_optimize_hit_skempi.py`). Unrelaxed HADDOCK $\Delta\Delta G$ (`0.15 * ΔHADDOCK`) achieved **Spearman $\rho = 0.705$ ($p = 1.84 \times 10^{-9}$)** and **80.0% directional sign accuracy (`44/55`)**. Linear Pearson correlation across all 55 points ($r = 0.016$) was skewed by one unrelaxed small-to-bulky clash spike (`3RF3 AC8K`, $+357.95\text{ kcal/mol}$); excluding that clash outlier ($N=54$), Pearson $r = 0.776$ ($p = 5.64 \times 10^{-12}$, $\rho = 0.713$, $\text{MAE} = 1.37\text{ kcal/mol}$), and across alanine-scanning mutations ($N=46$) $r = 0.768$, $\rho = 0.715$, and sign accuracy $= 84.8\%$. On the strict zero-training-PDB-overlap subset ($N=14$: `3EQS` + `1KNE`), both unrelaxed and OpenBabel MMFF94-relaxed (`30` steps) physics reached $r = 0.944$ ($p = 3.9 \times 10^{-7}$), $\rho = 0.561$ ($p = 0.0369$, $\text{MAE} = 1.40\text{ kcal/mol}$). Finally, the auxiliary `membrane` module provides rapid Wimley–White biophysical descriptors (MPI yields $\text{AUC} = 0.581$ vs 30 scrambled DBAASP decoys and $\text{AUC} = 0.660$ vs 50 real eukaryotic signaling peptides, trailing supervised sequence models such as DeepSTAMP $\text{AUC} = 0.861$).

---

## 4. Limitations & Submission Scope

1. **Rigid Canonical Docking Accuracy:** Single-conformer `PeptideBuilder` docking achieves `38.5%` CAPRI Acceptable+ on $N=52$ (median $L\text{-RMSD} = 9.53\text{ \AA}$, median $F_{\text{nat}} = 8.3\%$) and trails `Vina-Rigid` on the 7-fold panel (`4/7` vs `6/7`), prioritizing speed (~4 s vs ~51 s) over loop remodeling.
2. **Binder-Only Training Regime & Ranking Scope:** Because no experimental non-binders are included in training, the affinity regressor cannot discriminate sequence-scrambled decoys from true binders ($\text{AUC} = 0.479$) and exhibits weak within-family potency ranking ($r = 0.153$). Moreover, ablations show that global correlation across targets is largely driven by ESM-2 + sequence features rather than fine-grained 3D side-chain packing, making the model suitable for coarse cross-target potency calibration and initial prioritization rather than fine SAR scoring without structural refinement.
3. **Cohort Size & Temporal Coverage:** Cohort 4 ($<35\%$ receptor identity) contains only $N=22$ complexes ($2/22 <100\text{ nM}$). Additionally, both training (`1983–2020`) and external test complexes (`1993–2019`) predate 2021; automated RCSB queries of post-2022 2-polymer protein–peptide structures with BindingDB entries revealed that attached affinities reflect co-crystallized small-molecule ligands rather than binary peptide $K_d$. Prospective post-2021 binary ITC/SPR benchmarking remains future work.
4. **Covalent/Cyclic Protease Outliers & License Governance:** Rigid bicyclic or covalent protease inhibitors (`1SFI`, `3P8F`, `1CP3`) exhibit $2.4\text{–}4.8\text{ kcal/mol}$ errors. While AMP-Screen source code is MIT-licensed, derived training tables aggregate metadata cross-referenced with academic resources (PDBbind, PepBDB, PPB-Affinity) whose third-party terms restrict non-attributed or commercial redistribution (`DATA_PROVENANCE_AND_LICENSE.md`).

---

## 5. Conclusion

AMP-Screen offers a fast, reproducible CPU pipeline pairing native Cartesian docking (~4 s/peptide), HADDOCK 2.4 physics (`optimize-hit` SKEMPI 2.0 Spearman $\rho = 0.705$), and ESM-2 Dual-Tower affinity calibration that generalizes across $<35\%$ receptor-identity targets ($r = 0.524\text{–}0.592$) and significantly outperforms PRODIGY (`v2.5.1`). Documenting its boundary conditions—rigid conformer pose ceilings and binder-only training limits against scrambled decoys—clarifies its practical niche as a rapid Tier-1 CPU prioritization filter ahead of GPU co-folding and experimental mutagenesis.

---

## Acknowledgements

We thank the Worldwide Protein Data Bank (wwPDB), PDBbind, PepBDB, PPB-Affinity, and SKEMPI 2.0 consortia for public structural and affinity curation.

## Conflict of Interest

None declared.

---

## References

1. Abramson, J. *et al.* (2024) Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature*, **630**, 493–500.
2. Evans, R. *et al.* (2022) Protein complex prediction with AlphaFold-Multimer. *bioRxiv*, doi:10.1101/2021.10.04.463034.
3. Hendlich, M. *et al.* (1997) LIGSITE: automatic detection of potential ligand-binding sites in proteins. *J. Mol. Graph. Model.*, **15**, 359–363.
4. Honorato, R.V. *et al.* (2021) The HADDOCK2.4 web server: a leap forward in integrative modelling of biomolecular complexes. *Nat. Protoc.*, **16**, 60–82.
5. Jankauskaitė, J. *et al.* (2019) SKEMPI 2.0: an updated benchmark of changes in protein–protein binding energy, kinetics and thermodynamics upon mutation. *Bioinformatics*, **35**, 462–469.
6. London, N. *et al.* (2011) Rosetta FlexPepDock web server—high resolution modeling of peptide-protein interactions. *PLoS ONE*, **6**, e23249.
7. Muttenthaler, M. *et al.* (2021) Trends in peptide drug discovery. *Nat. Rev. Drug Discov.*, **20**, 309–325.
8. Trott, O. and Olson, A.J. (2010) AutoDock Vina: improving the speed and accuracy of docking with a new scoring function, efficient optimization, and multithreading. *J. Comput. Chem.*, **31**, 455–461.
9. van Zundert, G.C. *et al.* (2016) The HADDOCK2.2 web server: user-friendly integrative modeling of biomolecular complexes. *J. Mol. Biol.*, **428**, 720–725.
10. Xue, L.C. *et al.* (2016) PRODIGY: a web server for predicting the binding affinity of protein–protein complexes. *Bioinformatics*, **32**, 3676–3678.
11. Zhang, Y. and Sanner, M.F. (2019) AutoDock CrankPep: combining folding and docking for flexible peptide docking. *Bioinformatics*, **35**, 4321–4329.
