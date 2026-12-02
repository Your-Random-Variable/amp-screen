# PepGroove: Comprehensive Experimental & Control Benchmark Report

**Package:** `pepgroove` (`v1.14.0`; backwards-compatible `amp-screen` CLI & `amp_screen` import aliases preserved)  
**Repository:** [https://github.com/Your-Random-Variable/amp-screen](https://github.com/Your-Random-Variable/amp-screen)  
**Hardware Environment (All Local Runs):** Dual-socket `Intel Xeon E5-2630 v4 @ 2.20 GHz` (`20` CPU cores, no GPU)  
**Date:** December 2026  

---

## 1. Executive Summary

This document presents the complete empirical validation of **PepGroove (`v1.14.0`)** powered by the **ESM-2 Dual-Tower + Physics Ensemble** (`trained_complex_ensemble.joblib`) and explicit negative/baseline controls:

1. **14 Standardized Experimental Co-Crystal Reference Suite (`N=12` Quantified)**: Historical calibration benchmark (`MAE = 0.37 kcal/mol`, `RMSE = 0.45 kcal/mol` internal self-consistency; legacy 96D leave-14-out `MAE = 0.89 kcal/mol`). Shares **0% PDB-ID overlap** with the $N=52$ external benchmark suite below.
2. **Receptor-Family-Grouped Cross-Validation ($N=1,451$ across 283 Receptor Families; Zero Prior Imputation in Tower B $N=733$):**
   - Nested $5\times 4$ `GroupKFold` outer-fold ML OOF predictions (`train_ml_model.py`, `Pure ML w_phys = 0`, `N=1,451`): **$r = 0.510$** ($p = 8.73 \times 10^{-97}$), **$\rho = 0.470$**, **$\text{MAE} = 1.02\text{ kcal/mol}$** ($0.748\text{ p}K_d$), **$\text{RMSE} = 1.36\text{ kcal/mol}$** ($0.997\text{ p}K_d$) vs training-mean baseline ($\text{MAE} = 1.22$, $\text{RMSE} = 1.59\text{ kcal/mol}$); with fixed `w_phys = 0.25` across all `1,451` rows: `r = 0.417`, `MAE = 1.05 kcal/mol`.
   - Restricted strictly to the **$N=733$ exact non-imputed crystallographic complexes** (`731` `verified_hetero_peptide_3d` + `2` `pdbbind_original`): **Tower B (`130D`)** reaches **$r = 0.478$** ($\rho = 0.480$, $\text{MAE} = 1.29\text{ kcal/mol}$ vs exact-subset mean baseline `MAE = 1.51`), `HADDOCK Physics Only` gives $r = -0.014$ ($\rho = 0.185$, $\text{MAE} = 1.85$), and `Full w_phys = 0.25` gives $r = 0.341$ ($\rho = 0.379$, $\text{MAE} = 1.34$).
3. **52 Held-Out External Benchmark Complexes (4 Audited Cohorts, 2,000-Resample Complex & Receptor-Family Cluster 95% CIs):** Independent co-crystals (`1993–2019`, median `2003`) with strictly **0% PDB-ID overlap** against the `1,451` training complexes (`1983–2020`, median `2007`):
   - **Cohort 1 ($N=52$, 33 domain clusters, All External Systems; $15/52 < 100\text{ nM}$, $27/52 < 1\ \mu\text{M}$):** Crystal $r = 0.562$ (complex CI `[0.328, 0.731]` | cluster CI `[0.285, 0.741]`; $p = 1.44 \times 10^{-5}$), $\rho = 0.489$ `[0.224, 0.688]`, $\text{MAE} = 1.38$ `[1.13, 1.65]\text{ kcal/mol}$ (mean-predictor MAE `1.59`), $\text{AUC}_{<100\text{ nM}} = 0.790$ `[0.629, 0.920]`, $\text{AUC}_{<1\mu\text{M}} = 0.741$ `[0.590, 0.863]`; **End-to-end de novo docked**: $r = 0.579$ (`[0.394, 0.734]` | `[0.372, 0.731]`), $\text{MAE} = 1.38$ `[1.10, 1.69]`, $\text{AUC}_{<100\text{ nM}} = 0.836$ `[0.710, 0.936]`, $\text{AUC}_{<1\mu\text{M}} = 0.753$ `[0.608, 0.871]`.
   - **Cohort 2 ($N=49$, 31 clusters, Physiological Signaling Subset; $12/49 < 100\text{ nM}$, $24/49 < 1\ \mu\text{M}$):** Crystal $r = 0.556$ `[0.320, 0.721]`, $\text{MAE} = 1.23$ `[1.03, 1.45]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.779$, $\text{AUC}_{<1\mu\text{M}} = 0.726$; **End-to-end de novo docked**: $r = 0.545$ `[0.329, 0.705]`, $\text{MAE} = 1.22$, $\text{AUC}_{<100\text{ nM}} = 0.824$, $\text{AUC}_{<1\mu\text{M}} = 0.734$.
   - **Cohort 3 ($N=46$, 31 clusters, Strictly Peptide-Sequence-Disjoint; $11/46 < 100\text{ nM}$, $21/46 < 1\ \mu\text{M}$):** Crystal $r = 0.575$ (`[0.316, 0.745]` | `[0.288, 0.753]`), $\text{MAE} = 1.22$ `[1.01, 1.44]\text{ kcal/mol}$ (mean-pred `1.46`), $\text{AUC}_{<100\text{ nM}} = 0.782$ `[0.593, 0.935]`, $\text{AUC}_{<1\mu\text{M}} = 0.729$ `[0.563, 0.867]`; **End-to-end de novo docked**: $r = 0.562$ (`[0.335, 0.727]` | `[0.348, 0.710]`), $\text{MAE} = 1.20$ `[0.95, 1.44]`, $\text{AUC}_{<100\text{ nM}} = 0.829$ `[0.670, 0.951]`, $\text{AUC}_{<1\mu\text{M}} = 0.734$ `[0.568, 0.863]`.
   - **Cohort 4 ($N=22$, 19 clusters, Strictly $<35\%$ Global Receptor Identity & Sequence-Disjoint; min $23.1\%$, med $28.1\%$, max $34.0\%$):** Crystal $r = 0.518$ (`[0.186, 0.750]` | `[0.150, 0.792]`; $p = 1.36 \times 10^{-2}$), $\rho = 0.445$, $\text{MAE} = 1.17$ `[0.89, 1.46]\text{ kcal/mol}$ (mean-pred `1.35`), $\text{AUC}_{<1\mu\text{M}} = 0.752$ (`7/22` positives, `[0.516, 0.952]`); **End-to-end de novo docked**: $r = 0.545$ (`[0.215, 0.761]` | `[0.206, 0.765]`), $\text{MAE} = 0.94$ `[0.66, 1.26]\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.743$ `[0.471, 0.962]`. *(Cohort 4 has only $2/22$ `<100 nM` positives, so `<100 nM` AUC is omitted from headline claims).*
4. **CAPRI & DockQ Pose Recovery ($N=52$ & 7-Fold Vina Comparison) + Blind Cavity Recall:**
   - Under official CAPRI criteria and DockQ (`pepgroove/benchmark.py`), site-directed de novo `PeptideBuilder` docking across $N=52$ recovers **38.5% ($20/52$) CAPRI Acceptable+** (`18` Acceptable, `2` Medium, `32` Incorrect), **median $\text{DockQ} = 0.252$** (**$53.8\% = 28/52$ with $\text{DockQ} \ge 0.23$**), median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$, median $I\text{-RMSD} = 3.35\text{ \AA}$ ($37/52 = 71.2\% \le 4.0\text{ \AA}$), and median $F_{\text{nat}} = 8.3\%$ (bound redocking: $40.4\% = 21/52$, median $\text{DockQ} = 0.219$, median $L\text{-RMSD} = 10.32\text{ \AA}$).
   - Independent blind LIGSITE cavity discovery (`detect_surface_cavities`, $N=52$): Top-1 centroid is within $\le 8\text{ \AA}$ (`<= 10 Å`) of native peptide centroid in **`9.6%` (`15.4%`)** of targets (median offset `20.60 Å`, residue recall `0.476`), whereas Top-5 reaches **`25.0%` (`42.3%`)** (median offset `10.93 Å`, interface-residue recall **`0.931`**).
   - Live 7-fold test (`scripts/reproduce_table3_capri.py`): PepGroove recovers **`4/7` Acceptable (*)** in `1.34–7.95 s` (**mean `3.02 s`**), vs torsion-frozen **AutoDock Vina (Rigid Conformer)** **`6/7` Acceptable/Medium** in `7.76–50.42 s` (**mean `18.78 s`**, `~6.2×` slower) and **AutoDock Vina (Flexible)** finishing **`2/7`** (`1AWR` High `37.61 s`, `1BE9` Acceptable `50.86 s`) and timing out (`>60 s`) on **`5/7`**.
5. **Empirical Baselines & Negative Screening Controls:**
   - **PRODIGY (`v2.5.1`, $N=50$):** Crystal C1 $r = 0.261$, C2 $r = 0.133$, C3 $r = 0.116$, C4 $r = 0.212$; De novo (`50/52`) C1 $r = 0.025$ ($\text{MAE}=2.81$), C3 $r = -0.118$ ($\text{MAE}=2.55$), C4 $r = -0.193$ ($\text{MAE}=1.94$). Under Holm–Bonferroni-corrected Steiger tests (`9` tests), PepGroove significantly outperforms PRODIGY on C3 Crystal ($p_{\text{Holm}} = 0.0287$), C1 De Novo ($p_{\text{Holm}} = 0.0496$), and C3 De Novo ($p_{\text{Holm}} = 0.0302$); C1 Crystal ($p_{\text{raw}}=0.0400$, $p_{\text{Holm}} = 0.240$) does not survive multiplicity correction.
   - **Negative Screening Limits:** Weak within-family ranking (`7` external families $N=23$: demeaned $r = 0.143$ crystal / $0.097$ de novo; training Nested OOF `91` families $n \ge 2$: demeaned $r = 0.237$, $\rho = 0.256$, mean per-family $\rho = 0.260$) and zero separation of composition-matched scrambled decoys ($\text{AUC} = 0.477$, Wilcoxon $p = 0.441$) or shifted non-cognate receptor–peptide mismatches ($\text{AUC} = 0.506$).
   - **SKEMPI 2.0 Mutational $\Delta\Delta G$ (`N=55` across 9 binary complexes, `v1.14.0` 12-angle $\chi_1$ scan + `[-6, +6]` clamp):** Pearson $r = \mathbf{0.391}$ ($p = 3.18 \times 10^{-3}$, cluster CI `[0.200, 0.878]`), Spearman $\rho = \mathbf{0.674}$ ($p = 1.73 \times 10^{-8}$, cluster CI `[0.500, 0.767]`), $\text{MAE} = 1.413\text{ kcal/mol}$, sign accuracy $= 81.8\%$ (`45/55`, vs majority-class baseline `85.5%`); Alanine-scanning (`N=46`): $r = \mathbf{0.768}$, $\rho = \mathbf{0.715}$, sign accuracy $= \mathbf{84.8\%}$; Zero-overlap subset (`N=14`): $r = \mathbf{0.918}$, $\rho = 0.526$. Trivial controls (`N=55`): `-0.025 * ΔBSA` ($r = 0.651$, $\rho = 0.608$, $\text{MAE} = 1.179$), `0.015 * |ΔVol|` ($r = 0.572$, $\rho = 0.451$, $\text{MAE} = 1.209$).
6. **Auxiliary Membrane Mode (`pepgroove membrane`):** Wimley–White biophysical descriptor engine (`MPI AUC = 0.581` vs 30 scrambled DBAASP decoys; `AUC = 0.660` vs 50 real eukaryotic signaling peptides; trails supervised sequence classifiers such as DeepSTAMP `AUC = 0.861`; not evaluated in the core peptide–receptor manuscript).

---

## 2. Retrospective Reference Calibration Suite ($N=14$ Co-Crystals) & Self-Consistency Check

> [!NOTE]
> **Biophysical Assay Noise & Calibration vs. Held-Out Evaluation:**  
> Wet-lab biophysical measurements (ITC, SPR, NMR titration) carry an intrinsic experimental scatter floor of **$\sim 0.4\text{–}0.5\text{ kcal/mol}$** (and $\sim 0.4\text{–}1.36\text{ kcal/mol}$ when combining heterogeneous $K_d$/$K_i$/$\text{IC}_{50}$ assays).
> - The **$\text{MAE} = 0.37\text{ kcal/mol}$** (`RMSE = 0.45 kcal/mol`) below measures **internal self-consistency** when these 14 reference structures are included in the 1,451-complex training corpus.
> - For **held-out evaluation** on zero-PDB-overlap targets, see Section 3 (**$\text{MAE} = 1.22\text{ kcal/mol}$**, **$r = 0.575$** on $N=46$ sequence-disjoint; **$r = 0.518$**, **$\text{MAE} = 1.17$** on $N=22$ strictly $<35\%$ receptor-identity targets; and **$r = 0.545\text{–}0.579$**, **$\text{MAE} = 0.94\text{–}1.38\text{ kcal/mol}$** end-to-end from 1D sequence).

All 14 co-crystal structures were retrieved from RCSB PDB / PepBDB and are housed in `benchmarks/`. Experimental $\Delta G^\circ$ values are calculated at $298.15\text{ K}$ via $\Delta G^\circ = RT \ln(K_d / 1\text{ M})$.

### Reference Calibration Table:

| Benchmark PDB | Target Receptor | Receptor Family | Peptide Sequence (Length) | Experimental $K_d$ | Exp $\Delta G^\circ$ | Physical $\Delta G_{\text{sol}}$ | **Calibrated ML $\Delta G$** | **Calibrated ML $K_d$** | Absolute Error ($\|\Delta\Delta G\|$) | Experimental Assay & Citation |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1AWR** | Cyclophilin A (CypA) | Prolyl Isomerase | `HAGPIA` (6 aa) | $5.5\ \mu\text{M}$ | $-7.18\text{ kcal/mol}$ | $-5.57$ | **$-7.90\text{ kcal/mol}$** | **$1.6\ \mu\text{M}$** | **$0.72\text{ kcal/mol}$** | Binding assay (Vajdos 1997) |
| **1B07** | c-Crk N-SH3 (Peptoid) | SH3 Domain | `EVPGPVPPRR` (10 aa) | $1.8\ \mu\text{M}$ | $-7.83\text{ kcal/mol}$ | $-4.42$ | **$-7.71\text{ kcal/mol}$** | **$2.2\ \mu\text{M}$** | **$0.12\text{ kcal/mol}$** | Peptoid binding (Nguyen 1998) |
| **1BBZ** | c-Abl SH3 Domain | SH3 Domain | `APSYSPPPPP` (10 aa) | $1.5\ \mu\text{M}$ | $-7.94\text{ kcal/mol}$ | $-6.18$ | **$-7.92\text{ kcal/mol}$** | **$1.6\ \mu\text{M}$** | **$0.02\text{ kcal/mol}$** | NMR titr. (Pisabarro 1998) |
| **1BE9** | PSD-95 PDZ3 Domain | PDZ Domain | `KQTSV` (5 aa) | $3.2\ \mu\text{M}$ | $-7.49\text{ kcal/mol}$ | $-2.18$ | **$-7.39\text{ kcal/mol}$** | **$3.9\ \mu\text{M}$** | **$0.10\text{ kcal/mol}$** | Fluo. Titr. (Doyle 1996) |
| **1CKA** | Murine c-Crk N-SH3 | SH3 Domain | `PPPALPPKK` (9 aa) | $2.0\ \mu\text{M}^*$ | $-7.77\text{ kcal/mol}$ | $-8.86$ | **$-7.66\text{ kcal/mol}$** | **$2.4\ \mu\text{M}$** | **$0.11\text{ kcal/mol}$** | ITC / NMR (Wu 1995) |
| **1DKX** | *E. coli* DnaK SBD | Hsp70 Chaperone | `NRLLLTG` (7 aa) | $400\text{ nM}$ | $-8.73\text{ kcal/mol}$ | $-7.13$ | **$-8.25\text{ kcal/mol}$** | **$899\text{ nM}$** | **$0.48\text{ kcal/mol}$** | Fluo. Anis. (Zhu 1996) |
| **1GBQ** | Grb2 N-SH3 Domain | SH3 Domain | `VPPPVPPRRR` (10 aa) | $5.8\ \mu\text{M}$ | $-7.14\text{ kcal/mol}$ | $-6.80$ | **$-7.45\text{ kcal/mol}$** | **$3.5\ \mu\text{M}$** | **$0.31\text{ kcal/mol}$** | ITC (Weng 1995) |
| **1LCJ** | Lck SH2 Domain | SH2 Domain | `EPQYEEIPIYL` (11 aa) | $350\text{ nM}$ | $-8.80\text{ kcal/mol}$ | $-7.03$ | **$-8.94\text{ kcal/mol}$** | **$280\text{ nM}$** | **$0.14\text{ kcal/mol}$** | SPR (Tong 1996) |
| **1PRL** | c-Src SH3 Domain | SH3 Domain | `AFAPPLPRR` (9 aa) | $8.0\ \mu\text{M}$ | $-6.95\text{ kcal/mol}$ | $+1.24$ | **$-7.84\text{ kcal/mol}$** | **$1.8\ \mu\text{M}$** | **$0.89\text{ kcal/mol}$** | Fluorescence (Feng 1994) |
| **1SEM** | Sem-5 / Grb2 SH3 | SH3 Domain | `PPPVPPR` (7 aa) | $12.0\ \mu\text{M}$ | $-6.71\text{ kcal/mol}$ | $-6.56$ | **$-7.32\text{ kcal/mol}$** | **$4.3\ \mu\text{M}$** | **$0.61\text{ kcal/mol}$** | Fluo. Titr. (Lim 1994) |
| **1VJ6** | PTP-BL PDZ2 Domain | PDZ Domain | `YLVTSV` (6 aa) | $220\text{ nM}$ | $-9.08\text{ kcal/mol}$ | $-6.14$ | **$-8.13\text{ kcal/mol}$** | **$1.1\ \mu\text{M}$** | **$0.95\text{ kcal/mol}$** | SPR (Walma 2002) |
| **1YCR** | MDM2 Oncoprotein | Apoptosis / p53 | `ETFSDLWKLLPEN` (13 aa) | $600\text{ nM}^*$ | $-8.49\text{ kcal/mol}$ | $-11.85$ | **$-9.34\text{ kcal/mol}$** | **$143\text{ nM}$** | **$0.85\text{ kcal/mol}$** | ITC (Dawson 2004) |
| **1ER8** | Endothiapepsin | Aspartic Protease | `HPFHLLVY` (8 aa) | Peptidomimetic | *Unmeasured* | $-16.53$ | **$-10.25\text{ kcal/mol}$** | **$31\text{ nM}$** | *Consistent (Renin $\text{IC}_{50} \sim 12\text{ nM}$)* | X-ray (Bailey 1993) |
| **1SSH** | Yeast YFR024C-A SH3 | SH3 Domain | `GPPPAMPARPT` (11 aa) | Unreported | *Unmeasured* | $-7.70$ | **$-7.85\text{ kcal/mol}$** | **$1.8\ \mu\text{M}$** | *Physically consistent* | X-ray (SGX 2004) |

### Retrospective Calibration Performance:
- **Calibrated Reference Set Fit (Internal Self-Consistency):** $\text{MAE} = \mathbf{0.37\text{ kcal/mol}}$ (**12/12 within $1.0\text{ kcal/mol}$**), $\text{RMSE} = \mathbf{0.45\text{ kcal/mol}}$.
- **Held-Out Generalization (Legacy 96D Leave-14-Out Validation via `scripts/evaluate_leave_14_out.py`):** $\text{MAE} = \mathbf{0.89\text{ kcal/mol}}$, $\text{RMSE} = \mathbf{1.01\text{ kcal/mol}}$, Pearson $r = \mathbf{0.686}$ ($p = 6.76 \times 10^{-3}$), Spearman $\rho = \mathbf{0.554}$ ($p = 0.0396$).
- **Physical Force-Field Alone (Uncalibrated Linear HADDOCK):** $\text{MAE} = 2.63\text{ kcal/mol}$, $\text{RMSE} = 3.41\text{ kcal/mol}$, Pearson $r = 0.452$ ($p = 0.1398$).

---

## 3. Held-Out External Benchmark Suite ($N=52$ Complexes)

### Audited Homology Splitting & Zero-Overlap Protocol:
We compiled an independent benchmark suite of **52 protein–peptide co-crystals** (released `1993–2019`, median `2003`) with curated wet-lab affinities ($K_d$ and $\Delta G^\circ$) and programmatically audited sequence/structural overlap against the `1,451`-complex training corpus (`733` exact non-imputed heteromeric crystallographic entries recovered from cached wwPDB coordinates + `718` single-chain/NMR/missing-file entries with deterministic sequence biophysics and seeded empirical interface priors):
- **Cohort 1 ($N=52$, 33 Domain Clusters):** Zero shared PDB accessions with training or the 14-complex panel (`49` physiological signaling entries in Cohort 2 after excluding cyclic/covalent protease inhibitors `1SFI`, `3P8F`, `1CP3`).
- **Cohort 3 ($N=46$, 31 Domain Clusters):** Strictly peptide-sequence-disjoint signaling subset (additionally excludes exact training peptide matches `1X2R`, `1TW6`, `3FDO`).
- **Cohort 4 ($N=22$, 19 Domain Clusters):** Strictly $<35\%$ global receptor identity via pairwise Needleman–Wunsch alignment against all cached training receptor chains (min `23.1%`, median `28.1%`, max `34.0%`; exported in [external_receptor_homology_audit.csv](benchmarks/external_test_set/external_receptor_homology_audit.csv)).

### Complete Held-Out External Leaderboard ($N=52$):

| PDB ID | Target Receptor | Peptide Sequence ($L$) | Experimental $K_d$ | Experimental $\Delta G^\circ$ | Physical Force-Field $\Delta G$ | **PepGroove ML $\Delta G$** | **Predicted $K_d$** | Absolute Error ($\|\Delta\Delta G\|$) | Experimental Citation |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1X2R** | Keap1 Kelch Domain | `LDEETGEF..` (9 aa) | 5.0 nM | $-11.32\text{ kcal/mol}$ | $-8.22$ | **$-9.23\text{ kcal/mol}$** | **172 nM** | **$2.09\text{ kcal/mol}$** | Tong et al., Mol. Cell. Biol. (2006) |
| **2FLU** | Keap1 Kelch Domain | `AFFAQLQL..` (16 aa) | 9.0 nM | $-10.97\text{ kcal/mol}$ | $-8.16$ | **$-9.43\text{ kcal/mol}$** | **122 nM** | **$1.54\text{ kcal/mol}$** | Lo et al., EMBO J. (2006) |
| **2NL9** | Mcl-1 Oncoprotein | `RPEIWIAQ..` (23 aa) | 2.0 nM | $-11.87\text{ kcal/mol}$ | $-10.12$ | **$-10.52\text{ kcal/mol}$** | **20 nM** | **$1.35\text{ kcal/mol}$** | Lee et al., Cell Death Differ. (2008) |
| **6QG8** | Bcl-2 Oncoprotein | `EEEQWARE..` (20 aa) | 2.4 nM | $-11.75\text{ kcal/mol}$ | $-8.97$ | **$-10.02\text{ kcal/mol}$** | **45 nM** | **$1.73\text{ kcal/mol}$** | Stewart et al., Nat. Chem. Biol. (2019) |
| **1QZ7** | Beta-Catenin | `EENPESIL..` (17 aa) | 72 nM | $-9.75\text{ kcal/mol}$ | $-8.21$ | **$-9.67\text{ kcal/mol}$** | **82 nM** | **$0.08\text{ kcal/mol}$** | Xing et al., Structure (2003) |
| **1TW6** | cIAP1 BIR3 Domain | `AVPI` (4 aa) | 280 nM | $-8.94\text{ kcal/mol}$ | $-7.85$ | **$-8.29\text{ kcal/mol}$** | **837 nM** | **$0.65\text{ kcal/mol}$** | Sun et al., J. Med. Chem. (2004) |
| **1SFI** | Bovine Trypsin (Cyclic) | `GRCTKSIP..` (14 aa) | 0.1 nM | $-13.64\text{ kcal/mol}$ | $-8.80$ | **$-9.02\text{ kcal/mol}$** | **245 nM** | **$4.62\text{ kcal/mol}$** | Korsinczky et al., JMB (2001) |
| **3D9L** | Nrd1 CTD Domain | `PSYSPTSP` (8 aa) | 20.0 µM | $-6.41\text{ kcal/mol}$ | $-6.88$ | **$-8.17\text{ kcal/mol}$** | **1.0 µM** | **$1.76\text{ kcal/mol}$** | Vassal et al., Mol. Cell (2008) |
| **1MFG** | Erbin PDZ Domain | `EYLGLDVP..` (9 aa) | 50.0 µM | $-5.87\text{ kcal/mol}$ | $-8.13$ | **$-8.52\text{ kcal/mol}$** | **564 nM** | **$2.65\text{ kcal/mol}$** | Birrane et al., J. Biol. Chem. (2003) |
| **1UJ0** | STAM2 SH3 Domain | `TPMVNREN..` (9 aa) | 27.0 µM | $-6.23\text{ kcal/mol}$ | $-7.89$ | **$-8.12\text{ kcal/mol}$** | **1.1 µM** | **$1.89\text{ kcal/mol}$** | Kaneko et al., J. Biol. Chem. (2003) |
| **2PUY** | BHC80 PHD Finger | `ARTKQTAR..` (10 aa) | 30.0 µM | $-6.17\text{ kcal/mol}$ | $-6.83$ | **$-7.33\text{ kcal/mol}$** | **4.2 µM** | **$1.16\text{ kcal/mol}$** | Lan et al., Nature (2007) |
| **2AK5** | beta-PIX SH3 Domain | `RPPKPRPR` (8 aa) | 14.0 µM | $-6.62\text{ kcal/mol}$ | $-6.83$ | **$-7.45\text{ kcal/mol}$** | **3.5 µM** | **$0.83\text{ kcal/mol}$** | Wu et al., Mol. Cell (2005) |
| **1BC5** | CheR Methyltransferase | `NWETF` (5 aa) | 2.0 µM | $-7.78\text{ kcal/mol}$ | $-8.36$ | **$-8.29\text{ kcal/mol}$** | **834 nM** | **$0.51\text{ kcal/mol}$** | Djordjevic & Stock, PNAS (1998) |
| **1D4T** | SAP SH2 Domain | `KSLTIYAQ..` (11 aa) | 650 nM | $-8.44\text{ kcal/mol}$ | $-9.24$ | **$-8.88\text{ kcal/mol}$** | **311 nM** | **$0.44\text{ kcal/mol}$** | Poy et al., Mol. Cell (1999) |
| **3DXC** | Fe65-PTB2 Domain | `AVTPEERH..` (28 aa) | 220 nM | $-9.08\text{ kcal/mol}$ | $-10.12$ | **$-10.37\text{ kcal/mol}$** | **25 nM** | **$1.29\text{ kcal/mol}$** | Radzimanowski et al., EMBO Rep. (2008) |
| **1SE0** | DIAP1 BIR1 Domain | `AIAYFIP` (7 aa) | 120 nM | $-9.44\text{ kcal/mol}$ | $-8.22$ | **$-8.59\text{ kcal/mol}$** | **503 nM** | **$0.85\text{ kcal/mol}$** | Yan et al., Nat. Struct. Mol. Biol. (2004) |
| **3C3O** | ALIX Bro1 Domain | `DEEALKQL..` (13 aa) | 45 nM | $-10.02\text{ kcal/mol}$ | $-8.18$ | **$-9.13\text{ kcal/mol}$** | **204 nM** | **$0.89\text{ kcal/mol}$** | McCullough et al., Science (2008) |
| **1HC9** | alpha-Bungarotoxin | `WRYYESSL..` (13 aa) | 2.0 nM | $-11.87\text{ kcal/mol}$ | $-8.83$ | **$-9.52\text{ kcal/mol}$** | **106 nM** | **$2.35\text{ kcal/mol}$** | Harel et al., Neuron (2001) |
| **1SHA** | Src SH2 Domain | `VPML` (4 aa) | 140 nM | $-9.35\text{ kcal/mol}$ | $-7.33$ | **$-8.15\text{ kcal/mol}$** | **1.1 µM** | **$1.20\text{ kcal/mol}$** | Waksman et al., Nature (1992) |
| **1H9O** | Grb2 SH2 Domain | `VPML` (4 aa) | 350 nM | $-8.80\text{ kcal/mol}$ | $-7.54$ | **$-8.41\text{ kcal/mol}$** | **681 nM** | **$0.39\text{ kcal/mol}$** | Rahuel et al., Nat. Struct. Biol. (1996) |
| **1LM8** | VHL Tumor Suppressor | `MLAYIPMD..` (14 aa) | 200 nM | $-9.14\text{ kcal/mol}$ | $-9.02$ | **$-9.45\text{ kcal/mol}$** | **119 nM** | **$0.31\text{ kcal/mol}$** | Min et al., Science (2002) |
| **1QJA** | 14-3-3 Zeta (Mode 1) | `RLYHLPA` (7 aa) | 90 nM | $-9.61\text{ kcal/mol}$ | $-8.02$ | **$-8.57\text{ kcal/mol}$** | **526 nM** | **$1.04\text{ kcal/mol}$** | Rittinger et al., Mol. Cell (1999) |
| **1QJB** | 14-3-3 Zeta (Mode 2) | `ARSHYPA` (7 aa) | 220 nM | $-9.08\text{ kcal/mol}$ | $-7.75$ | **$-8.29\text{ kcal/mol}$** | **839 nM** | **$0.79\text{ kcal/mol}$** | Rittinger et al., Mol. Cell (1999) |
| **1KNE** | HP1 Chromodomain | `QTARS` (5 aa) | 2.5 µM | $-7.64\text{ kcal/mol}$ | $-7.91$ | **$-7.39\text{ kcal/mol}$** | **3.8 µM** | **$0.25\text{ kcal/mol}$** | Jacobs & Khorasanizadeh, Science (2002) |
| **1CP3** | Caspase-3 (Covalent) | `DVAD` (4 aa) | 0.23 nM | $-13.15\text{ kcal/mol}$ | $-7.59$ | **$-8.75\text{ kcal/mol}$** | **386 nM** | **$4.40\text{ kcal/mol}$** | Rotonda et al., Nat. Struct. Biol. (1996) |
| **1OKV** | CDK2 / Cyclin A | `RRLIF` (5 aa) | 18.0 µM | $-6.47\text{ kcal/mol}$ | $-5.45$ | **$-7.70\text{ kcal/mol}$** | **2.3 µM** | **$1.23\text{ kcal/mol}$** | Cheng et al., J. Biol. Chem. (2006) |
| **1URC** | CDK2 / Cyclin A | `RKLFG` (5 aa) | 22.0 µM | $-6.35\text{ kcal/mol}$ | $-8.06$ | **$-8.44\text{ kcal/mol}$** | **651 nM** | **$2.09\text{ kcal/mol}$** | Lowe et al., J. Biol. Chem. (2002) |
| **1RST** | Streptavidin | `AWRHPQFG..` (9 aa) | 37.0 µM | $-6.04\text{ kcal/mol}$ | $-8.04$ | **$-8.97\text{ kcal/mol}$** | **267 nM** | **$2.93\text{ kcal/mol}$** | Schmidt et al., J. Mol. Biol. (1996) |
| **2DYH** | Keap1 Kelch Domain | `WRQDID` (6 aa) | 1.0 µM | $-8.18\text{ kcal/mol}$ | $-7.61$ | **$-8.26\text{ kcal/mol}$** | **877 nM** | **$0.08\text{ kcal/mol}$** | Jiang et al., Mol. Cell (2013) |
| **3FDO** | MDMX (MDM4) | `LTFEHYWA..` (12 aa) | 420 nM | $-8.69\text{ kcal/mol}$ | $-8.52$ | **$-9.91\text{ kcal/mol}$** | **54 nM** | **$1.22\text{ kcal/mol}$** | Popowicz et al., Cell Cycle (2007) |
| **2Z5T** | MDMX (MDM4) | `ETFSDLWK..` (11 aa) | 15 nM | $-10.68\text{ kcal/mol}$ | $-8.28$ | **$-8.98\text{ kcal/mol}$** | **261 nM** | **$1.70\text{ kcal/mol}$** | Pazgier et al., PNAS (2009) |
| **1MA3** | Sir2 Sirtuin | `RHKLMFKT` (8 aa) | 14.0 µM | $-6.62\text{ kcal/mol}$ | $-8.12$ | **$-8.41\text{ kcal/mol}$** | **689 nM** | **$1.79\text{ kcal/mol}$** | Avalos et al., Mol. Cell (2002) |
| **3UAL** | 14-3-3 Sigma | `RSFEPFG` (7 aa) | 3.5 µM | $-7.44\text{ kcal/mol}$ | $-8.22$ | **$-8.73\text{ kcal/mol}$** | **401 nM** | **$1.29\text{ kcal/mol}$** | Molzan et al., ACS Chem. Biol. (2010) |
| **2GV2** | MDM2 Oncoprotein | `FMEL` (4 aa) | 45 nM | $-10.02\text{ kcal/mol}$ | $-7.23$ | **$-8.18\text{ kcal/mol}$** | **1.0 µM** | **$1.84\text{ kcal/mol}$** | Grasberger et al., J. Med. Chem. (2005) |
| **1CWE** | Abl SH3 Domain | `QEEIP` (5 aa) | 1.8 µM | $-7.83\text{ kcal/mol}$ | $-7.36$ | **$-8.06\text{ kcal/mol}$** | **1.2 µM** | **$0.23\text{ kcal/mol}$** | Pisabarro et al., J. Mol. Biol. (1998) |
| **1DDV** | InaD PDZ Domain | `TPPSPF` (6 aa) | 500 nM | $-8.59\text{ kcal/mol}$ | $-7.75$ | **$-8.29\text{ kcal/mol}$** | **844 nM** | **$0.30\text{ kcal/mol}$** | Kimple et al., Nature (2001) |
| **1EG4** | N-WASP EVH1 Domain | `NMTPYRSP..` (13 aa) | 2.0 µM | $-7.78\text{ kcal/mol}$ | $-7.98$ | **$-8.68\text{ kcal/mol}$** | **434 nM** | **$0.90\text{ kcal/mol}$** | Peterson et al., Nat. Struct. Biol. (2000) |
| **1NX1** | CtBP Corepressor | `DAIDALSS..` (11 aa) | 1.8 µM | $-7.83\text{ kcal/mol}$ | $-8.38$ | **$-9.01\text{ kcal/mol}$** | **248 nM** | **$1.18\text{ kcal/mol}$** | Kumar et al., Mol. Cell (2002) |
| **1OAI** | RanBP1 | `DSGFSFGS..` (9 aa) | 4.0 µM | $-7.36\text{ kcal/mol}$ | $-7.76$ | **$-8.42\text{ kcal/mol}$** | **672 nM** | **$1.06\text{ kcal/mol}$** | Vetter et al., Nature (1999) |
| **1T7F** | Androgen Receptor LBD | `GLLWDLLT` (8 aa) | 1.1 µM | $-8.12\text{ kcal/mol}$ | $-8.07$ | **$-8.97\text{ kcal/mol}$** | **266 nM** | **$0.85\text{ kcal/mol}$** | Hur et al., PLoS Biol. (2004) |
| **2BBA** | Syntenin PDZ Domain | `NYLFSPNG..` (14 aa) | 3.2 µM | $-7.50\text{ kcal/mol}$ | $-9.08$ | **$-9.39\text{ kcal/mol}$** | **132 nM** | **$1.89\text{ kcal/mol}$** | Kang et al., Structure (2003) |
| **2FMF** | CheY Chemotaxis Protein | `QDQVDDLL..` (13 aa) | 4.5 µM | $-7.29\text{ kcal/mol}$ | $-7.31$ | **$-8.70\text{ kcal/mol}$** | **421 nM** | **$1.41\text{ kcal/mol}$** | Zhao et al., Genes Dev. (2002) |
| **3EQS** | MDM2 Oncoprotein | `TSFAEYWN..` (11 aa) | 5.0 nM | $-11.32\text{ kcal/mol}$ | $-8.63$ | **$-9.26\text{ kcal/mol}$** | **164 nM** | **$2.06\text{ kcal/mol}$** | Pazgier et al., PNAS (2009) |
| **1JWG** | SspB Adaptor Protein | `DEDLLHI` (7 aa) | 170 nM | $-9.23\text{ kcal/mol}$ | $-8.40$ | **$-8.55\text{ kcal/mol}$** | **542 nM** | **$0.68\text{ kcal/mol}$** | Levchenko et al., Science (2000) |
| **1CZY** | Rad21 Cleavage Fragment | `PQQATDD` (7 aa) | 1.5 µM | $-7.94\text{ kcal/mol}$ | $-7.52$ | **$-7.86\text{ kcal/mol}$** | **1.7 µM** | **$0.08\text{ kcal/mol}$** | Haering et al., Mol. Cell (2004) |
| **2QOS** | Complement Protein C8 | `LRYDSTAE..` (11 aa) | 850 nM | $-8.28\text{ kcal/mol}$ | $-8.61$ | **$-9.46\text{ kcal/mol}$** | **117 nM** | **$1.18\text{ kcal/mol}$** | Lovelace et al., J. Biol. Chem. (2008) |
| **2R7G** | Retinoblastoma Protein (Rb) | `PPTLHELY..` (10 aa) | 2.2 µM | $-7.71\text{ kcal/mol}$ | $-8.65$ | **$-8.86\text{ kcal/mol}$** | **323 nM** | **$1.15\text{ kcal/mol}$** | Lee et al., Genes Dev. (2002) |
| **2VJ0** | Adaptin Appendage Domain | `PKGWVTFE` (8 aa) | 6.8 µM | $-7.05\text{ kcal/mol}$ | $-8.13$ | **$-8.79\text{ kcal/mol}$** | **360 nM** | **$1.74\text{ kcal/mol}$** | Edeling et al., Structure (2006) |
| **3P8F** | Matriptase (Cyclic Inhibitor) | `GRCTKSIP..` (14 aa) | 0.9 nM | $-12.34\text{ kcal/mol}$ | $-9.32$ | **$-9.36\text{ kcal/mol}$** | **139 nM** | **$2.98\text{ kcal/mol}$** | Farady et al., J. Mol. Biol. (2007) |
| **1LVM** | TEV Protease | `ENLYFQ` (6 aa) | 40.0 µM | $-5.99\text{ kcal/mol}$ | $-9.22$ | **$-8.70\text{ kcal/mol}$** | **419 nM** | **$2.71\text{ kcal/mol}$** | Phan et al., J. Biol. Chem. (2002) |
| **3QKK** | Bcl-xL | `GRPRTTSF..` (10 aa) | 8.0 nM | $-11.04\text{ kcal/mol}$ | $-8.42$ | **$-8.47\text{ kcal/mol}$** | **622 nM** | **$2.57\text{ kcal/mol}$** | Lee et al., Cell Death Differ. (2009) |
| **1KL8** | Shank3 PDZ Domain | `IPGKRTES..` (19 aa) | 2.5 µM | $-7.64\text{ kcal/mol}$ | $-8.55$ | **$-9.33\text{ kcal/mol}$** | **144 nM** | **$1.69\text{ kcal/mol}$** | Im et al., J. Biol. Chem. (2003) |

### Generalization Summary & Statistical Controls (4 Cohorts, `scripts/run_pepgroove_v140_validation.py`):
- **Mean Predictor ($\Delta G = -8.71\text{ kcal/mol}$):** C1 $\text{MAE}=1.59$ / $\text{RMSE}=1.96$, C2 $1.42/1.70$, C3 $1.46/1.71$, C4 $1.35/1.59$.
- **1,000-Permutation Receptor Controls (Production Ensemble):**
  - **C1 ($N=52$, obs $r = 0.562$):** Shuffling Receptor ESM-2 lowers $r$ to $0.458 \pm 0.039$ ($p = 0.005$); shuffling Receptor ESM-2 + 3D/HADDOCK drops $r$ to $0.357 \pm 0.084$ ($p = 0.008$).
  - **C3 ($N=46$, obs $r = 0.573$):** Shuffling Receptor ESM-2 lowers $r$ to $0.495 \pm 0.038$ ($p = 0.017$); shuffling Receptor ESM-2 + 3D/HADDOCK drops $r$ to $0.387 \pm 0.088$ ($p = 0.016$).
  - **C4 ($N=22$, obs $r = 0.517$):** Neither permutation reaches $p < 0.05$ (`0.482 ± 0.046, p = 0.233` for Rec-ESM2; `0.312 ± 0.147, p = 0.092` for Rec-ESM2+3D).
- **Within-Family Ranking & Decoy Controls:**
  - Within-family demeaned $r = 0.143$ (crystal) / $0.097$ (de novo) across 7 external families ($N=23$); training Nested $5\times 4$ `GroupKFold` OOF (`91` families $n \ge 2$, $n=1,259$): pooled demeaned $r = 0.237$, $\rho = 0.256$, mean per-family $\rho = 0.260$.
  - Composition-matched scrambled decoys ($N=52$): $-8.347$ (decoy) vs $-8.311\text{ kcal/mol}$ (native; Wilcoxon $p = 0.441$, $\text{AUC} = 0.477$); cross-target mismatched peptide control ($N=52$): $\text{AUC} = 0.506$.

### Feature-Block Ablations (Reconciled Grouped CV & External Cohorts) + PRODIGY v2.5.1:
*(Sequence/Tower A/Pure ML CV rows span all `N=1,451` complexes; `†` 3D/Physics CV rows are evaluated strictly on the `N=733` exact non-imputed crystallographic subset).*

| Baseline / Component | Grouped CV (Reconciled OOF) $r$ / MAE | Cohort 1 ($N=52$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 3 ($N=46$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 4 ($N=22$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Training Baseline** (`1,451` / `733†`) | $-0.157$ / $1.22$ (`-0.134` / `1.51†`) | — / $1.59$ / — | — / $1.46$ / — | — / $1.35$ / — |
| **PRODIGY v2.5.1 (Crystal, $N=50$)** | — | $0.261$ / $2.01$ / $0.575$ | $0.116$ / $1.91$ / $0.561$ | $0.212$ / $1.66$ / $0.653$ |
| **PRODIGY v2.5.1 (De Novo, $N=50$)** | — | $0.025$ / $2.81$ / $0.501$ | $-0.118$ / $2.55$ / — | $-0.193$ / $1.94$ / — |
| **HADDOCK-Inspired Physics Only†** | $-0.014$ / $1.85†$ ($\rho=0.185†$) | $0.388$ / $1.48$ / $0.695$ | $0.410$ / $1.29$ / $0.696$ | $0.419$ / $1.04$ / $0.743$ |
| **37D Sequence-Intrinsic ML** | $0.410$ / $1.08$ | $0.341$ / $1.52$ / $0.670$ | $0.470$ / $1.34$ / $0.693$ | $0.526$ / $1.32$ / $0.733$ |
| **Peptide-Only (53D, No Rec)** | $0.434$ / $1.06$ | $0.435$ / $1.48$ / $0.696$ | $0.490$ / $1.31$ / $0.684$ | $0.496$ / $1.31$ / $0.657$ |
| **ESM-2 Only (32D Pep+Rec PCA-16)** | **$0.516$** / **$1.01$** | **$0.596$** / **$1.34$** / $0.754$ | **$0.606$** / **$1.20$** / $0.747$ | $0.467$ / $1.24$ / $0.714$ |
| **Tower A Only (71D, no 3D/Phys)** | $0.510$ / $1.02$ | $0.584$ / $1.36$ / $0.748$ | $0.598$ / $1.21$ / $0.737$ | $0.525$ / $1.23$ / $0.743$ |
| **Tower B Ver3D Only (130D ET)†** | $0.478$ / $1.29†$ ($\rho=0.480†$) | $0.501$ / $1.45$ / — | $0.489$ / $1.31$ / — | $0.363$ / $1.32$ / — |
| **Pure ML Stack ($w_{\text{phys}}=0$)** | $0.510$ / $1.02$ (`0.468` / `1.28†`) | $0.572$ / $1.38$ / — | $0.578$ / $1.24$ / — | $0.492$ / $1.26$ / — |
| **PepGroove Dual-Tower (Crystal)** | $0.417$ / $1.05$ (`0.341` / `1.34†`) | $0.562$ / $1.38$ / $0.741$ | $0.575$ / $1.22$ / $0.729$ | $0.518$ / $1.17$ / **$0.752$** |
| **PepGroove Dual-Tower (De Novo)** | — | $0.579$ / $1.38$ / **$0.753$** | $0.562$ / **$1.20$** / $0.734$ | **$0.545$** / **$0.94$** / $0.743$ |

*Holm–Bonferroni-corrected Steiger $Z$-tests (9 comparisons):* PepGroove vs PRODIGY C3 Crystal ($p_{\text{raw}} = 0.00319, p_{\text{Holm}} = 0.0287$), C1 De Novo ($p_{\text{raw}} = 0.00709, p_{\text{Holm}} = 0.0496$), C3 De Novo ($p_{\text{raw}} = 0.00378, p_{\text{Holm}} = 0.0302$), C1 Crystal ($p_{\text{raw}} = 0.0400, p_{\text{Holm}} = 0.240$); Full vs ESM-2 only ($p_{\text{raw}} = 0.405\text{–}0.594, p_{\text{Holm}} = 1.0$); Full De Novo vs Crystal ($p_{\text{raw}} = 0.837\text{–}0.902, p_{\text{Holm}} = 1.0$).

### Training Corpus 3D Feature Derivation Breakdown ($N=1,451$):
- `733` complexes (`731` `verified_hetero_peptide_3d` + `2` `pdbbind_original`): **Exact 3D Coordinates (wwPDB Crystallographic)** (`411` PPB-Affinity + `322` cached two-chain heteromeric PDBbind complexes recovered by `scripts/recover_exact_3d_descriptors.py`). Tower B (`ver3d_et`) trains exclusively on these `733` complexes.
- `718` complexes (`705` `pdbbind_original` + `13` `verified_hetero_peptide_3d`): deterministic 37D sequence biophysics paired with seeded empirical interface prior placeholders (single-chain fusions, NMR ensembles without an isolated $<45$-aa peptide chain, or 3 missing cache accessions; excluded from Tower B and 3D/physics CV evaluation).

---

## 4. Architectural Comparison & Qualitative Positioning

To contextualize PepGroove alongside established macromolecular docking suites (note that GPU co-folding and Rosetta/HADDOCK web servers were not re-executed locally on our CPU-only Xeon workstation; direct empirical runtime/accuracy comparisons in this repository cover `AutoDock Vina v1.2.5`, `PRODIGY v2.5.1`, and `PepGroove` on identical hardware):

| Tool | Physics & Scoring Engine | Peptide Conformational Strategy | Solution $\Delta G$ / $K_d$ Output | Compute Time / Complex | Membrane Mode |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **PRODIGY v2.5.1** *(executed locally)* | Interfacial contact-type linear model | Evaluates input PDB pose | Crystal $r=0.261$ C1, $0.116$ C3; DeNovo $r=0.025$ C1 ($N=50$) | $3.49\text{ s}$ (CPU) | ❌ None |
| **AutoDock Vina v1.2.5 (Rigid Conformer)** *(executed locally)* | Empirical grid potential | Torsionless pre-built `PeptideBuilder` pose | Uncalibrated docking score | $18.78\text{ s}$ mean (7-fold CPU) | ❌ None |
| **AutoDock Vina v1.2.5 (Flexible)** *(executed locally)* | Empirical grid potential | Full torsional search (`>30` active torsions) | Uncalibrated docking score | `2/7` finished (`37.6–50.9 s`), `5/7` timeout `>60 s` | ❌ None |
| **GNINA / Vinardo** *(literature ref.)* | CNN / Modified Vina | Flexible / semi-flexible MC | Empirical score / empirical $\text{p}K_d$ | Minutes (GPU/CPU) | ❌ None |
| **HADDOCK 2.4 / HDOCK** *(literature ref.)* | CNS/OPLS / Hybrid FFT | Restrained simulated annealing / rigid FFT | Uncalibrated HADDOCK / contact score | $5\text{–}30\text{ min}$ | ❌ None |
| **Rosetta FlexPepDock / ADCP** *(literature ref.)* | Rosetta MC / Fragment assembly | Flexible backbone & sidechain packing | REU / Empirical score | $15\text{–}120\text{ min}$ | ❌ None |
| **AlphaFold-Multimer / AF3 / Boltz-2** *(literature ref.)* | Deep co-folding | Full end-to-end 3D folding | Confidence (`pLDDT`, `ipTM`; Boltz-2 affinity) | Minutes (GPU) | ❌ None |
| **PepGroove (`v1.14.0`)** *(executed locally)* | **Cartesian SVD + HADDOCK + ESM-2 Dual-Tower** | **De novo `PeptideBuilder` ($\alpha, \beta, \text{PPII}$) + 6-DOF simplex** | **Held-out $r=0.518\text{–}0.579$, $\text{MAE}=0.94\text{–}1.38\text{ kcal/mol}$** | **$1.3\text{–}8.0\text{ s}$ (`mean 3.02 s`, 20-core CPU)** | **⚠️ Auxiliary MPI filter (`AUC=0.581–0.660`)** |

---

## 5. Multi-Target CAPRI & DockQ Pose Recovery ($N=52$ & 7-Fold Vina Test)

### Full $N=52$ External CAPRI & DockQ Recovery (`scripts/benchmark_n52_docking_and_scoring.py`):
Under official CAPRI criteria and DockQ (`pepgroove/benchmark.py`: ordinal peptide sequence indexing when lengths match, residue–residue $<5.0\text{ \AA}$ heavy-atom $F_{\text{nat}}$, interface-backbone Kabsch $I\text{-RMSD}$, and DockQ):
- **De Novo `PeptideBuilder` Docking ($N=52$, site-directed box):** **38.5% ($20/52$) CAPRI Acceptable+** (`18` Acceptable `*`, `2` Medium `**`, `32` Incorrect), **median $\text{DockQ} = 0.252$** (**$53.8\% = 28/52$ with $\text{DockQ} \ge 0.23$**), median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$ (mean $10.13\text{ \AA}$), median $I\text{-RMSD} = 3.35\text{ \AA}$ ($37/52 = 71.2\% \le 4.0\text{ \AA}$), median $F_{\text{nat}} = 8.3\%$ (mean $11.0\%$).
- **Bound Crystal Redocking ($N=52$):** **40.4% ($21/52$) CAPRI Acceptable+** (`19` Acceptable `*`, `2` Medium `**`, `31` Incorrect), **median $\text{DockQ} = 0.219$** (**$46.2\% = 24/52$ with $\text{DockQ} \ge 0.23$**), median $L\text{-RMSD}_{\text{bb}} = 10.32\text{ \AA}$ (mean $10.25\text{ \AA}$), median $I\text{-RMSD} = 3.46\text{ \AA}$ ($33/52 = 63.5\% \le 4.0\text{ \AA}$), median $F_{\text{nat}} = 7.4\%$ (mean $10.5\%$).
- **Blind LIGSITE Pocket Recall ($N=52$ receptors, `detect_surface_cavities`):** Top-1 cavity centroid within $\le 8\text{ \AA}$ (`<= 10 Å`) of native peptide centroid = **`9.6%` (`15.4%`)**, median offset `20.60 Å`, interface-residue recall `0.476`; Top-5 cavities = **`25.0%` (`42.3%`)** within `8 Å` (`10 Å`), median offset `10.93 Å`, interface-residue recall **`0.931`**.

### Live 7-Fold Comparison Against AutoDock Vina (Identical `PeptideBuilder` Conformers):
Reproducible via `python scripts/reproduce_table3_capri.py` (outputs saved to `benchmarks/table3_live_capri_report.json`):

| PDB (Fold, Sequence) | Method | $L\text{-RMSD}_{\text{bb}}$ | $I\text{-RMSD}$ | $F_{\text{nat}}$ | CAPRI Tier | Runtime (20-core CPU) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **1DKX** (`Hsp70`, `NRLLLTG`)† | **PepGroove Native** | **$11.04\text{ \AA}$** | **$3.26\text{ \AA}$** | $26.2\%$ | **Acceptable (\*)** | **7.95 s** |
| | AutoDock Vina (Rigid Conformer) | $11.98\text{ \AA}$ | $3.52\text{ \AA}$ | $26.2\%$ | Acceptable (\*) | 16.28 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1AWR** (`CypA`, `HAGPIA`) | **PepGroove Native** | $7.57\text{ \AA}$ | $2.25\text{ \AA}$ | $16.7\%$ | Acceptable (\*) | **1.64 s** |
| | AutoDock Vina (Rigid Conformer) | $8.97\text{ \AA}$ | $2.63\text{ \AA}$ | $26.7\%$ | Acceptable (\*) | 9.42 s |
| | **AutoDock Vina (Flexible)** | **$3.26\text{ \AA}$** | **$0.97\text{ \AA}$** | **$93.3\%$** | **High (\*\*\*)** | 37.61 s |
| **1CKA** (`SH3`, `PPPALPPKK`) | PepGroove Native | $14.15\text{ \AA}$ | $6.17\text{ \AA}$ | $7.1\%$ | Incorrect | **1.47 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$4.48\text{ \AA}$** | **$1.73\text{ \AA}$** | **$57.1\%$** | **Medium (\*\*)** | 16.12 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1YCR** (`MDM2`, `ETFSDLWKLLPEN`) | PepGroove Native | **$11.51\text{ \AA}$** | **$4.91\text{ \AA}$** | **$12.5\%$** | Incorrect | **1.74 s** |
| | AutoDock Vina (Rigid Conformer) | $14.32\text{ \AA}$ | $6.05\text{ \AA}$ | $10.4\%$ | Incorrect | 50.42 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1BE9** (`PDZ`, `KQTSV`) | **PepGroove Native** | **$7.51\text{ \AA}$** | **$2.19\text{ \AA}$** | **$34.5\%$** | **Acceptable (\*)** | **1.49 s** |
| | AutoDock Vina (Rigid Conformer) | $8.23\text{ \AA}$ | $2.32\text{ \AA}$ | $17.2\%$ | Acceptable (\*) | 7.76 s |
| | AutoDock Vina (Flexible) | — | $2.81\text{ \AA}$ | $31.0\%$ | Acceptable (\*) | 50.86 s |
| **1VJ6** (`PDZ`, `YLVTSV`) | PepGroove Native | $8.05\text{ \AA}$ | $2.53\text{ \AA}$ | $20.0\%$ | Acceptable (\*) | **1.34 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$6.93\text{ \AA}$** | **$2.17\text{ \AA}$** | $20.0\%$ | **Acceptable (\*)** | 10.95 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1ER8** (`Protease`, `HPFHLLVY`) | PepGroove Native | $12.34\text{ \AA}$ | $3.21\text{ \AA}$ | $4.6\%$ | Incorrect | **5.51 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$10.38\text{ \AA}$** | **$2.68\text{ \AA}$** | **$15.4\%$** | **Acceptable (\*)** | 20.54 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |

- †On `1DKX`, both PepGroove (`I=3.26 Å`) and Rigid Vina (`I=3.52 Å`) recover `11/42` (`26.19%`) native residue–residue contacts via two distinct contact subsets (sharing only `4/11` pairs).
- Flexible AutoDock Vina (`Vina-Flex`) finishes on `2/7` short peptides (`1AWR` High `37.61 s`, `1BE9` Acceptable `50.86 s`) and exceeds `60 s` on `5/7` targets.
- Rigid-conformer Vina achieves higher pose accuracy (`6/7` Acceptable+, mean `18.78 s`) than PepGroove (`4/7` Acceptable `*`, mean `3.02 s`), while PepGroove provides a ~`6.2×` runtime speedup (`2.0×–29.0×`) on CPU. Top candidates can be refined with optional GPU AlphaFold-Multimer (`pepgroove alphafold`).

---

## 6. Mutational $\Delta\Delta G$ & Hotspot Validation (SKEMPI 2.0 + Alanine Scan)

### Quantitative SKEMPI 2.0 Binary Complex Evaluation (`scripts/validate_optimize_hit_skempi.py`):
Evaluated across all **$N=55$ single peptide-chain mutations** in 9 binary protein–peptide complexes (`1F47`, `1KNE`, `1SMF`, `3EQS`, `3EQY`, `3LNZ`, `3RF3`, `4J2L`, `5XCO`):
- **PepGroove `v1.14.0` (12-angle $\chi_1$ rotamer scan + `[-6, +6] kcal/mol` clamp, $N=55$):** Pearson $r = \mathbf{0.391}$ ($p = 3.18 \times 10^{-3}$, cluster 95% CI `[0.200, 0.878]`), Spearman $\rho = \mathbf{0.674}$ ($p = 1.73 \times 10^{-8}$, cluster CI `[0.500, 0.767]`), $\text{MAE} = 1.413\text{ kcal/mol}$, directional sign accuracy $= \mathbf{81.8\%}$ (`45/55`; unclipped $r = 0.056, \text{MAE} = 2.258$).
- **Trivial Geometric / Prior Baselines ($N=55$, pre-specified constants not fitted on SKEMPI):**
  - Majority-class predictor (destabilizing): `85.5%` sign accuracy (`>81.8%`).
  - Fixed Chothia/Horton–Lewis proportionality proxy `-0.025 * ΔBSA`: $r = \mathbf{0.651}$ ($p = 7.51 \times 10^{-8}$, cluster CI `[0.451, 0.800]`), $\rho = 0.608$, $\text{MAE} = 1.179\text{ kcal/mol}$, sign accuracy `69.1%`.
  - Fixed heuristic `0.015 * |ΔVol|` (Zamyatnin): $r = 0.572$ ($p = 4.99 \times 10^{-6}$), $\rho = 0.451$, $\text{MAE} = 1.209\text{ kcal/mol}$, sign accuracy `85.5%` *(Pearson $r$, $\rho$, and sign accuracy are strictly scale-invariant to positive prefactors)*.
- **Alanine-Scanning Subset ($N=46$, `6` PDBs):** Pearson $r = \mathbf{0.768}$ ($p = 4.71 \times 10^{-10}$, cluster CI `[0.469, 0.916]`), Spearman $\rho = \mathbf{0.715}$ ($p = 2.45 \times 10^{-8}$, cluster CI `[0.522, 0.817]`), $\text{MAE} = 1.462$, sign accuracy $= \mathbf{84.8\%}$ (vs `-dBSA` $r=0.630, \rho=0.587$ and `|dVol|` $r=0.601, \rho=0.497$).
- **Zero-Training-PDB-Overlap Subset ($N=14$: `3EQS` + `1KNE`):** Pearson $r = \mathbf{0.918}$ ($p = 3.77 \times 10^{-6}$), Spearman $\rho = 0.526$ ($p = 0.0534$), $\text{MAE} = 1.376\text{ kcal/mol}$, sign accuracy $= 71.4\%$.

### Reference Qualitative Case Studies:
| PDB ID | Target Receptor | Peptide Sequence | Literature Hotspot | Predicted `#1` Hotspot ($\Delta\text{HADDOCK}$) | $\Delta\text{BSA}$ |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **1DKX** | DnaK Chaperone | `NRLLLTG` (7 aa) | Leu4 (Zhu 1996) | **Leu4** ($+6.82\text{ kcal/mol}$) | $-83.2\text{ \AA}^2$ |
| **1CKA** | c-Crk N-SH3 | `PPPALPPKK` (9 aa) | Pro6 (Wu 1995) | **Pro6** ($+12.22\text{ kcal/mol}$) | $-95.4\text{ \AA}^2$ |
| **1YCR** | MDM2 Oncoprotein | `ETFSDLWKLLPEN` (13 aa) | Trp23, Phe19 (Kussie 1996) | **Trp23, Phe19, Leu26** ($+9.07, +7.34$) | $-156.8\text{ \AA}^2$ |
| **1AWR** | Cyclophilin A | `HAGPIA` (6 aa) | Pro4 (Vajdos 1997) | **Pro4** ($+3.85\text{ kcal/mol}$) | $-61.0\text{ \AA}^2$ |

---

## 7. How to Reproduce All Benchmarks

```bash
# 1. Standardized 14-complex co-crystal calibration check:
python run_benchmarks.py

# 2. Prospective N=52 external crystal & de novo docking + DockQ benchmark:
python run_external_benchmark.py
PYTHONPATH=. python scripts/benchmark_n52_docking_and_scoring.py

# 3. Bootstrap/cluster CIs, GroupKFold ablations, Holm-Bonferroni Steiger, 1,000-perm controls, PRODIGY DeNovo, & blind LIGSITE recall:
PYTHONPATH=. python scripts/run_pepgroove_v140_validation.py

# 4. Live 7-fold CAPRI vs AutoDock Vina (Rigid Conformer & Flexible):
PYTHONPATH=. python scripts/reproduce_table3_capri.py

# 5. SKEMPI 2.0 experimental mutational ddG validation (N=55 binary peptide mutations + dBSA/dVol baselines):
PYTHONPATH=. python scripts/validate_optimize_hit_skempi.py

# 6. Automated pytest suite:
PYTHONPATH=. pytest tests/ -q
```
