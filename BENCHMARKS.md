# PepGroove: Comprehensive Experimental & Control Benchmark Report

**Package:** `pepgroove` (`v1.15.0`; backwards-compatible `amp-screen` CLI & `amp_screen` import aliases preserved)  
**Repository:** [https://github.com/Your-Random-Variable/amp-screen](https://github.com/Your-Random-Variable/amp-screen)  
**Hardware Environment (All Local Runs):** Dual-socket `Intel Xeon E5-2630 v4 @ 2.20 GHz` (`20` CPU cores, no GPU)  
**Date:** December 2026  

---

## 1. Executive Summary

This document presents the complete empirical validation of **PepGroove (`v1.15.0`)** powered by the **ESM-2 Dual-Tower Ensemble + Contrastive Specificity Heads + Joint Flexible Mutator** (`trained_complex_ensemble.joblib`) and explicit negative/baseline controls:

1. **14 Standardized Experimental Co-Crystal Reference Suite (`N=12` Quantified)**: Historical calibration benchmark (`MAE = 0.36 kcal/mol`, `RMSE = 0.44 kcal/mol` internal self-consistency; legacy 96D leave-14-out `MAE = 0.89 kcal/mol`). Shares **0% PDB-ID overlap** with the $N=52$ and $N=15$ external suites below.
2. **Receptor-Family-Grouped Cross-Validation ($N=1,451$ across 283 Receptor Families; Direct-Binding $N=827$; Zero Prior Imputation in Tower B $N=733$):**
   - Nested $5\times 4$ `GroupKFold` outer-fold predictions (`train_ml_model.py`, `w_phys = 0.0`, `N=1,451`): **$r = 0.512$** ($p = 9.12 \times 10^{-98}$), **$\rho = 0.471$**, **$\text{MAE} = 1.02\text{ kcal/mol}$** ($0.748\text{ p}K_d$), **$\text{RMSE} = 1.36\text{ kcal/mol}$** ($0.995\text{ p}K_d$) vs training-mean baseline ($\text{MAE} = 1.22$, $\text{RMSE} = 1.59\text{ kcal/mol}$).
   - **Equilibrium Direct-Binding Stratification ($N=827$ ITC/SPR/NMR/FL):** **$r = 0.635$** ($p = 2.19 \times 10^{-94}$), **$\rho = 0.573$**, **$\text{MAE} = 0.73\text{ kcal/mol}$** ($0.535\text{ p}K_d$), **$\text{RMSE} = 0.93\text{ kcal/mol}$** ($0.679\text{ p}K_d$); with within-family residual head (`N=816` string-matched): $r = 0.654$, $\rho = 0.581$, $\text{MAE} = 0.71\text{ kcal/mol}$.
   - **Within-Family OOF Demeaned Ranking ($91$ families $n \ge 2$, $N=1,259$):** Improves from baseline demeaned $r = 0.237 / \rho = 0.256$ (`v1.14`) to **`r = 0.377` / `rho = 0.315`** (`with_wf`).
   - Restricted strictly to the **$N=733$ exact non-imputed crystallographic complexes** (`731` `verified_hetero_peptide_3d` + `2` `pdbbind_original`): **Tower B (`130D`)** reaches **$r = 0.477$** ($\rho = 0.479$, $\text{MAE} = 1.29\text{ kcal/mol}$ vs exact-subset mean baseline `MAE = 1.51`), `Deployed v1.15.0` reaches **$r = 0.473$** ($\rho = 0.478$, $\text{MAE} = 1.28$), and `HADDOCK Physics Only` gives $r = -0.014$ ($\rho = 0.185$, $\text{MAE} = 1.85$).
3. **52 Held-Out Pre-2020 External Complexes (4 Audited Cohorts, 2,000-Resample Complex & Receptor-Family Cluster 95% CIs):** Independent co-crystals (`1993–2019`, median `2003`) with strictly **0% PDB-ID overlap** against the `1,451` training complexes (`1982–2021`, median `2007`):
   - **Cohort 1 ($N=52$, 33 domain clusters; $15/52 < 100\text{ nM}$, $27/52 < 1\ \mu\text{M}$):** Crystal $r = 0.550$ (complex CI `[0.320, 0.718]` | cluster CI `[0.260, 0.731]`, $p = 2.41 \times 10^{-5}$), $\rho = 0.478$ `[0.224, 0.672]`, $\text{MAE} = 1.40$ `[1.15, 1.65]\text{ kcal/mol}$ (mean-predictor MAE `1.59`), $\text{AUC}_{<100\text{ nM}} = 0.823$ `[0.677, 0.934]`, $\text{AUC}_{<1\mu\text{M}} = 0.721$ `[0.569, 0.844]`; **End-to-end de novo docked**: $r = 0.546$ (`[0.311, 0.720]` | `[0.256, 0.733]`), $\text{MAE} = 1.40$ `[1.15, 1.66]`, $\text{AUC}_{<100\text{ nM}} = 0.811$ `[0.651, 0.933]`, $\text{AUC}_{<1\mu\text{M}} = 0.718$ `[0.566, 0.842]`.
   - **Cohort 2 ($N=49$, 31 clusters, Physiological Signaling Subset; $12/49 < 100\text{ nM}$, $24/49 < 1\ \mu\text{M}$):** Crystal $r = 0.535$ `[0.285, 0.710]`, $\text{MAE} = 1.27$ `[1.06, 1.48]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.814$, $\text{AUC}_{<1\mu\text{M}} = 0.703$; **End-to-end de novo docked**: $r = 0.538$ `[0.284, 0.714]`, $\text{MAE} = 1.27$, $\text{AUC}_{<100\text{ nM}} = 0.806$, $\text{AUC}_{<1\mu\text{M}} = 0.704$.
   - **Cohort 3 ($N=46$, 31 clusters, Strictly Peptide-Sequence-Disjoint; $11/46 < 100\text{ nM}$, $21/46 < 1\ \mu\text{M}$):** Crystal $r = 0.563$ (`[0.283, 0.741]` | `[0.250, 0.749]`), $\text{MAE} = 1.25$ `[1.03, 1.48]\text{ kcal/mol}$ (mean-pred `1.46`), $\text{AUC}_{<100\text{ nM}} = 0.817$ `[0.645, 0.953]`, $\text{AUC}_{<1\mu\text{M}} = 0.708$ `[0.535, 0.843]`; **End-to-end de novo docked**: $r = 0.571$ (`[0.290, 0.747]` | `[0.269, 0.756]`), $\text{MAE} = 1.25$ `[1.02, 1.47]`, $\text{AUC}_{<100\text{ nM}} = 0.808$ `[0.624, 0.956]`, $\text{AUC}_{<1\mu\text{M}} = 0.710$ `[0.538, 0.844]`.
   - **Cohort 4 ($N=22$, 19 clusters, Strictly $<35\%$ Global Receptor Identity & Sequence-Disjoint; min $23.1\%$, med $28.1\%$, max $34.0\%$):** Crystal $r = 0.489$ (`[0.137, 0.768]` | `[0.091, 0.824]`; $p = 0.0209$), $\rho = 0.361$, $\text{MAE} = 1.27$ `[0.97, 1.57]\text{ kcal/mol}$ (mean-pred `1.35`), $\text{AUC}_{<1\mu\text{M}} = 0.705$ (`7/22` positives, `[0.447, 0.929]`); **End-to-end de novo docked**: $r = 0.517$ (`[0.156, 0.774]` | `[0.108, 0.834]`), $\text{MAE} = 1.25$ `[0.95, 1.53]\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.714$ `[0.466, 0.930]`. *(Cohort 4 has only $2/22$ `<100 nM` positives, so `<100 nM` AUC is omitted from headline claims).*
4. **Prospective Post-2022 Binary Benchmark ($N=15$, Dec 2022 – Aug 2025; `9/15 <30%` seq identity):** De novo $r = 0.438$, $\rho = 0.307$, $\text{MAE} = 1.051\text{ kcal/mol}$ (Crystal $r = 0.411$, $\text{MAE} = 1.095$; PRODIGY $r = 0.017$, $\text{MAE} = 1.608$ across `N=13`; `<30%`-identity `N=9` de novo $r = 0.216$, $\text{MAE} = 1.049$); blind LIGSITE Top-5 (`<= 10 Å`) = **`66.7%` (`10/15`)**, Top-1 (`<= 8 Å`) = **`33.3%` (`5/15`)**; site-directed CAPRI Acceptable+ = **`40.0%` (`6/15`, `46.7%` `DockQ >= 0.23`)**; `binder_probability` scrambled $\text{AUC} = \mathbf{0.727}$, cross-target $\text{AUC} = 0.547$.
5. **CAPRI & DockQ Pose Recovery ($N=52$ & 7-Fold Vina Comparison) + Blind Cavity Recall:**
   - Under official CAPRI criteria and DockQ (`pepgroove/benchmark.py`), site-directed de novo `PeptideBuilder` docking across $N=52$ recovers **53.8% ($28/52$) CAPRI Acceptable+** (`20` Acceptable, `6` Medium, `2` High, `24` Incorrect), **median $\text{DockQ} = 0.257$** (**$57.7\% = 30/52$ with $\text{DockQ} \ge 0.23$**), median $L\text{-RMSD}_{\text{bb}} = 9.46\text{ \AA}$, median $I\text{-RMSD} = 3.13\text{ \AA}$ ($33/52 = 63.5\% \le 4.0\text{ \AA}$), and median $F_{\text{nat}} = 16.2\%$ (bound redocking: **`75.0% = 39/52`** [`18` High, `6` Medium, `15` Acceptable], median $\text{DockQ} = 0.472$, `80.8% >= 0.23`, median $L\text{-RMSD} = 5.85\text{ \AA}$).
   - Independent blind LIGSITE cavity discovery (`detect_surface_cavities` v1.15.0, $N=52$): Top-1 centroid within $\le 8\text{ \AA}$ (`<= 10 Å`) jumps to **`50.0%` (`53.8%`)** (median offset `8.60 Å`, residue recall `0.458`), and Top-5 reaches **`65.4%` (`73.1%`)** (median offset `6.33 Å`, residue recall `0.680`).
   - Live 7-fold test (`scripts/reproduce_table3_capri.py`): PepGroove recovers **`7/7` (`100%`) Acceptable+** (`3` Medium `**`, `4` Acceptable `*`; `3.34–9.93 s`, **mean `5.17 s`**), beating torsion-frozen **AutoDock Vina (Rigid Conformer)** (`6/7`, `1` Medium `**`, `5` Acceptable `*`; `8.03–49.00 s`, **mean `18.72 s`**, `~3.6×` slower) and **AutoDock Vina (Flexible)** (`1/7` finished [`1BE9` `48.46 s`], `6/7` timeout `>60 s`).
6. **Empirical Baselines, Contrastive Specificity & Mutational $\Delta\Delta G$ (`SKEMPI 2.0`):**
   - **PRODIGY (`v2.5.1`):** Crystal ($N=50$): C1 $r = 0.261$, C3 $r = 0.116$; De novo ($N=52$ docked with v1.15.0 poses): C1 $r = 0.264$ ($\text{MAE}=2.04$), C3 $r = 0.222$ ($\text{MAE}=1.77$), C4 $r = 0.174$. PepGroove leads across every cohort (unadjusted Steiger $p_{\text{raw}} = 0.0081$ C3 Crystal, $0.0448$ C1 DeNovo, $0.0198$ C3 DeNovo; post-Holm $p_{\text{Holm}} = 0.073\text{–}0.385$).
   - **Contrastive Specificity (`N=52` & Within-Family):** Scrambled decoys (`N=52`): **`binder_probability AUC = 0.705`** ($p = 4.10 \times 10^{-5}$, `37/52` native beats scrambled; vs raw `ml_delta_g AUC = 0.510`); cross-target mismatch (`N=52`): **`p_target AUC = 0.687`**, **`binder_probability AUC = 0.583`** (vs `ml_delta_g AUC = 0.502`). External 7-family within-family demeaned correlation: $r = 0.176$ crystal / $0.175$ de novo (still limited on external small groups vs training OOF $r = 0.377$).
   - **SKEMPI 2.0 Mutational $\Delta\Delta G$ (`N=55` across 9 binary complexes, `v1.15.0` joint $(\chi_1, \chi_2)$ + 11.0 Å local flexible receptor sidechain UFF relaxation):** Pearson $r = \mathbf{0.555}$ ($p = 1.09 \times 10^{-5}$, cluster CI `[0.234, 0.834]`), Spearman $\rho = \mathbf{0.580}$ ($p = 3.41 \times 10^{-6}$, cluster CI `[0.260, 0.757]`), $\text{MAE} = 1.389\text{ kcal/mol}$, sign accuracy $= 80.0\%$ (`44/55`; `clipped == unclipped`, `3RF3` clash eliminated); Ala-only (`N=46`): $r = \mathbf{0.772}$, $\rho = \mathbf{0.705}$, `84.8%` sign accuracy; Zero-overlap (`N=14`): $r = \mathbf{0.651}$, $\rho = 0.279$; vs `-0.025 * ΔBSA` ($r=0.661, \rho=0.612$) and `0.015 * |ΔVol|` ($r=0.572, \rho=0.451$).
7. **Auxiliary Membrane Mode (`pepgroove membrane`):** Wimley–White biophysical descriptor engine (`MPI AUC = 0.581` vs 30 scrambled DBAASP decoys; `AUC = 0.660` vs 50 real eukaryotic signaling peptides; trails supervised sequence classifiers such as DeepSTAMP `AUC = 0.861`; not evaluated in the core peptide–receptor manuscript).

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
| **1AWR** | Cyclophilin A (CypA) | Prolyl Isomerase | `HAGPIA` (6 aa) | $5.5\ \mu\text{M}$ | $-7.18\text{ kcal/mol}$ | $-5.57$ | **$-7.72\text{ kcal/mol}$** | **$2.2\ \mu\text{M}$** | **$0.54\text{ kcal/mol}$** | Binding assay (Vajdos 1997) |
| **1B07** | c-Crk N-SH3 (Peptoid) | SH3 Domain | `EVPGPVPPRR` (10 aa) | $1.8\ \mu\text{M}$ | $-7.83\text{ kcal/mol}$ | $-4.42$ | **$-7.60\text{ kcal/mol}$** | **$2.7\ \mu\text{M}$** | **$0.23\text{ kcal/mol}$** | Peptoid binding (Nguyen 1998) |
| **1BBZ** | c-Abl SH3 Domain | SH3 Domain | `APSYSPPPPP` (10 aa) | $1.5\ \mu\text{M}$ | $-7.94\text{ kcal/mol}$ | $-6.18$ | **$-7.83\text{ kcal/mol}$** | **$1.8\ \mu\text{M}$** | **$0.11\text{ kcal/mol}$** | NMR titr. (Pisabarro 1998) |
| **1BE9** | PSD-95 PDZ3 Domain | PDZ Domain | `KQTSV` (5 aa) | $3.2\ \mu\text{M}$ | $-7.49\text{ kcal/mol}$ | $-2.18$ | **$-7.42\text{ kcal/mol}$** | **$3.6\ \mu\text{M}$** | **$0.07\text{ kcal/mol}$** | Fluo. Titr. (Doyle 1996) |
| **1CKA** | Murine c-Crk N-SH3 | SH3 Domain | `PPPALPPKK` (9 aa) | $2.0\ \mu\text{M}^*$ | $-7.77\text{ kcal/mol}$ | $-8.86$ | **$-7.47\text{ kcal/mol}$** | **$3.3\ \mu\text{M}$** | **$0.30\text{ kcal/mol}$** | ITC / NMR (Wu 1995) |
| **1DKX** | *E. coli* DnaK SBD | Hsp70 Chaperone | `NRLLLTG` (7 aa) | $400\text{ nM}$ | $-8.73\text{ kcal/mol}$ | $-7.13$ | **$-8.44\text{ kcal/mol}$** | **$648\text{ nM}$** | **$0.29\text{ kcal/mol}$** | Fluo. Anis. (Zhu 1996) |
| **1GBQ** | Grb2 N-SH3 Domain | SH3 Domain | `VPPPVPPRRR` (10 aa) | $5.8\ \mu\text{M}$ | $-7.14\text{ kcal/mol}$ | $-6.80$ | **$-7.19\text{ kcal/mol}$** | **$5.3\ \mu\text{M}$** | **$0.05\text{ kcal/mol}$** | ITC (Weng 1995) |
| **1LCJ** | Lck SH2 Domain | SH2 Domain | `EPQYEEIPIYL` (11 aa) | $350\text{ nM}$ | $-8.80\text{ kcal/mol}$ | $-7.03$ | **$-9.17\text{ kcal/mol}$** | **$188\text{ nM}$** | **$0.37\text{ kcal/mol}$** | SPR (Tong 1996) |
| **1PRL** | c-Src SH3 Domain | SH3 Domain | `AFAPPLPRR` (9 aa) | $8.0\ \mu\text{M}$ | $-6.95\text{ kcal/mol}$ | $+1.24$ | **$-7.71\text{ kcal/mol}$** | **$2.2\ \mu\text{M}$** | **$0.76\text{ kcal/mol}$** | Fluorescence (Feng 1994) |
| **1SEM** | Sem-5 / Grb2 SH3 | SH3 Domain | `PPPVPPR` (7 aa) | $12.0\ \mu\text{M}$ | $-6.71\text{ kcal/mol}$ | $-6.56$ | **$-6.96\text{ kcal/mol}$** | **$7.9\ \mu\text{M}$** | **$0.25\text{ kcal/mol}$** | Fluo. Titr. (Lim 1994) |
| **1VJ6** | PTP-BL PDZ2 Domain | PDZ Domain | `YLVTSV` (6 aa) | $220\text{ nM}$ | $-9.08\text{ kcal/mol}$ | $-6.14$ | **$-8.21\text{ kcal/mol}$** | **$963\text{ nM}$** | **$0.87\text{ kcal/mol}$** | SPR (Walma 2002) |
| **1YCR** | MDM2 Oncoprotein | Apoptosis / p53 | `ETFSDLWKLLPEN` (13 aa) | $600\text{ nM}^*$ | $-8.49\text{ kcal/mol}$ | $-11.85$ | **$-8.96\text{ kcal/mol}$** | **$272\text{ nM}$** | **$0.47\text{ kcal/mol}$** | ITC (Dawson 2004) |
| **1ER8** | Endothiapepsin | Aspartic Protease | `HPFHLLVY` (8 aa) | Peptidomimetic | *Unmeasured* | $-16.53$ | **$-10.57\text{ kcal/mol}$** | **$18\text{ nM}$** | *Consistent (Renin $\text{IC}_{50} \sim 12\text{ nM}$)* | X-ray (Bailey 1993) |
| **1SSH** | Yeast YFR024C-A SH3 | SH3 Domain | `GPPPAMPARPT` (11 aa) | Unreported | *Unmeasured* | $-7.70$ | **$-7.76\text{ kcal/mol}$** | **$2.0\ \mu\text{M}$** | *Physically consistent* | X-ray (SGX 2004) |

### Retrospective Calibration Performance:
- **Calibrated Reference Set Fit (Internal Self-Consistency):** $\text{MAE} = \mathbf{0.36\text{ kcal/mol}}$ (**12/12 within $1.0\text{ kcal/mol}$**), $\text{RMSE} = \mathbf{0.44\text{ kcal/mol}}$.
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
| **1X2R** | Keap1 Kelch Domain | `LDEETGEF..` (9 aa) | 5.0 nM | $-11.32\text{ kcal/mol}$ | $-8.22$ | **$-9.45\text{ kcal/mol}$** | **119 nM** | **$1.87\text{ kcal/mol}$** | Tong et al., Mol. Cell. Biol. (2006) |
| **2FLU** | Keap1 Kelch Domain | `AFFAQLQL..` (16 aa) | 9.0 nM | $-10.97\text{ kcal/mol}$ | $-8.16$ | **$-9.60\text{ kcal/mol}$** | **92 nM** | **$1.37\text{ kcal/mol}$** | Lo et al., EMBO J. (2006) |
| **2NL9** | Mcl-1 Oncoprotein | `RPEIWIAQ..` (23 aa) | 2.0 nM | $-11.87\text{ kcal/mol}$ | $-10.12$ | **$-10.83\text{ kcal/mol}$** | **12 nM** | **$1.04\text{ kcal/mol}$** | Lee et al., Cell Death Differ. (2008) |
| **6QG8** | Bcl-2 Oncoprotein | `EEEQWARE..` (20 aa) | 2.4 nM | $-11.75\text{ kcal/mol}$ | $-8.97$ | **$-10.31\text{ kcal/mol}$** | **28 nM** | **$1.44\text{ kcal/mol}$** | Stewart et al., Nat. Chem. Biol. (2019) |
| **1QZ7** | Beta-Catenin | `EENPESIL..` (17 aa) | 72 nM | $-9.75\text{ kcal/mol}$ | $-8.21$ | **$-9.50\text{ kcal/mol}$** | **109 nM** | **$0.25\text{ kcal/mol}$** | Xing et al., Structure (2003) |
| **1TW6** | cIAP1 BIR3 Domain | `AVPI` (4 aa) | 280 nM | $-8.94\text{ kcal/mol}$ | $-7.85$ | **$-7.71\text{ kcal/mol}$** | **2.2 µM** | **$1.23\text{ kcal/mol}$** | Sun et al., J. Med. Chem. (2004) |
| **1SFI** | Bovine Trypsin (Cyclic) | `GRCTKSIP..` (14 aa) | 0.1 nM | $-13.64\text{ kcal/mol}$ | $-8.80$ | **$-9.80\text{ kcal/mol}$** | **66 nM** | **$3.84\text{ kcal/mol}$** | Korsinczky et al., JMB (2001) |
| **3D9L** | Nrd1 CTD Domain | `PSYSPTSP` (8 aa) | 20.0 µM | $-6.41\text{ kcal/mol}$ | $-6.88$ | **$-8.36\text{ kcal/mol}$** | **747 nM** | **$1.95\text{ kcal/mol}$** | Vassal et al., Mol. Cell (2008) |
| **1MFG** | Erbin PDZ Domain | `EYLGLDVP..` (9 aa) | 50.0 µM | $-5.87\text{ kcal/mol}$ | $-8.13$ | **$-8.73\text{ kcal/mol}$** | **401 nM** | **$2.86\text{ kcal/mol}$** | Birrane et al., J. Biol. Chem. (2003) |
| **1UJ0** | STAM2 SH3 Domain | `TPMVNREN..` (9 aa) | 27.0 µM | $-6.23\text{ kcal/mol}$ | $-7.89$ | **$-8.18\text{ kcal/mol}$** | **1.0 µM** | **$1.95\text{ kcal/mol}$** | Kaneko et al., J. Biol. Chem. (2003) |
| **2PUY** | BHC80 PHD Finger | `ARTKQTAR..` (10 aa) | 30.0 µM | $-6.17\text{ kcal/mol}$ | $-6.83$ | **$-7.78\text{ kcal/mol}$** | **2.0 µM** | **$1.61\text{ kcal/mol}$** | Lan et al., Nature (2007) |
| **2AK5** | beta-PIX SH3 Domain | `RPPKPRPR` (8 aa) | 14.0 µM | $-6.62\text{ kcal/mol}$ | $-6.83$ | **$-7.61\text{ kcal/mol}$** | **2.7 µM** | **$0.99\text{ kcal/mol}$** | Wu et al., Mol. Cell (2005) |
| **1BC5** | CheR Methyltransferase | `NWETF` (5 aa) | 2.0 µM | $-7.78\text{ kcal/mol}$ | $-8.36$ | **$-8.21\text{ kcal/mol}$** | **967 nM** | **$0.43\text{ kcal/mol}$** | Djordjevic & Stock, PNAS (1998) |
| **1D4T** | SAP SH2 Domain | `KSLTIYAQ..` (11 aa) | 650 nM | $-8.44\text{ kcal/mol}$ | $-9.24$ | **$-8.77\text{ kcal/mol}$** | **372 nM** | **$0.33\text{ kcal/mol}$** | Poy et al., Mol. Cell (1999) |
| **3DXC** | Fe65-PTB2 Domain | `AVTPEERH..` (28 aa) | 220 nM | $-9.08\text{ kcal/mol}$ | $-10.12$ | **$-9.39\text{ kcal/mol}$** | **131 nM** | **$0.31\text{ kcal/mol}$** | Radzimanowski et al., EMBO Rep. (2008) |
| **1SE0** | DIAP1 BIR1 Domain | `AIAYFIP` (7 aa) | 120 nM | $-9.44\text{ kcal/mol}$ | $-8.22$ | **$-8.54\text{ kcal/mol}$** | **551 nM** | **$0.90\text{ kcal/mol}$** | Yan et al., Nat. Struct. Mol. Biol. (2004) |
| **3C3O** | ALIX Bro1 Domain | `DEEALKQL..` (13 aa) | 45 nM | $-10.02\text{ kcal/mol}$ | $-8.18$ | **$-9.30\text{ kcal/mol}$** | **152 nM** | **$0.72\text{ kcal/mol}$** | McCullough et al., Science (2008) |
| **1HC9** | alpha-Bungarotoxin | `WRYYESSL..` (13 aa) | 2.0 nM | $-11.87\text{ kcal/mol}$ | $-8.83$ | **$-9.52\text{ kcal/mol}$** | **105 nM** | **$2.35\text{ kcal/mol}$** | Harel et al., Neuron (2001) |
| **1SHA** | Src SH2 Domain | `VPML` (4 aa) | 140 nM | $-9.35\text{ kcal/mol}$ | $-7.33$ | **$-8.27\text{ kcal/mol}$** | **874 nM** | **$1.08\text{ kcal/mol}$** | Waksman et al., Nature (1992) |
| **1H9O** | Grb2 SH2 Domain | `VPML` (4 aa) | 350 nM | $-8.80\text{ kcal/mol}$ | $-7.54$ | **$-8.40\text{ kcal/mol}$** | **692 nM** | **$0.40\text{ kcal/mol}$** | Rahuel et al., Nat. Struct. Biol. (1996) |
| **1LM8** | VHL Tumor Suppressor | `MLAYIPMD..` (14 aa) | 200 nM | $-9.14\text{ kcal/mol}$ | $-9.02$ | **$-9.33\text{ kcal/mol}$** | **145 nM** | **$0.19\text{ kcal/mol}$** | Min et al., Science (2002) |
| **1QJA** | 14-3-3 Zeta (Mode 1) | `RLYHLPA` (7 aa) | 90 nM | $-9.61\text{ kcal/mol}$ | $-8.02$ | **$-8.61\text{ kcal/mol}$** | **485 nM** | **$1.00\text{ kcal/mol}$** | Rittinger et al., Mol. Cell (1999) |
| **1QJB** | 14-3-3 Zeta (Mode 2) | `ARSHYPA` (7 aa) | 220 nM | $-9.08\text{ kcal/mol}$ | $-7.75$ | **$-8.25\text{ kcal/mol}$** | **893 nM** | **$0.83\text{ kcal/mol}$** | Rittinger et al., Mol. Cell (1999) |
| **1KNE** | HP1 Chromodomain | `QTARS` (5 aa) | 2.5 µM | $-7.64\text{ kcal/mol}$ | $-7.91$ | **$-7.31\text{ kcal/mol}$** | **4.4 µM** | **$0.33\text{ kcal/mol}$** | Jacobs & Khorasanizadeh, Science (2002) |
| **1CP3** | Caspase-3 (Covalent) | `DVAD` (4 aa) | 0.23 nM | $-13.15\text{ kcal/mol}$ | $-7.59$ | **$-8.62\text{ kcal/mol}$** | **478 nM** | **$4.53\text{ kcal/mol}$** | Rotonda et al., Nat. Struct. Biol. (1996) |
| **1OKV** | CDK2 / Cyclin A | `RRLIF` (5 aa) | 18.0 µM | $-6.47\text{ kcal/mol}$ | $-5.45$ | **$-8.27\text{ kcal/mol}$** | **862 nM** | **$1.80\text{ kcal/mol}$** | Cheng et al., J. Biol. Chem. (2006) |
| **1URC** | CDK2 / Cyclin A | `RKLFG` (5 aa) | 22.0 µM | $-6.35\text{ kcal/mol}$ | $-8.06$ | **$-8.45\text{ kcal/mol}$** | **640 nM** | **$2.10\text{ kcal/mol}$** | Lowe et al., J. Biol. Chem. (2002) |
| **1RST** | Streptavidin | `AWRHPQFG..` (9 aa) | 37.0 µM | $-6.04\text{ kcal/mol}$ | $-8.04$ | **$-9.10\text{ kcal/mol}$** | **214 nM** | **$3.06\text{ kcal/mol}$** | Schmidt et al., J. Mol. Biol. (1996) |
| **2DYH** | Keap1 Kelch Domain | `WRQDID` (6 aa) | 1.0 µM | $-8.18\text{ kcal/mol}$ | $-7.61$ | **$-8.55\text{ kcal/mol}$** | **537 nM** | **$0.37\text{ kcal/mol}$** | Jiang et al., Mol. Cell (2013) |
| **3FDO** | MDMX (MDM4) | `LTFEHYWA..` (12 aa) | 420 nM | $-8.69\text{ kcal/mol}$ | $-8.52$ | **$-10.14\text{ kcal/mol}$** | **37 nM** | **$1.45\text{ kcal/mol}$** | Popowicz et al., Cell Cycle (2007) |
| **2Z5T** | MDMX (MDM4) | `ETFSDLWK..` (11 aa) | 15 nM | $-10.68\text{ kcal/mol}$ | $-8.28$ | **$-9.05\text{ kcal/mol}$** | **231 nM** | **$1.63\text{ kcal/mol}$** | Pazgier et al., PNAS (2009) |
| **1MA3** | Sir2 Sirtuin | `RHKLMFKT` (8 aa) | 14.0 µM | $-6.62\text{ kcal/mol}$ | $-8.12$ | **$-8.24\text{ kcal/mol}$** | **906 nM** | **$1.62\text{ kcal/mol}$** | Avalos et al., Mol. Cell (2002) |
| **3UAL** | 14-3-3 Sigma | `RSFEPFG` (7 aa) | 3.5 µM | $-7.44\text{ kcal/mol}$ | $-8.22$ | **$-8.58\text{ kcal/mol}$** | **518 nM** | **$1.14\text{ kcal/mol}$** | Molzan et al., ACS Chem. Biol. (2010) |
| **2GV2** | MDM2 Oncoprotein | `FMEL` (4 aa) | 45 nM | $-10.02\text{ kcal/mol}$ | $-7.23$ | **$-8.33\text{ kcal/mol}$** | **790 nM** | **$1.69\text{ kcal/mol}$** | Grasberger et al., J. Med. Chem. (2005) |
| **1CWE** | Abl SH3 Domain | `QEEIP` (5 aa) | 1.8 µM | $-7.83\text{ kcal/mol}$ | $-7.36$ | **$-8.32\text{ kcal/mol}$** | **801 nM** | **$0.49\text{ kcal/mol}$** | Pisabarro et al., J. Mol. Biol. (1998) |
| **1DDV** | InaD PDZ Domain | `TPPSPF` (6 aa) | 500 nM | $-8.59\text{ kcal/mol}$ | $-7.75$ | **$-8.30\text{ kcal/mol}$** | **831 nM** | **$0.29\text{ kcal/mol}$** | Kimple et al., Nature (2001) |
| **1EG4** | N-WASP EVH1 Domain | `NMTPYRSP..` (13 aa) | 2.0 µM | $-7.78\text{ kcal/mol}$ | $-7.98$ | **$-8.13\text{ kcal/mol}$** | **1.1 µM** | **$0.35\text{ kcal/mol}$** | Peterson et al., Nat. Struct. Biol. (2000) |
| **1NX1** | CtBP Corepressor | `DAIDALSS..` (11 aa) | 1.8 µM | $-7.83\text{ kcal/mol}$ | $-8.38$ | **$-8.97\text{ kcal/mol}$** | **267 nM** | **$1.14\text{ kcal/mol}$** | Kumar et al., Mol. Cell (2002) |
| **1OAI** | RanBP1 | `DSGFSFGS..` (9 aa) | 4.0 µM | $-7.36\text{ kcal/mol}$ | $-7.76$ | **$-8.61\text{ kcal/mol}$** | **488 nM** | **$1.25\text{ kcal/mol}$** | Vetter et al., Nature (1999) |
| **1T7F** | Androgen Receptor LBD | `GLLWDLLT` (8 aa) | 1.1 µM | $-8.12\text{ kcal/mol}$ | $-8.07$ | **$-9.00\text{ kcal/mol}$** | **252 nM** | **$0.88\text{ kcal/mol}$** | Hur et al., PLoS Biol. (2004) |
| **2BBA** | Syntenin PDZ Domain | `NYLFSPNG..` (14 aa) | 3.2 µM | $-7.50\text{ kcal/mol}$ | $-9.08$ | **$-9.58\text{ kcal/mol}$** | **95 nM** | **$2.08\text{ kcal/mol}$** | Kang et al., Structure (2003) |
| **2FMF** | CheY Chemotaxis Protein | `QDQVDDLL..` (13 aa) | 4.5 µM | $-7.29\text{ kcal/mol}$ | $-7.31$ | **$-8.75\text{ kcal/mol}$** | **385 nM** | **$1.46\text{ kcal/mol}$** | Zhao et al., Genes Dev. (2002) |
| **3EQS** | MDM2 Oncoprotein | `TSFAEYWN..` (11 aa) | 5.0 nM | $-11.32\text{ kcal/mol}$ | $-8.63$ | **$-9.72\text{ kcal/mol}$** | **76 nM** | **$1.60\text{ kcal/mol}$** | Pazgier et al., PNAS (2009) |
| **1JWG** | SspB Adaptor Protein | `DEDLLHI` (7 aa) | 170 nM | $-9.23\text{ kcal/mol}$ | $-8.40$ | **$-8.48\text{ kcal/mol}$** | **603 nM** | **$0.75\text{ kcal/mol}$** | Levchenko et al., Science (2000) |
| **1CZY** | Rad21 Cleavage Fragment | `PQQATDD` (7 aa) | 1.5 µM | $-7.94\text{ kcal/mol}$ | $-7.52$ | **$-8.33\text{ kcal/mol}$** | **785 nM** | **$0.39\text{ kcal/mol}$** | Haering et al., Mol. Cell (2004) |
| **2QOS** | Complement Protein C8 | `LRYDSTAE..` (11 aa) | 850 nM | $-8.28\text{ kcal/mol}$ | $-8.61$ | **$-9.13\text{ kcal/mol}$** | **203 nM** | **$0.85\text{ kcal/mol}$** | Lovelace et al., J. Biol. Chem. (2008) |
| **2R7G** | Retinoblastoma Protein (Rb) | `PPTLHELY..` (10 aa) | 2.2 µM | $-7.71\text{ kcal/mol}$ | $-8.65$ | **$-8.74\text{ kcal/mol}$** | **390 nM** | **$1.03\text{ kcal/mol}$** | Lee et al., Genes Dev. (2002) |
| **2VJ0** | Adaptin Appendage Domain | `PKGWVTFE` (8 aa) | 6.8 µM | $-7.05\text{ kcal/mol}$ | $-8.13$ | **$-8.85\text{ kcal/mol}$** | **325 nM** | **$1.80\text{ kcal/mol}$** | Edeling et al., Structure (2006) |
| **3P8F** | Matriptase (Cyclic Inhibitor) | `GRCTKSIP..` (14 aa) | 0.9 nM | $-12.34\text{ kcal/mol}$ | $-9.32$ | **$-10.25\text{ kcal/mol}$** | **31 nM** | **$2.09\text{ kcal/mol}$** | Farady et al., J. Mol. Biol. (2007) |
| **1LVM** | TEV Protease | `ENLYFQ` (6 aa) | 40.0 µM | $-5.99\text{ kcal/mol}$ | $-9.22$ | **$-8.57\text{ kcal/mol}$** | **526 nM** | **$2.58\text{ kcal/mol}$** | Phan et al., J. Biol. Chem. (2002) |
| **3QKK** | Bcl-xL | `GRPRTTSF..` (10 aa) | 8.0 nM | $-11.04\text{ kcal/mol}$ | $-8.42$ | **$-8.48\text{ kcal/mol}$** | **610 nM** | **$2.56\text{ kcal/mol}$** | Lee et al., Cell Death Differ. (2009) |
| **1KL8** | Shank3 PDZ Domain | `IPGKRTES..` (19 aa) | 2.5 µM | $-7.64\text{ kcal/mol}$ | $-8.55$ | **$-9.96\text{ kcal/mol}$** | **50 nM** | **$2.32\text{ kcal/mol}$** | Im et al., J. Biol. Chem. (2003) |

### Generalization Summary & Statistical Controls (4 Cohorts, `scripts/run_pepgroove_v140_validation.py`, `scripts/run_reviewer_controls.py`):
- **Mean Predictor ($\Delta G = -8.71\text{ kcal/mol}$):** C1 $\text{MAE}=1.59$ / $\text{RMSE}=1.96$, C2 $1.42/1.70$, C3 $1.46/1.71$, C4 $1.35/1.59$.
- **1,000-Permutation Receptor Controls (Shipped Production Ensemble):**
  - **C1 ($N=52$, obs $r = 0.564$):** Shuffling Receptor ESM-2 lowers $r$ to $0.457 \pm 0.039$ ($p = 0.003$); shuffling Receptor ESM-2 + 3D/HADDOCK drops $r$ to $0.357 \pm 0.085$ ($p = 0.006$).
  - **C3 ($N=46$, obs $r = 0.569$):** Shuffling Receptor ESM-2 lowers $r$ to $0.487 \pm 0.038$ ($p = 0.014$); shuffling Receptor ESM-2 + 3D/HADDOCK drops $r$ to $0.374 \pm 0.090$ ($p = 0.016$).
  - **C4 ($N=22$, obs $r = 0.516$):** Neither permutation reaches $p < 0.05$ (`0.476 ± 0.049, p = 0.214` for Rec-ESM2; `0.307 ± 0.149, p = 0.092` for Rec-ESM2+3D).
- **Within-Family Ranking & Contrastive Specificity Controls:**
  - Within-family demeaned $r = 0.176$ (crystal) / $0.175$ (de novo) across 7 external families ($N=23$); training Nested $5\times 4$ `GroupKFold` OOF (`91` families $n \ge 2$, $n=1,259$): pooled demeaned $r = 0.377$, $\rho = 0.315$ (up from $0.237$ / $0.256$ in `v1.14.0`).
  - Composition-matched scrambled decoys (`N=52`): `binder_probability AUC = 0.705` (Wilcoxon $p = 4.10 \times 10^{-5}$, `37/52` native wins; vs raw $\Delta G^\circ$ `AUC = 0.510`). Cross-target mismatches (`N=52`): `p_target AUC = 0.687`, `binder_probability AUC = 0.583` (vs raw $\Delta G^\circ$ `AUC = 0.502`). In 5-fold receptor-family-disjoint `GroupKFold` OOF (`N=1,451`, validation-only bijective derangement): `p_order Scrambled AUC = 0.689` (`binder_probability AUC = 0.641`) and `p_target Cross-Target AUC = 0.603` (`binder_probability AUC = 0.546`).

### Feature-Block Ablations (Reconciled Grouped CV & External Cohorts) + PRODIGY v2.5.1:
*(Sequence/Tower A CV rows span all `N=1,451` complexes; `†` Tower B & 3D/Physics CV rows are evaluated strictly on the `N=733` exact non-imputed crystallographic subset).*

| Baseline / Component | Grouped CV (Reconciled OOF) $r$ / MAE | Cohort 1 ($N=52$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 3 ($N=46$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 4 ($N=22$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Training Baseline** (`1,451` / `733†`) | $-0.157$ / $1.22$ (`-0.134` / `1.51†`) | — / $1.59$ / — | — / $1.46$ / — | — / $1.35$ / — |
| **PRODIGY v2.5.1 (Crystal, $N=50$)** | — | $0.261$ / $2.01$ / $0.575$ | $0.116$ / $1.91$ / $0.561$ | $0.212$ / $1.66$ / $0.653$ |
| **PRODIGY v2.5.1 (De Novo v1.15 Poses, $N=52$)** | — | $0.264$ / $2.04$ / $0.599$ | $0.222$ / $1.77$ / $0.621$ | $0.174$ / $1.44$ / $0.552$ |
| **HADDOCK-Inspired Physics Only†** | $-0.014$ / $1.85†$ ($\rho=0.185†$) | $0.388$ / $1.48$ / $0.695$ | $0.410$ / $1.29$ / $0.696$ | $0.419$ / $1.04$ / $0.743$ |
| **37D Sequence-Intrinsic ML** | $0.410$ / $1.08$ | $0.341$ / $1.52$ / $0.670$ | $0.470$ / $1.34$ / $0.693$ | $0.526$ / $1.32$ / $0.733$ |
| **Peptide-Only (53D, No Rec)** | $0.434$ / $1.06$ | $0.435$ / $1.48$ / $0.696$ | $0.490$ / $1.31$ / $0.684$ | $0.496$ / $1.31$ / $0.657$ |
| **ESM-2 Only (32D Pep+Rec PCA-16)** | **$0.516$** / **$1.01$** | **$0.596$** / **$1.34$** / $0.754$ | **$0.606$** / **$1.20$** / $0.747$ | $0.467$ / $1.24$ / $0.714$ |
| **Tower A Only (71D, no 3D/Phys)** | $0.510$ / $1.02$ | $0.590$ / $1.36$ / $0.753$ | $0.596$ / $1.22$ / $0.739$ | **$0.533$** / $1.22$ / **$0.743$** |
| **Tower B Ver3D Only (130D ET)†** | $0.477$ / $1.29†$ ($\rho=0.479†$) | $0.505$ / $1.45$ / $0.693$ | $0.483$ / $1.31$ / $0.676$ | $0.344$ / $1.32$ / $0.638$ |
| **Pos-Ridge Stack ($w_{\text{phys}}=0$, v1.15.0 CV)** | $0.512$ / $1.02$ (`0.473` / `1.28†`) | $0.575$ / $1.39$ / $0.733$ | $0.572$ / $1.25$ / $0.718$ | $0.490$ / $1.26$ / $0.714$ |
| **PepGroove v1.15.0 Full (Crystal)** | $0.512$ / $1.02$ (`0.473` / `1.28†`) | $0.550$ / $1.40$ / $0.721$ | $0.563$ / $1.25$ / $0.708$ | $0.489$ / $1.27$ / $0.705$ |
| **PepGroove v1.15.0 Full (De Novo)** | — | $0.546$ / $1.40$ / $0.718$ | $0.571$ / $1.25$ / $0.710$ | $0.517$ / $1.25$ / $0.714$ |

*Holm–Bonferroni-corrected Steiger $Z$-tests (`9` comparisons):* PepGroove vs PRODIGY C3 Crystal ($p_{\text{raw}} = 0.00811, p_{\text{Holm}} = 0.073$), C1 De Novo ($p_{\text{raw}} = 0.0448, p_{\text{Holm}} = 0.313$), C3 De Novo ($p_{\text{raw}} = 0.0198, p_{\text{Holm}} = 0.158$), C1 Crystal ($p_{\text{raw}} = 0.0642, p_{\text{Holm}} = 0.385$); Full vs ESM-2 only ($p_{\text{raw}} = 0.175\text{–}0.746, p_{\text{Holm}} = 0.877\text{–}1.0$); Full De Novo vs Crystal ($p_{\text{raw}} = 0.356\text{–}0.606, p_{\text{Holm}} = 1.0$).

### Training Corpus 3D Feature Derivation Breakdown ($N=1,451$):
- `733` complexes (`731` `verified_hetero_peptide_3d` + `2` `pdbbind_original`): **Exact 3D Coordinates (wwPDB Crystallographic)** (`411` PPB-Affinity + `322` cached two-chain heteromeric PDBbind complexes recovered by `scripts/recover_exact_3d_descriptors.py`). Tower B (`ver3d_et`) trains exclusively on these `733` complexes.
- `718` complexes (`705` `pdbbind_original` + `13` `verified_hetero_peptide_3d`): deterministic 37D sequence biophysics paired with seeded empirical interface prior placeholders (single-chain fusions, NMR ensembles without an isolated $<45$-aa peptide chain, or 3 missing cache accessions; excluded from Tower B and 3D/physics CV evaluation).

---

## 4. Architectural Comparison & Qualitative Positioning

To contextualize PepGroove alongside established macromolecular docking suites (note that GPU co-folding and Rosetta/HADDOCK web servers were not re-executed locally on our CPU-only Xeon workstation; direct empirical runtime/accuracy comparisons in this repository cover `AutoDock Vina v1.2.5`, `PRODIGY v2.5.1`, and `PepGroove` on identical hardware):

| Tool | Physics & Scoring Engine | Peptide Conformational Strategy | Solution $\Delta G$ / $K_d$ Output | Compute Time / Complex | Membrane Mode |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **PRODIGY v2.5.1** *(executed locally)* | Interfacial contact-type linear model | Evaluates input PDB pose | Crystal $r=0.261$ C1, $0.116$ C3; DeNovo $r=0.264$ C1 ($N=50\text{–}52$) | $3.49\text{ s}$ (CPU) | ❌ None |
| **AutoDock Vina v1.2.5 (Rigid Conformer)** *(executed locally)* | Empirical grid potential | Torsionless pre-built `PeptideBuilder` pose | Uncalibrated docking score | $18.72\text{ s}$ mean (7-fold CPU) | ❌ None |
| **AutoDock Vina v1.2.5 (Flexible)** *(executed locally)* | Empirical grid potential | Full torsional search (`>30` active torsions) | Uncalibrated docking score | `1/7` finished (`48.46 s`), `6/7` timeout `>60 s` | ❌ None |
| **GNINA / Vinardo** *(literature ref.)* | CNN / Modified Vina | Flexible / semi-flexible MC | Empirical score / empirical $\text{p}K_d$ | Minutes (GPU/CPU) | ❌ None |
| **HADDOCK 2.4 / HDOCK** *(literature ref.)* | CNS/OPLS / Hybrid FFT | Restrained simulated annealing / rigid FFT | Uncalibrated HADDOCK / contact score | $5\text{–}30\text{ min}$ | ❌ None |
| **Rosetta FlexPepDock / ADCP** *(literature ref.)* | Rosetta MC / Fragment assembly | Flexible backbone & sidechain packing | REU / Empirical score | $15\text{–}120\text{ min}$ | ❌ None |
| **AlphaFold-Multimer / AF3 / Boltz-2** *(literature ref.)* | Deep co-folding | Full end-to-end 3D folding | Confidence (`pLDDT`, `ipTM`; Boltz-2 affinity) | Minutes (GPU) | ❌ None |
| **PepGroove (`v1.14.0`)** *(executed locally)* | **Cartesian SVD + HADDOCK + ESM-2 Dual-Tower** | **De novo `PeptideBuilder` ($\alpha, \beta, \text{PPII}$) + 6-DOF simplex** | **Held-out $r=0.518\text{–}0.579$, $\text{MAE}=0.94\text{–}1.38\text{ kcal/mol}$** | **$1.3\text{–}8.0\text{ s}$ (`mean 3.02 s`, 20-core CPU)** | **⚠️ Auxiliary MPI filter (`AUC=0.581–0.660`)** |

---

## 5. Multi-Target CAPRI & DockQ Pose Recovery ($N=52$ & 7-Fold Vina Test)

### Full $N=52$ External CAPRI & DockQ Recovery (`scripts/benchmark_n52_docking_and_scoring.py`):
Under official CAPRI criteria and DockQ (`pepgroove/benchmark.py`: ordinal peptide sequence indexing when lengths match, residue–residue $<5.0\text{ \AA}$ heavy-atom $F_{\text{nat}}$, interface-backbone Kabsch $I\text{-RMSD}$, and DockQ):
- **De Novo `PeptideBuilder` Docking ($N=52$, site-directed box):** **53.8% ($28/52$) CAPRI Acceptable+** (`20` Acceptable `*`, `6` Medium `**`, `2` High `***`, `24` Incorrect), **median $\text{DockQ} = 0.257$** (**$57.7\% = 30/52$ with $\text{DockQ} \ge 0.23$**), median $L\text{-RMSD}_{\text{bb}} = 9.46\text{ \AA}$ (mean $10.00\text{ \AA}$), median $I\text{-RMSD} = 3.13\text{ \AA}$ ($33/52 = 63.5\% \le 4.0\text{ \AA}$), median $F_{\text{nat}} = 16.2\%$ (mean $21.0\%$).
- **Bound Crystal Redocking ($N=52$):** **75.0% ($39/52$) CAPRI Acceptable+** (`15` Acceptable `*`, `6` Medium `**`, `18` High `***`, `13` Incorrect), **median $\text{DockQ} = 0.472$** (**$80.8\% = 42/52$ with $\text{DockQ} \ge 0.23$**), median $L\text{-RMSD}_{\text{bb}} = 5.85\text{ \AA}$ (mean $6.39\text{ \AA}$), median $I\text{-RMSD} = 1.85\text{ \AA}$ ($44/52 = 84.6\% \le 4.0\text{ \AA}$), median $F_{\text{nat}} = 36.5\%$ (mean $46.5\%$).
- **Blind LIGSITE Pocket Recall ($N=52$ receptors, `detect_surface_cavities` v1.15.0):** Flood-fill open-mouth solvent concavity ranking raises Top-1 centroid recall within $\le 8\text{ \AA}$ (`<= 10 Å`) from `9.6%` to **`50.0%` (`53.8%`)**, median offset `8.60 Å`, interface-residue recall `0.458`; Top-5 cavities = **`65.4%` (`73.1%`)** within `8 Å` (`10 Å`), median offset `6.33 Å`, interface-residue recall `0.680`.

### Live 7-Fold Comparison Against AutoDock Vina (Identical `PeptideBuilder` Conformers):
Reproducible via `python scripts/reproduce_table3_capri.py` (outputs saved to `benchmarks/table3_live_capri_report.json`):

| PDB (Fold, Sequence) | Method | $L\text{-RMSD}_{\text{bb}}$ | $I\text{-RMSD}$ | $F_{\text{nat}}$ | CAPRI Tier | Runtime (20-core CPU) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **1DKX** (`Hsp70`, `NRLLLTG`) | **PepGroove Native** | **$10.80\text{ \AA}$** | **$3.26\text{ \AA}$** | $21.4\%$ | **Acceptable (\*)** | **5.57 s** |
| | AutoDock Vina (Rigid Conformer) | $11.98\text{ \AA}$ | $3.52\text{ \AA}$ | $26.2\%$ | Acceptable (\*) | 16.34 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1AWR** (`CypA`, `HAGPIA`) | **PepGroove Native** | **$5.12\text{ \AA}$** | **$1.56\text{ \AA}$** | **$36.7\%$** | **Medium (\*\*)** | **4.84 s** |
| | AutoDock Vina (Rigid Conformer) | $8.97\text{ \AA}$ | $2.63\text{ \AA}$ | $26.7\%$ | Acceptable (\*) | 8.76 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1CKA** (`SH3`, `PPPALPPKK`) | PepGroove Native | $6.03\text{ \AA}$ | $2.47\text{ \AA}$ | $35.7\%$ | Acceptable (\*) | **3.46 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$4.48\text{ \AA}$** | **$1.73\text{ \AA}$** | **$57.1\%$** | **Medium (\*\*)** | 16.43 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1YCR** (`MDM2`, `ETFSDLWKLLPEN`) | **PepGroove Native** | **$5.03\text{ \AA}$** | **$2.03\text{ \AA}$** | **$45.8\%$** | **Acceptable (\*)** | **5.68 s** |
| | AutoDock Vina (Rigid Conformer) | $14.32\text{ \AA}$ | $6.05\text{ \AA}$ | $10.4\%$ | Incorrect | 49.00 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1BE9** (`PDZ`, `KQTSV`) | **PepGroove Native** | **$5.75\text{ \AA}$** | **$1.65\text{ \AA}$** | **$37.9\%$** | **Medium (\*\*)** | **3.35 s** |
| | AutoDock Vina (Rigid Conformer) | $8.23\text{ \AA}$ | $2.32\text{ \AA}$ | $17.2\%$ | Acceptable (\*) | 8.03 s |
| | AutoDock Vina (Flexible) | $9.57\text{ \AA}$ | $2.81\text{ \AA}$ | $31.0\%$ | Acceptable (\*) | 48.46 s |
| **1VJ6** (`PDZ`, `YLVTSV`) | **PepGroove Native** | **$4.94\text{ \AA}$** | **$1.55\text{ \AA}$** | **$36.7\%$** | **Medium (\*\*)** | **3.34 s** |
| | AutoDock Vina (Rigid Conformer) | $6.93\text{ \AA}$ | $2.17\text{ \AA}$ | $20.0\%$ | Acceptable (\*) | 10.79 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |
| **1ER8** (`Protease`, `HPFHLLVY`) | **PepGroove Native** | $9.19\text{ \AA}$ | $2.38\text{ \AA}$ | **$23.1\%$** | **Acceptable (\*)** | **9.93 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$7.76\text{ \AA}$** | **$2.00\text{ \AA}$** | $15.4\%$ | **Acceptable (\*)** | 21.70 s |
| | AutoDock Vina (Flexible) | — | — | — | Timeout (`>60 s`) | 60.0 s |

- Flexible AutoDock Vina (`Vina-Flex`) finishes on `1/7` short peptides (`1BE9` Acceptable `48.46 s`) and exceeds `60 s` on `6/7` targets.
- Multi-axis groove docking with Stage-2 HADDOCK polish achieves **`7/7` (`100%`) CAPRI Acceptable+** (`3` Medium `**`, `4` Acceptable `*`; mean `5.17 s`), surpassing torsion-frozen **AutoDock Vina (Rigid Conformer)** (`6/7`, `1` Medium `**`, `5` Acceptable `*`; mean `18.72 s`, `~3.6×` slower) on CPU. Top candidates can be refined with optional GPU AlphaFold-Multimer (`pepgroove alphafold`).

---

## 6. Prospective Post-2022 Benchmark ($N=15$, Dec 2022 – Aug 2025)

Evaluated via `scripts/benchmark_post2022_prospective.py` on **15 binary protein–peptide co-crystals** released strictly after training (`2022-12-28` to `2025-08-13`; training corpus ends at `2021`), including **`9/15` complexes with `<30%` global receptor sequence identity** (`22.2%–25.6%`) to all training receptors (`benchmarks/post2022_prospective_results.csv`, `benchmarks/post2022_prospective_report.json`):
- **Affinity Scoring:** End-to-end **de novo docked PepGroove `v1.15.0`** achieves Pearson **$r = 0.438$**, $\rho = 0.307$, $\text{MAE} = 1.051\text{ kcal/mol}$, $\text{RMSE} = 1.211$ (**crystal scoring**: $r = 0.411$, $\rho = 0.275$, $\text{MAE} = 1.095$), clearly outperforming **PRODIGY** (`N=13` succeeded, failing on 4–7 aa `8TTU`/`8TTV`: $r = 0.017$, $\rho = 0.154$, $\text{MAE} = 1.608$, $\text{RMSE} = 1.935$). On the narrow-range `<30%`-identity subset (`N=9`, where mean-predictor `MAE = 0.694`), correlation remains modest ($r = 0.216$ de novo / $0.137$ crystal, $\text{MAE} = 1.049 / 1.043$).
- **Blind Pocket & De Novo Pose Recovery:** Blind LIGSITE Top-1 (`<= 8 Å`) = **`33.3%` (`5/15`)**, Top-5 (`<= 8 Å` / `<= 10 Å`) = **`53.3%` (`8/15`) / `66.7%` (`10/15`)** (median offset `7.59 Å`). Site-directed de novo docking recovers **`40.0%` (`6/15`) CAPRI Acceptable+** (`4` Acceptable `*`, `2` Medium `**`) and **`46.7%` (`7/15`) `DockQ >= 0.23`**, median $F_{\text{nat}} = 17.8\%$, median $I\text{-RMSD} = 4.13\text{ \AA}$.
- **Contrastive Specificity Controls:** Using `binder_probability`, native binders separate composition-matched scrambled peptides at **`AUC = 0.727`** (vs `0.482` using `ml_delta_g`) and cross-target mismatches at **`AUC = 0.547`**.

---

## 7. Mutational $\Delta\Delta G$ & Hotspot Validation (SKEMPI 2.0 + Alanine Scan)

### Quantitative SKEMPI 2.0 Binary Complex Evaluation (`scripts/validate_optimize_hit_skempi.py`):
Evaluated across all **$N=55$ single peptide-chain mutations** in 9 binary protein–peptide complexes (`1F47`, `1KNE`, `1SMF`, `3EQS`, `3EQY`, `3LNZ`, `3RF3`, `4J2L`, `5XCO`):
- **PepGroove `v1.15.0` (joint $12\times 12$ $(\chi_1, \chi_2)$ rotamers + 11.0 Å local flexible receptor sidechain UFF relaxation + `[-6, +6]` clamp, $N=55$):** Pearson $r = \mathbf{0.555}$ ($p = 1.09 \times 10^{-5}$, cluster 95% CI `[0.234, 0.834]`), Spearman $\rho = \mathbf{0.580}$ ($p = 3.41 \times 10^{-6}$, cluster CI `[0.260, 0.757]`), $\text{MAE} = 1.389\text{ kcal/mol}$, directional sign accuracy $= \mathbf{80.0\%}$ (`44/55`); **clipped == unclipped** (`3RF3 AC495K` `+349.76` steric spike eliminated cleanly to `+17.04`).
- **Trivial Geometric / Prior Baselines ($N=55$, pre-specified constants not fitted on SKEMPI):**
  - Majority-class predictor (destabilizing): `85.5%` sign accuracy (`>80.0%`).
  - Fixed Chothia/Horton–Lewis proportionality proxy `-0.025 * ΔBSA`: $r = \mathbf{0.661}$ ($p = 4.01 \times 10^{-8}$, cluster CI `[0.452, 0.812]`), $\rho = 0.612$, $\text{MAE} = 1.185\text{ kcal/mol}$, sign accuracy `69.1%`.
  - Fixed heuristic `0.015 * |ΔVol|` (Zamyatnin): $r = 0.572$ ($p = 4.99 \times 10^{-6}$), $\rho = 0.451$, $\text{MAE} = 1.209\text{ kcal/mol}$, sign accuracy `85.5%`.
- **Alanine-Scanning Subset ($N=46$, `6` PDBs):** Pearson $r = \mathbf{0.772}$ ($p = 3.44 \times 10^{-10}$, cluster CI `[0.471, 0.915]`), Spearman $\rho = \mathbf{0.705}$ ($p = 4.60 \times 10^{-8}$, cluster CI `[0.480, 0.816]`), $\text{MAE} = 1.459$, sign accuracy $= \mathbf{84.8\%}$ (vs `-dBSA` $r=0.648, \rho=0.592$ and `|dVol|` $r=0.601, \rho=0.497$).
- **Zero-Training-PDB-Overlap Subset ($N=14$: `3EQS` + `1KNE`):** Pearson $r = \mathbf{0.651}$ ($p = 0.0117$), Spearman $\rho = 0.279$ ($p = 0.333$), $\text{MAE} = 1.520\text{ kcal/mol}$, sign accuracy $= 64.3\%$.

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

# 6. SKEMPI 2.0 experimental mutational ddG validation (N=55 binary peptide mutations + dBSA/dVol baselines):
PYTHONPATH=. python scripts/validate_optimize_hit_skempi.py

# 7. Prospective Post-2022 binary benchmark (N=15 complexes, Dec 2022 - Aug 2025):
PYTHONPATH=. python scripts/benchmark_post2022_prospective.py

# 8. Automated pytest suite:
PYTHONPATH=. pytest tests/ -q
```
