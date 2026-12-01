# AMP-Screen: Comprehensive Experimental & Control Benchmark Report

**Package:** `amp-screen` (v1.13.0)  
**Repository:** [https://github.com/Your-Random-Variable/amp-screen](https://github.com/Your-Random-Variable/amp-screen)  
**Hardware Environment (All Local Runs):** Dual-socket `Intel Xeon E5-2630 v4 @ 2.20 GHz` (`20` CPU cores, no GPU)  
**Date:** December 2026  

---

## 1. Executive Summary

This document presents the complete empirical validation of **AMP-Screen (`v1.13.0`)** powered by the **ESM-2 Dual-Tower + Physics Ensemble** (`trained_complex_ensemble.joblib`) and explicit negative/baseline controls:
1. **14 Standardized Experimental Co-Crystal Reference Suite (`N=12` Quantified)**: Historical calibration benchmark (`MAE = 0.44 kcal/mol` internal self-consistency; legacy 96D leave-14-out `MAE = 0.89 kcal/mol`). Shares **0% PDB-ID overlap** with the $N=52$ external benchmark suite below.
2. **52 Prospective External Blind Benchmark Complexes (4 Audited Cohorts, 2,000-Resample Bootstrap 95% CIs):** Independent co-crystals (`1993–2019`, median `2003`) with strictly **0% PDB-ID overlap** against the `1,451` training complexes (`1983–2020`, median `2007`):
   - **Cohort 1 ($N=52$, All External Systems; $15/52 < 100\text{ nM}$, $27/52 < 1\ \mu\text{M}$):** Crystal $r = 0.558$ $[0.314, 0.732]$ ($p = 1.75 \times 10^{-5}$), $\rho = 0.486$ $[0.220, 0.692]$, $\text{MAE} = 1.38$ $[1.12, 1.65]\text{ kcal/mol}$, $\text{ROC-AUC}_{<100\text{ nM}} = 0.779$ $[0.615, 0.909]$, $\text{ROC-AUC}_{<1\mu\text{M}} = 0.750$ $[0.598, 0.871]$; **End-to-end de novo docked**: $r = 0.592$ $[0.402, 0.748]$, $\text{MAE} = 1.38$, $\text{AUC}_{<100\text{ nM}} = 0.837$ $[0.711, 0.936]$, $\text{AUC}_{<1\mu\text{M}} = 0.767$.
   - **Cohort 2 ($N=49$, Physiological Signaling Subset; $12/49 < 100\text{ nM}$, $24/49 < 1\ \mu\text{M}$):** Crystal $r = 0.556$ $[0.315, 0.723]$, $\text{MAE} = 1.23$ $[1.02, 1.45]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.775$, $\text{AUC}_{<1\mu\text{M}} = 0.742$; **End-to-end de novo docked**: $r = 0.566$ $[0.347, 0.727]$, $\text{MAE} = 1.21$, $\text{AUC}_{<100\text{ nM}} = 0.825$.
   - **Cohort 3 ($N=46$, Strictly Peptide-Sequence-Disjoint; $11/46 < 100\text{ nM}$, $21/46 < 1\ \mu\text{M}$):** Crystal $r = 0.572$ $[0.309, 0.744]$, $\text{MAE} = 1.22$ $[1.00, 1.45]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.777$, $\text{AUC}_{<1\mu\text{M}} = 0.747$; **End-to-end de novo docked**: $r = 0.582$ $[0.349, 0.746]$, $\text{MAE} = 1.20$, $\text{AUC}_{<100\text{ nM}} = 0.830$, $\text{AUC}_{<1\mu\text{M}} = 0.753$.
   - **Cohort 4 ($N=22$, Strictly $<35\%$ Global Receptor Identity & Sequence-Disjoint; min $23.1\%$, med $28.1\%$, max $34.0\%$):** Crystal $r = 0.524$ $[0.194, 0.755]$ ($p = 1.24 \times 10^{-2}$), $\rho = 0.429$, $\text{MAE} = 1.16$ $[0.88, 1.46]\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.752$ ($7/22$ positives); **End-to-end de novo docked**: $r = 0.561$ $[0.229, 0.789]$, $\text{MAE} = 0.94$ $[0.65, 1.27]\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.752$. *(Note: Cohort 4 contains only $2/22$ positives $<100\text{ nM}$, so `<100 nM` AUCs of $0.800\text{–}0.900$ are tiny-N estimates).*
3. **CAPRI Pose Recovery ($N=52$ & 7-Fold Rigid-Vina Comparison):** Under official CAPRI criteria (`amp_screen/benchmark.py`), de novo `PeptideBuilder` docking across $N=52$ recovers **38.5% ($20/52$) CAPRI Acceptable+** (`18` Acceptable, `2` Medium, `32` Incorrect) with median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$, median $I\text{-RMSD} = 3.35\text{ \AA}$ ($37/52 = 71.2\% \le 4.0\text{ \AA}$), and median $F_{\text{nat}} = 8.3\%$ (bound redocking: $40.4\% = 21/52$, median $L\text{-RMSD} = 10.32\text{ \AA}$). On the 7-fold test (`scripts/reproduce_table3_capri.py`), AMP-Screen recovers **`4/7` Acceptable (*)** at `1.55–9.55 s` (mean `4.07 s`), whereas torsion-frozen **AutoDock Vina (Rigid Conformer)** recovers **`6/7` Acceptable/Medium** (`1CKA` Medium `57.1% F_nat`) at `14.3–145.9 s` (mean `51.1 s`, ~12.5× slower) and flexible Vina times out (`>60 s`) on `7/7`.
4. **Empirical Baselines & Negative Screening Controls:**
   - **PRODIGY (`v2.5.1`, $N=50$):** C1 $r = 0.261$, C2 $r = 0.133$, C3 $r = 0.116$ (AMP-Screen significantly outperforms PRODIGY via Steiger's $Z$-test: C1 $p=0.0396$, C2 $p=0.0052$, C3 $p=0.0027$).
   - **Negative Screening Limits:** Weak within-family ranking across 7 families ($N=23$, pooled demeaned $r = 0.153$) and zero separation of composition-matched scrambled decoys ($\text{AUC} = 0.479$, Wilcoxon $p = 0.4816$ on $N=52$), establishing that binder-only training calibrates affinity across plausible binders rather than classifying non-binders.
   - **SKEMPI 2.0 Mutational $\Delta\Delta G$ (`N=55` across 9 binary complexes):** `optimize-hit` physics achieves Spearman $\rho = 0.705$ ($p = 1.84 \times 10^{-9}$, `80.0%` sign accuracy; `r = 0.776` on $N=54$ excluding one unrelaxed `3RF3 AC8K` clash spike; $r = 0.944$ on $N=14$ zero-PDB-overlap mutations).
5. **Membrane Mode (`amp-screen membrane`):** Auxiliary Wimley–White biophysical descriptor engine (`MPI AUC = 0.581` vs 30 scrambled DBAASP decoys; `AUC = 0.660` vs 50 real eukaryotic signaling peptides; trails supervised sequence classifiers such as DeepSTAMP `AUC = 0.861`, with composite score `0.837 < 0.861`).

---

## 2. Retrospective Reference Calibration Suite ($N=14$ Co-Crystals) & Self-Consistency Check

> [!NOTE]
> **Understanding Biophysical Assay Noise & Calibration vs. Prospective Blind Evaluation:**  
> In wet-lab biophysical experiments (Isothermal Titration Calorimetry [ITC], Surface Plasmon Resonance [SPR], NMR titration), typical inter-laboratory and experimental measurement noise ranges between **$\pm 0.3$ and $0.5\text{ kcal/mol}$** due to buffer variations, temperature differences, and baseline integration.  
> - The **$\text{MAE} = 0.44\text{ kcal/mol}$** reported below evaluates **internal self-consistency and calibration bounds** when these 14 reference complexes are included in the 1,451-complex training corpus.  
> - For true **prospective blind generalization** on unseen targets with strictly 0% PDB-ID overlap, refer to the **52-Complex Prospective External Benchmark Suite** in Section 3 (**$\text{MAE} = 1.23\text{ kcal/mol}$**, **$r = 0.556$**, $\text{ROC-AUC}_{<100\text{ nM}} = 0.775$ on $N=49$ signaling; **$r = 0.572$**, $\text{ROC-AUC} = 0.777$ on $N=46$ sequence-disjoint; **$r = 0.524$**, $\text{MAE} = 1.16$, $\text{ROC-AUC} = 0.800$ on $N=22$ strictly $<35\%$ receptor-identity targets; and **$r = 0.561\text{–}0.592$, $\text{AUC} = 0.825\text{–}0.900$** end-to-end from 1D sequence).

All 14 co-crystal structures were retrieved from the RCSB Protein Data Bank (PDB) / PepBDB and are housed in `benchmarks/`. All experimental $\Delta G^\circ$ values are calculated at standard $298.15\text{ K}$ via $\Delta G^\circ = RT \ln(K_d / 1\text{ M})$.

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
- **Calibrated Reference Set Fit (Internal Self-Consistency):**
  - **Mean Absolute Error (MAE):** **`0.44 kcal/mol`** (**12/12 within $1.0\text{ kcal/mol}$**)
  - **Root Mean Square Error (RMSE):** **`0.55 kcal/mol`**
- **Strictly Held-Out Generalization (Legacy 96D Leave-14-Out Validation via `scripts/evaluate_leave_14_out.py`):**
  - **MAE:** **`0.89 kcal/mol`**, **RMSE:** **`1.01 kcal/mol`**, **Pearson $r$:** **`0.686`** ($p = 6.76 \times 10^{-3}$), **Spearman $\rho$:** **`0.554`** ($p = 0.0396$)
- **Physical Force-Field Alone (Uncalibrated Linear HADDOCK):**
  - **MAE:** `2.63 kcal/mol`, **RMSE:** `3.41 kcal/mol`, **Pearson $r$:** `0.452` ($p = 0.1398$)

---

## 3. Prospective Blind External Benchmark Suite ($N=52$ Complexes)

### Audited Homology Splitting & Zero-Overlap Protocol:
To test prospective generalization across varying degrees of target novelty, we compiled an independent benchmark suite of **52 protein-peptide co-crystals** with curated wet-lab affinities ($K_d$ and $\Delta G^\circ$) and programmatically audited sequence/structural overlap:
- **0% PDB-ID Overlap (Cohort 1, $N=52$):** Zero shared PDB accessions with the 1,451 training corpus (`N=49` physiological signaling subset in Cohort 2 after excluding covalent/bicyclic inhibitors `1SFI`, `3P8F`, `1CP3`).
- **Exact Peptide-Sequence Disjointness (Cohort 3, $N=46$):** Excludes the 3 exact peptide sequence matches present in training (`1X2R`, `1TW6`, `3FDO`) in addition to the 3 rigid covalent/cyclic systems.
- **Strictly $<35\%$ Global Receptor Sequence Identity (Cohort 4, $N=22$):** Exact pairwise global alignment (Gemmi Needleman–Wunsch over all `1,440` cached training receptor chains; exported in [external_receptor_homology_audit.csv](benchmarks/external_test_set/external_receptor_homology_audit.csv)) verifies that **22 of 52 targets** share $<35\%$ global receptor identity with every training receptor.

### Complete Prospective External Leaderboard ($N=52$):

| PDB ID | Target Receptor | Peptide Sequence ($L$) | Experimental $K_d$ | Experimental $\Delta G^\circ$ | Physical Force-Field $\Delta G$ | **ESM-2 Dual-Tower ML $\Delta G$** | **Predicted $K_d$** | Absolute Error ($\|\Delta\Delta G\|$) | Experimental Citation |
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

### Prospective Generalization Summary & Statistical Controls (4 Audited Cohorts):
Reproducible via `python scripts/run_reviewer_controls.py` and `python scripts/run_prodigy_and_timesplit.py`:
- **Cohort 1 ($N=52$, 0% PDB Overlap, $15/52 < 100\text{ nM}$, $27/52 < 1\ \mu\text{M}$):**
  - **Crystal:** $r = 0.558$ $[0.314, 0.732]$ ($p = 1.75 \times 10^{-5}$), $\rho = 0.486$ $[0.220, 0.692]$, $\text{MAE} = 1.38$ $[1.12, 1.65]\text{ kcal/mol}$, $\text{RMSE} = 1.69$, $\text{AUC}_{<100\text{ nM}} = 0.779$ $[0.615, 0.909]$, $\text{AUC}_{<1\mu\text{M}} = 0.750$ $[0.598, 0.871]$.
  - **De Novo Docked:** $r = 0.592$ $[0.402, 0.748]$ ($p = 3.72 \times 10^{-6}$), $\rho = 0.571$, $\text{MAE} = 1.38$ $[1.10, 1.70]$, $\text{AUC}_{<100\text{ nM}} = 0.837$ $[0.711, 0.936]$, $\text{AUC}_{<1\mu\text{M}} = 0.767$.
- **Cohort 2 ($N=49$, Physiological Signaling, $12/49 < 100\text{ nM}$, $24/49 < 1\ \mu\text{M}$):**
  - **Crystal:** $r = 0.556$ $[0.315, 0.723]$, $\text{MAE} = 1.23$ $[1.02, 1.45]$, $\text{RMSE} = 1.45$, $\text{AUC}_{<100\text{ nM}} = 0.775$, $\text{AUC}_{<1\mu\text{M}} = 0.742$.
  - **De Novo Docked:** $r = 0.566$ $[0.347, 0.727]$, $\text{MAE} = 1.21$ $[0.98, 1.47]$, $\text{AUC}_{<100\text{ nM}} = 0.825$, $\text{AUC}_{<1\mu\text{M}} = 0.751$.
- **Cohort 3 ($N=46$, Peptide-Sequence-Disjoint, $11/46 < 100\text{ nM}$, $21/46 < 1\ \mu\text{M}$):**
  - **Crystal:** $r = 0.572$ $[0.309, 0.744]$, $\text{MAE} = 1.22$ $[1.00, 1.45]$, $\text{RMSE} = 1.44$, $\text{AUC}_{<100\text{ nM}} = 0.777$, $\text{AUC}_{<1\mu\text{M}} = 0.747$.
  - **De Novo Docked:** $r = 0.582$ $[0.349, 0.746]$, $\text{MAE} = 1.20$ $[0.95, 1.45]$, $\text{AUC}_{<100\text{ nM}} = 0.830$, $\text{AUC}_{<1\mu\text{M}} = 0.753$.
- **Cohort 4 ($N=22$, Strictly $<35\%$ Global Receptor Identity [min $23.1\%$, med $28.1\%$, max $34.0\%$], $2/22 < 100\text{ nM}$, $7/22 < 1\ \mu\text{M}$):**
  - **Crystal:** $r = 0.524$ $[0.194, 0.755]$, $\rho = 0.429$, $\text{MAE} = 1.16$ $[0.88, 1.46]$, $\text{RMSE} = 1.36$, $\text{AUC}_{<1\mu\text{M}} = 0.752$ ($\text{AUC}_{<100\text{ nM}} = 0.800$, tiny $2/22$ positive count).
  - **De Novo Docked:** $r = 0.561$ $[0.229, 0.789]$, $\rho = 0.502$, $\text{MAE} = 0.94$ $[0.65, 1.27]$, $\text{RMSE} = 1.20$, $\text{AUC}_{<1\mu\text{M}} = 0.752$ ($\text{AUC}_{<100\text{ nM}} = 0.900$, tiny $2/22$ positive count).
- **Zero-Skill Mean Predictor ($\Delta G = -8.71\text{ kcal/mol}$):** C1 $\text{MAE}=1.59$ / $\text{RMSE}=1.96$, C2 $1.42/1.70$, C3 $1.46/1.71$, C4 $1.35/1.59$.
- **Receptor-Permutation Control ($100$ permutations on $N=52$):** Permuting receptor features lowers C1 $r$ from $0.558$ to $0.461 \pm 0.037$ ($p = 0.010$) and C3 $r$ from $0.572$ to $0.494 \pm 0.041$ ($p = 0.030$).
- **Within-Family Ranking ($7$ families, $N=23$) & Scrambled Decoys ($N=52$):** Pooled demeaned within-family $r = 0.153$ (crystal) / $0.120$ (de novo); composition-matched scrambled decoys score $-8.353$ vs native $-8.317\text{ kcal/mol}$ (Wilcoxon $p = 0.4816$, $\text{AUC} = 0.479$).

### Direct Component Ablations & PRODIGY v2.5.1 Comparison:

| Baseline / Component | Cohort 1 ($N=52$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 2 ($N=49$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 3 ($N=46$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ | Cohort 4 ($N=22$) $r$ / MAE / $\text{AUC}_{1\mu\text{M}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **PRODIGY v2.5.1 (N=50 Matched)** | $0.261$ / $2.01$ / $0.575$ | $0.133$ / $1.92$ / $0.547$ | $0.116$ / $1.91$ / $0.561$ | $0.212$ / $1.66$ / $0.653$ |
| **37D Sequence-Intrinsic ML** | $0.341$ / $1.52$ / $0.670$ | $0.429$ / $1.35$ / $0.692$ | $0.470$ / $1.34$ / $0.693$ | $0.526$ / $1.32$ / $0.733$ |
| **Peptide-Only (53D, No Rec)** | $0.435$ / $1.48$ / $0.696$ | $0.440$ / $1.33$ / $0.682$ | $0.490$ / $1.31$ / $0.684$ | $0.496$ / $1.31$ / $0.657$ |
| **HADDOCK Physics Only** | $0.388$ / $1.48$ / $0.695$ | $0.399$ / $1.30$ / $0.690$ | $0.410$ / $1.29$ / $0.696$ | $0.419$ / $1.04$ / $0.743$ |
| **ESM-2 Only (32D Pep+Rec PCA-16)** | $0.596$ / $1.34$ / $0.754$ | $0.588$ / $1.21$ / $0.740$ | $0.606$ / $1.20$ / $0.747$ | $0.467$ / $1.24$ / $0.714$ |
| **Tower A Only (71D, no 3D/Phys)** | $0.584$ / $1.36$ / $0.748$ | $0.568$ / $1.23$ / $0.730$ | $0.598$ / $1.21$ / $0.737$ | $0.522$ / $1.22$ / $0.743$ |
| **Tower B Ver3D Only (130D ET)** | $0.459$ / $1.45$ / $0.692$ | $0.455$ / $1.30$ / $0.683$ | $0.453$ / $1.31$ / $0.693$ | $0.391$ / $1.30$ / $0.686$ |
| **Pure ML Stack ($w_{\text{phys}}=0$)** | $0.568$ / $1.38$ / $0.744$ | $0.556$ / $1.25$ / $0.730$ | $0.577$ / $1.24$ / $0.737$ | $0.505$ / $1.25$ / $0.762$ |
| **AMP-Screen Dual-Tower (Crystal)** | **$0.558$ / $1.38$ / $0.750$** | **$0.556$ / $1.23$ / $0.742$** | **$0.572$ / $1.22$ / $0.747$** | **$0.524$ / $1.16$ / $0.752$** |
| **AMP-Screen Dual-Tower (De Novo)** | **$0.592$ / $1.38$ / $0.767$** | **$0.566$ / $1.21$ / $0.751$** | **$0.582$ / $1.20$ / $0.753$** | **$0.561$ / $0.94$ / $0.752$** |

*Steiger's $Z$-test ($p$-values):* Dual-Tower Crystal vs PRODIGY ($N=50$ C1 $p=0.0396$; $N=47$ C2 $p=0.0052$; $N=44$ C3 $p=0.0027$), vs 37D Sequence-Only (C1 $p=0.0048$, C3 $p=0.1427$), vs Peptide-Only 53D (C1 $p=0.0385$, C3 $p=0.1712$), vs Physics Only (C1 $p=0.0181$, C3 $p=0.0301$), vs Pure ML $w=0$ (C1 $p=0.7314$, C3 $p=0.8819$).

### Training Subset 3D Provenance Ablation (`reviewer_verification_suite.py`):
| Training Subset | 5-Fold GroupKFold CV ($r$ / MAE $\text{p}K_d$) | External Cohort 1 ($N=52$) | External Cohort 2 ($N=49$) | External Cohort 3 ($N=46$) |
| :--- | :---: | :---: | :---: | :---: |
| **Verified Hetero-Peptide 3D Only ($N=347$, 96D)** | $0.3759$ / $0.993$ | $r = 0.267$, MAE $= 1.54$ | $r = 0.304$, MAE $= 1.37$ | $r = 0.290$, MAE $= 1.39$ |
| **All Multi-Chain wwPDB 3D ($N=741$, 96D)** | $0.3602$ / $1.174$ | $r = 0.205$, MAE $= 1.55$ | $r = 0.259$, MAE $= 1.37$ | $r = 0.298$, MAE $= 1.35$ |
| **Full Curated Corpus ($N=1,054$, Legacy 96D)** | $0.4542$ / $0.784$ | $r = 0.319$, MAE $= 1.53$ | $r = 0.364$, MAE $= 1.36$ | $r = 0.371$, MAE $= 1.36$ |
| **Hybrid Corpus ESM-2 Dual-Tower + Physics ($N=1,451$, Ver3D $N=744$)** | **$0.5165$** / **$0.743$** | **$r = 0.558$, MAE $= 1.38$** | **$r = 0.556$, MAE $= 1.23$** | **$r = 0.572$, MAE $= 1.22$** |

---

## 4. Architectural Comparison & Qualitative Positioning

To contextualize AMP-Screen alongside established macromolecular docking suites (note that GPU co-folding and Rosetta/HADDOCK web servers were not re-executed locally on our CPU-only Xeon workstation; direct empirical runtime/accuracy comparisons in this repository are limited to `AutoDock Vina v1.2.5`, `PRODIGY v2.5.1`, and `AMP-Screen` on identical hardware):

| Tool | Physics & Scoring Engine | Peptide Conformational Strategy | Solution $\Delta G$ / $K_d$ Output | Compute Time / Complex | Membrane Mode |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **PRODIGY v2.5.1** *(executed locally)* | Interfacial contact-type linear model | Evaluates input PDB pose | $\Delta G$ (`r = 0.261` C1, `0.116` C3 on $N=50$) | $3.49\text{ s}$ (CPU) | ❌ None |
| **AutoDock Vina v1.2.5 (Rigid Conformer)** *(executed locally)* | Empirical grid potential | Torsionless pre-built `PeptideBuilder` pose | Uncalibrated docking score | $51.1\text{ s}$ mean (7-fold CPU) | ❌ None |
| **AutoDock Vina v1.2.5 (Flexible)** *(executed locally)* | Empirical grid potential | Full torsional search (`>30` active torsions) | Uncalibrated docking score | $>60\text{ s}$ timeout on 7/7 targets | ❌ None |
| **GNINA / Vinardo** *(literature ref.)* | CNN / Modified Vina | Flexible / semi-flexible MC | Empirical score / empirical $\text{p}K_d$ | Minutes (GPU/CPU) | ❌ None |
| **HADDOCK 2.4 / HDOCK** *(literature ref.)* | CNS/OPLS / Hybrid FFT | Restrained simulated annealing / rigid FFT | Uncalibrated HADDOCK / contact score | $5\text{–}30\text{ min}$ | ❌ None |
| **Rosetta FlexPepDock / ADCP** *(literature ref.)* | Rosetta MC / Fragment assembly | Flexible backbone & sidechain packing | REU / Empirical score | $15\text{–}120\text{ min}$ | ❌ None |
| **AlphaFold-Multimer / AF3** *(literature ref.)* | Deep co-folding | Full end-to-end 3D folding | Confidence (`pLDDT`, `ipTM`) only; no $K_d$ | Minutes (GPU) | ❌ None |
| **AMP-Screen (`v1.13.0`)** *(executed locally)* | **Cartesian SVD + HADDOCK + ESM-2 Dual-Tower** | **De novo `PeptideBuilder` ($\alpha, \beta, \text{PPII}$) + 6-DOF simplex** | **Prospective $r=0.524\text{–}0.592$, $\text{MAE}=0.94\text{–}1.38\text{ kcal/mol}$** | **$1.6\text{–}9.6\text{ s}$ (20-core CPU)** | **⚠️ Auxiliary MPI filter (`AUC=0.581–0.660`)** |

---

## 5. Multi-Target CAPRI Pose Recovery ($N=52$ & 7-Fold Rigid-Vina Test)

### Full $N=52$ External CAPRI Recovery (`scripts/benchmark_n52_docking_and_scoring.py`):
Under official CAPRI criteria (`amp_screen/benchmark.py`: ordinal peptide sequence indexing when lengths match, residue–residue $<5.0\text{ \AA}$ heavy-atom $F_{\text{nat}}$, and interface-backbone Kabsch $I\text{-RMSD}$):
- **De Novo `PeptideBuilder` Docking ($N=52$):** **38.5% ($20/52$) CAPRI Acceptable+** (`18` Acceptable `*`, `2` Medium `**`, `32` Incorrect), median $L\text{-RMSD}_{\text{bb}} = 9.53\text{ \AA}$ (mean $10.13\text{ \AA}$), median $I\text{-RMSD} = 3.35\text{ \AA}$ ($37/52 = 71.2\% \le 4.0\text{ \AA}$), median $F_{\text{nat}} = 8.3\%$ (mean $11.0\%$).
- **Bound Crystal Redocking ($N=52$):** **40.4% ($21/52$) CAPRI Acceptable+** (`19` Acceptable `*`, `2` Medium `**`, `31` Incorrect), median $L\text{-RMSD}_{\text{bb}} = 10.32\text{ \AA}$ (mean $10.25\text{ \AA}$), median $I\text{-RMSD} = 3.46\text{ \AA}$ ($33/52 = 63.5\% \le 4.0\text{ \AA}$), median $F_{\text{nat}} = 7.4\%$ (mean $10.5\%$).

### Live 7-Fold Comparison Against AutoDock Vina (Identical `PeptideBuilder` Conformers):
Reproducible via `python scripts/reproduce_table3_capri.py` (outputs saved to `benchmarks/table3_live_capri_report.json`):

| PDB (Fold, Sequence) | Method | $L\text{-RMSD}_{\text{bb}}$ | $I\text{-RMSD}$ | $F_{\text{nat}}$ | CAPRI Tier | Runtime (20-core CPU) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **1DKX** (`Hsp70`, `NRLLLTG`) | **AMP-Screen Native** | $11.05\text{ \AA}$ | $3.26\text{ \AA}$ | $26.2\%$ | **Acceptable (\*)** | **8.86 s** |
| | AutoDock Vina (Rigid Conformer) | $11.98\text{ \AA}$ | $3.52\text{ \AA}$ | $26.2\%$ | Acceptable (\*) | 14.30 s |
| **1AWR** (`CypA`, `HAGPIA`) | **AMP-Screen Native** | **$7.57\text{ \AA}$** | **$2.25\text{ \AA}$** | $16.7\%$ | **Acceptable (\*)** | **2.39 s** |
| | AutoDock Vina (Rigid Conformer) | $8.97\text{ \AA}$ | $2.63\text{ \AA}$ | **$26.7\%$** | Acceptable (\*) | 17.72 s |
| **1CKA** (`SH3`, `PPPALPPKK`) | AMP-Screen Native | $14.15\text{ \AA}$ | $6.17\text{ \AA}$ | $7.1\%$ | Incorrect | **1.94 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$4.48\text{ \AA}$** | **$1.73\text{ \AA}$** | **$57.1\%$** | **Medium (\*\*)** | 58.25 s |
| **1YCR** (`MDM2`, `ETFSDLWKLLPEN`) | AMP-Screen Native | $11.51\text{ \AA}$ | $4.91\text{ \AA}$ | $12.5\%$ | Incorrect | **2.38 s** |
| | AutoDock Vina (Rigid Conformer) | $14.32\text{ \AA}$ | $6.05\text{ \AA}$ | $10.4\%$ | Incorrect | 145.87 s |
| **1BE9** (`PDZ`, `KQTSV`) | **AMP-Screen Native** | **$7.51\text{ \AA}$** | **$2.19\text{ \AA}$** | **$34.5\%$** | **Acceptable (\*)** | **1.83 s** |
| | AutoDock Vina (Rigid Conformer) | $8.23\text{ \AA}$ | $2.32\text{ \AA}$ | $17.2\%$ | Acceptable (\*) | 20.62 s |
| **1VJ6** (`PDZ`, `YLVTSV`) | AMP-Screen Native | $8.05\text{ \AA}$ | $2.53\text{ \AA}$ | $20.0\%$ | **Acceptable (\*)** | **1.55 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$6.93\text{ \AA}$** | **$2.17\text{ \AA}$** | $20.0\%$ | Acceptable (\*) | 31.20 s |
| **1ER8** (`Protease`, `HPFHLLVY`) | AMP-Screen Native | $12.34\text{ \AA}$ | $3.21\text{ \AA}$ | $4.6\%$ | Incorrect | **9.55 s** |
| | **AutoDock Vina (Rigid Conformer)** | **$10.38\text{ \AA}$** | **$2.68\text{ \AA}$** | **$15.4\%$** | **Acceptable (\*)** | 69.58 s |

- Flexible AutoDock Vina (`Vina-Flex`) exceeded the `60 s` per-complex timeout on all `7/7` targets.
- Rigid-conformer Vina achieves higher pose accuracy (`6/7` Acceptable+, mean `51.1 s`) than AMP-Screen (`4/7` Acceptable `*`, mean `4.07 s`), while AMP-Screen provides a ~12.5× runtime speedup on CPU. Top candidates can be refined with optional GPU AlphaFold-Multimer (`amp-screen alphafold`).

---

## 6. Mutational $\Delta\Delta G$ & Hotspot Validation (SKEMPI 2.0 + Alanine Scan)

### Quantitative SKEMPI 2.0 Binary Complex Evaluation (`scripts/validate_optimize_hit_skempi.py`):
Evaluated across all **$N=55$ single peptide-chain mutations** in 9 binary protein–peptide complexes (`1F47`, `1KNE`, `1SMF`, `3EQS`, `3EQY`, `3LNZ`, `3RF3`, `4J2L`, `5XCO`):
- **All $N=55$ Mutations (Unrelaxed HADDOCK Physics, `0.15 * ΔHADDOCK`):** Spearman $\rho = \mathbf{0.705}$ ($p = 1.84 \times 10^{-9}$), directional sign accuracy $= \mathbf{80.0\%}$ (`44/55`). Linear Pearson $r = 0.016$ ($p = 0.909$) due to a single unrelaxed Ala$\to$Lys steric clash spike (`3RF3 AC8K`, $+357.95\text{ kcal/mol}$).
- **Excluding the `3RF3 AC8K` Clash Outlier ($N=54$):** Pearson $r = \mathbf{0.776}$ ($p = 5.64 \times 10^{-12}$), Spearman $\rho = \mathbf{0.713}$ ($p = 1.46 \times 10^{-9}$), $\text{MAE} = 1.37\text{ kcal/mol}$, sign accuracy $= 79.6\%$.
- **Alanine-Scanning Subset ($N=46$):** Pearson $r = \mathbf{0.768}$ ($p = 4.71 \times 10^{-10}$), Spearman $\rho = \mathbf{0.715}$ ($p = 2.45 \times 10^{-8}$), sign accuracy $= \mathbf{84.8\%}$.
- **Zero-Training-PDB-Overlap Subset ($N=14$: `3EQS` + `1KNE`, Unrelaxed & MMFF94-Relaxed `30` steps):** Pearson $r = \mathbf{0.944}$ ($p = 3.9 \times 10^{-7}$), Spearman $\rho = \mathbf{0.561}$ ($p = 0.0369$), $\text{MAE} = 1.40\text{ kcal/mol}$.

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

# 2. Prospective N=52 external crystal & de novo docking benchmark:
python run_external_benchmark.py
PYTHONPATH=. python scripts/benchmark_n52_docking_and_scoring.py

# 3. Bootstrap CIs, component ablations, Steiger Z-tests, receptor-shuffle, scrambled decoys:
PYTHONPATH=. python scripts/run_reviewer_controls.py

# 4. PRODIGY v2.5.1 baseline, receptor homology audit, and PDB date/time-split check:
PYTHONPATH=. python scripts/run_prodigy_and_timesplit.py

# 5. Live 7-fold CAPRI vs AutoDock Vina (Rigid Conformer & Flexible):
PYTHONPATH=. python scripts/reproduce_table3_capri.py

# 6. SKEMPI 2.0 experimental mutational ddG validation (N=55 binary peptide mutations):
PYTHONPATH=. python scripts/validate_optimize_hit_skempi.py

# 7. Automated pytest suite:
PYTHONPATH=. pytest tests/ -q
```
