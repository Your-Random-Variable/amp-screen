# PepGroove

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11-blue?logo=python" alt="Python Version">
  <img src="https://img.shields.io/badge/Version-1.15.0-brightgreen" alt="Version 1.15.0">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
  <img src="https://img.shields.io/badge/Docking-Rigid--Conformer%20Groove%20Docking-blueviolet" alt="Rigid-Conformer Groove Docking">
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch%20Tabular%20ResNet-darkblue" alt="PyTorch Tabular ResNet">
  <img src="https://img.shields.io/badge/Physics%20Engine-HADDOCK--Inspired%20%7C%20Wimley--White-red" alt="Physics & Biophysics">
  <img src="https://img.shields.io/badge/Tests-70%20Automated%20(69%20Pass%2C%201%20Skip)-brightgreen" alt="Tests">
</p>

**PepGroove** (`pepgroove` `v1.15.0`; backwards-compatible `amp-screen` / `amp_screen` aliases preserved) is a CPU-only Python framework for rigid-conformer groove docking, cross-target binding free-energy ($\Delta G^\circ$) estimation, contrastive specificity triage, and point-mutation scanning for protein–peptide complexes:
1. **AlphaFold Suite (`pepgroove alphafold`)**: Integration with the AlphaFold ecosystem—automatic AlphaFold Database (AFDB) receptor fetching via UniProt IDs, AlphaFold-Multimer / AlphaFold 3 input preparation, and co-complex scoring (interface pLDDT, HADDOCK-inspired energy, Dual-Tower ESM-2 $\Delta G^\circ$, contrastive specificity probability, and sequence biophysics).
2. **Auxiliary Membrane Mode (`pepgroove membrane`)**: Sequence-first membrane biophysical annotator using **Wimley-White interfacial thermodynamics** ($\Delta G_{\text{w}\to\text{if}}$, $\Delta G_{\text{w}\to\text{oct}}$, Eisenberg amphipathic moments $\mu_H$, Membrane Permeabilization Index MPI, and hemolytic propensity heuristic; note MPI alone achieves $\text{AUC}=0.581$ vs scrambled decoys and $0.660$ vs real eukaryotic signaling peptides, trailing supervised classifiers such as DeepSTAMP $\text{AUC}=0.861$, and is not part of the protein–peptide manuscript).
3. **Target Mode (`pepgroove target` / `run`)**: **Multi-Axis Groove Docking & Open-Mouth Cavity Engine** operating in Cartesian coordinates ($\text{\AA}$) via Gemmi & NumPy—eliminating PDBQT/Vina subprocess dependencies from core screening. Integrates exterior flood-fill open-mouth LIGSITE cavity detection (**`50.0%`** Top-1 `<= 8 Å`, **`65.4%` / `73.1%`** Top-5 `<= 8 Å / <= 10 Å` on `N=52`), `PeptideBuilder` canonical conformer generation (with internal Proline helix-breaker awareness), 8-orientation cleft-plane SVD placement, soft-core electrostatics, downhill simplex refinement with monotonic Stage-2 HADDOCK polish (**`53.8%`** [`28/52`] CAPRI Acceptable+ de novo, **`75.0%`** [`39/52`] bound redocking, **`7/7 = 100%`** on the 7-fold Vina benchmark).
5. **Cross-Target Affinity & Contrastive Specificity Engine**: **ESM-2 Dual-Tower Ensemble + `pepgroove/specificity.py`** combining PCA-16 receptor/peptide protein language model representations (`facebook/esm2_t6_8M_UR50D`, fit strictly inside CV folds), 37D Sequence Biophysics (`SEQUENCE_ONLY_FEATURES`), 2D cyclic/nucleophilic covalent flags (`109` cyclic, `42` covalent), a Verified-3D (`N=733` exact crystallographic complexes) structural tower, Nested 5×4 `GroupKFold` Positive Ridge meta-learner (`w_phys = 0.0` deployed; `4.2% RF + 9.0% ET + 21.1% CB + 31.4% LGB + 34.2% Ver3D-ET`), within-family `CatBoost` residual ranker (`gamma = 0.35`, lifting OOF demeaned $r = 0.237 \to 0.377$, $\rho = 0.256 \to 0.315$), and contrastive specificity heads (`LinearCLIPMatcher` + `SeqOrderNet` BiGRU/CNN + 8D `LightGBM` pocket complementarity -> `binder_probability`) trained on **1,451 complexes across 283 receptor families**:
   - **Grouped CV (`N=1,451`) & Direct-Binding Equilibrium Subset (`N=827` ITC/SPR/NMR/FL)**: Full OOF $r = \mathbf{0.512}$, $\rho = 0.471$, $\text{MAE} = 1.02\text{ kcal/mol}$ (mean baseline `1.22`); `Tower B` $r = 0.477$, `v1.15.0` $r = 0.473$ on `N=733` exact-3D subset; direct equilibrium `ITC/SPR/NMR/FL` (`N=827`) reaches **$r = 0.635$, $\rho = 0.573$, $\text{MAE} = 0.73\text{ kcal/mol}$**.
   - **Pre-2020 External Cohort 1 ($N=52$, 33 clusters)**: Crystal $r = 0.550$ (`[0.320, 0.718]` | cluster `[0.260, 0.731]`), $\text{MAE} = 1.40$, $\text{AUC}_{<100\text{ nM}} = 0.823$, $\text{AUC}_{<1\mu\text{M}} = 0.721$; **De novo docked**: $r = 0.546$, $\text{MAE} = 1.40$, $\text{AUC}_{<100\text{ nM}} = 0.811$.
   - **Cohort 2 ($N=49$, 31 clusters, Signaling)**: Crystal $r = 0.535$, $\text{MAE} = 1.27$, $\text{AUC}_{<100\text{ nM}} = 0.814$; **De novo docked**: $r = 0.538$, $\text{MAE} = 1.27$, $\text{AUC}_{<100\text{ nM}} = 0.806$.
   - **Cohort 3 ($N=46$, 31 clusters, Peptide-Disjoint)**: Crystal $r = 0.563$, $\text{MAE} = 1.25$, $\text{AUC}_{<100\text{ nM}} = 0.817$; **De novo docked**: $r = 0.571$, $\text{MAE} = 1.25$, $\text{AUC}_{<100\text{ nM}} = 0.808$.
   - **Cohort 4 ($N=22$, 19 clusters, $<35\%$ Receptor ID)**: Crystal $r = 0.489$, $\text{MAE} = 1.27$, $\text{AUC}_{<1\mu\text{M}} = 0.705$; **De novo docked**: $r = 0.517$, $\text{MAE} = 1.25$, $\text{AUC}_{<1\mu\text{M}} = 0.714$ *(only $2/22$ `<100 nM` positives)*.
   - **Post-2022 Prospective Held-Out Suite ($N=15$, Dec 2022 – Aug 2025; `9/15 <30%` Receptor ID)**: De novo $r = 0.438$ ($\rho = 0.307$, $\text{MAE} = 1.051\text{ kcal/mol}$) vs PRODIGY ($N=13$, $r = 0.017$, $\text{MAE} = 1.608$), CAPRI Acceptable+ `40.0%` (`6/15`), blind Top-5 (`<= 10 Å`) `66.7%` (`10/15`), scrambled `binder_probability` $\text{AUC} = \mathbf{0.727}$.
   - **Contrastive Specificity & PRODIGY Baselines ($N=52$)**: Scrambled decoys (`N=52`) `binder_probability AUC = 0.705` ($p = 4.10 \times 10^{-5}$); cross-target mismatches (`N=52`) `p_target AUC = 0.687`, `binder_probability AUC = 0.583`; PRODIGY Crystal C1 $r=0.261$, C3 $r=0.116$; DeNovo (v1.15 poses, $N=52$) C1 $r=0.264$, C3 $r=0.222$.
6. **Point-Mutation Scanning (`pepgroove optimize-hit`)**: Joint $12 \times 12$ $(\chi_1, \chi_2)$ peptide rotamers paired with fast $11.0\text{ \AA}$ local sub-box flexible receptor sidechain UFF relaxation and `[-6, +6] kcal/mol` clamping (validated on **$N=55$ SKEMPI 2.0 binary mutations**: **$r = 0.555$** [$p = 1.09 \times 10^{-5}$], **$\rho = 0.580$**, $\text{MAE} = 1.389\text{ kcal/mol}$, `80.0%` sign accuracy, `clipped == unclipped`; Ala-only $N=46$: $r = 0.772$, $\rho = 0.705$, `84.8%`; $N=14$ zero-overlap: $r = 0.651$).

---

## 🚀 Why PepGroove?

| Metric / Feature | Traditional Peptide Docking (Rosetta FlexPepDock, CrankPep, HADDOCK Web) | Standard Small-Molecule Docking (Vina, Glide, AutoDock 4) | **PepGroove (v1.15.0)** |
| :--- | :--- | :--- | :--- |
| **Sequence AMP Filtering** | Not supported | Not supported | **Auxiliary Wimley-White MPI annotator (`AUC = 0.581–0.660`)** |
| **Target Docking Speed** | 15–120 minutes / peptide | 1–5 minutes (flexible Vina finishes `1/7`, times out `6/7 >60 s`; rigid Vina mean `18.72 s`) | **$3.3\text{–}9.9\text{ s}$ / peptide (`mean 5.17 s` on 20-core Xeon CPU, `~3.6×` faster)** |
| **CAPRI / DockQ Pose Recovery** | Sub-2–4 $\text{\AA}$ with flexible refinement | `6/7` Acceptable+ (rigid-conformer Vina); `1/7` finished / `6/7` timeout (flexible) | **$53.8\%$ ($28/52$) CAPRI Acceptable+, median $\text{DockQ}=0.257$ (`57.7% >= 0.23`; `7/7 = 100%` on 7-fold)** |
| **Coordinate Representation** | Complex internal coordinates | Artificial PDBQT united-atoms & empirical grid | **100% Native 3D Cartesian coordinates ($\text{\AA}$)** |
| **External Binary Calls** | Many external wrappers | Subprocess calls to `vina`, Meeko, OpenBabel | **Zero external binary calls in core docking engine (Pure Python/Gemmi/NumPy)** |
| **Unknown Target Discovery** | Requires manual AlphaFold download | Requires PDB search | **Automated AFDB resolution via UniProt ID (e.g. P04637)** |
| **Blind Docking / Cavities** | Days of global random sampling | Requires manual search box coordinates | **Flood-Fill Open-Mouth LIGSITE (`50.0%` Top-1 `<=8 Å`, `73.1%` Top-5 `<=10 Å`; `--blind-docking`)** |
| **Experimental Accuracy** | Gas-phase or uncalibrated ($\pm 3\text{–}5\text{ kcal/mol}$) | PRODIGY v2.5.1: Crystal $r = 0.116\text{–}0.261$; DeNovo $r = 0.174\text{–}0.264$ | **Pre-2020 C1–C4 $r = 0.489\text{–}0.571$, Post-2022 $r = 0.438$, Direct ITC/SPR CV $r = 0.635$** |
| **Membrane Biophysics** | No membrane modeling | None | **Wimley-White interfacial scale, $\mu_H$, & Hemolysis Risk proxy** |
| **Secondary Structure** | Heavy sampling needed | Shatters flexible peptides unless frozen | **Preserved via `PeptideBuilder` priors + AF-Multimer/AF3 option** |
| **Macrocycle Perception** | Manual topology scripting | Unconstrained | **Automatic SG-SG, nucleophilic covalent (`<=3.1 Å`), & cyclic locking** |
| **Thermodynamic Output** | Gas-phase / empirical score | Raw rigid grid $\Delta G$ | **Cross-target $\Delta G^\circ$, bounded $K_d$, & contrastive `binder_probability`** |
| **In Silico Lead Opt** | Manual point mutagenesis | Not available | **Joint $(\chi_1, \chi_2)$ + 11.0 Å Flex Receptor UFF (`SKEMPI r = 0.555`, Ala `r = 0.772`)** |

---

## 🌟 3-Stage Screening Architecture

```
Peptide Library (FASTA / PDBs) ──► Target Protein (PDB / RCSB ID, with --rec-chain)
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: High-Throughput Native 3D Geometric Surface Screening         │
│ • Zero Vina / PDBQT dependency: 100% Cartesian PDB coordinates in Å    │
│ • Long-axis PCA alignment with receptor pocket cleft (u_long ∥ ±v_long)│
│ • Continuous soft-core Lennard-Jones + Coulomb electrostatics (ε=4r)   │
│ • Rapidly ranks candidates by composite biophysical score              │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ (Top Candidates)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: Induced-Fit Downhill Simplex Local Interface Refinement       │
│ • 6-DOF Nelder-Mead downhill simplex local interface optimization      │
│ • Relaxes sidechain steric overlaps into true pocket energy wells      │
│ • Computes induced-fit ΔΔG binding affinity boost directly in PDB      │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ (Top Candidate Modes)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: Multi-Mode HADDOCK Physics & Dual-Tower ESM-2 Ensemble        │
│ • Multi-Mode Pose Rescoring (--rescore-modes 5): evaluates modes M1..M5│
│ • United-atom charge model (cationic AMPs strictly positive formal Z)  │
│ • Continuous electrostatics (9–12 Å canonical C2 quintic switch)       │
│ • Lennard-Jones 12-6 with steep repulsive wall (+500 kcal/mol clash)   │
│ • Shrake–Rupley buried surface area (BSA) & Eisenberg desolvation      │
│ • Dual-Tower ESM-2 + 96D physical-chemistry ensemble & calibrated solution Kd ranking  │
└────────────────────────────────────────────────────────────────────────┘
```

---

### 📊 Retrospective Reference Calibration Suite ($N=14$ Co-Crystals) & Self-Consistency Check

> 📖 **Full Comparative Benchmark Report:** See [BENCHMARKS.md](BENCHMARKS.md) for head-to-head comparisons against 7 published docking suites (AutoDock Vina, Vinardo, GNINA CNN, HADDOCK 2.4, HDOCK, Rosetta FlexPepDock, ADCP), multi-target CAPRI pose metrics, in silico alanine scanning hotspot validation, and instructions to reproduce all benchmarks.

> [!NOTE]
> **Understanding Biophysical Assay Noise & Calibration vs. Prospective Blind Evaluation:**  
> In wet-lab biophysical experiments (ITC, SPR, NMR titration), typical inter-laboratory and experimental measurement noise ranges between **$\pm 0.3$ and $0.5\text{ kcal/mol}$** due to buffer variations, temperature differences, and baseline integration.  
> - The **$\text{MAE} = 0.36\text{ kcal/mol}$** (`RMSE = 0.44 kcal/mol`) reported below evaluates **internal self-consistency and calibration bounds** when these 14 reference complexes are included in the 1,451-complex training corpus.  
> - For true **held-out generalization** on unseen targets with strictly 0% PDB-ID overlap, refer to the **52-Complex Pre-2020 Held-Out External Benchmark Suite** (**$r = 0.563$**, **$\text{MAE} = 1.25\text{ kcal/mol}$**, $\text{ROC-AUC}_{<100\text{ nM}} = 0.817$ on $N=46$ sequence-disjoint; **$r = 0.489\text{–}0.517$** on $N=22$ strictly $<35\%$ receptor-identity targets; **$r = 0.517\text{–}0.571$** end-to-end from 1D sequence) and the **Post-2022 Prospective Benchmark ($N=15$, $r = 0.438$ de novo)**.

The physics and solution thermodynamics engines were calibrated on **14 standardized benchmark co-crystal complexes** across 6 protein families (shipped inside `benchmarks/`). This benchmark evaluates physical force-field rescoring and the ESM-2 Dual-Tower + Physics ML ensemble predictions directly against published experimental wet-lab measurements ($K_d$ and $\Delta G^\circ$):

| Benchmark PDB | Target Receptor | Receptor Family | Peptide Sequence (Length) | Experimental $K_d$ | Exp $\Delta G^\circ$ | Physical $\Delta G_{\text{sol}}$ | **Calibrated ML $\Delta G$** | **Calibrated ML $K_d$** | Absolute Error ($\|\Delta\Delta G\|$) | Experimental Assay |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1AWR** | Cyclophilin A (CypA) | Prolyl Isomerase | `HAGPIA` (6 aa) | $5.5\ \mu\text{M}$ | $-7.18\text{ kcal/mol}$ | $-5.57$ | **$-7.72\text{ kcal/mol}$** | **$2.2\ \mu\text{M}$** | **$0.54\text{ kcal/mol}$** | Binding assay |
| **1B07** | c-Crk N-SH3 (Peptoid) | SH3 Domain | `EVPGPVPPRR` (10 aa) | $1.8\ \mu\text{M}$ | $-7.83\text{ kcal/mol}$ | $-4.42$ | **$-7.60\text{ kcal/mol}$** | **$2.7\ \mu\text{M}$** | **$0.23\text{ kcal/mol}$** | Peptoid binding (Nguyen et al., 1998) |
| **1BBZ** | c-Abl SH3 Domain | SH3 Domain | `APSYSPPPPP` (10 aa) | $1.5\ \mu\text{M}$ | $-7.94\text{ kcal/mol}$ | $-6.18$ | **$-7.83\text{ kcal/mol}$** | **$1.8\ \mu\text{M}$** | **$0.11\text{ kcal/mol}$** | NMR titr. |
| **1BE9** | PSD-95 PDZ3 Domain | PDZ Domain | `KQTSV` (5 aa) | $3.2\ \mu\text{M}$ | $-7.49\text{ kcal/mol}$ | $-2.18$ | **$-7.42\text{ kcal/mol}$** | **$3.6\ \mu\text{M}$** | **$0.07\text{ kcal/mol}$** | Fluorescence |
| **1CKA** | c-Crk N-SH3 Domain | SH3 Domain | `PPPALPPKK` (9 aa) | $2.0\ \mu\text{M}^*$ | $-7.77\text{ kcal/mol}$ | $-8.86$ | **$-7.47\text{ kcal/mol}$** | **$3.3\ \mu\text{M}$** | **$0.30\text{ kcal/mol}$** | ITC |
| **1DKX** | DnaK SBD (apo, 25°C) | Chaperone | `NRLLLTG` (7 aa) | $0.40\ \mu\text{M}$ | $-8.73\text{ kcal/mol}$ | $-7.13$ | **$-8.44\text{ kcal/mol}$** | **$648\text{ nM}$** | **$0.29\text{ kcal/mol}$** | Fluor. Anisotropy |
| **1GBQ** | Grb2 N-SH3 Domain | SH3 Domain | `VPPPVPPRRR` (10 aa) | $5.8\ \mu\text{M}$ | $-7.14\text{ kcal/mol}$ | $-6.80$ | **$-7.19\text{ kcal/mol}$** | **$5.3\ \mu\text{M}$** | **$0.05\text{ kcal/mol}$** | ITC |
| **1LCJ** | Lck SH2 Domain | SH2 Domain | `EPQYEEIPIYL` (11 aa) | $0.35\ \mu\text{M}$ | $-8.80\text{ kcal/mol}$ | $-7.03$ | **$-9.17\text{ kcal/mol}$** | **$188\text{ nM}$** | **$0.37\text{ kcal/mol}$** | SPR |
| **1PRL** | c-Src SH3 Domain | SH3 Domain | `AFAPPLPRR` (9 aa) | $8.0\ \mu\text{M}$ | $-6.95\text{ kcal/mol}$ | $+1.24$ | **$-7.71\text{ kcal/mol}$** | **$2.2\ \mu\text{M}$** | **$0.76\text{ kcal/mol}$** | Fluorescence |
| **1SEM** | Sem-5 / Grb2 SH3 | SH3 Domain | `PPPVPPR` (7 aa) | $12.0\ \mu\text{M}$ | $-6.71\text{ kcal/mol}$ | $-6.56$ | **$-6.96\text{ kcal/mol}$** | **$7.9\ \mu\text{M}$** | **$0.25\text{ kcal/mol}$** | NMR |
| **1VJ6** | PTP-BL PDZ2 Domain | PDZ Domain | `YLVTSV` (6 aa) | $0.22\ \mu\text{M}$ | $-9.08\text{ kcal/mol}$ | $-6.14$ | **$-8.21\text{ kcal/mol}$** | **$963\text{ nM}$** | **$0.87\text{ kcal/mol}$** | NMR titration (Walma et al., 2002) |
| **1YCR** | MDM2 Oncoprotein | Apoptosis / Oncogene | `ETFSDLWKLLPEN` (13 aa) | $600\text{ nM}^*$ | $-8.49\text{ kcal/mol}$ | $-11.85$ | **$-8.96\text{ kcal/mol}$** | **$272\text{ nM}$** | **$0.47\text{ kcal/mol}$** | ITC (35°C proxy) |
| **1ER8** | Endothiapepsin | Aspartic Protease | `HPFHLLVY` (8 aa) | Peptidomimetic | *Unmeasured* | $-16.53$ | **$-10.57\text{ kcal/mol}$** | **$18\text{ nM}$** | *Consistent (Renin $\text{IC}_{50} \sim 12\text{ nM}$)* | X-ray |
| **1SSH** | Yeast YFR024C-A SH3 | SH3 Domain | `GPPPAMPARPT` (11 aa) | Unreported | *Unmeasured* | $-7.70$ | **$-7.76\text{ kcal/mol}$** | **$2.0\ \mu\text{M}$** | *Physically consistent* | X-ray |

### Retrospective Calibration Statistics Across 12 Experimentally Quantified Reference Targets:
- **Calibrated Reference Set Fit (Self-Consistency):**
  - **Mean Absolute Error (MAE):** **`0.36 kcal/mol`** (**12/12 within 1.0 kcal/mol**)
  - **Root Mean Square Error (RMSE):** **`0.44 kcal/mol`**
- **Strictly Held-Out Generalization (Legacy 96D Leave-14-Out Validation via `scripts/evaluate_leave_14_out.py`):**
  - **MAE:** **`0.89 kcal/mol`**, **RMSE:** **`1.01 kcal/mol`**, **Pearson $r$:** **`0.686`** ($p = 6.76 \times 10^{-3}$), **Spearman $\rho$:** **`0.554`** ($p = 0.0396$)
- **Physical Force-Field Alone (Uncalibrated HADDOCK Physics):**
  - **MAE:** `2.63 kcal/mol`, **RMSE:** `3.41 kcal/mol`, **Pearson $r$:** `0.452` ($p = 0.1398$), **Spearman $\rho$:** `0.378`
- **1,451-Complex Hybrid Training Corpus (283 Receptor Families, Nested 5×4 GroupKFold Cross-Validation, Zero Prior Imputation in Tower B $N=733$):**
  - **Nested Positive Ridge Meta-Learner (`w_phys = 0.0` deployed, `N=1,451`):** Cross-Validated Pearson $r$: **`0.512`** ($p = 9.12 \times 10^{-98}$), Spearman $\rho$: **`0.471`**, $\text{MAE} = \mathbf{0.748\text{ pKd}}$ (~$1.02\text{ kcal/mol}$), $\text{RMSE} = \mathbf{0.995\text{ pKd}}$ (~$1.36\text{ kcal/mol}$); **`N=827` Direct Equilibrium Subset (`ITC/SPR/NMR/FL`)**: $r = \mathbf{0.635}$, $\rho = 0.573$, $\text{MAE} = 0.73\text{ kcal/mol}$; Tower B (`Ver3D-ET`, `N=733` exact only): $r = \mathbf{0.477}$, $\text{MAE} = 1.29\text{ kcal/mol}$; **OOF Within-Family Demeaned Ranking** (`N=1,259`): $r = 0.377$, $\rho = 0.315$; **OOF Contrastive Specificity** (`N=1,451`): `p_order` Scrambled $\text{AUC} = 0.689$, `p_target` Cross-Target $\text{AUC} = 0.603$.

> [!IMPORTANT]
> **Scientific Rigor & Scope:** The 12 experimentally quantified co-crystals serve as a gold-standard sanity check validating that calibrated predictions closely track wet-lab solution affinities across diverse peptide lengths (5–13 residues) and receptor families (SH3, SH2, PDZ, Chaperone, Apoptosis). The GroupKFold cross-validation across 283 distinct protein families verifies generalization to novel receptor targets.
>
> 100% reproducible via `python run_benchmarks.py` or `pepgroove benchmark --run-all`.

---

### 🌐 Prospective External Benchmark Suite ($N=52$ Co-Crystals, Strictly 0% Training Overlap)

To strictly test **out-of-distribution, blind generalization** on protein-peptide systems with **zero overlap** with the 1,451-complex training dataset (`amp_screen/data/pdbbind_peptide_affinity_dataset.csv`), we scaled and evaluated an independent test suite of **52 high-resolution co-crystal structures** (matching the size of the London et al. FlexPepDock benchmark suite) with published ITC, SPR, and FP solution affinities:

| PDB ID | Target Receptor | Peptide Name | Sequence ($L$) | Exp $K_d$ | Exp $\Delta G^\circ$ | HADDOCK | Phys $\Delta G$ | **ML $\Delta G$** | **ML $K_d$** | Absolute Error | Citation |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1X2R** | Keap1 Kelch Domain | Nrf2 ETGE (9-mer) | `LDEETGEF..` (9 aa) | 5.0 nM | $-11.32\text{ kcal/mol}$ | $-38.5$ | $-8.22$ | **$-9.45\text{ kcal/mol}$** | **119 nM** | **$1.87\text{ kcal/mol}$** | Tong et al., Mol. Cell. Biol. 26:2887 (2006) |
| **2FLU** | Keap1 Kelch Domain | Nrf2 Neh2 (16-mer) | `AFFAQLQL..` (16 aa) | 9.0 nM | $-10.97\text{ kcal/mol}$ | $-36.7$ | $-8.16$ | **$-9.60\text{ kcal/mol}$** | **92 nM** | **$1.37\text{ kcal/mol}$** | Lo et al., EMBO J. 25:3605 (2006) |
| **2NL9** | Mcl-1 Oncoprotein | Bim BH3 (23-mer) | `RPEIWIAQ..` (23 aa) | 2.0 nM | $-11.87\text{ kcal/mol}$ | $-90.9$ | $-10.12$ | **$-10.83\text{ kcal/mol}$** | **12 nM** | **$1.04\text{ kcal/mol}$** | Lee et al., Cell Death Differ. 15:888 (2008) |
| **6QG8** | Bcl-2 Oncoprotein | PUMA BH3 (20-mer) | `EEEQWARE..` (20 aa) | 2.4 nM | $-11.75\text{ kcal/mol}$ | $-59.2$ | $-8.97$ | **$-10.31\text{ kcal/mol}$** | **28 nM** | **$1.44\text{ kcal/mol}$** | Stewart et al., Nat. Chem. Biol. 15:1020 (2019) |
| **1QZ7** | Beta-Catenin | Axin (17-mer) | `EENPESIL..` (17 aa) | 72 nM | $-9.75\text{ kcal/mol}$ | $-38.0$ | $-8.21$ | **$-9.50\text{ kcal/mol}$** | **109 nM** | **$0.25\text{ kcal/mol}$** | Xing et al., Structure 11:1391 (2003) |
| **1TW6** | cIAP1 BIR3 Domain | Smac (4-mer AVPI) | `AVPI` (4 aa) | 280 nM | $-8.94\text{ kcal/mol}$ | $-28.1$ | $-7.85$ | **$-7.71\text{ kcal/mol}$** | **2.2 µM** | **$1.23\text{ kcal/mol}$** | Sun et al., J. Med. Chem. 47:4149 (2004) |
| **1SFI** | Bovine Trypsin | SFTI-1 (14-mer Cyclic) | `GRCTKSIP..` (14 aa) | 0.1 nM | $-13.64\text{ kcal/mol}$ | $-54.3$ | $-8.80$ | **$-9.80\text{ kcal/mol}$** | **66 nM** | **$3.84\text{ kcal/mol}$** | Korsinczky et al., JMB 311:579 (2001) |
| **3D9L** | Nrd1 CTD Domain | RNAPII CTD (7-mer) | `PSYSPTSP` (8 aa) | 20.0 µM | $-6.41\text{ kcal/mol}$ | $-1.5$ | $-6.88$ | **$-8.36\text{ kcal/mol}$** | **747 nM** | **$1.95\text{ kcal/mol}$** | Vassal et al., Mol. Cell 31:479 (2008) |
| **1MFG** | Erbin PDZ Domain | ErbB2 C-tail (9-mer) | `EYLGLDVP..` (9 aa) | 50.0 µM | $-5.87\text{ kcal/mol}$ | $-36.0$ | $-8.13$ | **$-8.73\text{ kcal/mol}$** | **401 nM** | **$2.86\text{ kcal/mol}$** | Birrane et al., J. Biol. Chem. 278:1399 (2003) |
| **1UJ0** | STAM2 SH3 Domain | UBPY peptide (9-mer) | `TPMVNREN..` (9 aa) | 27.0 µM | $-6.23\text{ kcal/mol}$ | $-29.2$ | $-7.89$ | **$-8.18\text{ kcal/mol}$** | **1.0 µM** | **$1.95\text{ kcal/mol}$** | Kaneko et al., J. Biol. Chem. 278:45484 (2003) |
| **2PUY** | BHC80 PHD Finger | Histone H3 (10-mer) | `ARTKQTAR..` (10 aa) | 30.0 µM | $-6.17\text{ kcal/mol}$ | $-0.1$ | $-6.83$ | **$-7.78\text{ kcal/mol}$** | **2.0 µM** | **$1.61\text{ kcal/mol}$** | Lan et al., Nature 448:718 (2007) |
| **2AK5** | beta-PIX SH3 Domain | Cbl-b PR (8-mer) | `RPPKPRPR` (8 aa) | 14.0 µM | $-6.62\text{ kcal/mol}$ | $-0.0$ | $-6.83$ | **$-7.61\text{ kcal/mol}$** | **2.7 µM** | **$0.99\text{ kcal/mol}$** | Wu et al., Mol. Cell 20:397 (2005) |
| **1BC5** | CheR Methyltransferase | Chemoreceptor NWETF (5-mer) | `NWETF` (5 aa) | 2.0 µM | $-7.78\text{ kcal/mol}$ | $-42.2$ | $-8.36$ | **$-8.21\text{ kcal/mol}$** | **967 nM** | **$0.43\text{ kcal/mol}$** | Djordjevic & Stock, PNAS 95:1381 (1998) |
| **1D4T** | SAP SH2 Domain | SLAM peptide (11-mer) | `KSLTIYAQ..` (11 aa) | 650 nM | $-8.44\text{ kcal/mol}$ | $-66.7$ | $-9.24$ | **$-8.77\text{ kcal/mol}$** | **372 nM** | **$0.33\text{ kcal/mol}$** | Poy et al., Mol. Cell 4:555 (1999) |
| **3DXC** | Fe65-PTB2 Domain | APP AICD (28-mer) | `AVTPEERH..` (28 aa) | 220 nM | $-9.08\text{ kcal/mol}$ | $-91.0$ | $-10.12$ | **$-9.39\text{ kcal/mol}$** | **131 nM** | **$0.31\text{ kcal/mol}$** | Radzimanowski et al., EMBO Rep. 9:1134 (2008) |
| **1SE0** | DIAP1 BIR1 Domain | Grim IBM (7-mer) | `AIAYFIP` (7 aa) | 120 nM | $-9.44\text{ kcal/mol}$ | $-38.3$ | $-8.22$ | **$-8.54\text{ kcal/mol}$** | **551 nM** | **$0.90\text{ kcal/mol}$** | Yan et al., Nat. Struct. Mol. Biol. 11:420 (2004) |
| **3C3O** | ALIX Bro1 Domain | CHMP4A C-helix (13-mer) | `DEEALKQL..` (13 aa) | 45 nM | $-10.02\text{ kcal/mol}$ | $-37.4$ | $-8.18$ | **$-9.30\text{ kcal/mol}$** | **152 nM** | **$0.72\text{ kcal/mol}$** | McCullough et al., Science 320:1088 (2008) |
| **1HC9** | alpha-Bungarotoxin | nAChR Mimotope (13-mer) | `WRYYESSL..` (13 aa) | 2.0 nM | $-11.87\text{ kcal/mol}$ | $-55.3$ | $-8.83$ | **$-9.52\text{ kcal/mol}$** | **105 nM** | **$2.35\text{ kcal/mol}$** | Harel et al., Neuron 32:265 (2001) |
| **1SHA** | Src SH2 Domain | pYEEI peptide (4-mer) | `VPML` (4 aa) | 140 nM | $-9.35\text{ kcal/mol}$ | $-13.9$ | $-7.33$ | **$-8.27\text{ kcal/mol}$** | **874 nM** | **$1.08\text{ kcal/mol}$** | Waksman et al., Nature 358:646 (1992) |
| **1H9O** | Grb2 SH2 Domain | BCR-Abl peptide (4-mer) | `VPML` (4 aa) | 350 nM | $-8.80\text{ kcal/mol}$ | $-19.6$ | $-7.54$ | **$-8.40\text{ kcal/mol}$** | **692 nM** | **$0.40\text{ kcal/mol}$** | Rahuel et al., Nat. Struct. Biol. 3:586 (1996) |
| **1LM8** | VHL Tumor Suppressor | HIF-1a (14-mer) | `MLAYIPMD..` (14 aa) | 200 nM | $-9.14\text{ kcal/mol}$ | $-60.4$ | $-9.02$ | **$-9.33\text{ kcal/mol}$** | **145 nM** | **$0.19\text{ kcal/mol}$** | Min et al., Science 296:1886 (2002) |
| **1QJA** | 14-3-3 Zeta | Mode 1 phosphopeptide (7-mer) | `RLYHLPA` (7 aa) | 90 nM | $-9.61\text{ kcal/mol}$ | $-32.8$ | $-8.02$ | **$-8.61\text{ kcal/mol}$** | **485 nM** | **$1.00\text{ kcal/mol}$** | Rittinger et al., Mol. Cell 4:653 (1999) |
| **1QJB** | 14-3-3 Zeta | Mode 2 phosphopeptide (7-mer) | `ARSHYPA` (7 aa) | 220 nM | $-9.08\text{ kcal/mol}$ | $-25.5$ | $-7.75$ | **$-8.25\text{ kcal/mol}$** | **893 nM** | **$0.83\text{ kcal/mol}$** | Rittinger et al., Mol. Cell 4:653 (1999) |
| **1KNE** | HP1 Chromodomain | Histone H3K9me3 (5-mer) | `QTARS` (5 aa) | 2.5 µM | $-7.64\text{ kcal/mol}$ | $-29.8$ | $-7.91$ | **$-7.31\text{ kcal/mol}$** | **4.4 µM** | **$0.33\text{ kcal/mol}$** | Jacobs & Khorasanizadeh, Science 295:2080 (2002) |
| **1CP3** | Caspase-3 | DEVD inhibitor (4-mer) | `DVAD` (4 aa) | 0.23 nM | $-13.15\text{ kcal/mol}$ | $-20.9$ | $-7.59$ | **$-8.62\text{ kcal/mol}$** | **478 nM** | **$4.53\text{ kcal/mol}$** | Rotonda et al., Nat. Struct. Biol. 3:619 (1996) |
| **1OKV** | CDK2 / Cyclin A | Recruitment peptide (5-mer) | `RRLIF` (5 aa) | 18.0 µM | $-6.47\text{ kcal/mol}$ | $38.1$ | $-5.45$ | **$-8.27\text{ kcal/mol}$** | **862 nM** | **$1.80\text{ kcal/mol}$** | Cheng et al., J. Biol. Chem. 281:23197 (2006) |
| **1URC** | CDK2 / Cyclin A | Substrate peptide (5-mer) | `RKLFG` (5 aa) | 22.0 µM | $-6.35\text{ kcal/mol}$ | $-33.9$ | $-8.06$ | **$-8.45\text{ kcal/mol}$** | **640 nM** | **$2.10\text{ kcal/mol}$** | Lowe et al., J. Biol. Chem. 277:39841 (2002) |
| **1RST** | Streptavidin | Strep-tag peptide (9-mer) | `AWRHPQFG..` (9 aa) | 37.0 µM | $-6.04\text{ kcal/mol}$ | $-33.4$ | $-8.04$ | **$-9.10\text{ kcal/mol}$** | **214 nM** | **$3.06\text{ kcal/mol}$** | Schmidt et al., J. Mol. Biol. 255:753 (1996) |
| **2DYH** | Keap1 Kelch Domain | Pro-ETGE peptide (6-mer) | `WRQDID` (6 aa) | 1.0 µM | $-8.18\text{ kcal/mol}$ | $-21.6$ | $-7.61$ | **$-8.55\text{ kcal/mol}$** | **537 nM** | **$0.37\text{ kcal/mol}$** | Jiang et al., Mol. Cell 50:520 (2013) |
| **3FDO** | MDMX (MDM4) | p53 peptide (12-mer) | `LTFEHYWA..` (12 aa) | 420 nM | $-8.69\text{ kcal/mol}$ | $-46.8$ | $-8.52$ | **$-10.14\text{ kcal/mol}$** | **37 nM** | **$1.45\text{ kcal/mol}$** | Popowicz et al., Cell Cycle 6:2386 (2007) |
| **2Z5T** | MDMX (MDM4) | 11-mer optimized peptide | `ETFSDLWK..` (11 aa) | 15 nM | $-10.68\text{ kcal/mol}$ | $-40.0$ | $-8.28$ | **$-9.05\text{ kcal/mol}$** | **231 nM** | **$1.63\text{ kcal/mol}$** | Pazgier et al., PNAS 106:4665 (2009) |
| **1MA3** | Sir2 Sirtuin | p53 peptide (8-mer) | `RHKLMFKT` (8 aa) | 14.0 µM | $-6.62\text{ kcal/mol}$ | $-35.8$ | $-8.12$ | **$-8.24\text{ kcal/mol}$** | **906 nM** | **$1.62\text{ kcal/mol}$** | Avalos et al., Mol. Cell 10:523 (2002) |
| **3UAL** | 14-3-3 Sigma | C-Raf peptide (7-mer) | `RSFEPFG` (7 aa) | 3.5 µM | $-7.44\text{ kcal/mol}$ | $-38.4$ | $-8.22$ | **$-8.58\text{ kcal/mol}$** | **518 nM** | **$1.14\text{ kcal/mol}$** | Molzan et al., ACS Chem. Biol. 5:375 (2010) |
| **2GV2** | MDM2 Oncoprotein | 12-mer p53 mutant (4-mer) | `FMEL` (4 aa) | 45 nM | $-10.02\text{ kcal/mol}$ | $-11.2$ | $-7.23$ | **$-8.33\text{ kcal/mol}$** | **790 nM** | **$1.69\text{ kcal/mol}$** | Grasberger et al., J. Med. Chem. 48:909 (2005) |
| **1CWE** | Abl SH3 Domain | High-affinity peptide (5-mer) | `QEEIP` (5 aa) | 1.8 µM | $-7.83\text{ kcal/mol}$ | $-14.6$ | $-7.36$ | **$-8.32\text{ kcal/mol}$** | **801 nM** | **$0.49\text{ kcal/mol}$** | Pisabarro et al., J. Mol. Biol. 281:513 (1998) |
| **1DDV** | InaD PDZ Domain | NorpA C-tail (6-mer) | `TPPSPF` (6 aa) | 500 nM | $-8.59\text{ kcal/mol}$ | $-25.3$ | $-7.75$ | **$-8.30\text{ kcal/mol}$** | **831 nM** | **$0.29\text{ kcal/mol}$** | Kimple et al., Nature 416:878 (2001) |
| **1EG4** | N-WASP EVH1 Domain | WIP peptide (13-mer) | `NMTPYRSP..` (13 aa) | 2.0 µM | $-7.78\text{ kcal/mol}$ | $-31.9$ | $-7.98$ | **$-8.13\text{ kcal/mol}$** | **1.1 µM** | **$0.35\text{ kcal/mol}$** | Peterson et al., Nat. Struct. Biol. 7:397 (2000) |
| **1NX1** | CtBP Corepressor | E1A peptide (11-mer) | `DAIDALSS..` (11 aa) | 1.8 µM | $-7.83\text{ kcal/mol}$ | $-42.7$ | $-8.38$ | **$-8.97\text{ kcal/mol}$** | **267 nM** | **$1.14\text{ kcal/mol}$** | Kumar et al., Mol. Cell 10:857 (2002) |
| **1OAI** | RanBP1 | Ran peptide (9-mer) | `DSGFSFGS..` (9 aa) | 4.0 µM | $-7.36\text{ kcal/mol}$ | $-25.7$ | $-7.76$ | **$-8.61\text{ kcal/mol}$** | **488 nM** | **$1.25\text{ kcal/mol}$** | Vetter et al., Nature 398:39 (1999) |
| **1T7F** | Androgen Receptor LBD | FXXLF peptide (8-mer) | `GLLWDLLT` (8 aa) | 1.1 µM | $-8.12\text{ kcal/mol}$ | $-34.3$ | $-8.07$ | **$-9.00\text{ kcal/mol}$** | **252 nM** | **$0.88\text{ kcal/mol}$** | Hur et al., PLoS Biol. 2:E274 (2004) |
| **2BBA** | Syntenin PDZ Domain | Syntenin peptide (14-mer) | `NYLFSPNG..` (14 aa) | 3.2 µM | $-7.50\text{ kcal/mol}$ | $-62.2$ | $-9.08$ | **$-9.58\text{ kcal/mol}$** | **95 nM** | **$2.08\text{ kcal/mol}$** | Kang et al., Structure 11:459 (2003) |
| **2FMF** | CheY Chemotaxis Protein | CheZ peptide (13-mer) | `QDQVDDLL..` (13 aa) | 4.5 µM | $-7.29\text{ kcal/mol}$ | $-13.3$ | $-7.31$ | **$-8.75\text{ kcal/mol}$** | **385 nM** | **$1.46\text{ kcal/mol}$** | Zhao et al., Genes Dev. 16:1100 (2002) |
| **3EQS** | MDM2 Oncoprotein | 11-mer p53 mutant | `TSFAEYWN..` (11 aa) | 5.0 nM | $-11.32\text{ kcal/mol}$ | $-49.7$ | $-8.63$ | **$-9.72\text{ kcal/mol}$** | **76 nM** | **$1.60\text{ kcal/mol}$** | Pazgier et al., PNAS 106:4665 (2009) |
| **1JWG** | SspB Adaptor Protein | tmRNA peptide (7-mer) | `DEDLLHI` (7 aa) | 170 nM | $-9.23\text{ kcal/mol}$ | $-43.4$ | $-8.40$ | **$-8.48\text{ kcal/mol}$** | **603 nM** | **$0.75\text{ kcal/mol}$** | Levchenko et al., Science 289:2354 (2000) |
| **1CZY** | Rad21 Cleavage Fragment | Kleisin peptide (7-mer) | `PQQATDD` (7 aa) | 1.5 µM | $-7.94\text{ kcal/mol}$ | $-19.1$ | $-7.52$ | **$-8.33\text{ kcal/mol}$** | **785 nM** | **$0.39\text{ kcal/mol}$** | Haering et al., Mol. Cell 15:951 (2004) |
| **2QOS** | Complement Protein C8 | C8 peptide (11-mer) | `LRYDSTAE..` (11 aa) | 850 nM | $-8.28\text{ kcal/mol}$ | $-49.2$ | $-8.61$ | **$-9.13\text{ kcal/mol}$** | **203 nM** | **$0.85\text{ kcal/mol}$** | Lovelace et al., J. Biol. Chem. 283:33145 (2008) |
| **2R7G** | Retinoblastoma Protein (Rb) | E2F peptide (10-mer) | `PPTLHELY..` (10 aa) | 2.2 µM | $-7.71\text{ kcal/mol}$ | $-50.1$ | $-8.65$ | **$-8.74\text{ kcal/mol}$** | **390 nM** | **$1.03\text{ kcal/mol}$** | Lee et al., Genes Dev. 16:3199 (2002) |
| **2VJ0** | Adaptin Appendage Domain | Accessory peptide (8-mer) | `PKGWVTFE` (8 aa) | 6.8 µM | $-7.05\text{ kcal/mol}$ | $-36.0$ | $-8.13$ | **$-8.85\text{ kcal/mol}$** | **325 nM** | **$1.80\text{ kcal/mol}$** | Edeling et al., Structure 14:1809 (2006) |
| **3P8F** | Matriptase (MT-SP1) | SFTI-1 peptide (14-mer) | `GRCTKSIP..` (14 aa) | 0.9 nM | $-12.34\text{ kcal/mol}$ | $-68.9$ | $-9.32$ | **$-10.25\text{ kcal/mol}$** | **31 nM** | **$2.09\text{ kcal/mol}$** | Farady et al., J. Mol. Biol. 369:1041 (2007) |
| **1LVM** | TEV Protease | Substrate peptide (7-mer) | `ENLYFQ` (6 aa) | 40.0 µM | $-5.99\text{ kcal/mol}$ | $-66.1$ | $-9.22$ | **$-8.57\text{ kcal/mol}$** | **526 nM** | **$2.58\text{ kcal/mol}$** | Phan et al., J. Biol. Chem. 277:50564 (2002) |
| **3QKK** | Bcl-xL | Dual BH3 peptide (10-mer) | `GRPRTTSF..` (10 aa) | 8.0 nM | $-11.04\text{ kcal/mol}$ | $-44.0$ | $-8.42$ | **$-8.48\text{ kcal/mol}$** | **610 nM** | **$2.56\text{ kcal/mol}$** | Lee et al., Cell Death Differ. 16:1330 (2009) |
| **1KL8** | Shank3 PDZ Domain | GKAP peptide (19-mer) | `IPGKRTES..` (19 aa) | 2.5 µM | $-7.64\text{ kcal/mol}$ | $-47.5$ | $-8.55$ | **$-9.96\text{ kcal/mol}$** | **50 nM** | **$2.32\text{ kcal/mol}$** | Im et al., J. Biol. Chem. 278:48099 (2003) |
- **Generalization Performance across Completely Unseen External Complexes (4 Audited Cohorts, 2,000-Resample Bootstrap 95% CIs):**
  - **Cohort 1 ($N=52$, 0% PDB Overlap, $15/52 < 100\text{ nM}$, $27/52 < 1\ \mu\text{M}$):** Crystal $r = \mathbf{0.550}$ `[0.320, 0.718]` ($p = 2.41 \times 10^{-5}$), $\rho = 0.478$, $\text{MAE} = \mathbf{1.40}$ `[1.15, 1.65]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.823$, $\text{AUC}_{<1\mu\text{M}} = 0.721$. **De novo docked:** $r = \mathbf{0.546}$ `[0.311, 0.720]`, $\rho = 0.473$, $\text{MAE} = 1.40$, $\text{AUC}_{<100\text{ nM}} = 0.811$.
  - **Cohort 2 ($N=49$, Physiological Signaling):** Crystal $r = \mathbf{0.535}$ `[0.285, 0.710]`, $\text{MAE} = \mathbf{1.27}$ `[1.06, 1.48]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.814$, $\text{AUC}_{<1\mu\text{M}} = 0.703$. **De novo docked:** $r = 0.538$, $\text{MAE} = 1.27$, $\text{AUC}_{<100\text{ nM}} = 0.806$.
  - **Cohort 3 ($N=46$, Strictly Sequence-Disjoint):** Crystal $r = \mathbf{0.563}$ `[0.283, 0.741]`, $\text{MAE} = \mathbf{1.25}$ `[1.03, 1.48]\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.817$, $\text{AUC}_{<1\mu\text{M}} = 0.708$. **De novo docked:** $r = 0.571$, $\text{MAE} = 1.25$, $\text{AUC}_{<100\text{ nM}} = 0.808$.
  - **Cohort 4 ($N=22$, Strictly $<35\%$ Global Receptor Identity & Sequence-Disjoint):** Crystal $r = \mathbf{0.489}$ `[0.137, 0.768]`, $\text{MAE} = \mathbf{1.27}$ `[0.97, 1.57]\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.705$ ($7/22$ positives). **De novo docked:** $r = 0.517$ `[0.156, 0.774]`, $\text{MAE} = \mathbf{1.25}$ `[0.95, 1.53]\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.714$ *(tiny $2/22$ `<100 nM` positive count makes `<100 nM` AUC variance-prone)*.
  - **Prospective Post-2022 Set ($N=15$, Dec 2022 – Aug 2025; `9/15 <30%` Receptor ID):** De novo $r = \mathbf{0.438}$ ($\rho = 0.307$, $\text{MAE} = 1.051$), Crystal $r = 0.411$, vs PRODIGY ($N=13$, $r = 0.017$, $\text{MAE} = 1.608$).
  - **PRODIGY v2.5.1 Baseline (`N=50–52`):** Crystal C1 $r = 0.261$, C3 $r = 0.116$; De Novo (v1.15 poses) C1 $r = 0.264$, C3 $r = 0.222$ (PepGroove leads across every cohort; unadjusted Steiger $p_{\text{raw}}=0.0081$ C3 Crystal, $0.0448$ C1 DeNovo, $0.0198$ C3 DeNovo).
  - **Contrastive Specificity & Within-Family Controls:** `binder_probability` separates scrambled decoys (`N=52` $\text{AUC} = \mathbf{0.705}$, $p = 4.10 \times 10^{-5}$; `N=15` post-2022 $\text{AUC} = \mathbf{0.727}$) and cross-target mismatches (`N=52` `p_target` $\text{AUC} = \mathbf{0.687}$, `binder_probability` $\text{AUC} = 0.583$); OOF within-family demeaned $r = 0.377$, $\rho = 0.315$ (`N=1,259`; external 7-family $r = 0.176$).
  - **Reproduction:** Run `python scripts/recover_exact_3d_descriptors.py`, `python scripts/run_pepgroove_v140_validation.py`, `python scripts/run_reviewer_controls.py`, `python scripts/benchmark_n52_docking_and_scoring.py`, `python scripts/benchmark_post2022_prospective.py`, `python scripts/reproduce_table3_capri.py`, and `python scripts/validate_optimize_hit_skempi.py`.
---

### 🔬 Architectural Context vs. Published Docking Literature

To clarify PepGroove's practical role alongside established structural predictors (where GPU co-folding and external Rosetta/HADDOCK web servers were not re-executed on our CPU-only Xeon workstation; live local comparisons cover `AutoDock Vina v1.2.5`, `PRODIGY v2.5.1`, and `PepGroove` in [BENCHMARKS.md](BENCHMARKS.md)):

| Feature / Criterion | AutoDock Vina Rigid / Flex (`executed locally`) | Rosetta FlexPepDock (`literature`) | AlphaFold-Multimer / AF3 (`literature`) | **PepGroove (`v1.15.0`, `executed locally`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Method** | Torsion-frozen Rigid vs Flexible grid search | High-resolution MC + all-atom minimization | End-to-end deep co-folding | `PeptideBuilder` priors + 8-axis SVD & HADDOCK polish + Dual-Tower ESM-2 + Contrastive Specificity |
| **Pose Accuracy (CAPRI / DockQ)** | Rigid: `6/7` Acceptable+; Flex: `1/7` finished (`1BE9` Acc.), `6/7` timeout `>60 s` | $1.0\text{–}2.5\text{ \AA}$ refinement | $\sim 1.0\text{–}1.8\text{ \AA}$ folding | **$53.8\%$ ($28/52$) CAPRI Acceptable+, median $\text{DockQ}=0.257$ (`57.7% >= 0.23`; `7/7 = 100%` on 7-fold)** |
| **Binding Affinity ($\Delta G$)** | Uncalibrated empirical score | Rosetta Energy Units (REU) | Confidence (`pLDDT`, `ipTM`) only | **Calibrated $\Delta G^\circ$ ($r=0.489\text{–}0.571$ C1–C4, $0.438$ post-2022, Direct ITC/SPR CV $r=0.635$)** |
| **Compute Time (20-core CPU)** | Rigid: `18.72 s` mean; Flex: `6/7 >60 s` | `30–120 min` | `5–15 min` (GPU) | **`3.3–9.9 s` (`mean 5.17 s`, `~3.6×` faster than Rigid Vina)** |
| **Lead Optimization** | Not built-in | Manual point mutations | Not built-in | **Joint $(\chi_1, \chi_2)$ + 11.0 Å Flex Receptor UFF (`SKEMPI r = 0.555`, Ala `r = 0.772`)** |

#### Key Insights from Literature Comparison:
1. **Structural Folding vs. Quantitative Affinity:**
   - Deep learning methods like **AlphaFold 3** and **AlphaFold-Multimer** excel at de novo coordinate folding ($L$-RMSD $\le 1.5\text{ \AA}$ on defined interfaces in PepPCBench). However, their confidence outputs ($\text{pLDDT}$, $\text{ipTM}$) reflect structural prediction certainty, not physical binding affinity ($\Delta G$ or $K_d$). They cannot quantitatively rank candidate binders by potency.
2. **Complete Elimination of AutoDock Vina:**
   - Standard AutoDock Vina was parameterized on rigid small molecules (20–50 atoms). On flexible peptides (100–300 atoms), Vina's empirical scoring merely counts contacts, frequently ranking non-native folded knots or distorted poses as Mode 1.
   - **PepGroove Solution:** AutoDock Vina, PDBQT united-atom conversions, and Meeko have been **completely eliminated from the core docking and screening pipeline** (retaining an optional legacy CLI for backward compatibility with external Vina workflows). In their place, PepGroove employs a **Rigid-Conformer Native 3D Geometric Surface Docking Engine**:
     - Operates 100% in Cartesian coordinates ($\text{\AA}$) directly on standard PDB files via Gemmi & NumPy.
     - Aligns peptide longitudinal axis with pocket cleft eigenvectors ($u_{\text{long}} \parallel \pm v_{\text{long}}$).
     - Samples longitudinal rolls and solvent outward normal depths.
     - Evaluates poses with continuous soft-core Lennard-Jones ($15 \times (1.8 - r)$ wall) and distance-dependent Coulomb electrostatics ($\varepsilon(r) = 4r$).
     - Refines interface contacts via 6-DOF Nelder-Mead downhill simplex minimization in seconds on CPU.
3. **High-Throughput Virtual Screening Funnel:**
   - Traditional peptide dockers (CrankPep, FlexPepDock) require 15–120 minutes per peptide, making virtual screening of thousands of peptides impractical. PepGroove completes rigid-conformer groove docking in 1.3–8.0 seconds per peptide on CPU while outputting cross-target $\Delta G^\circ$ estimates.

---

## ⚡ Multi-Threading & CPU Resource Management

PepGroove is built for high-throughput concurrency, scaling seamlessly from 4-core laptops to 128-core HPC compute nodes.

### Thread Budgeting Architecture (`--threads` / `-t` & `--max-workers`)

```
                          User Thread Budget: --threads T
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
     Concurrent Docking Workers             Search CPU Allocation per Worker
     W = min(threads, max_workers)          C_task = max(1, T // W)
```

1. **`--threads`, `-t` (Total CPU Thread Budget)**:
   - Sets the global upper bound on simultaneous CPU threads across all subprocesses.
   - Defaults to `os.cpu_count()` (all available CPU cores).
2. **`--max-workers` (Concurrent Task Processes)**:
   - Controls how many peptides dock simultaneously.
   - Defaults to `min(threads, 4)` to prevent RAM thrashing and disk I/O bottlenecks.
3. **Low-level Subprocess Allocation**:
   - Each individual geometric search process is given `threads // num_workers` CPU search threads.
   - **Strict upper bound:** Total active CPU usage will never exceed `--threads`.
4. **Lead Optimization Parallelism (`optimize-hit`)**:
   - The `--threads` parameter parallelizes alanine scanning and 20-amino-acid mutation scanning across a Python `ThreadPoolExecutor`, speeding up saturation mutagenesis from minutes to seconds.

### Recommended Settings:

| Environment | Cores | Recommended CLI Flags | Description |
| :--- | :--- | :--- | :--- |
| **Laptop / Desktop** | 4 – 8 | `--threads 6 --max-workers 2` | Smooth desktop responsiveness without overheating |
| **High-End Workstation** | 16 – 32 | `--threads 24 --max-workers 6` | High throughput (~150 peptides/hour) |
| **Compute Server / HPC** | 64 – 128 | `--threads 64 --max-workers 16` | Maximum batch throughput (~1,000+ peptides/hour) |

---

## 📦 Installation

### Method 1: Conda / Mamba (Recommended, 1-Command Setup)

```bash
# Clone the repository
git clone https://github.com/Your-Random-Variable/amp-screen.git
cd amp-screen

# Create and activate environment
conda env create -f environment.yml
conda activate pepgroove
```

### Method 2: Pip & System Tools

PepGroove requires **no external docking binaries** (AutoDock Vina is completely removed from the core pipeline). Standard Python packages handle all docking, coordinates, and biophysics:

```bash
# Base installation (includes pre-trained 1,451-complex ESM-2 Dual-Tower ensemble and dataset):
pip install .

# Optional extras:
pip install ".[relaxation]"   # Enables OpenBabel UFF interface force-field relaxation
pip install ".[legacy]"       # Enables legacy Meeko PDBQT export interoperability
pip install ".[all]"          # Installs all optional extras

# Development / Editable install:
pip install -e ".[all]"
```

> **Note on Optional Extensions:**
> - **OpenBabel (`.[relaxation]`):** Optional force-field interface relaxation (UFF / MMFF94) before scoring (`--relax`). If absent, the pipeline runs and scores native PDB structures directly.
> - **Meeko (`.[legacy]`):** Preserved exclusively for backwards interoperability with legacy PDBQT pipelines (`prepare_peptide_pdbqt`). Core screening operates 100% in native Cartesian coordinates ($\text{\AA}$) without PDBQT.

### Supported Platforms & CI Validation
- **Continuous Integration (CI):** Formally validated on **Ubuntu Linux (x86_64, Python 3.10 and 3.11)** via GitHub Actions with automated 70-test suites (`69` passed, `1` skipped optional OpenBabel), wheel packaging smoke tests, and benchmark reproduction.
- **Cross-Platform Compatibility:** **macOS** and **Windows** are architecturally supported (pure Python/Gemmi/NumPy implementations with cross-platform path handling), but automated CI matrix runs currently focus on Linux.

Verify installation:
```bash
pepgroove --version
```

---

## 📖 Complete CLI Options Reference

The `pepgroove` CLI (backwards-compatible alias `amp-screen`) provides seven core subcommands:
1. `membrane`: Sequence-first peptide membrane biophysical profiling using Wimley-White thermodynamics & amphipathic moments (no docking required)
2. `target` (or `run` / `screen`): End-to-end automated multi-stage target-directed virtual screening pipeline
3. `optimize-hit`: In silico alanine scanning & affinity-maturing lead optimization
4. `score`: Standalone physics and solution thermodynamics rescoring for existing complexes
5. `benchmark`: CAPRI structural evaluation and affinity validation across 14 reference co-crystal benchmarks
6. `pockets`: Surface cavity discovery, profiling, and 0–100 Druggability scoring using 7-ray PSP LIGSITE grid concavity
7. `alphafold`: Fetch AlphaFold target structures, prepare AF-Multimer / AF3 inputs, and evaluate co-complexes

---

### 1. `pepgroove membrane` (Auxiliary Sequence-First Membrane Annotator)

Screens large peptide libraries (>100,000 peptides/hour) using Wimley-White interfacial partitioning ($\Delta G_{\text{w}\to\text{if}}$), octanol transfer free energy ($\Delta G_{\text{w}\to\text{oct}}$), Eisenberg amphipathic moments ($\mu_H$), Membrane Permeabilization Index (MPI), and in silico therapeutic index.

```bash
pepgroove membrane \
  --library examples/peptides/benchmark_amps.fasta \
  --output ./membrane_screening_results \
  --top 20
```

#### Options Table:

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--library` | `-l` | Path / Str | *Required* | Peptide library FASTA file, CSV containing a `'sequence'` column, or raw sequence. |
| `--output` | `-o` | Path | `./membrane_screening_results` | Output directory for membrane screening leaderboard CSV. |
| `--top` | | Int | `20` | Number of top candidates to display in the CLI leaderboard. |

---

### 2. `pepgroove target` / `pepgroove run`

Runs the end-to-end multi-stage virtual screening funnel against a target protein binding pocket.

```bash
pepgroove target \
  --receptor examples/receptors/target.pdb \
  --library examples/peptides/benchmark_amps.fasta \
  --output ./screening_results \
  --threads 8
```

#### Full Options Table:

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--receptor` | `-r` | Path / ID | *Required* | Receptor PDB file path or 4-letter RCSB PDB ID (e.g. `1YCR`, `2MLT`). |
| `--rec-chain` | | String | `A` | Target receptor chain ID to isolate and clean (removes bound peptides/waters). |
| `--library` | `-l` | Path | *Required* | Peptide library FASTA file, or folder of pre-generated PDB structures. |
| `--output` | `-o` | Path | `./screening_results` | Output directory for all screening results, poses, and reports. |
| `--threads` | `-t` | Int | All CPUs | Total CPU threads allocated across parallel docking processes. |
| `--max-workers` | | Int | `min(threads, 4)` | Maximum concurrent docking worker processes. |
| `--center` | | Float × 3 | Auto | Grid box center coordinates `(x y z)` in Å. |
| `--size` | | Float × 3 | Auto | Grid box dimensions `(sx sy sz)` in Å. |
| `--pocket-residues`| | String | None | Comma-separated pocket residues (e.g. `'A:45,A:48,A:52'`). |
| `--auto-pocket` | | Flag | `True` | Automatically detect druggable surface cavities if `--center` is omitted. |
| `--no-auto-pocket`| | Flag | | Disable pocket detection; use whole-protein search box. |
| `--padding` | | Float | `8.0` | Grid box padding around receptor or detected pocket (Å). |
| `--conformation` | `-c` | Choice | `auto` | Secondary structure prior: `auto` (sequence propensity), `helix`, `sheet`, `extended`, `ppii`, or `ensemble`. |
| `--flexibility` | | Choice | `rigid` | Stage 1 flexibility: `rigid` (fast HTVS) or `sidechain`. |
| `--disulfide-lock`| | Flag | `True` | Perceive and lock intra-peptide disulfide bonds (SG-SG) and cyclic topology. |
| `--no-disulfide-lock` | | Flag | | Treat cysteines as standard flexible thiols. |
| `--exhaustiveness`| `-e` | Int | `2` | Stage 1 geometric search exhaustiveness / rotational density. |
| `--refine-top` | | Int | `3` | Stage 2: Number of top hits to refine with local simplex minimization (set `0` to skip Stage 2). |
| `--refine-exhaustiveness` | | Int | `4` | Stage 2: Geometric search exhaustiveness for local interface refinement. |
| `--num-modes` | | Int | `9` | Maximum binding modes generated per peptide. |
| `--rescore-modes` | | Int | `5` | Number of candidate modes to evaluate with explicit HADDOCK physics & ML affinity. |
| `--top` | | Int | `5` | Number of top candidates to export co-complex PDBs for. |
| `--obabel-bin` | | Path | From PATH | Custom path to OpenBabel binary. |
| `--ml-model` | | Path | `Auto-load` | Path to trained complex ensemble model (`data/trained_complex_ensemble.joblib` loaded automatically). |
| `--relax` | | Flag | `False` | Perform interface force-field relaxation (UFF) before Stage 3 physics scoring. |
| `--no-ml` | | Flag | `False` | Disable Stage 3 HADDOCK physics and consensus rescoring. |
| `--blind-pockets` | | Int | `1` | Number of top druggable surface pockets to dock against in blind docking mode (e.g. `5`). |
| `--blind-docking` | | Flag | `False` | Enable comprehensive multi-pocket blind docking across the top 5 predicted receptor surface cavities. |

> **Structure Generation:** By default, PepGroove builds rigid canonical 3D peptide conformers locally using Ramachandran secondary-structure dihedrals (`PeptideBuilder`), or scores co-folded complexes generated via AlphaFold-Multimer or AlphaFold 3.

---

### 3. `pepgroove optimize-hit`

Performs alanine scanning to map hotspot residues and mutation scanning to engineer affinity gains.

```bash
pepgroove optimize-hit \
  --complex screening_results/top_complexes/complex_Hit1.pdb \
  --rec-chain A \
  --pep-chain B \
  --mode all \
  --threads 8
```

#### Full Options Table:

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--complex` | `-c` | Path | *Required* | Input docked co-complex PDB file (receptor + peptide). |
| `--rec-chain` | | String | `A` | Receptor chain identifier in complex. |
| `--pep-chain` | | String | `B` | Peptide chain identifier in complex. |
| `--output` | `-o` | Path | `<cpx_dir>/lead_opt` | Output directory for optimization CSV reports and mutated PDBs. |
| `--mode` | | Choice | `all` | Optimization mode: `alanine` (hotspots), `rational` (mutations), or `all`. |
| `--positions` | | String | None | Comma-separated 1-based residue numbers to mutate (e.g. `'1,4,7'`). If omitted, scans tolerant interface positions. |
| `--substitutions` | | String | Rational | Comma-separated amino acids to test (e.g. `'W,F,Y,R,K,E,D'`). |
| `--pocket-residues`| | String | None | Target pocket residues for AIR restraint evaluation. |
| `--top-n` | | Int | `10` | Number of top optimized variants to export. |
| `--threads` | `-t` | Int | All CPUs | Number of CPU worker threads for parallel mutation scanning. |

> **Lead Optimization Scoring:** Predicted $\Delta\Delta G$ and fold-change values serve as empirical heuristic ranking metrics for prioritizing candidate substitutions in wet-lab assays, rather than all-atom thermodynamic free energies.

---

### 4. `pepgroove score`

Standalone rescoring of any existing protein-peptide complex PDB using the HADDOCK-inspired energy function.

```bash
pepgroove score \
  --complex benchmarks/1ycr.pdb \
  --rec-chain A \
  --pep-chain B \
  --relax
```

#### Full Options Table:

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--complex` | `-c` | Path | *Required* | Input co-complex PDB file to score. |
| `--rec-chain` | | String | `A` | Receptor chain identifier (default: `A`). |
| `--pep-chain` | | String | `B` | Peptide chain identifier (default: `B`). |
| `--pocket-residues`| | String | None | Comma-separated pocket residues for AIR restraint calculation. |
| `--relax` | | Flag | `False` | Perform interface energy minimization (50 steps UFF) before scoring. |
| `--output` | `-o` | Path | None | Optional directory to save relaxed complex structure and report. |

---

### 5. `pepgroove benchmark`

Calculates CAPRI & DockQ evaluation metrics against reference crystal structures or executes the validation suites.

```bash
# Option A: Run complete reproducible co-crystal docking benchmark across 14 complexes
pepgroove benchmark --run-all

# Option B: Evaluate a specific predicted complex against reference crystal
pepgroove benchmark \
  --complex predicted_pose.pdb \
  --reference reference_crystal.pdb \
  --rec-chain A \
  --pep-chain B \
  --out-superimposed superimposed.pdb
```

#### Full Options Table:

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--mode` | | Choice | `target` | Benchmark mode: `target` (co-crystal docking recovery across 14 complexes). |
| `--run-all` | | Flag | `False` | Run standardized validation suite across all 14 benchmark co-crystals. |
| `--benchmarks-dir` | | Path | `./benchmarks` | Directory containing benchmark co-crystal PDB files. |
| `--complex` | `-c` | Path | None | Predicted / docked complex PDB file. |
| `--reference` | `-r` | Path | None | Reference experimental co-crystal PDB file. |
| `--rec-chain` | | String | `A` | Receptor chain ID in predicted complex. |
| `--pep-chain` | | String | `B` | Peptide chain ID in predicted complex. |
| `--ref-rec-chain`| | String | `--rec-chain` | Receptor chain ID in reference crystal. |
| `--ref-pep-chain`| | String | `--pep-chain` | Peptide chain ID in reference crystal. |
| `--out-superimposed` | `-o` | Path | None | Path to save receptor-superimposed complex PDB. |

---

### 6. `pepgroove pockets`

Standalone cavity discovery, profiling, and 0–100 Druggability scoring using 7-ray Protein-Solvent-Protein (PSP / LIGSITE standard) grid concavity:

```bash
pepgroove pockets \
  --receptor benchmarks/1ycr.pdb \
  --rec-chain A \
  --top-pockets 5 \
  --output ./pocket_analysis
```

#### Full Options Table:

| Option | Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--receptor` | `-r` | Path / ID | *Required* | Receptor PDB file path or 4-letter RCSB PDB ID (e.g. `1ycr`). |
| `--rec-chain` | | String | `A` | Receptor chain ID to isolate and profile. |
| `--top-pockets` | `-k` | Int | `5` | Number of top distinct druggable surface pockets to detect and score. |
| `--output` | `-o` | Path | `./pocket_analysis` | Directory to save `pockets_summary.csv` and `view_pockets.pml`. |
| `--padding` | | Float | `8.0` | Grid box padding around pocket bounding box (Å). |
| `--min-distance` | | Float | `8.0` | Minimum spatial separation between pocket centers in Å (prevents redundant sub-lobes). |

---

### 7. `pepgroove alphafold` (AlphaFold Suite for Unknown Targets & Peptides)

End-to-end AlphaFold workflow for uncharacterized targets and de novo designed peptides:

#### Step 1: Fetch Unknown Target from AlphaFold Database (AFDB)
Directly query the AlphaFold Database by UniProt accession ID (e.g. `P04637`), extract structural confidence (pLDDT), and clean the coordinates:
```bash
pepgroove alphafold fetch --uniprot P04637 --output ./target_receptors/
```
*Tip:* You can also pass a UniProt ID directly to `--receptor` in `pepgroove run` or `pepgroove target` (e.g. `--receptor P04637`), and the pipeline will automatically resolve and download the AlphaFold structure from AFDB.

#### Step 2: Prepare AlphaFold-Multimer & AlphaFold 3 Co-Folding Inputs
Generate co-folding job inputs for candidate peptides against the target receptor:
```bash
pepgroove alphafold prep \
  --target-seq "<TARGET_SEQUENCE>" \
  --peptide-seq "ETFSDLWKLLPEN" \
  --job-name Target_Peptide_Lead \
  --output ./af_multimer_inputs/
```
- Creates ColabFold FASTA (`<target>:<peptide>`) and automated runner script (`run_colabfold_*.sh`).
- Creates **AlphaFold 3 JSON** ready for direct upload to [alphafoldserver.com](https://alphafoldserver.com).

#### Step 3: Evaluate & Triage Co-Complex Structures
Score co-folded AlphaFold-Multimer / AF3 complex PDB models with HADDOCK-inspired physics, Dual-Tower ESM-2 + Physics $\Delta G^\circ$, and peptide sequence biophysics:
```bash
pepgroove alphafold score \
  --complex-pdb complex_Design_B.pdb \
  --target-chain A \
  --peptide-chain B
```
- **Interface pLDDT & Confidence:** Extracts residue pLDDT at the binding interface ($\le 5\ \text{\AA}$).
- **HADDOCK Force-Field Physics:** $E_{\text{vdw}}$, $E_{\text{elec}}$, $E_{\text{desolv}}$, buried surface area (BSA), and steric clash detection.
- **Dual-Tower ESM-2 + Physics Calibrated Affinity:** Predicts solution $K_d$ and thermodynamic $\Delta G$ using the validated multi-model ensemble.
- **Toxicity & Hemolysis Profiling:** Net charge at physiological pH 7.4, Eisenberg hydrophobic moment ($\mu_H$), mean hydrophobicity, hemolysis risk, and polycationic cytotoxic hazard ($> +7.0$).
- **Executive Decision Triage:**
  - `🟢 RECOMMENDED LEAD` (High confidence, potent $K_d < 300\ \text{nM}$, 0 clashes, safe charge & low hemolysis)
  - `🟡 BACKUP CANDIDATE` (Moderate confidence / viable alternative)
  - `🔴 REJECTED` (Steric clash, membrane impermeable, or cytotoxic danger)

---

## 📁 Output File Structure

A virtual screening run creates the following organized folder hierarchy:

```
screening_results/
├── screening_report.html             # Interactive HTML report (uses 3Dmol.js via cdnjs for WebGL rendering)
├── screening_leaderboard.csv         # Comprehensive multi-metric consensus leaderboard
├── screening_leaderboard_refined.csv # Stage 2 flexible sidechain refined candidate scores
├── screening_leaderboard_stage1.csv  # Stage 1 high-throughput screening scores
├── view_hits.pml                     # One-click PyMOL visualization script with color-coded contacts
├── target_receptor.pdb               # Prepared and cleaned receptor structure
├── top_complexes/                    # Combined receptor + peptide co-complex PDB structures
│   ├── complex_Hit1.pdb
│   └── complex_Hit2.pdb
├── docking_poses/                    # Stage 1 native Cartesian PDB docked poses and binding modes
└── docking_poses_stage2/             # Stage 2 local simplex interface refined poses
```

---

## 🧠 Machine Learning Training & Datasets

PepGroove ships with curated, reproducible training and validation datasets in `data/`, allowing all machine learning components to be retrained, verified, or fine-tuned on custom experimental data:

### Protein-Peptide Complex Affinity Dataset (`pepgroove/data/pdbbind_peptide_affinity_dataset.csv`)
- **Sample Cohort ($N=1,451$):** Curated hybrid corpus of protein-peptide complexes across **283 distinct receptor families** (`1,054` PDBbind v2020 + PepBDB entries across 52 families plus `397` non-immunology PPB-Affinity verified hetero-peptide 3D wwPDB complexes across 237 families, including `733` exact non-imputed crystallographic 3D complexes, `109` cyclic peptides, and `42` nucleophilic/covalent-contact complexes) with experimentally measured $K_d$/$K_i$/$\text{IC}_{50}$ ($\text{p}K_d$ values).
- **Features:** 96 structural/physical/sequence dimensions + 32D PCA-16 ESM-2 PLM embeddings + 2D cyclic/covalent topology flags (`71D` Sequence+PLM+Topology tower and `130D` Verified-3D structural tower trained exclusively on the `733` exact non-imputed crystallographic complexes) + contrastive specificity heads (`pepgroove/specificity.py`).
- **Zero-Fold-, Zero-Checkpoint-, & Zero-Target-Leakage Nested Cross-Validation (5×4 GroupKFold across 283 Receptor Families):**
  - **ESM-2 Dual-Tower Positive Ridge Meta-Learner (`w_phys=0.0` deployed, `N=1,451`):** Pearson $r = \mathbf{0.512}$ ($p = 9.12 \times 10^{-98}$), Spearman $\rho = \mathbf{0.471}$, $\text{MAE} = \mathbf{0.748\text{ pKd}}$ (~$1.02\text{ kcal/mol}$), $\text{RMSE} = \mathbf{0.995\text{ pKd}}$ (~$1.36\text{ kcal/mol}$); **`N=827` Direct Equilibrium Subset (ITC/SPR/NMR/FL)**: $r = \mathbf{0.635}$, $\rho = 0.573$, $\text{MAE} = 0.73\text{ kcal/mol}$. Evaluated strictly on the `N=733` exact non-imputed crystallographic subset: **Tower B** $r = \mathbf{0.477}$, $\text{MAE} = 1.29\text{ kcal/mol}$, `v1.15.0` $r = 0.473$, $\text{MAE} = 1.28$.
  - **Independent Held-Out External Benchmarks (`N=52` Pre-2020 + `N=15` Post-2022, 2,000-resample 95% CIs):**
    - Pre-2020 Cohort 1 ($N=52$ All; $15/52 < 100\text{ nM}$, $27/52 < 1\ \mu\text{M}$): Crystal $r = 0.550$ `[0.320, 0.718]`, $\text{MAE} = 1.40\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.823$; **De novo docked**: $r = 0.546$ `[0.311, 0.720]`, $\text{AUC}_{<100\text{ nM}} = 0.811$.
    - Pre-2020 Cohort 2 ($N=49$ Signaling): Crystal $r = 0.535$ `[0.285, 0.710]`, $\text{MAE} = 1.27\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.814$; **De novo docked**: $r = 0.538$, $\text{MAE} = 1.27$, $\text{AUC}_{<100\text{ nM}} = 0.806$.
    - Pre-2020 Cohort 3 ($N=46$ Sequence-Disjoint): Crystal $r = 0.563$ `[0.283, 0.741]`, $\text{MAE} = 1.25\text{ kcal/mol}$, $\text{AUC}_{<100\text{ nM}} = 0.817$; **De novo docked**: $r = 0.571$, $\text{MAE} = 1.25$, $\text{AUC}_{<100\text{ nM}} = 0.808$.
    - Pre-2020 Cohort 4 ($N=22$ $<35\%$ Global Receptor Identity & Sequence-Disjoint): Crystal $r = 0.489$ `[0.137, 0.768]`, $\text{MAE} = 1.27\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.705$; **De novo docked**: $r = 0.517$ `[0.156, 0.774]`, $\text{MAE} = 1.25\text{ kcal/mol}$, $\text{AUC}_{<1\mu\text{M}} = 0.714$.
    - Post-2022 Prospective Cohort ($N=15$, Dec 2022 – Aug 2025; `9/15 <30%` Receptor ID): De novo $r = 0.438$, $\text{MAE} = 1.051\text{ kcal/mol}$, CAPRI Acceptable+ `40.0%` (`6/15`), `binder_probability` scrambled $\text{AUC} = 0.727$.
- **Retrain Command:**
  ```bash
  # Defaults automatically resolve to the package-bundled dataset and model
  python train_ml_model.py

  # Or, specifying paths explicitly (using the canonical package-data locations):
  python train_ml_model.py --data pepgroove/data/pdbbind_peptide_affinity_dataset.csv --output pepgroove/data/trained_complex_ensemble.joblib
  ```

---

## 🧪 Testing & Verification

Run the comprehensive unit test, benchmark, and regression test suites:

```bash
# 1. Train or re-evaluate complex affinity ensemble (1,451 complexes, GroupKFold CV across 283 families)
python train_ml_model.py

# 2. Run Standardized Co-Crystal Benchmark Suite (14 complexes, bound co-crystal pose rescoring)
python run_benchmarks.py

# 3. Run Prospective Blind External Validation Benchmark Suite (52 zero-overlap complexes)
python run_external_benchmark.py

# 4. Run Complete Automated Test Suite (70 tests: 69 passed, 1 skipped optional OpenBabel)
pytest tests/
```

---

## 📝 Manuscript & Publications

A complete manuscript formatted for ***Bioinformatics* (Oxford Academic)** is available in the repository:
- **Manuscript (Markdown):** [`manuscript/Bioinformatics_Application_Note.md`](manuscript/Bioinformatics_Application_Note.md)
- **Supplementary Information:** [`manuscript/Supplementary_Information.md`](manuscript/Supplementary_Information.md)

---

## 📚 Citation

If you use **PepGroove** in your research, please cite:

```bibtex
@software{pepgroove_2026,
  author = {Singh, Ankur},
  title = {PepGroove: CPU-Only Rigid-Conformer Groove Docking and Cross-Target Binding Free-Energy Estimation for Protein–Peptide Complexes},
  url = {https://github.com/Your-Random-Variable/amp-screen},
  version = {1.15.0},
  year = {2026}
}
```

---

## 📄 License & Data Provenance

- **Software Source Code & Pre-trained Model Weights:** Licensed under the permissive [MIT License](LICENSE).
- **Curated Complex Affinity Dataset:** Distributed under [ODC-By v1.0 / CC-BY 4.0](DATA_PROVENANCE_AND_LICENSE.md) for academic research and computational reproduction.
- **Data Provenance & Terms of Use:** For detailed data provenance, primary wwPDB coordinate credits, and PDBbind / PepBDB academic attributions, see [DATA_PROVENANCE_AND_LICENSE.md](DATA_PROVENANCE_AND_LICENSE.md).
