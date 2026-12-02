# Supplementary Information: PepGroove (`v1.15.0`)

**Title:** PepGroove: CPU-Only Rigid-Conformer Groove Docking and Cross-Target Binding Free-Energy Estimation for Protein–Peptide Complexes  
**Author:** Ankur Singh  

---

## Supplementary Note S1: 96-Dimensional Complex Descriptor Space & 37D Sequence Subset

The 96-dimensional complex descriptor vector (`pepgroove.ml_scorer.FEATURE_NAMES`) is divided into 37 strictly sequence-intrinsic descriptors (`SEQUENCE_ONLY_FEATURES`, zero 3D or `E_HADDOCK` terms) used in Tower A, plus 59 crystal/docked structural descriptors added in Tower B (`130D` = `96D` + `32D` ESM-2 PCA-16 + `2D` cyclic/covalent topology flags):

1. **Intermolecular Element-Pair Contacts ($2 \times 10 = 20$ features):**
   - Distance bins for 10 atomic element pairs: $(\text{C-C}, \text{C-N}, \text{C-O}, \text{C-S}, \text{N-N}, \text{N-O}, \text{N-S}, \text{O-O}, \text{O-S}, \text{S-S})$.
   - Shell 1 (Close): $d \le 4.0\text{ \AA}$ (normalized by peptide heavy-atom count $N_{\text{pep}}$).
   - Shell 2 (Medium): $4.0 < d \le 8.0\text{ \AA}$ (normalized by peptide heavy-atom count $N_{\text{pep}}$).

2. **HADDOCK 2.4 Force Field Terms (6 features):**
   - $E_{\text{vdw}}$ (van der Waals Lennard-Jones 12-6).
   - $E_{\text{elec}}$ (Coulomb electrostatic energy with $\varepsilon(r) = 4r$).
   - $E_{\text{desolv}}$ (Eisenberg atomic solvation energy).
   - $E_{\text{HADDOCK}}$ (composite weighted linear combination).
   - $\text{BSA}$ (Buried Surface Area via Shrake-Rupley, $\text{\AA}^2$).
   - Total non-bonded intermolecular interaction energy ($E_{\text{vdw}} + E_{\text{elec}}$).

3. **Interface Contact Chemistry (4 features):**
   - Hydrogen bond count ($d_{\text{D-A}} \le 3.5\text{ \AA}$).
   - Salt bridge count ($d_{\text{N-O}} \le 4.0\text{ \AA}$ between charged Arg/Lys and Asp/Glu).
   - Hydrophobic contact count ($d \le 4.5\text{ \AA}$ between non-polar carbons).
   - Atomic clash count ($d < 2.0\text{ \AA}$).

4. **Normalized Energetics & Contact Densities (9 features):**
   - $E_{\text{vdw}} / L$, $E_{\text{elec}} / L$, $\text{BSA} / L$.
   - Contact density ($\text{Total Contacts} / L$).
   - Energetic partition ratios: $|E_{\text{elec}}| / \max(1, |E_{\text{vdw}}|)$, $\text{Polar Contacts} / \max(1, \text{Hydrophobic Contacts})$, $E_{\text{desolv}} / \max(1, \text{BSA})$.
   - Close-to-medium contact shell ratio.

5. **Charge & Electrostatic Architecture at pH 7.4 (5 features):**
   - Formal net charge $Z$ calculated via Henderson-Hasselbalch equation at physiological pH 7.4.
   - Positive charge count ($K+R$).
   - Negative charge count ($D+E$).
   - Charge density ($Z / L$).
   - Salt bridge potential ratio ($\min(N_{\text{pos}}, N_{\text{neg}}) / L$).

6. **Amino Acid Composition & Stereochemical Classes (12 features):**
   - Hydrophobic ratio ($\text{V, I, L, M, F, W, Y}$).
   - Net hydropathy index (Kyte-Doolittle GRAVY).
   - Sulfur-containing fraction ($C+M$).
   - Basic fraction ($K+R+H$).
   - Acidic fraction ($D+E$).
   - Hydroxyl fraction ($S+T+Y$).
   - Amide fraction ($N+Q$).
   - $\beta$-branched aliphatic fraction ($V+I+T$).
   - Proline fraction ($P / L$).
   - Glycine flexibility fraction ($G / L$).
   - Aromatic interaction density ($F+W+Y$).
   - Molecular weight ($M_w$) in Daltons.

7. **Membrane & Interfacial Partitioning Biophysics (4 features):**
   - Wimley-White water-to-octanol transfer free energy ($\Delta G_{\text{w}\to\text{oct}}$).
   - Wimley-White water-to-interface transfer free energy ($\Delta G_{\text{w}\to\text{if}}$).
   - Eisenberg hydrophobic moment ($\mu_H$).
   - Boman protein-binding index (kcal/mol).

8. **Secondary Structure Propensities (3 features):**
   - Chou-Fasman $\alpha$-helical propensity.
   - Chou-Fasman $\beta$-sheet propensity.
   - Polyproline-II (PPII) extended conformation propensity.

9. **Backbone Flexibility & Torsional Estimates (6 features):**
   - Estimated rotatable bonds ($N_{\text{rot}}$).
   - Conformational entropy penalty estimate ($\Delta S_{\text{conf}} \sim N_{\text{rot}} \cdot R \ln 3$).
   - Packing burial ratio ($\text{BSA} / \text{SASA}_{\text{pep}}$).
   - Interface packing density ($\text{Heavy Atoms} / \text{BSA}$).
   - Polar surface area fraction ($\text{PSA} / \text{BSA}$).
   - Aromatic burial density.

---

## Supplementary Table S1: Complete Prospective Held-Out Benchmarks ($N=52$ Pre-2020 & $N=15$ Post-2022)

Full tabular results for all 52 held-out co-crystal complexes (1993–2019, 0% training overlap) are deposited in `benchmarks/external_test_set/external_benchmark_results.csv`, and all 15 prospective post-2022 co-crystal complexes (2022–2025, 0% overlap with 1982–2021 training corpus) are deposited in `benchmarks/post2022_prospective_results.csv` and documented in `BENCHMARKS.md`.

## Supplementary Note S2: v1.15.0 Contrastive Specificity & Joint Flexible Mutator Modules

- **`pepgroove/specificity.py`**:
  - `LinearCLIPMatcher`: Family-masked InfoNCE bilinear cosine projection aligning 320D `facebook/esm2_t6_8M_UR50D` peptide and receptor embeddings across unseen target families.
  - `SeqOrderNet`: Sequence-order BiGRU + 1D-CNN discriminating native ordered peptides from composition-matched scrambled permutations (`binder_probability` = `0.55 * p_target + 0.45 * p_order`, where Exact-3D pockets incorporate an 8D `LightGBM` pocket complementarity score at 0.35 weight).
  - `fit_within_family_head`: `CatBoostRegressor` trained on family-demeaned `pKd` residuals using 47D sequence-order features and PCA-16 interactions (`gamma = 0.35` blend with cross-target ensemble).
- **`pepgroove/lead_optimizer.py`**: Joint $12 \times 12$ $(\chi_1, \chi_2)$ sidechain rotamer placement plus fast 11.0 $\text{\AA}$ local sub-box UFF receptor sidechain relaxation (`relax_complex_interface` with `flexible_receptor_radius > 0`), eliminating rigid-receptor steric spikes on `SKEMPI 2.0`.
