# Data Directory & Canonical Asset Organization

## Canonical Asset Location
To comply with Python packaging standards (PEP 517/621) and enable self-contained wheel installations, the primary runtime data assets are maintained directly within the Python package:

- **Canonical Pre-trained Ensemble Model:** [`pepgroove/data/trained_complex_ensemble.joblib`](../pepgroove/data/trained_complex_ensemble.joblib) (19 MB)
- **Canonical Training Dataset:** [`pepgroove/data/pdbbind_peptide_affinity_dataset.csv`](../pepgroove/data/pdbbind_peptide_affinity_dataset.csv) (2.0 MB)

In this directory (`data/`), the corresponding files are symbolic links pointing directly to the canonical files in `pepgroove/data/`. This eliminates data duplication in git and prevents the model binary from being packaged twice in source distribution archives (`sdist`).

## Dataset Provenance & Terms
For detailed provenance information regarding the 1,451 curated co-crystal structures, public wwPDB coordinate sources, experimental affinity literature citations, and third-party database acknowledgments (PDBbind, PepBDB, PPB-Affinity), see [`DATA_PROVENANCE_AND_LICENSE.md`](../DATA_PROVENANCE_AND_LICENSE.md).

## Dataset Regeneration
To regenerate the 96-dimensional physical descriptor matrix from scratch using public RCSB PDB coordinate downloads:

```bash
python data/generate_expanded_dataset.py
```
This script reads the curated entry list, fetches required co-crystal structures from RCSB PDB, calculates all 96 feature parameters in silico, and outputs the result directly to `pepgroove/data/pdbbind_peptide_affinity_dataset.csv`.
