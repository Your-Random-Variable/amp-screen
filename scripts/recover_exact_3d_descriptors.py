#!/usr/bin/env python3
"""
Recovers real crystallographic 3D interface descriptors from data/pdb_cache/ for all
training complexes whose cached wwPDB files contain an interacting heteromeric
receptor (>=35 aa) + peptide (3-45 aa) chain pair with >=5 contacts within 5.0 A.

Updates pepgroove/data/pdbbind_peptide_affinity_dataset.csv and
pepgroove/data/training_set_source_manifest.csv so every recoverable complex
carries exact 3D descriptors and accurate feature_derivation provenance.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import gemmi
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from pepgroove.amp_analyzer import (
    analyze_cocomplex_contacts,
    calculate_boman_index,
    calculate_hydrophobic_moment,
    calculate_isoelectric_point,
    calculate_net_charge,
    clean_sequence,
)
from pepgroove.ml_scorer import (
    FEATURE_NAMES,
    extract_complex_features,
    extract_structural_fingerprint,
)
from pepgroove.physics_engine import calculate_haddock_physics_score
from pepgroove.utils import AA_3TO1

EXT_AA = dict(AA_3TO1)
EXT_AA.update({"PTR": "Y", "SEP": "S", "TPO": "T", "MSE": "M", "KCX": "K", "CSO": "C"})

DATA_CSV = REPO_ROOT / "pepgroove" / "data" / "pdbbind_peptide_affinity_dataset.csv"
MANIFEST_CSV = REPO_ROOT / "pepgroove" / "data" / "training_set_source_manifest.csv"
PDB_DIR = REPO_ROOT / "data" / "pdb_cache"
EXACT_LABEL = "Exact 3D Coordinates (wwPDB Crystallographic)"


def _process_row(task):
    idx, pid_raw, exp_seq_raw = task
    pid = str(pid_raw).strip()[:4].upper()
    p = next((PDB_DIR / f"{pid}.{ext}" for ext in ("pdb", "cif") if (PDB_DIR / f"{pid}.{ext}").exists()), None)
    if p is None:
        return idx, None
    try:
        st = gemmi.read_structure(str(p))
        if len(st) == 0 or len(st[0]) < 2:
            return idx, None
        cseqs, cpts = {}, {}
        for c in st[0]:
            s = "".join(EXT_AA.get(res.name.upper(), "") for res in c if res.name.upper() in EXT_AA)
            if len(s) >= 3:
                pts = np.array(
                    [[a.pos.x, a.pos.y, a.pos.z] for res in c if res.name.upper() in EXT_AA for a in res if a.element.name != "H"],
                    dtype=np.float32,
                )
                if len(pts) > 0:
                    cseqs[c.name] = s
                    cpts[c.name] = pts
        exp_seq = clean_sequence(str(exp_seq_raw)).upper()
        pep_cands = [(cn, s) for cn, s in cseqs.items() if 3 <= len(s) <= 45]
        rec_cands = [(cn, s) for cn, s in cseqs.items() if len(s) >= 35]
        chosen = None
        for pc, ps in sorted(
            pep_cands,
            key=lambda x: (-(exp_seq in x[1] or x[1] in exp_seq), abs(len(x[1]) - len(exp_seq))),
        ):
            for rc, rs in sorted(rec_cands, key=lambda x: -len(x[1])):
                if rc == pc:
                    continue
                d2 = ((cpts[rc][:, None, :] - cpts[pc][None, :, :]) ** 2).sum(axis=-1)
                if int((d2 < 25.0).sum()) >= 5:
                    chosen = (rc, pc, ps, rs)
                    break
            if chosen:
                break
        if chosen is None:
            return idx, None

        rc, pc, ps, rs = chosen
        pep_clean = clean_sequence(str(exp_seq_raw)) or clean_sequence(ps)
        fp = extract_structural_fingerprint(p, receptor_chain=rc, peptide_chain=pc)
        phys = calculate_haddock_physics_score(p, receptor_chain=rc, peptide_chain=pc)
        contacts = analyze_cocomplex_contacts(p, receptor_chain=rc, peptide_chain=pc)
        meta = {
            "sequence": pep_clean,
            "length": len(pep_clean),
            "salt_bridges": contacts["salt_bridges"],
            "hbonds": contacts["hbonds"],
            "hydrophobic_contacts": contacts["hydrophobic_contacts"],
            "clashes": contacts["clashes"],
            "net_charge_z": calculate_net_charge(pep_clean),
            "hydrophobic_moment_muH": calculate_hydrophobic_moment(pep_clean),
            "boman_index": calculate_boman_index(pep_clean),
            "isoelectric_point": calculate_isoelectric_point(pep_clean),
        }
        vec = extract_complex_features(fp=fp, physics=phys, hit_meta=meta, seq=pep_clean)
        return idx, (rc, pc, clean_sequence(rs), vec)
    except Exception:
        return idx, None


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(DATA_CSV)
    man = pd.read_csv(MANIFEST_CSV)
    if len(df) != len(man):
        raise ValueError(f"Length mismatch: {len(df)} vs {len(man)}")

    # Ensure provenance sync from manifest
    df["feature_derivation"] = man["feature_derivation"]
    non_exact = df[df["feature_derivation"] != EXACT_LABEL]
    tasks = [(int(idx), row["pdb_id"], row["peptide_sequence"]) for idx, row in non_exact.iterrows()]
    print(f"Scanning {len(tasks)} non-exact rows against {PDB_DIR}...", flush=True)

    recovered = 0
    with ProcessPoolExecutor(max_workers=16) as pool:
        for idx, res in pool.map(_process_row, tasks, chunksize=16):
            if res is None:
                continue
            rc, pc, rseq, vec = res
            for fname, val in zip(FEATURE_NAMES, vec):
                df.at[idx, fname] = float(val)
            df.at[idx, "_receptor_chain"] = rc
            df.at[idx, "_peptide_chain"] = pc
            if "receptor_sequence" in df.columns and rseq:
                df.at[idx, "receptor_sequence"] = rseq
            df.at[idx, "feature_derivation"] = EXACT_LABEL
            man.at[idx, "feature_derivation"] = EXACT_LABEL
            recovered += 1

    df.to_csv(DATA_CSV, index=False)
    man.to_csv(MANIFEST_CSV, index=False)
    n_exact = int((df["feature_derivation"] == EXACT_LABEL).sum())
    print(f"Done in {time.perf_counter() - t0:.1f}s: recovered {recovered} complexes -> {n_exact}/{len(df)} exact 3D rows.")
    print(pd.crosstab(man["structure_class"], man["feature_derivation"]))


if __name__ == "__main__":
    main()
