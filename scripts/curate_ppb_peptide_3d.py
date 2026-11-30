#!/usr/bin/env python3
"""
Curates additional verified heteromeric protein-peptide 3D co-crystal complexes
from PPB-Affinity (raw.csv) with strict 0% PDB-ID overlap against external benchmarks.
Downloads PDB/mmCIF structures into data/pdb_cache/, verifies 3D receptor-peptide
interfaces with Gemmi, extracts 96D physical-chemistry features + ESM-2 receptor/peptide
sequences, and saves data/ppb_verified_peptide_3d.csv.
"""

import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import gemmi

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from amp_screen.ml_scorer import (
    FEATURE_NAMES,
    RT_LN10,
    extract_structural_fingerprint,
    extract_complex_features,
)
from amp_screen.physics_engine import calculate_haddock_physics_score
from amp_screen.amp_analyzer import (
    analyze_cocomplex_contacts,
    calculate_net_charge,
    calculate_hydrophobic_moment,
    calculate_boman_index,
    calculate_isoelectric_point,
    clean_sequence,
)
from amp_screen.utils import AA_3TO1

EXT_AA = dict(AA_3TO1)
EXT_AA.update({"PTR": "Y", "SEP": "S", "TPO": "T", "MSE": "M", "KCX": "K", "CSO": "C"})

PDB_CACHE = REPO_ROOT / "data" / "pdb_cache"
PPB_RAW = Path("/home/lab202/.gemini/antigravity/brain/1108ab5b-a8c0-47a3-8817-4210f3bed379/scratch/ppb_affinity_raw.csv")
TRAIN_CSV = REPO_ROOT / "amp_screen" / "data" / "pdbbind_peptide_affinity_dataset.csv"
EXT_CSV = REPO_ROOT / "benchmarks" / "external_test_set" / "external_benchmark_results.csv"
OUT_CSV = REPO_ROOT / "data" / "ppb_verified_peptide_3d.csv"


def _download_pdb(pdb_id: str) -> Path | None:
    PDB_CACHE.mkdir(parents=True, exist_ok=True)
    for ext in ("pdb", "cif"):
        p = PDB_CACHE / f"{pdb_id}.{ext}"
        if p.exists() and p.stat().st_size > 500:
            return p
    for ext, url in (
        ("pdb", f"https://files.rcsb.org/download/{pdb_id}.pdb"),
        ("cif", f"https://files.rcsb.org/download/{pdb_id}.cif"),
    ):
        dest = PDB_CACHE / f"{pdb_id}.{ext}"
        try:
            urllib.request.urlretrieve(url, str(dest))
            if dest.exists() and dest.stat().st_size > 500:
                return dest
        except Exception:
            if dest.exists():
                dest.unlink()
    return None


def _chain_seq(chain) -> str:
    return "".join(EXT_AA.get(r.name.upper(), "") for r in chain if r.name.upper() in EXT_AA)


def _has_interface_contacts(st, rec_chain: str, pep_chain: str, cutoff: float = 5.0) -> bool:
    rec_pts, pep_pts = [], []
    for c in st[0]:
        if c.name == rec_chain:
            for r in c:
                if r.name.upper() in EXT_AA:
                    for a in r:
                        if a.element.name != "H":
                            rec_pts.append([a.pos.x, a.pos.y, a.pos.z])
        elif c.name == pep_chain:
            for r in c:
                if r.name.upper() in EXT_AA:
                    for a in r:
                        if a.element.name != "H":
                            pep_pts.append([a.pos.x, a.pos.y, a.pos.z])
    if len(rec_pts) < 20 or len(pep_pts) < 10:
        return False
    R = np.asarray(rec_pts, dtype=np.float32)
    P = np.asarray(pep_pts, dtype=np.float32)
    d2 = ((R[:, None, :] - P[None, :, :]) ** 2).sum(axis=-1)
    return int((d2 < cutoff ** 2).sum()) >= 5


def _infer_receptor_family(name: str, subgroup: str) -> str:
    txt = f"{name} {subgroup}".lower()
    rules = [
        ("mhc", "MHC Class I/II"),
        ("histocompatibility", "MHC Class I/II"),
        ("hla", "MHC Class I/II"),
        ("tcr", "TCR-pMHC"),
        ("antibody", "Antibody-Antigen"),
        ("fab", "Antibody-Antigen"),
        ("immunoglobulin", "Antibody-Antigen"),
        ("sh3", "SH3 Domain"),
        ("sh2", "SH2 Domain"),
        ("pdz", "PDZ Domain"),
        ("bromodomain", "Bromodomain"),
        ("chromodomain", "Chromodomain"),
        ("14-3-3", "14-3-3 Domain"),
        ("mdm2", "MDM2/MDMX"),
        ("mdmx", "MDM2/MDMX"),
        ("mdm4", "MDM2/MDMX"),
        ("bcl", "Bcl-2 Family"),
        ("mcl-1", "Bcl-2 Family"),
        ("protease", "Protease"),
        ("trypsin", "Serine Protease"),
        ("thrombin", "Serine Protease"),
        ("caspase", "Caspase"),
        ("kinase", "Protein Kinase"),
        ("ubiquitin", "Ubiquitin/E3 Ligase"),
        ("keap1", "Keap1 Kelch"),
        ("wdr5", "WD40 Repeat"),
        ("wd40", "WD40 Repeat"),
        ("histone", "Epigenetic Reader"),
    ]
    for kw, fam in rules:
        if kw in txt:
            return fam
    words = [w for w in str(name).replace(",", " ").replace("-", " ").split() if len(w) > 2]
    return " ".join(words[:2]) if words else "Other Receptor"


def main():
    df_ppb = pd.read_csv(PPB_RAW, low_memory=False)
    df_tr = pd.read_csv(TRAIN_CSV)
    df_ex = pd.read_csv(EXT_CSV)
    used = set(df_tr["pdb_id"].str.upper()) | set(df_ex["pdb_id"].str.upper())

    wt = df_ppb[df_ppb["Mutations"].isna() & df_ppb["KD(M)"].notna()].copy()
    wt["pdb_up"] = wt["PDB"].astype(str).str.upper().str.strip()
    wt = wt[~wt["pdb_up"].isin(used)].drop_duplicates("pdb_up")

    def min_len(s):
        if pd.isna(s):
            return 9999
        return min((len(p.strip()) for p in str(s).split(",") if p.strip()), default=9999)

    def max_len(s):
        if pd.isna(s):
            return 0
        return max((len(p.strip()) for p in str(s).split(",") if p.strip()), default=0)

    wt["lmin"] = wt["Ligand Sequences"].apply(min_len)
    wt["rmax"] = wt["Receptor Sequences"].apply(max_len)
    wt["rmin"] = wt["Receptor Sequences"].apply(min_len)
    wt["lmax"] = wt["Ligand Sequences"].apply(max_len)

    cands = wt[
        ((wt["lmin"] >= 4) & (wt["lmin"] <= 30) & (wt["rmax"] >= 40))
        | ((wt["rmin"] >= 4) & (wt["rmin"] <= 30) & (wt["lmax"] >= 40))
    ].copy()
    cands = cands[(cands["KD(M)"] >= 1e-13) & (cands["KD(M)"] <= 1e-1)].reset_index(drop=True)
    print(f"Found {len(cands)} candidate complexes to download & featurize...")

    pdb_paths = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = {pool.submit(_download_pdb, pid): pid for pid in cands["pdb_up"]}
        for fut in as_completed(futs):
            pid = futs[fut]
            res = fut.result()
            if res is not None:
                pdb_paths[pid] = res
    print(f"Downloaded/cached {len(pdb_paths)}/{len(cands)} PDB/mmCIF structures.")

    rows = []
    for idx, row in cands.iterrows():
        pid = row["pdb_up"]
        p = pdb_paths.get(pid)
        if p is None:
            continue
        try:
            st = gemmi.read_structure(str(p))
            if len(st) == 0:
                continue
            chain_seqs = {c.name: _chain_seq(c) for c in st[0]}
            pep_cands = [(cn, s) for cn, s in chain_seqs.items() if 4 <= len(s) <= 30]
            rec_cands = [(cn, s) for cn, s in chain_seqs.items() if len(s) >= 40]
            if not pep_cands or not rec_cands:
                continue

            # Pick interacting receptor-peptide pair
            chosen = None
            for rc, rs in sorted(rec_cands, key=lambda x: -len(x[1])):
                for pc, ps in sorted(pep_cands, key=lambda x: -len(x[1])):
                    if ps != rs and _has_interface_contacts(st, rc, pc):
                        chosen = (rc, rs, pc, ps)
                        break
                if chosen:
                    break
            if not chosen:
                continue
            rec_c, rec_seq, pep_c, pep_seq = chosen

            # Skip if modified residues left sequence < 4 valid AAs
            pep_clean = clean_sequence(pep_seq)
            if len(pep_clean) < 4:
                continue

            fp = extract_structural_fingerprint(p, receptor_chain=rec_c, peptide_chain=pep_c)
            physics = calculate_haddock_physics_score(p, receptor_chain=rec_c, peptide_chain=pep_c)
            contacts = analyze_cocomplex_contacts(p, receptor_chain=rec_c, peptide_chain=pep_c)
            hit_meta = {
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
            feat_vec = extract_complex_features(fp=fp, physics=physics, hit_meta=hit_meta, seq=pep_clean)

            kd_m = float(row["KD(M)"])
            pkd = float(-np.log10(kd_m))
            dg = float(-RT_LN10 * pkd)

            pmid = row["Affinity PubMed ID"] if pd.notna(row["Affinity PubMed ID"]) else row["PDB PubMed ID"]
            if pd.notna(pmid):
                try:
                    cit = f"PMID:{int(float(str(pmid).strip()))}"
                except Exception:
                    cit = f"wwPDB:{pid}"
            else:
                cit = f"wwPDB:{pid}"

            rec_name = str(row["Receptor Name"]) if pd.notna(row["Receptor Name"]) else "Unknown Receptor"
            subgroup = str(row["Subgroup"]) if pd.notna(row["Subgroup"]) else ""
            rec_fam = _infer_receptor_family(rec_name, subgroup)

            entry = {
                "pdb_id": pid,
                "receptor_name": rec_name,
                "receptor_family": rec_fam,
                "peptide_sequence": pep_clean,
                "peptide_length": len(pep_clean),
                "resolution_angstrom": float(row["Resolution(Å)"]) if pd.notna(row["Resolution(Å)"]) else 2.5,
                "assay_type": str(row["Affinity Method"]) if pd.notna(row["Affinity Method"]) else "Experimental",
                "experimental_kd_umolar": kd_m * 1e6,
                "experimental_pkd": round(pkd, 4),
                "experimental_delta_g_kcal": round(dg, 4),
            }
            for fname, fval in zip(FEATURE_NAMES, feat_vec):
                entry[fname] = fval
            entry["_receptor_chain"] = rec_c
            entry["_peptide_chain"] = pep_c
            entry["receptor_sequence"] = clean_sequence(rec_seq)
            entry["structure_class"] = "verified_hetero_peptide_3d"
            entry["feature_derivation"] = "Exact 3D Coordinates (wwPDB Crystallographic)"
            entry["source_database"] = f"PPB-Affinity ({row['Source Data Set']})"
            entry["primary_citation_id"] = cit
            rows.append(entry)
        except Exception:
            continue

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"✔ Saved {len(out_df)} verified hetero-peptide 3D complexes to {OUT_CSV}")


if __name__ == "__main__":
    main()
