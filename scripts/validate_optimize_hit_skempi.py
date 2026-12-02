#!/usr/bin/env python3
"""
Experimental Mutational ddG Validation on SKEMPI 2.0 (PepGroove v1.14.0).

Tests PepGroove v1.14.0 (`mutate_peptide_residue` with 12-angle chi1 rotamer scan
+ calculate_haddock_physics_score + [-6, +6] kcal/mol clip) across N=55 single
peptide-chain mutations in 9 binary protein-peptide SKEMPI 2.0 complexes,
alongside trivial baselines (sidechain |Delta Volume|, |Delta BSA|), majority-class
sign baseline, and cluster-robust confidence intervals across the 9 complexes.
"""

import json
import re
import tempfile
import time
import urllib.request
from pathlib import Path
import gemmi
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from pepgroove.lead_optimizer import AA_3TO1, HADDOCK_TO_DG, mutate_peptide_residue, relax_complex_interface
from pepgroove.ml_scorer import MLPeptideScorer
from pepgroove.physics_engine import calculate_haddock_physics_score

SKEMPI_CSV = Path("/home/lab202/.gemini/antigravity/brain/1108ab5b-a8c0-47a3-8817-4210f3bed379/scratch/skempi_v2.csv")
PDB_CACHE = Path("/home/lab202/.gemini/antigravity/brain/1108ab5b-a8c0-47a3-8817-4210f3bed379/scratch/skempi_pdbs")
TRAIN_CSV = Path("pepgroove/data/pdbbind_peptide_affinity_dataset.csv")
OUT_JSON = Path("benchmarks/skempi_v140_validation.json")
OUT_CSV = Path("benchmarks/skempi_v140_results.csv")

BINARY_COMPLEXES = {
    "3EQS": ("A", "B"),
    "3EQY": ("A", "C"),
    "1F47": ("B", "A"),
    "5XCO": ("A", "B"),
    "1SMF": ("E", "I"),
    "1KNE": ("A", "P"),
    "4J2L": ("A", "C"),
    "3LNZ": ("A", "B"),
    "3RF3": ("A", "C"),
}

# Zamyatnin (1972) amino acid residue volumes (A^3)
AA_VOLUME = {
    "G": 60.1, "A": 88.6, "S": 89.0, "C": 108.5, "D": 111.1,
    "P": 112.7, "N": 114.1, "T": 116.1, "E": 138.4, "V": 140.0,
    "Q": 143.8, "H": 153.2, "M": 162.9, "I": 166.7, "L": 166.7,
    "K": 168.6, "R": 173.4, "F": 189.9, "Y": 193.6, "W": 227.8,
}

R_KCAL = 1.987204e-3


def parse_temp(t_str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)", str(t_str))
    return float(m.group(1)) if m else 298.0


def fetch_clean_binary_pdb(pdb_id: str, rec_ch: str, pep_ch: str) -> Path:
    PDB_CACHE.mkdir(parents=True, exist_ok=True)
    raw_path = PDB_CACHE / f"{pdb_id}.pdb"
    if not raw_path.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.pdb", raw_path)

    st = gemmi.read_structure(str(raw_path))
    model = st[0]
    new_st = gemmi.Structure()
    new_model = gemmi.Model("1")
    for ch_id in (rec_ch, pep_ch):
        ch = model.find_chain(ch_id)
        if ch is None:
            raise ValueError(f"Chain {ch_id} not found in {pdb_id}")
        new_ch = gemmi.Chain(ch_id)
        for res in ch.get_polymer():
            if res.name in AA_3TO1:
                new_ch.add_residue(res.clone())
        new_model.add_chain(new_ch)
    new_st.add_model(new_model)
    clean_path = PDB_CACHE / f"{pdb_id}_clean.pdb"
    new_st.write_minimal_pdb(str(clean_path))
    return clean_path


def find_residue_index(st: gemmi.Structure, chain_id: str, mut_pdb: str, mut_clean: str):
    ch = st[0].find_chain(chain_id)
    if ch is None:
        return None
    m_pdb = re.fullmatch(r"([A-Z])([A-Za-z0-9])(-?\d+)([A-Za-z]?)([A-Z])", mut_pdb.strip())
    m_cln = re.fullmatch(r"([A-Z])([A-Za-z0-9])(-?\d+)([A-Z])", mut_clean.strip())

    if m_pdb and m_pdb.group(2) == chain_id:
        wt_aa, res_num, icode, mut_aa = m_pdb.group(1), int(m_pdb.group(3)), (m_pdb.group(4) or " "), m_pdb.group(5)
        for idx, res in enumerate(ch):
            if res.seqid.num == res_num and (res.seqid.icode.strip() or " ") == icode:
                if AA_3TO1.get(res.name.upper(), "X") == wt_aa:
                    return idx, wt_aa, mut_aa, res.seqid.num

    if m_cln and m_cln.group(2) == chain_id:
        wt_aa, pos1, mut_aa = m_cln.group(1), int(m_cln.group(3)) - 1, m_cln.group(4)
        if 0 <= pos1 < len(ch) and AA_3TO1.get(ch[pos1].name.upper(), "X") == wt_aa:
            return pos1, wt_aa, mut_aa, ch[pos1].seqid.num
    return None


def main():
    t0 = time.perf_counter()
    train_pdbs = set(pd.read_csv(TRAIN_CSV)["pdb_id"].str[:4].str.upper())

    sk = pd.read_csv(SKEMPI_CSV, sep=";")
    sk["pdb4"] = sk["#Pdb"].str[:4].str.upper()
    sk["single"] = ~sk["Mutation(s)_cleaned"].astype(str).str.contains(",")

    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for pdb_id, (rec_ch, pep_ch) in sorted(BINARY_COMPLEXES.items()):
            sub = sk[
                (sk["pdb4"] == pdb_id)
                & sk["single"]
                & sk["Affinity_wt_parsed"].notna()
                & sk["Affinity_mut_parsed"].notna()
            ].copy()
            sub = sub[sub["Mutation(s)_cleaned"].str[1] == pep_ch]
            if sub.empty:
                continue

            clean_pdb = fetch_clean_binary_pdb(pdb_id, rec_ch, pep_ch)
            wt_st = gemmi.read_structure(str(clean_pdb))

            for i, (_, r) in enumerate(sub.iterrows()):
                parsed = find_residue_index(wt_st, pep_ch, str(r["Mutation(s)_PDB"]), str(r["Mutation(s)_cleaned"]))
                if parsed is None:
                    continue
                res_idx, wt_aa, mut_aa, _ = parsed
                T = parse_temp(r["Temperature"])
                ddg_exp = float(R_KCAL * T * np.log(float(r["Affinity_mut_parsed"]) / float(r["Affinity_wt_parsed"])))

                ca_at = wt_st[0].find_chain(pep_ch)[res_idx].find_atom("CA", "*")
                fpt = (ca_at.pos.x, ca_at.pos.y, ca_at.pos.z) if ca_at is not None else None

                # Paired local flexible receptor sidechain relaxation (r=6.0 A, subbox=10.5 A)
                wt_rel_pdb = tmp / f"{pdb_id}_{i}_wt_rel.pdb"
                relax_complex_interface(
                    clean_pdb,
                    wt_rel_pdb,
                    receptor_chain=rec_ch,
                    peptide_chain=pep_ch,
                    steps=30,
                    forcefield="UFF",
                    flexible_receptor_radius=6.0 if fpt is not None else 0.0,
                    focal_point=fpt,
                    subbox_radius=10.5,
                )
                wt_phys = calculate_haddock_physics_score(wt_rel_pdb, receptor_chain=rec_ch, peptide_chain=pep_ch)

                st_mut = wt_st.clone()
                mutate_peptide_residue(st_mut, pep_ch, res_idx, mut_aa)
                mut_unrel = tmp / f"{pdb_id}_{i}_unrel.pdb"
                st_mut.write_minimal_pdb(str(mut_unrel))
                mut_pdb = tmp / f"{pdb_id}_{i}.pdb"
                relax_complex_interface(
                    mut_unrel,
                    mut_pdb,
                    receptor_chain=rec_ch,
                    peptide_chain=pep_ch,
                    steps=30,
                    forcefield="UFF",
                    flexible_receptor_radius=6.0 if fpt is not None else 0.0,
                    focal_point=fpt,
                    subbox_radius=10.5,
                )

                mut_phys = calculate_haddock_physics_score(mut_pdb, receptor_chain=rec_ch, peptide_chain=pep_ch)
                d_had = float(mut_phys["haddock_score"] - wt_phys["haddock_score"])
                ddg_unclipped = float(HADDOCK_TO_DG * d_had)
                ddg_clipped = float(np.clip(ddg_unclipped, -6.0, 6.0))
                d_bsa = float(mut_phys["bsa"] - wt_phys["bsa"])
                d_vol = float(AA_VOLUME.get(mut_aa, 120.0) - AA_VOLUME.get(wt_aa, 120.0))

                rows.append({
                    "pdb_id": pdb_id,
                    "in_train_pdbs": bool(pdb_id in train_pdbs),
                    "mut_pdb": r["Mutation(s)_PDB"],
                    "mut_aa": mut_aa,
                    "ddg_exp": round(ddg_exp, 3),
                    "delta_haddock": round(d_had, 3),
                    "ddg_v140_clipped": round(ddg_clipped, 3),
                    "ddg_v140_unclipped": round(ddg_unclipped, 3),
                    "neg_delta_bsa_proxy": round(-0.025 * d_bsa, 3),
                    "abs_delta_vol_proxy": round(0.015 * abs(d_vol), 3),
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_CSV, index=False)

    def summarize(df_sub, n_boot=2000, seed=42):
        y = df_sub["ddg_exp"].values
        maj_acc = max(float(np.mean(y > 0)), float(np.mean(y <= 0)))
        out = {"n": int(len(df_sub)), "n_pdbs": int(df_sub["pdb_id"].nunique()), "majority_class_sign_baseline": round(maj_acc, 3)}
        rng = np.random.default_rng(seed)
        pdbs = df_sub["pdb_id"].unique()
        pdb_idx = {p: np.where(df_sub["pdb_id"].values == p)[0] for p in pdbs}

        for col in ("ddg_v140_clipped", "ddg_v140_unclipped", "neg_delta_bsa_proxy", "abs_delta_vol_proxy"):
            p = df_sub[col].values
            r_v, pr = pearsonr(y, p)
            rho_v, prho = spearmanr(y, p)
            mae_v = float(np.mean(np.abs(y - p)))
            sign_acc = float(np.mean((y > 0) == (p > 0)))
            c_rs, c_rhos = [], []
            if len(pdbs) >= 2:
                for _ in range(n_boot):
                    sp = rng.choice(pdbs, size=len(pdbs), replace=True)
                    idx = np.concatenate([pdb_idx[x] for x in sp])
                    if np.std(y[idx]) > 1e-8 and np.std(p[idx]) > 1e-8:
                        c_rs.append(pearsonr(y[idx], p[idx])[0])
                        c_rhos.append(spearmanr(y[idx], p[idx])[0])
            out[col] = {
                "r": round(float(r_v), 3),
                "p_r": float(f"{pr:.3e}"),
                "rho": round(float(rho_v), 3),
                "p_rho": float(f"{prho:.3e}"),
                "mae": round(mae_v, 3),
                "sign_acc": round(sign_acc, 3),
                "cluster_r_ci95": [round(float(np.percentile(c_rs, 2.5)), 3), round(float(np.percentile(c_rs, 97.5)), 3)] if c_rs else [None, None],
                "cluster_rho_ci95": [round(float(np.percentile(c_rhos, 2.5)), 3), round(float(np.percentile(c_rhos, 97.5)), 3)] if c_rhos else [None, None],
            }
        return out

    summary = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "all_n55": summarize(res_df),
        "ala_n46": summarize(res_df[res_df["mut_aa"] == "A"]),
        "zero_train_overlap_n14": summarize(res_df[~res_df["in_train_pdbs"]]),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
