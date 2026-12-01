#!/usr/bin/env python3
"""
Experimental Mutational ddG Validation on SKEMPI 2.0 Protein-Peptide Complexes.

Evaluates AMP-Screen's `lead_optimizer` mutational engine (`mutate_peptide_residue`,
`relax_complex_interface`, `calculate_haddock_physics_score`, and `MLPeptideScorer`)
on 9 binary protein-peptide complexes (all single peptide-chain mutations in SKEMPI 2.0),
reporting both unrelaxed and OpenBabel MMFF94-relaxed predictions alongside strict
zero-training-PDB-overlap subsets (3EQS, 1KNE).
"""

import concurrent.futures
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

from amp_screen.lead_optimizer import (
    AA_3TO1,
    HADDOCK_TO_DG,
    mutate_peptide_residue,
    relax_complex_interface,
)
from amp_screen.ml_scorer import MLPeptideScorer
from amp_screen.physics_engine import calculate_haddock_physics_score

SKEMPI_CSV = Path("/home/lab202/.gemini/antigravity/brain/1108ab5b-a8c0-47a3-8817-4210f3bed379/scratch/skempi_v2.csv")
PDB_CACHE = Path("/home/lab202/.gemini/antigravity/brain/1108ab5b-a8c0-47a3-8817-4210f3bed379/scratch/skempi_pdbs")
TRAIN_CSV = Path("amp_screen/data/pdbbind_peptide_affinity_dataset.csv")
OUT_JSON = Path("benchmarks/skempi_optimize_hit_validation.json")
OUT_CSV = Path("benchmarks/skempi_optimize_hit_results.csv")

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
        wt_aa = m_pdb.group(1)
        res_num = int(m_pdb.group(3))
        icode = m_pdb.group(4) or " "
        mut_aa = m_pdb.group(5)
        for idx, res in enumerate(ch):
            res_icode = res.seqid.icode.strip() or " "
            if res.seqid.num == res_num and res_icode == icode:
                if AA_3TO1.get(res.name.upper(), "X") == wt_aa:
                    return idx, wt_aa, mut_aa, res.seqid.num

    if m_cln and m_cln.group(2) == chain_id:
        wt_aa = m_cln.group(1)
        pos1 = int(m_cln.group(3)) - 1
        mut_aa = m_cln.group(4)
        if 0 <= pos1 < len(ch) and AA_3TO1.get(ch[pos1].name.upper(), "X") == wt_aa:
            return pos1, wt_aa, mut_aa, ch[pos1].seqid.num
    return None


def _relax_job(args):
    in_pdb, out_pdb, rec_ch, pep_ch, steps = args
    relax_complex_interface(Path(in_pdb), Path(out_pdb), receptor_chain=rec_ch, peptide_chain=pep_ch, steps=steps)
    ph = calculate_haddock_physics_score(Path(out_pdb), receptor_chain=rec_ch, peptide_chain=pep_ch)
    return out_pdb, ph


def main():
    t_start = time.perf_counter()
    df_tr = pd.read_csv(TRAIN_CSV)
    train_pdbs = set(df_tr["pdb_id"].str[:4].str.upper())

    sk = pd.read_csv(SKEMPI_CSV, sep=";")
    sk["pdb4"] = sk["#Pdb"].str[:4].str.upper()
    sk["single"] = ~sk["Mutation(s)_cleaned"].astype(str).str.contains(",")

    scorer = MLPeptideScorer()

    rows = []
    relax_tasks = []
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
            wt_seq = "".join(AA_3TO1.get(r.name.upper(), "X") for r in wt_st[0][pep_ch])

            wt_phys = calculate_haddock_physics_score(clean_pdb, receptor_chain=rec_ch, peptide_chain=pep_ch)
            wt_ml = scorer.score_complex(
                clean_pdb, hit_meta={"sequence": wt_seq}, receptor_chain=rec_ch, peptide_chain=pep_ch
            )
            wt_dg_ml = float(wt_ml["ml_delta_g"])

            print(
                f"[{pdb_id}] in_train={pdb_id in train_pdbs}, pep_len={len(wt_seq)}, muts={len(sub)}, WT_HADDOCK={wt_phys['haddock_score']:.2f}, WT_ML={wt_dg_ml:.2f}",
                flush=True,
            )

            wt_rel_path = None
            if not (pdb_id in train_pdbs):
                wt_rel_path = tmp / f"{pdb_id}_wt_rel.pdb"
                relax_tasks.append((str(clean_pdb), str(wt_rel_path), rec_ch, pep_ch, 30))

            for i, (_, r) in enumerate(sub.iterrows()):
                parsed = find_residue_index(wt_st, pep_ch, str(r["Mutation(s)_PDB"]), str(r["Mutation(s)_cleaned"]))
                if parsed is None:
                    print(f"  SKIP {r['Mutation(s)_PDB']} / {r['Mutation(s)_cleaned']}", flush=True)
                    continue
                res_idx, wt_aa, mut_aa, _ = parsed
                T = parse_temp(r["Temperature"])
                ddg_exp = float(R_KCAL * T * np.log(float(r["Affinity_mut_parsed"]) / float(r["Affinity_wt_parsed"])))

                st_mut = wt_st.clone()
                try:
                    mutate_peptide_residue(st_mut, pep_ch, res_idx, mut_aa)
                except Exception as e:
                    print(f"  MUT ERR {pdb_id} {r['Mutation(s)_PDB']}: {e}", flush=True)
                    continue

                mut_seq = "".join(AA_3TO1.get(res.name.upper(), "X") for res in st_mut[0][pep_ch])
                unrel = tmp / f"{pdb_id}_{i}_unrel.pdb"
                st_mut.write_minimal_pdb(str(unrel))

                mut_phys = calculate_haddock_physics_score(unrel, receptor_chain=rec_ch, peptide_chain=pep_ch)
                mut_ml = scorer.score_complex(
                    unrel, hit_meta={"sequence": mut_seq}, receptor_chain=rec_ch, peptide_chain=pep_ch
                )

                d_had = float(mut_phys["haddock_score"] - wt_phys["haddock_score"])
                row_idx = len(rows)
                row_data = {
                    "pdb_id": pdb_id,
                    "in_train_pdbs": bool(pdb_id in train_pdbs),
                    "mut_pdb": r["Mutation(s)_PDB"],
                    "mut_cleaned": r["Mutation(s)_cleaned"],
                    "ddg_exp": round(ddg_exp, 3),
                    "delta_haddock_unrel": round(d_had, 3),
                    "ddg_phys_015_unrel": round(float(HADDOCK_TO_DG * d_had), 3),
                    "ddg_phys_cal_unrel": round(float(0.0362 * d_had), 3),
                    "ddg_ml_unrel": round(float(mut_ml["ml_delta_g"] - wt_dg_ml), 3),
                    "rel_pdb_path": None,
                }
                if not (pdb_id in train_pdbs):
                    rel = tmp / f"{pdb_id}_{i}_rel.pdb"
                    row_data["rel_pdb_path"] = str(rel)
                    row_data["mut_seq"] = mut_seq
                    row_data["rec_ch"] = rec_ch
                    row_data["pep_ch"] = pep_ch
                    relax_tasks.append((str(unrel), str(rel), rec_ch, pep_ch, 30))
                rows.append(row_data)

        # Run parallel LeadOptimizer MMFF94 interface relaxation on all zero-overlap complexes (3EQS + 1KNE)
        if relax_tasks:
            print(f"\nRunning parallel MMFF94 interface relaxation (steps=30) on {len(relax_tasks)} structures (zero-train-overlap 3EQS + 1KNE)...", flush=True)
            rel_phys_map = {}
            with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
                for out_p, ph in ex.map(_relax_job, relax_tasks):
                    rel_phys_map[out_p] = ph

            wt_rel_phys = {
                pid: rel_phys_map[str(tmp / f"{pid}_wt_rel.pdb")]
                for pid in ("3EQS", "1KNE")
                if str(tmp / f"{pid}_wt_rel.pdb") in rel_phys_map
            }
            for row in rows:
                rp = row.get("rel_pdb_path")
                if rp and rp in rel_phys_map and row["pdb_id"] in wt_rel_phys:
                    d_had_rel = float(rel_phys_map[rp]["haddock_score"] - wt_rel_phys[row["pdb_id"]]["haddock_score"])
                    row["delta_haddock_rel"] = round(d_had_rel, 3)
                    row["ddg_phys_015_rel"] = round(float(HADDOCK_TO_DG * d_had_rel), 3)
                    row["ddg_phys_cal_rel"] = round(float(0.0362 * d_had_rel), 3)

    for row in rows:
        row.pop("rel_pdb_path", None)
        row.pop("mut_seq", None)
        row.pop("rec_ch", None)
        row.pop("pep_ch", None)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_CSV, index=False)

    def summarize(df_sub, cols):
        if len(df_sub) < 3:
            return {"n": int(len(df_sub))}
        y = df_sub["ddg_exp"].values
        out = {"n": int(len(df_sub)), "n_pdbs": int(df_sub["pdb_id"].nunique())}
        for col in cols:
            if col not in df_sub.columns:
                continue
            sub = df_sub[df_sub[col].notna()]
            if len(sub) < 3:
                continue
            yy = sub["ddg_exp"].values
            p = sub[col].values
            r_val, pr = pearsonr(yy, p) if np.std(p) > 1e-8 else (0.0, 1.0)
            rho_val, prho = spearmanr(yy, p) if np.std(p) > 1e-8 else (0.0, 1.0)
            out[col] = {
                "n": int(len(sub)),
                "r": round(float(r_val), 3),
                "p_r": float(f"{pr:.3e}"),
                "rho": round(float(rho_val), 3),
                "p_rho": float(f"{prho:.3e}"),
                "mae": round(float(np.mean(np.abs(yy - p))), 3),
                "sign_acc": round(float(np.mean((yy > 0) == (p > 0))), 3),
            }
        return out

    cols_all = ["ddg_phys_015_unrel", "ddg_phys_cal_unrel", "ddg_ml_unrel"]
    cols_rel = cols_all + ["ddg_phys_015_rel", "ddg_phys_cal_rel"]

    summary = {
        "runtime_s": round(time.perf_counter() - t_start, 2),
        "all_binary_peptide_muts": summarize(res_df, cols_all),
        "zero_train_pdb_overlap": summarize(res_df[~res_df["in_train_pdbs"]], cols_rel),
        "per_pdb": {
            pid: summarize(grp, cols_rel if not grp["in_train_pdbs"].iloc[0] else cols_all)
            for pid, grp in res_df.groupby("pdb_id")
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print("\n=== SKEMPI 2.0 OPTIMIZE-HIT VALIDATION SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
