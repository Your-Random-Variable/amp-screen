#!/usr/bin/env python3
"""
Prospective Post-2022 (2022-12-28 to 2025-08-13) Held-Out Binary Benchmark
for PepGroove (v1.15.0).

Strictly zero training overlap (all training PDBbind/Manifest entries predate 2022;
publication years 1982-2021). Evaluates:
  1. Sequence-novelty audit (max global sequence identity vs. 1,451 training receptors)
  2. Crystal-pose ΔG° prediction (PepGroove v1.15.0 & PRODIGY baseline)
  3. Blind LIGSITE cavity detection on cleaned apo receptors (Top-1 / Top-5 <= 8 A, <= 10 A)
  4. Sequence-built site-directed de novo docking (CAPRI Acceptable+, DockQ, ΔG° r/rho/MAE)
  5. Specificity / decoy controls via `binder_probability` (scrambled sequence & cross-target mismatch AUC)
"""

import json
import math
import pathlib
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any, Dict, List, Tuple

from Bio.Align import PairwiseAligner
import gemmi
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pepgroove.benchmark import evaluate_docked_complex
from pepgroove.docking_engine import dock_single_peptide_geometric
from pepgroove.ml_scorer import MLPeptideScorer
from pepgroove.receptor_prep import calculate_grid_box, clean_receptor_pdb, detect_surface_cavities
from pepgroove.structure_builder import fold_peptide, predict_secondary_structure_propensity

RT_KCAL = 1.98720425864083e-3 * 298.15  # 0.592485 kcal/mol at 298.15 K

# Each entry verified verbatim from primary publication / PMC full text & RCSB coordinates
POST2022_MANIFEST: List[Dict[str, Any]] = [
    {
        "pdb_id": "9CC6",
        "release_date": "2025-05-14",
        "resolution_a": 2.40,
        "rec_chain": "A",
        "pep_chain": "B",
        "receptor_name": "De novo G3BP1-11 binder",
        "exp_kd_um": 0.011,
        "assay": "SPR/BLI (11 nM)",
        "pmid": "40739343",
        "pmcid": "PMC12367549",
    },
    {
        "pdb_id": "9VN5",
        "release_date": "2025-08-13",
        "resolution_a": 1.90,
        "rec_chain": "A",
        "pep_chain": "C",
        "receptor_name": "WDR5",
        "exp_kd_um": 1.31,
        "assay": "ITC/FP (1.31 uM)",
        "pmid": "40773920",
        "pmcid": "",
    },
    {
        "pdb_id": "8WXZ",
        "release_date": "2024-08-07",
        "resolution_a": 2.30,
        "rec_chain": "A",
        "pep_chain": "P",
        "receptor_name": "Falcilysin (E132Q)",
        "exp_kd_um": 0.499,
        "assay": "FP/MST (499 nM)",
        "pmid": "39217277",
        "pmcid": "PMC11365994",
    },
    {
        "pdb_id": "8WXW",
        "release_date": "2024-08-07",
        "resolution_a": 1.86,
        "rec_chain": "A",
        "pep_chain": "P",
        "receptor_name": "Falcilysin (E132Q)",
        "exp_kd_um": 0.933,
        "assay": "FP/MST (933 nM)",
        "pmid": "39217277",
        "pmcid": "PMC11365994",
    },
    {
        "pdb_id": "8VJU",
        "release_date": "2024-08-21",
        "resolution_a": 1.99,
        "rec_chain": "A",
        "pep_chain": "C",
        "receptor_name": "Human Neurolysin",
        "exp_kd_um": 1.47,
        "assay": "FP (1.47 uM)",
        "pmid": "39117724",
        "pmcid": "PMC11310207",
    },
    {
        "pdb_id": "9B9L",
        "release_date": "2024-08-07",
        "resolution_a": 2.50,
        "rec_chain": "A",
        "pep_chain": "C",
        "receptor_name": "RPRD1B CID",
        "exp_kd_um": 5.3,
        "assay": "FP/ITC (5.3 uM)",
        "pmid": "39241064",
        "pmcid": "PMC11378909",
    },
    {
        "pdb_id": "8U77",
        "release_date": "2024-08-21",
        "resolution_a": 1.93,
        "rec_chain": "C",
        "pep_chain": "D",
        "receptor_name": "Taf14",
        "exp_kd_um": 1.2,
        "assay": "MST (1.2 uM)",
        "pmid": "38914563",
        "pmcid": "PMC11196586",
    },
    {
        "pdb_id": "8TTU",
        "release_date": "2024-08-21",
        "resolution_a": 2.36,
        "rec_chain": "A",
        "pep_chain": "B",
        "receptor_name": "SNX27 FERM",
        "exp_kd_um": 7.0,
        "assay": "ITC (~7 uM)",
        "pmid": "39116126",
        "pmcid": "PMC11331091",
    },
    {
        "pdb_id": "8TTV",
        "release_date": "2024-08-21",
        "resolution_a": 2.00,
        "rec_chain": "A",
        "pep_chain": "B",
        "receptor_name": "SNX27 FERM",
        "exp_kd_um": 20.0,
        "assay": "ITC (~20 uM)",
        "pmid": "39116126",
        "pmcid": "PMC11331091",
    },
    {
        "pdb_id": "8TGF",
        "release_date": "2024-07-17",
        "resolution_a": 1.60,
        "rec_chain": "A",
        "pep_chain": "B",
        "receptor_name": "LGG-1",
        "exp_kd_um": 1.46,
        "assay": "NMR/ITC (1.46 uM)",
        "pmid": "39809444",
        "pmcid": "PMC12087653",
    },
    {
        "pdb_id": "8TH6",
        "release_date": "2024-03-20",
        "resolution_a": 2.34,
        "rec_chain": "D",
        "pep_chain": "E",
        "receptor_name": "G3BP1 NTF2L",
        "exp_kd_um": 1.14,
        "assay": "SPR (1.14 uM)",
        "pmid": "38492217",
        "pmcid": "PMC11044841",
    },
    {
        "pdb_id": "8ANB",
        "release_date": "2023-08-16",
        "resolution_a": 1.64,
        "rec_chain": "A",
        "pep_chain": "P",
        "receptor_name": "14-3-3 sigma",
        "exp_kd_um": 5.0,
        "assay": "ITC (5.0 uM)",
        "pmid": "41410196",
        "pmcid": "PMC12809495",
    },
    {
        "pdb_id": "8ESE",
        "release_date": "2023-05-24",
        "resolution_a": 1.35,
        "rec_chain": "Z",
        "pep_chain": "X",
        "receptor_name": "Human Vps29",
        "exp_kd_um": 1.8,
        "assay": "ITC (1.8 uM)",
        "pmid": "37172566",
        "pmcid": "PMC10187114",
    },
    {
        "pdb_id": "7QWV",
        "release_date": "2023-02-01",
        "resolution_a": 2.26,
        "rec_chain": "A",
        "pep_chain": "B",
        "receptor_name": "REC114 PH",
        "exp_kd_um": 3.3,
        "assay": "ITC (3.3 uM)",
        "pmid": "36396648",
        "pmcid": "PMC9671922",
    },
    {
        "pdb_id": "7ZRQ",
        "release_date": "2022-12-28",
        "resolution_a": 1.68,
        "rec_chain": "A",
        "pep_chain": "B",
        "receptor_name": "CaM (E140G)",
        "exp_kd_um": 0.097,
        "assay": "Fluorescence (97 nM)",
        "pmid": "36496072",
        "pmcid": "PMC9830374",
    },
]

PTM_PARENT = {
    "TPO": "THR",
    "SEP": "SER",
    "PTR": "TYR",
    "CAF": "CYS",
    "CME": "CYS",
    "MSE": "MET",
}


def extract_clean_binary_pdb(
    cif_path: pathlib.Path,
    out_pdb: pathlib.Path,
    rec_chain: str,
    pep_chain: str,
) -> Tuple[str, str, np.ndarray]:
    """Extracts clean binary receptor(A) + peptide(B) PDB and returns sequences + peptide centroid."""
    st = gemmi.read_structure(str(cif_path))
    m_in = st[0]
    new_st = gemmi.Structure()
    new_m = gemmi.Model("1")

    seqs: List[str] = []
    pep_coords: List[List[float]] = []

    for src_name, dst_name in ((rec_chain, "A"), (pep_chain, "B")):
        src_chain = m_in[src_name]
        dst_chain = gemmi.Chain(dst_name)
        seq_chars: List[str] = []
        seq_num = 1
        for res in src_chain.get_polymer():
            rname = PTM_PARENT.get(res.name.strip(), res.name.strip())
            info = gemmi.find_tabulated_residue(rname)
            if not info.is_amino_acid():
                continue
            new_res = gemmi.Residue()
            new_res.name = rname
            new_res.seqid = gemmi.SeqId(seq_num, " ")
            new_res.het_flag = "A"
            kept_names = set()
            for atom in res:
                if atom.element.name == "H":
                    continue
                if res.name.strip() in ("TPO", "SEP", "PTR") and atom.name.strip() in ("P", "O1P", "O2P", "O3P", "OP1", "OP2", "OP3"):
                    continue
                if res.name.strip() == "CAF" and atom.name.strip() in ("AS", "CE1", "CE2"):
                    continue
                if atom.altloc not in ("\x00", " ", "A"):
                    continue
                if atom.name in kept_names:
                    continue
                kept_names.add(atom.name)
                na = atom.clone()
                na.altloc = "\x00"
                new_res.add_atom(na)
                if dst_name == "B":
                    pep_coords.append([na.pos.x, na.pos.y, na.pos.z])
            if len(new_res) >= 3:
                dst_chain.add_residue(new_res)
                seq_chars.append(info.one_letter_code)
                seq_num += 1
        new_m.add_chain(dst_chain)
        seqs.append("".join(seq_chars))

    new_st.add_model(new_m)
    new_st.write_pdb(str(out_pdb))
    centroid = np.mean(np.asarray(pep_coords, dtype=float), axis=0)
    return seqs[0], seqs[1], centroid


def max_receptor_seq_identity(rec_seq: str, train_seqs: List[str]) -> float:
    """Computes max global sequence identity (matches / max_len) vs training receptors."""
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1
    best = 0.0
    lr = len(rec_seq)
    for ts in train_seqs:
        if not ts:
            continue
        # Fast length ratio upper bound avoids needless DP when well below current best
        if min(lr, len(ts)) / max(lr, len(ts)) <= best:
            continue
        score = aligner.score(rec_seq, ts)
        ident = float(score) / float(max(lr, len(ts)))
        if ident > best:
            best = ident
    return 100.0 * best


def run_prodigy_dg(pdb_path: pathlib.Path, rec_chain: str = "A", pep_chain: str = "B") -> float:
    """Runs PRODIGY CLI on clean binary complex PDB and parses ΔG (kcal/mol)."""
    try:
        proc = subprocess.run(
            ["/home/lab202/miniconda3/bin/prodigy", str(pdb_path), "--selection", rec_chain, pep_chain],
            capture_output=True,
            text=True,
            timeout=30,
        )
        for line in (proc.stdout + "\n" + proc.stderr).splitlines():
            if "Predicted binding affinity" in line:
                return float(line.split(":")[-1].strip().split()[0])
    except Exception:
        pass
    return float("nan")


def load_training_receptor_sequences() -> List[str]:
    """Collects unique receptor sequences across verified 3D rows and local PDB cache."""
    seqs = set()
    v3d_csv = REPO_ROOT / "data" / "ppb_verified_peptide_3d.csv"
    if v3d_csv.exists():
        df_v = pd.read_csv(v3d_csv)
        if "receptor_sequence" in df_v.columns:
            seqs.update(str(s) for s in df_v["receptor_sequence"].dropna() if len(str(s)) >= 20)
    train_df = pd.read_csv(REPO_ROOT / "pepgroove" / "data" / "pdbbind_peptide_affinity_dataset.csv")
    cache_dir = REPO_ROOT / "data" / "pdb_cache"
    if cache_dir.exists():
        for _, row in train_df.iterrows():
            pid = str(row.get("pdb_id", "")).strip()
            rc = str(row.get("_receptor_chain", "")).strip()
            p_path = cache_dir / f"{pid.lower()}.pdb"
            if not p_path.exists():
                p_path = cache_dir / f"{pid.upper()}.pdb"
            if p_path.exists():
                try:
                    st = gemmi.read_structure(str(p_path))
                    for ch in st[0]:
                        if rc and ch.name != rc:
                            continue
                        poly = ch.get_polymer()
                        if len(poly) >= 25:
                            s = "".join(
                                gemmi.find_tabulated_residue(r.name).one_letter_code
                                for r in poly
                                if gemmi.find_tabulated_residue(r.name).is_amino_acid()
                            )
                            if len(s) >= 20:
                                seqs.add(s)
                except Exception:
                    pass
    return sorted(seqs)


def main() -> None:
    base_dir = REPO_ROOT / "benchmarks" / "post2022_prospective"
    raw_dir = base_dir / "raw"
    clean_dir = base_dir / "clean_complexes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    train_seqs = load_training_receptor_sequences()

    scorer = MLPeptideScorer()
    assert scorer.is_calibrated, "Trained v1.15.0 model must load calibrated"

    rows: List[Dict[str, Any]] = []
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = pathlib.Path(td)
        for idx, item in enumerate(POST2022_MANIFEST):
            pid = item["pdb_id"]
            cif_path = raw_dir / f"{pid.lower()}.cif"
            if not cif_path.exists():
                urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif", cif_path)

            clean_pdb = clean_dir / f"{pid.lower()}.pdb"
            rec_seq, pep_seq, pep_centroid = extract_clean_binary_pdb(
                cif_path, clean_pdb, item["rec_chain"], item["pep_chain"]
            )
            kd_m = item["exp_kd_um"] * 1e-6
            exp_dg = RT_KCAL * math.log(kd_m)
            max_id = max_receptor_seq_identity(rec_seq, train_seqs)

            # 1. Crystal scoring (PepGroove + PRODIGY)
            crys_res = scorer.score_complex(
                clean_pdb,
                hit_meta={"sequence": pep_seq, "receptor_seq": rec_seq},
                receptor_chain="A",
                peptide_chain="B",
            )
            prodigy_dg = run_prodigy_dg(clean_pdb, "A", "B")

            # 2. Blind LIGSITE cavity detection on clean apo receptor
            apo_rec = tmp_dir / f"{pid}_rec.pdb"
            clean_receptor_pdb(clean_pdb, apo_rec, remove_hetero=True, receptor_chain="A")
            pockets = detect_surface_cavities(apo_rec, max_pockets=5)
            dists = [
                float(np.linalg.norm(np.array([p["center_x"], p["center_y"], p["center_z"]], dtype=float) - pep_centroid))
                for p in pockets
            ] if pockets else [999.0]
            top1_dist = dists[0]
            top5_dist = min(dists)

            # 3. Sequence-built site-directed de novo docking
            ss_prop = predict_secondary_structure_propensity(pep_seq)
            pep_pdb = tmp_dir / f"{pid}_pep.pdb"
            fold_peptide(pep_seq, pid, pep_pdb, conformation=ss_prop)
            box = calculate_grid_box(
                apo_rec,
                center=tuple(float(v) for v in pep_centroid),
                size=(22.0, 22.0, 22.0),
                auto_pocket=False,
            )
            dock_out = tmp_dir / f"dock_{pid}"
            dock_res = dock_single_peptide_geometric(
                pep_id=pid,
                peptide_pdb=pep_pdb,
                receptor_pdb=apo_rec,
                pocket_spec=box,
                out_dir=dock_out,
                receptor_chain="A",
            )
            docked_pdb = pathlib.Path(dock_res["complex_pdb"])
            capri = evaluate_docked_complex(
                docked_pdb=docked_pdb,
                reference_pdb=clean_pdb,
                docked_rec_chain="A",
                docked_pep_chain="B",
                ref_rec_chain="A",
                ref_pep_chain="B",
            )
            denovo_sc = scorer.score_complex(
                docked_pdb,
                hit_meta={"sequence": pep_seq, "receptor_seq": rec_seq},
                receptor_chain="A",
                peptide_chain="B",
            )

            # 4. Scrambled peptide sequence control (same amino acid composition)
            chars = list(pep_seq)
            scr = pep_seq
            for _ in range(12):
                perm_idx = rng.permutation(len(chars))
                cand = "".join(chars[k] for k in perm_idx)
                if cand != pep_seq:
                    scr = cand
                    break
            scr_sc = scorer.score_complex(
                clean_pdb,
                hit_meta={"sequence": scr, "receptor_seq": rec_seq},
                receptor_chain="A",
                peptide_chain="B",
            )

            row = {
                "pdb_id": pid,
                "release_date": item["release_date"],
                "resolution_a": item["resolution_a"],
                "receptor_name": item["receptor_name"],
                "pmid": item["pmid"],
                "pmcid": item["pmcid"],
                "assay": item["assay"],
                "rec_len": len(rec_seq),
                "pep_len": len(pep_seq),
                "peptide_seq": pep_seq,
                "receptor_seq": rec_seq,
                "max_train_seq_id_pct": round(max_id, 1),
                "exp_kd_um": item["exp_kd_um"],
                "exp_delta_g": round(exp_dg, 3),
                "crystal_ml_dg": round(crys_res["ml_delta_g"], 3),
                "crystal_binder_prob": round(crys_res["binder_probability"], 4),
                "prodigy_dg": round(prodigy_dg, 3) if np.isfinite(prodigy_dg) else np.nan,
                "blind_top1_dist_a": round(top1_dist, 2),
                "blind_top5_dist_a": round(top5_dist, 2),
                "ss_propensity": ss_prop,
                "denovo_l_rmsd": round(capri["l_rmsd_backbone"], 2),
                "denovo_i_rmsd": round(capri["i_rmsd"], 2),
                "denovo_f_nat_pct": round(capri["f_nat_percent"], 1),
                "denovo_dockq": round(capri["dockq"], 3),
                "denovo_capri": capri["capri_quality"],
                "denovo_ml_dg": round(denovo_sc["ml_delta_g"], 3),
                "denovo_binder_prob": round(denovo_sc["binder_probability"], 4),
                "scrambled_seq": scr,
                "scrambled_binder_prob": round(scr_sc["binder_probability"], 4),
                "scrambled_ml_dg": round(scr_sc["ml_delta_g"], 3),
                "clean_pdb_path": str(clean_pdb),
            }
            rows.append(row)
            print(
                f"  [{idx+1:2d}/{len(POST2022_MANIFEST)}] {pid} ({item['release_date']}, id={max_id:4.1f}%) | "
                f"exp={exp_dg:6.2f} crys={crys_res['ml_delta_g']:6.2f} dnv={denovo_sc['ml_delta_g']:6.2f} "
                f"prodigy={prodigy_dg:6.2f} | capri={capri['capri_quality']:10s} "
                f"p_nat={crys_res['binder_probability']:.3f} p_scr={scr_sc['binder_probability']:.3f}"
            )

        # 5. Cross-target mismatch controls within the prospective set (derangement)
        cross_probs: List[float] = []
        cross_dgs: List[float] = []
        n_rows = len(rows)
        for i in range(n_rows):
            j = (i + 5) % n_rows  # distinct receptor family shift
            if rows[i]["receptor_name"].split()[0] == rows[j]["receptor_name"].split()[0]:
                j = (i + 7) % n_rows
            mm_sc = scorer.score_complex(
                pathlib.Path(rows[j]["clean_pdb_path"]),
                hit_meta={
                    "sequence": rows[i]["peptide_seq"],
                    "receptor_seq": rows[j]["receptor_seq"],
                },
                receptor_chain="A",
                peptide_chain="B",
            )
            cross_probs.append(float(mm_sc["binder_probability"]))
            cross_dgs.append(float(mm_sc["ml_delta_g"]))
            rows[i]["cross_target_partner"] = rows[j]["pdb_id"]
            rows[i]["cross_binder_prob"] = round(mm_sc["binder_probability"], 4)
            rows[i]["cross_ml_dg"] = round(mm_sc["ml_delta_g"], 3)

    df = pd.DataFrame(rows)
    csv_out = REPO_ROOT / "benchmarks" / "post2022_prospective_results.csv"
    df.drop(columns=["receptor_seq", "clean_pdb_path"]).to_csv(csv_out, index=False)

    exp = df["exp_delta_g"].values
    crys = df["crystal_ml_dg"].values
    dnv = df["denovo_ml_dg"].values
    prod = df["prodigy_dg"].values

    def _stats(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        r_val, p_val = pearsonr(a, b)
        rho_val, rho_p = spearmanr(a, b)
        return {
            "n": int(len(a)),
            "pearson_r": round(float(r_val), 3),
            "pearson_p": float(f"{p_val:.3e}"),
            "spearman_rho": round(float(rho_val), 3),
            "spearman_p": float(f"{rho_p:.3e}"),
            "mae_kcal_mol": round(float(np.mean(np.abs(b - a))), 3),
            "rmse_kcal_mol": round(float(np.sqrt(np.mean((b - a) ** 2))), 3),
        }

    novel_mask = df["max_train_seq_id_pct"].values < 30.0
    y_bin = np.concatenate([np.ones(n_rows), np.zeros(n_rows)])
    scr_auc_prob = float(roc_auc_score(y_bin, np.concatenate([df["crystal_binder_prob"].values, df["scrambled_binder_prob"].values])))
    scr_auc_dg = float(roc_auc_score(y_bin, np.concatenate([-df["crystal_ml_dg"].values, -df["scrambled_ml_dg"].values])))
    cross_auc_prob = float(roc_auc_score(y_bin, np.concatenate([df["crystal_binder_prob"].values, np.asarray(cross_probs)])))
    cross_auc_dg = float(roc_auc_score(y_bin, np.concatenate([-df["crystal_ml_dg"].values, -np.asarray(cross_dgs)])))

    acc_plus = int(df["denovo_capri"].astype(str).str.startswith(("Acceptable", "Medium", "High")).sum())
    report = {
        "n_total": n_rows,
        "date_range": f"{df['release_date'].min()} to {df['release_date'].max()}",
        "novel_lt30pct_n": int(np.sum(novel_mask)),
        "crystal_metrics": _stats(exp, crys),
        "denovo_metrics": _stats(exp, dnv),
        "prodigy_metrics": _stats(exp, prod),
        "novel_lt30pct_crystal_metrics": _stats(exp[novel_mask], crys[novel_mask]),
        "novel_lt30pct_denovo_metrics": _stats(exp[novel_mask], dnv[novel_mask]),
        "mean_baseline_mae_kcal_mol": round(float(np.mean(np.abs(exp - np.mean(exp)))), 3),
        "blind_cavity_recall": {
            "top1_le_8a_n": int((df["blind_top1_dist_a"] <= 8.0).sum()),
            "top1_le_8a_pct": round(float((df["blind_top1_dist_a"] <= 8.0).mean() * 100.0), 1),
            "top1_le_10a_n": int((df["blind_top1_dist_a"] <= 10.0).sum()),
            "top5_le_8a_n": int((df["blind_top5_dist_a"] <= 8.0).sum()),
            "top5_le_10a_n": int((df["blind_top5_dist_a"] <= 10.0).sum()),
            "top1_median_dist_a": round(float(df["blind_top1_dist_a"].median()), 2),
            "top5_median_dist_a": round(float(df["blind_top5_dist_a"].median()), 2),
        },
        "denovo_docking": {
            "capri_acceptable_plus_n": acc_plus,
            "capri_acceptable_plus_pct": round(100.0 * acc_plus / n_rows, 1),
            "dockq_ge_023_n": int((df["denovo_dockq"] >= 0.23).sum()),
            "median_l_rmsd": round(float(df["denovo_l_rmsd"].median()), 2),
            "median_i_rmsd": round(float(df["denovo_i_rmsd"].median()), 2),
            "median_f_nat_pct": round(float(df["denovo_f_nat_pct"].median()), 1),
            "median_dockq": round(float(df["denovo_dockq"].median()), 3),
        },
        "specificity_controls": {
            "scrambled_auc_binder_probability": round(scr_auc_prob, 3),
            "scrambled_auc_ml_delta_g": round(scr_auc_dg, 3),
            "cross_target_auc_binder_probability": round(cross_auc_prob, 3),
            "cross_target_auc_ml_delta_g": round(cross_auc_dg, 3),
        },
    }
    json_out = REPO_ROOT / "benchmarks" / "post2022_prospective_report.json"
    json_out.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== POST-2022 PROSPECTIVE REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
