#!/usr/bin/env python3
"""
N=52 External Docking & End-to-End Affinity Benchmark (Blockers 3 & 4).

Evaluates AMP-Screen across all 52 non-overlapping external co-crystal complexes in two modes:
  1. De Novo Conformer Docking (1D sequence -> PeptideBuilder -> dock -> CAPRI + ML score)
  2. Bound Backbone Redocking (crystal peptide -> dock -> CAPRI + ML score)

Reports:
  - CAPRI pose recovery (L-RMSD_bb, I-RMSD, F_nat, Acceptable/Medium/High/Incorrect counts)
  - End-to-end Cohort 1-4 affinity metrics (Pearson r, Spearman rho, MAE, RMSE, ROC-AUC)
"""

import json
import tempfile
from pathlib import Path
import gemmi
import numpy as np
import pandas as pd

from pepgroove.benchmark import evaluate_docked_complex
from pepgroove.docking_engine import dock_single_peptide_geometric
from pepgroove.ml_scorer import MLPeptideScorer
from pepgroove.structure_builder import (
    build_biophysical_peptide,
    predict_secondary_structure_propensity,
)
from scripts.reviewer_verification_suite import eval_classification, eval_regression

EXT_DIR = Path("benchmarks/external_test_set")
OUT_CSV = Path("benchmarks/n52_docking_and_scoring_results.csv")
OUT_JSON = Path("benchmarks/n52_docking_and_scoring_report.json")


def _extract_chain_pdb(src_pdb: Path, chain_id: str, out_pdb: Path) -> np.ndarray:
    """Writes a single chain from src_pdb to out_pdb and returns heavy-atom centroid."""
    st = gemmi.read_structure(str(src_pdb))
    new_st = gemmi.Structure()
    new_st.cell = st.cell
    model = gemmi.Model("1")
    coords = []
    for chain in st[0]:
        if chain.name == chain_id:
            new_chain = gemmi.Chain(chain_id)
            for res in chain:
                if res.is_water():
                    continue
                new_chain.add_residue(res)
                for at in res:
                    if at.element.name != "H":
                        coords.append([at.pos.x, at.pos.y, at.pos.z])
            model.add_chain(new_chain)
            break
    new_st.add_model(model)
    new_st.write_pdb(str(out_pdb))
    return np.mean(coords, axis=0) if coords else np.zeros(3)


def _capri_summary(df_res: pd.DataFrame, prefix: str) -> dict:
    tiers = df_res[f"{prefix}_capri"].value_counts().to_dict()
    n = len(df_res)
    acc_plus = sum(tiers.get(t, 0) for t in ("High (***)", "Medium (**)", "Acceptable (*)"))
    med_plus = sum(tiers.get(t, 0) for t in ("High (***)", "Medium (**)"))
    dq_col = f"{prefix}_dockq"
    return {
        "n": n,
        "median_l_rmsd_bb": round(float(df_res[f"{prefix}_l_rmsd_bb"].median()), 2),
        "mean_l_rmsd_bb": round(float(df_res[f"{prefix}_l_rmsd_bb"].mean()), 2),
        "median_i_rmsd": round(float(df_res[f"{prefix}_i_rmsd"].median()), 2),
        "mean_i_rmsd": round(float(df_res[f"{prefix}_i_rmsd"].mean()), 2),
        "median_f_nat_pct": round(float(df_res[f"{prefix}_f_nat"].median() * 100.0), 1),
        "mean_f_nat_pct": round(float(df_res[f"{prefix}_f_nat"].mean() * 100.0), 1),
        "median_dockq": round(float(df_res[dq_col].median()), 3) if dq_col in df_res else None,
        "dockq_ge_023_count": int((df_res[dq_col] >= 0.23).sum()) if dq_col in df_res else None,
        "dockq_ge_023_pct": round(float(100.0 * (df_res[dq_col] >= 0.23).mean()), 1) if dq_col in df_res else None,
        "i_rmsd_lt_4_count": int((df_res[f"{prefix}_i_rmsd"] <= 4.0).sum()),
        "acceptable_or_better": int(acc_plus),
        "acceptable_or_better_pct": round(100.0 * acc_plus / n, 1),
        "medium_or_better": int(med_plus),
        "tiers": tiers,
    }


def main():
    df_ext = pd.read_csv(EXT_DIR / "external_benchmark_results.csv")
    df_aud = pd.read_csv(EXT_DIR / "external_receptor_homology_audit.csv")
    scorer = MLPeptideScorer()

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, row in df_ext.iterrows():
            pid = str(row["pdb_id"]).upper()
            seq = str(row["sequence"])
            ref_pdb = EXT_DIR / f"{pid.lower()}.pdb"

            rec_pdb = tmp_dir / f"{pid}_rec.pdb"
            bound_pep_pdb = tmp_dir / f"{pid}_pep_bound.pdb"
            denovo_pep_pdb = tmp_dir / f"{pid}_pep_denovo.pdb"

            _extract_chain_pdb(ref_pdb, "A", rec_pdb)
            pep_center = _extract_chain_pdb(ref_pdb, "B", bound_pep_pdb)
            pocket_spec = {
                "center_x": float(pep_center[0]),
                "center_y": float(pep_center[1]),
                "center_z": float(pep_center[2]),
            }

            conf = predict_secondary_structure_propensity(seq)
            build_biophysical_peptide(seq, denovo_pep_pdb, conformation=conf)

            # Mode A: De novo sequence-built conformer docking
            res_dn = dock_single_peptide_geometric(
                pep_id=f"{pid}_denovo",
                peptide_pdb=denovo_pep_pdb,
                receptor_pdb=rec_pdb,
                pocket_spec=pocket_spec,
                out_dir=tmp_dir / f"dock_dn_{pid}",
                receptor_chain="A",
            )
            capri_dn = evaluate_docked_complex(
                docked_pdb=Path(res_dn["complex_pdb"]),
                reference_pdb=ref_pdb,
                docked_rec_chain="A",
                docked_pep_chain="B",
                ref_rec_chain="A",
                ref_pep_chain="B",
            )
            score_dn = scorer.score_complex(
                complex_pdb=Path(res_dn["complex_pdb"]),
                hit_meta={"sequence": seq},
            )

            # Crystal pose live scoring with active v1.15 model
            score_crys = scorer.score_complex(
                complex_pdb=ref_pdb,
                hit_meta={"sequence": seq},
            )

            # Mode B: Bound crystal backbone redocking
            res_bd = dock_single_peptide_geometric(
                pep_id=f"{pid}_bound",
                peptide_pdb=bound_pep_pdb,
                receptor_pdb=rec_pdb,
                pocket_spec=pocket_spec,
                out_dir=tmp_dir / f"dock_bd_{pid}",
                receptor_chain="A",
            )
            capri_bd = evaluate_docked_complex(
                docked_pdb=Path(res_bd["complex_pdb"]),
                reference_pdb=ref_pdb,
                docked_rec_chain="A",
                docked_pep_chain="B",
                ref_rec_chain="A",
                ref_pep_chain="B",
            )
            score_bd = scorer.score_complex(
                complex_pdb=Path(res_bd["complex_pdb"]),
                hit_meta={"sequence": seq},
            )

            rows.append({
                "pdb_id": pid,
                "sequence": seq,
                "length": len(seq),
                "prior_conf": conf,
                "exp_delta_g": float(row["exp_delta_g"]),
                "crystal_ml_delta_g": float(score_crys["ml_delta_g"]),
                "crystal_binder_prob": float(score_crys.get("binder_probability", 0.5)),
                "denovo_l_rmsd_bb": float(capri_dn["l_rmsd_backbone"]),
                "denovo_i_rmsd": float(capri_dn["i_rmsd"]),
                "denovo_f_nat": float(capri_dn["f_nat"]),
                "denovo_dockq": float(capri_dn["dockq"]),
                "denovo_capri": str(capri_dn["capri_quality"]),
                "denovo_ml_delta_g": float(score_dn["ml_delta_g"]),
                "denovo_binder_prob": float(score_dn.get("binder_probability", 0.5)),
                "bound_l_rmsd_bb": float(capri_bd["l_rmsd_backbone"]),
                "bound_i_rmsd": float(capri_bd["i_rmsd"]),
                "bound_f_nat": float(capri_bd["f_nat"]),
                "bound_dockq": float(capri_bd["dockq"]),
                "bound_capri": str(capri_bd["capri_quality"]),
                "bound_ml_delta_g": float(score_bd["ml_delta_g"]),
            })
            if (idx + 1) % 10 == 0 or idx == len(df_ext) - 1:
                print(f"Processed {idx + 1}/{len(df_ext)} complexes...")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_CSV, index=False)

    c1 = np.ones(len(df_ext), dtype=bool)
    c2 = df_ext["is_signaling_cohort"].values
    c3 = df_ext["is_sequence_disjoint_cohort"].values
    c4 = c3 & df_aud["is_homolog_disjoint_lt35"].values
    cohorts = [("Cohort 1 (N=52)", c1), ("Cohort 2 (N=49)", c2), ("Cohort 3 (N=46)", c3), ("Cohort 4 (N=22)", c4)]

    y = df_out["exp_delta_g"].values
    report = {
        "capri_denovo": _capri_summary(df_out, "denovo"),
        "capri_bound": _capri_summary(df_out, "bound"),
        "scoring": {},
    }

    print("\n=== N=52 CAPRI POSE RECOVERY ===")
    print("De Novo (1D Sequence -> PeptideBuilder -> Dock):", report["capri_denovo"])
    print("Bound Backbone Redocking:", report["capri_bound"])

    print("\n=== END-TO-END AFFINITY SCORING ACROSS COHORTS 1-4 ===")
    for mode, col in [("crystal", "crystal_ml_delta_g"), ("denovo_docked", "denovo_ml_delta_g"), ("bound_redocked", "bound_ml_delta_g")]:
        report["scoring"][mode] = {}
        p = df_out[col].values
        print(f"\n[{mode}]")
        for cname, m in cohorts:
            reg = eval_regression(y[m], p[m])
            c100 = eval_classification(y[m], p[m], -9.54)
            report["scoring"][mode][cname] = {"regression": reg, "lt_100nm": c100}
            print(
                f"  {cname}: r={reg['r']:.3f} (p={reg['p_r']:.2e}), rho={reg['rho']:.3f}, "
                f"MAE={reg['mae']:.2f}, RMSE={reg['rmse']:.2f}, AUC={c100['roc_auc']:.3f}, "
                f"EF10={c100['ef_10']:.2f}x, EF20={c100['ef_20']:.2f}x"
            )

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
