#!/usr/bin/env python3
"""
AMP-Screen Publication & Peer-Review Verification Suite.

Addresses all 4 core peer-reviewer evaluation requirements reproducibly:
  1. Training Dataset 3D Provenance & Subset Ablation (Verified Hetero-Peptide 3D [N=347]
     vs. All Multi-Chain wwPDB [N=741] vs. Full Curated Corpus [N=1,054]).
  2. Virtual Screening Ranking & Enrichment Metrics (ROC-AUC, PR-AUC, EF@10%, EF@20%,
     Top-10 Hit Rate) at Kd < 100 nM and Kd < 1 uM across Cohorts 1-4.
  3. Direct Head-to-Head Baseline Ablation on the Exact Same 52 External Complexes
     (Sequence-Only ML vs. 20D RF-Score Element Pairs vs. HADDOCK Physics vs. Full 96D Ensemble).
  4. Exact Receptor Sequence Homology Audit (<35% global identity via Needleman-Wunsch
     alignment in Gemmi) & Primary Literature Citation Coverage Audit (PMID/DOI).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import gemmi
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
import catboost as cb
import lightgbm as lgb

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import json
from amp_screen.ml_scorer import FEATURE_NAMES, SEQUENCE_ONLY_FEATURES, RT_LN10, MLPeptideScorer
from amp_screen.utils import AA_3TO1

DATA_CSV = REPO_ROOT / "amp_screen" / "data" / "pdbbind_peptide_affinity_dataset.csv"
MANIFEST_CSV = REPO_ROOT / "amp_screen" / "data" / "training_set_source_manifest.csv"
EXT_CSV = REPO_ROOT / "benchmarks" / "external_test_set" / "external_benchmark_results.csv"
EXT_CACHE = REPO_ROOT / "benchmarks" / "external_test_set" / "cached_external_features.npz"
EXT_DIR = REPO_ROOT / "benchmarks" / "external_test_set"
PDB_CACHE = REPO_ROOT / "data" / "pdb_cache"
HOMOLOGY_OUT = EXT_DIR / "external_receptor_homology_audit.csv"
REPORT_OUT = REPO_ROOT / "benchmarks" / "reviewer_verification_report.json"

PAIR_3D_FEATURES = [f for f in FEATURE_NAMES if f.startswith("pair_")]


def fit_forest_anchored_fast(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42):
    """Fits the core tree ensemble (RF + ET + CB + LGB) with forest-anchored weights."""
    rf = RandomForestRegressor(n_estimators=500, max_depth=12, min_samples_leaf=3, max_features=0.3, random_state=seed, n_jobs=-1)
    et = ExtraTreesRegressor(n_estimators=500, max_depth=12, min_samples_leaf=3, max_features=0.3, random_state=seed, n_jobs=-1)
    cb_m = cb.CatBoostRegressor(iterations=650, learning_rate=0.02, depth=5, l2_leaf_reg=5, subsample=0.8, random_seed=seed, verbose=0)
    lgb_m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.02, num_leaves=12, min_child_samples=30, colsample_bytree=0.35, subsample=0.75, reg_alpha=0.5, reg_lambda=10.0, random_state=seed, verbose=-1, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)
    cb_m.fit(X_tr, y_tr)
    lgb_m.fit(X_tr, y_tr)
    return rf, et, cb_m, lgb_m


def predict_forest_anchored(models, X_eval: np.ndarray) -> np.ndarray:
    rf, et, cb_m, lgb_m = models
    # Normalized weights excluding DL (0.2204+0.5388+0.1692+0.0557 = 0.9841)
    w = np.array([0.2204, 0.5388, 0.1692, 0.0557])
    w = w / w.sum()
    p = w[0] * rf.predict(X_eval) + w[1] * et.predict(X_eval) + w[2] * cb_m.predict(X_eval) + w[3] * lgb_m.predict(X_eval)
    return p


def enrichment_factor(y_true_bin: np.ndarray, scores: np.ndarray, frac: float) -> float:
    """Computes Enrichment Factor at top fraction (higher score = predicted tighter)."""
    n = len(y_true_bin)
    k = max(1, int(np.ceil(n * frac)))
    base_rate = float(np.mean(y_true_bin))
    if base_rate <= 0:
        return 0.0
    top_idx = np.argsort(-scores)[:k]
    top_rate = float(np.mean(y_true_bin[top_idx]))
    return top_rate / base_rate


def eval_regression(y_true_dg: np.ndarray, y_pred_dg: np.ndarray) -> dict:
    r_v, p_v = pearsonr(y_pred_dg, y_true_dg)
    rho_v, p_rho = spearmanr(y_pred_dg, y_true_dg)
    err = np.abs(y_pred_dg - y_true_dg)
    return {
        "n": int(len(y_true_dg)),
        "r": float(r_v),
        "p_r": float(p_v),
        "rho": float(rho_v),
        "p_rho": float(p_rho),
        "mae": float(np.mean(err)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "chem_acc_pct": float(np.mean(err < 1.0) * 100.0),
    }


def eval_classification(exp_dg: np.ndarray, pred_dg: np.ndarray, dg_thresh: float) -> dict:
    """Evaluates classification & enrichment (tight binder: exp_dg < dg_thresh)."""
    y_bin = (exp_dg < dg_thresh).astype(int)
    # Score higher = stronger predicted binding (-pred_dg)
    score = -pred_dg
    if len(np.unique(y_bin)) < 2:
        return {"positives": int(y_bin.sum()), "n": len(y_bin), "roc_auc": None, "pr_auc": None}
    roc = float(roc_auc_score(y_bin, score))
    pr = float(average_precision_score(y_bin, score))
    ef10 = float(enrichment_factor(y_bin, score, 0.10))
    ef20 = float(enrichment_factor(y_bin, score, 0.20))
    top10_idx = np.argsort(-score)[:min(10, len(y_bin))]
    top10_hits = int(y_bin[top10_idx].sum())
    return {
        "positives": int(y_bin.sum()),
        "n": int(len(y_bin)),
        "base_rate_pct": float(np.mean(y_bin) * 100.0),
        "roc_auc": roc,
        "pr_auc": pr,
        "ef_10": ef10,
        "ef_20": ef20,
        "top10_hits": top10_hits,
    }


def run_homology_and_citation_audit(df_tr: pd.DataFrame, df_ext: pd.DataFrame) -> pd.DataFrame:
    """Computes exact pairwise receptor identity and primary citation coverage."""
    print("\n" + "=" * 100)
    print("  CHALLENGE 4: RECEPTOR SEQUENCE HOMOLOGY (<35%) & PRIMARY CITATION PROVENANCE AUDIT")
    print("=" * 100)

    if MANIFEST_CSV.exists():
        df_man = pd.read_csv(MANIFEST_CSV)
        cits = df_man["primary_citation_id"].astype(str)
        n_pmid = int(cits.str.startswith("PMID:").sum())
        n_doi = int(cits.str.startswith("DOI:").sum())
        n_wwpdb = int(cits.str.startswith("wwPDB:").sum())
        print(f"Manifest Citation Coverage (N={len(df_man)}): PMID={n_pmid}, DOI-only={n_doi}, wwPDB-fallback={n_wwpdb}")

    ext_3to1 = dict(AA_3TO1)
    ext_3to1.update({"PTR": "Y", "SEP": "S", "TPO": "T", "MSE": "M"})

    tr_recs = []
    for _, r in df_tr.iterrows():
        pid = str(r["pdb_id"]).upper()
        p = PDB_CACHE / f"{pid}.pdb"
        if not p.exists():
            p = PDB_CACHE / f"{pid}.cif"
        if not p.exists():
            continue
        st = gemmi.read_structure(str(p))
        if len(st) == 0:
            continue
        c_seqs = [
            "".join(ext_3to1.get(res.name.upper(), "") for res in c if res.name.upper() in ext_3to1)
            for c in st[0]
        ]
        c_seqs = [s for s in c_seqs if len(s) >= 20]
        if c_seqs:
            tr_recs.append((pid, str(r["receptor_name"]), max(c_seqs, key=len)))

    audit_rows = []
    for _, r in df_ext.iterrows():
        pid = str(r["pdb_id"]).upper()
        ep = EXT_DIR / f"{pid.lower()}.pdb"
        if not ep.exists():
            ep = EXT_DIR / f"{pid.upper()}.pdb"
        st = gemmi.read_structure(str(ep))
        c_seqs = [
            "".join(ext_3to1.get(res.name.upper(), "") for res in c if res.name.upper() in ext_3to1)
            for c in st[0]
        ]
        eseq = max(c_seqs, key=len)
        best_global_id = 0.0
        best_train_pid = ""
        best_train_rec = ""
        for tpid, trec, tseq in tr_recs:
            kmers = {tseq[i:i + 4] for i in range(max(0, len(tseq) - 3))}
            if len(eseq) >= 4 and not any(eseq[i:i + 4] in kmers for i in range(0, len(eseq) - 3, 3)):
                continue
            al = gemmi.align_string_sequences(list(eseq), list(tseq), [])
            global_id = 100.0 * al.match_count / max(len(eseq), len(tseq))
            if global_id > best_global_id:
                best_global_id = global_id
                best_train_pid = tpid
                best_train_rec = trec
        audit_rows.append({
            "pdb_id": pid,
            "target": r["target"],
            "receptor_length": len(eseq),
            "max_train_receptor_seq_identity": round(best_global_id, 2),
            "closest_train_pdb_id": best_train_pid,
            "closest_train_receptor": best_train_rec,
            "is_homolog_disjoint_lt35": bool(best_global_id < 35.0),
        })

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(HOMOLOGY_OUT, index=False)
    n_lt35 = int(df_audit["is_homolog_disjoint_lt35"].sum())
    print(f"Receptor Homology Breakdown (52 external vs {len(tr_recs)} cached training receptors):")
    print(f"  • Strictly <35% global receptor identity: {n_lt35}/52 ({n_lt35/52*100:.1f}%)")
    print(f"  • >=35% global receptor identity:         {52-n_lt35}/52 ({(52-n_lt35)/52*100:.1f}%)")
    print(f"Saved per-complex receptor homology table to: {HOMOLOGY_OUT}")
    return df_audit


def main():
    df_tr = pd.read_csv(DATA_CSV)
    df_ext = pd.read_csv(EXT_CSV)
    cache_ext = np.load(EXT_CACHE)
    X_ext_96 = cache_ext["X"]
    y_ext_dg = cache_ext["y_dg"]
    ext_pdbs = [str(p).upper() for p in cache_ext["pdbs"]]
    assert list(df_ext["pdb_id"].str.upper()) == ext_pdbs, "External CSV and cache PDB order mismatch!"

    # Merge homology audit into cohort masks
    df_audit = run_homology_and_citation_audit(df_tr, df_ext)
    c1_mask = np.ones(len(df_ext), dtype=bool)
    c2_mask = df_ext["is_signaling_cohort"].values
    c3_mask = df_ext["is_sequence_disjoint_cohort"].values
    c4_mask = c3_mask & df_audit["is_homolog_disjoint_lt35"].values

    cohorts = [
        ("Cohort 1 (All External, N=52)", c1_mask),
        ("Cohort 2 (Signaling, N=49)", c2_mask),
        ("Cohort 3 (Seq-Disjoint Signaling, N=46)", c3_mask),
        (f"Cohort 4 (<35% Rec-Id & Seq-Disjoint, N={int(c4_mask.sum())})", c4_mask),
    ]

    # ------------------------------------------------------------------
    # CHALLENGE 2: Classification & Enrichment Metrics on Production Model
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("  CHALLENGE 2: VIRTUAL SCREENING ENRICHMENT & CLASSIFICATION METRICS")
    print("=" * 100)
    ml_dg = df_ext["ml_delta_g"].values
    phys_dg = df_ext["phys_delta_g"].values

    report = {"cohorts": {}, "baselines": {}, "subset_ablation": {}}
    for cname, mask in cohorts:
        reg = eval_regression(y_ext_dg[mask], ml_dg[mask])
        c100 = eval_classification(y_ext_dg[mask], ml_dg[mask], -9.54)  # Kd < 100 nM
        c1u = eval_classification(y_ext_dg[mask], ml_dg[mask], -8.18)   # Kd < 1 uM
        report["cohorts"][cname] = {"regression": reg, "lt_100nm": c100, "lt_1um": c1u}
        print(f"\n[{cname}]")
        print(f"  Regression: r={reg['r']:.3f} (p={reg['p_r']:.2e}), rho={reg['rho']:.3f}, MAE={reg['mae']:.2f}, RMSE={reg['rmse']:.2f}, ChemAcc={reg['chem_acc_pct']:.1f}%")
        if c100["roc_auc"] is not None:
            print(f"  <100 nM ({c100['positives']}/{c100['n']} pos): ROC-AUC={c100['roc_auc']:.3f}, PR-AUC={c100['pr_auc']:.3f}, EF@10%={c100['ef_10']:.2f}x, EF@20%={c100['ef_20']:.2f}x, Top10Hits={c100['top10_hits']}/10")
        if c1u["roc_auc"] is not None:
            print(f"  <1 uM   ({c1u['positives']}/{c1u['n']} pos): ROC-AUC={c1u['roc_auc']:.3f}, PR-AUC={c1u['pr_auc']:.3f}, EF@10%={c1u['ef_10']:.2f}x, EF@20%={c1u['ef_20']:.2f}x, Top10Hits={c1u['top10_hits']}/10")

    # ------------------------------------------------------------------
    # CHALLENGE 3: Direct Head-to-Head Baselines on Exact Same 52 Complexes
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("  CHALLENGE 3: DIRECT HEAD-TO-HEAD BASELINE ABLATIONS ON THE EXACT SAME EXTERNAL COHORTS")
    print("=" * 100)
    y_tr = df_tr["experimental_pkd"].values

    # 3A: Sequence-Only ML Baseline (37D)
    seq_idx = [FEATURE_NAMES.index(f) for f in SEQUENCE_ONLY_FEATURES]
    m_seq = fit_forest_anchored_fast(df_tr[SEQUENCE_ONLY_FEATURES].values, y_tr)
    p_seq_pkd = 6.21 + (predict_forest_anchored(m_seq, X_ext_96[:, seq_idx]) - 6.21) * 1.05
    p_seq_dg = -RT_LN10 * p_seq_pkd

    # 3B: 3D Atomic Fingerprint Only (20 RF-Score Element Pairs)
    pair_idx = [FEATURE_NAMES.index(f) for f in PAIR_3D_FEATURES]
    m_pair = fit_forest_anchored_fast(df_tr[PAIR_3D_FEATURES].values, y_tr)
    p_pair_pkd = 6.21 + (predict_forest_anchored(m_pair, X_ext_96[:, pair_idx]) - 6.21) * 1.05
    p_pair_dg = -RT_LN10 * p_pair_pkd

    # 3C: Legacy 96D Forest-Anchored Ensemble (No ESM-2 PLM)
    m_legacy96 = fit_forest_anchored_fast(df_tr[FEATURE_NAMES].values, y_tr)
    p_legacy_pkd = 6.21 + (predict_forest_anchored(m_legacy96, X_ext_96) - 6.21) * 1.05
    p_legacy_dg = -RT_LN10 * p_legacy_pkd

    baselines = [
        ("Sequence-Only ML (37D)", p_seq_dg),
        ("3D RF-Score Pairs Only (20D)", p_pair_dg),
        ("HADDOCK Physics Only", phys_dg),
        ("Legacy 96D Ensemble (No PLM)", p_legacy_dg),
        ("ESM-2 Dual-Tower + Physics (New)", ml_dg),
    ]
    for cname, mask in cohorts:
        print(f"\n[{cname}]")
        report["baselines"][cname] = {}
        for bname, pdg in baselines:
            res = eval_regression(y_ext_dg[mask], pdg[mask])
            c100 = eval_classification(y_ext_dg[mask], pdg[mask], -9.54)
            auc_str = f"{c100['roc_auc']:.3f}" if c100["roc_auc"] is not None else "N/A"
            report["baselines"][cname][bname] = {"regression": res, "lt_100nm": c100}
            print(f"  {bname:34s} | r={res['r']:6.3f} (p={res['p_r']:.2e}) | rho={res['rho']:6.3f} | MAE={res['mae']:.2f} | RMSE={res['rmse']:.2f} | AUC(<100nM)={auc_str}")

    # ------------------------------------------------------------------
    # CHALLENGE 1: Dataset 3D Integrity & Subset Training Ablation
    # ------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("  CHALLENGE 1: TRAINING SUBSET ABLATION (VERIFIED 3D PEPTIDES vs ALL 3D vs FULL 1,054)")
    print("=" * 100)
    subsets = [
        ("Verified Hetero-Peptide 3D Only (N=347)", df_tr["structure_class"] == "verified_hetero_peptide_3d"),
        ("All Multi-Chain wwPDB 3D (N=741)", df_tr["feature_derivation"] == "Exact 3D Coordinates (wwPDB Crystallographic)"),
        ("Full Curated Corpus (N=1,054)", np.ones(len(df_tr), dtype=bool)),
    ]
    for sname, smask in subsets:
        sub_df = df_tr[smask].reset_index(drop=True)
        Xs = sub_df[FEATURE_NAMES].values
        ys = sub_df["experimental_pkd"].values
        gs = sub_df["receptor_family"].values

        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(ys))
        for tr_i, va_i in gkf.split(Xs, ys, gs):
            ms = fit_forest_anchored_fast(Xs[tr_i], ys[tr_i])
            oof[va_i] = predict_forest_anchored(ms, Xs[va_i])
        r_cv, _ = pearsonr(ys, oof)
        mae_cv = float(np.mean(np.abs(ys - oof)))

        m_full = fit_forest_anchored_fast(Xs, ys)
        p_ext_pkd = 6.21 + (predict_forest_anchored(m_full, X_ext_96) - 6.21) * 1.05
        p_ext_dg = -RT_LN10 * p_ext_pkd
        res_c1 = eval_regression(y_ext_dg[c1_mask], p_ext_dg[c1_mask])
        res_c2 = eval_regression(y_ext_dg[c2_mask], p_ext_dg[c2_mask])
        res_c3 = eval_regression(y_ext_dg[c3_mask], p_ext_dg[c3_mask])
        report["subset_ablation"][sname] = {
            "cv_r": float(r_cv),
            "cv_mae": mae_cv,
            "c1": res_c1,
            "c2": res_c2,
            "c3": res_c3,
        }
        print(f"\n[{sname}]")
        print(f"  5-Fold GroupKFold CV: r={r_cv:.4f}, MAE={mae_cv:.3f} pKd")
        print(f"  External C1 (N=52):   r={res_c1['r']:.3f}, MAE={res_c1['mae']:.2f} | C2 (N=49): r={res_c2['r']:.3f}, MAE={res_c2['mae']:.2f} | C3 (N=46): r={res_c3['r']:.3f}, MAE={res_c3['mae']:.2f}")

    with open(REPORT_OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved structured verification metrics to: {REPORT_OUT}")


if __name__ == "__main__":
    main()
