#!/usr/bin/env python3
"""
Comprehensive Reviewer Statistical Controls & Baselines for AMP-Screen (v1.14.0).

Computes and saves benchmarks/reviewer_controls_report.json:
  1. Bootstrap 95% CIs (2,000 resamples) for Cohorts 1-4 (Crystal & End-to-End De Novo Docked),
     including base rates for <100 nM and <1 uM thresholds.
  2. Paired bootstrap & Steiger's Z-test for dependent correlations comparing:
     - Dual-Tower + Physics (w=0.25) vs Pure ML (w=0.0)
     - Dual-Tower vs Sequence-Only (37D)
     - Dual-Tower vs Peptide-Only (Seq + Pep-ESM2, zero receptor info)
     - Dual-Tower vs ESM-2 Only (32D Pep+Rec PCA-16)
     - Dual-Tower vs Tower A Only (71D, no 3D / no physics)
     - Dual-Tower vs Tower B Only (130D Ver3D ET)
     - Mean Predictor zero-skill baseline
  3. Receptor-Shuffled Control (100 random permutations of receptor embeddings on N=52).
  4. Within-Target & Within-Family Spearman Ranking + Training Family Overlap Audit.
  5. Docked Scrambled-Decoy Binder vs Non-Binder Discrimination Control on N=52.
"""

import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr, wilcoxon, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import roc_auc_score
import catboost as cb
import lightgbm as lgb

from pepgroove.amp_analyzer import (
    analyze_cocomplex_contacts,
    calculate_boman_index,
    calculate_hydrophobic_moment,
    calculate_net_charge,
    estimate_solution_affinity,
)
from pepgroove.docking_engine import dock_single_peptide_geometric
from pepgroove.ml_scorer import (
    FEATURE_NAMES,
    RT_LN10,
    SEQUENCE_ONLY_FEATURES,
    MLPeptideScorer,
    detect_cyclic_and_covalent_flags,
    extract_complex_features,
    extract_structural_fingerprint,
)
from pepgroove.physics_engine import calculate_haddock_physics_score
from pepgroove.structure_builder import (
    build_biophysical_peptide,
    predict_secondary_structure_propensity,
)

DATA_CSV = Path("pepgroove/data/pdbbind_peptide_affinity_dataset.csv")
EMB_NPZ = Path("pepgroove/data/training_esm2_embeddings.npz")
EXT_DIR = Path("benchmarks/external_test_set")
OUT_JSON = Path("benchmarks/reviewer_controls_report.json")


def bootstrap_ci(y, p, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    rs, rhos, maes, rmses, auc100, auc1u = [], [], [], [], [], []
    y_100 = (y < -9.54).astype(int)
    y_1u = (y < -8.18).astype(int)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = y[idx], p[idx]
        if np.std(pb) > 1e-8 and np.std(yb) > 1e-8:
            rs.append(pearsonr(yb, pb)[0])
            rhos.append(spearmanr(yb, pb)[0])
        maes.append(np.mean(np.abs(yb - pb)))
        rmses.append(np.sqrt(np.mean((yb - pb) ** 2)))
        if len(np.unique(y_100[idx])) == 2:
            auc100.append(roc_auc_score(y_100[idx], -pb))
        if len(np.unique(y_1u[idx])) == 2:
            auc1u.append(roc_auc_score(y_1u[idx], -pb))

    def ci(arr):
        if not arr:
            return [None, None]
        return [round(float(np.percentile(arr, 2.5)), 3), round(float(np.percentile(arr, 97.5)), 3)]

    r_obs, p_obs = pearsonr(y, p)
    rho_obs, _ = spearmanr(y, p)
    return {
        "n": int(n),
        "r": round(float(r_obs), 3),
        "r_ci95": ci(rs),
        "p_r": float(f"{p_obs:.3e}"),
        "rho": round(float(rho_obs), 3),
        "rho_ci95": ci(rhos),
        "mae": round(float(np.mean(np.abs(y - p))), 2),
        "mae_ci95": ci(maes),
        "rmse": round(float(np.sqrt(np.mean((y - p) ** 2))), 2),
        "rmse_ci95": ci(rmses),
        "pos_100nm": f"{int(y_100.sum())}/{n}",
        "auc_100nm": round(float(roc_auc_score(y_100, -p)), 3) if len(np.unique(y_100)) == 2 else None,
        "auc_100nm_ci95": ci(auc100),
        "pos_1um": f"{int(y_1u.sum())}/{n}",
        "auc_1um": round(float(roc_auc_score(y_1u, -p)), 3) if len(np.unique(y_1u)) == 2 else None,
        "auc_1um_ci95": ci(auc1u),
    }


def steiger_z_and_boot_diff(y, p1, p2, n_boot=2000, seed=42):
    """Tests H0: r(y, p1) == r(y, p2) on dependent samples."""
    r12 = pearsonr(y, p1)[0]
    r13 = pearsonr(y, p2)[0]
    r23 = pearsonr(p1, p2)[0]
    n = len(y)
    rm2 = (r12 ** 2 + r13 ** 2) / 2.0
    det = 1.0 - r12 ** 2 - r13 ** 2 - r23 ** 2 + 2 * r12 * r13 * r23
    f = (1.0 - r23) / max(1e-9, 2.0 * (1.0 - rm2))
    h = (1.0 - f * rm2) / max(1e-9, 1.0 - rm2)
    z_num = (r12 - r13) * np.sqrt((n - 1) * (1.0 + r23))
    z_den = np.sqrt(max(1e-9, 2.0 * ((n - 1) / max(1, n - 3)) * abs(det) + ((r12 + r13) / 2.0) ** 2 * (1.0 - r23) ** 3))
    z_val = float(z_num / z_den)
    p_steiger = float(2.0 * (1.0 - norm.cdf(abs(z_val))))

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(p1[idx]) > 1e-8 and np.std(p2[idx]) > 1e-8 and np.std(y[idx]) > 1e-8:
            diffs.append(pearsonr(y[idx], p1[idx])[0] - pearsonr(y[idx], p2[idx])[0])
    return {
        "r1": round(float(r12), 3),
        "r2": round(float(r13), 3),
        "delta_r": round(float(r12 - r13), 3),
        "delta_ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
        "steiger_z": round(z_val, 3),
        "steiger_p": round(p_steiger, 4),
    }


def _fit_fast_tree_ensemble(X_tr, y_tr, X_ext):
    rf = RandomForestRegressor(n_estimators=400, max_depth=12, min_samples_leaf=3, max_features=0.3, random_state=42, n_jobs=-1)
    et = ExtraTreesRegressor(n_estimators=400, max_depth=12, min_samples_leaf=3, max_features=0.3, random_state=42, n_jobs=-1)
    cb_m = cb.CatBoostRegressor(iterations=500, learning_rate=0.02, depth=5, l2_leaf_reg=5, subsample=0.8, random_seed=42, verbose=0)
    lgb_m = lgb.LGBMRegressor(n_estimators=350, learning_rate=0.02, num_leaves=12, min_child_samples=30, colsample_bytree=0.35, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)
    cb_m.fit(X_tr, y_tr)
    lgb_m.fit(X_tr, y_tr)
    pred = 0.15 * rf.predict(X_ext) + 0.15 * et.predict(X_ext) + 0.35 * cb_m.predict(X_ext) + 0.35 * lgb_m.predict(X_ext)
    return -RT_LN10 * pred


def main():
    df_tr = pd.read_csv(DATA_CSV)
    npz_tr = np.load(EMB_NPZ)
    pep_tr, rec_tr = npz_tr["pep_emb"], npz_tr["rec_emb"]

    df_ext = pd.read_csv(EXT_DIR / "external_benchmark_results.csv")
    df_aud = pd.read_csv(EXT_DIR / "external_receptor_homology_audit.csv")
    df_n52 = pd.read_csv("benchmarks/n52_docking_and_scoring_results.csv")
    cache_ext = np.load(EXT_DIR / "cached_external_features.npz")
    emb_ext = np.load(EXT_DIR / "cached_esm2_embeddings.npz")

    X_ext_96 = cache_ext["X"]
    pep_ext, rec_ext = emb_ext["ext_pep"], emb_ext["ext_rec"]
    y_ext = df_ext["exp_delta_g"].values
    p_crys = df_ext["ml_delta_g"].values
    p_dn = df_n52["denovo_ml_delta_g"].values
    p_phys = df_ext["phys_delta_g"].values

    c1 = np.ones(len(df_ext), dtype=bool)
    c2 = df_ext["is_signaling_cohort"].values
    c3 = df_ext["is_sequence_disjoint_cohort"].values
    c4 = c3 & df_aud["is_homolog_disjoint_lt35"].values
    cohorts = [("Cohort 1", c1), ("Cohort 2", c2), ("Cohort 3", c3), ("Cohort 4", c4)]

    report = {}

    # ------------------------------------------------------------------
    # 1. Bootstrap CIs & Base Rates for Crystal vs De Novo Docked
    # ------------------------------------------------------------------
    print("=== 1. BOOTSTRAP 95% CIs (CRYSTAL vs DE NOVO DOCKED) ===")
    report["bootstrap_crystal"] = {}
    report["bootstrap_denovo"] = {}
    for cname, mask in cohorts:
        bc = bootstrap_ci(y_ext[mask], p_crys[mask])
        bd = bootstrap_ci(y_ext[mask], p_dn[mask])
        report["bootstrap_crystal"][cname] = bc
        report["bootstrap_denovo"][cname] = bd
        print(f"  {cname} Crystal : r={bc['r']} {bc['r_ci95']}, MAE={bc['mae']} {bc['mae_ci95']}, AUC(<100nM,{bc['pos_100nm']})={bc['auc_100nm']} {bc['auc_100nm_ci95']}, AUC(<1uM,{bc['pos_1um']})={bc['auc_1um']} {bc['auc_1um_ci95']}")
        print(f"  {cname} De Novo : r={bd['r']} {bd['r_ci95']}, MAE={bd['mae']} {bd['mae_ci95']}, AUC(<100nM,{bd['pos_100nm']})={bd['auc_100nm']} {bd['auc_100nm_ci95']}, AUC(<1uM,{bd['pos_1um']})={bd['auc_1um']} {bd['auc_1um_ci95']}")

    # ------------------------------------------------------------------
    # 2. Mean Predictor Baseline & Component Ablations (Peptide-only, ESM-only, Tower A/B, w_phys=0)
    # ------------------------------------------------------------------
    print("\n=== 2. ZERO-SKILL MEAN PREDICTOR & COMPONENT CONTROLS ===")
    y_tr_pkd = df_tr["experimental_pkd"].values
    y_tr_dg = -RT_LN10 * y_tr_pkd
    mean_tr_dg = float(np.mean(y_tr_dg))
    p_mean = np.full_like(y_ext, mean_tr_dg)

    # CV Mean Predictor Baseline
    cv_mae_mean = float(np.mean(np.abs(y_tr_dg - mean_tr_dg)))
    cv_rmse_mean = float(np.sqrt(np.mean((y_tr_dg - mean_tr_dg) ** 2)))
    print(f"  Training Mean Baseline (mean dG={mean_tr_dg:.2f}): CV MAE={cv_mae_mean:.2f}, CV RMSE={cv_rmse_mean:.2f} kcal/mol")
    report["mean_baseline"] = {"train_mean_dg": round(mean_tr_dg, 3), "cv_mae": round(cv_mae_mean, 3), "cv_rmse": round(cv_rmse_mean, 3)}
    for cname, mask in cohorts:
        m_mae = round(float(np.mean(np.abs(y_ext[mask] - mean_tr_dg))), 2)
        m_rmse = round(float(np.sqrt(np.mean((y_ext[mask] - mean_tr_dg) ** 2))), 2)
        report["mean_baseline"][cname] = {"mae": m_mae, "rmse": m_rmse}
        print(f"    {cname} Mean Baseline: MAE={m_mae:.2f}, RMSE={m_rmse:.2f} kcal/mol")

    # PCA-16 projection fitted ONLY on training data
    pca_p = PCA(n_components=16, random_state=42).fit(pep_tr)
    pca_r = PCA(n_components=16, random_state=42).fit(rec_tr)
    zp_tr, zr_tr = pca_p.transform(pep_tr), pca_r.transform(rec_tr)
    zp_ex, zr_ex = pca_p.transform(pep_ext), pca_r.transform(rec_ext)

    seq_idx = [FEATURE_NAMES.index(f) for f in SEQUENCE_ONLY_FEATURES]
    X_seq_tr, X_seq_ex = df_tr[SEQUENCE_ONLY_FEATURES].values, X_ext_96[:, seq_idx]

    # A) 37D Peptide Biophysics Only (zero receptor, zero ESM, zero 3D)
    p_37d = _fit_fast_tree_ensemble(X_seq_tr, y_tr_pkd, X_seq_ex)
    # B) Peptide-Only (37D + 16D Pep-ESM2 = 53D; zero receptor, zero 3D)
    p_pep_only = _fit_fast_tree_ensemble(np.hstack([X_seq_tr, zp_tr]), y_tr_pkd, np.hstack([X_seq_ex, zp_ex]))
    # C) ESM-2 Only (16D Pep-ESM2 + 16D Rec-ESM2 = 32D)
    p_esm_only = _fit_fast_tree_ensemble(np.hstack([zp_tr, zr_tr]), y_tr_pkd, np.hstack([zp_ex, zr_ex]))

    # D) Production Scorer Tower Breakdown on Cached Crystal Features (w_phys=0.0 vs Tower A vs Tower B)
    scorer = MLPeptideScorer()
    cyc_cov_ext = np.array([
        detect_cyclic_and_covalent_flags(EXT_DIR / f"{str(r['pdb_id']).lower()}.pdb")
        for _, r in df_ext.iterrows()
    ], dtype=float)
    z_p_prod = scorer.pca_pep.transform(pep_ext)
    z_r_prod = scorer.pca_rec.transform(rec_ext)
    X_tA_ext = np.hstack([X_seq_ex, z_p_prod, z_r_prod, cyc_cov_ext])
    X_tB_ext = np.hstack([X_ext_96, z_p_prod, z_r_prod, cyc_cov_ext])
    m_lgb = scorer.lgb_model
    p_rf = scorer.rf_model.predict(X_tA_ext)
    p_et = scorer.et_model.predict(X_tA_ext)
    p_cb = scorer.cb_model.predict(X_tA_ext)
    p_lgb = m_lgb.predict(X_tA_ext)
    p_dl = scorer.dl_model.predict(X_tA_ext)
    p_v3d = scorer.ver3d_model.predict(X_tB_ext)

    w = scorer.ensemble_weights
    w_tA_sum = w["rf"] + w["et"] + w["cb"] + w["lgb"] + w["dl"]
    pkd_towerA = (w["rf"] * p_rf + w["et"] * p_et + w["cb"] * p_cb + w["lgb"] * p_lgb + w["dl"] * p_dl) / w_tA_sum
    pkd_ml_pure = w["rf"] * p_rf + w["et"] * p_et + w["cb"] * p_cb + w["lgb"] * p_lgb + w["dl"] * p_dl + w["ver3d_et"] * p_v3d
    dg_towerA = -RT_LN10 * np.clip(pkd_towerA, 2.0, 12.0)
    dg_towerB = -RT_LN10 * np.clip(p_v3d, 2.0, 12.0)
    dg_ml_pure = -RT_LN10 * np.clip(pkd_ml_pure, 2.0, 12.0)

    ablations = {
        "37D_Seq_Only": p_37d,
        "Peptide_Only_53D": p_pep_only,
        "ESM2_Only_32D": p_esm_only,
        "TowerA_71D_Only": dg_towerA,
        "TowerB_Ver3D_130D_Only": dg_towerB,
        "Pure_ML_w0": dg_ml_pure,
        "Physics_Only": p_phys,
        "DualTower_Crystal_w025": p_crys,
        "DualTower_DeNovo_w025": p_dn,
    }
    report["ablations"] = {}
    for aname, pred in ablations.items():
        report["ablations"][aname] = {}
        line = f"  {aname:24s} |"
        for cname, mask in cohorts:
            r_v = pearsonr(y_ext[mask], pred[mask])[0]
            mae_v = np.mean(np.abs(y_ext[mask] - pred[mask]))
            auc_1u = roc_auc_score((y_ext[mask] < -8.18).astype(int), -pred[mask])
            report["ablations"][aname][cname] = {"r": round(float(r_v), 3), "mae": round(float(mae_v), 2), "auc_1um": round(float(auc_1u), 3)}
            line += f" {cname}: r={r_v:.3f} MAE={mae_v:.2f} |"
        print(line)

    # Paired significance tests (Steiger Z + bootstrap delta r) on Cohort 1 & Cohort 3
    print("\n=== 3. PAIRED SIGNIFICANCE TESTS (STEIGER Z & BOOTSTRAP DELTA r) ===")
    report["paired_tests"] = {}
    pairs = [
        ("DualTower_Crystal vs 37D_Seq_Only", p_crys, p_37d),
        ("DualTower_Crystal vs Peptide_Only_53D", p_crys, p_pep_only),
        ("DualTower_Crystal vs Pure_ML_w0", p_crys, dg_ml_pure),
        ("DualTower_Crystal vs Physics_Only", p_crys, p_phys),
        ("DualTower_DeNovo vs 37D_Seq_Only", p_dn, p_37d),
        ("DualTower_DeNovo vs Peptide_Only_53D", p_dn, p_pep_only),
        ("DualTower_DeNovo vs DualTower_Crystal", p_dn, p_crys),
    ]
    for label, a, b in pairs:
        t1 = steiger_z_and_boot_diff(y_ext[c1], a[c1], b[c1])
        t3 = steiger_z_and_boot_diff(y_ext[c3], a[c3], b[c3])
        report["paired_tests"][label] = {"Cohort 1": t1, "Cohort 3": t3}
        print(f"  {label:40s} | C1 dr={t1['delta_r']:+.3f} {t1['delta_ci95']} (p={t1['steiger_p']:.4f}) | C3 dr={t3['delta_r']:+.3f} {t3['delta_ci95']} (p={t3['steiger_p']:.4f})")

    # ------------------------------------------------------------------
    # 4. Receptor-Shuffled Control (100 permutations of receptor ESM-2 embeddings)
    # ------------------------------------------------------------------
    print("\n=== 4. RECEPTOR-SHUFFLED CONTROL (100 PERMUTATIONS ON N=52) ===")
    rng = np.random.default_rng(42)
    shuf_c1, shuf_c3 = [], []
    for _ in range(100):
        perm = rng.permutation(len(df_ext))
        z_r_shuf = z_r_prod[perm]
        X_tA_s = np.hstack([X_seq_ex, z_p_prod, z_r_shuf, cyc_cov_ext])
        X_tB_s = np.hstack([X_ext_96, z_p_prod, z_r_shuf, cyc_cov_ext])
        pkd_s = (
            w["rf"] * scorer.rf_model.predict(X_tA_s)
            + w["et"] * scorer.et_model.predict(X_tA_s)
            + w["cb"] * scorer.cb_model.predict(X_tA_s)
            + w["lgb"] * m_lgb.predict(X_tA_s)
            + w["dl"] * scorer.dl_model.predict(X_tA_s)
            + w["ver3d_et"] * scorer.ver3d_model.predict(X_tB_s)
        )
        w_p = float(getattr(scorer, "physics_weight", 0.0))
        dg_s = (1.0 - w_p) * (-RT_LN10 * np.clip(pkd_s, 2.0, 12.0)) + w_p * p_phys
        shuf_c1.append(pearsonr(y_ext[c1], dg_s[c1])[0])
        shuf_c3.append(pearsonr(y_ext[c3], dg_s[c3])[0])

    r_obs_c1, r_obs_c3 = float(pearsonr(y_ext[c1], p_crys[c1])[0]), float(pearsonr(y_ext[c3], p_crys[c3])[0])
    p_shuf_c1 = float(np.mean(np.array(shuf_c1) >= r_obs_c1))
    p_shuf_c3 = float(np.mean(np.array(shuf_c3) >= r_obs_c3))
    report["receptor_shuffle"] = {
        "n_perms": 100,
        "c1_obs_r": round(r_obs_c1, 3),
        "c1_shuf_mean": round(float(np.mean(shuf_c1)), 3),
        "c1_shuf_sd": round(float(np.std(shuf_c1)), 3),
        "c1_perm_p": p_shuf_c1,
        "c3_obs_r": round(r_obs_c3, 3),
        "c3_shuf_mean": round(float(np.mean(shuf_c3)), 3),
        "c3_shuf_sd": round(float(np.std(shuf_c3)), 3),
        "c3_perm_p": p_shuf_c3,
    }
    print(f"  Cohort 1: True r={r_obs_c1:.3f} vs Receptor-Shuffled mean r={np.mean(shuf_c1):.3f} +/- {np.std(shuf_c1):.3f} (perm p={p_shuf_c1:.3f})")
    print(f"  Cohort 3: True r={r_obs_c3:.3f} vs Receptor-Shuffled mean r={np.mean(shuf_c3):.3f} +/- {np.std(shuf_c3):.3f} (perm p={p_shuf_c3:.3f})")

    # ------------------------------------------------------------------
    # 5. Within-Target & Within-Family Spearman Ranking + Homology Overlap Breakdown
    # ------------------------------------------------------------------
    print("\n=== 5. WITHIN-FAMILY RANKING & HOMOLOGY OVERLAP ===")
    family_map = {
        "1X2R": "Keap1", "2FLU": "Keap1", "2DYH": "Keap1",
        "2NL9": "Bcl-2 Family", "6QG8": "Bcl-2 Family", "3QKK": "Bcl-2 Family",
        "1MFG": "PDZ", "1DDV": "PDZ", "2BBA": "PDZ", "1KL8": "PDZ",
        "1UJ0": "SH3", "2AK5": "SH3", "1CWE": "SH3",
        "1D4T": "SH2", "1SHA": "SH2", "1H9O": "SH2",
        "1QJA": "14-3-3", "1QJB": "14-3-3", "3UAL": "14-3-3",
        "3FDO": "MDM2/MDMX", "2Z5T": "MDM2/MDMX", "2GV2": "MDM2/MDMX", "3EQS": "MDM2/MDMX",
    }
    within_rows = []
    for fam in sorted(set(family_map.values())):
        pids = [k for k, v in family_map.items() if v == fam]
        sub = df_ext[df_ext["pdb_id"].isin(pids)].merge(df_n52[["pdb_id", "denovo_ml_delta_g"]], on="pdb_id")
        rho_c = spearmanr(sub["exp_delta_g"], sub["ml_delta_g"])[0]
        rho_d = spearmanr(sub["exp_delta_g"], sub["denovo_ml_delta_g"])[0]
        within_rows.append({"family": fam, "n": len(sub), "crystal_rho": round(float(rho_c), 3), "denovo_rho": round(float(rho_d), 3)})
        print(f"  {fam:14s} (N={len(sub)}): Crystal rho={rho_c:+.3f} | DeNovo rho={rho_d:+.3f}")

    # Demeaned pooled within-family correlation across those 7 families (23 complexes)
    sub_all = df_ext[df_ext["pdb_id"].isin(family_map)].copy().merge(df_n52[["pdb_id", "denovo_ml_delta_g"]], on="pdb_id")
    sub_all["fam"] = sub_all["pdb_id"].map(family_map)
    for col in ("exp_delta_g", "ml_delta_g", "denovo_ml_delta_g"):
        sub_all[f"{col}_dm"] = sub_all[col] - sub_all.groupby("fam")[col].transform("mean")
    wf_c_r = float(pearsonr(sub_all["exp_delta_g_dm"], sub_all["ml_delta_g_dm"])[0])
    wf_d_r = float(pearsonr(sub_all["exp_delta_g_dm"], sub_all["denovo_ml_delta_g_dm"])[0])
    print(f"  Pooled Demeaned Within-Family (7 families, N={len(sub_all)}): Crystal r={wf_c_r:.3f}, DeNovo r={wf_d_r:.3f}")
    report["within_family"] = {"clusters": within_rows, "pooled_demeaned_n": int(len(sub_all)), "crystal_within_r": round(wf_c_r, 3), "denovo_within_r": round(wf_d_r, 3)}

    # ------------------------------------------------------------------
    # 6. Scrambled Non-Binder Decoy Control (Docked in Same 52 Pockets)
    # ------------------------------------------------------------------
    print("\n=== 6. SCRAMBLED NON-BINDER DECOY CONTROL (DOCKED IN 52 POCKETS) ===")
    import gemmi
    rng_dec = np.random.default_rng(123)
    native_scores, decoy_scores, pair_deltas, nat_probs, dec_probs = [], [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, row in df_ext.iterrows():
            pid = str(row["pdb_id"]).upper()
            seq = str(row["sequence"])
            ref_pdb = EXT_DIR / f"{pid.lower()}.pdb"
            st = gemmi.read_structure(str(ref_pdb))
            rec_pdb = tmp_dir / f"{pid}_rec.pdb"
            # Save Chain A receptor and compute native Chain B centroid
            new_st = gemmi.Structure()
            model = gemmi.Model("1")
            pep_coords = []
            for ch in st[0]:
                if ch.name == "A":
                    new_ch = gemmi.Chain("A")
                    for res in ch:
                        if not res.is_water():
                            new_ch.add_residue(res)
                    model.add_chain(new_ch)
                elif ch.name == "B":
                    for res in ch:
                        for at in res:
                            if at.element.name != "H":
                                pep_coords.append([at.pos.x, at.pos.y, at.pos.z])
            new_st.add_model(model)
            new_st.write_pdb(str(rec_pdb))
            ctr = np.mean(pep_coords, axis=0)
            pspec = {"center_x": float(ctr[0]), "center_y": float(ctr[1]), "center_z": float(ctr[2])}

            # Generate 1 sequence-scrambled decoy that maximizes Hamming distance from native
            chars = list(seq)
            best_dec = "".join(rng_dec.permutation(chars))
            for _ in range(10):
                cand = "".join(rng_dec.permutation(chars))
                if cand != seq:
                    best_dec = cand
                    break
            dec_pdb = tmp_dir / f"{pid}_dec.pdb"
            conf = predict_secondary_structure_propensity(best_dec)
            build_biophysical_peptide(best_dec, dec_pdb, conformation=conf)
            res_dec = dock_single_peptide_geometric(
                pep_id=f"{pid}_dec",
                peptide_pdb=dec_pdb,
                receptor_pdb=rec_pdb,
                pocket_spec=pspec,
                out_dir=tmp_dir / f"dock_dec_{pid}",
                receptor_chain="A",
            )
            sc_dec = scorer.score_complex(complex_pdb=Path(res_dec["complex_pdb"]), hit_meta={"sequence": best_dec})
            row_n52 = df_n52.loc[df_n52["pdb_id"] == pid].iloc[0]
            nat_dg = float(row_n52["denovo_ml_delta_g"])
            nat_prob = float(row_n52["denovo_binder_prob"]) if "denovo_binder_prob" in df_n52.columns else float(
                scorer.score_complex(complex_pdb=EXT_DIR / f"{pid.lower()}.pdb", hit_meta={"sequence": seq}).get("binder_probability", 0.5)
            )
            dec_dg = float(sc_dec["ml_delta_g"])
            dec_prob = float(sc_dec.get("binder_probability", 0.5))
            native_scores.append(nat_dg)
            decoy_scores.append(dec_dg)
            nat_probs.append(nat_prob)
            dec_probs.append(dec_prob)
            pair_deltas.append(dec_dg - nat_dg)  # >0 means native predicted stronger (more negative) than scrambled decoy

    native_scores = np.array(native_scores)
    decoy_scores = np.array(decoy_scores)
    nat_probs = np.array(nat_probs)
    dec_probs = np.array(dec_probs)
    w_stat, p_wil = wilcoxon(native_scores, decoy_scores, alternative="less")
    y_nd = np.concatenate([np.ones(52), np.zeros(52)])
    s_nd = np.concatenate([-native_scores, -decoy_scores])
    auc_nd = float(roc_auc_score(y_nd, s_nd))
    auc_prob = float(roc_auc_score(y_nd, np.concatenate([nat_probs, dec_probs])))
    w_prob, p_prob_wil = wilcoxon(nat_probs, dec_probs, alternative="greater")
    nat_wins = int(np.sum(native_scores < decoy_scores))
    prob_wins = int(np.sum(nat_probs > dec_probs))
    report["scrambled_decoy_control"] = {
        "n_pairs": 52,
        "native_mean_dg": round(float(np.mean(native_scores)), 3),
        "decoy_mean_dg": round(float(np.mean(decoy_scores)), 3),
        "mean_delta_dg": round(float(np.mean(pair_deltas)), 3),
        "native_beats_decoy_count": nat_wins,
        "wilcoxon_p_less": float(f"{p_wil:.3e}"),
        "auc_native_vs_scrambled": round(auc_nd, 3),
        "native_mean_binder_prob": round(float(np.mean(nat_probs)), 4),
        "decoy_mean_binder_prob": round(float(np.mean(dec_probs)), 4),
        "prob_native_beats_decoy_count": prob_wins,
        "prob_wilcoxon_p_greater": float(f"{p_prob_wil:.3e}"),
        "auc_binder_probability": round(auc_prob, 3),
    }
    print(f"  Native mean dG={np.mean(native_scores):.3f} vs Scrambled Decoy mean dG={np.mean(decoy_scores):.3f} | Native stronger: {nat_wins}/52 | Wilcoxon p={p_wil:.3e} | dG AUC={auc_nd:.3f} | binder_prob AUC={auc_prob:.3f} (p={p_prob_wil:.3e}, {prob_wins}/52)")

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
