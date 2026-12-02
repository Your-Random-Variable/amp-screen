"""
Model Training & Cluster-Stratified Cross-Validation Utility for AMP-Screen.
Extracts 96D structural, physical, and sequence feature vectors plus ESM-2
protein language model embeddings (facebook/esm2_t6_8M_UR50D, 320D peptide +
320D receptor, PCA-16 projected strictly inside training folds) from 1,054
protein-peptide co-complexes across 52 distinct receptor families.

Dual-Tower Architecture:
  - Sequence + PLM Tower (69D = 37D Sequence Biophysics + 16D Pep-ESM2 + 16D Rec-ESM2):
      1. Regularized Random Forest (600 trees, max_depth=12, min_samples_leaf=3, max_features=0.3)
      2. Regularized Extra Trees (600 trees, max_depth=12, min_samples_leaf=3, max_features=0.3)
      3. Tuned CatBoost (650 iterations, depth=5, l2_leaf_reg=5, subsample=0.8)
      4. Regularized LightGBM (400 estimators, num_leaves=12, min_child_samples=30, colsample=0.35, reg_lambda=10.0)
      5. Robust Target-Centered Deep Tabular ResNet (64D, clip=5.0, dropout=0.35, weight_decay=1.5e-2)
  - Verified-3D Structural Tower (128D = 96D Full Structural + 32D ESM-2 PCA):
      6. Verified-3D Extra Trees trained exclusively on experimentally resolved
         heteromeric peptide-protein structures (structure_class == 'verified_hetero_peptide_3d', N=347).
  - Combined via Nested 5x4 GroupKFold Non-Negative Ridge Meta-Learner +
    Calibrated HADDOCK Physics Blend (weight=0.25), saved to
    pepgroove/data/trained_complex_ensemble.joblib.

Key Scientific Safeguards:
1. Zero Data Leakage: 'delta_delta_g' feature strictly removed.
2. Zero Fold Leakage: ESM-2 PCA(16) transformers are fit exclusively inside each
   inner/outer training fold and applied cleanly to held-out validation splits.
3. Zero Checkpoint Leakage: DeepAffinityRegressor early-stops exclusively on an internal
   family-disjoint GroupShuffleSplit inside each training fold, never the validation fold.
4. Zero Target Leakage: Nested 5x4 GroupKFold cross-validation by receptor family ensures
   meta-learner stacking weights are learned strictly out-of-fold across unseen families.
"""

import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import pandas as pd
import numpy as np
import joblib
from scipy.stats import pearsonr, spearmanr
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit
import catboost as cb
import lightgbm as lgb

from pepgroove.ml_scorer import (
    FEATURE_NAMES,
    SEQUENCE_ONLY_FEATURES,
    extract_structural_fingerprint,
    extract_complex_features,
    detect_cyclic_and_covalent_flags,
    RT_LN10,
)
from pepgroove.amp_analyzer import clean_sequence
from pepgroove.esm_embedder import embed_sequences_batch, extract_receptor_sequence
from pepgroove.physics_engine import calculate_haddock_physics_score
from pepgroove.utils import logger, ensure_dir, get_default_model_path, get_default_dataset_path
from pepgroove.deep_model import DeepAffinityRegressor
from pepgroove.specificity import (
    extract_pocket_signature,
    extract_sequence_order_features,
    fit_specificity_bundle,
    fit_within_family_head,
    predict_specificity_bundle,
)

BASE_MODEL_ORDER: List[str] = ["rf", "et", "cb", "lgb", "dl"]
DUAL_TOWER_ORDER: List[str] = ["rf", "et", "cb", "lgb", "dl", "ver3d_et"]
FOREST_PRIOR_WEIGHTS: Dict[str, float] = {
    "rf": 0.30,
    "et": 0.60,
    "cb": 0.10,
    "lgb": 0.00,
    "dl": 0.00,
}
SEQ_FEATURE_INDICES: List[int] = [FEATURE_NAMES.index(f) for f in SEQUENCE_ONLY_FEATURES]
HADDOCK_COL_IDX: int = FEATURE_NAMES.index("haddock_score")
ESM_PCA_DIM: int = 16
DEFAULT_PHYSICS_BLEND_WEIGHT: float = 0.0
WITHIN_FAMILY_GAMMA: float = 0.35


def featurize_complex(complex_pdb: Path, meta_row: dict) -> list:
    """Extracts 96D feature vector from a single complex PDB (without label leakage)."""
    fp = extract_structural_fingerprint(complex_pdb)
    physics = calculate_haddock_physics_score(complex_pdb)
    seq = meta_row.get("sequence", meta_row.get("peptide_sequence", ""))
    return extract_complex_features(fp=fp, physics=physics, hit_meta=meta_row, seq=seq)


def _fit_base_suite(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: Optional[np.ndarray] = None,
    seed: int = 42,
    dl_epochs: int = 50,
    use_internal_val: bool = True,
    X_ver3d_tr: Optional[np.ndarray] = None,
    y_ver3d_tr: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Fits the base regressors strictly on X_tr / y_tr with zero validation leakage."""
    rf = RandomForestRegressor(
        n_estimators=600, max_depth=12, min_samples_leaf=3,
        max_features=0.3, random_state=seed, n_jobs=-1
    )
    et = ExtraTreesRegressor(
        n_estimators=600, max_depth=12, min_samples_leaf=3,
        max_features=0.3, random_state=seed, n_jobs=-1
    )
    cb_m = cb.CatBoostRegressor(
        iterations=650, learning_rate=0.02, depth=5,
        l2_leaf_reg=5, subsample=0.8, random_seed=seed, verbose=0
    )
    lgb_m = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.02, num_leaves=12,
        min_child_samples=30, colsample_bytree=0.35, subsample=0.75,
        reg_alpha=0.5, reg_lambda=10.0, random_state=seed, verbose=-1, n_jobs=-1
    )
    dl = DeepAffinityRegressor(
        in_features=X_tr.shape[1],
        hidden_dim=64,
        n_blocks=1,
        dropout=0.35,
        lr=1e-3,
        weight_decay=1.5e-2,
        epochs=dl_epochs,
        batch_size=32,
        clip_val=5.0,
        robust_scale=True,
        random_state=seed
    )

    rf.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)
    cb_m.fit(X_tr, y_tr)
    lgb_m.fit(X_tr, y_tr)

    if use_internal_val and g_tr is not None and len(np.unique(g_tr)) >= 2 and len(y_tr) >= 20:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        s_tr, s_va = next(gss.split(X_tr, y_tr, g_tr))
        dl.fit(X_tr[s_tr], y_tr[s_tr], val_data=(X_tr[s_va], y_tr[s_va]))
    else:
        dl.fit(X_tr, y_tr)

    suite: Dict[str, object] = {"rf": rf, "et": et, "cb": cb_m, "lgb": lgb_m, "dl": dl}

    if X_ver3d_tr is not None and y_ver3d_tr is not None and len(y_ver3d_tr) >= 20:
        ver3d_et = ExtraTreesRegressor(
            n_estimators=500, max_depth=12, min_samples_leaf=2,
            max_features=0.3, random_state=seed, n_jobs=-1
        )
        ver3d_et.fit(X_ver3d_tr, y_ver3d_tr)
        suite["ver3d_et"] = ver3d_et

    return suite


def _predict_base_matrix(
    fitted_models: Dict[str, object],
    X_eval: np.ndarray,
    X_ver3d_eval: Optional[np.ndarray] = None,
    model_order: Optional[List[str]] = None,
) -> np.ndarray:
    """Returns N x K prediction matrix aligned with model_order."""
    order = model_order or BASE_MODEL_ORDER
    cols = []
    for k in order:
        if k == "ver3d_et":
            m = fitted_models.get("ver3d_et")
            if m is None or X_ver3d_eval is None:
                cols.append(np.zeros(len(X_eval), dtype=float))
            else:
                cols.append(m.predict(X_ver3d_eval))
            continue

        m = fitted_models[k]
        if k == "lgb":
            fn = getattr(m, "feature_name_", None)
            if fn and len(fn) == X_eval.shape[1] and not str(fn[0]).startswith("Column_"):
                cols.append(m.predict(pd.DataFrame(X_eval, columns=fn)))
            else:
                cols.append(m.predict(X_eval))
        else:
            cols.append(m.predict(X_eval))
    return np.column_stack(cols)


def _fit_simplex_ridge(
    P_oof: np.ndarray,
    y_true: np.ndarray,
    w_prior: np.ndarray,
    lam: float = 0.08
) -> np.ndarray:
    """
    Solves L2-regularized Ridge regression on the probability simplex anchored
    around a prior w_prior:
      min_{w >= 0, sum(w)=1}  MSE(y, P @ w) + lam * ||w - w_prior||_2^2
    """
    def obj(w: np.ndarray) -> float:
        resid = y_true - P_oof @ w
        return float(np.mean(resid ** 2) + lam * np.sum((w - w_prior) ** 2))

    res = minimize(
        obj,
        w_prior.copy(),
        method="SLSQP",
        bounds=[(0.0, 1.0) for _ in range(len(w_prior))],
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    )
    w = np.clip(res.x, 0.0, 1.0)
    total = float(np.sum(w))
    return w / total if total > 1e-8 else w_prior.copy()


def _fit_positive_ridge(
    P_oof: np.ndarray,
    y_true: np.ndarray,
    alpha: float = 20.0
) -> Tuple[Ridge, np.ndarray]:
    """Fits sklearn non-negative Ridge without intercept and returns normalized simplex weights."""
    ridge = Ridge(alpha=alpha, positive=True, fit_intercept=False)
    ridge.fit(P_oof, y_true)
    w = np.clip(ridge.coef_, 0.0, None)
    total = float(np.sum(w))
    w_norm = w / total if total > 1e-8 else np.ones(P_oof.shape[1]) / P_oof.shape[1]
    return ridge, w_norm


def _make_cv_splitter(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    n_splits: int
):
    """Creates GroupKFold when groups support n_splits, else shuffled KFold."""
    if groups is not None and len(np.unique(groups)) >= n_splits:
        return GroupKFold(n_splits=n_splits).split(X, y, groups=groups), True
    eff_splits = min(n_splits, max(2, len(y)))
    return KFold(n_splits=eff_splits, shuffle=True, random_state=42).split(X, y), False


def _build_fold_plm_features(
    X_96_tr: np.ndarray,
    X_96_va: np.ndarray,
    pep_tr: np.ndarray,
    rec_tr: np.ndarray,
    pep_va: np.ndarray,
    rec_va: np.ndarray,
    n_components: int = ESM_PCA_DIM,
    cyc_cov_tr: Optional[np.ndarray] = None,
    cyc_cov_va: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PCA, PCA]:
    """Fits ESM-2 PCAs strictly on training fold embeddings and transforms train/val matrices."""
    n_comp_p = max(2, min(n_components, len(pep_tr), pep_tr.shape[1]))
    n_comp_r = max(2, min(n_components, len(rec_tr), rec_tr.shape[1]))
    pca_pep = PCA(n_components=n_comp_p, random_state=42).fit(pep_tr)
    pca_rec = PCA(n_components=n_comp_r, random_state=42).fit(rec_tr)

    z_pep_tr = pca_pep.transform(pep_tr)
    z_rec_tr = pca_rec.transform(rec_tr)
    z_pep_va = pca_pep.transform(pep_va)
    z_rec_va = pca_rec.transform(rec_va)

    parts_b_tr = [X_96_tr[:, SEQ_FEATURE_INDICES], z_pep_tr, z_rec_tr]
    parts_b_va = [X_96_va[:, SEQ_FEATURE_INDICES], z_pep_va, z_rec_va]
    parts_f_tr = [X_96_tr, z_pep_tr, z_rec_tr]
    parts_f_va = [X_96_va, z_pep_va, z_rec_va]
    if cyc_cov_tr is not None and cyc_cov_va is not None:
        parts_b_tr.append(cyc_cov_tr)
        parts_b_va.append(cyc_cov_va)
        parts_f_tr.append(cyc_cov_tr)
        parts_f_va.append(cyc_cov_va)

    X_base_tr = np.hstack(parts_b_tr)
    X_base_va = np.hstack(parts_b_va)
    X_full_tr = np.hstack(parts_f_tr)
    X_full_va = np.hstack(parts_f_va)
    return X_base_tr, X_base_va, X_full_tr, X_full_va, pca_pep, pca_rec


def _normalize_weights_dict(order: List[str], w_vec: np.ndarray) -> Dict[str, float]:
    """Rounds weights to 4 decimals while enforcing an exact sum of 1.0000."""
    w_dict = {k: round(float(w), 4) for k, w in zip(order, w_vec)}
    w_sum = sum(w_dict.values())
    if w_sum > 0:
        max_k = max(w_dict, key=w_dict.get)
        w_dict[max_k] = round(w_dict[max_k] + (1.0 - w_sum), 4)
    return w_dict


def _haddock_pkd_from_matrix(X_96: np.ndarray) -> np.ndarray:
    """Computes calibrated physical pKd estimate from HADDOCK score column."""
    haddock_vals = X_96[:, HADDOCK_COL_IDX]
    phys_dg_cal = np.clip(0.0362 * haddock_vals - 6.83, -15.0, -2.0)
    return -phys_dg_cal / RT_LN10


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    out_model_path: Optional[Path] = None,
    n_splits: int = 5,
    pep_emb: Optional[np.ndarray] = None,
    rec_emb: Optional[np.ndarray] = None,
    ver3d_mask: Optional[np.ndarray] = None,
    physics_blend_weight: float = DEFAULT_PHYSICS_BLEND_WEIGHT,
    cyc_cov: Optional[np.ndarray] = None,
    oof_out: Optional[Path] = None,
    seqs: Optional[List[str]] = None,
    rec_pkt_sig: Optional[np.ndarray] = None,
    assay_types: Optional[np.ndarray] = None,
) -> dict:
    """
    Trains the Multi-Paradigm Base Suite + optional ESM-2 PCA(16) + Verified-3D Dual-Tower
    + Nested 5x4 GroupKFold Ridge Meta-Learner. When ESM-2 embeddings are supplied, uses
    Positive Ridge stacking over the 69D Sequence+PLM base suite and 128D Verified-3D ExtraTrees,
    paired with HADDOCK physics calibration. Otherwise falls back to legacy 96D Simplex Ridge.
    """
    if out_model_path is None:
        out_model_path = get_default_model_path() or Path("pepgroove/data/trained_complex_ensemble.joblib")
    out_model_path = Path(out_model_path)

    use_esm_plm = (
        pep_emb is not None
        and rec_emb is not None
        and len(pep_emb) == len(X)
        and len(rec_emb) == len(X)
    )
    use_ver3d = use_esm_plm and ver3d_mask is not None and int(np.sum(ver3d_mask)) >= 30
    model_order = DUAL_TOWER_ORDER if use_ver3d else BASE_MODEL_ORDER

    print("\n" + "=" * 110)
    if use_esm_plm:
        print(
            f"   AMP-SCREEN DUAL-TOWER TRAINING: ESM-2 PCA({ESM_PCA_DIM}) + 37D SEQ ({len(SEQ_FEATURE_INDICES)+2*ESM_PCA_DIM}D)"
            f" + VERIFIED-3D ET (N={int(np.sum(ver3d_mask)) if use_ver3d else 0})"
        )
    else:
        print("   PROTEIN-PEPTIDE COMPLEX AFFINITY: FOREST-ANCHORED NESTED-CV RIDGE STACKING (96D)")
    print("=" * 110)

    w_prior = np.array([FOREST_PRIOR_WEIGHTS.get(k, 0.0) for k in model_order], dtype=float)
    if np.sum(w_prior) > 0:
        w_prior = w_prior / np.sum(w_prior)
    lam_grid = [0.05, 0.08, 0.12, 0.20]
    alpha_grid = [1.0, 5.0, 20.0, 100.0]

    outer_oof = {k: np.zeros_like(y, dtype=float) for k in model_order}
    y_pred_forest = np.zeros_like(y, dtype=float)
    y_pred_pos_ridge = np.zeros_like(y, dtype=float)
    y_pred_simplex_ridge = np.zeros_like(y, dtype=float)
    y_pred_wf_resid = np.zeros_like(y, dtype=float)
    oof_spec_nat = np.zeros_like(y, dtype=float)
    oof_spec_scr = np.zeros_like(y, dtype=float)
    oof_spec_x = np.zeros_like(y, dtype=float)
    oof_pt_nat = np.zeros_like(y, dtype=float)
    oof_pt_x = np.zeros_like(y, dtype=float)
    oof_po_nat = np.zeros_like(y, dtype=float)
    oof_po_scr = np.zeros_like(y, dtype=float)

    chosen_lams: List[float] = []
    chosen_alphas: List[float] = []
    dl_best_epochs: List[int] = []

    outer_splits, used_group = _make_cv_splitter(X, y, groups, n_splits)
    if used_group:
        n_fam = len(np.unique(groups))
        print(f"Using Nested {n_splits}x{max(2, n_splits - 1)} GroupKFold CV across {n_fam} distinct receptor families.")
    else:
        print(f"Using Nested {n_splits}-fold cross-validation.")

    for fold_idx, (train_idx, val_idx) in enumerate(outer_splits, 1):
        X_96_tr, y_tr = X[train_idx], y[train_idx]
        X_96_va, y_va = X[val_idx], y[val_idx]
        g_tr = groups[train_idx] if groups is not None else None
        m_ver3d_tr = ver3d_mask[train_idx] if use_ver3d else None

        n_inner = max(2, n_splits - 1)
        inner_splits, _ = _make_cv_splitter(X_96_tr, y_tr, g_tr, n_inner)
        inner_P = np.zeros((len(train_idx), len(model_order)), dtype=float)

        for ifold, (itr, iva) in enumerate(inner_splits, 1):
            g_itr = g_tr[itr] if g_tr is not None else None
            if use_esm_plm:
                X_b_itr, X_b_iva, X_f_itr, X_f_iva, _, _ = _build_fold_plm_features(
                    X_96_tr[itr], X_96_tr[iva],
                    pep_emb[train_idx][itr], rec_emb[train_idx][itr],
                    pep_emb[train_idx][iva], rec_emb[train_idx][iva],
                    cyc_cov_tr=cyc_cov[train_idx][itr] if cyc_cov is not None else None,
                    cyc_cov_va=cyc_cov[train_idx][iva] if cyc_cov is not None else None,
                )
                mv_itr = m_ver3d_tr[itr] if use_ver3d else None
                X_v_itr = X_f_itr[mv_itr] if use_ver3d and np.sum(mv_itr) >= 20 else None
                y_v_itr = y_tr[itr][mv_itr] if use_ver3d and np.sum(mv_itr) >= 20 else None
            else:
                X_b_itr, X_b_iva = X_96_tr[itr], X_96_tr[iva]
                X_f_iva = None
                X_v_itr, y_v_itr = None, None

            fitted_in = _fit_base_suite(
                X_b_itr, y_tr[itr], g_tr=g_itr,
                seed=100 * fold_idx + ifold, dl_epochs=50, use_internal_val=True,
                X_ver3d_tr=X_v_itr, y_ver3d_tr=y_v_itr,
            )
            inner_P[iva] = _predict_base_matrix(
                fitted_in, X_b_iva, X_ver3d_eval=X_f_iva, model_order=model_order
            )

        # Tune Simplex Ridge lambda on inner OOF matrix
        best_lam, best_inner_r = lam_grid[0], -999.0
        for lam in lam_grid:
            ip = np.zeros(len(y_tr), dtype=float)
            sub_splits, _ = _make_cv_splitter(inner_P, y_tr, g_tr, n_inner)
            for _, (itr, iva) in enumerate(sub_splits):
                w_in = _fit_simplex_ridge(inner_P[itr], y_tr[itr], w_prior, lam=lam)
                ip[iva] = inner_P[iva] @ w_in
            rv = pearsonr(y_tr, ip)[0] if np.std(ip) > 1e-8 else -1.0
            if rv > best_inner_r:
                best_inner_r = rv
                best_lam = lam
        chosen_lams.append(best_lam)
        w_fold_sx = _fit_simplex_ridge(inner_P, y_tr, w_prior, lam=best_lam)

        # Tune Positive Ridge alpha on inner OOF matrix
        best_alpha, best_alpha_r = alpha_grid[0], -999.0
        for alpha in alpha_grid:
            ip = np.zeros(len(y_tr), dtype=float)
            sub_splits, _ = _make_cv_splitter(inner_P, y_tr, g_tr, n_inner)
            for _, (itr, iva) in enumerate(sub_splits):
                _, w_nr = _fit_positive_ridge(inner_P[itr], y_tr[itr], alpha=alpha)
                ip[iva] = inner_P[iva] @ w_nr
            rv = pearsonr(y_tr, ip)[0] if np.std(ip) > 1e-8 else -1.0
            if rv > best_alpha_r:
                best_alpha_r = rv
                best_alpha = alpha
        chosen_alphas.append(best_alpha)
        _, w_fold_pr = _fit_positive_ridge(inner_P, y_tr, alpha=best_alpha)

        # Outer fit on train_idx, strictly fitting ESM-2 PCA on train_idx only
        if use_esm_plm:
            X_b_tr, X_b_va, X_f_tr, X_f_va, pca_p_out, pca_r_out = _build_fold_plm_features(
                X_96_tr, X_96_va,
                pep_emb[train_idx], rec_emb[train_idx],
                pep_emb[val_idx], rec_emb[val_idx],
                cyc_cov_tr=cyc_cov[train_idx] if cyc_cov is not None else None,
                cyc_cov_va=cyc_cov[val_idx] if cyc_cov is not None else None,
            )
            X_v_tr = X_f_tr[m_ver3d_tr] if use_ver3d and np.sum(m_ver3d_tr) >= 20 else None
            y_v_tr = y_tr[m_ver3d_tr] if use_ver3d and np.sum(m_ver3d_tr) >= 20 else None
        else:
            X_b_tr, X_b_va = X_96_tr, X_96_va
            X_f_va = None
            X_v_tr, y_v_tr = None, None
            pca_p_out = pca_r_out = None

        fitted_out = _fit_base_suite(
            X_b_tr, y_tr, g_tr=g_tr,
            seed=42 + fold_idx, dl_epochs=50, use_internal_val=True,
            X_ver3d_tr=X_v_tr, y_ver3d_tr=y_v_tr,
        )
        dl_best_epochs.append(int(fitted_out["dl"].best_epoch_))
        P_va = _predict_base_matrix(
            fitted_out, X_b_va, X_ver3d_eval=X_f_va, model_order=model_order
        )

        # In-fold Within-Family residual head & Contrastive Specificity evaluation
        if use_esm_plm and seqs is not None and g_tr is not None:
            seqs_arr = np.asarray(seqs)
            zp_tr = pca_p_out.transform(pep_emb[train_idx])
            zr_tr = pca_r_out.transform(rec_emb[train_idx])
            zp_va = pca_p_out.transform(pep_emb[val_idx])
            zr_va = pca_r_out.transform(rec_emb[val_idx])
            wf_cb = fit_within_family_head(
                X_96_tr[:, SEQ_FEATURE_INDICES], seqs_arr[train_idx], zp_tr, zr_tr, y_tr, g_tr, seed=42 + fold_idx
            )
            if wf_cb is not None:
                ord_va = extract_sequence_order_features(seqs_arr[val_idx])
                y_pred_wf_resid[val_idx] = wf_cb.predict(np.hstack([X_96_va[:, SEQ_FEATURE_INDICES], ord_va, zp_va, zp_va * zr_va]))

            if rec_pkt_sig is not None:
                spec_b = fit_specificity_bundle(
                    seqs_arr[train_idx], pep_emb[train_idx], rec_emb[train_idx], g_tr,
                    rec_pkt_sig[train_idx], seed=42 + fold_idx, epochs=60,
                )
                rng_sc = np.random.default_rng(1000 + fold_idx)
                scr_va = []
                for sv in seqs_arr[val_idx]:
                    ch = list(sv)
                    if len(ch) > 1:
                        for _ in range(8):
                            p = list(rng_sc.permutation(ch))
                            if "".join(p) != sv:
                                ch = p; break
                    scr_va.append("".join(ch))
                sp_nat = predict_specificity_bundle(
                    spec_b, seqs_arr[val_idx], pep_emb[val_idx], rec_emb[val_idx], rec_pkt_sig[val_idx]
                )
                sp_scr = predict_specificity_bundle(
                    spec_b, scr_va, pep_emb[val_idx], rec_emb[val_idx], rec_pkt_sig[val_idx]
                )
                vx = rng_sc.permutation(val_idx)
                if groups is not None and len(val_idx) > 1:
                    val_g = groups[val_idx]
                    for _ in range(200):
                        bad = np.where(groups[vx] == val_g)[0]
                        if len(bad) == 0:
                            break
                        for bi in bad:
                            cand = np.where((groups[vx] != val_g[bi]) & (groups[val_idx] != groups[vx[bi]]))[0]
                            if len(cand) > 0:
                                j = int(rng_sc.choice(cand))
                                vx[bi], vx[j] = vx[j], vx[bi]
                sp_x = predict_specificity_bundle(
                    spec_b, seqs_arr[vx], pep_emb[vx], rec_emb[val_idx], rec_pkt_sig[val_idx]
                )
                oof_spec_nat[val_idx] = sp_nat["binder_probability"]
                oof_spec_scr[val_idx] = sp_scr["binder_probability"]
                oof_spec_x[val_idx] = sp_x["binder_probability"]
                oof_pt_nat[val_idx] = sp_nat["p_target"]
                oof_pt_x[val_idx] = sp_x["p_target"]
                oof_po_nat[val_idx] = sp_nat["p_order"]
                oof_po_scr[val_idx] = sp_scr["p_order"]

        for i, k in enumerate(model_order):
            outer_oof[k][val_idx] = P_va[:, i]

        y_pred_forest[val_idx] = P_va @ w_prior
        y_pred_pos_ridge[val_idx] = P_va @ w_fold_pr
        y_pred_simplex_ridge[val_idx] = P_va @ w_fold_sx

        w_active = w_fold_pr if use_esm_plm else w_fold_sx
        y_active_va = y_pred_pos_ridge[val_idx] if use_esm_plm else y_pred_simplex_ridge[val_idx]
        fold_r, _ = pearsonr(y_va, y_active_va) if len(y_va) > 2 else (0.0, 1.0)
        w_str = ", ".join(f"{k}:{w:.2f}" for k, w in zip(model_order, w_active))
        tag = f"Pos-Ridge (a={best_alpha:.0f})" if use_esm_plm else f"Prior-Ridge (lam={best_lam:.2f})"
        print(f"  Fold {fold_idx}/{n_splits} ({len(val_idx)} complexes) | {tag} r={fold_r:.3f} | [{w_str}]")

    def calc_metrics(y_true, y_pred, name):
        r_v, p_v = pearsonr(y_true, y_pred)
        rho_v, _ = spearmanr(y_true, y_pred)
        rmse_v = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mae_v = float(np.mean(np.abs(y_true - y_pred)))
        print(f"\n--- {name} ---")
        print(f"  • Pearson Correlation (r):   {r_v:.4f} (p = {p_v:.2e})")
        print(f"  • Spearman Rank Order (ρ):   {rho_v:.4f}")
        print(f"  • Root Mean Square Error:    {rmse_v:.3f} pKd (~{rmse_v * RT_LN10:.2f} kcal/mol)")
        print(f"  • Mean Absolute Error:       {mae_v:.3f} pKd (~{mae_v * RT_LN10:.2f} kcal/mol)")
        return {"r": float(r_v), "rho": float(rho_v), "rmse": float(rmse_v), "mae": float(mae_v)}

    print("\n" + "=" * 110)
    print("      LEAKAGE-FREE NESTED CROSS-VALIDATED PERFORMANCE (GroupKFold across Receptor Families)")
    print("=" * 110)
    rf_metrics = calc_metrics(y, outer_oof["rf"], "Regularized Random Forest (600 trees)")
    et_metrics = calc_metrics(y, outer_oof["et"], "Regularized Extra Trees (600 trees)")
    cb_metrics = calc_metrics(y, outer_oof["cb"], "Tuned CatBoost (depth=5, L2=5)")
    lgb_metrics = calc_metrics(y, outer_oof["lgb"], "Regularized LightGBM (leaves=12, L2=10)")
    dl_metrics = calc_metrics(y, outer_oof["dl"], "Robust Target-Centered Deep ResNet")
    ver3d_metrics = (
        calc_metrics(y[ver3d_mask], outer_oof["ver3d_et"][ver3d_mask], f"Verified-3D Structural ExtraTrees Tower (Exact N={int(np.sum(ver3d_mask))})")
        if use_ver3d else None
    )
    forest_metrics = calc_metrics(y, y_pred_forest, "Forest-Dominant Prior (30% RF + 60% ET + 10% CB)")
    pos_ridge_metrics = calc_metrics(y, y_pred_pos_ridge, "Nested Positive Ridge Meta-Learner (sklearn Ridge)")
    simplex_metrics = calc_metrics(y, y_pred_simplex_ridge, "Nested Prior-Anchored Simplex Ridge")

    if use_esm_plm and physics_blend_weight > 0.0:
        phys_pkd_all = _haddock_pkd_from_matrix(X)
        y_pred_blended = np.clip(
            (1.0 - physics_blend_weight) * y_pred_pos_ridge + physics_blend_weight * phys_pkd_all,
            3.5, 12.0
        )
        blended_metrics = calc_metrics(
            y, y_pred_blended,
            f"ESM-2 Dual-Tower + Positive Ridge + HADDOCK Physics Blend (w={physics_blend_weight:.2f})"
        )
        if use_ver3d:
            exact_blended_metrics = calc_metrics(
                y[ver3d_mask], y_pred_blended[ver3d_mask],
                f"Full Dual-Tower + Physics Blend (Exact 3D N={int(np.sum(ver3d_mask))})"
            )
            exact_phys_metrics = calc_metrics(
                y[ver3d_mask], phys_pkd_all[ver3d_mask],
                f"HADDOCK Physics Only (Exact 3D N={int(np.sum(ver3d_mask))})"
            )
            exact_ml_metrics = calc_metrics(
                y[ver3d_mask], y_pred_pos_ridge[ver3d_mask],
                f"Pure ML Stack (Exact 3D N={int(np.sum(ver3d_mask))})"
            )
        else:
            exact_blended_metrics = exact_phys_metrics = exact_ml_metrics = None
    else:
        blended_metrics = None
        exact_blended_metrics = exact_phys_metrics = exact_ml_metrics = None

    # Evaluate Assay-Stratified OOF (ITC/SPR) + Within-Family OOF + Contrastive Specificity OOF
    y_pred_active = y_pred_blended if blended_metrics is not None else y_pred_pos_ridge
    itc_spr_metrics = None
    if assay_types is not None:
        m_is = np.isin(np.asarray(assay_types, dtype=str), ["ITC", "SPR", "FLUORESCENCE", "NMR", "FRET ASSAY", "RADIOLIGAND"])
        if int(np.sum(m_is)) >= 20:
            itc_spr_metrics = calc_metrics(y[m_is], y_pred_active[m_is], f"Equilibrium Direct-Binding Subset (ITC/SPR/NMR/FL, N={int(np.sum(m_is))})")

    wf_oof_metrics = None
    if groups is not None and seqs is not None:
        y_pred_with_wf = y_pred_active + WITHIN_FAMILY_GAMMA * y_pred_wf_resid
        df_wf_tmp = pd.DataFrame({"fam": groups, "y": y, "base": y_pred_active, "wf": y_pred_with_wf})
        y_dm, b_dm, w_dm = [], [], []
        for _, grp in df_wf_tmp.groupby("fam"):
            if len(grp) >= 2:
                y_dm.append(grp["y"].values - grp["y"].mean())
                b_dm.append(grp["base"].values - grp["base"].mean())
                w_dm.append(grp["wf"].values - grp["wf"].mean())
        if y_dm:
            yc, bc, wc = np.concatenate(y_dm), np.concatenate(b_dm), np.concatenate(w_dm)
            wf_oof_metrics = {
                "n_rows": int(len(yc)),
                "base_demeaned_r": round(float(pearsonr(yc, bc)[0]), 3),
                "base_demeaned_rho": round(float(spearmanr(yc, bc)[0]), 3),
                "with_wf_demeaned_r": round(float(pearsonr(yc, wc)[0]), 3),
                "with_wf_demeaned_rho": round(float(spearmanr(yc, wc)[0]), 3),
            }
            print("  • OOF Within-Family Ranking:", wf_oof_metrics)

    spec_oof_metrics = None
    if float(np.std(oof_spec_nat)) > 1e-6:
        from sklearn.metrics import roc_auc_score
        y_bin = np.concatenate([np.ones(len(y)), np.zeros(len(y))])
        auc_scr = float(roc_auc_score(y_bin, np.concatenate([oof_spec_nat, oof_spec_scr])))
        auc_x = float(roc_auc_score(y_bin, np.concatenate([oof_spec_nat, oof_spec_x])))
        auc_pt_x = float(roc_auc_score(y_bin, np.concatenate([oof_pt_nat, oof_pt_x])))
        auc_po_scr = float(roc_auc_score(y_bin, np.concatenate([oof_po_nat, oof_po_scr])))
        spec_oof_metrics = {
            "oof_scrambled_auc": round(auc_scr, 3),
            "oof_cross_target_auc": round(auc_x, 3),
            "oof_p_order_scrambled_auc": round(auc_po_scr, 3),
            "oof_p_target_crosstarget_auc": round(auc_pt_x, 3),
            "mean_p_native": round(float(np.mean(oof_spec_nat)), 3),
            "mean_p_scrambled": round(float(np.mean(oof_spec_scr)), 3),
            "mean_p_crosstarget": round(float(np.mean(oof_spec_x)), 3),
        }
        print("  • OOF Contrastive Specificity:", spec_oof_metrics)
    print("=" * 110)

    # Fit final meta-learners on full outer OOF matrix (zero leakage)
    P_full_oof = np.column_stack([outer_oof[k] for k in model_order])
    final_lam = float(np.median(chosen_lams)) if chosen_lams else 0.08
    final_alpha = float(np.median(chosen_alphas)) if chosen_alphas else 20.0

    w_final_simplex = _fit_simplex_ridge(P_full_oof, y, w_prior, lam=final_lam)
    simplex_weights = _normalize_weights_dict(model_order, w_final_simplex)

    final_meta_ridge, w_final_pos_ridge = _fit_positive_ridge(P_full_oof, y, alpha=final_alpha)
    meta_ridge_weights = _normalize_weights_dict(model_order, w_final_pos_ridge)

    final_ensemble_weights = meta_ridge_weights if use_esm_plm else simplex_weights
    stacked_metrics = pos_ridge_metrics if use_esm_plm else simplex_metrics

    print(f"\nFinal Positive Ridge Meta-Learner Weights (alpha={final_alpha:.1f}): {meta_ridge_weights}")
    print(f"Final Active Ensemble Weights ({'ESM-2 Pos-Ridge' if use_esm_plm else 'Simplex-Ridge'}): {final_ensemble_weights}")

    # Fit final base models & global ESM-2 PCAs on 100% of training data
    median_dl_epochs = max(15, int(np.median(dl_best_epochs))) if dl_best_epochs else 35
    use_cyc_cov = use_esm_plm and cyc_cov is not None and len(cyc_cov) == len(X)
    if use_esm_plm:
        X_b_all, _, X_f_all, _, final_pca_pep, final_pca_rec = _build_fold_plm_features(
            X, X[:1], pep_emb, rec_emb, pep_emb[:1], rec_emb[:1],
            cyc_cov_tr=cyc_cov if use_cyc_cov else None,
            cyc_cov_va=cyc_cov[:1] if use_cyc_cov else None,
        )
        X_v_all = X_f_all[ver3d_mask] if use_ver3d else None
        y_v_all = y[ver3d_mask] if use_ver3d else None
    else:
        X_b_all = X
        X_v_all, y_v_all = None, None
        final_pca_pep, final_pca_rec = None, None

    print(f"\nFitting final models on all {len(y)} complexes (DL epochs={median_dl_epochs} from CV stopping)...")
    final_suite = _fit_base_suite(
        X_b_all, y, g_tr=None, seed=42, dl_epochs=median_dl_epochs, use_internal_val=False,
        X_ver3d_tr=X_v_all, y_ver3d_tr=y_v_all,
    )

    final_gb = GradientBoostingRegressor(
        n_estimators=250, max_depth=3, learning_rate=0.03,
        subsample=0.75, max_features=0.7, random_state=42
    )
    final_gb.fit(X, y)

    final_wf_cb = None
    final_spec_bundle = None
    if use_esm_plm and seqs is not None and final_pca_pep is not None and final_pca_rec is not None:
        if groups is not None:
            final_wf_cb = fit_within_family_head(
                X[:, SEQ_FEATURE_INDICES],
                seqs,
                final_pca_pep.transform(pep_emb),
                final_pca_rec.transform(rec_emb),
                y,
                groups,
                seed=42,
            )
        if rec_pkt_sig is not None and groups is not None:
            print("Fitting final Contrastive Specificity Heads (LinearCLIP + SeqOrderNet + PocketComp)...")
            final_spec_bundle = fit_specificity_bundle(
                seqs, pep_emb, rec_emb, groups, rec_pkt_sig, seed=42, epochs=70
            )

    out_model_path = Path(out_model_path)
    ensure_dir(out_model_path.parent)
    payload = {
        "rf": final_suite["rf"],
        "et": final_suite["et"],
        "cb": final_suite["cb"],
        "lgb": final_suite["lgb"],
        "gb": final_gb,
        "dl": final_suite["dl"].to_dict(),
        "features": list(FEATURE_NAMES),
        "use_esm_plm": use_esm_plm,
        "use_cyclic_covalent": use_cyc_cov,
        "seq_feature_names": list(SEQUENCE_ONLY_FEATURES) if use_esm_plm else None,
        "pca_pep": final_pca_pep,
        "pca_rec": final_pca_rec,
        "ver3d_et": final_suite.get("ver3d_et"),
        "physics_blend_weight": float(physics_blend_weight) if use_esm_plm else 0.0,
        "ensemble_weights": final_ensemble_weights,
        "forest_prior_weights": dict(FOREST_PRIOR_WEIGHTS),
        "meta_ridge": final_meta_ridge,
        "meta_ridge_weights": meta_ridge_weights,
        "simplex_ridge_lambda": final_lam,
        "pos_ridge_alpha": final_alpha,
        "dl_cv_median_epochs": median_dl_epochs,
        "cv_pent_metrics": stacked_metrics,
        "cv_stacked_metrics": stacked_metrics,
        "cv_blended_metrics": blended_metrics,
        "cv_exact3d_n": int(np.sum(ver3d_mask)) if use_ver3d else 0,
        "cv_exact3d_blended_metrics": exact_blended_metrics,
        "cv_exact3d_phys_metrics": exact_phys_metrics,
        "cv_exact3d_ml_metrics": exact_ml_metrics,
        "cv_forest_prior_metrics": forest_metrics,
        "cv_pos_ridge_metrics": pos_ridge_metrics,
        "cv_simplex_metrics": simplex_metrics,
        "cv_dl_metrics": dl_metrics,
        "cv_rf_metrics": rf_metrics,
        "cv_et_metrics": et_metrics,
        "cv_cb_metrics": cb_metrics,
        "cv_lgb_metrics": lgb_metrics,
        "cv_ver3d_metrics": ver3d_metrics,
        "cv_itc_spr_metrics": itc_spr_metrics,
        "cv_within_family_metrics": wf_oof_metrics,
        "cv_specificity_metrics": spec_oof_metrics,
        "within_family_cb": final_wf_cb,
        "within_family_gamma": WITHIN_FAMILY_GAMMA if final_wf_cb is not None else 0.0,
        "specificity_bundle": final_spec_bundle,
        "cv_pearson_r": round(stacked_metrics["r"], 4),
        "cv_spearman_rho": round(stacked_metrics["rho"], 4),
        "cv_rmse": round(stacked_metrics["rmse"], 4),
        "cv_mae": round(stacked_metrics["mae"], 4),
        "n_samples": len(y),
        "n_features": len(FEATURE_NAMES),
    }
    joblib.dump(payload, str(out_model_path), compress=3)
    print(f"✔ Successfully saved Ensemble to: {out_model_path}")

    if oof_out is not None and use_esm_plm:
        oof_path = Path(oof_out)
        ensure_dir(oof_path.parent)
        np.savez_compressed(
            str(oof_path),
            y_pkd=y,
            pos_ridge_pkd=y_pred_pos_ridge,
            blended_pkd=y_pred_blended if physics_blend_weight > 0.0 else y_pred_pos_ridge,
            wf_resid_pkd=y_pred_wf_resid,
            wf_adjusted_pkd=(y_pred_blended if physics_blend_weight > 0.0 else y_pred_pos_ridge) + WITHIN_FAMILY_GAMMA * y_pred_wf_resid,
            ver3d_oof_pkd=outer_oof["ver3d_et"],
            ver3d_mask=np.asarray(ver3d_mask if ver3d_mask is not None else np.zeros(len(y), dtype=bool), dtype=bool),
            phys_pkd=phys_pkd_all if physics_blend_weight > 0.0 else _haddock_pkd_from_matrix(X),
            oof_spec_nat=oof_spec_nat,
            oof_spec_scr=oof_spec_scr,
            oof_spec_x=oof_spec_x,
        )
        print(f"✔ Saved nested OOF CV predictions to: {oof_path}")

    return payload


def _load_or_compute_esm_embeddings(
    df: pd.DataFrame,
    emb_path: Path,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Loads precomputed 320D ESM-2 peptide + receptor embeddings or extracts them cleanly."""
    if emb_path.exists():
        npz = np.load(str(emb_path))
        if (
            "pep_emb" in npz
            and "rec_emb" in npz
            and len(npz["pep_emb"]) == len(df)
            and float(np.std(npz["pep_emb"])) > 1e-6
            and float(np.std(npz["rec_emb"])) > 1e-6
        ):
            print(f"Loaded precomputed ESM-2 embeddings from {emb_path.name} ({npz['pep_emb'].shape}).")
            return np.asarray(npz["pep_emb"], dtype=np.float32), np.asarray(npz["rec_emb"], dtype=np.float32)

    seq_col = "sequence" if "sequence" in df.columns else ("peptide_sequence" if "peptide_sequence" in df.columns else None)
    if seq_col is None:
        return None, None

    print(f"Computing ESM-2 (320D) embeddings for {len(df)} training complexes...")
    pep_seqs = [clean_sequence(str(s)) for s in df[seq_col].fillna("")]

    root_dir = Path(__file__).resolve().parent
    pdb_dir = root_dir / "data" / "pdb_cache"
    rec_seqs: List[str] = []
    if "receptor_sequence" in df.columns:
        rec_seqs = [clean_sequence(str(s)) for s in df["receptor_sequence"].fillna("")]
    else:
        for _, row in df.iterrows():
            pid = str(row["pdb_id"]).strip()
            rec_chain = str(row["_receptor_chain"]).strip() if "_receptor_chain" in df.columns and pd.notna(row["_receptor_chain"]) else ""
            seq_found = ""
            for cand_name in (f"{pid.upper()}.pdb", f"{pid.upper()}.cif", f"{pid.lower()}.pdb", f"{pid.lower()}.cif"):
                cand_path = pdb_dir / cand_name
                if cand_path.exists():
                    seq_found = extract_receptor_sequence(cand_path, receptor_chain=rec_chain)
                    if seq_found:
                        break
            rec_seqs.append(seq_found)

        # Fill rare un-cached entries from the same receptor_family template sequence
        if "receptor_family" in df.columns:
            fam_rep: Dict[str, str] = {}
            for fam, rseq in zip(df["receptor_family"].fillna(""), rec_seqs):
                if rseq and fam not in fam_rep:
                    fam_rep[str(fam)] = rseq
            rec_seqs = [
                rseq if rseq else fam_rep.get(str(fam), "")
                for fam, rseq in zip(df["receptor_family"].fillna(""), rec_seqs)
            ]

    n_rec_ok = sum(1 for s in rec_seqs if len(s) >= 3)
    print(f"Extracted {sum(1 for s in pep_seqs if s)}/{len(pep_seqs)} peptide & {n_rec_ok}/{len(rec_seqs)} receptor sequences.")

    pep_map = embed_sequences_batch(pep_seqs)
    rec_map = embed_sequences_batch(rec_seqs)
    pep_emb = np.vstack([pep_map.get(s, np.zeros(320, dtype=np.float32)) for s in pep_seqs])
    rec_emb = np.vstack([rec_map.get(s, np.zeros(320, dtype=np.float32)) for s in rec_seqs])

    ensure_dir(emb_path.parent)
    np.savez_compressed(str(emb_path), pep_emb=pep_emb, rec_emb=rec_emb)
    print(f"Saved ESM-2 embedding cache to {emb_path}.")
    return pep_emb, rec_emb


def main():
    parser = argparse.ArgumentParser(description="Train ESM-2 Dual-Tower + Verified-3D + HADDOCK affinity ensemble")
    default_data = str(get_default_dataset_path() or "pepgroove/data/pdbbind_peptide_affinity_dataset.csv")
    default_output = str(get_default_model_path() or "pepgroove/data/trained_complex_ensemble.joblib")
    default_emb = str(Path(__file__).resolve().parent / "pepgroove" / "data" / "training_esm2_embeddings.npz")
    parser.add_argument("--data", default=default_data, help="Dataset CSV with experimental affinities and features")
    parser.add_argument("--output", default=default_output, help="Output model path")
    parser.add_argument("--embeddings", default=default_emb, help="Cached ESM-2 embeddings .npz path")
    parser.add_argument("--physics-weight", type=float, default=DEFAULT_PHYSICS_BLEND_WEIGHT, help="HADDOCK physics blend weight")
    parser.add_argument("--oof-out", default=None, help="Optional .npz path to save nested outer-fold OOF predictions")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} protein-peptide complexes from {data_path.name}.")

    missing_feats = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing_feats:
        raise ValueError(f"Dataset is missing required features: {missing_feats}")

    X = df[FEATURE_NAMES].values
    y_col = next((c for c in df.columns if c in ("experimental_pkd", "experimental_pKd", "pKd", "pkd")), None)
    if not y_col:
        raise ValueError(f"Could not find pKd column in {data_path.name}")
    y = df[y_col].values

    groups = df["receptor_family"].values if "receptor_family" in df.columns else None
    if "feature_derivation" in df.columns:
        ver3d_mask = (df["feature_derivation"] == "Exact 3D Coordinates (wwPDB Crystallographic)").values
    elif "structure_class" in df.columns:
        ver3d_mask = (df["structure_class"] == "verified_hetero_peptide_3d").values
    else:
        ver3d_mask = None
    pep_emb, rec_emb = _load_or_compute_esm_embeddings(df, Path(args.embeddings))

    pdb_dir = Path(__file__).resolve().parent / "data" / "pdb_cache"
    seq_col = "sequence" if "sequence" in df.columns else ("peptide_sequence" if "peptide_sequence" in df.columns else None)
    seqs = [clean_sequence(str(s)) for s in df[seq_col].fillna("")] if seq_col else None
    assay_types = df["assay_type"].astype(str).str.upper().values if "assay_type" in df.columns else None

    cyc_cov_rows = []
    rec_pkt_rows = []
    for _, row in df.iterrows():
        pid = str(row["pdb_id"]).strip()
        rc = str(row["_receptor_chain"]).strip() if "_receptor_chain" in df.columns and pd.notna(row["_receptor_chain"]) else "A"
        pc = str(row["_peptide_chain"]).strip() if "_peptide_chain" in df.columns and pd.notna(row["_peptide_chain"]) else "B"
        p_found = None
        for cname in (f"{pid.upper()}.pdb", f"{pid.upper()}.cif", f"{pid.lower()}.pdb", f"{pid.lower()}.cif"):
            cand = pdb_dir / cname
            if cand.exists():
                p_found = cand
                break
        if p_found is not None:
            cyc_cov_rows.append(detect_cyclic_and_covalent_flags(p_found, receptor_chain=rc, peptide_chain=pc))
            rec_pkt_rows.append(extract_pocket_signature(p_found, receptor_chain=rc, peptide_chain=pc))
        else:
            cyc_cov_rows.append((0.0, 0.0))
            rec_pkt_rows.append(np.zeros(5, dtype=np.float32))
    cyc_cov = np.asarray(cyc_cov_rows, dtype=float)
    rec_pkt_sig = np.asarray(rec_pkt_rows, dtype=np.float32)
    print(f"Detected {int(cyc_cov[:, 0].sum())} cyclic, {int(cyc_cov[:, 1].sum())} covalent, {int(rec_pkt_sig[:, 4].sum())} 3D-pocket complexes in training set.")

    train_and_evaluate(
        X=X,
        y=y,
        groups=groups,
        out_model_path=Path(args.output),
        pep_emb=pep_emb,
        rec_emb=rec_emb,
        ver3d_mask=ver3d_mask,
        physics_blend_weight=args.physics_weight,
        cyc_cov=cyc_cov,
        oof_out=Path(args.oof_out) if args.oof_out else None,
        seqs=seqs,
        rec_pkt_sig=rec_pkt_sig,
        assay_types=assay_types,
    )


if __name__ == "__main__":
    main()
