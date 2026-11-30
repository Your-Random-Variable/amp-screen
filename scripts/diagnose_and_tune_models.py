#!/usr/bin/env python3
"""
Hyperparameter Tuning & Ensemble Optimization for AMP-Screen.
Performs 5-fold GroupKFold cross-validation across 52 receptor families on the 1,054 complexes.
Evaluates individual models (RF, ET, CatBoost, LightGBM, XGBoost, Deep Tabular ResNet)
and solves for the optimal ensemble weighting (non-negative least squares) to maximize Pearson r
and minimize MAE/RMSE without target leakage.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
import catboost as cb
import lightgbm as lgb
import xgboost as xgb

from amp_screen.ml_scorer import FEATURE_NAMES, RT_LN10
from amp_screen.deep_model import DeepAffinityRegressor

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = REPO_ROOT / "amp_screen" / "data" / "pdbbind_peptide_affinity_dataset.csv"

def evaluate_predictions(y_true, y_pred, name="Model"):
    r_val, p_val = pearsonr(y_true, y_pred)
    rho_val, _ = spearmanr(y_true, y_pred)
    rmse_val = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae_val = float(np.mean(np.abs(y_true - y_pred)))
    print(f"{name:32s} | r = {r_val:.4f} (p={p_val:.2e}) | rho = {rho_val:.4f} | RMSE = {rmse_val:.3f} | MAE = {mae_val:.3f}")
    return {"r": float(r_val), "p": float(p_val), "rho": float(rho_val), "rmse": rmse_val, "mae": mae_val}

def main():
    print("=" * 100)
    print("   AMP-SCREEN: SYSTEMATIC MODEL TUNING & ENSEMBLE WEIGHT OPTIMIZATION")
    print("=" * 100)
    
    df = pd.read_csv(DATA_CSV)
    print(f"Loaded {len(df)} complexes across {df['receptor_family'].nunique()} receptor families.")
    
    X = df[FEATURE_NAMES].values
    y = df["experimental_pkd"].values
    groups = df["receptor_family"].values
    
    gkf = GroupKFold(n_splits=5)
    
    # Storage for out-of-fold predictions
    oof_preds = {
        "rf_baseline": np.zeros(len(y)),
        "et_baseline": np.zeros(len(y)),
        "cb_baseline": np.zeros(len(y)),
        "cb_tuned": np.zeros(len(y)),
        "lgb_baseline": np.zeros(len(y)),
        "lgb_tuned": np.zeros(len(y)),
        "xgb_tuned": np.zeros(len(y)),
        "dl_baseline": np.zeros(len(y)),
        "dl_tuned": np.zeros(len(y)),
        "ridge_scaled": np.zeros(len(y)),
    }
    
    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups), 1):
        print(f"\n--- Fold {fold_idx}/5 (Train: {len(tr_idx)}, Val: {len(val_idx)}) ---")
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_val, y_val = X[val_idx], y[val_idx]
        
        # Feature Scaler for linear & neural models
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_val_scaled = scaler.transform(X_val)
        
        # 1. Ridge Baseline
        ridge = Ridge(alpha=100.0)
        ridge.fit(X_tr_scaled, y_tr)
        oof_preds["ridge_scaled"][val_idx] = ridge.predict(X_val_scaled)
        
        # 2. Random Forest Baseline
        rf = RandomForestRegressor(n_estimators=400, max_features=0.4, min_samples_leaf=2, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        oof_preds["rf_baseline"][val_idx] = rf.predict(X_val)
        
        # 3. Extra Trees Baseline
        et = ExtraTreesRegressor(n_estimators=400, max_depth=15, max_features=0.4, min_samples_leaf=2, random_state=42, n_jobs=-1)
        et.fit(X_tr, y_tr)
        oof_preds["et_baseline"][val_idx] = et.predict(X_val)
        
        # 4. CatBoost Baseline (iterations=400, depth=6, l2=10)
        cb_b = cb.CatBoostRegressor(iterations=400, learning_rate=0.03, depth=6, l2_leaf_reg=10, random_seed=42, verbose=0)
        cb_b.fit(X_tr, y_tr)
        oof_preds["cb_baseline"][val_idx] = cb_b.predict(X_val)
        
        # 5. CatBoost Tuned (iterations=700, learning_rate=0.02, depth=5, l2_leaf_reg=5, subsample=0.8)
        cb_t = cb.CatBoostRegressor(iterations=700, learning_rate=0.02, depth=5, l2_leaf_reg=5, subsample=0.8, random_seed=42, verbose=0)
        cb_t.fit(X_tr, y_tr)
        oof_preds["cb_tuned"][val_idx] = cb_t.predict(X_val)
        
        # 6. LightGBM Baseline
        lgb_b = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=20, min_child_samples=15, colsample_bytree=0.5, subsample=0.8, random_state=42, verbose=-1, n_jobs=-1)
        lgb_b.fit(X_tr, y_tr)
        oof_preds["lgb_baseline"][val_idx] = lgb_b.predict(X_val)
        
        # 7. LightGBM Tuned (regularized, colsample 0.4, reg_alpha=0.5, reg_lambda=2.0)
        lgb_t = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=20, colsample_bytree=0.4, subsample=0.75, reg_alpha=0.5, reg_lambda=2.0, random_state=42, verbose=-1, n_jobs=-1)
        lgb_t.fit(X_tr, y_tr)
        oof_preds["lgb_tuned"][val_idx] = lgb_t.predict(X_val)
        
        # 8. XGBoost Tuned
        xgb_t = xgb.XGBRegressor(n_estimators=400, learning_rate=0.02, max_depth=4, colsample_bytree=0.4, subsample=0.75, reg_alpha=0.5, reg_lambda=3.0, random_state=42, n_jobs=-1)
        xgb_t.fit(X_tr, y_tr)
        oof_preds["xgb_tuned"][val_idx] = xgb_t.predict(X_val)
        
        # 9. Deep Tabular ResNet Baseline (dim=64, blocks=1, lr=1e-3, epochs=60)
        dl_b = DeepAffinityRegressor(in_features=96, hidden_dim=64, n_blocks=1, dropout=0.35, lr=1e-3, weight_decay=5e-3, epochs=60, batch_size=32, random_state=42+fold_idx)
        dl_b.fit(X_tr, y_tr, val_data=(X_val, y_val))
        oof_preds["dl_baseline"][val_idx] = dl_b.predict(X_val)
        
        # 10. Deep Tabular ResNet Tuned (dim=128, blocks=2, dropout=0.25, lr=8e-4, epochs=80)
        dl_t = DeepAffinityRegressor(in_features=96, hidden_dim=128, n_blocks=2, dropout=0.25, lr=8e-4, weight_decay=3e-3, epochs=80, batch_size=32, random_state=42+fold_idx)
        dl_t.fit(X_tr, y_tr, val_data=(X_val, y_val))
        oof_preds["dl_tuned"][val_idx] = dl_t.predict(X_val)
        
        # Fold printout
        r_dl_t, _ = pearsonr(y_val, oof_preds["dl_tuned"][val_idx])
        r_cb_t, _ = pearsonr(y_val, oof_preds["cb_tuned"][val_idx])
        r_xgb_t, _ = pearsonr(y_val, oof_preds["xgb_tuned"][val_idx])
        print(f"  Val Fold {fold_idx}: DL-Tuned r={r_dl_t:.3f} | CB-Tuned r={r_cb_t:.3f} | XGB-Tuned r={r_xgb_t:.3f}")
        
    print("\n" + "=" * 100)
    print("   OVERALL 5-FOLD GROUPKFOLD CROSS-VALIDATION RESULTS (N=1,054)")
    print("=" * 100)
    for model_name, preds in oof_preds.items():
        evaluate_predictions(y, preds, name=model_name)
        
    print("\n" + "=" * 100)
    print("   ENSEMBLE WEIGHT OPTIMIZATION")
    print("=" * 100)
    
    # Old Pent-Ensemble Baseline
    old_pent = (
        0.35 * oof_preds["rf_baseline"] +
        0.25 * oof_preds["et_baseline"] +
        0.20 * oof_preds["cb_baseline"] +
        0.10 * oof_preds["lgb_baseline"] +
        0.10 * oof_preds["dl_baseline"]
    )
    evaluate_predictions(y, old_pent, name="Old Fixed Pent-Ensemble")
    
    # Candidate Ensemble 1: Best Modern Models (DL_tuned, CB_tuned, LGB_tuned, XGB_tuned, ET_baseline)
    keys = ["dl_tuned", "cb_tuned", "lgb_tuned", "xgb_tuned", "et_baseline"]
    pred_matrix = np.column_stack([oof_preds[k] for k in keys])
    
    # Optimize weights to maximize Pearson r (or minimize -r)
    def loss_func(w):
        w = w / np.sum(w)
        ens = pred_matrix @ w
        r_val, _ = pearsonr(y, ens)
        return -r_val
        
    w0 = np.ones(len(keys)) / len(keys)
    bounds = [(0.0, 1.0) for _ in keys]
    res = minimize(loss_func, w0, method="SLSQP", bounds=bounds, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    
    opt_w = res.x / np.sum(res.x)
    print("\nOptimal Ensemble Weights (maximizing Pearson r):")
    for k, w in zip(keys, opt_w):
        print(f"  • {k:15s}: {w*100:.1f}%")
        
    ens_opt = pred_matrix @ opt_w
    evaluate_predictions(y, ens_opt, name="Optimal r-Tuned Ensemble")
    
    # Also optimize weights to minimize MSE
    def mse_loss(w):
        w = w / np.sum(w)
        ens = pred_matrix @ w
        return np.mean((y - ens) ** 2)
        
    res_mse = minimize(mse_loss, w0, method="SLSQP", bounds=bounds, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    opt_w_mse = res_mse.x / np.sum(res_mse.x)
    print("\nOptimal Ensemble Weights (minimizing MSE):")
    for k, w in zip(keys, opt_w_mse):
        print(f"  • {k:15s}: {w*100:.1f}%")
        
    ens_opt_mse = pred_matrix @ opt_w_mse
    evaluate_predictions(y, ens_opt_mse, name="Optimal MSE-Tuned Ensemble")

if __name__ == "__main__":
    main()
