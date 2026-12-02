"""
Contrastive Specificity & Within-Family Ranking Module.
======================================================
Provides modular biophysical and lightweight neural heads trained strictly inside
receptor-family-disjoint cross-validation folds:
  1. `LinearCLIPMatcher`: Family-Masked InfoNCE bilinear cosine projection matching
     ESM-2 peptide and receptor embeddings across unseen target families.
  2. `SeqOrderNet`: Sequence-order BiGRU + 1D-CNN discriminating biologically ordered
     peptide binders from composition-matched scrambled decoys.
  3. `extract_pocket_signature` + `build_pocket_comp_matrix`: Biochemical
     complementarity features between peptide and 3D receptor pocket lining.
  4. `extract_sequence_order_features`: 47D periodic autocorrelation, N/C polarity
     asymmetry, linear motif indicators, and 36-bin coarse dipeptide transitions.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gemmi
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
import catboost as cb
import lightgbm as lgb

AA_IDX: Dict[str, int] = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
KD_SCALE: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHG_MAP: Dict[str, float] = {"R": 1.0, "K": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
AROM_SET = set("FWYH")
HYD_SET = set("AILMFWV")
REC_HYD_RES = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO", "TYR"}
REC_POS_RES = {"ARG", "LYS", "HIS"}
REC_NEG_RES = {"ASP", "GLU"}
REC_AROM_RES = {"PHE", "TRP", "TYR"}
REC_POLAR_RES = {"SER", "THR", "ASN", "GLN", "HIS", "CYS"}


def encode_sequence_tokens(seqs: Sequence[str], max_len: int = 36) -> np.ndarray:
    """Encodes amino acid sequences as padded 1..20 integer arrays for SeqOrderNet."""
    arr = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(str(s)[:max_len]):
            arr[i, j] = AA_IDX.get(ch.upper(), 0)
    return arr


def extract_sequence_order_features(seqs: Sequence[str]) -> np.ndarray:
    """Extracts 47D sequence-order, periodicity, motif, and dipeptide transition descriptors."""
    def _cls(c: str) -> int:
        if c in "AILMV":
            return 0
        if c in "FWY":
            return 1
        if c in "KR":
            return 2
        if c in "DE":
            return 3
        if c in "PG":
            return 4
        return 5

    out = []
    for raw in seqs:
        s = "".join(c for c in str(raw).upper() if c in AA_IDX)
        L = max(1, len(s))
        kd = np.array([KD_SCALE.get(c, 0.0) for c in s], dtype=float) if s else np.zeros(1)
        cg = np.array([CHG_MAP.get(c, 0.0) for c in s], dtype=float) if s else np.zeros(1)
        half = max(1, L // 2)
        n_kd = float(np.mean(kd[:half]))
        c_kd = float(np.mean(kd[half:])) if L > 1 else n_kd
        n_cg = float(np.mean(cg[:half]))
        c_cg = float(np.mean(cg[half:])) if L > 1 else n_cg
        ac1 = float(np.mean(kd[:-1] * kd[1:])) if L > 1 else 0.0
        ac2 = float(np.mean(kd[:-2] * kd[2:])) if L > 2 else 0.0
        ac3 = float(np.mean(kd[:-3] * kd[3:])) if L > 3 else 0.0
        trans = sum(1 for i in range(L - 1) if (s[i] in HYD_SET) != (s[i + 1] in HYD_SET)) / max(1, L - 1) if L > 1 else 0.0
        win3 = max((sum(kd[i : i + 3]) for i in range(max(1, L - 2))), default=float(kd.sum())) / 3.0
        has_pxxp = float(any(s[i] == "P" and s[i + 3] == "P" for i in range(max(0, L - 3))))
        has_xp = float(any(s[i] == "P" and s[i + 1] in AROM_SET for i in range(max(0, L - 1))))
        cterm_hyd = float(len(s) > 0 and (s[-1] in HYD_SET or s[-1] in AROM_SET))
        nterm_pos = float(len(s) > 0 and s[0] in ("R", "K"))
        dp = np.zeros(36, dtype=float)
        for i in range(max(0, len(s) - 1)):
            dp[_cls(s[i]) * 6 + _cls(s[i + 1])] += 1.0 / max(1, len(s) - 1)
        out.append(
            np.concatenate([
                [n_kd - c_kd, n_cg - c_cg, ac1, ac2, ac3, trans, win3, has_pxxp, has_xp, cterm_hyd, nterm_pos],
                dp,
            ])
        )
    return np.asarray(out, dtype=float)


def extract_pocket_signature(
    pdb_path: Path,
    receptor_chain: str = "A",
    peptide_chain: str = "B",
    cutoff: float = 6.0,
) -> np.ndarray:
    """Returns 5D receptor pocket lining profile [charge, hydro, arom, polar, has_3d]."""
    try:
        st = gemmi.read_structure(str(pdb_path))
        if len(st) == 0:
            return np.zeros(5, dtype=np.float32)
        ch_r = st[0].find_chain(receptor_chain) if receptor_chain else st[0][0]
        ch_p = st[0].find_chain(peptide_chain) if peptide_chain else st[0][-1]
        if ch_r is None or ch_p is None:
            return np.zeros(5, dtype=np.float32)
        ppts = np.array([[a.pos.x, a.pos.y, a.pos.z] for res in ch_p if not res.is_water() for a in res if a.element.name != "H"])
        if len(ppts) == 0:
            return np.zeros(5, dtype=np.float32)
        lining: List[str] = []
        for res in ch_r:
            if res.is_water():
                continue
            rpts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"])
            if len(rpts) and float(np.min(np.linalg.norm(rpts[:, None, :] - ppts[None, :, :], axis=2))) <= cutoff:
                lining.append(res.name.upper())
        if not lining:
            return np.zeros(5, dtype=np.float32)
        n = float(len(lining))
        return np.array([
            (sum(x in REC_POS_RES for x in lining) - sum(x in REC_NEG_RES for x in lining)) / n,
            sum(x in REC_HYD_RES for x in lining) / n,
            sum(x in REC_AROM_RES for x in lining) / n,
            sum(x in REC_POLAR_RES for x in lining) / n,
            1.0,
        ], dtype=np.float32)
    except Exception:
        return np.zeros(5, dtype=np.float32)


def build_pocket_comp_matrix(seqs: Sequence[str], rec_pkt_sig: np.ndarray) -> np.ndarray:
    """Builds 8D peptide–pocket electrostatic and hydrophobic complementarity matrix."""
    pep_chg = np.array([(s.count("R") + s.count("K") - s.count("D") - s.count("E")) / max(1, len(s)) for s in seqs], dtype=np.float32)
    pep_hyd = np.array([sum(c in "AVILMFWPY" for c in s) / max(1, len(s)) for s in seqs], dtype=np.float32)
    return np.column_stack([
        -pep_chg * rec_pkt_sig[:, 0],
        pep_hyd * rec_pkt_sig[:, 1],
        pep_chg,
        pep_hyd,
        rec_pkt_sig[:, :4],
    ])


class LinearCLIPMatcher(nn.Module):
    """Regularized bilinear projection mapping peptide and receptor ESM-2 embeddings into shared space."""

    def __init__(self, d_in: int = 320, d_proj: int = 32):
        super().__init__()
        self.wp = nn.Linear(d_in, d_proj, bias=False)
        self.wr = nn.Linear(d_in, d_proj, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def forward(self, p: torch.Tensor, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return F.normalize(self.wp(p), dim=-1), F.normalize(self.wr(r), dim=-1)


class SeqOrderNet(nn.Module):
    """Sequence-order BiGRU + 1D-CNN scoring native peptide order vs scrambled permutations."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(21, 16, padding_idx=0)
        self.gru = nn.GRU(16, 24, batch_first=True, bidirectional=True)
        self.c3 = nn.Conv1d(16, 24, 3, padding=1)
        self.head = nn.Sequential(nn.Linear(48 * 2 + 24 * 2, 48), nn.GELU(), nn.Dropout(0.3), nn.Linear(48, 1))

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        mask = (tok > 0).float()
        x = self.emb(tok)
        g, _ = self.gru(x)
        gm = (g * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)
        gx = (g + (1.0 - mask.unsqueeze(-1)) * (-1e4)).max(1)[0]
        c = F.gelu(self.c3(x.transpose(1, 2))) * mask.unsqueeze(1)
        cm = c.sum(2) / mask.sum(1, keepdim=True).clamp(min=1.0)
        cx = c.max(2)[0]
        return self.head(torch.cat([gm, gx, cm, cx], dim=-1)).squeeze(-1)


def fit_specificity_bundle(
    seqs_tr: Sequence[str],
    pep_emb_tr: np.ndarray,
    rec_emb_tr: np.ndarray,
    groups_tr: np.ndarray,
    rec_pkt_sig_tr: np.ndarray,
    seed: int = 42,
    epochs: int = 70,
) -> Dict[str, Any]:
    """Fits LinearCLIP, SeqOrderNet, and PocketComp strictly on training-fold arrays."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    sp = StandardScaler().fit(pep_emb_tr)
    sr = StandardScaler().fit(rec_emb_tr)
    p_tr = torch.tensor(sp.transform(pep_emb_tr), dtype=torch.float32)
    r_tr = torch.tensor(sr.transform(rec_emb_tr), dtype=torch.float32)
    tn_tr = torch.tensor(encode_sequence_tokens(seqs_tr), dtype=torch.long)

    uniq_g = {g: gi for gi, g in enumerate(np.unique(groups_tr))}
    gid_tr = torch.tensor([uniq_g[g] for g in groups_tr], dtype=torch.long)

    clip_m = LinearCLIPMatcher(pep_emb_tr.shape[1], 32)
    ord_m = SeqOrderNet()
    opt_c = torch.optim.AdamW(clip_m.parameters(), lr=3e-3, weight_decay=0.1)
    opt_o = torch.optim.AdamW(ord_m.parameters(), lr=3e-3, weight_decay=1e-2)

    for _ in range(epochs):
        clip_m.train()
        ord_m.train()
        perm = rng.permutation(len(seqs_tr))
        for s0 in range(0, len(seqs_tr), 128):
            ix = perm[s0 : s0 + 128]
            if len(ix) < 8:
                continue
            up, vr = clip_m(p_tr[ix], r_tr[ix])
            sim = clip_m.logit_scale.exp().clamp(max=20.0) * torch.matmul(vr, up.T)
            gb = gid_tr[ix]
            sf = gb[:, None] == gb[None, :]
            sf.fill_diagonal_(False)
            sm = sim.masked_fill(sf, -1e4)
            lb = torch.arange(len(ix))
            lc = 0.5 * (F.cross_entropy(sm, lb) + F.cross_entropy(sm.T, lb))
            opt_c.zero_grad()
            lc.backward()
            opt_c.step()

            ts_dyn = tn_tr[ix].clone()
            for k in range(len(ix)):
                L = int((ts_dyn[k] > 0).sum().item())
                if L > 1:
                    ts_dyn[k, :L] = ts_dyn[k, torch.randperm(L)]
            lp, ln = ord_m(tn_tr[ix]), ord_m(ts_dyn)
            lo = F.binary_cross_entropy_with_logits(
                torch.cat([lp, ln]),
                torch.cat([torch.ones_like(lp), torch.zeros_like(ln)]),
            )
            opt_o.zero_grad()
            lo.backward()
            opt_o.step()

    # Pocket complementarity classifier on training Exact-3D entries
    pkt_clf = None
    ex_idx = np.where(rec_pkt_sig_tr[:, 4] > 0.5)[0]
    if len(ex_idx) >= 30:
        seqs_arr = np.asarray(list(seqs_tr))
        neg_perm = rng.permutation(len(ex_idx))
        Xp = np.vstack([
            build_pocket_comp_matrix(seqs_arr[ex_idx], rec_pkt_sig_tr[ex_idx]),
            build_pocket_comp_matrix(seqs_arr[ex_idx[neg_perm]], rec_pkt_sig_tr[ex_idx]),
        ])
        yp = np.concatenate([np.ones(len(ex_idx)), np.zeros(len(ex_idx))])
        pkt_clf = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=7,
            min_child_samples=20, random_state=seed, verbose=-1,
        ).fit(Xp, yp)

    return {
        "sp_pep": sp,
        "sp_rec": sr,
        "clip_state": {k: v.cpu() for k, v in clip_m.state_dict().items()},
        "ord_state": {k: v.cpu() for k, v in ord_m.state_dict().items()},
        "d_emb": int(pep_emb_tr.shape[1]),
        "pkt_clf": pkt_clf,
    }


def predict_specificity_bundle(
    bundle: Dict[str, Any],
    seqs: Sequence[str],
    pep_emb: np.ndarray,
    rec_emb: np.ndarray,
    rec_pkt_sig: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Predicts cross-target and sequence-order specificity probabilities cleanly."""
    clip_m = LinearCLIPMatcher(bundle["d_emb"], 32)
    clip_m.load_state_dict(bundle["clip_state"])
    clip_m.eval()

    ord_m = SeqOrderNet()
    ord_m.load_state_dict(bundle["ord_state"])
    ord_m.eval()

    with torch.no_grad():
        p_t = torch.tensor(bundle["sp_pep"].transform(pep_emb), dtype=torch.float32)
        r_t = torch.tensor(bundle["sp_rec"].transform(rec_emb), dtype=torch.float32)
        up, vr = clip_m(p_t, r_t)
        clip_cos = torch.sum(up * vr, dim=-1).numpy()
        p_clip = torch.sigmoid(4.0 * torch.tensor(clip_cos)).numpy()
        tok = torch.tensor(encode_sequence_tokens(seqs), dtype=torch.long)
        p_ord = torch.sigmoid(ord_m(tok)).numpy()

    p_target = p_clip.copy()
    if bundle.get("pkt_clf") is not None and rec_pkt_sig is not None:
        has_3d = rec_pkt_sig[:, 4] > 0.5
        if np.any(has_3d):
            Xp = build_pocket_comp_matrix(np.asarray(list(seqs))[has_3d], rec_pkt_sig[has_3d])
            p_pkt = bundle["pkt_clf"].predict_proba(Xp)[:, 1]
            p_target[has_3d] = 0.65 * p_clip[has_3d] + 0.35 * p_pkt

    binder_prob = np.clip(0.55 * p_target + 0.45 * p_ord, 0.0, 1.0)
    return {
        "clip_cos": clip_cos,
        "p_target": p_target,
        "p_order": p_ord,
        "binder_probability": binder_prob,
    }


def fit_within_family_head(
    X_seq_tr: np.ndarray,
    seqs_tr: Sequence[str],
    z_pep_tr: np.ndarray,
    z_rec_tr: np.ndarray,
    y_pkd_tr: np.ndarray,
    groups_tr: np.ndarray,
    seed: int = 42,
) -> Optional[cb.CatBoostRegressor]:
    """Fits a within-family residual ranker on family-demeaned pKd differences."""
    s_tr = pd.Series(y_pkd_tr).groupby(groups_tr)
    fam_means = s_tr.transform("mean").values
    fam_cnts = s_tr.transform("count").values
    keep = fam_cnts >= 2
    if int(np.sum(keep)) < 25:
        return None
    y_res = y_pkd_tr[keep] - fam_means[keep]
    ord_f = extract_sequence_order_features(np.asarray(list(seqs_tr))[keep])
    X_wf = np.hstack([X_seq_tr[keep], ord_f, z_pep_tr[keep], z_pep_tr[keep] * z_rec_tr[keep]])
    model = cb.CatBoostRegressor(
        iterations=400, learning_rate=0.025, depth=4,
        l2_leaf_reg=10, random_seed=seed, verbose=0,
    )
    model.fit(X_wf, y_res)
    return model
