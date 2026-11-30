"""
ESM-2 Protein Language Model Embedding Utility for AMP-Screen.
Computes sequence-level 320-dimensional ESM-2 representations (facebook/esm2_t6_8M_UR50D)
for both peptides and target receptors with in-memory LRU caching and graceful
offline/fallback handling.
"""

from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Dict
import numpy as np
import gemmi

from amp_screen.utils import AA_3TO1, logger

ESM_MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
ESM_EMBEDDING_DIM = 320

EXT_AA_3TO1 = dict(AA_3TO1)
EXT_AA_3TO1.update({
    "PTR": "Y", "SEP": "S", "TPO": "T",
    "MSE": "M", "KCX": "K", "CSO": "C"
})

_TOKENIZER = None
_MODEL = None
_LOAD_FAILED = False


def _get_esm_model():
    """Lazy-loads ESM-2 8M model and tokenizer as a process singleton."""
    global _TOKENIZER, _MODEL, _LOAD_FAILED
    if _MODEL is not None and _TOKENIZER is not None:
        return _TOKENIZER, _MODEL
    if _LOAD_FAILED:
        return None, None
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel

        # Prefer local HF cache first to avoid slow network checks on repeated runs
        try:
            _TOKENIZER = AutoTokenizer.from_pretrained(ESM_MODEL_NAME, local_files_only=True)
            _MODEL = AutoModel.from_pretrained(ESM_MODEL_NAME, local_files_only=True)
        except Exception:
            _TOKENIZER = AutoTokenizer.from_pretrained(ESM_MODEL_NAME)
            _MODEL = AutoModel.from_pretrained(ESM_MODEL_NAME)
        _MODEL.eval()
        return _TOKENIZER, _MODEL
    except Exception as exc:
        _LOAD_FAILED = True
        logger.warning(f"ESM-2 model ({ESM_MODEL_NAME}) unavailable ({exc}); falling back cleanly.")
        return None, None


def extract_receptor_sequence(pdb_path: Path, receptor_chain: str = "A") -> str:
    """Extracts the receptor amino acid sequence from a PDB/mmCIF structure."""
    pdb_path = Path(pdb_path)
    if not pdb_path.exists():
        return ""
    try:
        st = gemmi.read_structure(str(pdb_path))
        if len(st) == 0:
            return ""
        c_seqs = {}
        for c in st[0]:
            s = "".join(
                EXT_AA_3TO1.get(res.name.upper(), "")
                for res in c if res.name.upper() in EXT_AA_3TO1
            )
            if len(s) >= 3:
                c_seqs[c.name] = s
        if not c_seqs:
            return ""
        if receptor_chain and receptor_chain in c_seqs:
            return c_seqs[receptor_chain]
        return max(c_seqs.values(), key=len)
    except Exception:
        return ""


@lru_cache(maxsize=4096)
def embed_sequence_cached(sequence: str, max_len: int = 512) -> Optional[np.ndarray]:
    """
    Embeds a single protein or peptide sequence into a 320D mean-pooled ESM-2 vector.
    Cached in memory so screening thousands of peptides against one receptor only embeds
    the receptor once.
    """
    seq = "".join(c for c in str(sequence).strip().upper() if c.isalpha())
    if not seq:
        return None
    tok, model = _get_esm_model()
    if tok is None or model is None:
        return None

    import torch
    with torch.no_grad():
        inp = tok([seq], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        out = model(**inp).last_hidden_state
        mask = inp["attention_mask"].clone()
        length = int(mask.sum(dim=1)[0])
        mask[0, 0] = 0
        if length > 1:
            mask[0, length - 1] = 0
        mask_f = mask.unsqueeze(-1).float()
        pooled = (out * mask_f).sum(dim=1) / torch.clamp(mask_f.sum(dim=1), min=1.0)
        return pooled[0].cpu().numpy().astype(np.float32)


def embed_sequences_batch(
    sequences: Sequence[str],
    batch_size: int = 32,
    max_len: int = 512
) -> Dict[str, np.ndarray]:
    """Batch-embeds unique sequences into a mapping {clean_seq: 320D float32 array}."""
    clean_uniq = sorted({
        "".join(c for c in str(s).strip().upper() if c.isalpha())
        for s in sequences
        if s and any(c.isalpha() for c in str(s))
    }, key=len)
    if not clean_uniq:
        return {}

    tok, model = _get_esm_model()
    if tok is None or model is None:
        return {}

    import torch
    emb_map: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i in range(0, len(clean_uniq), batch_size):
            batch = clean_uniq[i:i + batch_size]
            inp = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            out = model(**inp).last_hidden_state
            mask = inp["attention_mask"].clone()
            lengths = mask.sum(dim=1)
            for row_idx, length in enumerate(lengths):
                mask[row_idx, 0] = 0
                if length > 1:
                    mask[row_idx, length - 1] = 0
            mask_f = mask.unsqueeze(-1).float()
            pooled = (out * mask_f).sum(dim=1) / torch.clamp(mask_f.sum(dim=1), min=1.0)
            arr = pooled.cpu().numpy().astype(np.float32)
            for s, vec in zip(batch, arr):
                emb_map[s] = vec
    return emb_map
