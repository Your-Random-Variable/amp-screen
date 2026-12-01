"""
Utility functions for file I/O, sequence parsing, and environment verification.
"""

import sys
import shutil
import re
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional

UNIPROT_REGEX = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$"
)

def is_uniprot_accession(identifier: str) -> bool:
    """Checks if a string matches the standard UniProt accession regex format (e.g. Q9KPW0, P12345)."""
    val = str(identifier).strip().upper()
    if val.startswith("AF:"):
        val = val[3:].strip()
    return bool(UNIPROT_REGEX.match(val))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("amp_screen")

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

AA_3TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M", "DHI": "H", "HIP": "H", "HIE": "H", "HID": "H",
    "CYX": "C", "SEC": "C", "PYL": "K", "NLE": "L", "NVA": "V",
    "PTR": "Y", "SEP": "S", "TPO": "T", "HYP": "P", "MLY": "K",
    "AIB": "A", "ORN": "K", "DPR": "P", "SAR": "G"
}

AA_1TO3 = {v: k for k, v in AA_3TO1.items() if len(k) == 3}

NON_STANDARD_MAP = {
    "U": "C",  # Selenocysteine -> Cys
    "O": "K",  # Pyrrolysine -> Lys
    "B": "D",  # Asp/Asn ambiguity -> Asp
    "Z": "E",  # Glu/Gln ambiguity -> Glu
    "J": "L",  # Leu/Ile ambiguity -> Leu
}

def ensure_dir(path: Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def which_tool(cmd: str) -> str:
    path = shutil.which(cmd)
    if not path:
        # Also check current python's bin directory (e.g. conda env or venv)
        prefix_bin = Path(sys.prefix) / "bin" / cmd
        if prefix_bin.exists() and prefix_bin.is_file():
            return str(prefix_bin)
        raise RuntimeError(f"Required executable '{cmd}' not found in PATH.")
    return path

def clean_sequence(seq: str, allow_unknown: bool = True) -> str:
    """
    Strip whitespace, numbers, map non-standard amino acids, and validate.
    Maps IUPAC non-standard residues with biochemical equivalents:
      U -> C (Sec), O -> K (Pyl), B -> D (Asx), Z -> E (Glx), J -> L (Xle).
    If allow_unknown=False (strict mode), raises ValueError upon encountering 'X'
    or any unknown character. If allow_unknown=True, substitutes an alanine stub ('A')
    and emits an explicit warning to ensure provenance tracking.
    """
    raw_seq = "".join(seq.split()).upper()
    seq_alpha = "".join([c for c in raw_seq if c.isalpha()])
    cleaned = []
    for aa in seq_alpha:
        if aa in VALID_AMINO_ACIDS:
            cleaned.append(aa)
        elif aa in NON_STANDARD_MAP:
            mapped = NON_STANDARD_MAP[aa]
            logger.info(f"Mapping non-standard amino acid '{aa}' -> '{mapped}'.")
            cleaned.append(mapped)
        elif allow_unknown:
            logger.warning(
                f"Unresolved unknown amino acid residue '{aa}' in sequence '{raw_seq}'. "
                "Substituting Alanine ('A') stub for 3D modeling; verify sequence provenance."
            )
            cleaned.append("A")
        else:
            raise ValueError(
                f"Unresolved non-standard or unknown amino acid '{aa}' in peptide sequence '{raw_seq}'. "
                "Set allow_unknown=True to substitute Alanine ('A') stub."
            )
    return "".join(cleaned)

def read_fasta(fasta_path: Path) -> Dict[str, str]:
    """Parse a FASTA file into a dictionary of {id: sequence}."""
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")
    
    records = {}
    current_id = None
    seq_chunks = []
    
    with open(fasta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id:
                    clean_seq = clean_sequence("".join(seq_chunks))
                    if clean_seq:
                        records[current_id] = clean_seq
                current_id = line[1:].split()[0]  # First token of header
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if current_id:
            clean_seq = clean_sequence("".join(seq_chunks))
            if clean_seq:
                records[current_id] = clean_seq
                
    logger.info(f"Loaded {len(records)} peptide sequences from {fasta_path.name}")
    return records


def get_default_model_path() -> Optional[Path]:
    """
    Locates the default trained complex affinity ensemble model (.joblib).
    Checks package data directory first (for installed wheels), then parent repo data directory.
    """
    # 1. Check inside package data (installed wheel location: amp_screen/data/)
    pkg_data = Path(__file__).resolve().parent / "data" / "trained_complex_ensemble.joblib"
    if pkg_data.exists():
        return pkg_data

    # 2. Check importlib.resources (Python 3.9+)
    try:
        import importlib.resources as pkg_resources
        ref = pkg_resources.files("amp_screen").joinpath("data", "trained_complex_ensemble.joblib")
        if ref.is_file():
            return Path(str(ref))
    except Exception:
        pass

    # 3. Check root repository data/ (editable install / source checkout)
    repo_data = Path(__file__).resolve().parent.parent / "data" / "trained_complex_ensemble.joblib"
    if repo_data.exists():
        return repo_data

    return None


def get_default_dataset_path() -> Optional[Path]:
    """
    Locates the 1,451 complex PDBbind affinity dataset CSV.
    Checks package data directory first (for installed wheels), then parent repo data directory.
    """
    pkg_csv = Path(__file__).resolve().parent / "data" / "pdbbind_peptide_affinity_dataset.csv"
    if pkg_csv.exists():
        return pkg_csv

    try:
        import importlib.resources as pkg_resources
        ref = pkg_resources.files("amp_screen").joinpath("data", "pdbbind_peptide_affinity_dataset.csv")
        if ref.is_file():
            return Path(str(ref))
    except Exception:
        pass

    repo_csv = Path(__file__).resolve().parent.parent / "data" / "pdbbind_peptide_affinity_dataset.csv"
    if repo_csv.exists():
        return repo_csv

    return None


def get_default_manifest_path() -> Optional[Path]:
    """
    Locates the 1,451 complex source manifest CSV with row-level provenance and citations.
    Checks package data directory first (for installed wheels), then parent repo data directory.
    """
    pkg_manifest = Path(__file__).resolve().parent / "data" / "training_set_source_manifest.csv"
    if pkg_manifest.exists():
        return pkg_manifest

    try:
        import importlib.resources as pkg_resources
        ref = pkg_resources.files("amp_screen").joinpath("data", "training_set_source_manifest.csv")
        if ref.is_file():
            return Path(str(ref))
    except Exception:
        pass

    repo_manifest = Path(__file__).resolve().parent.parent / "data" / "training_set_source_manifest.csv"
    if repo_manifest.exists():
        return repo_manifest

    return None
