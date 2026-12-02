"""
Target Protein Receptor Preparation Module.
Cleans receptor PDB, computes binding site grid box, and detects surface cavities.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gemmi
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from pepgroove.utils import logger, ensure_dir, which_tool


def clean_receptor_pdb(
    input_pdb: Path,
    cleaned_pdb: Path,
    remove_hetero: bool = True,
    receptor_chain: Optional[str] = None
) -> Path:
    """
    Cleans target receptor PDB using gemmi:
    - Removes water molecules (HOH, WAT, DOD).
    - Optionally removes non-protein heteroatoms / crystallographic artifacts.
    - If receptor_chain is specified, isolates the requested receptor chain (stripping co-crystal ligands/peptides).
    - Preserves standard amino acid residues.
    """
    input_pdb = Path(input_pdb)
    cleaned_pdb = Path(cleaned_pdb)
    ensure_dir(cleaned_pdb.parent)

    doc = gemmi.read_structure(str(input_pdb))
    doc.setup_entities()
    
    MODIFIED_AMINO_ACIDS = {
        "MSE", "SEP", "TPO", "PTR", "CME", "CSO", "CSD", "KCX", "LLP", "PCA", "HYP"
    }
    
    try:
        if remove_hetero:
            doc.remove_ligands_and_waters()
        else:
            doc.remove_waters()
    except Exception:
        # Fallback manual cleaning of crystallographic waters and non-standard heteroatoms
        for model in doc:
            for chain in model:
                to_remove = []
                for i, res in enumerate(chain):
                    if res.name.upper() in ["HOH", "WAT", "DOD", "H2O", "TIP3"]:
                        to_remove.append(i)
                    elif remove_hetero and res.het_flag == 'H' and res.name.upper() not in MODIFIED_AMINO_ACIDS:
                        to_remove.append(i)
                for i in reversed(to_remove):
                    del chain[i]

    # If specific receptor chain requested, filter out extraneous chains
    if receptor_chain:
        available_chains = {chain.name for model in doc for chain in model}
        if receptor_chain not in available_chains:
            raise ValueError(
                f"Requested receptor chain '{receptor_chain}' not found in {input_pdb.name}. "
                f"Available chains: {sorted(list(available_chains))}"
            )
        for model in doc:
            chains_to_del = [chain.name for chain in model if chain.name != receptor_chain]
            for c_name in chains_to_del:
                model.remove_chain(c_name)
    
    doc.write_minimal_pdb(str(cleaned_pdb))
    logger.info(f"Cleaned receptor saved to {cleaned_pdb.name}")
    return cleaned_pdb


HYDROPHOBIC_RESIDUES = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR"}
AROMATIC_RESIDUES = {"PHE", "TRP", "TYR", "HIS"}

_DIRS26 = np.array(
    [
        [dx, dy, dz] / np.linalg.norm([dx, dy, dz])
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ],
    dtype=np.float32,
)
_PAIRS13 = [
    (i, next(j for j in range(i + 1, 26) if float(np.dot(_DIRS26[i], _DIRS26[j])) < -0.99))
    for i in range(26)
    if not any(float(np.dot(_DIRS26[i], _DIRS26[k])) < -0.99 for k in range(i))
]


def detect_surface_cavities(
    pdb_path: Path,
    max_pockets: int = 5,
    min_points: int = 8,
    padding: float = 8.0,
    min_pocket_distance: float = 8.0
) -> List[Dict[str, Any]]:
    """
    Detects and profiles solvent-exposed peptide-binding grooves and surface pockets:
    1. Extracts receptor heavy atoms and generates a 3D probe grid (1.8 Å spacing).
    2. Performs a 3D bounding-box exterior bulk-solvent flood-fill (d >= 2.1 Å) to
       eliminate completely sealed internal voids that cannot bind an exogenous peptide.
    3. Evaluates vectorized 26-ray (13-axis) LIGSITE directional concavity together with
       unobstructed bulk-solvent mouth openness out to 12.2 Å.
    4. Clusters concave surface voxels with DBSCAN and ranks grooves by volume,
       concavity, hydrophobicity, aromatic hotspot density, and core-cleft centrality.
    5. Filters for spatially distinct pockets (center distance >= min_pocket_distance).
    """
    pdb_path = Path(pdb_path)
    if not pdb_path.exists():
        raise FileNotFoundError(f"Receptor PDB not found for cavity detection: {pdb_path}")

    st = gemmi.read_structure(str(pdb_path))
    coords = []
    res_id_map = []
    res_name_map = []

    model = st[0]
    for chain in model:
        for res in chain:
            if res.name.upper() in ("HOH", "WAT", "TIP3", "SOL", "DOD"):
                continue
            for atom in res:
                if atom.element.name != "H":
                    coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
                    res_id_map.append(f"{chain.name}:{res.seqid.num}")
                    res_name_map.append(f"{chain.name}:{res.seqid.num}:{res.name}")

    if not coords:
        return []

    prot_coords = np.array(coords, dtype=np.float32)
    com = prot_coords.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((prot_coords - com) ** 2, axis=1))))
    tree = cKDTree(prot_coords)

    spacing = 1.8
    min_c = prot_coords.min(axis=0) - 3.6
    max_c = prot_coords.max(axis=0) + 3.6
    gx = np.arange(min_c[0], max_c[0], spacing)
    gy = np.arange(min_c[1], max_c[1], spacing)
    gz = np.arange(min_c[2], max_c[2], spacing)
    grid_pts = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)

    # 1. Distance filter + bulk-solvent exterior flood-fill (removes internal buried voids)
    dists, _ = tree.query(grid_pts, k=1, workers=4)
    d3 = dists.reshape(len(gx), len(gy), len(gz))
    lbl, _ = label(d3 >= 2.1)
    border_labels = set().union(
        *[np.unique(sl) for sl in (lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1], lbl[:, :, 0], lbl[:, :, -1])]
    ) - {0}
    exterior = binary_dilation(np.isin(lbl, list(border_labels)), iterations=1).ravel()
    surf_mask = exterior & (dists >= 2.4) & (dists <= 6.2)
    surf_pts = grid_pts[surf_mask]
    if len(surf_pts) < min_points:
        surf_pts = grid_pts[(dists >= 2.5) & (dists <= 6.2)]
        if len(surf_pts) == 0:
            return []

    # 2. Vectorized 26-ray concavity (r <= 9.6 A) + solvent mouth openness (r <= 12.2 A)
    ts = np.array([3.6, 5.6, 7.6, 9.6, 12.2], dtype=np.float32)
    probes = surf_pts[:, None, None, :] + _DIRS26[None, :, None, :] * ts[None, None, :, None]
    pdists, _ = tree.query(probes.reshape(-1, 3), k=1, workers=4)
    pdists = pdists.reshape(len(surf_pts), 26, 5)
    hit95 = np.any(pdists[:, :, :4] < 2.85, axis=2)
    hit12 = np.any(pdists < 2.35, axis=2)
    n_open = np.sum(~hit12, axis=1)
    psp_13 = np.sum([hit95[:, i] & hit95[:, j] for i, j in _PAIRS13], axis=0)

    def _cluster_tier(mask: np.ndarray, ms: int, min_pts: int, tier_bonus: float) -> List[Dict[str, Any]]:
        c_sub = surf_pts[mask]
        e_sub = psp_13[mask]
        if len(c_sub) < min_pts:
            return []
        db = DBSCAN(eps=2.5, min_samples=ms).fit(c_sub)
        out = []
        for l in set(db.labels_):
            if l == -1:
                continue
            ix = np.where(db.labels_ == l)[0]
            if len(ix) < min_pts:
                continue
            c_pts = c_sub[ix]
            vol = len(c_pts) * (spacing ** 3)
            mean_enc = float(np.mean(e_sub[ix])) * (7.0 / 13.0)
            center = c_pts.mean(axis=0)

            near_indices = set()
            for idxs in tree.query_ball_point(c_pts, r=4.5):
                near_indices.update(idxs)
            c_res = sorted(list(set(res_id_map[i] for i in near_indices)))
            c_names = sorted(list(set(res_name_map[i] for i in near_indices)))

            n_res = max(1, len(c_names))
            hydro_count = sum(1 for name in c_names if name.split(":")[-1].upper() in HYDROPHOBIC_RESIDUES)
            arom_count = sum(1 for name in c_names if name.split(":")[-1].upper() in AROMATIC_RESIDUES)
            hydro_ratio = hydro_count / n_res
            arom_ratio = arom_count / n_res

            d_com = float(np.linalg.norm(center - com))
            central = max(0.0, 1.0 - d_com / max(10.0, 2.2 * rg))

            druggability = round(
                min(
                    100.0,
                    35.0 * min(1.0, vol / 700.0)
                    + 25.0 * min(1.0, max(0.0, (mean_enc - 1.2) / 2.8))
                    + 20.0 * min(1.0, hydro_ratio / 0.45)
                    + 12.0 * min(1.0, arom_ratio / 0.25)
                    + 8.0 * central,
                ),
                1,
            )
            groove_rank = (
                25.0 * min(1.0, vol / 700.0)
                + 20.0 * min(1.0, max(0.0, (mean_enc - 1.0) / 2.8))
                + 20.0 * min(1.0, hydro_ratio / 0.42)
                + 20.0 * min(1.0, arom_ratio / 0.22)
                + 15.0 * central
                + tier_bonus
            )

            if druggability >= 75.0:
                d_class = "High Druggability (Primary Cleft)"
            elif druggability >= 50.0:
                d_class = "Moderate Druggability (Secondary Pocket)"
            else:
                d_class = "Low Druggability (Shallow Groove)"

            span = c_pts.max(axis=0) - c_pts.min(axis=0) + (2 * padding)
            dims = np.clip(span, 26.0, 50.0)

            out.append({
                "druggability_score": druggability,
                "druggability_class": d_class,
                "volume_angstrom3": round(float(vol), 1),
                "num_points": int(len(c_pts)),
                "center_x": round(float(center[0]), 3),
                "center_y": round(float(center[1]), 3),
                "center_z": round(float(center[2]), 3),
                "size_x": round(float(dims[0]), 1),
                "size_y": round(float(dims[1]), 1),
                "size_z": round(float(dims[2]), 1),
                "enclosure_score": round(mean_enc, 2),
                "hydrophobic_ratio": round(hydro_ratio, 3),
                "aromatic_ratio": round(arom_ratio, 3),
                "contact_residues": c_res,
                "contact_residues_formatted": c_names,
                "center_vec": center,
                "_rank_score": groove_rank,
            })
        return out

    # Tier 1: solvent-open concave grooves; Tier 2: shallower crevices for guaranteed coverage
    clusters = _cluster_tier((psp_13 >= 3) & (n_open >= 2), ms=6, min_pts=min_points, tier_bonus=25.0)
    clusters.extend(_cluster_tier((psp_13 >= 1) & (n_open >= 1), ms=5, min_pts=max(6, min_points - 2), tier_bonus=0.0))
    if not clusters:
        return []

    clusters.sort(key=lambda x: x["_rank_score"], reverse=True)

    # Spatial distinctiveness filter (non-maximum suppression by distance)
    distinct_pockets = []
    for c in clusters:
        c_pos = c["center_vec"]
        if all(np.linalg.norm(c_pos - s["center_vec"]) >= min_pocket_distance for s in distinct_pockets):
            c.pop("_rank_score", None)
            distinct_pockets.append(c)
        if len(distinct_pockets) >= max_pockets:
            break

    for i, p in enumerate(distinct_pockets, 1):
        p["pocket_id"] = i
        p.pop("center_vec", None)

    return distinct_pockets


def calculate_grid_box(
    pdb_path: Path,
    center: Optional[Tuple[float, float, float]] = None,
    size: Optional[Tuple[float, float, float]] = None,
    pocket_residues: Optional[List[str]] = None,
    auto_pocket: bool = True,
    padding: float = 8.0,
    max_pockets: int = 5
) -> Dict[str, Any]:
    """
    Calculates center (cx, cy, cz) and dimensions (sx, sy, sz) for peptide search box:
    - If center and size are given, uses them directly.
    - If pocket residues are specified (e.g. ['A:45', 'A:48']), centers on their coordinates.
    - If auto_pocket is True and neither center nor pocket_residues are given,
      automatically detects the top surface cavity using LIGSITE-style 7-ray PSP concavity.
    - Otherwise, centers on receptor center-of-mass with automatic bounding dimensions.
    """
    if center is not None and size is not None:
        return {
            "center_x": float(center[0]), "center_y": float(center[1]), "center_z": float(center[2]),
            "size_x": float(size[0]), "size_y": float(size[1]), "size_z": float(size[2])
        }

    st = gemmi.read_structure(str(pdb_path))
    coords = []

    if pocket_residues:
        # Format: ["A:45", "B:102"] or ["45", "102"]
        target_res_keys = set()
        for r in pocket_residues:
            parts = r.strip().split(":")
            if len(parts) >= 2:
                try:
                    target_res_keys.add((parts[0].strip(), int(parts[1])))
                except ValueError:
                    continue
            elif len(parts) == 1:
                try:
                    target_res_keys.add(("", int(parts[0])))
                except ValueError:
                    continue

        for model in st:
            for chain in model:
                for res in chain:
                    if (chain.name, res.seqid.num) in target_res_keys or ("", res.seqid.num) in target_res_keys:
                        for atom in res:
                            coords.append([atom.pos.x, atom.pos.y, atom.pos.z])
        
        if not coords:
            logger.warning("None of the specified pocket residues were found in PDB! Reverting to auto-pocket / whole-protein.")

    # Automated geometric cavity detection if neither center nor pocket residues provided
    if not coords and auto_pocket:
        try:
            detected_pockets = detect_surface_cavities(pdb_path, max_pockets=max_pockets, padding=padding)
            if detected_pockets:
                p1 = detected_pockets[0]
                logger.info(
                    f"Auto-Pocket Finder: Discovered {len(detected_pockets)} distinct surface cavity/pocket(s). "
                    f"Targeting Pocket #1 (Druggability: {p1['druggability_score']}/100, {p1['volume_angstrom3']} Å³) centered at "
                    f"({p1['center_x']}, {p1['center_y']}, {p1['center_z']}) with dimensions "
                    f"({p1['size_x']} x {p1['size_y']} x {p1['size_z']}) Å "
                    f"enclosed by {len(p1['contact_residues'])} residues."
                )
                return {
                    "center_x": p1["center_x"],
                    "center_y": p1["center_y"],
                    "center_z": p1["center_z"],
                    "size_x": p1["size_x"],
                    "size_y": p1["size_y"],
                    "size_z": p1["size_z"],
                    "detected_pocket_residues": p1["contact_residues"],
                    "detected_pockets": detected_pockets
                }
            else:
                logger.info("Auto-Pocket Finder found no significant cavities; defaulting to whole-protein center.")
        except Exception as e:
            logger.warning(f"Auto-Pocket detection failed: {e}; defaulting to whole-protein center.")

    if not coords:
        model = st[0]
        for chain in model:
            for res in chain:
                for atom in res:
                    coords.append([atom.pos.x, atom.pos.y, atom.pos.z])

    arr = np.array(coords)
    min_pt = arr.min(axis=0)
    max_pt = arr.max(axis=0)
    center_pt = (min_pt + max_pt) / 2.0
    
    if size is not None:
        dims = np.array([float(s) for s in size])
    else:
        dims = (max_pt - min_pt) + (2 * padding)
        # Ensure box is sufficiently large for peptide span (28 to 60 Å)
        dims = np.clip(dims, 28.0, 60.0)

    grid = {
        "center_x": round(float(center_pt[0]), 3),
        "center_y": round(float(center_pt[1]), 3),
        "center_z": round(float(center_pt[2]), 3),
        "size_x": round(float(dims[0]), 1),
        "size_y": round(float(dims[1]), 1),
        "size_z": round(float(dims[2]), 1),
    }
    if pocket_residues:
        grid["detected_pocket_residues"] = pocket_residues

    logger.info(
        f"Search Box: Center=({grid['center_x']}, {grid['center_y']}, {grid['center_z']}), "
        f"Size=({grid['size_x']} x {grid['size_y']} x {grid['size_z']}) Å"
    )
    return grid


def prepare_receptor_pdbqt(
    input_pdb: Path,
    out_dir: Path,
    obabel_bin: str = "obabel"
) -> Path:
    """
    Converts receptor PDB to PDBQT format using OpenBabel (-xr -p 7.4).
    Adds polar hydrogens (HD), assigns partial charges, and keeps receptor rigid.
    """
    input_pdb = Path(input_pdb)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    out_pdbqt = out_dir / f"{input_pdb.stem}.pdbqt"

    if out_pdbqt.exists() and out_pdbqt.stat().st_size > 0:
        content = out_pdbqt.read_text(encoding="utf-8", errors="ignore")
        if " HD" in content:
            logger.info(f"Receptor PDBQT already exists with polar hydrogens: {out_pdbqt.name}")
            return out_pdbqt

    logger.info(f"Preparing receptor PDBQT with polar hydrogens at pH 7.4: {input_pdb.name} -> {out_pdbqt.name}")
    cmd = [obabel_bin, str(input_pdb), "-O", str(out_pdbqt), "-xr", "-p", "7.4"]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0 or not out_pdbqt.exists() or out_pdbqt.stat().st_size == 0:
        raise RuntimeError(
            f"Failed to generate receptor PDBQT with OpenBabel.\nSTDERR: {result.stderr}\nSTDOUT: {result.stdout}"
        )

    logger.info(f"Receptor PDBQT generated successfully ({out_pdbqt.stat().st_size} bytes)")
    return out_pdbqt
