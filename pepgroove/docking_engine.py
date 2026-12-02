"""
Native 3D Geometric Surface Docking Engine.
Completely replaces AutoDock Vina, PDBQT files, and external binaries.

Features:
1. 100% Native Cartesian 3D coordinates in Angstroms via Gemmi & NumPy.
2. Geometric Pocket Surface Alignment:
   - Aligns peptide principal length axis with the receptor pocket cleft.
   - Samples longitudinal rolls (SO(3) rotation around the cleft axis).
   - Samples outward normal depth offsets to seat peptides snugly into the surface groove.
3. Fast Physical Potential:
   - Continuous soft-core Lennard-Jones (attractive well + smooth repulsive linear wall).
   - Continuous distance-dependent Coulomb electrostatics (dielectric eps(r) = 4r).
   - Buried surface contact reward and steric clash penalty.
4. Downhill Simplex Local Interface Minimization (Nelder-Mead):
   - Optimizes rigid-body degrees of freedom (rotation & translation) to seat sidechains
     into local energetic sub-pockets.
5. Direct native PDB output for individual poses and combined co-complexes.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
import gemmi
from tqdm import tqdm

from pepgroove.utils import logger, ensure_dir
from pepgroove.physics_engine import (
    HEAVY_ATOM_CHARGES,
    VDW_PARAMS
)


def extract_heavy_atoms_and_coords(st: gemmi.Structure, chain_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Extracts heavy atoms (non-H), 3D Cartesian coordinates, Amber united-atom partial charges,
    and Lennard-Jones (sigma, epsilon) parameters from a Gemmi structure.
    Only analyzes the first model (model 0) to prevent duplicate atoms from NMR ensembles.
    """
    atoms = []
    coords = []
    charges = []
    sigmas = []
    epsilons = []
    elements = []

    if len(st) == 0:
        return {
            "atoms": [],
            "coords": np.empty((0, 3)),
            "charges": np.empty(0),
            "sigmas": np.empty(0),
            "epsilons": np.empty(0),
            "is_hydro": np.empty(0, dtype=bool),
            "is_polar": np.empty(0, dtype=bool),
        }

    m = st[0]
    for c in m:
        if chain_id is not None and c.name != chain_id:
            continue
        for r in c:
                res_name = r.name.upper()
                for a in r:
                    el = a.element.name
                    if el == "H":
                        continue
                    atoms.append(a)
                    coords.append([a.pos.x, a.pos.y, a.pos.z])
                    elements.append(el)
                    q = HEAVY_ATOM_CHARGES.get((res_name, a.name), HEAVY_ATOM_CHARGES.get(("ALL", a.name), 0.0))
                    charges.append(q)
                    sig, eps = VDW_PARAMS.get(el, (3.50, 0.066))
                    sigmas.append(sig)
                    epsilons.append(eps)

    el_arr = np.asarray(elements)
    return {
        "atoms": atoms,
        "coords": np.array(coords, dtype=float) if coords else np.empty((0, 3)),
        "charges": np.array(charges, dtype=float) if charges else np.empty(0),
        "sigmas": np.array(sigmas, dtype=float) if sigmas else np.empty(0),
        "epsilons": np.array(epsilons, dtype=float) if epsilons else np.empty(0),
        "is_hydro": np.isin(el_arr, ["C", "S"]) if elements else np.empty(0, dtype=bool),
        "is_polar": np.isin(el_arr, ["N", "O"]) if elements else np.empty(0, dtype=bool),
    }


def dock_single_peptide_geometric(
    pep_id: str,
    peptide_pdb: Path,
    receptor_pdb: Path,
    pocket_spec: Optional[Dict[str, Any]],
    out_dir: Path,
    num_rotations: int = 36,
    num_depths: int = 6,
    num_modes: int = 5,
    local_only: bool = False,
    receptor_chain: str = "A"
) -> Dict[str, Any]:
    """
    Docks a single peptide into a target receptor pocket using native geometric surface matching
    and Nelder-Mead rigid-body interface minimization.
    """
    peptide_pdb = Path(peptide_pdb)
    receptor_pdb = Path(receptor_pdb)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    try:
        st_rec = gemmi.read_structure(str(receptor_pdb))
        st_pep = gemmi.read_structure(str(peptide_pdb))
    except Exception as exc:
        logger.error(f"Failed to read PDBs for {pep_id}: {exc}")
        return {"pep_id": pep_id, "success": False, "best_affinity": 0.0, "scores": []}

    # Extract receptor heavy atoms (prefer specified receptor chain, else first chain)
    rec_chains = [c.name for c in st_rec[0]] if len(st_rec) > 0 else []
    target_rec_chain = receptor_chain if receptor_chain in rec_chains else (rec_chains[0] if rec_chains else "A")
    rec = extract_heavy_atoms_and_coords(st_rec, chain_id=target_rec_chain)

    # Extract peptide heavy atoms (use Chain B if present, else first chain)
    pep_chain_id = "B" if any(c.name == "B" for m in st_pep for c in m) else None
    pep = extract_heavy_atoms_and_coords(st_pep, chain_id=pep_chain_id)

    if len(rec["coords"]) == 0 or len(pep["coords"]) == 0:
        logger.error(f"Missing coordinates for {pep_id}: rec={len(rec['coords'])}, pep={len(pep['coords'])}")
        return {"pep_id": pep_id, "success": False, "best_affinity": 0.0, "scores": []}

    rec_coords = rec["coords"]
    pep_coords = pep["coords"]
    tree_rec = cKDTree(rec_coords)

    # 1. Determine Pocket Center and Dimensions
    rec_com = np.mean(rec_coords, axis=0)

    if pocket_spec and "center_x" in pocket_spec:
        pocket_center = np.array([
            float(pocket_spec["center_x"]),
            float(pocket_spec["center_y"]),
            float(pocket_spec["center_z"])
        ])
    else:
        # Default to receptor surface cavity / center of mass
        pocket_center = rec_com

    # Identify pocket surface atoms within 12 A of pocket center
    pocket_atom_idx = tree_rec.query_ball_point(pocket_center, r=12.0)
    if not pocket_atom_idx:
        pocket_atom_idx = list(range(len(rec_coords)))

    pocket_coords = rec_coords[pocket_atom_idx]

    # Outward solvent normal vector pointing directly away from pocket floor atoms
    diffs = pocket_center - pocket_coords
    dists_rec = np.linalg.norm(diffs, axis=1, keepdims=True)
    normal = np.sum(diffs / (dists_rec + 1e-6), axis=0)
    normal_norm = np.linalg.norm(normal)
    if normal_norm < 1e-3:
        normal = pocket_center - rec_com
        normal_norm = np.linalg.norm(normal)
    normal = normal / normal_norm if normal_norm > 1e-3 else np.array([0.0, 0.0, 1.0])

    # Principal axes of pocket cleft via PCA
    p_cov = np.cov(pocket_coords.T) if len(pocket_coords) > 3 else np.eye(3)
    p_eigvals, p_eigvecs = np.linalg.eigh(p_cov)
    v_long = p_eigvecs[:, 2]  # longest cleft groove axis
    v_mid = p_eigvecs[:, 1]   # orthogonal in-plane groove axis

    # Peptide centering and principal length axis
    pep_com = np.mean(pep_coords, axis=0)
    pep_p0 = pep_coords - pep_com
    pep_cov = np.cov(pep_p0.T) if len(pep_p0) > 3 else np.eye(3)
    pep_eigvals, pep_eigvecs = np.linalg.eigh(pep_cov)
    u_long = pep_eigvecs[:, 2]  # longest peptide axis

    # Rotation aligning peptide long axis with pocket cleft
    def get_align_rot(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        u_unit = u / np.linalg.norm(u)
        v_unit = v / np.linalg.norm(v)
        axis = np.cross(u_unit, v_unit)
        axis_len = np.linalg.norm(axis)
        if axis_len < 1e-6:
            dot_prod = np.dot(u_unit, v_unit)
            if dot_prod > 0:
                return np.eye(3)
            perp = np.array([1.0, 0.0, 0.0]) if abs(u_unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            perp_axis = np.cross(u_unit, perp)
            perp_axis /= np.linalg.norm(perp_axis)
            return Rotation.from_rotvec(perp_axis * np.pi).as_matrix()
        axis = axis / axis_len
        angle = np.arccos(np.clip(np.dot(u_unit, v_unit), -1.0, 1.0))
        return Rotation.from_rotvec(axis * angle).as_matrix()

    # Local receptor subset within pocket radius + peptide span for vectorized C-level distance evaluation
    pep_half_span = float(np.max(np.linalg.norm(pep_p0, axis=1))) if len(pep_p0) > 0 else 12.0
    sub_radius = max(28.0, pep_half_span + 16.0)
    anchor_pt = pep_com if local_only else pocket_center
    sub_idx = tree_rec.query_ball_point(anchor_pt, r=sub_radius)
    if len(sub_idx) < 20:
        sub_idx = list(range(len(rec_coords)))
    sub_idx = np.asarray(sub_idx, dtype=int)

    s_rc = rec_coords[sub_idx]
    s_rq = rec["charges"][sub_idx]
    s_rs = rec["sigmas"][sub_idx]
    s_re = rec["epsilons"][sub_idx]
    s_rh = rec["is_hydro"][sub_idx]
    s_rp = rec["is_polar"][sub_idx]

    p_q, p_s, p_e = pep["charges"], pep["sigmas"], pep["epsilons"]
    p_h, p_p = pep["is_hydro"], pep["is_polar"]
    hh_mask = p_h[:, None] & s_rh[None, :]
    pp_mask = p_p[:, None] & s_rp[None, :]
    sig_mat = 0.5 * (p_s[:, None] + s_rs[None, :])
    eps_mat = np.sqrt(p_e[:, None] * s_re[None, :])
    qq_mat = p_q[:, None] * s_rq[None, :]

    # Vectorized Physical Scoring Function (Soft-Core LJ + Coulomb + H-bond + Hydrophobic Burial)
    def evaluate_pose(cand: np.ndarray) -> Tuple[float, int, int]:
        d = cdist(cand, s_rc)
        dmin = d.min(axis=1)
        pair_clashes = int(np.sum(d < 2.15))
        atom_clashes = int(np.sum(dmin < 1.95))
        contacts = int(np.sum((dmin >= 1.95) & (dmin <= 4.5)))

        m6 = d <= 6.0
        if not np.any(m6):
            return 500.0 + float(np.mean(dmin)), atom_clashes, 0

        dij = d[m6]
        sig_v = sig_mat[m6]
        eps_v = eps_mat[m6]
        qq_v = qq_mat[m6]

        soft = dij < 2.25
        e_vdw = 0.0
        if np.any(soft):
            e_vdw += float(np.sum(15.0 * (2.25 - dij[soft])))
        if np.any(~soft):
            sr6 = (sig_v[~soft] / dij[~soft]) ** 6
            e_vdw += float(np.sum(np.clip(4.0 * eps_v[~soft] * (sr6 * sr6 - sr6), -2.0, 20.0)))

        e_elec = 0.0
        em = (~soft) & (np.abs(qq_v) > 1e-4)
        if np.any(em):
            e_elec = float(np.sum(np.clip((332.0637 * qq_v[em]) / (4.0 * dij[em] * dij[em]), -6.0, 6.0)))

        hb_pairs = int(np.sum(pp_mask & (d >= 2.3) & (d <= 3.5)))
        hc_pairs = int(np.sum(hh_mask & (d >= 2.8) & (d <= 4.6)))
        drift = float(np.linalg.norm(np.mean(cand, axis=0) - anchor_pt))

        score = (
            0.38 * e_vdw
            + 0.15 * e_elec
            - 1.4 * hb_pairs
            - 0.35 * hc_pairs
            - 1.0 * contacts
            + 18.0 * atom_clashes
            + 7.5 * pair_clashes
            + (0.15 * max(0.0, drift - 7.0) if not local_only else 0.0)
        )
        return float(score), atom_clashes, contacts

    # Stage-2 Strictly Monotonic HADDOCK-Aligned Clash Relief & Scoring Potential
    def evaluate_haddock_aligned(cand: np.ndarray) -> Tuple[float, int, int]:
        d = cdist(cand, s_rc)
        dmin = d.min(axis=1)
        clashes = int(np.sum(d < 2.0))
        contacts = int(np.sum((dmin >= 1.95) & (dmin <= 4.5)))
        m8 = d <= 8.5
        if not np.any(m8):
            return 500.0 + float(np.mean(dmin)), clashes, 0
        dij = np.maximum(d[m8], 1.0)
        sig_v = sig_mat[m8]
        eps_v = eps_mat[m8]
        qq_v = qq_mat[m8]
        sr6 = (sig_v / dij) ** 6
        vdw_ij = np.clip(4.0 * eps_v * (sr6 * sr6 - sr6), -2.0, 500.0)
        # Extra monotonic slope inside hard overlaps (< 2.0 A) so simplex always steps outward cleanly
        e_vdw = float(np.sum(vdw_ij)) + float(np.sum(80.0 * np.maximum(0.0, 2.0 - d[m8])))
        e_elec = 0.0
        em = np.abs(qq_v) > 1e-4
        if np.any(em):
            e_elec = float(np.sum(np.clip((332.0637 * qq_v[em]) / (4.0 * dij[em] * dij[em]), -150.0, 150.0)))
        hb_pairs = int(np.sum(pp_mask & (d >= 2.3) & (d <= 3.5)))
        hc_pairs = int(np.sum(hh_mask & (d >= 2.8) & (d <= 4.6)))
        drift = float(np.linalg.norm(np.mean(cand, axis=0) - anchor_pt))
        score = (
            0.35 * e_vdw
            + 0.15 * e_elec
            - 1.4 * hb_pairs
            - 0.35 * hc_pairs
            - 0.8 * contacts
            + (0.3 * max(0.0, drift - 7.0) if not local_only else 0.0)
        )
        return float(score), clashes, contacts

    # 2. Geometric Surface Sampling (Multi-Axis SO(3) x Outward/Seated Depths x Lateral/Longitudinal Shifts)
    candidates = []

    if local_only:
        depth_offsets = [-0.5, 0.0, 0.5]
        roll_angles = [-0.15, 0.0, 0.15]
        shift_pairs = [(0.0, 0.0), (-0.5, 0.0), (0.5, 0.0)]
        base_rot_items = [(v_long, np.eye(3))]
    else:
        proj_long = pep_p0 @ u_long
        proj_perp = pep_p0 - np.outer(proj_long, u_long)
        perp_dists = np.linalg.norm(proj_perp, axis=1)
        pep_cyl_rad = float(np.percentile(perp_dists, 75)) if len(perp_dists) > 0 else 4.0
        pep_cyl_rad = min(5.5, max(2.2, pep_cyl_rad))
        min_depth = max(-1.0, pep_cyl_rad - 3.2)
        max_depth = pep_cyl_rad + 2.0
        depth_offsets = np.linspace(min_depth, max_depth, max(5, num_depths))
        roll_angles = np.linspace(0, 2 * np.pi, max(9, num_rotations // 4), endpoint=False)
        shift_pairs = [(-2.5, 0.0), (0.0, 0.0), (2.5, 0.0), (0.0, -2.0), (0.0, 2.0)]

        diag1 = v_long + 0.7 * v_mid
        diag1 /= np.linalg.norm(diag1) + 1e-12
        diag2 = v_long - 0.7 * v_mid
        diag2 /= np.linalg.norm(diag2) + 1e-12
        axes = [v_long, -v_long, v_mid, -v_mid, diag1, -diag1, diag2, -diag2]
        base_rot_items = [(ax, get_align_rot(u_long, ax)) for ax in axes]

    for ax, R_base in base_rot_items:
        pep_base = pep_p0 @ R_base.T
        perp_ax = np.cross(normal, ax)
        pn = np.linalg.norm(perp_ax)
        perp_ax = (perp_ax / pn) if pn > 1e-3 else v_mid
        for ang in roll_angles:
            R_roll = Rotation.from_rotvec(ax * ang).as_matrix()
            pep_rot = pep_base @ R_roll.T
            R_tot = R_roll @ R_base
            for d_off in depth_offsets:
                center_d = anchor_pt + (normal * d_off)
                for sl, sm in shift_pairs:
                    c_pos = center_d + (ax * sl) + (perp_ax * sm)
                    cand_coords = pep_rot + c_pos
                    score, clashes, contacts = evaluate_pose(cand_coords)
                    candidates.append({
                        "coords": cand_coords,
                        "score": score,
                        "clashes": clashes,
                        "contacts": contacts,
                        "rot": R_tot,
                        "trans": c_pos
                    })

    candidates.sort(key=lambda x: x["score"])

    # 3. Local Nelder-Mead Downhill Simplex Interface Minimization
    top_modes = []
    seen_coords = []

    for cand in candidates[:60]:
        is_dup = False
        for sc in seen_coords:
            if np.mean(np.linalg.norm(cand["coords"] - sc, axis=1)) < 2.2:
                is_dup = True
                break
        if is_dup:
            continue

        seen_coords.append(cand["coords"])

        c0 = cand["trans"].copy()
        R0 = cand["rot"].copy()

        def objective(params):
            rv = params[:3]
            tr = params[3:]
            R_local = Rotation.from_rotvec(rv).as_matrix() @ R0
            coords_local = pep_p0 @ R_local.T + (c0 + tr)
            sc, _, _ = evaluate_pose(coords_local)
            return sc

        init_params = np.zeros(6)
        init_simp1 = np.vstack([
            init_params,
            np.diag([0.18, 0.18, 0.18, 0.70, 0.70, 0.70]),
        ])
        init_simp2 = np.vstack([
            init_params,
            np.diag([0.12, 0.12, 0.12, 0.80, 0.80, 0.80]),
        ])
        try:
            res = minimize(
                objective,
                init_params,
                method="Nelder-Mead",
                options={"maxiter": 90 if local_only else 75, "adaptive": True, "initial_simplex": init_simp1}
            )
            best_rv = res.x[:3]
            best_tr = res.x[3:]
            best_R = Rotation.from_rotvec(best_rv).as_matrix() @ R0
            best_coords = pep_p0 @ best_R.T + (c0 + best_tr)

            # Stage-2 clash-relief & HADDOCK-aligned polish (removes <2.2A VdW spikes)
            p_c1 = np.mean(best_coords, axis=0)
            p_p1 = best_coords - p_c1

            def obj_polish(params):
                Rl = Rotation.from_rotvec(params[:3]).as_matrix()
                return evaluate_haddock_aligned(p_p1 @ Rl.T + (p_c1 + params[3:]))[0]

            res2 = minimize(
                obj_polish,
                init_params,
                method="Nelder-Mead",
                options={"maxiter": 75, "adaptive": True, "initial_simplex": init_simp2}
            )
            R2 = Rotation.from_rotvec(res2.x[:3]).as_matrix()
            best_coords = p_p1 @ R2.T + (p_c1 + res2.x[3:])
            final_score, final_clashes, final_contacts = evaluate_haddock_aligned(best_coords)
        except Exception:
            best_coords = cand["coords"]
            final_score, final_clashes, final_contacts = evaluate_haddock_aligned(best_coords)

        top_modes.append({
            "coords": best_coords,
            "score": final_score,
            "clashes": final_clashes,
            "contacts": final_contacts
        })

        if len(top_modes) >= max(num_modes, 10):
            break

    top_modes.sort(key=lambda x: x["score"])
    top_modes = top_modes[:num_modes]

    if not top_modes:
        logger.error(f"No viable docked poses found for {pep_id}")
        return {"pep_id": pep_id, "success": False, "best_affinity": 0.0, "scores": []}

    # 4. Save Native Docked PDB Poses and Co-Complex PDB
    pose_files = []
    best_pose_pdb = out_dir / f"{pep_id}_pose1.pdb"

    # Identify peptide chain in st_pep
    pep_chain_source = None
    for m in st_pep:
        for c in m:
            if pep_chain_id is not None and c.name == pep_chain_id:
                pep_chain_source = c
                break
            elif pep_chain_id is None:
                pep_chain_source = c
                break
        if pep_chain_source is not None:
            break

    for m_idx, mode in enumerate(top_modes, 1):
        mode_pdb_path = out_dir / f"{pep_id}_mode{m_idx}.pdb"
        st_mode = gemmi.Structure()
        m_model = gemmi.Model(str(m_idx))
        c_mode = gemmi.Chain("B")

        at_idx = 0
        if pep_chain_source is not None:
            for r in pep_chain_source:
                new_res = gemmi.Residue()
                new_res.name = r.name
                new_res.seqid = gemmi.SeqId(str(r.seqid.num))
                for a in r:
                    if a.element.name == "H":
                        continue
                    new_atom = gemmi.Atom()
                    new_atom.name = a.name
                    new_atom.element = a.element
                    if at_idx < len(mode["coords"]):
                        pos = mode["coords"][at_idx]
                        new_atom.pos = gemmi.Position(pos[0], pos[1], pos[2])
                        at_idx += 1
                    new_res.add_atom(new_atom)
                c_mode.add_residue(new_res)

        m_model.add_chain(c_mode)
        st_mode.add_model(m_model)
        st_mode.write_minimal_pdb(str(mode_pdb_path))
        pose_files.append(mode_pdb_path)

    # Copy top mode to pose1.pdb
    if pose_files:
        best_pose_pdb.write_text(pose_files[0].read_text(encoding="utf-8"), encoding="utf-8")

    # Build and save full co-complex (Chain A = Receptor, Chain B = Peptide Mode 1)
    complex_out_pdb = out_dir / f"complex_{pep_id}.pdb"
    st_complex = gemmi.Structure()
    cpx_model = gemmi.Model("1")

    # Add receptor chain (standardized to Chain A in complex)
    if len(st_rec) > 0:
        for c in st_rec[0]:
            if c.name == target_rec_chain:
                c_clone = c.clone()
                c_clone.name = "A"
                cpx_model.add_chain(c_clone)
                break

    # Add peptide Chain B from pose 1
    if pose_files:
        st_p1 = gemmi.read_structure(str(pose_files[0]))
        if len(st_p1) > 0:
            for c in st_p1[0]:
                if c.name == "B":
                    cpx_model.add_chain(c.clone())
                    break

    st_complex.add_model(cpx_model)
    st_complex.write_minimal_pdb(str(complex_out_pdb))

    # Binding affinity proxy (scaled negative interaction energy into standard kcal/mol range)
    # Calibrated so that typical good peptide poses land in -7 to -12 kcal/mol range.
    # Poses with raw_score > 60 are clash-dominated and are floored at 0.0 kcal/mol (non-binding).
    raw_best_score = top_modes[0]["score"]
    if raw_best_score > 60.0:
        estimated_affinity = 0.0
    else:
        estimated_affinity = round(float(np.clip(-6.0 + (raw_best_score / 20.0), -15.0, -3.0)), 2)

    def _score_to_affinity(raw: float) -> float:
        if raw > 60.0:
            return 0.0
        return round(float(np.clip(-6.0 + (raw / 20.0), -15.0, -3.0)), 2)

    scores_list = [_score_to_affinity(m["score"]) for m in top_modes]

    return {
        "pep_id": pep_id,
        "success": True,
        "best_affinity": estimated_affinity,
        "scores": scores_list,
        "docked_pdb": best_pose_pdb,
        "complex_pdb": complex_out_pdb,
        "pose_files": pose_files,
        "clashes": top_modes[0]["clashes"],
        "contacts": top_modes[0]["contacts"],
        "raw_score": round(raw_best_score, 2)
    }


def run_parallel_screening(
    ligands: Dict[str, Path],
    receptor_pdb: Path,
    grid: Optional[Dict[str, float]],
    out_dir: Path,
    threads: int = 4,
    max_workers: int = 2,
    exhaustiveness: int = 4,
    num_modes: int = 5,
    local_only: bool = False,
    receptor_chain: str = "A",
    **kwargs
) -> Dict[str, Dict[str, Any]]:
    """
    Distributes native 3D geometric docking tasks across concurrent workers.
    Zero dependency on AutoDock Vina, PDBQT, or external binaries.
    """
    out_dir = Path(out_dir)
    ensure_dir(out_dir)
    total_threads = threads if (threads and threads > 0) else (os.cpu_count() or 4)
    worker_cap = max_workers if (max_workers and max_workers > 0) else min(total_threads, 4)
    num_workers = max(1, min(total_threads, len(ligands), worker_cap))

    num_rotations = max(24, exhaustiveness * 12)
    num_depths = max(4, min(8, exhaustiveness + 2))

    mode_label = "Local Geometric Refinement" if local_only else f"Native 3D Geometric Screening (rot={num_rotations})"
    logger.info(
        f"Starting {mode_label} of {len(ligands)} peptides on {num_workers} workers "
        f"(total CPU budget: {total_threads})..."
    )

    results = {}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        future_map = {
            executor.submit(
                dock_single_peptide_geometric,
                pep_id=pep_id,
                peptide_pdb=lig_path,
                receptor_pdb=receptor_pdb,
                pocket_spec=grid,
                out_dir=out_dir,
                num_rotations=num_rotations,
                num_depths=num_depths,
                num_modes=num_modes,
                local_only=local_only,
                receptor_chain=receptor_chain
            ): pep_id
            for pep_id, lig_path in ligands.items()
        }

        with tqdm(total=len(future_map), desc="Screening AMPs", unit="pep") as pbar:
            for future in as_completed(future_map):
                pep_id = future_map[future]
                try:
                    res = future.result()
                    results[pep_id] = res
                    status_str = f"{res['best_affinity']:.1f} kcal/mol" if res["success"] else "FAILED"
                    pbar.set_postfix({"last": f"{pep_id} ({status_str})"})
                except Exception as exc:
                    logger.error(f"Geometric docking worker exception for {pep_id}: {exc}")
                    results[pep_id] = {"pep_id": pep_id, "success": False, "best_affinity": 0.0, "scores": []}
                finally:
                    pbar.update(1)

    successful_count = sum(1 for r in results.values() if r.get("success", False))
    logger.info(f"Geometric screening complete: {successful_count}/{len(ligands)} docked successfully.")
    return results
