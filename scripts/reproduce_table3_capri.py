#!/usr/bin/env python3
"""
Live Reproducible Table 3 CAPRI Pose-Recovery Benchmark across 7 Representative Fold Classes:
  1DKX, 1AWR, 1CKA, 1YCR, 1BE9, 1VJ6, 1ER8.

Evaluates strictly with de novo 1D-sequence PeptideBuilder conformers using the fixed
official CAPRI/DockQ evaluator (amp_screen/benchmark.py):
  1. AMP-Screen Native Surface Docking (pure Python/Gemmi/NumPy, CPU)
  2. AutoDock Vina (Rigid Pre-Built Conformer, fair apples-to-apples comparison)
  3. AutoDock Vina (Default Flexible Torsions, demonstrating search-space explosion)
"""

import json
import subprocess
import tempfile
import time
from pathlib import Path
import gemmi
import numpy as np

from amp_screen.benchmark import evaluate_docked_complex
from amp_screen.docking_engine import dock_single_peptide_geometric
from amp_screen.structure_builder import (
    build_biophysical_peptide,
    predict_secondary_structure_propensity,
)
from amp_screen.utils import AA_3TO1

TARGETS = [
    ("1DKX", "Hsp70 Chaperone"),
    ("1AWR", "Prolyl Isomerase"),
    ("1CKA", "SH3 Domain"),
    ("1YCR", "Oncoprotein / p53"),
    ("1BE9", "PDZ Domain"),
    ("1VJ6", "PDZ Domain"),
    ("1ER8", "Aspartic Protease"),
]

OUT_JSON = Path("benchmarks/table3_live_capri_report.json")


def _extract_receptor_and_peptide(src_pdb: Path, rec_out: Path, pep_ref_out: Path):
    st = gemmi.read_structure(str(src_pdb))
    chains = [c.name for c in st[0]]
    # Standard benchmark PDBs: Chain A receptor, Chain B (or last chain) peptide
    rec_cid = "A" if "A" in chains else chains[0]
    pep_cid = "B" if "B" in chains else chains[-1]

    st_r = gemmi.Structure()
    m_r = gemmi.Model("1")
    ch_r = gemmi.Chain("A")
    for res in st[0][rec_cid]:
        if not res.is_water():
            ch_r.add_residue(res)
    m_r.add_chain(ch_r)
    st_r.add_model(m_r)
    st_r.write_pdb(str(rec_out))

    seq = []
    coords = []
    st_p = gemmi.Structure()
    m_p = gemmi.Model("1")
    ch_p = gemmi.Chain("B")
    for res in st[0][pep_cid]:
        if res.is_water():
            continue
        code = AA_3TO1.get(res.name.strip().upper())
        if code:
            seq.append(code)
        ch_p.add_residue(res)
        for at in res:
            if at.element.name != "H":
                coords.append([at.pos.x, at.pos.y, at.pos.z])
    m_p.add_chain(ch_p)
    st_p.add_model(m_p)
    st_p.write_pdb(str(pep_ref_out))

    # Write standardized A/B reference crystal PDB for CAPRI evaluator
    st_ref = gemmi.Structure()
    m_ref = gemmi.Model("1")
    m_ref.add_chain(ch_r)
    m_ref.add_chain(ch_p)
    st_ref.add_model(m_ref)
    std_ref_out = rec_out.with_name(f"{src_pdb.stem}_std_ref.pdb")
    st_ref.write_pdb(str(std_ref_out))

    c_arr = np.array(coords)
    ctr = np.mean(c_arr, axis=0)
    span = np.max(c_arr, axis=0) - np.min(c_arr, axis=0)
    box = np.clip(span + 12.0, 20.0, 30.0)
    return "".join(seq), ctr, box, std_ref_out


def _pdb_to_pdbqt(in_pdb: Path, out_pdbqt: Path, is_receptor: bool = True, rigid_ligand: bool = False):
    from openbabel import openbabel as ob
    conv = ob.OBConversion()
    conv.SetInAndOutFormats("pdb", "pdbqt")
    if is_receptor:
        conv.AddOption("r", conv.OUTOPTIONS)
    mol = ob.OBMol()
    conv.ReadFile(mol, str(in_pdb))
    mol.AddHydrogens()
    if rigid_ligand and not is_receptor:
        raw = conv.WriteString(mol)
        atom_lines = [l for l in raw.splitlines() if l.startswith(("ATOM", "HETATM"))]
        out_pdbqt.write_text("ROOT\n" + "\n".join(atom_lines) + "\nENDROOT\nTORSDOF 0\n", encoding="utf-8")
    else:
        conv.WriteFile(mol, str(out_pdbqt))


def _vina_pdbqt_to_complex(vina_out_pdbqt: Path, rec_pdb: Path, out_complex_pdb: Path):
    """Extracts Mode 1 from Vina PDBQT output via OpenBabel Python and merges with receptor Chain A."""
    from openbabel import openbabel as ob
    tmp_pep_pdb = vina_out_pdbqt.with_suffix(".mode1.pdb")
    lines = vina_out_pdbqt.read_text(encoding="utf-8").splitlines()
    m1_lines = []
    vina_kcal = None
    for ln in lines:
        if vina_kcal is None and ln.startswith("REMARK VINA RESULT:"):
            parts = ln.split()
            if len(parts) >= 4:
                vina_kcal = float(parts[3])
        m1_lines.append(ln)
        if ln.startswith("ENDMDL"):
            break
    m1_pdbqt = vina_out_pdbqt.with_suffix(".m1.pdbqt")
    m1_pdbqt.write_text("\n".join(m1_lines) + "\n", encoding="utf-8")

    conv = ob.OBConversion()
    conv.SetInAndOutFormats("pdbqt", "pdb")
    mol = ob.OBMol()
    conv.ReadFile(mol, str(m1_pdbqt))
    conv.WriteFile(mol, str(tmp_pep_pdb))

    st_r = gemmi.read_structure(str(rec_pdb))
    st_p = gemmi.read_structure(str(tmp_pep_pdb))
    st_c = gemmi.Structure()
    m_c = gemmi.Model("1")
    m_c.add_chain(st_r[0][0])
    ch_b = st_p[0][0].clone()
    ch_b.name = "B"
    m_c.add_chain(ch_b)
    st_c.add_model(m_c)
    st_c.write_pdb(str(out_complex_pdb))
    return vina_kcal


def _run_vina(
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    rec_pdb: Path,
    ref_pdb: Path,
    ctr: np.ndarray,
    box: np.ndarray,
    out_dir: Path,
    tag: str,
    exhaustiveness: int = 8,
    timeout_s: int = 120,
) -> dict:
    out_pdbqt = out_dir / f"{tag}_out.pdbqt"
    t0 = time.perf_counter()
    try:
        subprocess.run(
            [
                "vina",
                "--receptor", str(rec_pdbqt),
                "--ligand", str(lig_pdbqt),
                "--center_x", f"{ctr[0]:.2f}",
                "--center_y", f"{ctr[1]:.2f}",
                "--center_z", f"{ctr[2]:.2f}",
                "--size_x", f"{box[0]:.1f}",
                "--size_y", f"{box[1]:.1f}",
                "--size_z", f"{box[2]:.1f}",
                "--exhaustiveness", str(exhaustiveness),
                "--num_modes", "5",
                "--cpu", "8",
                "--seed", "42",
                "--out", str(out_pdbqt),
            ],
            check=True,
            timeout=timeout_s,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        return {
            "method": tag,
            "l_rmsd_bb": None,
            "i_rmsd": None,
            "f_nat_pct": None,
            "capri": f"Timeout (>{timeout_s}s)",
            "vina_kcal": None,
            "runtime_s": float(timeout_s),
        }
    elapsed = time.perf_counter() - t0
    complex_pdb = out_dir / f"{tag}_complex.pdb"
    vina_kcal = _vina_pdbqt_to_complex(out_pdbqt, rec_pdb, complex_pdb)
    capri = evaluate_docked_complex(
        docked_pdb=complex_pdb,
        reference_pdb=ref_pdb,
        docked_rec_chain="A",
        docked_pep_chain="B",
        ref_rec_chain="A",
        ref_pep_chain="B",
    )
    return {
        "method": tag,
        "l_rmsd_bb": capri["l_rmsd_backbone"],
        "i_rmsd": capri["i_rmsd"],
        "f_nat_pct": capri["f_nat_percent"],
        "capri": capri["capri_quality"],
        "vina_kcal": vina_kcal,
        "runtime_s": round(elapsed, 2),
    }


def main():
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for pid, fold in TARGETS:
            src_pdb = Path("benchmarks") / f"{pid.lower()}.pdb"
            rec_pdb = tmp_dir / f"{pid}_rec.pdb"
            pep_ref = tmp_dir / f"{pid}_pep_ref.pdb"
            dn_pep = tmp_dir / f"{pid}_pep_dn.pdb"
            seq, ctr, box, std_ref = _extract_receptor_and_peptide(src_pdb, rec_pdb, pep_ref)

            conf = predict_secondary_structure_propensity(seq)
            build_biophysical_peptide(seq, dn_pep, conformation=conf)

            # 1. AMP-Screen Native Surface Docking
            t0 = time.perf_counter()
            res_as = dock_single_peptide_geometric(
                pep_id=pid,
                peptide_pdb=dn_pep,
                receptor_pdb=rec_pdb,
                pocket_spec={"center_x": float(ctr[0]), "center_y": float(ctr[1]), "center_z": float(ctr[2])},
                out_dir=tmp_dir / f"as_{pid}",
                receptor_chain="A",
            )
            as_time = time.perf_counter() - t0
            capri_as = evaluate_docked_complex(
                docked_pdb=Path(res_as["complex_pdb"]),
                reference_pdb=std_ref,
                docked_rec_chain="A",
                docked_pep_chain="B",
                ref_rec_chain="A",
                ref_pep_chain="B",
            )
            as_row = {
                "pdb_id": pid,
                "fold": fold,
                "seq": seq,
                "prior": conf,
                "method": "AMP-Screen Native",
                "l_rmsd_bb": capri_as["l_rmsd_backbone"],
                "i_rmsd": capri_as["i_rmsd"],
                "f_nat_pct": capri_as["f_nat_percent"],
                "capri": capri_as["capri_quality"],
                "runtime_s": round(as_time, 2),
            }
            results.append(as_row)

            # 2. Vina Rigid & 3. Vina Flexible
            rec_pdbqt = tmp_dir / f"{pid}_rec.pdbqt"
            lig_rigid_pdbqt = tmp_dir / f"{pid}_lig_rigid.pdbqt"
            lig_flex_pdbqt = tmp_dir / f"{pid}_lig_flex.pdbqt"
            _pdb_to_pdbqt(rec_pdb, rec_pdbqt, is_receptor=True, rigid_ligand=False)
            _pdb_to_pdbqt(dn_pep, lig_rigid_pdbqt, is_receptor=False, rigid_ligand=True)
            _pdb_to_pdbqt(dn_pep, lig_flex_pdbqt, is_receptor=False, rigid_ligand=False)

            vr = _run_vina(rec_pdbqt, lig_rigid_pdbqt, rec_pdb, std_ref, ctr, box, tmp_dir, f"{pid}_vina_rigid", exhaustiveness=4, timeout_s=180)
            vr.update({"pdb_id": pid, "fold": fold, "seq": seq, "prior": conf, "method": "AutoDock Vina (Rigid Conformer)"})
            results.append(vr)

            vf = _run_vina(rec_pdbqt, lig_flex_pdbqt, rec_pdb, std_ref, ctr, box, tmp_dir, f"{pid}_vina_flex", exhaustiveness=4, timeout_s=60)
            vf.update({"pdb_id": pid, "fold": fold, "seq": seq, "prior": conf, "method": "AutoDock Vina (Flexible)"})
            results.append(vf)

            vr_str = f"L={vr['l_rmsd_bb']:.2f} I={vr['i_rmsd']:.2f} F={vr['f_nat_pct']:.1f}% ({vr['capri']}, {vr['runtime_s']}s)" if vr["i_rmsd"] is not None else f"{vr['capri']} ({vr['runtime_s']}s)"
            vf_str = f"I={vf['i_rmsd']:.2f} F={vf['f_nat_pct']:.1f}% ({vf['capri']}, {vf['runtime_s']}s)" if vf["i_rmsd"] is not None else f"{vf['capri']} ({vf['runtime_s']}s)"
            print(f"[{pid}] AS: L={as_row['l_rmsd_bb']:.2f} I={as_row['i_rmsd']:.2f} F={as_row['f_nat_pct']:.1f}% ({as_row['capri']}, {as_row['runtime_s']}s) | "
                  f"Vina-Rigid: {vr_str} | Vina-Flex: {vf_str}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
