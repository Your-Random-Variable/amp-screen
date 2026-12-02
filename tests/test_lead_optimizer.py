"""
Test suite for LeadOptimizer, interface relaxation, and in silico mutation scanning.
"""

from pathlib import Path
import unittest
import gemmi
import numpy as np

from pepgroove.lead_optimizer import (
    relax_complex_interface,
    mutate_peptide_residue,
    LeadOptimizer,
    HAS_OPENBABEL
)
from pepgroove.physics_engine import calculate_haddock_physics_score


class TestLeadOptimizer(unittest.TestCase):
    def setUp(self):
        self.cpx_path = Path("benchmarks/1cka.pdb")

    def test_mutate_peptide_residue(self):
        self.assertTrue(self.cpx_path.exists(), "Benchmark 1CKA complex missing in benchmarks/")

        st = gemmi.read_structure(str(self.cpx_path))
        orig_res = st[0]["B"][3]
        self.assertEqual(orig_res.name, "ALA")
        ca_orig = orig_res.find_atom("CA", "*").pos

        # Mutate to PHE (F)
        mutate_peptide_residue(st, "B", 3, "F")
        mut_res = st[0]["B"][3]
        self.assertEqual(mut_res.name, "PHE")
        ca_mut = mut_res.find_atom("CA", "*").pos

        # Verify backbone CA coordinate was preserved exactly
        dist = np.sqrt((ca_orig.x - ca_mut.x)**2 + (ca_orig.y - ca_mut.y)**2 + (ca_orig.z - ca_mut.z)**2)
        self.assertLess(dist, 1e-4, f"Backbone CA moved during mutation (dist={dist})")

        # Verify all expected phenylalanine sidechain atoms are present
        atom_names = {a.name for a in mut_res}
        expected = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"}
        self.assertTrue(expected.issubset(atom_names), f"Missing PHE atoms: {expected - atom_names}")

    def test_interface_relaxation(self):
        out_rel = Path("benchmarks/test_lead_opt_rel.pdb")
        out_rel.unlink(missing_ok=True)

        if not HAS_OPENBABEL:
            # Verify graceful fallback copy behavior
            relax_complex_interface(self.cpx_path, out_rel, receptor_chain="A", peptide_chain="B", steps=15)
            self.assertTrue(out_rel.exists() and out_rel.stat().st_size > 0)
            out_rel.unlink(missing_ok=True)
            return

        # Run force-field relaxation
        relax_complex_interface(self.cpx_path, out_rel, receptor_chain="A", peptide_chain="B", steps=25)
        self.assertTrue(out_rel.exists() and out_rel.stat().st_size > 0)

        st_orig = gemmi.read_structure(str(self.cpx_path))
        st_rel = gemmi.read_structure(str(out_rel))

        orig_pep = np.array([[a.pos.x, a.pos.y, a.pos.z] for m in st_orig for c in m if c.name == "B" for r in c for a in r])
        rel_pep = np.array([[a.pos.x, a.pos.y, a.pos.z] for m in st_rel for c in m if c.name == "B" for r in c for a in r])
        self.assertEqual(len(orig_pep), len(rel_pep), "Peptide atom counts must match")
        pep_shifts = np.linalg.norm(orig_pep - rel_pep, axis=1)
        max_shift = float(np.max(pep_shifts))
        self.assertGreater(max_shift, 1e-3, f"Force-field relaxation did not move peptide atoms (max_shift={max_shift:.6f} A)")

        orig_rec = np.array([[a.pos.x, a.pos.y, a.pos.z] for m in st_orig for c in m if c.name == "A" for r in c for a in r])
        rel_rec = np.array([[a.pos.x, a.pos.y, a.pos.z] for m in st_rel for c in m if c.name == "A" for r in c for a in r])
        rec_shift = float(np.max(np.linalg.norm(orig_rec - rel_rec, axis=1)))
        self.assertLess(rec_shift, 1e-4, f"Receptor atoms moved during relaxation (max_rec_shift={rec_shift:.6f} A)")

        score_rel = calculate_haddock_physics_score(out_rel, receptor_chain="A", peptide_chain="B")
        self.assertLess(score_rel["haddock_score"], 0.0, "Relaxed structure must have negative binding score")
        out_rel.unlink(missing_ok=True)

    def test_lead_optimizer_execution(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir) / "test_lead_opt"
            optimizer = LeadOptimizer(
                complex_pdb=self.cpx_path,
                receptor_chain="A",
                peptide_chain="B",
                out_dir=out_dir
            )

            # Test Alanine scan
            ala_res = optimizer.run_alanine_scan(threads=2)
            self.assertEqual(len(ala_res), 9, f"Expected 9 residues in alanine scan, got {len(ala_res)}")

            # Verify hotspot detection on core interface Leucine (Leu5)
            l5_scan = [r for r in ala_res if r["position"] == 5][0]
            self.assertGreater(l5_scan["delta_haddock"], 3.0, f"Leu5 was not identified as hotspot: {l5_scan['delta_haddock']}")

            # Test Lead Optimization on position 4
            variants = optimizer.run_lead_optimization(
                candidate_positions=[4],
                candidate_amino_acids=["W", "Y", "F"],
                top_n=3,
                threads=2
            )
            self.assertGreater(len(variants), 0, "No variants returned from lead optimization")
            top_var = variants[0]
            self.assertIn("mutation", top_var)
            self.assertIn("delta_delta_g", top_var)
            self.assertIn("mechanism", top_var)

    def test_flexible_receptor_sidechain_relaxation(self):
        """Verify local sub-box relaxation frees nearby receptor sidechains while freezing backbone & distant atoms."""
        if not HAS_OPENBABEL:
            return
        out_rel = Path("benchmarks/test_lead_opt_flex_rel.pdb")
        out_rel.unlink(missing_ok=True)
        try:
            st_orig = gemmi.read_structure(str(self.cpx_path))
            ca_pos = st_orig[0]["B"][3].find_atom("CA", "*").pos
            focal = (ca_pos.x, ca_pos.y, ca_pos.z)

            relax_complex_interface(
                self.cpx_path,
                out_rel,
                receptor_chain="A",
                peptide_chain="B",
                steps=25,
                forcefield="UFF",
                flexible_receptor_radius=6.0,
                focal_point=focal,
                subbox_radius=10.5,
            )
            self.assertTrue(out_rel.exists() and out_rel.stat().st_size > 0)
            st_rel = gemmi.read_structure(str(out_rel))

            bb_shifts = []
            far_shifts = []
            near_sc_shifts = []
            farr = np.array(focal)
            for c_o, c_r in zip(st_orig[0]["A"], st_rel[0]["A"]):
                for a_o, a_r in zip(c_o, c_r):
                    if a_o.element.name == "H":
                        continue
                    p_o = np.array([a_o.pos.x, a_o.pos.y, a_o.pos.z])
                    p_r = np.array([a_r.pos.x, a_r.pos.y, a_r.pos.z])
                    sh = float(np.linalg.norm(p_o - p_r))
                    if a_o.name in ("N", "CA", "C", "O", "OXT"):
                        bb_shifts.append(sh)
                    elif np.linalg.norm(p_o - farr) > 6.5:
                        far_shifts.append(sh)
                    elif np.linalg.norm(p_o - farr) < 5.5:
                        near_sc_shifts.append(sh)

            self.assertLess(max(bb_shifts), 1e-4, "Receptor backbone must stay rigid")
            if far_shifts:
                self.assertLess(max(far_shifts), 1e-4, "Distant receptor sidechains must stay frozen")
            self.assertTrue(any(s > 1e-4 for s in near_sc_shifts), "Nearby receptor sidechains should relax locally")
        finally:
            out_rel.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
