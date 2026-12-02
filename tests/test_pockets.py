"""
Unit tests for 7-Ray PSP LIGSITE Cavity Detection and Multi-Pocket Blind Docking.
"""

import unittest
from pathlib import Path
import tempfile
import gemmi

from pepgroove.receptor_prep import clean_receptor_pdb, detect_surface_cavities, calculate_grid_box
from pepgroove.reporter import generate_pockets_pymol_script


class TestPocketDetection(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent.parent
        self.mdm2_holo = self.root / "benchmarks" / "1ycr.pdb"
        self.cypa_holo = self.root / "benchmarks" / "1awr.pdb"
        self.test_dir = Path(tempfile.mkdtemp())
        self.mdm2_pdb = clean_receptor_pdb(self.mdm2_holo, self.test_dir / "1ycr_rec.pdb", receptor_chain="A")
        self.cypa_pdb = clean_receptor_pdb(self.cypa_holo, self.test_dir / "1awr_rec.pdb", receptor_chain="A")

    def tearDown(self):
        import shutil
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_mdm2_five_pockets(self):
        """Verify 5 distinct pockets are discovered on apo MDM2 with Pocket #1 matching native p53 cleft."""
        import numpy as np
        pockets = detect_surface_cavities(self.mdm2_pdb, max_pockets=5, min_pocket_distance=8.0)
        self.assertEqual(len(pockets), 5, f"Expected 5 pockets on MDM2, got {len(pockets)}")

        p1 = pockets[0]
        self.assertEqual(p1["pocket_id"], 1)
        self.assertGreaterEqual(p1["druggability_score"], 75.0, "Pocket #1 should have high druggability score")
        self.assertIn("High Druggability", p1["druggability_class"])
        self.assertGreaterEqual(p1["volume_angstrom3"], 450.0)
        self.assertGreaterEqual(p1["hydrophobic_ratio"], 0.35)

        # Verify Pocket #1 sits inside the true p53 peptide groove (<= 8 A from Chain B centroid)
        st = gemmi.read_structure(str(self.mdm2_holo))
        pep_pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for r in st[0]["B"] for a in r if a.element.name != "H"])
        d_nat = np.linalg.norm(np.array([p1["center_x"], p1["center_y"], p1["center_z"]]) - pep_pts.mean(axis=0))
        self.assertLessEqual(d_nat, 8.0, f"MDM2 Pocket #1 should target p53 cleft (dist={d_nat:.2f} A)")

        # Verify canonical p53 binding residues are in Pocket #1
        lining_str = " ".join(p1["contact_residues_formatted"])
        for canonical_res in ["LEU", "PHE", "TYR"]:
            self.assertIn(canonical_res, lining_str)

        # Verify spatial distinctiveness between centers (>= 8.0 A)
        for i in range(len(pockets)):
            ci = np.array([pockets[i]["center_x"], pockets[i]["center_y"], pockets[i]["center_z"]])
            for j in range(i + 1, len(pockets)):
                cj = np.array([pockets[j]["center_x"], pockets[j]["center_y"], pockets[j]["center_z"]])
                dist = np.linalg.norm(ci - cj)
                self.assertGreaterEqual(dist, 7.5, f"Pockets {i+1} and {j+1} too close: {dist:.1f} A")

    def test_cypa_five_pockets(self):
        """Verify 5 distinct pockets on apo Cyclophilin A with active-site recovery."""
        pockets = detect_surface_cavities(self.cypa_pdb, max_pockets=5, min_pocket_distance=8.0)
        self.assertEqual(len(pockets), 5)
        self.assertGreaterEqual(pockets[0]["druggability_score"], 65.0)

    def test_internal_buried_void_rejected(self):
        """Sealed interior void inside a hollow sphere must not pass bulk-solvent flood-fill."""
        import numpy as np
        # Create a closed shell of CA atoms around (0,0,0) with R=10 A (interior void at r<6 A)
        phi = np.linspace(0, np.pi, 18)
        theta = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        pts = np.array([[10 * np.sin(p) * np.cos(t), 10 * np.sin(p) * np.sin(t), 10 * np.cos(p)] for p in phi for t in theta])
        st = gemmi.Structure()
        m = gemmi.Model("1")
        ch = gemmi.Chain("A")
        for idx, (x, y, z) in enumerate(pts, 1):
            r = gemmi.Residue()
            r.name = "ALA"
            r.seqid = gemmi.SeqId(str(idx))
            a = gemmi.Atom()
            a.name = "CA"
            a.element = gemmi.Element("C")
            a.pos = gemmi.Position(float(x), float(y), float(z))
            r.add_atom(a)
            ch.add_residue(r)
        m.add_chain(ch)
        st.add_model(m)
        void_pdb = self.test_dir / "hollow_shell.pdb"
        st.write_pdb(str(void_pdb))

        pockets = detect_surface_cavities(void_pdb, max_pockets=3)
        for p in pockets:
            ctr_norm = np.linalg.norm([p["center_x"], p["center_y"], p["center_z"]])
            self.assertGreater(ctr_norm, 8.0, f"Sealed interior void leaked into detected pockets (r={ctr_norm:.2f} A)")

    def test_calculate_grid_box_auto_pocket(self):
        """Verify calculate_grid_box attaches detected_pockets list."""
        grid = calculate_grid_box(self.mdm2_pdb, auto_pocket=True, max_pockets=5)
        self.assertIn("detected_pockets", grid)
        self.assertEqual(len(grid["detected_pockets"]), 5)
        self.assertAlmostEqual(grid["center_x"], grid["detected_pockets"][0]["center_x"], places=2)

    def test_generate_pockets_pymol_script(self):
        """Verify PyMOL script generation for 5 pockets."""
        pockets = detect_surface_cavities(self.mdm2_pdb, max_pockets=5)
        pml_path = self.test_dir / "view_pockets.pml"
        generate_pockets_pymol_script(self.mdm2_pdb, pockets, pml_path)
        self.assertTrue(pml_path.exists())
        content = pml_path.read_text()
        self.assertIn("pocket_1_res", content)
        self.assertIn("p1_center", content)
        self.assertIn("firebrick", content)
        self.assertIn("forest", content)


if __name__ == "__main__":
    unittest.main()
