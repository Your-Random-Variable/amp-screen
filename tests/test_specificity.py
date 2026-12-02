"""Unit tests for v1.15.0 specificity heads, within-family residual ranker, and covalent detection."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from pepgroove.ml_scorer import MLPeptideScorer, detect_cyclic_and_covalent_flags
from pepgroove.specificity import (
    build_pocket_comp_matrix,
    encode_sequence_tokens,
    extract_pocket_signature,
    extract_sequence_order_features,
    fit_specificity_bundle,
    predict_specificity_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COVALENT_FIXTURE = REPO_ROOT / "benchmarks" / "external_test_set" / "1cp3.pdb"


class TestSpecificityAndCovalent(unittest.TestCase):
    def test_sequence_order_features_and_tokens(self):
        seqs = ["RPKPQQFFGLM", "MLGFQQPKPRG"]
        feats = extract_sequence_order_features(seqs)
        self.assertEqual(feats.shape, (2, 47))
        self.assertTrue(np.all(np.isfinite(feats)))
        # Proline PxxP / N-term R indicator differs after reversal
        self.assertNotAlmostEqual(float(np.sum(np.abs(feats[0] - feats[1]))), 0.0)

        toks = encode_sequence_tokens(seqs, max_len=20)
        self.assertEqual(toks.shape, (2, 20))
        self.assertTrue((toks[:, :11] > 0).all())
        self.assertTrue((toks[:, 11:] == 0).all())

    def test_covalent_nucleophilic_detection_and_pocket_signature(self):
        self.assertTrue(COVALENT_FIXTURE.exists(), f"Missing fixture: {COVALENT_FIXTURE}")
        is_cyc, is_cov = detect_cyclic_and_covalent_flags(
            COVALENT_FIXTURE, receptor_chain="A", peptide_chain="B"
        )
        self.assertEqual(is_cov, 1.0, "1CP3 caspase-3 covalent complex must be detected")
        self.assertIn(is_cyc, (0.0, 1.0))

        sig = extract_pocket_signature(COVALENT_FIXTURE, receptor_chain="A", peptide_chain="B")
        self.assertEqual(sig.shape, (5,))
        self.assertEqual(sig[4], 1.0)
        comp = build_pocket_comp_matrix(["DEVD", "AAAA"], np.vstack([sig, sig]))
        self.assertEqual(comp.shape, (2, 8))
        self.assertTrue(np.all(np.isfinite(comp)))

    def test_synthetic_specificity_bundle_fit_and_predict(self):
        rng = np.random.default_rng(7)
        seqs = [
            "RPKPQQFFGLM", "KPGFGVGRGL", "YGGFLRRIRPK", "DEFGHIKLMNP",
            "STWEILADDDD", "GAAKCRVFSP", "EPKLLLKINLK", "VLSSSSCGSNS",
            "GALHSPQYIFG", "EDLWLQEVSNL", "LSFPTTKTYFP", "VVYPWTQRFFE",
            "SIFDDDMDDIF", "NLFDDNIDIFA", "MRTEPRPPAP", "FNARRKLKGAI",
        ]
        n = len(seqs)
        groups = np.arange(n)
        pep_emb = rng.normal(size=(n, 32))
        rec_emb = pep_emb + 0.05 * rng.normal(size=(n, 32))
        pkt_sig = np.zeros((n, 5), dtype=float)
        bundle = fit_specificity_bundle(
            seqs_tr=seqs,
            pep_emb_tr=pep_emb,
            rec_emb_tr=rec_emb,
            groups_tr=groups,
            rec_pkt_sig_tr=pkt_sig,
            seed=7,
            epochs=6,
        )
        preds = predict_specificity_bundle(bundle, seqs[:4], pep_emb[:4], rec_emb[:4], pkt_sig[:4])
        self.assertEqual(set(preds.keys()), {"clip_cos", "p_target", "p_order", "binder_probability"})
        self.assertEqual(preds["binder_probability"].shape, (4,))
        self.assertTrue(np.all((preds["binder_probability"] >= 0.0) & (preds["binder_probability"] <= 1.0)))

    def test_default_scorer_specificity_outputs_and_roundtrip(self):
        scorer = MLPeptideScorer()
        self.assertTrue(scorer.is_calibrated)
        self.assertIsNotNone(scorer.specificity_bundle, "v1.15 default model must bundle specificity heads")
        rec_seq = (
            "SGISLDNSYKMDYPEMGLCIIINNKNFHKSTGMTSRSGTDVDAANLRETFRNLKYEVRNKNDLTREEIVELMRDVSKEDHSKRSSFVCVLLSHGEEGIIFGTNGPVDLKKITNFFRGDRCRSLTGKPKLFIIQACRGTELDCGIETDSGVDDDMACHKIPVEADFLYAYSTAPGYYSWRNSKDGSWFIQSLCAMLKQYADKLEFMHILTRVNRKVATEFESFSFDATFHAKKQIPCIVSMLTKELYFYH"
        )
        res = scorer.score_complex(
            COVALENT_FIXTURE,
            hit_meta={"sequence": "DEVD", "receptor_seq": rec_seq},
            receptor_chain="A",
            peptide_chain="B",
        )
        for key in (
            "binder_probability",
            "specificity_target_prob",
            "specificity_order_prob",
            "specificity_class",
        ):
            self.assertIn(key, res)
        self.assertGreaterEqual(res["binder_probability"], 0.0)
        self.assertLessEqual(res["binder_probability"], 1.0)
        self.assertIn("overall_recommendation", res["interpretation"])

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "spec_roundtrip.joblib"
            scorer.save_model(out_p)
            reloaded = MLPeptideScorer(model_path=out_p)
            self.assertIsNotNone(reloaded.specificity_bundle)
            res2 = reloaded.score_complex(
                COVALENT_FIXTURE,
                hit_meta={"sequence": "DEVD", "receptor_seq": rec_seq},
                receptor_chain="A",
                peptide_chain="B",
            )
            self.assertAlmostEqual(res["binder_probability"], res2["binder_probability"], places=5)


if __name__ == "__main__":
    unittest.main()
