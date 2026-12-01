#!/usr/bin/env python3
"""
External Baselines & Provenance Audit for AMP-Screen (v1.13.0):
  1. Run PRODIGY (prodigy-prot 2.5.1) across all 52 external benchmark PDBs,
     compute Cohort 1-4 metrics with 2,000-resample bootstrap 95% CIs and
     Steiger's Z-test against AMP-Screen (Crystal & De Novo Docked).
  2. Audit training dataset source provenance, PDB release dates, receptor
     family clustering, and Cohorts 1-4 receptor identity distributions.
  3. Query RCSB Search + GraphQL API for post-2022 (2023-2025) protein-peptide
     complexes with experimental binding affinity (Kd/Ki/IC50) to attempt a
     strict temporal holdout evaluation.
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from scripts.run_reviewer_controls import bootstrap_ci, steiger_z_and_boot_diff

EXT_DIR = Path("benchmarks/external_test_set")
DATA_CSV = Path("amp_screen/data/pdbbind_peptide_affinity_dataset.csv")
OUT_JSON = Path("benchmarks/prodigy_and_audit_report.json")


def run_prodigy_single(pdb_path: Path):
    cmd = ["/home/lab202/miniconda3/bin/prodigy", "--selection", "A", "B", "-q", str(pdb_path)]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        return None, dt, res.stderr.strip()
    for line in res.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                return float(parts[-1]), dt, None
            except ValueError:
                pass
    return None, dt, f"Unparsed output: {res.stdout.strip()}"


def query_rcsb_dates(pdb_ids):
    dates = {}
    clean_ids = sorted(set(str(p).strip().upper()[:4] for p in pdb_ids if len(str(p).strip()) >= 4))
    for i in range(0, len(clean_ids), 150):
        chunk = clean_ids[i:i + 150]
        q = """query($ids: [String!]!) {
          entries(entry_ids: $ids) {
            rcsb_id
            rcsb_accession_info {
              initial_release_date
              deposit_date
            }
          }
        }"""
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=json.dumps({"query": q, "variables": {"ids": chunk}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode())
            for ent in (data.get("data") or {}).get("entries") or []:
                info = ent.get("rcsb_accession_info") or {}
                dates[ent["rcsb_id"]] = (info.get("initial_release_date") or "")[:10]
        except Exception as e:
            print(f"RCSB date chunk error: {e}")
    return dates


def query_rcsb_post2022_peptides():
    search_payload = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_accession_info.initial_release_date",
                        "operator": "greater_or_equal",
                        "value": "2023-01-01T00:00:00Z",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "equals",
                        "value": 2,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_binding_affinity.type",
                        "operator": "in",
                        "value": ["Kd", "Ki", "IC50"],
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 250}},
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(search_payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode()
        if not raw.strip():
            return []
        res = json.loads(raw)
        ids = [r["identifier"] for r in res.get("result_set", [])]
    except Exception as e:
        print(f"RCSB search error: {e}")
        return []

    if not ids:
        return []

    candidates = []
    for i in range(0, len(ids), 100):
        chunk = ids[i:i + 100]
        q = """query($ids: [String!]!) {
          entries(entry_ids: $ids) {
            rcsb_id
            rcsb_accession_info { initial_release_date }
            rcsb_entry_info { resolution_combined }
            rcsb_binding_affinity { type value unit provenance_code }
            polymer_entities {
              entity_poly {
                rcsb_sample_sequence_length
                pdbx_strand_id
                pdbx_seq_one_letter_code_can
                type
              }
            }
          }
        }"""
        req = urllib.request.Request(
            "https://data.rcsb.org/graphql",
            data=json.dumps({"query": q, "variables": {"ids": chunk}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode())
        for ent in (data.get("data") or {}).get("entries") or []:
            pes = ent.get("polymer_entities") or []
            polys = [p.get("entity_poly") or {} for p in pes]
            lens = sorted([p.get("rcsb_sample_sequence_length", 0) for p in polys])
            if len(lens) == 2 and 5 <= lens[0] <= 25 and lens[1] >= 50:
                candidates.append(ent)
    return candidates


def main():
    df_ext = pd.read_csv(EXT_DIR / "external_benchmark_results.csv")
    df_aud = pd.read_csv(EXT_DIR / "external_receptor_homology_audit.csv")
    df_n52 = pd.read_csv("benchmarks/n52_docking_and_scoring_results.csv")
    df_tr = pd.read_csv(DATA_CSV)

    # 1. PRODIGY across N=52
    print("=== 1. PRODIGY (v2.5.1) ACROSS N=52 CRYSTAL COMPLEXES ===")
    prodigy_dgs = []
    prodigy_times = []
    prodigy_rows = []
    for _, row in df_ext.iterrows():
        pdb_id = str(row["pdb_id"]).lower()
        pdb_path = EXT_DIR / f"{pdb_id}.pdb"
        dg, dt, err = run_prodigy_single(pdb_path)
        prodigy_dgs.append(dg if dg is not None else np.nan)
        prodigy_times.append(dt)
        prodigy_rows.append({"pdb_id": pdb_id.upper(), "prodigy_dg": dg, "time_s": round(dt, 3), "error": err})
        if err:
            print(f"  WARN {pdb_id}: {err}")

    p_prodigy = np.array(prodigy_dgs, dtype=float)
    valid_mask = ~np.isnan(p_prodigy)
    print(f"PRODIGY succeeded on {valid_mask.sum()}/{len(df_ext)} complexes (mean time {np.mean(prodigy_times):.2f}s/complex)")

    y_ext = df_ext["exp_delta_g"].values
    p_crys = df_ext["ml_delta_g"].values
    p_dn = df_n52["denovo_ml_delta_g"].values

    c1 = valid_mask.copy()
    c2 = valid_mask & df_ext["is_signaling_cohort"].values
    c3 = valid_mask & df_ext["is_sequence_disjoint_cohort"].values
    c4 = c3 & df_aud["is_homolog_disjoint_lt35"].values
    cohorts = [("Cohort 1", c1), ("Cohort 2", c2), ("Cohort 3", c3), ("Cohort 4", c4)]

    prodigy_summary = {}
    steiger_vs_prodigy = {}
    for cname, m in cohorts:
        bp = bootstrap_ci(y_ext[m], p_prodigy[m])
        prodigy_summary[cname] = bp
        sc = steiger_z_and_boot_diff(y_ext[m], p_crys[m], p_prodigy[m])
        sd = steiger_z_and_boot_diff(y_ext[m], p_dn[m], p_prodigy[m])
        steiger_vs_prodigy[cname] = {"crystal_vs_prodigy": sc, "denovo_vs_prodigy": sd}
        print(f"  {cname} (N={bp['n']}) PRODIGY: r={bp['r']} {bp['r_ci95']}, rho={bp['rho']}, MAE={bp['mae']} {bp['mae_ci95']}, RMSE={bp['rmse']}, AUC(<100nM)={bp['auc_100nm']}, AUC(<1uM)={bp['auc_1um']}")
        print(f"     Steiger Crystal vs PRODIGY: dr={sc['delta_r']:+.3f} (p={sc['steiger_p']:.4f}) | DeNovo vs PRODIGY: dr={sd['delta_r']:+.3f} (p={sd['steiger_p']:.4f})")

    # 2. Provenance, Dates, Family Clustering & Homology Audit
    print("\n=== 2. DATASET PROVENANCE, FAMILY CLUSTERING & RELEASE DATES ===")
    m_aud = df_ext.merge(df_aud, on="pdb_id")
    coh_aud = {}
    for cname, mask in cohorts:
        sub = m_aud[mask]
        vals = sub["max_train_receptor_seq_identity"].values
        coh_aud[cname] = {
            "n": int(len(sub)),
            "rec_id_min": round(float(vals.min()), 1),
            "rec_id_median": round(float(np.median(vals)), 1),
            "rec_id_max": round(float(vals.max()), 1),
            "n_homolog_ge35": int((vals >= 35.0).sum()),
            "pep_id_median": round(float(sub["max_train_peptide_seq_identity"].median() * 100), 1),
            "pep_id_max": round(float(sub["max_train_peptide_seq_identity"].max() * 100), 1),
        }
        print(f"  {cname} (N={len(sub)}): max_rec_id min={coh_aud[cname]['rec_id_min']}%, med={coh_aud[cname]['rec_id_median']}%, max={coh_aud[cname]['rec_id_max']}%, >=35%={coh_aud[cname]['n_homolog_ge35']}")

    tr_dates = query_rcsb_dates(df_tr["pdb_id"].tolist())
    ext_dates = query_rcsb_dates(df_ext["pdb_id"].tolist())
    tr_years = sorted([int(d[:4]) for d in tr_dates.values() if len(d) >= 4])
    ext_years = sorted([int(d[:4]) for d in ext_dates.values() if len(d) >= 4])
    print(f"  Training PDB release years (resolved {len(tr_years)}/{len(df_tr)}): min={min(tr_years)}, median={int(np.median(tr_years))}, max={max(tr_years)}, >=2023={sum(y >= 2023 for y in tr_years)}")
    print(f"  External PDB release years (resolved {len(ext_years)}/{len(df_ext)}): min={min(ext_years)}, median={int(np.median(ext_years))}, max={max(ext_years)}")

    # 3. Query RCSB for genuine 2023-2025 post-cutoff complexes
    print("\n=== 3. QUERYING RCSB FOR POST-2022 PROTEIN-PEPTIDE AFFINITY CANDIDATES ===")
    cands = query_rcsb_post2022_peptides()
    print(f"  Found {len(cands)} candidate 2-polymer post-2022 RCSB complexes with 5-25 aa peptide & structured affinity")
    cand_summary = []
    for c in cands[:25]:
        affs = c.get("rcsb_binding_affinity") or []
        pes = [p.get("entity_poly") or {} for p in (c.get("polymer_entities") or [])]
        cand_summary.append({
            "pdb_id": c["rcsb_id"],
            "release_date": (c.get("rcsb_accession_info") or {}).get("initial_release_date", "")[:10],
            "lengths": [p.get("rcsb_sample_sequence_length") for p in pes],
            "affinities": affs,
        })
        print(f"    {c['rcsb_id']} ({cand_summary[-1]['release_date']}): lens={cand_summary[-1]['lengths']}, affs={affs[:2]}")

    out = {
        "prodigy_n52_rows": prodigy_rows,
        "prodigy_mean_time_s": round(float(np.mean(prodigy_times)), 3),
        "prodigy_cohorts": prodigy_summary,
        "steiger_vs_prodigy": steiger_vs_prodigy,
        "cohort_homology_audit": coh_aud,
        "training_release_years": {
            "resolved": len(tr_years),
            "min": min(tr_years) if tr_years else None,
            "median": int(np.median(tr_years)) if tr_years else None,
            "max": max(tr_years) if tr_years else None,
            "ge_2023": int(sum(y >= 2023 for y in tr_years)),
        },
        "external_release_years": {
            "resolved": len(ext_years),
            "min": min(ext_years) if ext_years else None,
            "median": int(np.median(ext_years)) if ext_years else None,
            "max": max(ext_years) if ext_years else None,
        },
        "post2022_rcsb_candidates_count": len(cands),
        "post2022_rcsb_candidates": cand_summary,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
