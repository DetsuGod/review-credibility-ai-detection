"""Generate E_Nhom and E_HQ enrichment feature tables (Task 30, Plan §8.2).

Usage:
    $env:PYTHONPATH="03_SourceCode"
    python 03_SourceCode/scripts/05_enrich_b5.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.config import seed as _config_seed
from src.data.split import load_split
from src.enrich.features import build_e_hq, build_e_nhom, save_enriched_splits
from src.logger import get_logger
from src.paths import DATA, RESULTS

logger = get_logger("enrich_b5")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OOF E_Nhom and E_HQ parquet tables (Task 30).")
    parser.add_argument(
        "--cluster-oof",
        type=Path,
        default=DATA / "enriched" / "cluster_oof.parquet",
        help="Path to Task 29 cluster_oof.parquet",
    )
    parser.add_argument(
        "--cluster-pipeline",
        type=Path,
        default=DATA / "enriched" / "cluster_pipeline.joblib",
        help="Path to Task 29 cluster_pipeline.joblib (used only if --include-test is set at T6)",
    )
    parser.add_argument("--hq-model", choices=["ridge", "lightgbm"], default="ridge")
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Include locked test split (ONLY allowed once at T6 final evaluation).",
    )
    args = parser.parse_args()

    seed_val = _config_seed()
    df_train = load_split("train")
    df_val = load_split("val")
    df_test = load_split("test") if args.include_test else None

    if not args.cluster_oof.exists():
        raise FileNotFoundError(
            f"Missing {args.cluster_oof}. Run Task 29 (03_SourceCode/scripts/04_phan_tich.py) first."
        )
    cl_all = pd.read_parquet(args.cluster_oof)
    cl_train = cl_all[cl_all["split"] == "train"].reset_index(drop=True)
    cl_val = cl_all[cl_all["split"] == "val"].reset_index(drop=True)

    cl_test = None
    if df_test is not None:
        if not args.cluster_pipeline.exists():
            raise FileNotFoundError(f"Missing {args.cluster_pipeline} required for --include-test.")
        pipe = joblib.load(args.cluster_pipeline)
        cl_test = pipe.transform(df_test)

    logger.info("Building E_Nhom (OOF cluster fake rates + Task 29 cluster/outlier cols)...")
    e_nhom = build_e_nhom(
        df_train=df_train,
        cluster_train=cl_train,
        df_val=df_val,
        cluster_val=cl_val,
        df_test=df_test,
        cluster_test=cl_test,
    )
    meta_nhom = save_enriched_splits(
        e_nhom,
        out_path=DATA / "enriched" / "e_nhom.parquet",
        meta_path=RESULTS / "b5_phan_tich_lam_giau" / "e_nhom_meta.json",
    )
    logger.info("Saved e_nhom.parquet (sha256=%s)", meta_nhom["sha256"][:12])

    logger.info("Building E_HQ (OOF %s rating regressor + OOF product rating deviation)...", args.hq_model)
    e_hq = build_e_hq(
        df_train=df_train,
        df_val=df_val,
        df_test=df_test,
        model_type=args.hq_model,
        seed=seed_val,
    )
    meta_hq = save_enriched_splits(
        e_hq,
        out_path=DATA / "enriched" / "e_hq.parquet",
        meta_path=RESULTS / "b5_phan_tich_lam_giau" / "e_hq_meta.json",
    )
    logger.info("Saved e_hq.parquet (sha256=%s)", meta_hq["sha256"][:12])


if __name__ == "__main__":
    main()
