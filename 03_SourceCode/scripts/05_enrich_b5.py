"""Generate v1 E_Nhom and E_HQ enrichment feature tables across v1_opspam & v1_deception (Task 30, Plan §8.2).

Usage:
    $env:PYTHONPATH="03_SourceCode"
    python 03_SourceCode/scripts/05_enrich_b5.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import seed as _config_seed
from src.data.split import load_split
from src.enrich.features import (
    CLUSTER_CONTINUOUS_COLS,
    E_HQ_POLARITY_COLS,
    TIER1_FORBIDDEN_ENRICH_COLS,
    build_e_hq,
    build_e_nhom,
    evaluate_e_hq_polarity_oof,
    save_enriched_splits,
)
from src.logger import get_logger
from src.paths import DATA, PROCESSED_DATA, RESULTS

logger = get_logger("enrich_b5")


def _load_v1_scopes(include_test: bool = False) -> dict[str, dict[str, Any]]:
    """Load the 3 locked v1 scopes separately (never merges OpSpam & Deception)."""
    op_dir = PROCESSED_DATA / "v1_opspam"
    dec_dir = PROCESSED_DATA / "v1_deception"

    op_tr = load_split("train", processed_dir=op_dir)
    op_val = load_split("val", processed_dir=op_dir)
    op_te = load_split("test", processed_dir=op_dir) if include_test else None

    dec_tr = load_split("train", processed_dir=dec_dir)
    dec_val = load_split("val", processed_dir=dec_dir)
    dec_te = load_split("test", processed_dir=dec_dir) if include_test else None

    return {
        "T1_S2_v1_opspam": {
            "data_version": "v1-opspam",
            "tier": "T1",
            "train": op_tr[op_tr["source"] == "S2"].reset_index(drop=True),
            "val": op_val[op_val["source"] == "S2"].reset_index(drop=True),
            "test": op_te[op_te["source"] == "S2"].reset_index(drop=True) if op_te is not None else None,
            "include_fake_rate": False,
            "build_hq": False,
        },
        "T2_v1_opspam": {
            "data_version": "v1-opspam",
            "tier": "T2",
            "train": op_tr[op_tr["source"] == "S1"].reset_index(drop=True),
            "val": op_val[op_val["source"] == "S1"].reset_index(drop=True),
            "test": op_te[op_te["source"] == "S1"].reset_index(drop=True) if op_te is not None else None,
            "include_fake_rate": True,
            "build_hq": True,
        },
        "T2_v1_deception": {
            "data_version": "v1-deception",
            "tier": "T2",
            "train": dec_tr.reset_index(drop=True),
            "val": dec_val.reset_index(drop=True),
            "test": dec_te.reset_index(drop=True) if dec_te is not None else None,
            "include_fake_rate": True,
            "build_hq": True,
        },
    }


def _transform_cluster_test(scope_name: str, df_test: pd.DataFrame, enriched_dir: Path) -> pd.DataFrame:
    pipe_path = enriched_dir / f"cluster_pipeline_{scope_name}.joblib"
    if not pipe_path.exists():
        raise FileNotFoundError(f"Missing {pipe_path} required for --include-test.")
    pipe = joblib.load(pipe_path)
    out = pipe.transform(df_test)
    if "review_id" not in out.columns and "review_id" in df_test.columns:
        out.insert(0, "review_id", df_test["review_id"].to_numpy())
    if "pham_vi" not in out.columns:
        out.insert(0, "pham_vi", scope_name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build v1 OOF E_Nhom and E_HQ parquet tables (Task 30).")
    parser.add_argument(
        "--cluster-oof",
        type=Path,
        default=DATA / "enriched" / "cluster_oof.parquet",
        help="Path to Task 29 v1 cluster_oof.parquet",
    )
    parser.add_argument("--hq-model", choices=["logreg", "ridge"], default="logreg")
    parser.add_argument("--smoothing", type=float, default=10.0)
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Include locked test split (ONLY allowed once at T6 final evaluation).",
    )
    args = parser.parse_args()

    seed_val = _config_seed()
    if not args.cluster_oof.exists():
        raise FileNotFoundError(
            f"Missing {args.cluster_oof}. Run Task 29 (03_SourceCode/scripts/04_phan_tich.py) first."
        )

    b5_dir = RESULTS / "b5_phan_tich_lam_giau"
    cl_meta_path = b5_dir / "cluster_oof_meta.json"
    cl_meta = json.loads(cl_meta_path.read_text(encoding="utf-8")) if cl_meta_path.exists() else {}

    cl_all = pd.read_parquet(args.cluster_oof)
    if "pham_vi" not in cl_all.columns:
        raise ValueError(
            f"{args.cluster_oof} does not contain 'pham_vi'. Make sure you generated v1 cluster_oof.parquet (Task 29)."
        )
    cl_train_all = cl_all[cl_all["split"] == "train"].reset_index(drop=True)
    cl_val_all = cl_all[cl_all["split"] == "val"].reset_index(drop=True)

    scopes = _load_v1_scopes(include_test=args.include_test)
    enriched_dir = DATA / "enriched"

    # 1. Build E_Nhom across all 3 scopes separately
    nhom_frames: list[pd.DataFrame] = []
    nhom_scope_summary: dict[str, Any] = {}
    for scope_name, spec in scopes.items():
        logger.info("Building E_Nhom for scope=%s (include_fake_rate=%s)...", scope_name, spec["include_fake_rate"])
        cl_te = (
            _transform_cluster_test(scope_name, spec["test"], enriched_dir)
            if spec["test"] is not None
            else None
        )
        res = build_e_nhom(
            df_train=spec["train"],
            cluster_train=cl_train_all,
            df_val=spec["val"],
            cluster_val=cl_val_all,
            df_test=spec["test"],
            cluster_test=cl_te,
            smoothing=args.smoothing,
            pham_vi=scope_name,
            include_fake_rate=spec["include_fake_rate"],
        )
        scope_counts: dict[str, int] = {}
        for sp_name, df_sp in res.items():
            part = df_sp.copy()
            part.insert(1, "data_version", spec["data_version"])
            part.insert(2, "split", sp_name)
            nhom_frames.append(part)
            scope_counts[sp_name] = len(part)

        nhom_scope_summary[scope_name] = {
            "data_version": spec["data_version"],
            "tier": spec["tier"],
            "rows": scope_counts,
            "include_fake_rate": bool(spec["include_fake_rate"]),
            "recommended_continuous_cols": list(CLUSTER_CONTINUOUS_COLS),
            "columns": list(res["train"].columns),
        }

    meta_nhom = save_enriched_splits(
        nhom_frames,
        out_path=enriched_dir / "e_nhom.parquet",
        meta_path=b5_dir / "e_nhom_meta.json",
        extra_meta={
            "task": 30,
            "nguoi_tao": "Kiệt",
            "seed": seed_val,
            "smoothing": float(args.smoothing),
            "cluster_oof_content_sha256": cl_meta.get("content_sha256", ""),
            "recommended_continuous_cols": list(CLUSTER_CONTINUOUS_COLS),
            "tier1_forbidden_cols": sorted(TIER1_FORBIDDEN_ENRICH_COLS),
            "pham_vi": nhom_scope_summary,
            "test_opened": bool(args.include_test),
            "luu_y": [
                "Lọc theo cột pham_vi trước khi ghép vào mô hình.",
                "Theo khuyến nghị Task 29 (km_trung_id_min=0.47 trên T2_v1_opspam), ưu tiên nhóm đặc trưng liên tục recommended_continuous_cols.",
                "T1_S2_v1_opspam không tính cluster_fake_rate_* để bảo vệ ranh giới Tầng 1 thuần văn bản.",
            ],
        },
    )
    logger.info(
        "Saved e_nhom.parquet (file_sha256=%s, content_sha256=%s)",
        meta_nhom["file_sha256"][:12],
        meta_nhom["content_sha256"][:12],
    )

    # 2. Build E_HQ (OOF text-only polarity regression) for the 2 Tier-2 scopes separately
    hq_frames: list[pd.DataFrame] = []
    hq_scope_summary: dict[str, Any] = {}
    for scope_name, spec in scopes.items():
        if not spec["build_hq"]:
            continue
        logger.info("Building E_HQ (OOF %s polarity regression, text-only) for scope=%s...", args.hq_model, scope_name)
        res = build_e_hq(
            df_train=spec["train"],
            df_val=spec["val"],
            df_test=spec["test"],
            model_type=args.hq_model,
            seed=seed_val,
            pham_vi=scope_name,
        )
        diag = evaluate_e_hq_polarity_oof(spec["train"], res["train"])
        scope_counts = {}
        for sp_name, df_sp in res.items():
            part = df_sp.copy()
            part.insert(1, "data_version", spec["data_version"])
            part.insert(2, "split", sp_name)
            hq_frames.append(part)
            scope_counts[sp_name] = len(part)

        hq_scope_summary[scope_name] = {
            "data_version": spec["data_version"],
            "tier": spec["tier"],
            "rows": scope_counts,
            "oof_diagnostics": diag,
            "feature_cols": list(E_HQ_POLARITY_COLS),
        }

    meta_hq = save_enriched_splits(
        hq_frames,
        out_path=enriched_dir / "e_hq.parquet",
        meta_path=b5_dir / "e_hq_meta.json",
        extra_meta={
            "task": 30,
            "nguoi_tao": "Kiệt",
            "seed": seed_val,
            "model_type": args.hq_model,
            "feature_cols": list(E_HQ_POLARITY_COLS),
            "text_only_inference": True,
            "tier1_forbidden_cols": sorted(TIER1_FORBIDDEN_ENRICH_COLS),
            "pham_vi": hq_scope_summary,
            "test_opened": bool(args.include_test),
            "luu_y": [
                "E_HQ bản v1 thay hồi quy rating (không tồn tại trên OpSpam/Deception) bằng hồi quy cực tính (polarity) OOF từ văn bản đã chuẩn hóa preprocess_text_series.",
                "Tuyệt đối không dùng cột polarity thô làm đặc trưng đầu vào lúc suy luận; chỉ xuất pol_prob_oof, pol_conf_oof, pol_entropy_oof.",
                "Chỉ dùng cho Tầng 2 (T2_v1_opspam và T2_v1_deception fit tách riêng, không gộp); cấm ở Tầng 1.",
            ],
        },
    )
    logger.info(
        "Saved e_hq.parquet (file_sha256=%s, content_sha256=%s)",
        meta_hq["file_sha256"][:12],
        meta_hq["content_sha256"][:12],
    )


if __name__ == "__main__":
    main()
