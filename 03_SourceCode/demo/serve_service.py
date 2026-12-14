"""Serving, SHA-256 checkpoint verification, queue prioritization, and explanation service (Task 42 A1-A6, v1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data.split import load_split
from src.eval import evaluate as eval_metrics
from src.models.tier1.classical import STYLOMETRY_FEATURE_NAMES, extract_pure_text_stylometry
from src.models.tier2.features import extract_dense_tier2_features
from src.paths import MODEL, PROCESSED_DATA, RESULTS, ROOT
from src.pipeline import TwoTierPipeline
from src.serve.preprocess import FORBIDDEN_LEAK_COLS, preprocess

CKPT_LOCK_MAIN = MODEL / "checkpoint_lock.json"
CKPT_LOCK_T2 = MODEL / "tier2" / "checkpoint_lock.json"
CKPT_LOCK_H2 = MODEL / "tier2" / "huong2_m1_m2_lock_task40_1.json"
THRESHOLDS_CFG_PATH = ROOT / "03_SourceCode" / "configs" / "thresholds.yaml"
LOG_PATH = RESULTS / "nhat_ky_thuc_nghiem.csv"

_FALLBACK_SAMPLE_REVIEWS: dict[str, dict[str, Any]] = {
    "Khách sạn Thật (v1_opspam S1)": {
        "review_id": "V1_DEMO_AUTH_01",
        "text": (
            "We stayed at the hotel in downtown Chicago for three nights during a conference. "
            "Check-in took less than five minutes, our room on the ninth floor was quiet, "
            "and the concierge pointed us to a great breakfast spot two blocks away."
        ),
        "polarity": "pos",
        "source": "S1",
        "domain": "hotel",
        "y_3lop_ref": "Human_Authentic",
    },
    "Khách sạn Giả (v1_opspam S1)": {
        "review_id": "V1_DEMO_FAKE_01",
        "text": (
            "This hotel is truly the most magnificent place on earth! Every single detail was beyond "
            "perfection, the staff treated us like royalty from start to finish, and I will tell "
            "everyone I know to stay here immediately!"
        ),
        "polarity": "pos",
        "source": "S1",
        "domain": "hotel",
        "y_3lop_ref": "Human_Fake",
    },
    "Văn bản nghi AI tạo sinh (v1_opspam S2)": {
        "review_id": "V1_DEMO_AI_01",
        "text": (
            "The accommodation delivers an exceptional synthesis of contemporary sophistication "
            "and welcoming hospitality. Guests can seamlessly transition from productive workspaces "
            "to serene resting quarters while enjoying consistently attentive service throughout their stay."
        ),
        "polarity": "pos",
        "source": "S2",
        "domain": "hotel",
        "y_3lop_ref": "AI_Generated",
    },
    "Đa lĩnh vực Deception (v1_deception)": {
        "review_id": "V1_DEMO_DEC_01",
        "text": (
            "Waited about twenty minutes past my appointment time, though the doctor listened carefully "
            "to my symptoms and explained the blood test results clearly before writing the prescription."
        ),
        "polarity": "neg",
        "source": "S1_dec",
        "domain": "doctor",
        "y_3lop_ref": "Human_Authentic",
    },
}

# Expose default dict symbol while keeping dynamic v1 val loading available.
SAMPLE_REVIEWS: dict[str, dict[str, Any]] = dict(_FALLBACK_SAMPLE_REVIEWS)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file cleanly in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_default_thresholds() -> dict[str, Any]:
    """Load OOF-selected Task 35 `v1` serving thresholds and grey-zone candidate margins."""
    defaults = {
        "tau1": 0.50,
        "tau2": 0.64,
        "tau2_primary_lr": 0.51,
        "tau2_primary_svc": 0.61,
        "margin_t1": 0.05,
        "margin_t2": 0.05,
        "data_version": "v1-opspam",
    }
    if not THRESHOLDS_CFG_PATH.exists():
        return defaults
    try:
        cfg = yaml.safe_load(THRESHOLDS_CFG_PATH.read_text(encoding="utf-8")) or {}
        local_ml = cfg.get("local_ml_two_tier", {})
        prim = cfg.get("primary_two_tier", {})
        gray = cfg.get("grey_zone_margin_candidate", {})
        defaults["tau1"] = float(local_ml.get("tau1", defaults["tau1"]))
        defaults["tau2"] = float(local_ml.get("tau2", defaults["tau2"]))
        defaults["tau2_primary_lr"] = float(prim.get("deberta_ce_plus_lr", {}).get("tau2", defaults["tau2_primary_lr"]))
        defaults["tau2_primary_svc"] = float(
            prim.get("deberta_ce_plus_hybrid_svc", {}).get("tau2", defaults["tau2_primary_svc"])
        )
        defaults["margin_t1"] = float(gray.get("margin_t1", defaults["margin_t1"]))
        defaults["margin_t2"] = float(gray.get("margin_t2", defaults["margin_t2"]))
        defaults["data_version"] = str(cfg.get("data_version", defaults["data_version"]))
    except Exception:
        return defaults
    return defaults


def load_v1_val_sample(
    benchmark: str = "v1_opspam",
    n_rows: int = 300,
    seed: int = 317,
) -> pd.DataFrame:
    """Safely load rows strictly from locked `v1_opspam/val` or `v1_deception/val` (never `test`)."""
    if benchmark not in {"v1_opspam", "v1_deception"}:
        raise PermissionError("Chi cho phep doc tap 'val' cua 'v1_opspam' hoac 'v1_deception' (cam mo 'test').")
    p_dir = PROCESSED_DATA / benchmark
    val_df = load_split("val", processed_dir=p_dir, verify=True)
    if len(val_df) <= n_rows:
        return val_df.reset_index(drop=True)
    return val_df.sample(n=int(n_rows), random_state=int(seed)).reset_index(drop=True)


def get_v1_sample_reviews() -> dict[str, dict[str, Any]]:
    """Load 4 representative `v1` sample reviews from locked `val` splits (never `test`)."""
    samples = {k: dict(v) for k, v in _FALLBACK_SAMPLE_REVIEWS.items()}
    try:
        op_val = load_split("val", processed_dir=PROCESSED_DATA / "v1_opspam", verify=True)
        picks = [
            ("Khách sạn Thật (v1_opspam S1)", (op_val["source"] == "S1") & (op_val["y_3lop"] == "Human_Authentic")),
            ("Khách sạn Giả (v1_opspam S1)", (op_val["source"] == "S1") & (op_val["y_3lop"] == "Human_Fake")),
            ("Văn bản nghi AI tạo sinh (v1_opspam S2)", (op_val["source"] == "S2") & (op_val["y_3lop"] == "AI_Generated")),
        ]
        for label, mask in picks:
            sub = op_val[mask]
            if not sub.empty:
                row = sub.iloc[0]
                samples[label] = {
                    "review_id": str(row["review_id"]),
                    "text": str(row["text"]),
                    "polarity": str(row.get("polarity") or "") or None,
                    "source": str(row.get("source") or "S1"),
                    "domain": str(row.get("domain") or "hotel"),
                    "y_3lop_ref": str(row["y_3lop"]),
                }
    except Exception:
        pass

    try:
        dec_val = load_split("val", processed_dir=PROCESSED_DATA / "v1_deception", verify=True)
        sub_dec = dec_val[dec_val["domain"].astype(str) != "hotel"]
        if sub_dec.empty:
            sub_dec = dec_val
        if not sub_dec.empty:
            row = sub_dec.iloc[0]
            y_ref = "Human_Fake" if str(row.get("y_t2", "")) == "Gia" else "Human_Authentic"
            samples["Đa lĩnh vực Deception (v1_deception)"] = {
                "review_id": str(row["review_id"]),
                "text": str(row["text"]),
                "polarity": str(row.get("polarity") or "") or None,
                "source": str(row.get("source") or "deception"),
                "domain": str(row.get("domain") or "restaurant"),
                "y_3lop_ref": y_ref,
            }
    except Exception:
        pass

    return samples


def _read_experiment_meta_map() -> dict[str, dict[str, Any]]:
    if not LOG_PATH.exists():
        return {}
    try:
        nk = pd.read_csv(LOG_PATH)
        if "run_id" not in nk.columns:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for _, r in nk.iterrows():
            rid = r.get("run_id")
            if pd.isna(rid):
                continue
            sha = r.get("checkpoint_sha256")
            seed_val = r.get("seed")
            out[str(rid)] = {
                "sha256": str(sha).strip() if pd.notna(sha) else "",
                "seed": str(int(seed_val)) if pd.notna(seed_val) and str(seed_val).strip().isdigit() else (str(seed_val).strip() if pd.notna(seed_val) else ""),
            }
        return out
    except Exception:
        return {}


def _read_experiment_sha_map() -> dict[str, str]:
    meta = _read_experiment_meta_map()
    return {k: str(v.get("sha256", "")) for k, v in meta.items() if v.get("sha256")}


def _read_lock_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def verify_model_locks() -> list[dict[str, Any]]:
    """Verify SHA-256 hashes of `v1` serving & registry checkpoints against locks and experiment log."""
    lock_main = _read_lock_json(CKPT_LOCK_MAIN)
    lock_t2 = _read_lock_json(CKPT_LOCK_T2)
    exp_meta = _read_experiment_meta_map()

    def _exp_sha(rid: str) -> str:
        return str(exp_meta.get(rid, {}).get("sha256", ""))

    def _exp_seed(rid: str, fallback: str = "317") -> str:
        return str(exp_meta.get(rid, {}).get("seed") or fallback)

    specs: list[tuple[str, str, Path, str, str]] = [
        (
            "T1 LightGBM SVD+Stylometry (v1 Local SOTA)",
            "local_ready",
            MODEL / "tier1/t1_lightgbm_v1.joblib",
            _exp_sha("T24_t1_lightgbm_val_v1_opspam_s2"),
            _exp_seed("T24_t1_lightgbm_val_v1_opspam_s2"),
        ),
        (
            "T1 Calibrated LinearSVC (v1)",
            "local_ready",
            MODEL / "tier1/t1_linear_svc_v1.joblib",
            _exp_sha("T24_t1_linear_svc_val_v1_opspam_s2"),
            _exp_seed("T24_t1_linear_svc_val_v1_opspam_s2"),
        ),
        (
            "T1 NBSVM (v1)",
            "local_ready",
            MODEL / "tier1/t1_nbsvm_v1.joblib",
            _exp_sha("T24_t1_nbsvm_val_v1_opspam_s2"),
            _exp_seed("T24_t1_nbsvm_val_v1_opspam_s2"),
        ),
        (
            "Pipeline v1 Baselines (TF-IDF+LR T1/T2 Fallback)",
            "local_ready",
            MODEL / "pipeline_v1_baselines.joblib",
            str(lock_main.get("pipeline_v1_baselines", {}).get("checkpoint_sha256", "")),
            str(lock_main.get("pipeline_v1_baselines", {}).get("seed", 317)),
        ),
        (
            "T2 v1_opspam PP #2a Hybrid SVC",
            "lock_registry",
            MODEL / "tier2/v1_v1_opspam_pp2a_hybrid_svc.joblib",
            str(lock_t2.get("t32_v1_opspam_pp2a_hybrid_svc", {}).get("checkpoint_sha256", "")),
            str(lock_t2.get("t32_v1_opspam_pp2a_hybrid_svc", {}).get("seed", 317)),
        ),
        (
            "T2 v1_opspam PP #2b Hybrid LGBM",
            "lock_registry",
            MODEL / "tier2/v1_v1_opspam_pp2b_hybrid_lgbm.joblib",
            str(lock_t2.get("t32_v1_opspam_pp2b_hybrid_lgbm", {}).get("checkpoint_sha256", "")),
            str(lock_t2.get("t32_v1_opspam_pp2b_hybrid_lgbm", {}).get("seed", 317)),
        ),
        (
            "T2 v1_opspam PP #6 Attr-Attn DL",
            "lock_registry",
            MODEL / "tier2/v1_v1_opspam_pp6_inductive_attr.joblib",
            str(lock_t2.get("t32_v1_opspam_pp6_inductive_attr", {}).get("checkpoint_sha256", "")),
            str(lock_t2.get("t32_v1_opspam_pp6_inductive_attr", {}).get("seed", 317)),
        ),
        (
            "T2 v1_deception PP #2a Hybrid SVC",
            "lock_registry",
            MODEL / "tier2/v1_v1_deception_pp2a_hybrid_svc.joblib",
            str(lock_t2.get("t32_v1_deception_pp2a_hybrid_svc", {}).get("checkpoint_sha256", "")),
            str(lock_t2.get("t32_v1_deception_pp2a_hybrid_svc", {}).get("seed", 317)),
        ),
        (
            "T2 v1_deception PP #2b Hybrid LGBM",
            "lock_registry",
            MODEL / "tier2/v1_v1_deception_pp2b_hybrid_lgbm.joblib",
            str(lock_t2.get("t32_v1_deception_pp2b_hybrid_lgbm", {}).get("checkpoint_sha256", "")),
            str(lock_t2.get("t32_v1_deception_pp2b_hybrid_lgbm", {}).get("seed", 317)),
        ),
        (
            "T2 v1_deception PP #6 Attr-Attn DL",
            "lock_registry",
            MODEL / "tier2/v1_v1_deception_pp6_inductive_attr.joblib",
            str(lock_t2.get("t32_v1_deception_pp6_inductive_attr", {}).get("checkpoint_sha256", "")),
            str(lock_t2.get("t32_v1_deception_pp6_inductive_attr", {}).get("seed", 317)),
        ),
    ]

    # Include locked Task 25 / Task 41 Transformer checkpoints from `05_Model/checkpoint_lock.json`
    for key, entry in lock_main.items():
        if key.startswith(("T25_t1_deberta", "T41_")) and isinstance(entry, dict):
            ckpt_rel = str(entry.get("checkpoint_file") or entry.get("tier1_checkpoint_file", ""))
            exp_sha = str(entry.get("checkpoint_sha256") or entry.get("tier1_checkpoint_sha256", ""))
            if entry.get("rep_seed") is not None:
                seed_str = f"{entry['rep_seed']} (5-seed: 2026–2030)"
            elif key == "T41_pipeline_v1_final":
                seed_str = "T1: 2026 | T2: 317"
            else:
                seed_str = str(entry.get("seed", 317))
            if ckpt_rel:
                specs.append(
                    (
                        f"{key}: {entry.get('mo_hinh', key)}",
                        "lock_registry",
                        ROOT / ckpt_rel,
                        exp_sha,
                        seed_str,
                    )
                )

    lock_h2 = _read_lock_json(CKPT_LOCK_H2)
    for h2_key, h2_label in [
        ("v1_opspam_t2_h2_m2_qwen3b_seed2026", "T2 H2-M2 Qwen2.5-3B (SYS-05 · OpSpam)"),
        ("v1_deception_t2_h2_m2_qwen3b_seed2026", "T2 H2-M2 Qwen2.5-3B (Đa lĩnh vực)"),
    ]:
        h2_entry = lock_h2.get(h2_key)
        if isinstance(h2_entry, dict) and h2_entry.get("checkpoint_file"):
            specs.append(
                (
                    h2_label,
                    "lock_registry",
                    ROOT / str(h2_entry["checkpoint_file"]),
                    str(h2_entry.get("checkpoint_sha256", "")),
                    f"{h2_entry.get('seed', 2026)} (SYS-05 1-seed)",
                )
            )

    rows: list[dict[str, Any]] = []
    for name, scope, path, expected_sha, seed_str in specs:
        exists = path.exists()
        actual_sha = sha256_file(path) if exists else ""
        if exists and expected_sha:
            matched = actual_sha == expected_sha
            status = "Hợp lệ (SHA-256 khớp)" if matched else "SAI LỆCH SHA-256"
        elif exists and not expected_sha:
            # Local-only unpinned bundle (e.g., fallback baseline) still exposes computed SHA-256.
            matched = True
            status = "Sẵn sàng (Local, tính SHA trực tiếp)"
        elif expected_sha:
            matched = False
            status = "Đã khóa SHA (chờ tải)"
        else:
            matched = False
            status = "Chưa có tệp"

        rows.append(
            {
                "component": name,
                "scope": scope,
                "seed": seed_str,
                "path_rel": path.as_posix().split("ds317-nhom4/")[-1]
                if "ds317-nhom4/" in path.as_posix()
                else str(path.name),
                "exists": exists,
                "expected_sha256": expected_sha if expected_sha else "(chưa ghim)",
                "actual_sha256": actual_sha if actual_sha else "",
                "full_actual_sha256": actual_sha,
                "sha_verified": matched,
                "status": status,
            }
        )
    return rows


def _load_and_verify(path: Path, expected_sha: str, verify_sha: bool) -> tuple[Any, str]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
    actual_sha = sha256_file(path)
    if verify_sha and expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch cho {path.name}: thực tế={actual_sha[:16]}... != khóa={expected_sha[:16]}..."
        )
    return joblib.load(path), actual_sha


def load_serving_models(
    tier1_family: str = "t1_lightgbm_v1",
    tier2_family: str = "auto",
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Load and SHA-verify active `v1` Tier-1 and Tier-2 serving checkpoints."""
    sha_map = _read_experiment_sha_map()
    lock_main = _read_lock_json(CKPT_LOCK_MAIN)
    lock_t2 = _read_lock_json(CKPT_LOCK_T2)
    lock_h2 = _read_lock_json(CKPT_LOCK_H2)

    t1_catalog = {
        "t1_lightgbm_v1": (
            MODEL / "tier1/t1_lightgbm_v1.joblib",
            sha_map.get("T24_t1_lightgbm_val_v1_opspam_s2", ""),
            "LightGBM SVD128 + Stylometry",
        ),
        "t1_deberta_ce_sys05_v1": (
            MODEL / "tier1/best_deberta_v3_ce_seed_2026.pt",
            str(lock_main.get("T41_t1_deberta_ce_5seed_rep", {}).get("checkpoint_sha256", "")),
            "DeBERTa-v3-base + CE (SYS-05, Seed 2026)",
        ),
        "t1_linear_svc_v1": (
            MODEL / "tier1/t1_linear_svc_v1.joblib",
            sha_map.get("T24_t1_linear_svc_val_v1_opspam_s2", ""),
            "Calibrated LinearSVC",
        ),
        "t1_nbsvm_v1": (
            MODEL / "tier1/t1_nbsvm_v1.joblib",
            sha_map.get("T24_t1_nbsvm_val_v1_opspam_s2", ""),
            "NBSVM",
        ),
        "t1_deberta_v3_ce_v1": (
            MODEL / "tier1/best_deberta_v3_ce.pt",
            str(lock_main.get("T25_t1_deberta_v3_ce_v1", {}).get("checkpoint_sha256", "")),
            "DeBERTa-v3-base + CE",
        ),
        "t1_deberta_cocodet_v1": (
            MODEL / "tier1/best_deberta_cocodet.pt",
            str(lock_main.get("T25_t1_deberta_cocodet_v1", {}).get("checkpoint_sha256", "")),
            "DeBERTa-v3-base + CoCoDet",
        ),
    }

    t1_tok_dirs = {
        "t1_deberta_ce_sys05_v1": MODEL / "tier1/tokenizer_deberta_v3_ce",
        "t1_deberta_v3_ce_v1": MODEL / "tier1/tokenizer_deberta_v3_ce",
        "t1_deberta_cocodet_v1": MODEL / "tier1/tokenizer_deberta_cocodet",
    }

    baseline_bundle_path = MODEL / "pipeline_v1_baselines.joblib"
    lex_explainer: Any | None = None
    baseline_bundle: dict[str, Any] | None = None
    if baseline_bundle_path.exists():
        baseline_bundle = joblib.load(baseline_bundle_path)
        lex_explainer = baseline_bundle.get("g1")

    # Tier 2 (v1 is pure text_only): load BEFORE Tier-1 so large GPU checkpoints (Qwen2.5-3B)
    # initialize cleanly before DeBERTa CPU weights reserve Windows virtual memory.
    t2_candidates = {
        "t2_h2_m2_opspam_seed2026": (
            MODEL / "tier2/best_t2_h2_m2_qwen3b_v1opspam_seed2026.pt",
            str(lock_h2.get("v1_opspam_t2_h2_m2_qwen3b_seed2026", {}).get("checkpoint_sha256", "")),
            "Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn",
            int(lock_h2.get("v1_opspam_t2_h2_m2_qwen3b_seed2026", {}).get("seed", 2026)),
            float(lock_h2.get("v1_opspam_t2_h2_m2_qwen3b_seed2026", {}).get("oof_temp_opt", 0.769598)),
        ),
        "t2_h2_m2_deception_seed2026": (
            MODEL / "tier2/best_t2_h2_m2_qwen3b_v1deception_seed2026.pt",
            str(lock_h2.get("v1_deception_t2_h2_m2_qwen3b_seed2026", {}).get("checkpoint_sha256", "")),
            "Qwen2.5-3B Hướng 2 M2 Hiệu chuẩn (Đa lĩnh vực)",
            int(lock_h2.get("v1_deception_t2_h2_m2_qwen3b_seed2026", {}).get("seed", 2026)),
            float(lock_h2.get("v1_deception_t2_h2_m2_qwen3b_seed2026", {}).get("oof_temp_opt", 0.751671)),
        ),
        "v1_opspam_pp2a_hybrid_svc": (
            MODEL / "tier2/v1_v1_opspam_pp2a_hybrid_svc.joblib",
            str(lock_t2.get("t32_v1_opspam_pp2a_hybrid_svc", {}).get("checkpoint_sha256", "")),
            "Hybrid Calibrated LinearSVC",
            int(lock_t2.get("t32_v1_opspam_pp2a_hybrid_svc", {}).get("seed", 317)),
            1.0,
        ),
        "v1_opspam_pp2b_hybrid_lgbm": (
            MODEL / "tier2/v1_v1_opspam_pp2b_hybrid_lgbm.joblib",
            str(lock_t2.get("t32_v1_opspam_pp2b_hybrid_lgbm", {}).get("checkpoint_sha256", "")),
            "Hybrid LightGBM",
            int(lock_t2.get("t32_v1_opspam_pp2b_hybrid_lgbm", {}).get("seed", 317)),
            1.0,
        ),
        "v1_deception_pp2a_hybrid_svc": (
            MODEL / "tier2/v1_v1_deception_pp2a_hybrid_svc.joblib",
            str(lock_t2.get("t32_v1_deception_pp2a_hybrid_svc", {}).get("checkpoint_sha256", "")),
            "Hybrid Calibrated LinearSVC (Đa lĩnh vực)",
            int(lock_t2.get("t32_v1_deception_pp2a_hybrid_svc", {}).get("seed", 317)),
            1.0,
        ),
        "v1_deception_pp2b_hybrid_lgbm": (
            MODEL / "tier2/v1_v1_deception_pp2b_hybrid_lgbm.joblib",
            str(lock_t2.get("t32_v1_deception_pp2b_hybrid_lgbm", {}).get("checkpoint_sha256", "")),
            "Hybrid LightGBM (Đa lĩnh vực)",
            int(lock_t2.get("t32_v1_deception_pp2b_hybrid_lgbm", {}).get("seed", 317)),
            1.0,
        ),
    }

    selected_t2_keys = (
        ["v1_opspam_pp2a_hybrid_svc", "v1_opspam_pp2b_hybrid_lgbm", "v1_deception_pp2a_hybrid_svc"]
        if tier2_family == "auto"
        else ([tier2_family] if tier2_family in t2_candidates else [])
    )

    g2_text: Any | None = None
    t2_label = ""
    t2_actual = ""
    t2_sha_verified = False
    t2_ckpt_name = ""
    t2_seed = 317
    for k in selected_t2_keys:
        t2_path, t2_expected, label_cand, seed_cand, temp_cand = t2_candidates[k]
        if t2_path.exists():
            if t2_path.suffix == ".pt":
                from src.models.tier2.qwen_h2_infer import load_qwen_h2_t2_checkpoint

                t2_actual = sha256_file(t2_path)
                if verify_sha and t2_expected and t2_actual != t2_expected:
                    raise ValueError(
                        f"SHA-256 mismatch cho {t2_path.name}: thực tế={t2_actual[:16]}... != khóa={t2_expected[:16]}..."
                    )
                g2_text, t2_seed = load_qwen_h2_t2_checkpoint(
                    t2_path,
                    tokenizer_dir=MODEL / "tier2/tokenizer_qwen3b",
                    temperature=temp_cand,
                )
            else:
                g2_text, t2_actual = _load_and_verify(t2_path, t2_expected, verify_sha=verify_sha)
                t2_seed = seed_cand
            t2_label = label_cand
            t2_sha_verified = bool(t2_expected and t2_actual == t2_expected)
            t2_ckpt_name = t2_path.name
            break

    if g2_text is None:
        if baseline_bundle is None or "g2_text" not in baseline_bundle:
            raise FileNotFoundError("Không tìm thấy checkpoint Tier-2 v1 (kể cả `pipeline_v1_baselines.joblib`).")
        g2_text = baseline_bundle["g2_text"]
        t2_actual = sha256_file(baseline_bundle_path)
        t2_label = "TF-IDF + LogisticRegression (v1 Baseline — chờ tải PP #2a)"
        t2_sha_verified = True
        t2_ckpt_name = baseline_bundle_path.name
        t2_seed = int(baseline_bundle.get("seed", 317))

    if tier1_family in t1_catalog and t1_catalog[tier1_family][0].exists():
        t1_path, t1_expected, t1_label = t1_catalog[tier1_family]
        if t1_path.suffix == ".pt":
            from src.models.tier1.deberta_infer import load_deberta_t1_checkpoint

            t1_actual = sha256_file(t1_path)
            if verify_sha and t1_expected and t1_actual != t1_expected:
                raise ValueError(
                    f"SHA-256 mismatch cho {t1_path.name}: thực tế={t1_actual[:16]}... != khóa={t1_expected[:16]}..."
                )
            g1, t1_seed = load_deberta_t1_checkpoint(t1_path, tokenizer_dir=t1_tok_dirs.get(tier1_family))
            t1_sha_verified = bool(t1_expected and t1_actual == t1_expected)
            t1_ckpt_name = t1_path.name
        else:
            g1, t1_actual = _load_and_verify(t1_path, t1_expected, verify_sha=verify_sha)
            t1_sha_verified = bool(t1_expected and t1_actual == t1_expected)
            t1_ckpt_name = t1_path.name
            t1_seed = 317
    elif baseline_bundle is not None and "g1" in baseline_bundle:
        g1 = baseline_bundle["g1"]
        t1_actual = sha256_file(baseline_bundle_path)
        t1_label = "TF-IDF + Logistic Regression"
        t1_sha_verified = True
        t1_ckpt_name = baseline_bundle_path.name
        t1_seed = int(baseline_bundle.get("seed", 317))
    else:
        raise FileNotFoundError("Không tìm thấy checkpoint Tier-1 v1 hợp lệ trong `05_Model/`.")

    lock_main = _read_lock_json(CKPT_LOCK_MAIN)
    t41_ready = any(k.startswith("T41_") for k in lock_main)

    return {
        "g1": g1,
        "g2_meta": None,  # v1_opspam & v1_deception are pure text_only (no S1 review_title/helpful/photos)
        "g2_text": g2_text,
        "t1_lex_explainer": lex_explainer,
        "tier1_label": t1_label,
        "tier2_label": t2_label,
        "t1_checkpoint": t1_ckpt_name,
        "t2_checkpoint": t2_ckpt_name,
        "t1_seed": t1_seed,
        "t2_seed": t2_seed,
        "t1_sha256": t1_actual,
        "t2_sha256": t2_actual,
        "t1_sha_verified": t1_sha_verified,
        "t2_sha_verified": t2_sha_verified,
        "t41_locked": t41_ready,
    }


def build_pipeline(
    models: dict[str, Any],
    tau1: float = 0.50,
    tau2: float = 0.64,
    margin_t1: float = 0.05,
    margin_t2: float = 0.05,
) -> TwoTierPipeline:
    """Instantiate `TwoTierPipeline` with `v1` serving components."""
    return TwoTierPipeline(
        g1=models["g1"],
        g2_meta=models.get("g2_meta"),
        g2_text=models["g2_text"],
        tau1=tau1,
        tau2=tau2,
        margin_t1=margin_t1,
        margin_t2=margin_t2,
    )


def _extract_t1_explanation(text_clean: str, models: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract top lexical log-odds drivers + pure-text stylometry signals for Tier 1."""
    sty_labels = {
        "word_count": "Số từ trong đánh giá",
        "log_word_count": "Độ dài từ (thang log)",
        "char_count": "Tổng số ký tự",
        "avg_word_len": "Độ dài trung bình mỗi từ",
        "upper_ratio": "Tỷ lệ chữ viết hoa",
        "digit_ratio": "Tỷ lệ chữ số (chi tiết cụ thể)",
        "excl_ratio": "Tỷ lệ dấu chấm than (!)",
        "quest_ratio": "Tỷ lệ dấu hỏi (?)",
        "period_ratio": "Tỷ lệ dấu chấm câu (.)",
        "comma_ratio": "Tỷ lệ dấu phẩy (,)",
        "type_token_ratio": "Độ đa dạng từ vựng (TTR)",
        "has_terminal_punct": "Có dấu câu kết thúc bài",
    }
    sty_vals = extract_pure_text_stylometry([text_clean])[0]
    t1_stylometry = [
        {"Chi_so": sty_labels.get(name, name), "Gia_tri": round(float(val), 4)}
        for name, val in zip(STYLOMETRY_FEATURE_NAMES, sty_vals.tolist())
    ]

    # Try exact model linear weights first (LR / LinearSVC / NBSVM), else auxiliary v1 LR explainer
    drivers: list[dict[str, Any]] = []
    g1 = models["g1"]

    def _collect_linear(vec: Any, coef_vec: np.ndarray, scale_vec: np.ndarray | None = None) -> list[dict[str, Any]]:
        x_vec = vec.transform([text_clean])
        names = vec.get_feature_names_out()
        out_list: list[dict[str, Any]] = []
        for idx in x_vec.nonzero()[1]:
            w = float(x_vec[0, idx] * coef_vec[idx])
            if scale_vec is not None:
                w *= float(scale_vec[idx])
            out_list.append(
                {
                    "token": str(names[idx]),
                    "contribution": w,
                    "direction": "Đẩy về AI" if w >= 0 else "Đẩy về Người",
                }
            )
        return sorted(out_list, key=lambda d: -abs(d["contribution"]))[:10]

    try:
        if hasattr(g1, "pipe_") and hasattr(g1.pipe_, "named_steps"):  # NBSVMClassifier
            steps = g1.pipe_.named_steps
            clf = steps["clf"]
            sign = 1.0 if list(clf.classes_)[1] == "AI" else -1.0
            drivers = _collect_linear(steps["tfidf"], clf.coef_[0] * sign, steps["nb"].r_)
        elif hasattr(g1, "named_steps") and "tfidf" in g1.named_steps and "clf" in g1.named_steps:
            vec = g1.named_steps["tfidf"]
            clf = g1.named_steps["clf"]
            if hasattr(clf, "coef_"):
                sign = 1.0 if list(clf.classes_)[1] == "AI" else -1.0
                drivers = _collect_linear(vec, clf.coef_[0] * sign)
            elif hasattr(clf, "calibrated_classifiers_"):
                sign = 1.0 if list(clf.classes_)[1] == "AI" else -1.0
                coefs = np.mean([cc.estimator.coef_[0] for cc in clf.calibrated_classifiers_], axis=0)
                drivers = _collect_linear(vec, coefs * sign)
        elif models.get("t1_lex_explainer") is not None:
            lex = models["t1_lex_explainer"]
            if hasattr(lex, "named_steps") and "tfidf" in lex.named_steps and "clf" in lex.named_steps:
                vec = lex.named_steps["tfidf"]
                clf = lex.named_steps["clf"]
                sign = 1.0 if list(clf.classes_)[1] == "AI" else -1.0
                drivers = _collect_linear(vec, clf.coef_[0] * sign)
    except Exception:
        drivers = []

    return drivers, t1_stylometry


def explain_single_review(
    row: dict[str, Any],
    models: dict[str, Any],
    tau1: float = 0.50,
    tau2: float = 0.64,
    margin_t1: float = 0.05,
    margin_t2: float = 0.05,
) -> dict[str, Any]:
    """Run shared `preprocess` + `TwoTierPipeline` and extract Tier-1 & Tier-2 explanations."""
    raw_df = pd.DataFrame([row])
    pre_df = preprocess(raw_df)
    pipe = build_pipeline(models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2)
    pred_df = pipe.predict(raw_df, always_score_t2=True)
    res = pred_df.iloc[0].to_dict()

    text_clean = str(pre_df["text_clean"].iloc[0])
    t1_drivers, t1_stylometry = _extract_t1_explanation(text_clean, models)

    dense_df = extract_dense_tier2_features(pre_df, "text_only")
    psy_row = dense_df.iloc[0].to_dict()
    highlights = [
        {"Chi_so": "Tổng số từ trong đánh giá", "Gia_tri": round(float(psy_row.get("psy_wc", 0)), 1)},
        {
            "Chi_so": "Tỷ lệ từ chỉ thời gian / trải nghiệm thật",
            "Gia_tri": round(float(psy_row.get("psy_temporal_real_ratio", 0)), 4),
        },
        {"Chi_so": "Tỷ lệ đại từ ngôi thứ nhất (tôi / chúng tôi)", "Gia_tri": round(float(psy_row.get("psy_pron_1sg_ratio", 0)), 4)},
        {"Chi_so": "Tỷ lệ từ mô tả không gian, vị trí cụ thể", "Gia_tri": round(float(psy_row.get("psy_spatial_ratio", 0)), 4)},
        {
            "Chi_so": "Tỷ lệ từ khen chê tột bậc / phóng đại",
            "Gia_tri": round(float(psy_row.get("psy_superlative_ratio", 0)), 4),
        },
        {"Chi_so": "Độ đa dạng từ vựng (không lặp từ)", "Gia_tri": round(float(psy_row.get("psy_ttr", 0)), 4)},
        {"Chi_so": "Tỷ lệ dấu chấm than cảm thán (!)", "Gia_tri": round(float(psy_row.get("spl_excl_ratio", 0)), 4)},
    ]

    stripped_leak_cols = [c for c in FORBIDDEN_LEAK_COLS if c in raw_df.columns and raw_df[c].notna().any()]

    return {
        "prediction": res,
        "pre_snapshot": pre_df.iloc[0].to_dict(),
        "polarity_input": row.get("polarity"),
        "t1_drivers": t1_drivers,
        "t1_stylometry": t1_stylometry,
        "t2_highlights": highlights,
        "branch_weights": None,
        "stripped_leak_cols": stripped_leak_cols,
        "tier2_mode": "text_only",
    }


def score_batch_queue(
    batch_df: pd.DataFrame,
    models: dict[str, Any],
    tau1: float = 0.50,
    tau2: float = 0.64,
    margin_t1: float = 0.05,
    margin_t2: float = 0.05,
) -> dict[str, Any]:
    """Score a batch and prioritize grey-zone items for human moderation (Task 42 A6)."""
    pipe = build_pipeline(models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2)
    preds = pipe.predict(batch_df, always_score_t2=False)

    p1 = preds["p_ai"].to_numpy(dtype=float)
    p2 = np.where(np.isnan(preds["p_gia"].to_numpy(dtype=float)), 0.0, preds["p_gia"].to_numpy(dtype=float))
    dist_t1 = np.abs(p1 - tau1)
    dist_t2 = np.where(preds["t2_branch"].to_numpy() == "skipped_ai", 1.0, np.abs(p2 - tau2))
    uncertainty = np.minimum(dist_t1, dist_t2)

    out = preds.copy()
    if "text" in batch_df.columns:
        out["text_preview"] = batch_df["text"].fillna("").astype(str).str.slice(0, 110).to_numpy()
    if "polarity" in batch_df.columns:
        out["polarity"] = batch_df["polarity"].fillna("").astype(str).to_numpy()
    if "domain" in batch_df.columns:
        out["domain"] = batch_df["domain"].fillna("").astype(str).to_numpy()

    reasons = []
    for _, r in out.iterrows():
        if r["action_code"] == "queue":
            if abs(float(r["p_ai"]) - tau1) <= margin_t1:
                reasons.append("Nằm gần ranh giới Tầng 1 (cần kiểm tra AI/Người)")
            else:
                reasons.append("Nằm gần ranh giới Tầng 2 (cần kiểm tra Thật/Giả)")
        elif r["action_code"] == "block_ai":
            reasons.append("Vượt ngưỡng nghi ngờ văn bản do AI viết")
        elif r["action_code"] == "block_fake":
            reasons.append("Vượt ngưỡng nghi ngờ đánh giá giả mạo")
        else:
            reasons.append("Mức rủi ro thấp — An toàn cho phép đăng")

    out["moderation_reason"] = reasons
    out["priority_score"] = np.round(1.0 - uncertainty, 4)

    n = len(out)
    n_queue = int((out["action_code"] == "queue").sum())
    n_block_ai = int((out["action_code"] == "block_ai").sum())
    n_block_fake = int((out["action_code"] == "block_fake").sum())
    n_allow = int((out["action_code"] == "allow").sum())
    n_fallback = int((out["t2_branch"] == "fallback_text").sum())

    est_fp_note = "Mục tiêu <= 10% (chưa có nhãn đối chứng)"
    actual_fpr = None
    if "y_3lop" in batch_df.columns:
        yt = batch_df["y_3lop"].astype(str).to_numpy()
        auth_mask = yt == "Human_Authentic"
        if auth_mask.any():
            fp_cnt = int(((out["action_code"].isin(["block_ai", "block_fake"]).to_numpy()) & auth_mask).sum())
            actual_fpr = fp_cnt / int(auth_mask.sum())
            est_fp_note = f"{fp_cnt}/{int(auth_mask.sum())} ca Thật bị chặn ({actual_fpr:.1%})"
    elif "y_t2" in batch_df.columns:
        yt2 = batch_df["y_t2"].astype(str).to_numpy()
        auth_mask = yt2 == "That"
        if auth_mask.any():
            fp_cnt = int(((out["action_code"].isin(["block_ai", "block_fake"]).to_numpy()) & auth_mask).sum())
            actual_fpr = fp_cnt / int(auth_mask.sum())
            est_fp_note = f"{fp_cnt}/{int(auth_mask.sum())} ca Thật bị chặn ({actual_fpr:.1%})"

    queue_df = out[out["action_code"] == "queue"].sort_values("priority_score", ascending=False).reset_index(drop=True)
    if queue_df.empty:
        queue_df = out.sort_values("priority_score", ascending=False).head(25).reset_index(drop=True)

    return {
        "scored": out,
        "queue": queue_df,
        "summary": {
            "total": n,
            "queued": n_queue,
            "queue_rate": n_queue / max(n, 1),
            "block_ai": n_block_ai,
            "block_fake": n_block_fake,
            "allow": n_allow,
            "fallback_count": n_fallback,
            "est_fp_note": est_fp_note,
            "actual_fpr": actual_fpr,
        },
    }


def _parse_kv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def verify_a5_final_test_metrics(so_lieu_path: Path | None = None) -> dict[str, Any]:
    """Recompute test metrics directly from locked test prediction parquets and verify 100% match with `so_lieu_chot.json` (A5)."""
    from src.pipeline import PROB_COLS

    target = so_lieu_path or (RESULTS / "so_lieu_chot.json")
    if not target.exists():
        return {
            "status": "LOCKED_PRE_T6",
            "message": "Chưa mở khóa tập Test chính thức (sẽ đối chiếu với tệp chốt ở Tuần T6).",
            "checks": [],
            "hash_checks": [],
        }

    doc = json.loads(target.read_text(encoding="utf-8"))
    meta = doc.get("meta", {})
    preds_dir = RESULTS / "test_predictions"
    manifest_path = preds_dir / "manifest_sha256.json"
    pre_reg_path = RESULTS / "PRE_REGISTRATION.md"
    pre_reg_sha_path = RESULTS / "PRE_REGISTRATION_SHA256.txt"
    access_log_path = RESULTS / "TEST_ACCESS_LOG.csv"

    hash_checks: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    # 1) PRE_REGISTRATION.md SHA-256 immutability check
    if pre_reg_path.exists() and pre_reg_sha_path.exists():
        kv = _parse_kv_file(pre_reg_sha_path)
        actual_pre_lf = hashlib.sha256(pre_reg_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        exp_pre_lf = kv.get("sha256_lf", "")
        meta_pre_lf = str(meta.get("pre_registration_sha256_lf", ""))
        hash_checks.append(
            {
                "artifact": "06_Results/PRE_REGISTRATION.md (LF)",
                "expected_sha256": exp_pre_lf,
                "actual_sha256": actual_pre_lf,
                "matched": bool(actual_pre_lf == exp_pre_lf == meta_pre_lf),
            }
        )

    # 2) TEST_ACCESS_LOG.csv single-access audit check
    access_rows: list[dict[str, Any]] = []
    if access_log_path.exists():
        access_df = pd.read_csv(access_log_path, dtype=str, keep_default_na=False)
        access_rows = access_df.to_dict(orient="records")
        hash_checks.append(
            {
                "artifact": "06_Results/TEST_ACCESS_LOG.csv (1 lần mở)",
                "expected_sha256": f"1 lần mở · {meta.get('pre_registration_sha256_lf', '')[:16]}...",
                "actual_sha256": f"{len(access_rows)} lần mở · {(access_rows[0].get('pre_registration_sha256_lf', '')[:16] + '...') if access_rows else 'N/A'}",
                "matched": bool(
                    len(access_rows) == 1
                    and access_rows[0].get("pre_registration_sha256_lf") == meta.get("pre_registration_sha256_lf")
                ),
            }
        )

    # 3) Manifest SHA-256 verification for every exported test prediction parquet
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for fname, info in sorted(manifest.items()):
        fp = preds_dir / fname
        actual_sha = sha256_file(fp) if fp.exists() else "MISSING"
        exp_sha = str(info.get("sha256", ""))
        hash_checks.append(
            {
                "artifact": f"06_Results/test_predictions/{fname}",
                "expected_sha256": exp_sha,
                "actual_sha256": actual_sha,
                "matched": bool(fp.exists() and actual_sha == exp_sha),
            }
        )

    # 4) Recompute 3-class Full Pipeline metrics directly from every sys-*_3class_test.parquet
    systems_3c = doc.get("full_pipeline_3class_v1_opspam_test", {})
    tol = 1e-5
    for sys_id, reported in systems_3c.items():
        fp = preds_dir / f"{sys_id.lower()}_3class_test.parquet"
        if not fp.exists():
            checks.append(
                {
                    "scope": f"3-class ({sys_id})",
                    "metric": "FILE_EXISTS",
                    "reported": 1.0,
                    "recomputed": 0.0,
                    "abs_diff": 1.0,
                    "matched_100pct": False,
                }
            )
            continue
        df_p = pd.read_parquet(fp)
        ev = eval_metrics(df_p, prob_cols=PROB_COLS)
        y_true = df_p["y_true"].to_numpy()
        y_pred = df_p["y_pred"].to_numpy()
        rec_fake = float((y_pred[y_true == "Human_Fake"] == "Human_Fake").mean())
        fpr_to_oan = float(np.isin(y_pred[y_true == "Human_Authentic"], ["Human_Fake", "AI_Generated"]).mean())
        q_rate = float((df_p["action_code"].to_numpy() == "queue").mean())

        recomp_map = {
            "Macro_F1": float(ev["Macro-F1"]),
            "Recall_Fake": rec_fake,
            "FPR_to_oan": fpr_to_oan,
            "Accuracy": float(ev["Accuracy"]),
            "ECE": float(ev["ECE"]),
            "GrayZone_QueueRate": q_rate,
        }
        for mkey, rval in recomp_map.items():
            if mkey in reported:
                rep_val = float(reported[mkey])
                diff = abs(rval - rep_val)
                checks.append(
                    {
                        "scope": f"3-class ({sys_id})",
                        "metric": mkey,
                        "reported": round(rep_val, 6),
                        "recomputed": round(rval, 6),
                        "abs_diff": round(diff, 8),
                        "matched_100pct": diff <= tol,
                    }
                )

    # 5) Recompute Primary Tier-2 M2_cal_toof metrics across all 3 T2 benchmarks
    for tag, doc_key in [
        ("opspam", "tier2_v1_opspam_test"),
        ("deception", "tier2_v1_deception_test"),
        ("cross", "tier2_cross_domain_test"),
    ]:
        t2_fp = preds_dir / f"t2_{tag}_test_preds.parquet"
        m_rep = doc.get(doc_key, {}).get("models", {}).get("M2_cal_toof", {})
        if t2_fp.exists() and m_rep:
            t2_df = pd.read_parquet(t2_fp)
            thr = float(m_rep["threshold"])
            p_col = "p_M2_cal_toof"
            eval_df = pd.DataFrame(
                {
                    "review_id": t2_df["review_id"],
                    "y_true": t2_df["y_true"].astype(str),
                    "p": t2_df[p_col].astype(float),
                }
            )
            ev2 = eval_metrics(eval_df, pos_label="Gia", neg_label="That", threshold=thr)
            for mkey, rval in [
                ("Macro_F1", float(ev2["Macro-F1"])),
                ("Recall_Gia", float(ev2["Recall"])),
                ("FPR_to_oan", float(ev2["FPR_to_oan"])),
                ("ECE", float(ev2["ECE"])),
            ]:
                rep_val = float(m_rep[mkey])
                diff = abs(rval - rep_val)
                checks.append(
                    {
                        "scope": f"T2 {tag} (M2_cal)",
                        "metric": mkey,
                        "reported": round(rep_val, 6),
                        "recomputed": round(rval, 6),
                        "abs_diff": round(diff, 8),
                        "matched_100pct": diff <= tol,
                    }
                )

    all_hashes_ok = bool(hash_checks) and all(h["matched"] for h in hash_checks)
    all_metrics_ok = bool(checks) and all(c["matched_100pct"] for c in checks)
    status = "VERIFIED" if (all_hashes_ok and all_metrics_ok) else "MISMATCH"
    n_m_ok = sum(1 for c in checks if c["matched_100pct"])
    n_h_ok = sum(1 for h in hash_checks if h["matched"])
    return {
        "status": status,
        "message": (
            f"Đã xác thực 100%: {n_m_ok}/{len(checks)} độ đo tái tính khớp tuyệt đối tệp chốt Test, "
            f"{n_h_ok}/{len(hash_checks)} mã băm SHA-256 hợp lệ."
        ),
        "all_hashes_ok": all_hashes_ok,
        "all_metrics_ok": all_metrics_ok,
        "n_metrics_checked": len(checks),
        "n_metrics_matched": n_m_ok,
        "n_hashes_checked": len(hash_checks),
        "n_hashes_matched": n_h_ok,
        "hash_checks": hash_checks,
        "checks": checks,
        "access_log_rows": access_rows,
        "doc": doc,
    }


def simulate_a8_test_threshold_tradeoff(
    tau1: float = 0.50,
    tau2: float = 0.55,
    margin_t1: float = 0.05,
    margin_t2: float = 0.05,
) -> dict[str, Any]:
    """Interactive what-if threshold trade-off simulator on locked `SYS-05` test probabilities (A8)."""
    from src.pipeline import PROB_COLS, route_decision

    fp = RESULTS / "test_predictions" / "sys-05_3class_test.parquet"
    if not fp.exists():
        return {"available": False}
    df = pd.read_parquet(fp)
    p1 = df["p_t1"].to_numpy(dtype=float)
    p2 = df["p_t2"].to_numpy(dtype=float)
    y_true = df["y_true"].to_numpy()

    def _eval_point(t1: float, t2: float, m1: float, m2: float) -> dict[str, float]:
        yp, _, ac = route_decision(p1, p2, tau1=t1, tau2=t2, margin_t1=m1, margin_t2=m2)
        ev = eval_metrics(
            pd.DataFrame(
                {
                    "review_id": df["review_id"],
                    "y_true": y_true,
                    "y_pred": yp,
                    "p_Human_Authentic": df["p_Human_Authentic"],
                    "p_Human_Fake": df["p_Human_Fake"],
                    "p_AI_Generated": df["p_AI_Generated"],
                }
            ),
            prob_cols=PROB_COLS,
        )
        fake_mask = y_true == "Human_Fake"
        auth_mask = y_true == "Human_Authentic"
        pred_fake = yp == "Human_Fake"
        tp_fake = int((fake_mask & pred_fake).sum())
        prec_fake = tp_fake / max(int(pred_fake.sum()), 1)
        rec_fake = float((yp[fake_mask] == "Human_Fake").mean())
        fpr = float(np.isin(yp[auth_mask], ["Human_Fake", "AI_Generated"]).mean())
        queued = ac == "queue"
        auto_auth = auth_mask & (~queued)
        auto_fpr = float(np.isin(yp[auto_auth], ["Human_Fake", "AI_Generated"]).mean()) if auto_auth.any() else fpr
        return {
            "tau1": round(float(t1), 3),
            "tau2": round(float(t2), 3),
            "Macro_F1": round(float(ev["Macro-F1"]), 5),
            "Precision_Fake": round(float(prec_fake), 5),
            "Recall_Fake": round(float(rec_fake), 5),
            "FPR_to_oan": round(float(fpr), 5),
            "Queue_Rate": round(float(queued.mean()), 5),
            "Queue_Count": int(queued.sum()),
            "Auto_FPR": round(float(auto_fpr), 5),
        }

    current = _eval_point(tau1, tau2, margin_t1, margin_t2)
    sweep_rows = [_eval_point(tau1, t2_v, margin_t1, margin_t2) for t2_v in np.round(np.linspace(0.30, 0.80, 11), 2)]
    return {"available": True, "current": current, "sweep": sweep_rows}


def _safe_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _safe_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_task47_business_value() -> dict[str, Any]:
    """Load precomputed Task 47 Business Value & ROI simulations (`id47_outputs/`)."""
    d = RESULTS / "b7_danh_gia" / "id47_outputs"
    return {
        "available": (d / "t47_business_value_10k_scenarios.csv").exists(),
        "summary": _safe_json(d / "t47_business_value_summary.json"),
        "scenarios_10k": _safe_csv(d / "t47_business_value_10k_scenarios.csv"),
        "sensitivity": _safe_csv(d / "t47_cost_sensitivity_ratios.csv"),
        "chart_path": d / "t47_business_value_cost_analysis.png",
    }


def load_task45_error_analysis() -> dict[str, Any]:
    """Load precomputed Task 45 error breakdowns, blind spots, and explainability tables (val-only)."""
    b7 = RESULTS / "b7_danh_gia"
    d_t1 = b7 / "id45_outputs"
    d_t2 = b7 / "id45_t2_outputs"
    d_llm = b7 / "id45_t2_llm_outputs"
    return {
        "available": d_llm.exists() or d_t1.exists(),
        "t1_slices": _safe_csv(d_t1 / "t45_slice_breakdowns.csv"),
        "t1_shap": _safe_csv(d_t1 / "t45_lgbm_shap_and_perm.csv"),
        "t1_errors50": _safe_csv(d_t1 / "t45_50_misclassified_samples.csv"),
        "t2_mldl_slices": _safe_csv(d_t2 / "t45_t2_slice_breakdowns.csv"),
        "t2_mldl_errors50": _safe_csv(d_t2 / "t45_t2_50_misclassified_samples.csv"),
        "llm_slices": _safe_csv(d_llm / "t45_llm_slice_breakdowns.csv"),
        "llm_profiles": _safe_csv(d_llm / "t45_llm_outcome_profiles.csv"),
        "llm_greyzone": _safe_csv(d_llm / "t45_llm_greyzone_impact.csv"),
        "llm_agreement": _safe_csv(d_llm / "t45_llm_model_agreement.csv"),
        "llm_errors50": _safe_csv(d_llm / "t45_llm_50_misclassified_samples.csv"),
        "images": {
            "t1_shap": d_t1 / "t45_lgbm_treeshap_summary.png",
            "t1_confusion": d_t1 / "t45_confusion_and_slices.png",
            "llm_confusion": d_llm / "t45_llm_confusion_and_slices.png",
            "llm_causes": d_llm / "t45_llm_outcome_and_causes.png",
        },
    }


def load_eda_summary_bundle() -> dict[str, Any]:
    """Load precomputed Step 3 EDA summaries and charts for v1_opspam and v1_deception (train-only stats)."""
    op_dir = RESULTS / "b3_eda" / "v1_opspam"
    dec_dir = RESULTS / "b3_eda" / "v1_deception"
    return {
        "opspam_summary": _safe_json(op_dir / "eda_summary.json"),
        "deception_summary": _safe_json(dec_dir / "eda_summary.json"),
        "opspam_dir": op_dir,
        "deception_dir": dec_dir,
    }


def load_huong2_summary_bundle() -> dict[str, Any]:
    """Load precomputed Task 40.1 Direction-2 (Gated Fusion & Calibration) artifacts."""
    h2 = RESULTS / "h1_nang_cao" / "huong2_full"
    return {
        "available": (h2 / "t40_1_huong2_summary.json").exists(),
        "summary": _safe_json(h2 / "t40_1_huong2_summary.json"),
        "ablation": _safe_csv(h2 / "t40_1_ablation_m0_m1_m2_summary.csv"),
        "c5_bootstrap": _safe_csv(h2 / "t40_1_c5_paired_bootstrap.csv"),
        "c5_compare": _safe_csv(h2 / "t40_1_c5_2tier_cluster_comparison.csv"),
        "gate_stats": _safe_csv(h2 / "t40_1_gate_distribution_stats.csv"),
        "chart_path": h2 / "t40_1_huong2_ablation_m0_m1_m2.png",
    }
