"""Serving, SHA-256 checkpoint verification, queue prioritization, and explanation service (Task 42 A1-A6)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.models.tier2.features import extract_dense_tier2_features
from src.paths import MODEL, RESULTS
from src.pipeline import TwoTierPipeline
from src.serve.preprocess import FORBIDDEN_LEAK_COLS, preprocess

CKPT_LOCK_T2 = MODEL / "tier2" / "checkpoint_lock.json"
LOG_PATH = RESULTS / "nhat_ky_thuc_nghiem.csv"

SAMPLE_REVIEWS: dict[str, dict[str, Any]] = {
    "Review Thật chi tiết (S1 có metadata)": {
        "review_id": "DEMO_REAL_01",
        "text": (
            "I bought this stainless water bottle four months ago for daily office use. "
            "The lid gasket leaked slightly after two weeks, so I emailed support and they sent "
            "a replacement ring within three days. Keeps water cold about 10 hours, not 24 like the box says, "
            "but sturdy enough and no metallic taste."
        ),
        "review_title": "Solid after 4 months, minor lid issue fixed",
        "rating": 5,
        "vp": "N",
        "n_helpful": 14,
        "n_photos": 2,
        "product_id": "B0DEMO001",
        "category_raw": "Home_and_Kitchen",
    },
    "Review Giả nghi quảng cáo (S1)": {
        "review_id": "DEMO_FAKE_01",
        "text": (
            "Amazing best product ever!! Totally perfect, incredible quality, life changing item! "
            "Everyone must buy this fantastic product right now, extremely satisfied, will definitely order ten more!"
        ),
        "review_title": "BEST AMAZING PERFECT!!!",
        "rating": 5,
        "vp": "N",
        "n_helpful": 0,
        "n_photos": 0,
        "product_id": "B0DEMO002",
        "category_raw": "Electronics",
    },
    "Văn bản nghi AI tạo sinh (Tầng 1)": {
        "review_id": "DEMO_AI_01",
        "text": (
            "This exceptional product offers remarkable versatility and unprecedented durability for everyday "
            "consumers seeking an elevated experience. Its ergonomic craftsmanship seamlessly integrates "
            "contemporary aesthetics with dependable performance, making it a quintessential addition to any household."
        ),
        "review_title": "",
        "rating": 5,
        "vp": None,
        "n_helpful": np.nan,
        "n_photos": np.nan,
        "product_id": None,
        "category_raw": "Home_and_Kitchen_5",
    },
    "Thiếu metadata S1 (Fallback text_only)": {
        "review_id": "DEMO_FALLBACK_01",
        "text": "Good material and arrived on time. Worked for three weeks on my desk without wobbling.",
        "review_title": "",
        "rating": 5,
        "vp": None,
        "n_helpful": np.nan,
        "n_photos": np.nan,
        "product_id": None,
        "category_raw": None,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_locks() -> list[dict[str, Any]]:
    """Verify SHA-256 hashes of serving checkpoints against `checkpoint_lock.json` and experiment log."""
    lock_doc = json.loads(CKPT_LOCK_T2.read_text(encoding="utf-8")) if CKPT_LOCK_T2.exists() else {}

    t1_ref_sha = ""
    if LOG_PATH.exists():
        nk = pd.read_csv(LOG_PATH)
        m = nk[nk["run_id"] == "T13_baseline_tfidf_lr_val_v1"]
        if not m.empty:
            t1_ref_sha = str(m.iloc[0]["checkpoint_sha256"])

    specs = [
        ("T1 Baseline TF-IDF+LR", RESULTS / "b6_mo_hinh/id13_outputs/tier1_baseline_tfidf_lr.joblib", t1_ref_sha),
        (
            "T2 PP #2b LGBM (text_meta)",
            MODEL / "tier2/t2_hybrid_lgbm_optuna_meta.joblib",
            lock_doc.get("t32_pp2b_lgbm_optuna_meta", {}).get("checkpoint_sha256", ""),
        ),
        (
            "T2 PP #2b LGBM (text_only)",
            MODEL / "tier2/t2_hybrid_lgbm_optuna_text.joblib",
            lock_doc.get("t32_pp2b_lgbm_optuna_text", {}).get("checkpoint_sha256", ""),
        ),
        (
            "T2 PP #6 Attr-Attn (text_meta)",
            MODEL / "tier2/t2_inductive_attr_attn_meta.joblib",
            lock_doc.get("t32_pp6_inductive_attn_meta", {}).get("checkpoint_sha256", ""),
        ),
        (
            "T2 PP #6 Attr-Attn (text_only)",
            MODEL / "tier2/t2_inductive_attr_attn_text.joblib",
            lock_doc.get("t32_pp6_inductive_attn_text", {}).get("checkpoint_sha256", ""),
        ),
    ]

    rows = []
    for name, path, expected_sha in specs:
        exists = path.exists()
        actual_sha = sha256_file(path) if exists else ""
        matched = bool(exists and expected_sha and actual_sha == expected_sha)
        rows.append(
            {
                "component": name,
                "path_rel": path.as_posix().split("ds317-nhom4/")[-1] if "ds317-nhom4/" in path.as_posix() else str(path.name),
                "exists": exists,
                "expected_sha256": expected_sha[:16] + ("..." if expected_sha else ""),
                "actual_sha256": actual_sha[:16] + ("..." if actual_sha else ""),
                "sha_verified": matched,
            }
        )
    return rows


def load_serving_models(tier2_family: str = "lgbm_optuna") -> dict[str, Any]:
    """Load Tier-1 and requested Tier-2 checkpoints."""
    g1 = joblib.load(RESULTS / "b6_mo_hinh/id13_outputs/tier1_baseline_tfidf_lr.joblib")
    if tier2_family == "inductive_attr":
        g2_meta = joblib.load(MODEL / "tier2/t2_inductive_attr_attn_meta.joblib")
        g2_text = joblib.load(MODEL / "tier2/t2_inductive_attr_attn_text.joblib")
        label = "PP #6 Inductive Attr-Attn DL (Task 32)"
    else:
        g2_meta = joblib.load(MODEL / "tier2/t2_hybrid_lgbm_optuna_meta.joblib")
        g2_text = joblib.load(MODEL / "tier2/t2_hybrid_lgbm_optuna_text.joblib")
        label = "PP #2b Hybrid LightGBM Optuna#50 (Task 32)"
    return {"g1": g1, "g2_meta": g2_meta, "g2_text": g2_text, "tier2_label": label}


def build_pipeline(
    models: dict[str, Any],
    tau1: float = 0.50,
    tau2: float = 0.50,
    margin_t1: float = 0.05,
    margin_t2: float = 0.08,
) -> TwoTierPipeline:
    return TwoTierPipeline(
        g1=models["g1"],
        g2_meta=models["g2_meta"],
        g2_text=models["g2_text"],
        tau1=tau1,
        tau2=tau2,
        margin_t1=margin_t1,
        margin_t2=margin_t2,
    )


def explain_single_review(
    row: dict[str, Any],
    models: dict[str, Any],
    tau1: float = 0.50,
    tau2: float = 0.50,
    margin_t1: float = 0.05,
    margin_t2: float = 0.08,
) -> dict[str, Any]:
    """Run shared `preprocess` + `TwoTierPipeline` and extract human-readable feature/token rationale."""
    raw_df = pd.DataFrame([row])
    pre_df = preprocess(raw_df)
    pipe = build_pipeline(models, tau1=tau1, tau2=tau2, margin_t1=margin_t1, margin_t2=margin_t2)
    pred_df = pipe.predict(raw_df, always_score_t2=True)
    res = pred_df.iloc[0].to_dict()

    # Tier-1 token log-odds contributions from TfidfVectorizer + LogisticRegression
    t1_drivers: list[dict[str, Any]] = []
    g1 = models["g1"]
    if hasattr(g1, "named_steps") and "tfidf" in g1.named_steps and "clf" in g1.named_steps:
        vec = g1.named_steps["tfidf"]
        clf = g1.named_steps["clf"]
        x_vec = vec.transform(pre_df["text_clean"])
        classes = list(clf.classes_)
        sign = 1.0 if (len(classes) >= 2 and classes[1] == "AI") else -1.0
        coef = clf.coef_[0] * sign
        names = vec.get_feature_names_out()
        nz_idx = x_vec.nonzero()[1]
        for idx in nz_idx:
            contrib = float(x_vec[0, idx] * coef[idx])
            t1_drivers.append(
                {
                    "token": str(names[idx]),
                    "contribution": contrib,
                    "direction": "Đẩy về AI" if contrib >= 0 else "Đẩy về Người",
                }
            )
        t1_drivers = sorted(t1_drivers, key=lambda d: -abs(d["contribution"]))[:10]

    # Tier-2 interpretable signals (PsyLing + MetaS1 or Attention branch weights)
    mode = "text_meta" if bool(pre_df["has_t2_meta"].iloc[0]) else "text_only"
    dense_df = extract_dense_tier2_features(pre_df, mode)
    active_g2 = models["g2_meta"] if mode == "text_meta" else models["g2_text"]

    branch_weights: dict[str, float] | None = None
    if hasattr(active_g2, "model") and hasattr(active_g2.model, "last_branch_weights_"):
        bw = active_g2.model.last_branch_weights_
        if bw is not None:
            arr = bw[0].detach().cpu().numpy().tolist()
            names_b = ["Lexical (SVD)", "PsyLing-22"] + (["MetaS1"] if mode == "text_meta" else [])
            branch_weights = {n: float(v) for n, v in zip(names_b, arr)}

    psy_row = dense_df.iloc[0].to_dict()
    highlights = [
        {"Chi_so": "Số từ thân bài (psy_wc)", "Gia_tri": round(float(psy_row.get("psy_wc", 0)), 1)},
        {"Chi_so": "Tỷ lệ từ dùng thật/thời gian (psy_temporal_real_ratio)", "Gia_tri": round(float(psy_row.get("psy_temporal_real_ratio", 0)), 4)},
        {"Chi_so": "Tỷ lệ đại từ ngôi 1 (psy_pron_1sg_ratio)", "Gia_tri": round(float(psy_row.get("psy_pron_1sg_ratio", 0)), 4)},
        {"Chi_so": "Tỷ lệ từ cực đoan/khen quá mức (psy_superlative_ratio)", "Gia_tri": round(float(psy_row.get("psy_superlative_ratio", 0)), 4)},
        {"Chi_so": "Đa dạng từ vựng TTR (psy_ttr)", "Gia_tri": round(float(psy_row.get("psy_ttr", 0)), 4)},
        {"Chi_so": "Tỷ lệ dấu chấm than (spl_excl_ratio)", "Gia_tri": round(float(psy_row.get("spl_excl_ratio", 0)), 4)},
    ]
    if mode == "text_meta":
        highlights.extend(
            [
                {"Chi_so": "Tương đồng tiêu đề - nội dung (Jaccard)", "Gia_tri": round(float(psy_row.get("meta_title_text_jaccard", 0)), 4)},
                {"Chi_so": "Số helpful / word_count", "Gia_tri": round(float(psy_row.get("meta_helpful_per_wc", 0)), 4)},
                {"Chi_so": "Có ảnh đính kèm (has_photo)", "Gia_tri": int(psy_row.get("meta_has_photo", 0))},
            ]
        )

    stripped_leak_cols = [c for c in FORBIDDEN_LEAK_COLS if c in raw_df.columns and raw_df[c].notna().any()]

    return {
        "prediction": res,
        "pre_snapshot": pre_df.iloc[0].to_dict(),
        "t1_drivers": t1_drivers,
        "t2_highlights": highlights,
        "branch_weights": branch_weights,
        "stripped_leak_cols": stripped_leak_cols,
        "tier2_mode": mode,
    }


def score_batch_queue(
    batch_df: pd.DataFrame,
    models: dict[str, Any],
    tau1: float = 0.50,
    tau2: float = 0.50,
    margin_t1: float = 0.05,
    margin_t2: float = 0.08,
) -> dict[str, Any]:
    """Score a batch and prioritize items for the human moderation queue (Task 42 A6)."""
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

    reasons = []
    for i, r in out.iterrows():
        if r["action_code"] == "queue":
            if abs(float(r["p_ai"]) - tau1) <= margin_t1:
                reasons.append("Ca biên Tầng 1 (nghi AI)")
            else:
                reasons.append(f"Ca biên Tầng 2 ({r['t2_branch']})")
        elif r["t2_branch"] == "fallback_text":
            reasons.append("Thiếu metadata -> fallback text_only")
        elif r["action_code"] == "block_ai":
            reasons.append("Vượt ngưỡng p_AI >= tau1")
        elif r["action_code"] == "block_fake":
            reasons.append("Vượt ngưỡng p_Gia >= tau2")
        else:
            reasons.append("Tin cậy thấp rủi ro -> Cho phép đăng")
    out["moderation_reason"] = reasons
    out["priority_score"] = np.round(1.0 - uncertainty, 4)

    n = len(out)
    n_queue = int((out["action_code"] == "queue").sum())
    n_block_ai = int((out["action_code"] == "block_ai").sum())
    n_block_fake = int((out["action_code"] == "block_fake").sum())
    n_allow = int((out["action_code"] == "allow").sum())
    n_fallback = int((out["t2_branch"] == "fallback_text").sum())

    # Estimate false positives when ground-truth labels exist (`val`), otherwise report uncertainty proxy
    est_fp_note = "Chưa có nhãn hậu kiểm (dữ liệu sản xuất)"
    actual_fpr = None
    if "y_3lop" in batch_df.columns:
        yt = batch_df["y_3lop"].astype(str).to_numpy()
        auth_mask = yt == "Human_Authentic"
        if auth_mask.any():
            fp_cnt = int(((out["action_code"].isin(["block_ai", "block_fake"]).to_numpy()) & auth_mask).sum())
            actual_fpr = fp_cnt / int(auth_mask.sum())
            est_fp_note = f"{fp_cnt}/{int(auth_mask.sum())} ca Thật bị chặn ({actual_fpr:.1%})"

    queue_df = out[out["action_code"] == "queue"].sort_values("priority_score", ascending=False).reset_index(drop=True)
    if queue_df.empty:
        # Show most uncertain reviews right below threshold as triage watchlist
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
