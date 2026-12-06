"""Task 13 — kiểm thử tự động harness đánh giá dùng chung (đối chiếu C7 §3/§5 & sklearn.metrics)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.config import seed  # noqa: E402
from src.eval import (  # noqa: E402
    LOG_COLUMNS,
    auc_rank,
    auc_trapezoid,
    average_precision,
    binary_counts,
    binary_metrics,
    bootstrap_ci,
    evaluate,
    log_run,
    make_strata_key,
    multiclass_metrics,
    paired_bootstrap_diff,
    roc_points,
    s_perf,
)


def test_public_imports_and_seed() -> None:
    assert callable(evaluate)
    assert callable(bootstrap_ci)
    assert callable(log_run)
    assert seed() == 317


def test_binary_metrics_and_zero_division_match_sklearn() -> None:
    # C7 §3.7–3.8 & §5.1 (10.000 mẫu, 100 gian lận)
    y_true = np.r_[np.ones(100, int), np.zeros(9900, int)]
    y_pred = np.r_[np.ones(80, int), np.zeros(20, int), np.ones(170, int), np.zeros(9730, int)]
    tn_l, fp_l, fn_l, tp_l = skm.confusion_matrix(y_true, y_pred).ravel()
    assert (tp_l, fp_l, fn_l, tn_l) == binary_counts(y_true, y_pred) == (80, 170, 20, 9730)

    mine = binary_metrics(tp_l, fp_l, fn_l, tn_l)
    lib = {
        "Accuracy": skm.accuracy_score(y_true, y_pred),
        "Precision": skm.precision_score(y_true, y_pred),
        "Recall": skm.recall_score(y_true, y_pred),
        "Specificity": skm.recall_score(y_true, y_pred, pos_label=0),
        "F1": skm.f1_score(y_true, y_pred),
        "F2": skm.fbeta_score(y_true, y_pred, beta=2),
        "Balanced Acc": skm.balanced_accuracy_score(y_true, y_pred),
        "MCC": skm.matthews_corrcoef(y_true, y_pred),
    }
    assert all(np.isclose(mine[k], v, atol=1e-12) for k, v in lib.items())

    # Ca suy biến 0/0 (Dummy luôn đoán 0)
    m_dummy = binary_metrics(*binary_counts(y_true, np.zeros(10_000, int)))
    assert m_dummy["Precision"] == 0.0 and m_dummy["F1"] == 0.0 and m_dummy["MCC"] == 0.0


def test_roc_pr_auc_with_ties_match_sklearn() -> None:
    # C7 §3.10 (10 mẫu)
    roc_y = np.array([1, 1, 0, 1, 0, 0, 1, 0, 0, 0])
    roc_s = np.array([0.95, 0.85, 0.80, 0.70, 0.55, 0.45, 0.40, 0.30, 0.20, 0.10])
    fpr_h, tpr_h, _ = roc_points(roc_y, roc_s)
    assert np.isclose(auc_trapezoid(fpr_h, tpr_h), 20 / 24)
    assert np.isclose(auc_rank(roc_y, roc_s), 20 / 24)
    assert np.isclose(average_precision(roc_y, roc_s), 0.25 * (1 + 1 + 3 / 4 + 4 / 7))

    # C7 §5.2 (2.000 mẫu có nhiều điểm trùng làm tròn 2 chữ số)
    rng = np.random.default_rng(seed())
    y5 = (rng.random(2000) < 0.15).astype(int)
    s5 = np.round(np.clip(rng.normal(0.35 + 0.25 * y5, 0.15), 0, 1), 2)
    fpr_l, tpr_l, _ = skm.roc_curve(y5, s5, drop_intermediate=False)
    fpr_m, tpr_m, _ = roc_points(y5, s5)
    assert np.allclose(fpr_l, fpr_m) and np.allclose(tpr_l, tpr_m)
    assert np.isclose(skm.roc_auc_score(y5, s5), auc_rank(y5, s5), atol=1e-12)
    assert np.isclose(skm.average_precision_score(y5, s5), average_precision(y5, s5), atol=1e-12)


def test_multiclass_metrics_match_sklearn() -> None:
    # C7 §3.12–3.13 & §5.3 (ticket 300 mẫu + MOOC V0/V1)
    cm_ticket = np.array([[120, 20, 10], [15, 60, 5], [5, 10, 55]])
    lab3 = np.array(["KT", "TT", "GH"])
    y_t = np.repeat(np.repeat(lab3, 3), cm_ticket.ravel())
    y_p = np.repeat(np.tile(lab3, 3), cm_ticket.ravel())

    my_mc = multiclass_metrics(cm_ticket)
    lib_mc = {
        "Accuracy": skm.accuracy_score(y_t, y_p),
        "Macro-P": skm.precision_score(y_t, y_p, average="macro", zero_division=0),
        "Macro-R": skm.recall_score(y_t, y_p, average="macro", zero_division=0),
        "Macro-F1": skm.f1_score(y_t, y_p, average="macro", zero_division=0),
        "Weighted-F1": skm.f1_score(y_t, y_p, average="weighted", zero_division=0),
        "Micro-F1": skm.f1_score(y_t, y_p, average="micro", zero_division=0),
        "Balanced Acc": skm.balanced_accuracy_score(y_t, y_p),
        "MCC": skm.matthews_corrcoef(y_t, y_p),
        "Kappa": skm.cohen_kappa_score(y_t, y_p),
    }
    assert all(np.isclose(my_mc[k], v, atol=1e-12) for k, v in lib_mc.items())
    assert 0.0 < s_perf(my_mc) < 1.0

    cm_raw = np.array([[0, 0, 223], [0, 0, 605], [0, 0, 231_625]])
    m_raw = multiclass_metrics(cm_raw)
    assert (round(m_raw["Accuracy"], 4), round(m_raw["Macro-F1"], 3), m_raw["MCC"], m_raw["Kappa"]) == (0.9964, 0.333, 0.0, 0.0)


def test_evaluate_parquet_csv_binary_and_3class(tmp_path: Path) -> None:
    rng = np.random.default_rng(seed())
    n = 400
    yt_str = np.where(np.arange(n) < 120, "AI", "Nguoi")
    p_val = np.clip(np.where(yt_str == "AI", 0.78, 0.22) + rng.normal(0, 0.18, n), 0.01, 0.99)
    df_bin = pd.DataFrame(
        {
            "review_id": [f"R_{i}" for i in range(n)],
            "y_true": yt_str,
            "p": p_val,
            "group_id": [f"G_{i // 4}" for i in range(n)],
        }
    )
    pq_path = tmp_path / "bin_pred.parquet"
    csv_path = tmp_path / "bin_pred.csv"
    df_bin.to_parquet(pq_path, index=False)
    df_bin.to_csv(csv_path, index=False)

    ev_pq = evaluate(pq_path)
    ev_csv = evaluate(csv_path)
    yt01 = (yt_str == "AI").astype(int)
    yp01 = (p_val >= 0.5).astype(int)
    assert np.isclose(ev_pq["Macro-F1"], ev_csv["Macro-F1"])
    assert np.isclose(ev_pq["Accuracy"], skm.accuracy_score(yt01, yp01))
    assert np.isclose(ev_pq["Macro-F1"], skm.f1_score(yt01, yp01, average="macro"))
    assert np.isclose(ev_pq["MCC"], skm.matthews_corrcoef(yt01, yp01))
    assert np.isclose(ev_pq["Kappa"], skm.cohen_kappa_score(yt01, yp01))
    assert np.isclose(ev_pq["ROC-AUC"], skm.roc_auc_score(yt01, p_val))
    assert np.isclose(ev_pq["PR-AUC"], skm.average_precision_score(yt01, p_val))
    assert np.isclose(ev_pq["Brier"], skm.brier_score_loss(yt01, p_val))
    assert 0.0 <= ev_pq["ECE"] <= 1.0 and 0.0 <= ev_pq["FPR_to_oan"] <= 1.0

    # End-to-end 3 lớp
    df_3c = pd.DataFrame(
        {
            "review_id": [f"R3_{i}" for i in range(6)],
            "y_true": ["Human_Authentic", "Human_Authentic", "Human_Fake", "Human_Fake", "AI_Generated", "AI_Generated"],
            "y_pred": ["Human_Authentic", "Human_Fake", "Human_Fake", "Human_Authentic", "AI_Generated", "AI_Generated"],
        }
    )
    ev_3c = evaluate(df_3c)
    assert np.isclose(ev_3c["FPR_to_oan"], 0.5)
    assert np.isclose(ev_3c["Macro-F1"], skm.f1_score(df_3c["y_true"], df_3c["y_pred"], average="macro"))


def test_bootstrap_ci_paired_reproducible_and_nan_guard() -> None:
    rng = np.random.default_rng(seed())
    n = 400
    yt_str = np.where(np.arange(n) < 120, "AI", "Nguoi")
    p_base = np.clip(np.where(yt_str == "AI", 0.78, 0.22) + rng.normal(0, 0.18, n), 0.01, 0.99)
    p_better = np.clip(np.where(yt_str == "AI", 0.92, 0.08), 0.01, 0.99)

    df_base = pd.DataFrame({"review_id": [f"R_{i}" for i in range(n)], "y_true": yt_str, "p": p_base, "group_id": [f"G_{i // 4}" for i in range(n)]})
    df_better = df_base.assign(p=p_better)

    # Bảo vệ NaN ở product_id không bị gộp thành cụm -1
    prod_col = [f"P_{i // 5}" if i < 120 else np.nan for i in range(n)]
    df_base_nan = df_base.drop(columns=["group_id"]).assign(product_id=prod_col)
    df_better_nan = df_better.drop(columns=["group_id"]).assign(product_id=prod_col)

    ci_1 = bootstrap_ci(df_better_nan, df_base_nan, metric="macro_f1", n_boot=200, seed=seed())
    ci_2 = bootstrap_ci(df_better_nan, df_base_nan, metric="macro_f1", n_boot=200, seed=seed())
    assert ci_1["diff"] == ci_2["diff"] and ci_1["ci_low"] == ci_2["ci_low"]
    assert ci_1["n_clusters"] == (120 // 5) + (n - 120)
    assert ci_1["significant"] and ci_1["ci_low"] > 0.0

    # Đối chiếu 1e-12 giữa bootstrap vector hóa và hàm C7 gốc
    for m_name, m_fn, use_p in [
        ("macro_f1", lambda yt, yp: float(skm.f1_score(yt, yp, average="macro", zero_division=0)), False),
        ("pr_auc", lambda yt, s: average_precision((yt == "AI").astype(int), s), True),
        ("roc_auc", lambda yt, s: auc_rank((yt == "AI").astype(int), s), True),
    ]:
        fast_r = bootstrap_ci(df_better, df_base, metric=m_name, n_boot=60, seed=seed())
        ref_r = paired_bootstrap_diff(
            df_better["y_true"].to_numpy(),
            df_better["p"].to_numpy() if use_p else np.where(df_better["p"] >= 0.5, "AI", "Nguoi"),
            df_base["p"].to_numpy() if use_p else np.where(df_base["p"] >= 0.5, "AI", "Nguoi"),
            m_fn,
            n_boot=60,
            groups=df_better["group_id"],
            seed=seed(),
            require_both_classes=use_p,
        )
        assert np.isclose(fast_r["ci_low"], ref_r["ci_low"], atol=1e-12), m_name
        assert np.isclose(fast_r["ci_high"], ref_r["ci_high"], atol=1e-12), m_name


def test_stratified_row_bootstrap_matches_reference_and_preserves_strata() -> None:
    rng = np.random.default_rng(seed())
    hotels = ["hilton", "james", "monaco", "sofitel"]
    rows = []
    idx = 0
    for h in hotels:
        for y in ["That", "Gia"]:
            for pol in ["pos", "neg"]:
                for _ in range(20):
                    p_b = float(np.clip((0.72 if y == "Gia" else 0.28) + rng.normal(0, 0.18), 0.02, 0.98))
                    p_a = float(np.clip((0.88 if y == "Gia" else 0.14) + rng.normal(0, 0.14), 0.02, 0.98))
                    rows.append(
                        {
                            "review_id": f"S1_{idx}",
                            "entity": h,
                            "y_t2": y,
                            "y_true": y,
                            "polarity": pol,
                            "p_a": p_a,
                            "p_b": p_b,
                        }
                    )
                    idx += 1
    df = pd.DataFrame(rows)
    df_a = df[["review_id", "entity", "y_t2", "y_true", "polarity", "p_a"]].rename(columns={"p_a": "p"})
    df_b = df[["review_id", "entity", "y_t2", "y_true", "polarity", "p_b"]].rename(columns={"p_b": "p"})

    strata_vec = make_strata_key(df_a, ("entity", "y_t2", "polarity"))
    assert len(np.unique(strata_vec)) == 16

    s_single = bootstrap_ci(df_a, metric="macro_f1", n_boot=80, strata_col=["entity", "y_t2", "polarity"], seed=seed())
    assert s_single["bootstrap_type"] == "stratified_row" and s_single["n_strata"] == 16

    for m_name, m_fn, use_p in [
        ("macro_f1", lambda yt, yp: float(skm.f1_score(yt, yp, average="macro", zero_division=0)), False),
        ("pr_auc", lambda yt, s: average_precision((yt == "Gia").astype(int), s), True),
        ("roc_auc", lambda yt, s: auc_rank((yt == "Gia").astype(int), s), True),
        ("fpr_to_oan", lambda yt, yp: float(np.mean(yp[yt == "That"] == "Gia")), False),
    ]:
        fast_s = bootstrap_ci(
            df_a,
            df_b,
            metric=m_name,
            n_boot=80,
            strata_col=["entity", "y_t2", "polarity"],
            seed=seed(),
        )
        ref_s = paired_bootstrap_diff(
            df_a["y_true"].to_numpy(),
            df_a["p"].to_numpy() if use_p else np.where(df_a["p"] >= 0.5, "Gia", "That"),
            df_b["p"].to_numpy() if use_p else np.where(df_b["p"] >= 0.5, "Gia", "That"),
            m_fn,
            n_boot=80,
            strata=strata_vec,
            seed=seed(),
            require_both_classes=use_p,
        )
        assert fast_s["bootstrap_type"] == "stratified_row" and fast_s["n_strata"] == 16
        assert np.isclose(fast_s["ci_low"], ref_s["ci_low"], atol=1e-12), m_name
        assert np.isclose(fast_s["ci_high"], ref_s["ci_high"], atol=1e-12), m_name


def test_log_run_17_columns_and_validation(tmp_path: Path) -> None:
    log_file = tmp_path / "nhat_ky.csv"
    df_log = log_run(
        run_id="test_001",
        nguoi="Khanh",
        buoc="13",
        tang="T1",
        mo_hinh="UnitTest",
        phien_ban_du_lieu="task11_v1",
        hash_du_lieu="abc",
        tap_danh_gia="val",
        macro_f1=0.95,
        f1_tung_lop={"AI": 0.94, "Nguoi": 0.96},
        notebook="03_SourceCode/notebooks/ID_13_harness_baseline_t1.ipynb",
        duong_dan_artifact="test.parquet",
        log_path=log_file,
    )
    assert list(df_log.columns) == LOG_COLUMNS and len(df_log) == 1

    # Kiểm tra upsert không nhân đôi dòng trùng run_id
    df_up = log_run(
        run_id="test_001",
        nguoi="Khanh",
        buoc="13",
        tang="T1",
        mo_hinh="UnitTest",
        phien_ban_du_lieu="task11_v1",
        hash_du_lieu="abc",
        tap_danh_gia="val",
        macro_f1=0.96,
        f1_tung_lop={"AI": 0.95, "Nguoi": 0.97},
        notebook="03_SourceCode/notebooks/ID_13_harness_baseline_t1.ipynb",
        duong_dan_artifact="test.parquet",
        log_path=log_file,
        upsert=True,
    )
    assert len(df_up) == 1 and df_up.loc[0, "macro_f1"] == 0.96

    # Kiểm tra log_run không làm biến đổi seed="317" thành "317.0" khi có dòng seed rỗng
    log_run(
        run_id="empty_seed_row",
        nguoi="Len",
        buoc="12",
        tang="",
        mo_hinh="EDA",
        phien_ban_du_lieu="v1-opspam",
        hash_du_lieu="abc",
        tap_danh_gia="oof",
        macro_f1=0.0,
        f1_tung_lop={},
        notebook="nb",
        duong_dan_artifact="a",
        sieu_tham_so={},
        log_path=log_file,
    )
    # Kiểm tra upsert giữ nguyên 100% trích dẫn ở dòng cũ có dấu chấm phẩy (VD: dòng Task 23)
    raw_lines = log_file.read_text(encoding="utf-8").splitlines()
    raw_lines[-1] = raw_lines[-1].replace(",317,", ",,", 1)
    quoted_row = 'T23-sample,04/12/2026,Hai,B6,T2,"DeBERTa; RoBERTa",split_t11,abc,317,{},val,0.8,{},nb,,note,art'
    raw_lines.append(quoted_row)
    log_file.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    log_run(
        run_id="test_001",
        nguoi="Khanh",
        buoc="13",
        tang="T1",
        mo_hinh="UnitTest2",
        phien_ban_du_lieu="v1-opspam",
        hash_du_lieu="abc",
        tap_danh_gia="val",
        macro_f1=0.97,
        f1_tung_lop={"AI": 0.96, "Nguoi": 0.98},
        notebook="03_SourceCode/notebooks/ID_13_harness_baseline_t1.ipynb",
        duong_dan_artifact="test.parquet",
        log_path=log_file,
        upsert=True,
    )
    txt_after = log_file.read_text(encoding="utf-8")
    assert "317.0" not in txt_after, f"log_run turned seed into float: {txt_after}"
    assert quoted_row in txt_after, f"log_run mutated existing quoted line: {txt_after}"

    with pytest.raises(ValueError):
        log_run(
            run_id="bad",
            nguoi="Khanh",
            buoc="13",
            tang="T1",
            mo_hinh="X",
            phien_ban_du_lieu="v1",
            hash_du_lieu="x",
            tap_danh_gia="invalid_split",
            macro_f1=0.5,
            f1_tung_lop={},
            notebook="n",
            duong_dan_artifact="a",
            log_path=log_file,
        )
