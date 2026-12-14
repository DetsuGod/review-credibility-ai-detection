"""Unit & UI tests for Task 39 (5-seed stability helpers) and Task 43 (Dashboard BI v1)."""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SOURCE_CODE = Path(__file__).resolve().parents[1]
REPO_ROOT = SOURCE_CODE.parent
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.quality.bi_metrics import (  # noqa: E402
    BI_DIMENSIONS,
    apply_stepwise_four_improvements,
    build_olap_sample_fact,
    build_sample_upload_csv,
    build_star_schema_v1_mapping,
    compute_current_kpis,
    evaluate_live_batch,
    load_cldl_reference_bundle,
    load_kpi_definitions,
    load_model_performance_by_dimensions,
    load_reference_val_sample,
    load_safe_split_df,
    olap_rollup_non_additive,
)


def _load_t39_module():
    path = SOURCE_CODE / "scripts" / "05_t2_mldl_5seed.py"
    spec = importlib.util.spec_from_file_location("t39_5seed", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kpi_targets_and_current_cards():
    defs = load_kpi_definitions()
    assert list(defs["kpi_id"]) == ["KPI-01", "KPI-02", "KPI-03", "KPI-04", "KPI-05"]
    kpi03_target = str(defs.set_index("kpi_id").loc["KPI-03", "muc_tieu"])
    assert "0.10" in kpi03_target or "10%" in kpi03_target

    cards_op = compute_current_kpis(benchmark="v1_opspam")
    assert len(cards_op) == 5
    by_id = {c.kpi_id: c for c in cards_op}
    assert by_id["KPI-01"].current_value >= 0.85 and by_id["KPI-01"].status == "Dat"
    assert by_id["KPI-02"].current_value >= 0.80 and by_id["KPI-02"].status == "Dat"
    assert "10.0%" in by_id["KPI-03"].target_display
    assert by_id["KPI-05"].current_value >= 0.95 and by_id["KPI-05"].status == "Dat"

    cards_dec = compute_current_kpis(benchmark="v1_deception")
    assert len(cards_dec) == 5
    by_dec = {c.kpi_id: c for c in cards_dec}
    assert by_dec["KPI-01"].current_value >= 0.82
    assert by_dec["KPI-05"].current_value >= 0.95


def test_v1_bi_dual_benchmarks_5dims_and_olap():
    for bench in ("v1_opspam", "v1_deception"):
        with pytest.raises(PermissionError):
            load_safe_split_df("test", benchmark=bench)
        bundle = load_cldl_reference_bundle(bench)
        assert len(bundle["rules"]) == 25
        slices = load_model_performance_by_dimensions(bench)
        assert not slices["by_domain"].empty
        assert not slices["by_polarity"].empty

        fact = build_olap_sample_fact(bench)
        for dim_col in ("domain", "entity", "polarity", "source", "label_raw", "batch_date"):
            rolled = olap_rollup_non_additive(fact, group_col=dim_col)
            assert not rolled.empty
            q = rolled["queue_rate"].dropna()
            assert ((q >= 0.0) & (q <= 1.0)).all()

    schema_df = build_star_schema_v1_mapping()
    dims = set(schema_df["Bang_Star_Schema"])
    assert {"dim_entity", "dim_domain", "dim_polarity"}.issubset(dims)

    # Evaluate live v1_deception batch WITHOUT `rating` column (pure text schema)
    dec_sample = load_reference_val_sample(n_rows=120, seed=317, benchmark="v1_deception")
    res_dec = evaluate_live_batch(dec_sample, near_dup=False, benchmark="v1_deception")
    for dim_col, _ in BI_DIMENSIONS:
        assert dim_col in res_dec["by_dimensions"]
        assert not res_dec["by_dimensions"][dim_col].empty


def test_olap_rollup_non_additive_sum_ratio():
    fact = pd.DataFrame(
        {
            "batch_date": ["2026-12-01", "2026-12-01"],
            "is_tp_fake": [90, 1],
            "is_fn_fake": [10, 9],
            "is_fp_authentic": [5, 1],
            "is_tn_authentic": [45, 9],
            "is_queued": [10, 0],
        }
    )
    rolled = olap_rollup_non_additive(fact)
    # Exact sum ratio = (90+1)/(100+10) = 91/110, NOT naive avg (0.90 + 0.10)/2 = 0.50
    assert rolled.loc[0, "recall_fake"] == pytest.approx(91.0 / 110.0)
    assert rolled.loc[0, "fpr_to_oan"] == pytest.approx(6.0 / 60.0)


def test_evaluate_live_batch_calls_score_quality_and_psi():
    with pytest.raises(PermissionError):
        load_safe_split_df("test")

    ref = pd.DataFrame(
        {
            "review_id": [f"S1_ref_{i}" for i in range(40)],
            "source": ["S1"] * 20 + ["S2"] * 20,
            "text": [f"Nice reliable item with {5 + (i % 6)} clean words here" for i in range(40)],
            "rating": [5] * 20 + [4] * 10 + [5] * 10,
            "category_raw": [None] * 20 + ["Books"] * 20,
            "label_raw": ["That"] * 10 + ["Gia"] * 10 + ["CG"] * 10 + ["OR"] * 10,
        }
    )
    dirty_batch = pd.DataFrame(
        {
            "review_id": [f"S2_cur_{i}" for i in range(20)],
            "source": ["S2"] * 20,
            "text": ["Great  product &amp; works nicely"] * 10 + ["Good  quality “review” test"] * 10,
            "rating": [5] * 15 + [4] * 5,
            "category_raw": ["Books_5"] * 20,
            "label_raw": ["CG"] * 10 + ["OR"] * 10,
        }
    )
    res = evaluate_live_batch(dirty_batch, ref_df=ref, near_dup=True, apply_four_improvements=True)
    comp = res["comparison"].set_index("dimension")
    assert comp.loc["Validity", "after_clean"] > comp.loc["Validity", "before_clean"]
    assert comp.loc["Consistency", "after_clean"] > comp.loc["Consistency", "before_clean"]
    assert comp.loc["Uniqueness", "after_clean"] >= comp.loc["Uniqueness", "before_clean"]
    assert "word_count" in set(res["psi_table"]["feature"])
    assert res["overall_gate"] in {"PASS", "WARN", "QUARANTINE"}


def test_task48_stepwise_four_improvements_and_sample_csv_upload():
    import io

    long_base = (
        "We stayed five quiet nights at this downtown boutique hotel near Millennium Park and walked along Michigan Avenue every morning "
        "enjoying coffee near the riverfront before meetings started and returning to clean large rooms with marble bath, fast elevators, "
        "prompt front desk service, helpful concierge advice, firm mattresses, dark curtains, and peaceful sleep throughout the entire trip."
    )
    near_copy = " ".join(long_base.split()[:-1])
    dirty = pd.DataFrame(
        [
            {"review_id": "S1_01", "source": "S1", "domain": "hotel", "entity": "monaco", "polarity": "pos", "writer_type": "truthful", "ott_fold": 1, "rating": np.nan, "category_raw": np.nan, "label_raw": "truthful", "text": f"  {long_base} &amp; “great”  "},
            {"review_id": "S1_01_EXACT", "source": "S1", "domain": "hotel", "entity": "monaco", "polarity": "pos", "writer_type": "truthful", "ott_fold": 1, "rating": np.nan, "category_raw": np.nan, "label_raw": "truthful", "text": f"  {long_base} &amp; “great”  "},
            {"review_id": "S1_01_NEAR", "source": "S1", "domain": "hotel", "entity": "monaco", "polarity": "pos", "writer_type": "truthful", "ott_fold": 1, "rating": np.nan, "category_raw": np.nan, "label_raw": "truthful", "text": f"{near_copy}"},
            {"review_id": "S2_01", "source": "S2", "domain": "product", "entity": "Books", "polarity": np.nan, "writer_type": "gpt2", "rating": 5, "category_raw": "Books_5", "label_raw": "CG", "text": "Great  value &amp; works smoothly as described."},
            {"review_id": "S2_02", "source": "S2", "domain": "product", "entity": "Books", "polarity": np.nan, "writer_type": "customer", "rating": 1, "category_raw": "Books_5", "label_raw": "OR", "text": "Stopped working within two days of normal use."},
        ]
    )
    step_out = apply_stepwise_four_improvements(dirty, benchmark="v1_opspam", near_dup=True)
    steps = step_out["stepwise_df"]
    assert len(steps) == 5
    # Step 1 fixes Validity & Consistency
    assert steps.loc[1, "Validity"] > steps.loc[0, "Validity"]
    assert steps.loc[1, "Consistency"] > steps.loc[0, "Consistency"]
    # Step 2 + 3 drop exact & near duplicates -> Uniqueness hits 1.0
    assert steps.loc[2, "so_dong"] == 4
    assert steps.loc[3, "so_dong"] == 3
    assert steps.loc[3, "Uniqueness"] == pytest.approx(1.0)
    # Step 4 imputes missing S2 polarity from rating -> Completeness reaches 1.0
    assert steps.loc[4, "Completeness"] == pytest.approx(1.0)
    assert step_out["summary_counts"]["n_polarity_imputed"] == 2

    # Simulate realistic CSV bytes round-trip from noisy val sample builder (no test split access)
    sample_noisy = build_sample_upload_csv("v1_opspam", n_rows=60, seed=317)
    csv_buf = io.StringIO(sample_noisy.to_csv(index=False))
    uploaded_df = pd.read_csv(csv_buf)
    live = evaluate_live_batch(uploaded_df, near_dup=True, benchmark="v1_opspam", apply_four_improvements=True)
    assert len(live["stepwise_improvements"]) == 5
    assert live["n_rows_after"] < live["n_rows"]
    assert live["active_dq_score"] >= 0.95
    assert "word_count" in set(live["psi_table"]["feature"])


def test_task48_page04_a7_renders_without_tier1_checkpoints():
    from streamlit.testing.v1 import AppTest

    at_home = AppTest.from_file(str(SOURCE_CODE / "demo" / "app.py"), default_timeout=45)
    at_home.run()
    assert not at_home.exception
    assert len(at_home.metric) == 5

    exp_p03 = 0
    for page_name, exp_metrics in [
        ("03_Do_do_test.py", exp_p03),
        ("04_BI_KPI_va_CLDL.py", 5),
        ("05_Lam_giau_H1.py", 13),  # Task 53: 4 cụm C5 + 3 cổng + 4 đếm review + 2 xác suất
        ("06_Giam_sat.py", 0),
    ]:
        at_p = AppTest.from_file(str(SOURCE_CODE / "demo" / "pages" / page_name), default_timeout=60)
        at_p.run()
        assert not at_p.exception, f"{page_name} raised exception: {at_p.exception}"
        assert len(at_p.metric) == exp_metrics

    at_bi = AppTest.from_file(str(SOURCE_CODE / "demo" / "pages" / "04_BI_KPI_va_CLDL.py"), default_timeout=60)
    at_bi.run()
    assert not at_bi.exception
    assert len(at_bi.dataframe) >= 6
    at_bi.radio[0].set_value("v1_deception").run()
    assert not at_bi.exception
    assert len(at_bi.metric) == 5
    at_bi.checkbox[0].set_value(False).run()
    assert not at_bi.exception


def test_explain_single_review_and_batch_queue_a1_a4_a6():
    demo_dir = SOURCE_CODE / "demo"
    if str(demo_dir) not in sys.path:
        sys.path.insert(0, str(demo_dir))
    from serve_service import (
        explain_single_review,
        get_default_thresholds,
        get_v1_sample_reviews,
        load_serving_models,
        load_v1_val_sample,
        score_batch_queue,
        verify_a5_final_test_metrics,
        verify_model_locks,
    )

    locks = verify_model_locks()
    local_locks = [r for r in locks if r["scope"] == "local_ready"]
    assert len(local_locks) >= 4 and all(r["sha_verified"] for r in local_locks), f"Local SHA verification failed: {local_locks}"

    thresh = get_default_thresholds()
    assert 0.1 <= thresh["tau1"] <= 0.9 and 0.1 <= thresh["tau2"] <= 0.9

    samples = get_v1_sample_reviews()
    assert len(samples) == 4

    models = load_serving_models(tier1_family="t1_lightgbm_v1", tier2_family="auto", verify_sha=True)
    fb_res = explain_single_review(
        {
            "review_id": "V1_TEST_01",
            "text": "Stayed two nights near Millennium Park; quiet room and helpful front desk staff.",
            "polarity": "pos",
            "rating": 5,
            "vp": "N",
        },
        models,
        tau1=thresh["tau1"],
        tau2=thresh["tau2"],
        margin_t1=thresh["margin_t1"],
        margin_t2=thresh["margin_t2"],
    )
    assert fb_res["prediction"]["t2_branch"] in {"fallback_text", "skipped_ai"}
    assert "vp" in fb_res["stripped_leak_cols"]
    assert "rating" in fb_res["stripped_leak_cols"]
    assert fb_res["polarity_input"] == "pos"
    assert len(fb_res["t1_stylometry"]) > 0
    assert len(fb_res["t2_highlights"]) > 0

    with pytest.raises(PermissionError):
        load_v1_val_sample("test")

    val_batch = load_v1_val_sample("v1_opspam", n_rows=60, seed=317)
    q_res = score_batch_queue(val_batch, models, tau1=thresh["tau1"], tau2=thresh["tau2"], margin_t1=0.10, margin_t2=0.12)
    assert q_res["summary"]["total"] == 60
    assert q_res["summary"]["actual_fpr"] is not None
    assert len(q_res["queue"]) > 0

    a5 = verify_a5_final_test_metrics(REPO_ROOT / "06_Results" / "__nonexistent_test_lock__.json")
    assert a5["status"] == "LOCKED_PRE_T6"


def test_train_serve_preprocess_500_row_parity():
    from src.serve.preprocess import preprocess

    batch_500 = load_safe_split_df("val").iloc[:500].reset_index(drop=True)
    batch_out = preprocess(batch_500).reset_index(drop=True)
    row_outs = pd.concat([preprocess(row.to_dict()) for _, row in batch_500.iterrows()], ignore_index=True)
    pd.testing.assert_frame_equal(batch_out, row_outs)


def test_streamlit_bi_pages_render_cleanly():
    from streamlit.testing.v1 import AppTest

    at_home = AppTest.from_file(str(SOURCE_CODE / "demo" / "app.py"), default_timeout=45)
    at_home.run()
    assert not at_home.exception
    assert len(at_home.metric) == 5

    exp_p03 = 0
    for page_name, exp_metrics in [
        ("01_Du_doan.py", 0),
        ("02_Lo_kiem_duyet.py", 5),
        ("03_Do_do_test.py", exp_p03),
        ("04_BI_KPI_va_CLDL.py", 5),
        ("05_Lam_giau_H1.py", 13),  # Task 53: 4 cụm C5 + 3 cổng + 4 đếm review + 2 xác suất
        ("06_Giam_sat.py", 0),
    ]:
        at_p = AppTest.from_file(str(SOURCE_CODE / "demo" / "pages" / page_name), default_timeout=60)
        at_p.run()
        assert not at_p.exception, f"{page_name} raised exception: {at_p.exception}"
        assert len(at_p.metric) == exp_metrics, f"{page_name} expected {exp_metrics} metrics, got {len(at_p.metric)}"
        if page_name == "01_Du_doan.py":
            submit_btns = [b for b in at_p.button if "Phân Tích" in str(b.label)]
            assert len(submit_btns) == 1
            submit_btns[0].click().run()
            assert not at_p.exception
            assert len(at_p.metric) == 3, f"Expected 3 metrics after submit, got {len(at_p.metric)}"

    # Toggle Page 04 interactively across benchmark (`v1_deception`) and A7 Tab 2 controls
    at_bi = AppTest.from_file(str(SOURCE_CODE / "demo" / "pages" / "04_BI_KPI_va_CLDL.py"), default_timeout=60)
    at_bi.run()
    assert not at_bi.exception
    at_bi.radio[0].set_value("v1_deception").run()
    assert not at_bi.exception
    assert len(at_bi.metric) == 5
    # Verify Task 48 A7 download sample button and stepwise table render cleanly
    assert any("Tải CSV mẫu có nhiễu" in str(b.label) for b in at_bi.button) or len(at_bi.dataframe) >= 4
    at_bi.checkbox[0].set_value(False).run()
    assert not at_bi.exception


def test_streamlit_light_only_default_theme_config():
    import tomllib

    cfg_path = SOURCE_CODE / "demo" / ".streamlit" / "config.toml"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    theme = cfg["theme"]
    assert theme["base"] == "light"
    assert theme["primaryColor"] == "#1E40AF"
    assert theme["backgroundColor"] == "#F8FAFC"
    assert theme["secondaryBackgroundColor"] == "#FFFFFF"
    assert theme["textColor"] == "#0F172A"
    assert "dark" not in theme and "light" not in theme
    assert theme["sidebar"]["backgroundColor"] == "#FFFFFF"

    theme_src = (SOURCE_CODE / "demo" / "ui_theme.py").read_text(encoding="utf-8")
    assert "color-scheme: light;" in theme_src


def test_t39_stability_helpers_and_seeds():
    mod = _load_t39_module()
    assert mod.STABILITY_SEEDS == [2026, 2027, 2028, 2029, 2030]

    toy = pd.DataFrame(
        [
            {
                "candidate_id": "m1",
                "model_label": "M1",
                "feature_mode": "text_meta",
                "seed": s,
                "Macro-F1": 0.65 + idx * 0.002,
                "F1_That": 0.50 + idx * 0.002,
                "F1_Gia": 0.80 + idx * 0.002,
                "Balanced Acc": 0.66,
                "PR-AUC": 0.86,
                "ROC-AUC": 0.72,
                "FPR_to_oan": 0.44,
                "ECE": 0.15,
                "checkpoint_sha256": f"sha_{s}",
            }
            for idx, s in enumerate([2026, 2027, 2028, 2029, 2030])
        ]
    )
    summary = mod.summarize_stability_records(toy)
    assert summary.loc[0, "MacroF1_mean"] == pytest.approx(0.654)
    assert summary.loc[0, "MacroF1_std"] == pytest.approx(float(np.std([0.65, 0.652, 0.654, 0.656, 0.658], ddof=1)))
    assert int(summary.loc[0, "rep_seed"]) == 2028


def test_no_personal_paths_in_t39_t43_code():
    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\]|khánh[/\\]|VS CODE|\\Users\\", re.I)
    targets = [
        SOURCE_CODE / "scripts" / "05_t2_mldl_5seed.py",
        SOURCE_CODE / "src" / "quality" / "bi_metrics.py",
        SOURCE_CODE / "demo" / "app.py",
        SOURCE_CODE / "demo" / "ui_theme.py",
        SOURCE_CODE / "demo" / "serve_service.py",
        *sorted((SOURCE_CODE / "demo" / "pages").glob("*.py")),
    ]
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        assert not pat.search(txt), f"Found forbidden path in {path.relative_to(REPO_ROOT)}"
