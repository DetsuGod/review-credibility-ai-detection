# Credibility Analysis & AI-Generated Content Detection in Online Reviews

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-DeBERTa--v3%20%7C%20Qwen2.5--3B-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit%206--Page%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/pytest-168%20passed-2EA043?logo=pytest&logoColor=white)](#testing--reproducibility)

> **End-to-end, 100% text-only two-tier moderation system** that simultaneously detects **AI-generated reviews**, **human-written deceptive reviews** (crowdsourced *turkers* & internal *employees*), and **authentic customer reviews** under strict asymmetric-cost constraints (2:1 false-accusation penalty) and zero-leakage entity-grouped evaluation.

---

## Key Highlights

- **Leakage-Free, 100% Text-Only Formulation:** Audited all 18 metadata columns via `s_leak` and the **AccTEMPO** framework (`M₁: 0.0000 → 0.7105`), proving metadata features leak data provenance (`ROC-AUC = 1.00`). Locked a unified `normalize_text()` pipeline across training and serving.
- **Two-Tier Hierarchical Architecture vs. Flat 3-Class Collapse:** Flat 3-class models misclassify **47.77% – 83.40%** of out-of-domain human reviews as AI due to cross-source style shortcuts. Decoupling into **Tier 1 (AI vs. Human)** → **Tier 2 (Human-Fake vs. Human-Authentic)** cuts out-of-domain AI false positives down to **0.31%** (OpSpam) and **0.40%** (Deception).
- **Psycholinguistic Gated Fusion (`M0 → M1 → M2 / SYS-05`):** After rigorously testing and closing external tabular enrichment (**84 configurations, 4 screening gates G1–G4, 0/14 significant gains on Transformer/LLM**), we fused **12 Ott psycholinguistic signals** directly inside `Qwen2.5-3B-Instruct` (4-bit NF4 + `rsLoRA`, training only `0.96%` of parameters — `29.94M / 3.12B`) via a learned sigmoid gate (`g ≈ 0.62`), **Asymmetric Focal Loss** (`γ = 1.5`, authentic weight `0.60` vs. fake `0.40`), and **5-fold hotel-grouped OOF Temperature Scaling** (`T = 0.7696`, `τ₂ = 0.550`).
  - Improved 5-seed mean Macro-F1 by **`+0.01945`** (`5/5` seeds won) and reduced cross-seed standard deviation by **6.6×** (`0.01752 → 0.00267`).
  - Cut Expected Calibration Error (**ECE**) by **2.8×** and reduced unseen-domain doctor FPR from **37.5% → 25.0%** on test.
- **Pre-Registered, Single-Shot Test Evaluation & Economic Breakeven:** All models, thresholds, and SHA-256 locks were frozen in `06_Results/PRE_REGISTRATION.md` prior to opening `test.parquet` **exactly once** (`06_Results/TEST_ACCESS_LOG.csv`). **`SYS-05`** is the **only system** achieving all KPIs and beating the `10,000 CU` no-moderation economic breakeven baseline (`9,529.5 CU`).
- **Interactive 6-Page Streamlit Demo (CPU & GPU):** Supports lightweight CPU inference (`~144 MB`, LightGBM + Hybrid LinearSVC) and live GPU `SYS-05` inference (`3.16 GB VRAM`, SHA-256 verified), batch CSV moderation with gray-zone priority queue, instant `54/54` test-metric verification (`0.21s`), BI/Data-Quality dashboard, and PSI/JSD/KS drift monitoring.

---

## System Architecture (`SYS-05`)

```text
Raw Review Text (100% text-only, zero metadata)
       │
       ▼
Unified normalize_text()  (UTF-8, strip HTML, collapse double-spaces, normalize quotes)
       │
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIER 1: AI-Generated Detection — DeBERTa-v3-base + Cross-Entropy (184.42M)   │
│ Threshold τ₁ = 0.50, Gray-Zone half-width δ₁ = ±0.05                         │
└──────────────┬───────────────────────────┬───────────────────────────────────┘
               │ p_AI ≥ 0.55               │ 0.45 < p_AI < 0.55
               ▼                           ▼
          [BLOCK: AI]             [GRAY-ZONE QUEUE]  ──► Human Moderator + XAI
               │ p_AI ≤ 0.45 (Human)
               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ TIER 2: Human-Fake Detection — 5-Seed Qwen2.5-3B (4-bit NF4 + rsLoRA)        │
│   + Gated Fusion (12 Ott psycholinguistic features, g ≈ 0.62)                │
│   + Asymmetric Focal Loss (γ = 1.5, w_auth = 0.60, w_fake = 0.40)            │
│   + 5-Fold Hotel-Grouped OOF Temperature Scaling (T = 0.7696, τ₂ = 0.550)    │
└──────────────┬───────────────────────────┬───────────────────────────────────┘
               │ p_Fake ≥ 0.60             │ 0.50 < p_Fake < 0.60
               ▼                           ▼
       [BLOCK: HUMAN-FAKE]        [GRAY-ZONE QUEUE]  ──► Human Moderator + XAI
               │ p_Fake ≤ 0.50
               ▼
       [ALLOW: AUTHENTIC]
```

---

## Benchmarks & Pre-Registered Test Results

Evaluated on the locked 3-class test split (**N = 3,342** reviews: `3,024` AI + `160` Human-Fake + `158` Human-Authentic; entity-grouped by hotel with `0` train/val/test overlap) and projected onto a realistic **10,000-review production batch** (`10%` bad rate, `2:1` FP:FN cost ratio, `1 CU` = manual review, `10 CU` = missed bad review, `20 CU` = false accusation):

| System | 3-Class Macro-F1 | Human-Fake Recall | Authentic FPR | ECE | Cost / 10k Reviews (CU) | Breakeven? |
|---|---:|---:|---:|---:|---:|---|
| No Moderation *(baseline)* | — | 0.00% | 0.00% | — | 10,000.0 CU | Breakeven |
| Single-Feature Heuristic Rule | — | 62.50% | 45.28% | — | 85,259.4 CU | No |
| `SYS-01` (TF-IDF LR + TF-IDF LR) | 0.72741 | 85.00% | 11.39% | 0.1580 | 21,776.6 CU | No |
| `SYS-02` (DeBERTa + HybridSVC) | 0.86913 | 85.62% | 15.19% | 0.0083 | 28,331.1 CU | No |
| `SYS-03` (DeBERTa + Qwen `M0`) | 0.91861 | 92.50% | 6.33% | 0.0037 | 11,888.5 CU | No |
| `SYS-04` (DeBERTa + Qwen `M1`) | 0.92064 | 93.75% | 6.96% | 0.0075 | 12,940.3 CU | No |
| **`SYS-05` (DeBERTa + Qwen `M2` OOF)** | **0.92651** | **93.75%** | **5.06%** | **0.0046** | **9,529.5 CU** *(9,493.5 w/ gray zone)* | **Yes (Only system)** |

### Visual Highlights

| Final Test Evaluation (`SYS-01` – `SYS-05`) | Gated Fusion Ablation (`M0 → M1 → M2`) |
|---|---|
| ![Final Test Summary](06_Results/b7_danh_gia/id51_outputs/t51_final_test_summary.png) | ![Direction 2 Ablation](06_Results/h1_nang_cao/huong2_full/t40_1_huong2_ablation_m0_m1_m2.png) |

| Gate Dynamics & Cross-Domain Slices | Asymmetric Cost & Breakeven Analysis |
|---|---|
| ![Gated Fusion Mechanism](06_Results/h1_nang_cao/phan_tich_vi_sao/t49_huong2_gate_and_slices.png) | ![Business Value Cost Analysis](06_Results/b7_danh_gia/id47_outputs/t47_business_value_cost_analysis.png) |

---

## Datasets & Split Protocol

| Code | Dataset | Domain | Raw Rows | Deduplicated | License | Role |
|---|---|---|---:|---:|---|---|
| **S1a** | OpSpam v1.4 *(Ott et al., 2011/2013)* | 20 Chicago hotels | 1,600 | 1,596 | CC BY-NC-SA 3.0 | Primary Tier 2 benchmark (`12/4/4` hotel-grouped split) |
| **S1b** | Deception *(Li et al., 2014)* | Hotels, Restaurants, Doctors | 2,836 | 2,832 | Academic Public | Cross-domain Tier 2 generalization (`191` unseen-domain + `56` employee) |
| **S2** | Fake Reviews *(Salminen et al., 2022)* | 10 Amazon categories | 40,432 | 40,372 | CC BY 4.0 | Tier 1 AI (GPT-2) vs. Human (`70/15/15` prefix-cluster split) |

- **Split integrity:** Fixed split seed `317` (stability seeds `2026–2030`), greedy stratified group splitting (`val/test PSI = 0.0013`), `0` overlap across IDs, text, prefix clusters, and hotel entities, SHA-256 locked in `04_Data/processed/HASHES.json`.
- Raw datasets and heavy model checkpoints are kept out of Git; see [`04_Data/raw/NGUON.md`](04_Data/raw/NGUON.md) and [`05_Model/README.md`](05_Model/README.md) for source links and SHA-256 manifests.

---

## Repository Structure

```text
.
├── 03_SourceCode/
│   ├── configs/          # Seed registry (317, 2026–2030) & experiment configs
│   ├── demo/             # 6-page Streamlit app (CPU & GPU SYS-05 inference, BI, drift)
│   ├── notebooks/        # Reproducible EDA, DQ/AccTEMPO, modeling & Kaggle GPU notebooks
│   ├── scripts/          # End-to-end CLI pipelines & single-shot 90_final_test.py
│   ├── src/              # Modular Python package (data, eda, quality, enrich, models, xai)
│   ├── tests/            # 168 automated pytest checks (unit, integration, demo, BI, drift)
│   └── requirements.txt
├── 04_Data/              # Data provenance manifests & SHA-256 split locks (HASHES.json)
├── 05_Model/             # Model checkpoint SHA-256 locks (checkpoint_lock.json) & setup guide
├── 06_Results/           # Locked metrics (so_lieu_chot.json), experiment logs, XAI & charts
└── 07_Demo/              # Sample batch CSV & demo walkthrough script
```

---

## Quick Start

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r 03_SourceCode/requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"
```

### 2. Run the Interactive 6-Page Streamlit Demo
```bash
streamlit run 03_SourceCode/demo/app.py
```
- **Page 01:** Single-review 2-tier moderation (4-color decision + local explanation + 1-click `SYS-05` GPU toggle).
- **Page 02:** Batch CSV upload (`07_Demo/demo_sample_batch_val.csv`) with priority gray-zone queue & CSV export.
- **Page 03:** Live SHA-256 verification (`13/13` artifacts) & instant recomputation of `54/54` test metrics (`0.21s`) + interactive threshold/cost simulator.
- **Page 04:** BI Dashboard (5 KPIs, 25 Data Quality rules, AccTEMPO leakage audit).
- **Page 05:** Empirical comparison of tabular enrichment contexts (`D0–D3`) & Direction 1 closure evidence.
- **Page 06:** Real-time drift monitoring (`PSI`, `JSD`, `KS`) with red-alert simulation.

### 3. Testing & Reproducibility
```bash
pytest 03_SourceCode/tests -q
```
All data loaders use `src.data.load_split(name)` with relative paths anchored at `src.paths.ROOT` (zero hardcoded machine paths).

---

## Authors & Acknowledgments

Developed by **Team 4 — DS317 (Enterprise Data Mining), University of Information Technology (UIT — VNUHCM)**:
- **Huỳnh Châu Kiệt** *(Team Lead)* — Project architecture, data enrichment & ablation analysis, Gated Fusion mechanism analysis, clean-machine reproducibility.
- **Vũ Đình Hải** — GPU Transformer & LLM PEFT (`DeBERTa-v3`, `Qwen2.5-3B` 4-bit `rsLoRA`), Direction 2 (`M1`/`M2`), XAI.
- **Ngô Bảo Lâm** — Tier 1 SOTA, 2-tier integration & threshold optimization, single-shot test harness, Streamlit Web Demo.
- **Trần Duy Khánh** — Evaluation framework, Tier 2 ML/DL + Optuna, Delta Lakehouse BI architecture & drift monitoring.
- **Huỳnh Văn Lên** — Data ingestion, entity-grouped splitting, EDA, 6-dimension Data Quality & AccTEMPO, unsupervised clustering.
