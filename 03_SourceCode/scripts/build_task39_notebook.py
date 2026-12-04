"""Build chart, execute, and verify Task 39 5-seed stability notebook (`ID_39_t2_mldl_5seed.ipynb`)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import nbformat as nbf

SOURCE_CODE = Path(__file__).resolve().parents[1]
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.paths import ROOT  # noqa: E402


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            "# [Task 39] Kiểm tra ổn định 5 seed (`2026–2030`) cho Top-2 Tầng 2 thuộc nhánh ML/DL\n\n"
            "- **Mã công việc:** `[39]` (Tuần T4 — Mục `10.4` Kế hoạch & `PRE_REGISTRATION.md`)\n"
            "- **Người phụ trách:** Khánh\n"
            "- **Ứng viên Top-2 từ Task 32 (`val S1`):**\n"
            "  1. **Top-1:** **PP `#6 Inductive Attr-Attn DL`** (`InductiveAttrClassifier` — `Val Macro-F1 = 0,65506`, `PR-AUC = 0,86931`)\n"
            "  2. **Top-2:** **PP `#2b Hybrid LightGBM Optuna#50`** (`HybridLGBMClassifier` — `Val Macro-F1 = 0,64786`, `PR-AUC = 0,86178`)\n"
            "- **Phạm vi dữ liệu:** `train (S1, N=34.275)` -> `val (S1, N=7.345)`, tuyệt đối không mở `test`.\n"
            "- **Script tái lập:** `03_SourceCode/scripts/05_t2_mldl_5seed.py`"
        )
    )

    c1 = """import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

# Locate repo root cleanly via relative lookup (no personal paths)
here = Path.cwd().resolve()
for cand in [here, *here.parents]:
    if (cand / "03_SourceCode" / "src" / "paths.py").exists():
        if str(cand / "03_SourceCode") not in sys.path:
            sys.path.insert(0, str(cand / "03_SourceCode"))
        break

from src.config import stability_seeds
from src.models.tier2 import sha256_file
from src.paths import MODEL, RESULTS, ROOT

SEEDS = stability_seeds()
OUT_DIR = RESULTS / "b6_mo_hinh" / "id39_outputs"
LOCK_PATH = MODEL / "tier2" / "stability_5seed_lock.json"
print(f"Repo ROOT basename: {ROOT.name} | Stability seeds: {SEEDS}")
assert SEEDS == [2026, 2027, 2028, 2029, 2030]
"""
    cells.append(nbf.v4.new_code_cell(c1))

    c2 = """per_seed_df = pd.read_csv(OUT_DIR / "t39_per_seed_metrics.csv")
summary_df = pd.read_csv(OUT_DIR / "t39_stability_summary.csv")
lock_doc = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

# Verify SHA-256 of all 20 checkpoints against stability_5seed_lock.json
verified = 0
for key, meta in lock_doc.items():
    ckpt = ROOT / meta["checkpoint_file"]
    assert ckpt.exists(), f"Missing checkpoint {meta['checkpoint_file']}"
    assert sha256_file(ckpt) == meta["checkpoint_sha256"], f"SHA mismatch on {key}"
    verified += 1
print(f"Verified SHA-256 for {verified}/{len(lock_doc)} 5-seed checkpoints!")

display(
    per_seed_df[
        ["candidate_id", "seed", "Macro-F1", "F1_That", "F1_Gia", "Balanced Acc", "PR-AUC", "FPR_to_oan", "ECE", "elapsed_sec"]
    ].round(5)
)
"""
    cells.append(nbf.v4.new_code_cell(c2))

    c3 = """cols_show = [
    "candidate_id", "feature_mode", "MacroF1_fmt", "F1_That_fmt", "F1_Gia_fmt",
    "PR_AUC_mean", "FPR_mean", "ens_MacroF1", "dMacroF1_vs_T14", "CI95_low", "CI95_high", "Sig_vs_T14", "rep_seed"
]
print("=== BANG ON DINH 5 SEED (2026-2030) TREN S1 VAL ===")
display(summary_df[cols_show].round(5))
"""
    cells.append(nbf.v4.new_code_cell(c3))

    c4 = """fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
order = ["pp6_inductive_attr_text_meta", "pp2b_lgbm_optuna_text_meta", "pp6_inductive_attr_text_only", "pp2b_lgbm_optuna_text_only"]
labels = [
    "PP #6 Attr-Attn\\n(text_meta)",
    "PP #2b LGBM\\n(text_meta)",
    "PP #6 Attr-Attn\\n(text_only)",
    "PP #2b LGBM\\n(text_only)",
]
sub_sum = summary_df.set_index("candidate_id").loc[order]
x = np.arange(len(order))

# Panel A: Per-seed Macro-F1 + Mean+-Std + 5-seed Ensemble
ax = axes[0]
for i, cid in enumerate(order):
    pts = per_seed_df.loc[per_seed_df["candidate_id"] == cid, "Macro-F1"].to_numpy()
    jitter = np.linspace(-0.10, 0.10, len(pts))
    ax.scatter(np.full_like(pts, i, dtype=float) + jitter, pts, alpha=0.8, s=42, color="#1f77b4", zorder=3)
ax.errorbar(
    x, sub_sum["MacroF1_mean"], yerr=sub_sum["MacroF1_std"], fmt="D", color="#d62728",
    capsize=6, markersize=7, linewidth=2, label="Mean +- Std (5 seeds)", zorder=4
)
ax.scatter(x, sub_sum["ens_MacroF1"], marker="*", s=160, color="#2ca02c", zorder=5, label="5-seed Ensemble Prob Mean")
ax.axhline(0.609003, linestyle="--", color="#555555", linewidth=1.2, label="Baseline T14 (text_meta: 0.6090)")
ax.axhline(0.569235, linestyle=":", color="#777777", linewidth=1.2, label="Baseline T14 (text_only: 0.5692)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Macro-F1 (S1 val)")
ax.set_title("A. Do on dinh Macro-F1 qua 5 seed (2026-2030)")
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="lower left", fontsize=8)

# Panel B: Per-class F1 (That & Gia) + FPR_to_oan (mean +- std)
ax2 = axes[1]
w = 0.25
ax2.bar(x - w, sub_sum["F1_Gia_mean"], yerr=sub_sum["F1_Gia_std"], width=w, capsize=4, label="F1_Gia", color="#4c78a8")
ax2.bar(x, sub_sum["F1_That_mean"], yerr=sub_sum["F1_That_std"], width=w, capsize=4, label="F1_That", color="#f58518")
ax2.bar(x + w, sub_sum["FPR_mean"], yerr=sub_sum["FPR_std"], width=w, capsize=4, label="FPR to oan", color="#e45756")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=9)
ax2.set_ylabel("Gia tri trung binh +- do lech chuan")
ax2.set_ylim(0.0, 0.92)
ax2.set_title("B. F1 tung lop & FPR to oan (5 seeds)")
ax2.grid(axis="y", alpha=0.25)
ax2.legend(loc="upper right", fontsize=8)

fig.tight_layout()
chart_path = OUT_DIR / "t39_5seed_stability.png"
fig.savefig(chart_path, dpi=150)
plt.close(fig)
display(Image(filename=str(chart_path)))
"""
    cells.append(nbf.v4.new_code_cell(c4))

    c5 = """best_row = summary_df.sort_values("MacroF1_mean", ascending=False).iloc[0]
print(
    f"Best 5-seed ML/DL on S1 val: {best_row['candidate_id']} | "
    f"Macro-F1 = {best_row['MacroF1_fmt']} | "
    f"Ensemble 5-seed Macro-F1 = {best_row['ens_MacroF1']:.5f} | "
    f"Rep seed = {int(best_row['rep_seed'])}"
)
"""
    cells.append(nbf.v4.new_code_cell(c5))

    nb["cells"] = cells
    nb_path = SOURCE_CODE / "notebooks" / "ID_39_t2_mldl_5seed.ipynb"
    nbf.write(nb, nb_path)
    return nb_path


def execute_and_clean_notebook(nb_path: Path) -> None:
    import jupyter_client

    nb = nbf.read(nb_path, as_version=4)
    km, kc = jupyter_client.manager.start_new_kernel(kernel_name="python3")
    pat = re.compile(r"file:///|(?<![a-zA-Z])[cd]:[/\\\\]|khánh[/\\\\]|VS CODE|\\\\Users\\\\", re.I)
    try:
        kc.execute(f"import os; os.chdir({str(nb_path.parent)!r})", store_history=False)
        while True:
            msg = kc.get_iopub_msg(timeout=30)
            if msg["msg_type"] == "status" and msg["content"].get("execution_state") == "idle":
                break

        exec_count = 0
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            exec_count += 1
            msg_id = kc.execute(cell["source"])
            outputs = []
            while True:
                msg = kc.get_iopub_msg(timeout=300)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                mtype = msg["msg_type"]
                content = msg["content"]
                if mtype == "status" and content.get("execution_state") == "idle":
                    break
                if mtype == "stream":
                    text = "".join(content.get("text", ""))
                    if content.get("name") == "stderr":
                        lines = [ln for ln in text.splitlines(keepends=True) if not pat.search(ln)]
                        text = "".join(lines)
                    if text:
                        if outputs and outputs[-1].output_type == "stream" and outputs[-1].name == content["name"]:
                            outputs[-1].text += text
                        else:
                            outputs.append(nbf.v4.new_output("stream", name=content["name"], text=text))
                elif mtype in ("display_data", "execute_result"):
                    outputs.append(
                        nbf.v4.new_output(
                            mtype,
                            data=content["data"],
                            metadata=content.get("metadata", {}),
                            **({"execution_count": exec_count} if mtype == "execute_result" else {}),
                        )
                    )
                elif mtype == "error":
                    outputs.append(
                        nbf.v4.new_output(
                            "error",
                            ename=content["ename"],
                            evalue=content["evalue"],
                            traceback=content["traceback"],
                        )
                    )
                    cell["outputs"] = outputs
                    cell["execution_count"] = exec_count
                    nbf.write(nb, nb_path)
                    raise RuntimeError(f"Cell {idx} failed: {content['ename']}: {content['evalue']}")
            cell["outputs"] = outputs
            cell["execution_count"] = exec_count
            nbf.write(nb, nb_path)
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)


if __name__ == "__main__":
    p = build_notebook()
    execute_and_clean_notebook(p)
    print(f"Executed and verified notebook: {p.relative_to(ROOT)}")
