"""Task 21 — Bước 4: đo lường, cải thiện CLDL và AccTEMPO trên v1-opspam và v1-deception (plan mục 7).

Chạy từ thư mục gốc DoAnFinal (sau task 10, 11 và sau khi task 13, 14 đã sinh file OOF):

    $env:PYTHONPATH = "03_SourceCode"
    python 03_SourceCode/scripts/03_cldl.py                          # v1-opspam -> 06_Results/b4_cldl/v1_opspam/
    python 03_SourceCode/scripts/03_cldl.py --data-version deception # v1-deception -> 06_Results/b4_cldl/v1_deception/

Chỉ đọc train/val (qua ``load_split`` có kiểm hash), không mở test. Accuracy dùng xác suất OOF do
script task 13 (``02_baseline_t1_v1.py``) và task 14 (``src.eval.baseline_t2.run_task14_v1``) ghi ra
``06_Results/b6_mo_hinh/id13_outputs``, ``id14_outputs``; file parquet không commit nên chạy hai script đó trước.
Bản v0 (S1 Hollenbeck) ở tag ``v0-s1-hollenbeck`` và ``06_Results/b4_cldl/_v0_s1_hollenbeck/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, seed  # noqa: E402
from src.data.build_deception import match_opspam, normalize_deception  # noqa: E402
from src.data.build_v1 import normalize_opspam, normalize_s2_v1, verify_hashes  # noqa: E402
from src.data.raw import LI2014_FILE, OPSPAM_DIR, load_li2014, load_opspam, load_raw, sha256_file  # noqa: E402
from src.data.split import load_split  # noqa: E402
from src.paths import INTERIM_DATA, PROCESSED_DATA, RAW_DATA, RESULTS  # noqa: E402
from src.quality import acctempo as at  # noqa: E402
from src.quality.dq import (DIMENSIONS, add_labels, completeness, duplicate_flags, harmonize_category,  # noqa: E402
                            impute_column, label_issues, missing_matrix, normalize_text, rules_table,
                            score_quality, simulated_batches, summarize)

SEED = seed()
B6 = RESULTS / "b6_mo_hinh"
BENCH = {
    "opspam": dict(
        data_version="v1-opspam", proc=PROCESSED_DATA / "v1_opspam", out=RESULTS / "b4_cldl" / "v1_opspam",
        t10=INTERIM_DATA / "dataset_t10_opspam.parquet", eda=RESULTS / "b3_eda" / "v1_opspam",
        oof_t1=B6 / "id13_outputs" / "oof_tier1_baseline_v1_opspam_s2.parquet",
        oof_t2=B6 / "id14_outputs" / "oof_v1_opspam_tfidf_text.parquet",
        f1_log={"T1": 0.925224, "T2": 0.872698}, meta_cols=["polarity", "writer_type"]),
    "deception": dict(
        data_version="v1-deception", proc=PROCESSED_DATA / "v1_deception", out=RESULTS / "b4_cldl" / "v1_deception",
        t10=INTERIM_DATA / "dataset_t10_deception.parquet", eda=RESULTS / "b3_eda" / "v1_deception",
        oof_t1=None, oof_t2=B6 / "id14_outputs" / "oof_v1_deception_tfidf_text.parquet",
        f1_log={"T2": 0.776491}, meta_cols=["polarity", "writer_type", "domain"]),
}
PHASES = {"P1": 0.25, "P2": 0.50, "P3": 0.75, "P4": 1.00}
t_start = time.time()


def log(msg):
    print(f"[{time.time() - t_start:6.0f}s] {msg}", flush=True)


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lop(df: pd.DataFrame, bench: str) -> pd.Series:
    """Nhóm hiển thị: OpSpam S1-That/S1-Gia/S2-AI/S2-Nguoi; Deception <lĩnh vực>-That/Gia."""
    if bench == "deception":
        return df["domain"].astype(str) + "-" + df["y_t2"].astype(str)
    name = {"truthful": "That", "deceptive": "Gia", "CG": "AI", "OR": "Nguoi"}
    return df["source"].astype(str) + "-" + df["label_raw"].map(name).astype(str)


def nguon(df: pd.DataFrame, bench: str) -> pd.Series:
    return (df["domain"] if bench == "deception" else df["source"]).astype(str)


# =========================================================================== 1. phiên bản V0, V1, V2
def build_versions(bench: str, cfg: dict, data_cfg: dict) -> dict[str, pd.DataFrame]:
    if bench == "opspam":
        verify_hashes(data_cfg["v1_opspam"]["raw_sha256"])
        v0 = pd.concat([normalize_opspam(load_opspam(RAW_DATA / OPSPAM_DIR)), normalize_s2_v1(load_raw("S2"))],
                       ignore_index=True)
    else:
        h = sha256_file(RAW_DATA / LI2014_FILE)
        if h != data_cfg["v1_deception"]["raw_sha256"]:
            raise ValueError(f"SHA-256 Deception lệch: {h}")
        v0 = normalize_deception(match_opspam(load_li2014(), load_opspam(RAW_DATA / OPSPAM_DIR)))
        v0 = v0.drop(columns="rating")          # lược đồ v1-deception không có rating (DECEPTION_COLUMNS)
    v0["data_version"] = cfg["data_version"]
    v0 = add_labels(v0)
    v1 = v0.copy()
    v1["text"] = v1["text"].map(normalize_text)
    if "category_raw" in v1:
        v1["category_raw"] = harmonize_category(v1["category_raw"])
    ids = set(pd.read_parquet(cfg["t10"], columns=["review_id"])["review_id"])
    v2 = v1[v1["review_id"].isin(ids)].reset_index(drop=True)
    if len(v2) != len(ids):
        raise ValueError(f"V2 thiếu dòng so với task 10: {len(v2)} != {len(ids)}")
    return {"V0": v0, "V1": v1, "V2": v2}


# =========================================================================== 2. confident learning trên OOF task 13/14
def load_oof(path: Path, ids_expected: set, pos: str, f1_expected: float, tag: str) -> tuple[pd.DataFrame, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu {path}. Chạy script task 13/14 trước (xem docstring).")
    d = pd.read_parquet(path)
    if set(d["review_id"]) != ids_expected:
        raise ValueError(f"OOF {tag}: review_id không khớp train ({len(d)} dòng)")
    f1 = f1_score(d["y_true"], d["y_pred"], average="macro")
    if abs(f1 - f1_expected) > 1e-5:
        raise ValueError(f"OOF {tag}: macro-F1 {f1:.6f} lệch nhật ký {f1_expected}")
    d = d.assign(y=(d["y_true"] == pos).astype(int))
    return d, {"file": path.relative_to(RESULTS.parent).as_posix(), "file_sha256": file_sha(path),
               "n": int(len(d)), "macro_f1_oof": round(float(f1), 6)}


def cleanlab_block(bench: str, cfg: dict, train: pd.DataFrame, out: Path) -> tuple[set, dict]:
    parts, acc_rows, meta = [], [], {}
    s1_ids = set(train.loc[train["source"] == "S1", "review_id"])
    specs = [("T2", cfg["oof_t2"], s1_ids, "Gia", ("That", "Gia"))]
    if cfg["oof_t1"] is not None:
        specs.insert(0, ("T1", cfg["oof_t1"], set(train.loc[train["source"] == "S2", "review_id"]), "AI",
                         ("Nguoi", "AI")))
    for tang, path, ids, pos, names in specs:
        d, m = load_oof(path, ids, pos, cfg["f1_log"][tang], tang)
        iss = label_issues(d["y"].to_numpy(), d["p"].to_numpy())
        meta[tang] = {**m, "n_nghi_sai": int(iss.sum())}
        txt = train.set_index("review_id").loc[d["review_id"], "text"].str.slice(0, 300).to_numpy()
        parts.append(pd.DataFrame({"tang": tang, "review_id": d["review_id"].to_numpy()[iss],
                                   "nhan": d["y_true"].to_numpy()[iss], f"p_{pos}": d["p"].to_numpy()[iss],
                                   "text": txt[iss]}))
        y = d["y"].to_numpy()
        for k, nm in enumerate(names):
            acc_rows.append({"tang": tang, "nhan": nm, "n": int((y == k).sum()),
                             "n_nghi_sai": int(iss[y == k].sum())})
        if bench == "deception":
            dom = train.set_index("review_id").loc[d["review_id"], "domain"].to_numpy()
            for dm in sorted(set(dom)):
                for k, nm in enumerate(names):
                    m_ = (dom == dm) & (y == k)
                    acc_rows.append({"tang": tang, "nhan": f"{dm}-{nm}", "n": int(m_.sum()),
                                     "n_nghi_sai": int(iss[m_].sum())})
        log(f"cleanlab {tang}: nghi sai {iss.sum():,}/{len(y):,}")
    ex = pd.concat(parts, ignore_index=True)
    ex.to_csv(out / "nghi_sai_nhan_cleanlab.csv", index=False, encoding="utf-8-sig")
    acc = pd.DataFrame(acc_rows)
    acc["Accuracy"] = 1 - acc["n_nghi_sai"] / acc["n"]
    acc.to_csv(out / "accuracy_cleanlab_theo_nhan.csv", index=False, encoding="utf-8-sig")
    return set(ex["review_id"]), meta


# =========================================================================== 4. điền khuyết polarity S2 (chỉ OpSpam)
def probe_auc(X: np.ndarray, y: np.ndarray) -> float:
    if X.shape[1] == 0 or np.all(X.std(axis=0) == 0):
        return 0.5
    p = cross_val_predict(LogisticRegression(max_iter=1000), X, y, method="predict_proba",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    return float(roc_auc_score(y, p))


def onehot(s: pd.Series) -> np.ndarray:
    return pd.get_dummies(s.astype("object").fillna("(thieu)")).to_numpy(float)


def impute_compare(v2: pd.DataFrame, train_ids: set, out: Path) -> pd.DataFrame:
    tr = v2[v2["review_id"].isin(train_ids)].reset_index(drop=True)
    y_src, y_ai = (tr["source"] == "S2").to_numpy(int), (tr["y_t1"] == "AI").to_numpy(int)
    donor = tr.loc[tr["source"] == "S1", "polarity"]
    rows = []
    for m in [None, "mode", "hang_so", "phan_phoi_nguon_co", "tu_rating"]:
        d = tr.copy()
        if m is not None:
            d["polarity"] = impute_column(d, "polarity", m, seed=SEED, donor=donor)
        X = onehot(d["polarity"])
        a_src, a_ai = probe_auc(X, y_src), probe_auc(X, y_ai)
        rows.append({"cach": m or "không điền (thô)", "Completeness": float(completeness(d).mean()),
                     "auc_probe_nguon": a_src, "s_leak_nguon": 1 - a_src,
                     "auc_probe_y_t1": a_ai, "s_leak_y_t1": 1 - a_ai,
                     "ty_le_pos_S2": float((d.loc[d["source"] == "S2", "polarity"] == "pos").mean())})
    rows.append({"cach": "chặn ở đầu vào mô hình (columns.py: polarity vai trò phan_tich)",
                 "Completeness": np.nan, "auc_probe_nguon": 0.5, "s_leak_nguon": 0.5,
                 "auc_probe_y_t1": 0.5, "s_leak_y_t1": 0.5, "ty_le_pos_S2": np.nan})
    imp = pd.DataFrame(rows)
    imp.to_csv(out / "dien_khuyet_so_sanh.csv", index=False, encoding="utf-8-sig")
    return imp


# =========================================================================== 5. AccTEMPO (Tầng 2, pha = tiền tố văn bản)
def prefix(texts: pd.Series, frac: float) -> pd.Series:
    def cut(t):
        w = str(t).split()
        return " ".join(w[:max(1, int(np.ceil(len(w) * frac)))])
    return texts.map(cut)


def nbsvm_ratio(X, y, alpha=1.0):
    Xb = (X > 0).astype(float)
    p = alpha + Xb[y == 1].sum(0)
    q = alpha + Xb[y == 0].sum(0)
    return np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()


def fit_predict(name, Xtr, ytr, Xev):
    if name == "LR":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr, ytr).predict_proba(Xev)
    if name == "NB-SVM":
        r = sp.diags(nbsvm_ratio(Xtr, ytr))
        return LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(Xtr @ r, ytr).predict_proba(Xev @ r)
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, colsample_bytree=0.3,
                           random_state=SEED, verbose=-1, n_jobs=1)
    return m.fit(Xtr.astype(np.float32), ytr).predict_proba(Xev.astype(np.float32))


def acctempo_block(bench: str, cfg: dict, vers: dict, train: pd.DataFrame, val: pd.DataFrame, out: Path):
    dup = pd.read_csv(cfg["eda"] / "log_duplicates.csv", usecols=["kept_id", "review_id"])
    conf = pd.read_csv(cfg["eda"] / "log_conflict.csv")
    conf_ids = set(conf["review_id"]) if "review_id" in conf else set()
    s1 = (lambda d: d[d["source"] == "S1"])
    tr_ids, va_ids = set(s1(train)["review_id"]), list(s1(val)["review_id"])
    extra_tr = set(dup.loc[dup["kept_id"].isin(tr_ids), "review_id"]) | conf_ids
    rows = []
    for v in ["V0", "V1", "V2"]:
        D = s1(vers[v]).set_index("review_id")
        keep = [i for i in D.index if i in tr_ids or (v != "V2" and i in extra_tr)]
        tr_v, ev_v = D.loc[keep], D.loc[va_ids]
        ytr, yev = (tr_v["y_t2"] == "Gia").to_numpy(int), (ev_v["y_t2"] == "Gia").to_numpy(int)
        prior = np.bincount(ytr, minlength=2) / len(ytr)
        if v == "V2":     # qua cổng model_input(): mô hình chỉ thấy text
            Mtr, Mev = np.zeros((len(tr_v), 0)), np.zeros((len(ev_v), 0))
            leak, eff = 0.5, 1.0
        else:             # một mô hình nhận mọi cột của bảng (chưa có cổng chặn cột)
            both = pd.concat([tr_v[cfg["meta_cols"]], ev_v[cfg["meta_cols"]]])
            M = pd.get_dummies(both.astype("object").fillna("(thieu)")).to_numpy(float)
            Mtr, Mev = M[:len(tr_v)], M[len(tr_v):]
            leak = at.s_leak(Mtr, ytr, Mev, yev)
            eff = float(completeness(ev_v.reset_index()).mean())
        for ph, frac in PHASES.items():
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            Ttr, Tev = vec.fit_transform(prefix(tr_v["text"], frac)), vec.transform(prefix(ev_v["text"], frac))
            Xtr = sp.hstack([Ttr, sp.csr_matrix(Mtr)]).tocsr()
            Xev = sp.hstack([Tev, sp.csr_matrix(Mev)]).tocsr()
            for mname in ["LR", "NB-SVM", "LightGBM"]:
                P = fit_predict(mname, Xtr, ytr, Xev)
                rows.append({"version": v, "phase": ph, "model": mname, "n_train": len(tr_v), "n_val": len(ev_v),
                             **at.config_row(yev, P, prior, eff, leak)})
        log(f"AccTEMPO {v}: s_leak={leak:.3f} s_eff={eff:.3f} M3 TB={np.mean([r['M3'] for r in rows if r['version'] == v]):.4f}")
    tempo = pd.DataFrame(rows)
    tempo.to_csv(out / "acctempo_cau_hinh.csv", index=False, encoding="utf-8-sig")
    M2, M1 = at.levels(tempo)
    M2.assign(M1=M1).to_csv(out / "acctempo_M2_M1.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    mk = {"LR": "o", "NB-SVM": "s", "LightGBM": "^"}
    col = {"V0": "tab:red", "V1": "tab:orange", "V2": "tab:blue"}
    for _, r in tempo.iterrows():
        ax.scatter(r["S_san"], r["S_perf"], marker=mk[r["model"]], color=col[r["version"]],
                   alpha=0.35 + 0.65 * int(r["phase"][1]) / 4, s=40)
    ax.axvline(0.75, color="grey", ls="--")
    ax.axhline(0.70, color="grey", ls="--")
    for txt, xy in [("Q1", (0.97, 0.98)), ("Q2", (0.03, 0.98)), ("Q3", (0.03, 0.03)), ("Q4", (0.97, 0.03))]:
        ax.text(*xy, txt, transform=ax.transAxes, ha="right" if xy[0] > .5 else "left",
                va="top" if xy[1] > .5 else "bottom", color="grey")
    for v, c in col.items():
        ax.scatter([], [], color=c, label=v)
    for m, s in mk.items():
        ax.scatter([], [], marker=s, color="k", label=m)
    ax.set_xlim(-0.02, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("S_san+ (sức khoẻ)")
    ax.set_ylabel("S_perf (hiệu năng)")
    ax.set_title("Mặt phẳng chẩn đoán (ngưỡng 0,75; 0,70) — đậm dần theo pha")
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.08))
    ax = axes[1]
    for v in M2.index:
        ax.plot(M2.columns, M2.loc[v], marker="o", color=col[v], label=f"{v} (M1={M1[v]:.3f})")
    ax.set_xlabel("Pha = tiền tố văn bản 25/50/75/100%")
    ax.set_ylabel("M2 (trung bình 3 mô hình)")
    ax.set_title(f"AccTEMPO Tầng 2 ({cfg['data_version']}) theo pha")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "acctempo_mat_phang_chan_doan.png", dpi=130)
    plt.close(fig)
    return tempo, M2, M1


# =========================================================================== chạy
STEP_LABELS_VI = ["V0 (Bản thô)", "+ (1) Chuẩn hóa văn bản và danh mục", "+ (2) Khử trùng chính xác và nhóm mâu thuẫn nhãn",
                  "+ (3) Khử gần trùng", "+ (4) Điền khuyết cực tính từ số sao"]
DIM_VI = {"Completeness": "Tính đầy đủ", "Uniqueness": "Tính duy nhất", "Timeliness": "Tính kịp thời",
          "Validity": "Tính hợp lệ", "Accuracy": "Tính chính xác", "Consistency": "Tính nhất quán"}


def _dau_phay(ax) -> None:
    """Trục tung dùng dấu phẩy thập phân."""
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))


def plot_batches(batches: pd.DataFrame, path: Path) -> None:
    """Hình điểm 6 khía cạnh theo 10 lô giả lập, V0 và V2 (nhãn tiếng Việt, không tựa đề trong hình)."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, dim in zip(axes.ravel(), DIMENSIONS):
        for v, st, lab in [("V0", "--", "V0 (Bản thô)"), ("V2", "-", "V2 (Bản đã làm sạch)")]:
            t = batches[batches["phien_ban"] == v]
            ax.plot(t.index, t[dim], st, marker="o", ms=3, label=lab)
        ax.set_title(DIM_VI[dim], fontsize=12)
        ax.set_ylim(-0.02, 1.02)
        _dau_phay(ax)
        ax.grid(alpha=.3)
    axes[0, 0].legend(fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("Lô giả lập (10 phần theo thứ tự review_id)", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("Điểm", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_before_after(before_after: pd.DataFrame, path: Path) -> None:
    """Hình điểm 6 khía cạnh sau từng bước cải thiện (nhãn tiếng Việt, không tựa đề trong hình)."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.8 / len(before_after)
    for i, (_, row) in enumerate(before_after[DIMENSIONS].iterrows()):
        ax.bar(np.arange(6) + i * w, row.values, w, label=STEP_LABELS_VI[i])
    ax.set_xticks(np.arange(6) + 0.4 - w / 2, [DIM_VI[c] for c in DIMENSIONS], fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Điểm (trung bình trên các dòng áp dụng)", fontsize=11)
    _dau_phay(ax)
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(bench: str) -> dict:
    cfg = BENCH[bench]
    out = cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    data_cfg = load_config("data")
    rules_table().to_csv(out / "QUALITY_RULES.csv", index=False, encoding="utf-8-sig")

    vers = build_versions(bench, cfg, data_cfg)
    log(f"{cfg['data_version']}: " + ", ".join(f"{v}={len(d):,}" for v, d in vers.items()))
    train = load_split("train", processed_dir=cfg["proc"])
    val = load_split("val", processed_dir=cfg["proc"])
    log(f"train={len(train):,} val={len(val):,} (test không mở)")

    issue_ids, cl_meta = cleanlab_block(bench, cfg, train, out)

    # ----- 6 khía cạnh theo phiên bản, nguồn, nhãn, lô
    flags, scores = {}, {}
    for v, d in vers.items():
        flags[v] = duplicate_flags(d)
        scores[v] = score_quality(d, issue_ids=issue_ids, flags=flags[v]).assign(
            lop=lop(d, bench).to_numpy(), nguon=nguon(d, bench).to_numpy())
        log(f"{v}: {summarize(scores[v]).round(4).to_dict()}")
    by_ver = pd.DataFrame({v: summarize(s) for v, s in scores.items()}).T
    by_ver.index.name = "phien_ban"
    by_ver.insert(0, "so_dong", [len(vers[v]) for v in by_ver.index])
    by_ver.to_csv(out / "diem_6_khia_canh_theo_phien_ban.csv", encoding="utf-8-sig")
    by_src = pd.concat({v: summarize(s, by="nguon") for v, s in scores.items()}, names=["phien_ban"])
    by_src.to_csv(out / "diem_6_khia_canh_theo_nguon.csv", encoding="utf-8-sig")
    by_lbl = pd.concat({v: summarize(s, by="lop") for v, s in scores.items()}, names=["phien_ban"])
    by_lbl.to_csv(out / "diem_6_khia_canh_theo_nhan.csv", encoding="utf-8-sig")
    miss = missing_matrix(vers["V2"]).groupby(lop(vers["V2"], bench)).mean()
    miss.to_csv(out / "ty_le_thieu_theo_nhan.csv", encoding="utf-8-sig")
    rule_rate = []
    from src.quality.dq import consistency_checks, validity_checks
    for v, d in vers.items():
        chk = pd.concat([validity_checks(d), consistency_checks(d, flags[v])], axis=1)
        for c in chk.columns:
            a = chk[c].dropna()
            rule_rate.append({"phien_ban": v, "quy_tac": c, "n_ap_dung": int(len(a)),
                              "n_vi_pham": int((a == 0).sum()), "ty_le_dat": float(a.mean()) if len(a) else np.nan})
        for c in flags[v].columns:
            rule_rate.append({"phien_ban": v, "quy_tac": f"cờ trùng: {c}", "n_ap_dung": len(d),
                              "n_vi_pham": int(flags[v][c].sum()), "ty_le_dat": float(1 - flags[v][c].mean())})
    rule_rate = pd.DataFrame(rule_rate)
    rule_rate.to_csv(out / "ty_le_dat_theo_quy_tac.csv", index=False, encoding="utf-8-sig")

    batch_rows = []
    for v in ["V0", "V2"]:
        t = summarize(scores[v], by=simulated_batches(vers[v]))
        t.insert(0, "phien_ban", v)
        batch_rows.append(t)
    batches = pd.concat(batch_rows)
    batches.to_csv(out / "diem_theo_lo_gia_lap.csv", encoding="utf-8-sig")
    plot_batches(batches, out / "cldl_theo_lo_gia_lap.png")

    # ----- 4 cải thiện, đo trước/sau bằng cùng bộ hàm
    steps = {"V0 (thô)": (vers["V0"], scores["V0"])}
    d = vers["V0"].copy()
    d["text"] = d["text"].map(normalize_text)
    if "category_raw" in d:
        d["category_raw"] = harmonize_category(d["category_raw"])
    f = duplicate_flags(d)
    steps["+ (1) chuẩn hoá văn bản, danh mục"] = (d, score_quality(d, issue_ids, flags=f))
    d = d[~(f["trung_chinh_xac"] | f["mau_thuan"])].reset_index(drop=True)
    f = duplicate_flags(d)
    steps["+ (2) khử trùng chính xác (+ bỏ nhóm mâu thuẫn)"] = (d, score_quality(d, issue_ids, flags=f))
    d = d[~f.any(axis=1)].reset_index(drop=True)
    f = duplicate_flags(d)
    steps["+ (3) khử gần trùng"] = (d, score_quality(d, issue_ids, flags=f))
    imp = None
    if bench == "opspam":
        d = d.copy()
        d["polarity"] = impute_column(d, "polarity", "tu_rating", seed=SEED)
        steps["+ (4) điền khuyết polarity S2 từ rating"] = (d, score_quality(d, issue_ids, flags=f))
        imp = impute_compare(vers["V2"], set(train["review_id"]), out)
        log("điền khuyết:\n" + imp.round(4).to_string())
    before_after = pd.DataFrame({k: summarize(s) for k, (_, s) in steps.items()}).T
    before_after.insert(0, "so_dong", [len(x) for x, _ in steps.values()])
    before_after.index.name = "buoc"
    before_after.to_csv(out / "truoc_sau_cai_thien.csv", encoding="utf-8-sig")
    log("trước/sau:\n" + before_after.round(4).to_string())
    plot_before_after(before_after, out / "truoc_sau_cai_thien.png")

    tempo, M2, M1 = acctempo_block(bench, cfg, vers, train, val, out)

    hashes = json.loads((cfg["proc"] / "HASHES.json").read_text(encoding="utf-8"))["splits"]
    summary = {
        "task": 21, "nguoi_tao": "Lên", "data_version": cfg["data_version"],
        "train_sha256": hashes["train"]["file_sha256"], "val_sha256": hashes["val"]["file_sha256"],
        "so_dong": {v: len(x) for v, x in vers.items()},
        "oof_baseline": cl_meta,
        "diem_theo_phien_ban": by_ver.round(4).to_dict(orient="index"),
        "truoc_sau": before_after.round(4).to_dict(orient="index"),
        "dien_khuyet": imp.round(4).to_dict(orient="records") if imp is not None else None,
        "acctempo_tang": "T2 (That/Gia, dòng S1)",
        "acctempo_M1": M1.round(4).to_dict(),
        "acctempo_s_leak": tempo.groupby("version")["s_leak"].first().round(4).to_dict(),
        "acctempo_s_eff": tempo.groupby("version")["s_eff"].first().round(4).to_dict(),
        "acctempo_macro_f1_P4": tempo[tempo["phase"] == "P4"].groupby(["version", "model"])["MacroF1"]
        .first().round(4).unstack().to_dict(orient="index"),
        "seed": SEED, "thoi_gian_giay": round(time.time() - t_start),
    }
    (out / "cldl_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"xong {cfg['data_version']} -> {out}")
    return summary


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-version", choices=["opspam", "deception"], default="opspam")
    return run(ap.parse_args(argv).data_version)


if __name__ == "__main__":
    main()
