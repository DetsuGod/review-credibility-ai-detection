"""Task 12 v1-deception (S1b, Li 2014) — từ điển dữ liệu, EDA 7 hình, bảng tiền xử lý.

Quy ước như ``eda_v1``: mọi hình chỉ dùng **train** (``load_split("train", processed_dir=.../v1_deception)``),
trừ hình 1 lấy số đếm 3 split từ ``split_summary.json`` (task 11). Không đọc test. Mọi số trong báo cáo
lấy từ dict ``stats`` do các hàm ``fig*`` trả về.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.columns import COLUMN_ROLES
from src.eda.eda import COLOR
from src.eda.eda_v1 import (CONTEXT, FIRST_PERSON, LABEL_NAME, SPATIAL, SUPERLATIVE_EXCLAIM, _dau_phay, _q, _rate,
                            _save, _words, log_odds_dirichlet, plt)

DOMAINS = ["hotel", "restaurant", "doctor"]
DOM_NAME = {"hotel": "Khách sạn", "restaurant": "Nhà hàng", "doctor": "Bác sĩ"}
LAB_COLOR = {"That": COLOR["Human_Authentic"], "Gia": COLOR["Human_Fake"]}
WRITER_NAME = {"customer": "Khách (Thật)", "turker": "Turker (Giả)", "employee": "Nhân viên (Giả)",
               "turker_or_employee": "Turker/nhân viên (Giả)"}


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        role, why = COLUMN_ROLES.get(c, ("?", "chưa có vai trò"))
        s = df[c]
        rows.append({"cot": c, "kieu": str(s.dtype), "so_thieu": int(s.isna().sum()),
                     "ty_le_thieu": round(float(s.isna().mean()), 4), "so_gia_tri_khac": int(s.nunique()),
                     "vi_du": str(s.dropna().iloc[0])[:60] if s.notna().any() else "",
                     "vai_tro_mo_hinh": role, "ly_do": why})
    return pd.DataFrame(rows)


def fig01_counts(split_summary: dict, out_dir: Path) -> dict:
    tang = split_summary["checks"]["tang"]
    keys = [f"{d}|{y}" for d in DOMAINS for y in ("That", "Gia")]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(keys)); w = .27
    for i, sp in enumerate(("train", "val", "test")):
        ax.bar(x + (i - 1) * w, [tang[sp].get(k, 0) for k in keys], w, label=sp)
    ax.set_xticks(x, [f"{DOM_NAME[k.split('|')[0]]}\n{LABEL_NAME[k.split('|')[1]]}" for k in keys], fontsize=8)
    ax.set_ylabel("Số review"); ax.legend()
    ax.set_title("Số review theo lĩnh vực × nhãn × tập (S1b)")
    return {"hinh": _save(fig, out_dir, "eda_d01_counts"), "tang": tang}


def fig02_length(tr: pd.DataFrame, out_dir: Path) -> dict:
    tr = tr.assign(so_tu=_words(tr.text))
    fig, ax = plt.subplots(figsize=(8, 4))
    groups, labels, colors, d = [], [], [], {}
    for dom in DOMAINS:
        for lab in ("That", "Gia"):
            v = tr.loc[(tr.domain == dom) & (tr.y_t2 == lab), "so_tu"]
            groups.append(v); labels.append(f"{DOM_NAME[dom]}\n{LABEL_NAME[lab]}"); colors.append(LAB_COLOR[lab])
            d[f"{dom}|{lab}"] = _q(v)
    b = ax.boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False)
    for p, c in zip(b["boxes"], colors):
        p.set_facecolor(c); p.set_alpha(.7)
    ax.set_ylabel("Số từ"); ax.set_title("Độ dài theo lĩnh vực × nhãn (S1b train)")
    p = {dom: float(mannwhitneyu(tr.loc[(tr.domain == dom) & (tr.y_t2 == "Gia"), "so_tu"],
                                 tr.loc[(tr.domain == dom) & (tr.y_t2 == "That"), "so_tu"]).pvalue) for dom in DOMAINS}
    return {"hinh": _save(fig, out_dir, "eda_d02_length"), "theo_o": d, "p_mannwhitney_gia_vs_that": p}


def _signals(text: pd.Series) -> dict[str, pd.Series]:
    f = {k: _rate(text, v) for k, v in {"Ngôi 1 số ít": FIRST_PERSON, "Từ không gian": SPATIAL,
                                         "Ngữ cảnh ngoài lề": CONTEXT, "Từ cảm thán/tột bậc": SUPERLATIVE_EXCLAIM}.items()}
    f["Chữ số"] = text.str.count(r"\d") / _words(text) * 100
    return f


def fig03_signals(tr: pd.DataFrame, out_dir: Path) -> dict:
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, dom in zip(axes, DOMAINS):
        s = tr[tr.domain == dom]
        f = _signals(s.text); x = np.arange(len(f)); w = .38
        for i, lab in enumerate(("That", "Gia")):
            ax.bar(x + (i - .5) * w, [float(v[s.y_t2 == lab].mean()) for v in f.values()], w,
                   color=LAB_COLOR[lab], label=LABEL_NAME[lab])
        ax.set_xticks(x, list(f), fontsize=7, rotation=20); ax.set_title(DOM_NAME[dom])
        out[dom] = {k: {"Gia": round(float(v[s.y_t2 == "Gia"].mean()), 3), "That": round(float(v[s.y_t2 == "That"].mean()), 3),
                        "p_mannwhitney": float(mannwhitneyu(v[s.y_t2 == "Gia"], v[s.y_t2 == "That"]).pvalue)}
                    for k, v in f.items()}
    axes[0].set_ylabel("Trên 100 từ"); axes[0].legend(fontsize=8); _dau_phay(axes[0].yaxis)
    fig.suptitle("Tín hiệu Ott 2011 theo lĩnh vực × nhãn (S1b train)")
    return {"hinh": _save(fig, out_dir, "eda_d03_signals"), "tin_hieu": out}


def fig04_logodds(tr: pd.DataFrame, out_dir: Path, top: int = 10) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    res = {}
    for ax, dom in zip(axes, DOMAINS):
        s = tr[tr.domain == dom]
        lo = log_odds_dirichlet(s.loc[s.y_t2 == "Gia", "text"], s.loc[s.y_t2 == "That", "text"], min_df=3)
        lo.to_csv(out_dir / f"eda_d04_log_odds_{dom}.csv", index=False, encoding="utf-8")
        g, t = lo.head(top), lo.tail(top)
        both = pd.concat([g, t]).sort_values("z")
        ax.barh(both.tu, both.z, color=[LAB_COLOR["Gia"] if z > 0 else LAB_COLOR["That"] for z in both.z])
        ax.axvline(0, c="k", lw=.6); ax.set_title(DOM_NAME[dom]); ax.tick_params(axis="y", labelsize=7)
        res[dom] = {"top_gia": list(g.tu), "top_that": list(t.tu[::-1])}
    fig.suptitle("Từ phân biệt Giả (phải) / Thật (trái), log-odds Dirichlet, theo lĩnh vực (S1b train)")
    return {"hinh": _save(fig, out_dir, "eda_d04_log_odds"), **res}


def fig05_writers(tr: pd.DataFrame, out_dir: Path) -> dict:
    h = tr[tr.domain == "hotel"]
    f = _signals(h.text); f["Số từ / 10"] = _words(h.text) / 10
    order = ["customer", "turker", "employee"]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(f)); w = .27
    cols = {"customer": COLOR["Human_Authentic"], "turker": COLOR["Human_Fake"], "employee": "#7b2cbf"}
    out = {}
    for i, wt in enumerate(order):
        m = h.writer_type == wt
        ax.bar(x + (i - 1) * w, [float(v[m].mean()) for v in f.values()], w, color=cols[wt], label=WRITER_NAME[wt])
        out[wt] = {"so_dong": int(m.sum()), **{k: round(float(v[m].mean()), 3) for k, v in f.items()}}
    ax.set_xticks(x, list(f), fontsize=8, rotation=12); ax.legend(fontsize=8); _dau_phay(ax.yaxis)
    ax.set_title("Khách sạn: khách, turker, nhân viên (S1b train)")
    return {"hinh": _save(fig, out_dir, "eda_d05_writers"), "theo_nguoi_viet": out}


def fig06_sentiment(tr: pd.DataFrame, out_dir: Path) -> dict:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    try:
        sia = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
    tr = tr.assign(c=tr.text.map(lambda t: sia.polarity_scores(t)["compound"]))
    fig, ax = plt.subplots(figsize=(9, 4))
    groups, labels, colors, d = [], [], [], {}
    for dom in DOMAINS:
        for pol in (["pos", "neg"] if dom == "hotel" else ["pos"]):
            for lab in ("That", "Gia"):
                v = tr.loc[(tr.domain == dom) & (tr.polarity == pol) & (tr.y_t2 == lab), "c"]
                groups.append(v); labels.append(f"{DOM_NAME[dom]} {pol}\n{LABEL_NAME[lab]}"); colors.append(LAB_COLOR[lab])
                d[f"{dom}|{pol}|{lab}"] = round(float(v.median()), 3)
    b = ax.boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False)
    for p, c in zip(b["boxes"], colors):
        p.set_facecolor(c); p.set_alpha(.7)
    ax.tick_params(axis="x", labelsize=7); ax.set_ylabel("VADER compound")
    ax.set_title("Cảm xúc theo lĩnh vực × cực tính × nhãn (S1b train)")
    return {"hinh": _save(fig, out_dir, "eda_d06_sentiment"), "median": d}


def fig07_similarity(tr: pd.DataFrame, out_dir: Path) -> dict:
    tr = tr.reset_index(drop=True)
    X = TfidfVectorizer(token_pattern=r"(?u)\b[a-z][a-z']+\b", stop_words="english", sublinear_tf=True).fit_transform(tr.text)
    S = (X @ X.T).toarray(); np.fill_diagonal(S, -1)
    gia = (tr.y_t2 == "Gia").to_numpy()
    same = np.where(gia[:, None] == gia[None, :], S, -1).max(axis=1)
    other = np.where(gia[:, None] != gia[None, :], S, -1).max(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4)); bins = np.linspace(0, 1, 41)
    ax.hist(same, bins=bins, alpha=.6, label="Gần nhất cùng lớp", color="#264653")
    ax.hist(other, bins=bins, alpha=.6, label="Gần nhất khác lớp", color="#f4a261")
    ax.set_xlabel("Cosine TF-IDF"); ax.legend(fontsize=8); ax.set_title("Độ giống gần nhất (S1b train)")
    dom = tr.domain.to_numpy()
    nn_dom = (dom[S.argmax(axis=1)] == dom).mean()
    return {"hinh": _save(fig, out_dir, "eda_d07_similarity"), "max_toan_bo": round(float(S.max()), 4),
            "so_cap_tren_0_9": int((np.triu(S, 1) >= .9).sum()),
            "ty_le_lang_gieng_cung_lop": round(float((same > other).mean()), 4),
            "ty_le_lang_gieng_cung_linh_vuc": round(float(nn_dom), 4)}


def preprocessing_table(s: dict) -> pd.DataFrame:
    L = s["fig02"]["theo_o"]
    rows = [
        ("Chỉ đưa `text` vào mô hình", "Mọi cột khác (domain, polarity, writer_type, entity, opspam_review_id…) cấm làm đặc trưng",
         "`model_input()` ở `src/data/columns.py`"),
        ("Đánh giá tách theo lĩnh vực", "Tỉ lệ Giả/Thật khác nhau theo lĩnh vực (bác sĩ 356/200); khách sạn chiếm phần lớn",
         "Báo cáo kết quả theo từng lĩnh vực, không chỉ tổng"),
        ("max_len theo khách sạn", f"Khách sạn p95 ~{L['hotel|Gia']['p95']:.0f}–{L['hotel|That']['p95']:.0f} từ; nhà hàng, bác sĩ ngắn hơn",
         "max_len 256–320 token đủ cho phần lớn"),
        ("Không chuẩn hoá văn bản mạnh", "Ngôi 1, chữ số, từ không gian là tín hiệu", "Giữ dấu câu, chữ số; chỉ gộp khoảng trắng"),
        ("Loại phần trùng OpSpam khi đánh giá chéo", "1.596 dòng trùng v1-opspam", "Lọc theo `opspam_review_id`"),
    ]
    return pd.DataFrame(rows, columns=["buoc", "can_cu_eda", "cach_lam"])


def build_report(s: dict) -> str:
    f2, f3, f5, f7 = s["fig02"], s["fig03"]["tin_hieu"], s["fig05"]["theo_nguoi_viet"], s["fig07"]
    lines = ["# Báo cáo EDA v1-deception (Li 2014), train", "",
             "Sinh tự động bởi `src/eda/eda_deception.py`. Chỉ dùng train (hình 1 dùng số đếm split).", "",
             "## Số liệu", ""]
    for dom in DOMAINS:
        g, t = f2["theo_o"][f"{dom}|Gia"], f2["theo_o"][f"{dom}|That"]
        lines.append(f"- {DOM_NAME[dom]}: median số từ Giả {g['median']:.0f}, Thật {t['median']:.0f} "
                     f"(p = {f2['p_mannwhitney_gia_vs_that'][dom]:.3g}).")
    lines += ["", "## Tín hiệu Ott 2011 theo lĩnh vực (trên 100 từ, Giả vs Thật)", ""]
    for dom in DOMAINS:
        parts = [f"{k} {v['Gia']:.2f} vs {v['That']:.2f}{'*' if v['p_mannwhitney'] < .05 else ''}" for k, v in f3[dom].items()]
        lines.append(f"- {DOM_NAME[dom]}: " + "; ".join(parts))
    lines += ["", "(* p < 0,05, Mann–Whitney)", "", "## Khách sạn theo người viết", ""]
    for wt, v in f5.items():
        lines.append(f"- {WRITER_NAME[wt]} ({v['so_dong']} dòng): ngôi 1 {v['Ngôi 1 số ít']:.2f}, không gian {v['Từ không gian']:.2f}, "
                     f"chữ số {v['Chữ số']:.2f}, số từ TB {v['Số từ / 10'] * 10:.0f}.")
    lines += ["", "## Từ phân biệt (log-odds)", ""]
    for dom in DOMAINS:
        lines.append(f"- {DOM_NAME[dom]}: Giả `{', '.join(s['fig04'][dom]['top_gia'][:6])}`; Thật `{', '.join(s['fig04'][dom]['top_that'][:6])}`.")
    lines += ["", "## Độ giống", "",
              f"- Cosine TF-IDF lớn nhất trong train {f7['max_toan_bo']}, {f7['so_cap_tren_0_9']} cặp ≥ 0,9.",
              f"- Láng giềng gần nhất cùng lĩnh vực {f7['ty_le_lang_gieng_cung_linh_vuc']:.1%}: lĩnh vực tách bạch về từ vựng.",
              f"- Láng giềng gần nhất cùng lớp {f7['ty_le_lang_gieng_cung_lop']:.1%}.", "",
              "## Hình", ""] + [f"- `{s[k]['hinh']}`" for k in ("fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "fig07")]
    return "\n".join(lines) + "\n"


def run_eda_deception(train: pd.DataFrame, split_summary: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dictionary(train).to_csv(out_dir / "tu_dien_du_lieu.csv", index=False, encoding="utf-8")
    s = {"fig01": fig01_counts(split_summary, out_dir), "fig02": fig02_length(train, out_dir),
         "fig03": fig03_signals(train, out_dir), "fig04": fig04_logodds(train, out_dir),
         "fig05": fig05_writers(train, out_dir), "fig06": fig06_sentiment(train, out_dir),
         "fig07": fig07_similarity(train, out_dir)}
    preprocessing_table(s).to_csv(out_dir / "tien_xu_ly.csv", index=False, encoding="utf-8")
    (out_dir / "BAO_CAO_EDA.md").write_text(build_report(s), encoding="utf-8")
    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2, default=float)
    return s
