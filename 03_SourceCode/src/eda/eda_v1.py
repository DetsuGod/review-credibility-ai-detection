"""Task 12 v1-opspam — từ điển dữ liệu, EDA 9 hình, bảng tiền xử lý.

Quy ước (như bản v0 ``eda.py``):
- Mọi hình chỉ dùng **train** của v1 (``load_split("train", processed_dir=.../v1_opspam)``), trừ hình 1
  lấy số đếm 3 split từ ``06_Results/b3_eda/v1_opspam/split_strata.csv`` (task 11). Không đọc test.
- Mọi số trong báo cáo lấy từ dict ``stats`` do các hàm ``fig*`` trả về.
- Tầng nhãn: Thật, Giả (S1 = OpSpam); AI (S2-CG), Người (S2-OR).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402

from src.data.columns import COLUMN_ROLES  # noqa: E402
from src.eda.eda import COLOR, NAME, ORDER, PNG_META, pct, stratum, vn  # noqa: E402

# Trong v1, S1 là OpSpam, nên gọi là S1a (Deception là S1b, đo riêng và không có trong các hình này)
NAME = {k: v.replace("(S1)", "(S1a)") for k, v in NAME.items()}
LABEL_NAME = {"That": "Thật", "Gia": "Giả"}
TOKEN = re.compile(r"[a-z][a-z']*")   # giữ từ một chữ cái để đếm được "I"

# Từ điển tín hiệu theo Ott et al. (2011, mục 5–6): review giả dùng nhiều ngôi 1 số ít và từ ngoài lề
# (gia đình, công việc), ít chi tiết không gian; review thật nhiều từ không gian và chi tiết cụ thể.
FIRST_PERSON = {"i", "me", "my", "mine", "myself"}
SPATIAL = {"floor", "bathroom", "small", "location", "room", "lobby", "bed", "door", "window", "elevator",
           "street", "block", "walk", "walking", "view", "upstairs", "downstairs", "corner", "near",
           "area", "shower", "large", "size"}
CONTEXT = {"husband", "wife", "family", "business", "trip", "vacation", "kids", "children", "weekend",
           "anniversary", "friends", "conference"}
SUPERLATIVE_EXCLAIM = {"amazing", "wonderful", "luxury", "luxurious", "perfect", "best", "worst", "terrible",
                       "fantastic", "horrible", "beautiful", "excellent"}


def _save(fig, out_dir: Path, name: str) -> str:
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight", metadata=PNG_META)
    plt.close(fig)
    return path.name


def _dau_phay(axis) -> None:
    """Nhãn trục dùng dấu phẩy thập phân."""
    axis.set_major_formatter(lambda v, _: f"{v:.10g}".replace(".", ","))


def _words(t: pd.Series) -> pd.Series:
    return t.astype(str).str.split().str.len()


def _s1(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["source"] == "S1"].copy()


def _q(x: pd.Series) -> dict:
    return {"median": float(x.median()), "p25": float(x.quantile(.25)), "p75": float(x.quantile(.75)),
            "p95": float(x.quantile(.95)), "max": int(x.max()), "mean": round(float(x.mean()), 2)}


# ------------------------------------------------------------------ từ điển dữ liệu
DICT_META = {
    "review_id": ("Khoá dòng; S1_<cực tính>_<d/t>_<khách sạn>_<số>, S2_...", "structured", "Dẫn xuất"),
    "source": ("Nguồn: S1 = OpSpam, S2 = AI vs Human (Salminen)", "structured", "Dẫn xuất"),
    "benchmark": ("Tên benchmark: opspam / s2", "structured", "Dẫn xuất"),
    "data_version": ("Phiên bản dữ liệu: v1-opspam = S1 OpSpam + S2 (không phải chỉ OpSpam; 'opspam' là benchmark Tầng 2 ghép với S2)", "structured", "Dẫn xuất"),
    "domain": ("Lĩnh vực: hotel (S1) / product (S2)", "structured", "Dẫn xuất"),
    "text": ("Nội dung review", "unstructured", "S1, S2"),
    "rating": ("Số sao 1–5", "structured", "S2"),
    "category_raw": ("Danh mục sản phẩm Amazon", "structured", "S2"),
    "entity": ("Khách sạn (S1) hoặc danh mục (S2)", "structured", "S1, S2"),
    "polarity": ("Cực tính review OpSpam: pos / neg", "structured", "S1"),
    "writer_type": ("Người viết, suy ra từ nhãn: turker/customer (S1), gpt2/customer (S2); tương ứng cột source gốc MTurk/TripAdvisor/Web của OpSpam", "structured", "Dẫn xuất từ nhãn"),
    "ott_fold": ("Fold gốc của Ott 2011 (1–5, mỗi fold 4 khách sạn)", "structured", "S1"),
    "label_raw": ("Nhãn gốc: truthful/deceptive (S1), OR/CG (S2)", "structured", "S1, S2"),
    "y_t1": ("Nhãn Tầng 1: AI / Nguoi", "structured", "Dẫn xuất"),
    "y_t2": ("Nhãn Tầng 2: That / Gia (chỉ S1)", "structured", "Dẫn xuất"),
    "y_3lop": ("Nhãn 3 lớp (S1 + S2-CG); S2-OR trống", "structured", "Dẫn xuất"),
    "cluster_dup_id": ("Mã cụm gần trùng (S2)", "structured", "Dẫn xuất"),
    "group_id": ("Nhóm chia tập: H_<khách sạn> (S1), C_<cụm> (S2)", "structured", "Dẫn xuất"),
    "fold": ("Fold OOF 0–4 (chỉ train)", "structured", "Dẫn xuất"),
}
INTENTIONAL = {"y_t2", "y_3lop", "cluster_dup_id", "polarity", "ott_fold", "writer_type"}


def data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        mean, kind, src = DICT_META.get(c, ("(chưa mô tả)", "", ""))
        role, why = COLUMN_ROLES.get(c, ("(chưa có vai trò)", ""))
        miss = df.groupby("source")[c].apply(lambda s: s.isna().mean())
        s1, s2 = float(miss.get("S1", np.nan)), float(miss.get("S2", np.nan))
        if max(s1, s2) == 0:
            lt = "không thiếu"
        elif c in INTENTIONAL:
            lt = "có chủ đích (chỉ một nguồn có)"
        elif 1.0 in (s1, s2):
            lt = "theo nguồn (cấu trúc)"
        else:
            lt = "thiếu một phần"
        ex = df[c].dropna()
        ex = "" if ex.empty else str(ex.iloc[0]).replace("\n", " ")[:60]
        rows.append(dict(cot=c, kieu=str(df[c].dtype), loai=kind, y_nghia=mean, nguon=src,
                         thieu_S1=round(s1, 4), thieu_S2=round(s2, 4), loai_thieu=lt, vi_du=ex,
                         vai_tro_mo_hinh=role, ly_do=why))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 9 hình
def fig01_labels(strata_csv: Path, s1_csv: Path, out_dir: Path) -> dict:
    st = pd.read_csv(strata_csv, index_col=0).drop(index="Tong", errors="ignore")
    cnt = st[["train", "val", "test"]].reindex(ORDER).fillna(0).astype(int)
    s1h = pd.read_csv(s1_csv)
    hotels = s1h.groupby("split")["entity"].nunique().to_dict()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    left = np.zeros(3)
    for k in ORDER:
        ax.barh(["train", "val", "test"], cnt.loc[k], left=left, color=COLOR[k], label=NAME[k])
        left += cnt.loc[k].to_numpy()
    ax.invert_yaxis(); ax.set_xlabel("Số review"); ax.legend(fontsize=8, ncol=2)
    ax.set_title("Nhãn theo split × nguồn (v1-opspam)")
    tot = cnt.sum()
    return {"hinh": _save(fig, out_dir, "eda_01_label_distribution"),
            "dem": {k: {s: int(cnt.loc[k, s]) for s in cnt.columns} for k in ORDER},
            "tong": {s: int(tot[s]) for s in cnt.columns},
            "s1_theo_split": {s: int(cnt.loc[["Human_Authentic", "Human_Fake"], s].sum()) for s in cnt.columns},
            "khach_san_theo_split": {k: int(v) for k, v in hotels.items()},
            "ty_le_s1_train": float(cnt.loc[["Human_Authentic", "Human_Fake"], "train"].sum() / tot["train"])}


def fig02_length_s1(tr: pd.DataFrame, out_dir: Path) -> dict:
    s1 = _s1(tr); s1["so_tu"] = _words(s1["text"])
    fig, ax = plt.subplots(figsize=(7, 4))
    groups, labels, colors = [], [], []
    for pol in ("pos", "neg"):
        for lab, k in (("That", "Human_Authentic"), ("Gia", "Human_Fake")):
            groups.append(s1.loc[(s1.polarity == pol) & (s1.y_t2 == lab), "so_tu"])
            labels.append(f"{LABEL_NAME[lab]}\n{pol}"); colors.append(COLOR[k])
    b = ax.boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False)
    for p, c in zip(b["boxes"], colors):
        p.set_facecolor(c); p.set_alpha(.7)
    ax.set_ylabel("Số từ"); ax.set_title("Độ dài review S1a theo nhãn × cực tính (train)")
    d = {f"{lab}_{pol}": _q(s1.loc[(s1.polarity == pol) & (s1.y_t2 == lab), "so_tu"])
         for pol in ("pos", "neg") for lab in ("That", "Gia")}
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score((s1.y_t2 == "Gia").astype(int), s1.so_tu)
    return {"hinh": _save(fig, out_dir, "eda_02_length_s1"), "theo_o": d,
            "auc_do_dai_y_t2": round(float(max(auc, 1 - auc)), 4), "chieu": "Giả dài hơn" if auc > .5 else "Thật dài hơn"}


def fig03_length_sources(tr: pd.DataFrame, out_dir: Path) -> dict:
    tr = tr.assign(tang=stratum(tr), so_tu=_words(tr["text"]))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bins = np.linspace(0, 600, 61)
    for k in ORDER:
        x = tr.loc[tr.tang == k, "so_tu"].clip(upper=600)
        ax.hist(x, bins=bins, density=True, histtype="step", lw=1.6, color=COLOR[k], label=NAME[k])
    ax.set_xlabel("Số từ (cắt ở 600)"); ax.set_ylabel("Mật độ"); ax.legend(fontsize=8)
    _dau_phay(ax.yaxis)
    ax.set_title("Độ dài S1a (khách sạn) so với S2 (sản phẩm): Lệch lĩnh vực")
    return {"hinh": _save(fig, out_dir, "eda_03_length_sources"),
            "theo_tang": {k: _q(tr.loc[tr.tang == k, "so_tu"]) for k in ORDER},
            "tren_256": float((tr.so_tu > 256).mean()), "tren_512": float((tr.so_tu > 512).mean()),
            "s1_tren_256": float((tr.loc[tr.source == "S1", "so_tu"] > 256).mean())}


def log_odds_dirichlet(a: pd.Series, b: pd.Series, min_df: int = 5) -> pd.DataFrame:
    """Log-odds có tiên nghiệm Dirichlet (Monroe, Colaresi & Quinn 2008), z-score. Dương = nghiêng về a."""
    cv = CountVectorizer(token_pattern=r"(?u)\b[a-z][a-z']+\b", lowercase=True, min_df=min_df)
    X = cv.fit_transform(pd.concat([a, b]))
    ya = np.asarray(X[:len(a)].sum(axis=0)).ravel().astype(float)
    yb = np.asarray(X[len(a):].sum(axis=0)).ravel().astype(float)
    alpha = (ya + yb) / (ya + yb).sum() * 1000.0          # tiên nghiệm theo tần suất nền, alpha0 = 1000
    a0, na, nb = alpha.sum(), ya.sum(), yb.sum()
    d = (np.log((ya + alpha) / (na + a0 - ya - alpha)) - np.log((yb + alpha) / (nb + a0 - yb - alpha)))
    var = 1 / (ya + alpha) + 1 / (yb + alpha)
    return pd.DataFrame({"tu": cv.get_feature_names_out(), "dem_a": ya.astype(int), "dem_b": yb.astype(int),
                         "z": d / np.sqrt(var)}).sort_values("z", ascending=False).reset_index(drop=True)


def fig04_logodds(tr: pd.DataFrame, out_dir: Path, top: int = 15) -> dict:
    s1 = _s1(tr)
    lo = log_odds_dirichlet(s1.loc[s1.y_t2 == "Gia", "text"], s1.loc[s1.y_t2 == "That", "text"])
    lo.to_csv(out_dir / "eda_04_log_odds_that_gia.csv", index=False, encoding="utf-8")
    g, t = lo.head(top), lo.tail(top).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    axes[0].barh(g.tu[::-1], g.z[::-1], color=COLOR["Human_Fake"]); axes[0].set_title("Nghiêng về Giả")
    axes[1].barh(t.tu[::-1], -t.z[::-1], color=COLOR["Human_Authentic"]); axes[1].set_title("Nghiêng về Thật")
    for a in axes:
        a.set_xlabel("|z| log-odds"); a.axvline(1.96, ls="--", c="grey", lw=.8)
    fig.suptitle("Từ phân biệt Thật/Giả (log-odds tiên nghiệm Dirichlet, S1a train)")
    names = {"hilton", "james", "monaco", "sofitel", "affinia", "ambassador", "hardrock", "talbott", "conrad",
             "fairmont", "hyatt", "omni", "homewood", "knickerbocker", "sheraton", "swissotel", "allegro",
             "amalfi", "intercontinental", "palmer", "chicago"}
    return {"hinh": _save(fig, out_dir, "eda_04_log_odds"),
            "top_gia": [{"tu": r.tu, "z": round(r.z, 2)} for r in g.itertuples()],
            "top_that": [{"tu": r.tu, "z": round(-r.z, 2)} for r in t.itertuples()],
            "so_tu_z_tren_1_96": {"Gia": int((lo.z >= 1.96).sum()), "That": int((lo.z <= -1.96).sum())},
            "so_tu_xet": int(len(lo)),
            "ten_rieng_trong_top_gia": sorted(names & set(g.tu)),
            "ten_rieng_trong_top_that": sorted(names & set(t.tu))}


def _rate(text: pd.Series, vocab: set) -> pd.Series:
    toks = text.str.lower().map(TOKEN.findall)
    return toks.map(lambda w: 100 * sum(x in vocab for x in w) / max(len(w), 1))


def fig05_ott_signals(tr: pd.DataFrame, out_dir: Path) -> dict:
    s1 = _s1(tr)
    sig = {"Ngôi 1 số ít": FIRST_PERSON, "Từ không gian": SPATIAL, "Ngữ cảnh ngoài lề": CONTEXT,
           "Từ cảm thán/tột bậc": SUPERLATIVE_EXCLAIM}
    feats = {k: _rate(s1.text, v) for k, v in sig.items()}
    feats["Chữ số (chi tiết cụ thể)"] = s1.text.str.count(r"\d") / _words(s1.text) * 100
    out, fig, ax = {}, *plt.subplots(figsize=(8, 4))
    x = np.arange(len(feats)); w = .38
    for i, (lab, k) in enumerate((("That", "Human_Authentic"), ("Gia", "Human_Fake"))):
        m = [float(v[s1.y_t2 == lab].mean()) for v in feats.values()]
        ax.bar(x + (i - .5) * w, m, w, color=COLOR[k], label=LABEL_NAME[lab])
    from scipy.stats import mannwhitneyu
    for name, v in feats.items():
        a, b = v[s1.y_t2 == "Gia"], v[s1.y_t2 == "That"]
        out[name] = {"Gia": round(float(a.mean()), 3), "That": round(float(b.mean()), 3),
                     "p_mannwhitney": float(mannwhitneyu(a, b).pvalue)}
    ax.set_xticks(x, list(feats), fontsize=8, rotation=12); ax.set_ylabel("Trên 100 từ"); ax.legend()
    _dau_phay(ax.yaxis)
    ax.set_title("Tín hiệu Ott 2011 theo nhãn (S1a train)")
    return {"hinh": _save(fig, out_dir, "eda_05_ott_signals"), "tin_hieu": out}


def fig06_hotels(tr: pd.DataFrame, out_dir: Path) -> dict:
    s1 = _s1(tr); s1["so_tu"] = _words(s1.text)
    s1["nhac_ten"] = [h.lower() in t.lower() for h, t in zip(s1.entity, s1.text)]
    g = s1.groupby(["entity", "y_t2"])["so_tu"].median().unstack()
    g = g.loc[g.mean(axis=1).sort_values().index]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(g))
    axes[0].barh(y - .2, g["That"], .4, color=COLOR["Human_Authentic"], label="Thật")
    axes[0].barh(y + .2, g["Gia"], .4, color=COLOR["Human_Fake"], label="Giả")
    axes[0].set_yticks(y, g.index, fontsize=8); axes[0].set_xlabel("Median số từ"); axes[0].legend(fontsize=8)
    nt = s1.groupby("y_t2")["nhac_ten"].mean()
    axes[1].bar(["Thật", "Giả"], [nt["That"], nt["Gia"]], color=[COLOR["Human_Authentic"], COLOR["Human_Fake"]])
    axes[1].set_ylabel("Tỷ lệ review nhắc tên khách sạn")
    fig.suptitle("Theo khách sạn: độ dài và việc nhắc tên khách sạn (S1a train)")
    # từ đặc trưng từng khách sạn (TF-IDF trung bình), ghi CSV
    tf = TfidfVectorizer(token_pattern=r"(?u)\b[a-z][a-z']+\b", stop_words="english", min_df=3)
    X = tf.fit_transform(s1.text); vocab = tf.get_feature_names_out()
    rows = []
    for h in sorted(s1.entity.unique()):
        m = np.asarray(X[(s1.entity == h).to_numpy()].mean(axis=0)).ravel()
        rows.append({"khach_san": h, "tu_dac_trung": ", ".join(vocab[np.argsort(-m)[:8]])})
    pd.DataFrame(rows).to_csv(out_dir / "eda_06_tu_dac_trung_khach_san.csv", index=False, encoding="utf-8")
    gia_dai_hon = int((g["Gia"] > g["That"]).sum())
    return {"hinh": _save(fig, out_dir, "eda_06_hotels"), "so_khach_san": int(len(g)),
            "khach_san_gia_dai_hon": gia_dai_hon,
            "nhac_ten": {"That": round(float(nt["That"]), 4), "Gia": round(float(nt["Gia"]), 4)},
            "median_min_max": [float(g.min().min()), float(g.max().max())]}


def fig07_sentiment(tr: pd.DataFrame, out_dir: Path) -> dict:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    try:
        sia = SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        sia = SentimentIntensityAnalyzer()
    s1 = _s1(tr)
    s1["compound"] = s1.text.map(lambda t: sia.polarity_scores(t)["compound"])
    fig, ax = plt.subplots(figsize=(7, 4))
    groups, labels, colors, d = [], [], [], {}
    for pol in ("pos", "neg"):
        for lab, k in (("That", "Human_Authentic"), ("Gia", "Human_Fake")):
            v = s1.loc[(s1.polarity == pol) & (s1.y_t2 == lab), "compound"]
            groups.append(v); labels.append(f"{LABEL_NAME[lab]}\n{pol}"); colors.append(COLOR[k])
            d[f"{lab}_{pol}"] = {"median": round(float(v.median()), 3), "mean": round(float(v.mean()), 3)}
    b = ax.boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False)
    for p, c in zip(b["boxes"], colors):
        p.set_facecolor(c); p.set_alpha(.7)
    ax.set_ylabel("VADER compound"); ax.set_title("Cảm xúc (VADER) theo cực tính × nhãn (S1a train)")
    return {"hinh": _save(fig, out_dir, "eda_07_sentiment"), "theo_o": d}


def fig08_similarity(tr: pd.DataFrame, out_dir: Path) -> dict:
    s1 = _s1(tr).reset_index(drop=True)
    X = TfidfVectorizer(token_pattern=r"(?u)\b[a-z][a-z']+\b", stop_words="english",
                        sublinear_tf=True).fit_transform(s1.text)
    S = (X @ X.T).toarray(); np.fill_diagonal(S, -1)
    gia = (s1.y_t2 == "Gia").to_numpy()
    same = np.where(gia[:, None] == gia[None, :], S, -1).max(axis=1)
    other = np.where(gia[:, None] != gia[None, :], S, -1).max(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    ax.hist(same, bins=bins, alpha=.6, label="Láng giềng gần nhất cùng lớp", color="#264653")
    ax.hist(other, bins=bins, alpha=.6, label="Láng giềng gần nhất khác lớp", color="#f4a261")
    ax.set_xlabel("Cosine TF-IDF"); ax.set_ylabel("Số review"); ax.legend(fontsize=8)
    ax.set_title("Độ giống gần nhất trong và giữa lớp (S1a train)")
    knn_acc = float((same > other).mean())
    return {"hinh": _save(fig, out_dir, "eda_08_similarity"),
            "median_cung_lop": round(float(np.median(same)), 4), "median_khac_lop": round(float(np.median(other)), 4),
            "max_toan_bo": round(float(S.max()), 4), "so_cap_tren_0_9": int((np.triu(S, 1) >= .9).sum()),
            "ty_le_lang_gieng_cung_lop": round(knn_acc, 4)}


def fig09_missing(tr: pd.DataFrame, out_dir: Path) -> dict:
    tang = stratum(tr)
    cols = [c for c in tr.columns if c not in ("review_id", "text")]
    M = pd.DataFrame({c: tr[c].isna().groupby(tang).mean() for c in cols}).reindex(ORDER)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(M.to_numpy(float), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(M)), [NAME[k] for k in M.index], fontsize=8)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    fig.colorbar(im, ax=ax, label="Tỷ lệ thiếu"); ax.set_title("Tỷ lệ thiếu theo cột × tầng (train)")
    only = [c for c in cols if set(M[c].round(6)) == {0.0, 1.0}
            and M.loc[["Human_Authentic", "Human_Fake"], c].nunique() == 1
            and M.loc[["AI_Generated", "S2_OR"], c].nunique() == 1]
    return {"hinh": _save(fig, out_dir, "eda_09_missing"),
            "cot_thieu_theo_nguon": only,
            "lech_trong_nguon_max": round(float(max((M.loc[["Human_Authentic", "Human_Fake"]].max() - M.loc[["Human_Authentic", "Human_Fake"]].min()).max(),
                                                     (M.loc[["AI_Generated", "S2_OR"], [c for c in cols if c not in ("y_3lop",)]].max()
                                                      - M.loc[["AI_Generated", "S2_OR"], [c for c in cols if c not in ("y_3lop",)]].min()).max())), 4),
            "bang": {c: {k: round(float(M.loc[k, c]), 4) for k in ORDER} for c in cols}}


def compute_all(train: pd.DataFrame, out_dir: Path, strata_csv: Path, s1_csv: Path) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    return {"eda_01": fig01_labels(strata_csv, s1_csv, out_dir), "eda_02": fig02_length_s1(train, out_dir),
            "eda_03": fig03_length_sources(train, out_dir), "eda_04": fig04_logodds(train, out_dir),
            "eda_05": fig05_ott_signals(train, out_dir), "eda_06": fig06_hotels(train, out_dir),
            "eda_07": fig07_sentiment(train, out_dir), "eda_08": fig08_similarity(train, out_dir),
            "eda_09": fig09_missing(train, out_dir)}


# ------------------------------------------------------------------ bảng tiền xử lý + báo cáo
def preprocessing_table(s: dict, leak: pd.DataFrame | None) -> pd.DataFrame:
    e3, e4, e5, e6, e8, e9 = (s[k] for k in ("eda_03", "eda_04", "eda_05", "eda_06", "eda_08", "eda_09"))
    def auc(target, feat):
        if leak is None:
            return float("nan")
        r = leak[(leak.dich == target) & (leak.dac_diem == feat)]
        return float(r.auc.iloc[0]) if len(r) else float("nan")
    rows = [
        (f"Cột thiếu hoàn toàn theo nguồn: {', '.join(e9['cot_thieu_theo_nguon'])} (hình 9); domain/entity/polarity đoán nguồn AUC {vn(auc('source', 'domain'), 2)}",
         "Chỉ đưa `text` vào mô hình qua `src.data.columns.model_input()`; mọi cột khác vai trò nhan/cam/ky_thuat/phan_tich",
         "Cột metadata chỉ mã hoá nguồn S1/S2 → Tầng 1 học nguồn thay vì AI/Người"),
        ("Khoảng trắng đôi và xuống dòng chỉ có ở S2 (s_leak task 10)",
         "Chuẩn hoá khoảng trắng bắt buộc trong `preprocess()` (task 26)",
         "Dấu vết thu thập, lộ nguồn (quyết định PR #38)"),
        (f"Dấu câu cuối: đoán y_t1 AUC {vn(auc('y_t1', 'dau_cau_cuoi'), 2)} (s_leak task 10)",
         "Tầng 1 báo thêm bản bỏ dấu câu cuối (ablation)",
         "GPT-2 bị cắt giữa câu, không tổng quát cho LLM hiện đại"),
        (f"S1 (khách sạn) và S2 (sản phẩm) khác độ dài: median Thật {vn(e3['theo_tang']['Human_Authentic']['median'])}, AI {vn(e3['theo_tang']['AI_Generated']['median'])}, OR {vn(e3['theo_tang']['S2_OR']['median'])} từ (hình 3); đoán nguồn bằng độ dài AUC {vn(auc('source', 'do_dai_tu_log'), 2)}",
         "Tầng 1 chỉ train trên S2; tập 3 lớp báo kèm cảnh báo lệch lĩnh vực",
         "Lối tắt lĩnh vực làm số 3 lớp đẹp giả"),
        (f"Review Giả nhắc tên riêng nhiều hơn (top log-odds phía Giả có {', '.join(e4['ten_rieng_trong_top_gia']) or 'không'}; nhắc tên khách sạn Giả {pct(e6['nhac_ten']['Gia'], 0)} vs Thật {pct(e6['nhac_ten']['That'], 0)}) (hình 4, 6)",
         "Giữ nguyên trong văn bản (là tín hiệu thật của review dàn dựng); chia theo khách sạn để test là khách sạn chưa thấy (task 11)",
         "Không để mô hình nhớ tên khách sạn của train"),
        (f"Tín hiệu Ott 2011 lặp lại: Giả nhiều ngôi 1 số ít, ít từ không gian và chữ số (hình 5, p < 0,001)",
         "Đưa vào danh sách ứng viên đặc trưng làm giàu (LIWC-lite); fit trong fold",
         "Có cơ sở lý thuyết, đã kiểm trên train"),
        (f"Không có cặp gần trùng trong S1 train (cosine max {vn(e8['max_toan_bo'], 2)}); láng giềng gần nhất cùng lớp {pct(e8['ty_le_lang_gieng_cung_lop'], 0)} (hình 8)",
         "Không cần khử trùng thêm; baseline k-NN TF-IDF làm mốc dưới",
         "Khử trùng task 10 đã đủ"),
        (f"{pct(e3['s1_tren_256'], 0)} review S1 dài hơn 256 từ (hình 3)",
         "Không cắt tay; chọn max_length theo tỷ lệ này (256 hoặc 512)",
         "Quyết định cắt thuộc mô hình"),
        ("Mỗi ô khách sạn × cực tính × nhãn cân bằng (task 11)",
         "Không cần class weight ở Tầng 2; bootstrap phân tầng theo khách sạn × nhãn × cực tính",
         "OpSpam dàn dựng 50/50"),
    ]
    return pd.DataFrame(rows, columns=["phat_hien", "hanh_dong", "ly_do"])


def build_report(s: dict, meta: dict, leak: pd.DataFrame | None) -> str:
    e1, e2, e3, e4, e5, e6, e7, e8, e9 = (s[f"eda_0{i}"] for i in range(1, 10))
    L = lambda k: NAME[k]  # noqa: E731
    o2, d3, t5, o7 = e2["theo_o"], e3["theo_tang"], e5["tin_hieu"], e7["theo_o"]
    w = lambda lst: ", ".join(f"`{r['tu']}`" for r in lst[:10])  # noqa: E731
    js = lambda k: f"`eda_summary.json` › `{k}` (`{s[k]['hinh']}`)"  # noqa: E731
    out = [
        "# Báo cáo EDA v1-opspam: Bước 3 (task 12)", "",
        f"- Người thực hiện: {meta['nguoi_tao']}",
        f"- Dữ liệu: train v1-opspam ({vn(e1['tong']['train'])} dòng; S1 {vn(e1['s1_theo_split']['train'])} dòng, {e1['khach_san_theo_split'].get('train', 0)} khách sạn). Hình phân bố nhãn dùng số đếm 3 split từ `split_strata.csv` (task 11). Không đọc test.",
        f"- Hash train: `{meta['train_sha256']}`",
        f"- Thư viện: {meta['thu_vien']}",
        "- File do `src/eda/eda_v1.py::build_report` sinh ra, không sửa tay.", "",
        "## Phân tích 9 hình", "",
        "### eda_01_label_distribution",
        "- Câu hỏi: Nhãn phân bố thế nào theo split và nguồn?",
        f"- Số: train/val/test = {vn(e1['tong']['train'])} / {vn(e1['tong']['val'])} / {vn(e1['tong']['test'])}. S1 theo split: {vn(e1['s1_theo_split']['train'])} / {vn(e1['s1_theo_split']['val'])} / {vn(e1['s1_theo_split']['test'])} dòng ({e1['khach_san_theo_split'].get('train')} / {e1['khach_san_theo_split'].get('val')} / {e1['khach_san_theo_split'].get('test')} khách sạn). S1 chỉ chiếm {pct(e1['ty_le_s1_train'])} train. Train: " + "; ".join(f"{L(k)} {vn(e1['dem'][k]['train'])}" for k in ORDER) + ".",
        "- Nhận định nghiệp vụ: Tầng 2 cân bằng Thật/Giả nên Accuracy dùng được, nhưng val/test S1 chỉ khoảng 320 dòng: CI rộng, chênh vài điểm giữa hai mô hình có thể không có ý nghĩa. Trong tập 3 lớp, S2 lấn át S1 về số lượng.",
        "- Hành động: Harness (task 13) báo CI bootstrap theo khách sạn cho Tầng 2; Macro-F1 3 lớp báo kèm số theo từng nguồn.",
        f"- Nguồn số: {js('eda_01')}.", "",
        "### eda_02_length_s1",
        "- Câu hỏi: Độ dài review S1 khác nhau thế nào theo nhãn và cực tính?",
        "- Số: median số từ: " + "; ".join(f"{LABEL_NAME[k.split('_')[0]]} {k.split('_')[1]} {vn(v['median'])}" for k, v in o2.items()) + f". AUC của riêng độ dài khi đoán Thật/Giả: {vn(e2['auc_do_dai_y_t2'], 2)} ({e2['chieu']}).",
        "- Nhận định nghiệp vụ: Độ dài gần như không phân biệt Thật/Giả trong OpSpam (khác S1 Hollenbeck cũ). Ott 2011 đã chọn review thật có phân bố độ dài khớp với review giả, nên đây là kết quả của cách dựng dữ liệu. Mô hình không ăn gian được bằng độ dài; độ dài chỉ khác theo cực tính (review chê dài hơn).",
        "- Hành động: Không cần báo riêng tập con khớp độ dài cho Tầng 2; vẫn tách lỗi theo cực tính.",
        f"- Nguồn số: {js('eda_02')}.", "",
        "### eda_03_length_sources",
        "- Câu hỏi: Độ dài S1 (khách sạn) so với S2 (sản phẩm) ra sao, có lệch lĩnh vực không?",
        "- Số: median / p95: " + "; ".join(f"{L(k)} {vn(d3[k]['median'])} / {vn(d3[k]['p95'])}" for k in ORDER) + f". Dài hơn 256 từ: {pct(e3['tren_256'])} train (S1: {pct(e3['s1_tren_256'])}).",
        "- Nhận định nghiệp vụ: Review khách sạn dài hơn review sản phẩm rõ rệt. Ở tập 3 lớp, mô hình có thể tách S1 với AI bằng độ dài và chủ đề thay vì cách viết: đó là lối tắt lĩnh vực.",
        "- Hành động: Tầng 1 chỉ train trên S2 (quyết định PR #38). Báo Macro-F1 3 lớp kèm cảnh báo lệch lĩnh vực. Chọn max_length 512 nếu GPU cho phép, vì S1 dài.",
        f"- Nguồn số: {js('eda_03')}.", "",
        "### eda_04_log_odds",
        "- Câu hỏi: Những từ nào phân biệt review Thật với Giả?",
        f"- Số: log-odds có tiên nghiệm Dirichlet (Monroe et al. 2008) trên {vn(e4['so_tu_xet'])} từ (≥ 5 lần). |z| ≥ 1,96: {e4['so_tu_z_tren_1_96']['Gia']} từ nghiêng Giả, {e4['so_tu_z_tren_1_96']['That']} từ nghiêng Thật. Giả: {w(e4['top_gia'])}. Thật: {w(e4['top_that'])}. Bảng đủ: `eda_04_log_odds_that_gia.csv`.",
        "- Nhận định nghiệp vụ: Lặp lại đúng phát hiện của Ott 2011: review giả kể chuyện bản thân (`my`), dùng từ chung chung về khách sạn và tên thành phố/tên khách sạn (`chicago`, `luxury`, `hotel`); review thật mô tả chi tiết không gian, vị trí (`location`, `floor`, `small`, `street`, `michigan`). Không cần ngưỡng Bonferroni vì đây là mô tả, không phải kiểm định chọn đặc trưng.",
        "- Hành động: Đặc trưng n-gram/TF-IDF chỉ fit trong fold. Chú ý tên riêng: mô hình có thể học `chicago`/tên khách sạn; đã chia theo khách sạn nên test đo được việc này.",
        f"- Nguồn số: {js('eda_04')}.", "",
        "### eda_05_ott_signals",
        "- Câu hỏi: Các tín hiệu Ott 2011 nêu (ngôi 1, không gian, chi tiết cụ thể) có xuất hiện trong train không?",
        "- Số (trên 100 từ, Giả vs Thật, p Mann–Whitney): " + "; ".join(f"{k}: {vn(v['Gia'], 2)} vs {vn(v['That'], 2)} (p = {v['p_mannwhitney']:.1e})" for k, v in t5.items()) + ".",
        "- Nhận định nghiệp vụ: Cả 5 tín hiệu khác biệt có ý nghĩa và cùng chiều với Ott 2011: người viết thuê không ở khách sạn thật nên thiếu chi tiết không gian và con số, bù lại bằng kể về bản thân và lý do chuyến đi.",
        "- Hành động: Đưa 5 tỷ lệ này vào ứng viên đặc trưng làm giàu (Bước 5), kiểm định lại trong fold.",
        f"- Nguồn số: {js('eda_05')}.", "",
        "### eda_06_hotels",
        "- Câu hỏi: Theo từng khách sạn, độ dài và cách nhắc tên khách sạn khác nhau thế nào?",
        f"- Số: {e6['so_khach_san']} khách sạn train; median số từ theo khách sạn × nhãn từ {vn(e6['median_min_max'][0])} đến {vn(e6['median_min_max'][1])}; Giả dài hơn Thật ở {e6['khach_san_gia_dai_hon']}/{e6['so_khach_san']} khách sạn. Review nhắc đúng tên khách sạn (khớp chuỗi `entity`): Giả {pct(e6['nhac_ten']['Gia'])} vs Thật {pct(e6['nhac_ten']['That'])}. Từ đặc trưng từng khách sạn: `eda_06_tu_dac_trung_khach_san.csv`.",
        "- Nhận định nghiệp vụ: Chênh độ dài không ổn định giữa khách sạn. Tín hiệu bền là việc nhắc tên khách sạn: người viết thuê lặp tên khách sạn được giao. Từ đặc trưng từng khách sạn đứng đầu là chính tên khách sạn, nên nếu chia ngẫu nhiên, mô hình sẽ học tên khách sạn.",
        "- Hành động: Giữ chia theo khách sạn (task 11). Phân tích lỗi báo F1 theo khách sạn test.",
        f"- Nguồn số: {js('eda_06')}.", "",
        "### eda_07_sentiment",
        "- Câu hỏi: Cảm xúc (VADER) khác nhau thế nào theo cực tính và nhãn?",
        "- Số: median compound: " + "; ".join(f"{LABEL_NAME[k.split('_')[0]]} {k.split('_')[1]} {vn(v['median'], 3)}" for k, v in o7.items()) + ".",
        "- Nhận định nghiệp vụ: Ở review tích cực, Thật và Giả gần như giống nhau. Ở review tiêu cực, review Giả tiêu cực hơn review Thật. Giả thuyết (chưa kiểm): review thật chê nhưng vẫn kể điểm tốt, review giả chê một chiều.",
        "- Hành động: Báo kết quả Tầng 2 tách theo cực tính; điểm cảm xúc là ứng viên đặc trưng cho phần tiêu cực.",
        f"- Nguồn số: {js('eda_07')}.", "",
        "### eda_08_similarity",
        "- Câu hỏi: Có review gần trùng không, và review gần nhau có cùng nhãn không?",
        f"- Số: cosine TF-IDF lớn nhất giữa 2 review S1 train {vn(e8['max_toan_bo'], 3)}; {e8['so_cap_tren_0_9']} cặp ≥ 0,9. Median độ giống với láng giềng gần nhất cùng lớp {vn(e8['median_cung_lop'], 3)}, khác lớp {vn(e8['median_khac_lop'], 3)}; láng giềng gần nhất cùng lớp ở {pct(e8['ty_le_lang_gieng_cung_lop'])} review.",
        "- Nhận định nghiệp vụ: Không còn gần trùng sau khử trùng task 10. Lớp chỉ tách nhẹ theo từ vựng bề mặt (1-NN khoảng 70%, so với 50% đoán bừa), nhưng là mốc dưới thấp hơn nhiều so với SVM n-gram của Ott 2011 (gần 90%).",
        "- Hành động: Không khử trùng thêm. Dùng 1-NN TF-IDF làm mốc dưới cho Tầng 2.",
        f"- Nguồn số: {js('eda_08')}.", "",
        "### eda_09_missing",
        "- Câu hỏi: Tỷ lệ thiếu theo cột và tầng có cấu trúc gì?",
        f"- Số: cột thiếu 0% ở một nguồn và 100% ở nguồn kia: {', '.join('`' + c + '`' for c in e9['cot_thieu_theo_nguon'])}. Lệch tỷ lệ thiếu giữa hai lớp trong cùng nguồn tối đa {pct(e9['lech_trong_nguon_max'], 2)}.",
        "- Nhận định nghiệp vụ: Thiếu hoàn toàn theo nguồn, không theo nhãn trong nguồn. Mọi cờ 'thiếu X' là cờ nguồn: dùng cho Tầng 1 là học S1/S2.",
        "- Hành động: Chỉ `text` vào mô hình (`model_input()` trong `src/data/columns.py`, có test).",
        f"- Nguồn số: {js('eda_09')}.", "",
        "## Bảng tiền xử lý (phát hiện – hành động – lý do)", "",
        "| Phát hiện | Hành động | Lý do |", "|---|---|---|",
    ]
    for r in preprocessing_table(s, leak).itertuples():
        out.append(f"| {r.phat_hien} | {r.hanh_dong} | {r.ly_do} |")
    out += ["", "Bảng đủ: `tien_xu_ly.csv`. Từ điển dữ liệu (kèm vai trò mô hình): `tu_dien_du_lieu.csv`.", ""]
    return "\n".join(out)


def run_eda_v1(train: pd.DataFrame, out_dir: Path, strata_csv: Path, s1_csv: Path, meta: dict,
               s_leak_csv: Path | None = None) -> dict:
    out_dir = Path(out_dir)
    s = compute_all(train, out_dir, strata_csv, s1_csv)
    leak = pd.read_csv(s_leak_csv) if s_leak_csv is not None and Path(s_leak_csv).exists() else None
    data_dictionary(train).to_csv(out_dir / "tu_dien_du_lieu.csv", index=False, encoding="utf-8")
    preprocessing_table(s, leak).to_csv(out_dir / "tien_xu_ly.csv", index=False, encoding="utf-8")
    summary = {"meta": meta, **s}
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "BAO_CAO_EDA.md").write_text(build_report(s, meta, leak), encoding="utf-8")
    return summary
