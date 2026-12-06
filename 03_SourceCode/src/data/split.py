"""Chia tập 1 lần và khoá hash (task 11, plan mục 3.5).

- ``make_split``: chia theo nhóm ``group_id``, phân tầng theo ``y_3lop`` (S2-OR thành tầng riêng),
  70/15/15 bằng ``greedy_group_assign``; trong train thêm cột ``fold`` (5 phần bằng nhau, cùng cách) cho OOF.
  Plan ghi StratifiedGroupKFold(20) gộp 14/3/3 — vẫn chạy được bằng ``method="sgkf"`` để so sánh, nhưng
  sản phẩm S1 thuần một lớp và to (tới 526 dòng) nên fold lệch: Thật 11–16% ở val/test thay vì 15%.
- ``check_split``: 0 văn bản trùng, 0 nhóm nằm ở 2 tập, tỷ lệ từng tầng, PSI < 0,1.
- ``row_hashes`` / ``content_sha256``: hash nội dung không phụ thuộc phiên bản pyarrow.
- ``load_split``: đọc file, kiểm hash với ``04_Data/processed/HASHES.json``, lệch thì dừng.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..paths import PROCESSED_DATA
from .build import norm_text
from .raw import sha256_file

SPLITS = ("train", "val", "test")
HASHES_FILE = "HASHES.json"


# ---------------------------------------------------------------- chia tập
def stratum(df: pd.DataFrame, or_label: str = "S2_OR") -> pd.Series:
    """Tầng phân tầng: y_3lop; dòng không có y_3lop (S2-OR) -> ``or_label``."""
    return df["y_3lop"].astype(object).where(df["y_3lop"].notna(), or_label)


def _sgkf_fold(y: pd.Series, groups: pd.Series, n: int, seed: int) -> np.ndarray:
    """Chỉ số fold (0..n-1) của từng dòng theo StratifiedGroupKFold."""
    fold = np.full(len(y), -1, dtype=int)
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(cv.split(np.zeros(len(y)), y.to_numpy(), groups.to_numpy())):
        fold[idx] = k
    assert (fold >= 0).all()
    return fold


def greedy_group_assign(y: pd.Series, groups: pd.Series, targets: list[float], seed: int) -> np.ndarray:
    """Chia nhóm vào ``len(targets)`` phần theo tỷ lệ ``targets``, giữ tỷ lệ của TỪNG tầng.

    Mỗi nhóm đi nguyên khối. Thứ tự duyệt: xáo nhóm theo ``seed`` rồi sắp ổn định theo số dòng
    giảm dần (nhóm lớn trước). Mỗi nhóm vào phần k có điểm lớn nhất:

        điểm_k = sum_s  dòng_nhóm[s] * (quota_k[s] - đã_có_k[s]) / quota_k[s],  quota_k[s] = targets[k] * tổng[s]

    tức phần còn thiếu nhiều nhất (theo tỷ lệ quota) ở đúng các tầng mà nhóm mang. Hoà điểm -> chỉ số k nhỏ nhất.
    Trả về chỉ số phần (0..K-1) cho từng dòng.
    """
    C = pd.crosstab(groups.to_numpy(), y.to_numpy())
    C = C.iloc[np.random.default_rng(seed).permutation(len(C))]
    C = C.iloc[np.argsort(-C.sum(axis=1).to_numpy(), kind="stable")]
    t = np.asarray(targets, dtype=float)
    quota = t[:, None] * C.sum(axis=0).to_numpy(float)[None, :]
    have = np.zeros_like(quota)
    part = {}
    for gid, row in zip(C.index, C.to_numpy(float)):
        k = int(np.argmax(((quota - have) / quota * row).sum(axis=1)))
        have[k] += row
        part[gid] = k
    return groups.map(part).to_numpy()


def make_split(df: pd.DataFrame, cfg: dict, seed: int, method: str | None = None) -> dict[str, pd.DataFrame]:
    """Trả về {train, val, test}; mỗi tập sắp theo review_id; train có cột ``fold``.

    ``method``: "greedy" (mặc định, xem ``greedy_group_assign``) hoặc "sgkf" (StratifiedGroupKFold(n_outer)
    rồi gộp fold theo ``assign`` — cách ghi trong plan, giữ lại để so sánh).
    """
    method = method or cfg.get("method", "greedy")
    or_label = cfg.get("or_stratum", "S2_OR")
    df = df.sort_values("review_id", kind="mergesort").reset_index(drop=True)
    y = stratum(df, or_label)
    assign = cfg["assign"]
    if method == "greedy":
        tot = sum(assign.values())
        idx = greedy_group_assign(y, df["group_id"], [assign[k] / tot for k in SPLITS], seed)
        which = np.array(SPLITS)[idx]
    elif method == "sgkf":
        outer = _sgkf_fold(y, df["group_id"], cfg["n_outer"], seed)
        assert sum(assign.values()) == cfg["n_outer"]
        order = np.random.default_rng(seed).permutation(cfg["n_outer"])
        fold_to_split, start = {}, 0
        for name in SPLITS:
            for k in order[start:start + assign[name]]:
                fold_to_split[int(k)] = name
            start += assign[name]
        which = pd.Series(outer).map(fold_to_split).to_numpy()
    else:
        raise ValueError(f"method không hợp lệ: {method}")

    out = {}
    for name in SPLITS:
        part = df[which == name].reset_index(drop=True)
        if name == "train":
            yt, n = stratum(part, or_label), cfg["n_inner"]
            part["fold"] = (greedy_group_assign(yt, part["group_id"], [1 / n] * n, seed) if method == "greedy"
                            else _sgkf_fold(yt, part["group_id"], n, seed))
        out[name] = part
    return out


# ---------------------------------------------------------------- kiểm tra
def psi(expected: pd.Series, actual: pd.Series, bins: int = 10, numeric: bool = True,
        eps: float = 1e-4) -> float:
    """Population Stability Index. Số -> chia bin theo phân vị của ``expected``; chuỗi -> theo giá trị."""
    if numeric:
        edges = np.unique(np.quantile(expected.astype(float), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = pd.cut(expected.astype(float), edges).value_counts(normalize=True, sort=False)
        a = pd.cut(actual.astype(float), edges).value_counts(normalize=True, sort=False)
    else:
        cats = sorted(set(expected.astype(str)) | set(actual.astype(str)))
        e = expected.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        a = actual.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    e, a = e.to_numpy() + eps, a.to_numpy() + eps
    return float(np.sum((a - e) * np.log(a / e)))


def psi_features(df: pd.DataFrame, or_label: str = "S2_OR") -> dict[str, tuple[pd.Series, bool]]:
    """Biến kiểm PSI theo plan 3.5: độ dài, rating, nhãn. (giá trị, là số?)

    Nhãn kiểm ở 3 mức: tầng 4 lớp, ``y_t1`` (Tầng 1) và ``y_t2`` chỉ trong S1 (Tầng 2) — PSI của tầng 4 lớp
    bị S2 lấn át nên có thể che lệch Thật/Giả trong S1.
    """
    return {
        "do_dai_tu": (df["text"].astype(str).str.split().str.len(), True),
        "rating": (df["rating"].astype("Int64").astype(str), False),
        "nhan_tang": (stratum(df, or_label), False),
        "y_t1": (df["y_t1"].astype(str), False),
        "y_t2_trong_S1": (df.loc[df["source"] == "S1", "y_t2"].astype(str), False),
    }


def psi_table(splits: dict[str, pd.DataFrame], bins: int = 10, or_label: str = "S2_OR") -> pd.DataFrame:
    feats = {k: psi_features(v, or_label) for k, v in splits.items()}
    rows = []
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        for name, (xa, numeric) in feats[a].items():
            xb = feats[b][name][0]
            rows.append({"cap": f"{a}-{b}", "bien": name,
                         "psi": round(psi(xa, xb, bins=bins, numeric=numeric), 6)})
    return pd.DataFrame(rows)


def stratum_share(splits: dict[str, pd.DataFrame], or_label: str = "S2_OR") -> pd.DataFrame:
    """Số dòng và tỷ lệ của mỗi tầng trong từng tập (tỷ lệ theo hàng = tầng)."""
    counts = pd.DataFrame({k: stratum(v, or_label).value_counts() for k, v in splits.items()}).fillna(0)
    counts = counts.astype(int)[list(SPLITS)]
    counts.loc["Tong"] = counts.sum()
    share = counts.div(counts.sum(axis=1), axis=0).round(4).add_prefix("ty_le_")
    return pd.concat([counts, share], axis=1)


def check_split(splits: dict[str, pd.DataFrame], cfg: dict, n_input: int | None = None) -> dict:
    """Các kiểm tra sau khi chia; trả về dict kết quả (``ok`` = tất cả đạt)."""
    or_label = cfg.get("or_stratum", "S2_OR")
    res: dict = {}
    sizes = {k: len(v) for k, v in splits.items()}
    res["so_dong"] = sizes
    if n_input is not None:
        res["du_dong"] = sum(sizes.values()) == n_input

    ids = [set(v["review_id"]) for v in splits.values()]
    res["review_id_trung"] = sum(len(a & b) for i, a in enumerate(ids) for b in ids[i + 1:])
    texts = [set(v["text"].map(norm_text)) for v in splits.values()]
    res["van_ban_trung"] = sum(len(a & b) for i, a in enumerate(texts) for b in texts[i + 1:])
    groups = [set(v["group_id"]) for v in splits.values()]
    res["nhom_trung"] = sum(len(a & b) for i, a in enumerate(groups) for b in groups[i + 1:])
    prods = [set(v["product_id"].dropna()) for v in splits.values()]
    res["san_pham_trung"] = sum(len(a & b) for i, a in enumerate(prods) for b in prods[i + 1:])

    tr = splits["train"]
    res["fold_chi_trong_train"] = all("fold" not in splits[k] for k in ("val", "test"))
    res["fold_gia_tri"] = sorted(int(x) for x in tr["fold"].unique())
    res["fold_nhom_trung"] = int((tr.groupby("group_id")["fold"].nunique() > 1).sum())
    fshare = pd.crosstab(stratum(tr, or_label), tr["fold"], normalize="index")
    res["lech_ty_le_tang_fold_max"] = round(float((fshare - 1 / cfg["n_inner"]).abs().to_numpy().max()), 4)

    share = stratum_share(splits, or_label)
    target = {k: cfg["assign"][k] / cfg["n_outer"] for k in SPLITS}
    dev = max(abs(share.loc[s, f"ty_le_{k}"] - target[k]) for s in share.index for k in SPLITS)
    res["lech_ty_le_tang_max"] = round(float(dev), 4)

    pt = psi_table(splits, cfg.get("psi_bins", 10), or_label)
    res["psi_max"] = round(float(pt["psi"].max()), 6)

    res["ok"] = bool(
        res.get("du_dong", True) and res["review_id_trung"] == 0 and res["van_ban_trung"] == 0
        and res["nhom_trung"] == 0 and res["san_pham_trung"] == 0 and res["fold_chi_trong_train"]
        and res["fold_gia_tri"] == list(range(cfg["n_inner"])) and res["fold_nhom_trung"] == 0
        and dev <= cfg["stratum_share_tol"] and res["lech_ty_le_tang_fold_max"] <= cfg["stratum_share_tol"]
        and res["psi_max"] < cfg["psi_max"])
    return res


# ---------------------------------------------------------------- hash
def row_hashes(df: pd.DataFrame) -> pd.Series:
    """SHA-256 từng dòng trên giá trị dạng chuỗi (cột theo thứ tự tên), index = review_id.

    Không phụ thuộc cách pyarrow ghi byte, nên dùng được để so nội dung giữa các phiên bản thư viện.
    """
    cols = sorted(df.columns)
    as_str = [df[c].astype("string").fillna("\x00NA") for c in cols]
    joined = as_str[0].str.cat(as_str[1:], sep="\x1f")
    h = [hashlib.sha256(s.encode("utf-8")).hexdigest() for s in joined]
    return pd.Series(h, index=df["review_id"].to_numpy(), name="row_sha256")


def content_sha256(df: pd.DataFrame) -> str:
    rh = row_hashes(df).sort_index()
    body = "\n".join(f"{i}|{h}" for i, h in rh.items())
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- đọc dùng chung
def load_split(name: str, processed_dir: str | Path | None = None, verify: bool = True) -> pd.DataFrame:
    """Đọc ``{name}.parquet`` đã khoá và kiểm hash với HASHES.json; lệch thì báo lỗi.

    Ví dụ: ``from src.data import load_split; tr = load_split("train")``.
    Byte file khớp -> trả về ngay. Byte lệch nhưng hash nội dung khớp (ghi bằng phiên bản
    pyarrow khác) -> cảnh báo rồi trả về. Nội dung lệch -> ``ValueError``.
    """
    if name not in SPLITS:
        raise ValueError(f"name phải là một trong {SPLITS}, nhận '{name}'")
    d = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA
    path = d / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Tải bản đã khoá (xem 04_Data/processed/README.md).")
    df = pd.read_parquet(path)
    if not verify:
        return df
    hashes = json.loads((d / HASHES_FILE).read_text(encoding="utf-8"))
    if name not in hashes.get("splits", {}):
        raise ValueError(f"HASHES.json không có mục '{name}'")
    ref = hashes["splits"][name]
    if sha256_file(path) == ref["file_sha256"]:
        return df
    if len(df) == ref["n_rows"] and content_sha256(df) == ref["content_sha256"]:
        warnings.warn(f"{path.name}: byte file khác bản khoá nhưng nội dung khớp (khác phiên bản pyarrow?).")
        return df
    raise ValueError(f"{path.name} KHÔNG khớp HASHES.json (file và nội dung đều lệch). "
                     "Không dùng file này; tải lại bản đã khoá.")


# ---------------------------------------------------------------- v1-opspam (task 11, phương án B)
def make_split_v1(df: pd.DataFrame, s2_split: pd.Series, s2_fold: pd.Series, cfg: dict,
                  seed: int) -> dict[str, pd.DataFrame]:
    """Chia v1-opspam theo quyết định PR #38 (phương án B, 12/4/4 khách sạn).

    - S1 (OpSpam): fold Ott đi nguyên khối. ``rng(seed).permutation(ott_folds)`` -> phần tử đầu là test,
      thứ hai là val, còn lại train (seed 317: [3, 1, 2, 5, 4] -> test = fold 3, val = fold 1).
      Fold OOF: 12 khách sạn train sắp theo tên, xáo bằng ``rng(seed)``, cắt theo ``s1_oof_sizes``.
    - S2: giữ nguyên split và fold của bản v0 theo ``review_id`` (``s2_split``, ``s2_fold`` index = review_id).
    """
    df = df.sort_values("review_id", kind="mergesort").reset_index(drop=True)
    s1 = df["source"] == "S1"
    ott = sorted(int(x) for x in df.loc[s1, "ott_fold"].unique())
    order = [int(x) for x in np.random.default_rng(seed).permutation(ott)]
    test_f, val_f = order[0], order[1]
    which = pd.Series(index=df.index, dtype=object)
    f = df.loc[s1, "ott_fold"].astype(int)
    which[s1] = np.where(f == test_f, "test", np.where(f == val_f, "val", "train"))
    which[~s1] = df.loc[~s1, "review_id"].map(s2_split).to_numpy()
    if which.isna().any():
        raise ValueError(f"{int(which.isna().sum())} dòng S2 không có trong split v0")

    hotels = sorted(df.loc[s1 & (which == "train"), "entity"].unique())
    hotels = [hotels[i] for i in np.random.default_rng(seed).permutation(len(hotels))]
    sizes = cfg["s1_oof_sizes"]
    assert sum(sizes) == len(hotels), (sizes, len(hotels))
    hotel_fold, start = {}, 0
    for k, n in enumerate(sizes):
        for h in hotels[start:start + n]:
            hotel_fold[h] = k
        start += n

    out = {}
    for name in SPLITS:
        part = df[which.to_numpy() == name].reset_index(drop=True)
        if name == "train":
            ps1 = part["source"] == "S1"
            fold = pd.Series(-1, index=part.index)
            fold[ps1] = part.loc[ps1, "entity"].map(hotel_fold)
            fold[~ps1] = part.loc[~ps1, "review_id"].map(s2_fold)
            if fold.isna().any() or (fold < 0).any():
                raise ValueError("có dòng train không có fold")
            part["fold"] = fold.astype(int)
        out[name] = part
    meta = {"ott_fold_order": order, "test_ott_fold": test_f, "val_ott_fold": val_f,
            "s1_oof_hotels": {int(k): [h for h, v in hotel_fold.items() if v == k] for k in range(len(sizes))}}
    return out, meta


def check_split_v1(splits: dict[str, pd.DataFrame], n_input: int | None = None) -> dict:
    """Kiểm tra v1: trùng id/văn bản/nhóm/khách sạn giữa tập, fold chỉ ở train, ô S1 cân bằng."""
    res: dict = {"so_dong": {k: len(v) for k, v in splits.items()}}
    if n_input is not None:
        res["du_dong"] = sum(res["so_dong"].values()) == n_input
    pairs = [(a, b) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]]
    def overlap(fn):
        sets = {k: set(fn(v)) for k, v in splits.items()}
        return sum(len(sets[a] & sets[b]) for a, b in pairs)
    res["review_id_trung"] = overlap(lambda v: v["review_id"])
    res["van_ban_trung"] = overlap(lambda v: v["text"].map(norm_text))
    res["nhom_trung"] = overlap(lambda v: v["group_id"])
    res["khach_san_trung"] = overlap(lambda v: v.loc[v["source"] == "S1", "entity"])
    tr = splits["train"]
    res["fold_chi_trong_train"] = all("fold" not in splits[k] for k in ("val", "test"))
    res["fold_gia_tri"] = sorted(int(x) for x in tr["fold"].unique())
    res["fold_nhom_trung"] = int((tr.groupby("group_id")["fold"].nunique() > 1).sum())
    s1 = {k: v[v["source"] == "S1"] for k, v in splits.items()}
    res["s1_khach_san"] = {k: int(v["entity"].nunique()) for k, v in s1.items()}
    cells = {k: v.groupby(["polarity", "y_t2"]).size() for k, v in s1.items()}
    # 4 ô cực tính x nhãn; lệch nhẹ do dedup task 10 (1600 -> 1596)
    res["s1_o_min_max"] = {k: [int(c.min()), int(c.max())] for k, c in cells.items()}
    res["s1_dong"] = {k: len(v) for k, v in s1.items()}
    res["ok"] = bool(res.get("du_dong", True) and res["review_id_trung"] == 0 and res["van_ban_trung"] == 0
                     and res["nhom_trung"] == 0 and res["khach_san_trung"] == 0 and res["fold_chi_trong_train"]
                     and res["fold_nhom_trung"] == 0 and res["s1_khach_san"] == {"train": 12, "val": 4, "test": 4})
    return res
