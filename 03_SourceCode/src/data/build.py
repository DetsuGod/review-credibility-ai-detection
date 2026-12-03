"""Dựng bộ dữ liệu hợp nhất S1 + S2 (task 10, plan mục 3.2–3.4).

Thứ tự cố định: kiểm hash file thô -> chuẩn hoá về lược đồ hợp nhất (kèm nhãn gốc)
-> kiểm tra hợp lệ -> gán nhãn theo tầng -> khử trùng chính xác -> khử trùng gần
(MinHash/LSH) -> gom nhóm cho task 11. Chia tập KHÔNG làm ở đây (task 11).

Mọi bước đều tất định: không dùng ``hash()`` của Python, không phụ thuộc thứ tự
duyệt set; khi giữ một bản trong nhóm trùng thì ưu tiên S1 rồi ``review_id`` nhỏ nhất.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.raw import load_raw, raw_path, s1_direct_label, sha256_file

UNIFIED_COLUMNS = [
    "review_id", "source", "text", "review_title", "rating", "vp", "category_raw",
    "product_id", "product_title", "review_date", "n_helpful", "n_photos",
    "label_raw", "y_t1", "y_t2", "y_3lop", "cluster_dup_id", "group_id",
]

ALLOWED_LABELS = {"S1": {"Gia", "That"}, "S2": {"CG", "OR"}}

# Nhãn gốc -> (y_t1, y_t2, y_3lop) theo bảng plan mục 3.2.
LABEL_MAP = {
    ("S1", "That"): ("Nguoi", "That", "Human_Authentic"),
    ("S1", "Gia"): ("Nguoi", "Gia", "Human_Fake"),
    ("S2", "CG"): ("AI", None, "AI_Generated"),
    ("S2", "OR"): ("Nguoi", None, None),
}


# --------------------------------------------------------------------------- 1. hash
def verify_raw_hashes(expected: dict[str, str]) -> dict[str, str]:
    """Tính SHA-256 file thô; lệch với ``expected`` thì dừng."""
    got = {}
    for source, want in expected.items():
        h = sha256_file(raw_path(source))
        if h != want:
            raise ValueError(f"SHA-256 {source} lệch: {h} != {want} (xem NGUON.md)")
        got[source] = h
    return got


# --------------------------------------------------------------------------- 2. chuẩn hoá
def _empty(n: int) -> pd.Series:
    return pd.Series([pd.NA] * n, dtype="object")


def normalize_s1(raw: pd.DataFrame, strict_real: bool = False) -> tuple[pd.DataFrame, int]:
    """S1 -> lược đồ hợp nhất. Chỉ giữ dòng có nhãn trực tiếp; trả về số dòng bị bỏ.

    Không mang theo cột do mô hình của tác giả sinh ra hay cột hậu nghiệm
    (``review_is_removed_by_amazon``).
    """
    label = s1_direct_label(raw, strict_real=strict_real)
    keep = label.notna()
    d = raw.loc[keep].reset_index(drop=True)
    n = len(d)
    out = pd.DataFrame({
        "review_id": "S1_" + d["review_id"].astype(str),
        "source": "S1",
        "text": d["review_text"],
        "review_title": d["review_title"],
        "rating": d["review_rating"],
        "vp": _empty(n),
        "category_raw": _empty(n),
        "product_id": d["asin"],
        "product_title": d["product_title"],
        "review_date": d["review_date"],
        "n_helpful": d["number_of_helpful"],
        "n_photos": d["number_of_photos"],
        "label_raw": label[keep].reset_index(drop=True),
    })
    return out, int((~keep).sum())


def normalize_s2(raw: pd.DataFrame) -> pd.DataFrame:
    """S2 -> lược đồ hợp nhất. ``review_id`` = S2_ + số thứ tự dòng trong file thô (đã khoá hash)."""
    n = len(raw)
    return pd.DataFrame({
        "review_id": [f"S2_{i:05d}" for i in range(n)],
        "source": "S2",
        "text": raw["text_"].values,
        "review_title": _empty(n),
        "rating": raw["rating"].values,
        "vp": _empty(n),
        "category_raw": raw["category"].values,
        "product_id": _empty(n),
        "product_title": _empty(n),
        "review_date": _empty(n),
        "n_helpful": np.nan,
        "n_photos": np.nan,
        "label_raw": raw["label"].values,
    })


# --------------------------------------------------------------------------- 3. hợp lệ
def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (hợp lệ, không hợp lệ + cột ``ly_do``). Không xoá im lặng."""
    reasons = pd.Series("", index=df.index, dtype="object")

    def flag(mask: pd.Series, why: str) -> None:
        reasons.loc[mask] = reasons.loc[mask].map(lambda r: why if r == "" else f"{r};{why}")

    is_str = df["text"].map(lambda t: isinstance(t, str))
    flag(~is_str | (df["text"].astype(str).str.strip() == ""), "text_rong")
    flag(is_str & df["text"].astype(str).str.contains("�", regex=False), "text_loi_encoding")
    r = pd.to_numeric(df["rating"], errors="coerce")
    flag(~(r.isin([1, 2, 3, 4, 5])), "rating_ngoai_1_5")
    ok_label = [lab in ALLOWED_LABELS.get(src, set()) for src, lab in zip(df["source"], df["label_raw"])]
    flag(~pd.Series(ok_label, index=df.index), "nhan_khong_hop_le")
    flag(df["vp"].notna() & ~df["vp"].isin(["Y", "N"]), "vp_ngoai_Y_N")

    bad = reasons != ""
    valid = df.loc[~bad].copy()
    valid["rating"] = pd.to_numeric(valid["rating"]).astype("Int64")
    invalid = df.loc[bad].copy()
    invalid.insert(0, "ly_do", reasons[bad])
    return valid.reset_index(drop=True), invalid.reset_index(drop=True)


# --------------------------------------------------------------------------- 4. nhãn theo tầng
def assign_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    triples = [LABEL_MAP[(s, lab)] for s, lab in zip(df["source"], df["label_raw"])]
    for i, col in enumerate(["y_t1", "y_t2", "y_3lop"]):
        df[col] = pd.Series([t[i] for t in triples], index=df.index, dtype="object")
    return df


# --------------------------------------------------------------------------- 5. khử trùng
def norm_text(text: str) -> str:
    """Chuẩn hoá để so trùng: chữ thường, gộp khoảng trắng."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def _priority_order(df: pd.DataFrame) -> pd.DataFrame:
    """S1 trước S2 (S1 mang nhiều nhãn hơn), rồi review_id tăng dần."""
    return df.sort_values(["source", "review_id"], kind="mergesort")


def _conflict_mask(df: pd.DataFrame, key: str) -> pd.Series:
    """Nhóm mâu thuẫn: khác y_t1, hoặc cùng biết y_t2 mà khác nhau.

    S1 (Người, Thật/Giả) trùng với S2-OR (Người, không biết) không tính là mâu thuẫn.
    """
    g = df.groupby(key, sort=False)
    return (g["y_t1"].transform("nunique") > 1) | (g["y_t2"].transform("nunique") > 1)


@dataclass
class DedupResult:
    kept: pd.DataFrame
    removed: pd.DataFrame          # bản trùng bị bỏ, kèm kept_id, loai
    conflict: pd.DataFrame         # nhóm mâu thuẫn nhãn, bỏ cả nhóm
    stats: dict = field(default_factory=dict)
    pairs: pd.DataFrame | None = None   # chỉ có ở bước gần trùng


def _resolve_groups(df: pd.DataFrame, key: str, kind: str) -> DedupResult:
    """Trong mỗi nhóm ``key``: mâu thuẫn -> bỏ cả nhóm; còn lại giữ bản ưu tiên nhất."""
    conflict = _conflict_mask(df, key)
    conf = df.loc[conflict].copy()
    conf.insert(0, "loai", kind)
    conf.insert(1, "nhom", conf[key])
    rest = _priority_order(df.loc[~conflict])
    first = rest.groupby(key, sort=False)["review_id"].transform("first")
    dup = rest["review_id"] != first
    removed = rest.loc[dup].copy()
    removed.insert(0, "loai", kind)
    removed.insert(1, "kept_id", first[dup])
    kept = rest.loc[~dup]
    return DedupResult(kept, removed, conf, {
        f"{kind}_nhom_mau_thuan": int(conf[key].nunique()),
        f"{kind}_dong_mau_thuan": int(len(conf)),
        f"{kind}_dong_trung_bi_bo": int(len(removed)),
    })


def dedup_exact(df: pd.DataFrame) -> DedupResult:
    df = df.copy()
    df["_norm"] = df["text"].map(norm_text)
    res = _resolve_groups(df, "_norm", "trung_chinh_xac")
    for part in (res.kept, res.removed, res.conflict):
        part.drop(columns="_norm", inplace=True)
    res.conflict = res.conflict.assign(nhom=res.conflict["nhom"].str[:80])
    return res


def shingles(norm: str, k: int) -> set[str]:
    w = norm.split()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


class _UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))      # gốc luôn là id nhỏ nhất -> tất định
            self.parent[hi] = lo


def near_duplicate_pairs(df: pd.DataFrame, k: int, threshold: float, num_perm: int,
                         seed: int, lsh_threshold: float | None = None) -> pd.DataFrame:
    """Cặp gần trùng (Jaccard thật trên shingle k từ >= threshold).

    LSH chỉ sinh ứng viên (ngưỡng LSH thấp hơn để tăng recall), sau đó tính Jaccard
    thật. Văn bản < k từ không có shingle nên bỏ qua (bước trùng chính xác đã xử lý).
    """
    from datasketch import MinHash, MinHashLSH

    ids = df["review_id"].tolist()
    sh = [shingles(norm_text(t), k) for t in df["text"]]
    usable = [i for i, s in enumerate(sh) if s]
    mhs = MinHash.bulk([[x.encode("utf-8") for x in sorted(sh[i])] for i in usable],
                       num_perm=num_perm, seed=seed)
    lsh = MinHashLSH(threshold=lsh_threshold or max(threshold - 0.1, 0.5), num_perm=num_perm)
    for i, m in zip(usable, mhs):
        lsh.insert(ids[i], m)
    pos = {rid: i for i, rid in enumerate(ids)}
    pairs = []
    for i, m in zip(usable, mhs):
        for other in sorted(lsh.query(m)):
            if other <= ids[i]:
                continue
            a, b = sh[i], sh[pos[other]]
            j = len(a & b) / len(a | b)
            if j >= threshold:
                pairs.append((ids[i], other, round(j, 4)))
    return pd.DataFrame(pairs, columns=["id_a", "id_b", "jaccard"]).sort_values(["id_a", "id_b"]).reset_index(drop=True)


def dedup_near(df: pd.DataFrame, k: int, threshold: float, num_perm: int, seed: int) -> DedupResult:
    pairs = near_duplicate_pairs(df, k, threshold, num_perm, seed)
    uf = _UnionFind(sorted(df["review_id"]))
    for a, b in zip(pairs["id_a"], pairs["id_b"]):
        uf.union(a, b)
    df = df.copy()
    df["_cluster"] = [uf.find(r) for r in df["review_id"]]
    res = _resolve_groups(df, "_cluster", "gan_trung")
    for part in (res.kept, res.removed, res.conflict):
        part.drop(columns="_cluster", inplace=True)
    src = df.set_index("review_id")["source"]
    res.stats.update({
        "gan_trung_so_cap": int(len(pairs)),
        "gan_trung_cap_giua_2_nguon": int((src[pairs["id_a"]].values != src[pairs["id_b"]].values).sum()) if len(pairs) else 0,
    })
    res.pairs = pairs
    return res


# --------------------------------------------------------------------------- 6. gom nhóm (cho task 11)
def assign_groups(df: pd.DataFrame, prefix_words: int) -> tuple[pd.DataFrame, dict]:
    """``cluster_dup_id`` cho S2 và ``group_id`` cho cả hai nguồn.

    - S2: review CG và OR cùng danh mục, cùng ``prefix_words`` từ đầu -> chung cụm
      (plan 3.5: CG/OR chung tiền tố phải rơi vào cùng split). Cụm = id nhỏ nhất.
    - group_id: S1 = ``P_`` + product_id (chia theo sản phẩm); S2 = ``C_`` + cluster_dup_id.
    """
    df = df.copy()
    s2 = df["source"] == "S2"
    d = df.loc[s2, ["review_id", "category_raw", "label_raw", "text"]].copy()
    words = d["text"].map(lambda t: norm_text(t).split())
    d["_key"] = d["category_raw"] + "|" + words.map(lambda w: " ".join(w[:prefix_words]))
    d.loc[words.map(len) < prefix_words, "_key"] = pd.NA
    mixed = d.dropna(subset=["_key"]).groupby("_key")["label_raw"].transform("nunique") > 1
    d["_key"] = d["_key"].where(mixed.reindex(d.index, fill_value=False))
    root = d.groupby("_key")["review_id"].transform("min")
    d["cluster_dup_id"] = root.fillna(d["review_id"])
    df["cluster_dup_id"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df.loc[s2, "cluster_dup_id"] = d["cluster_dup_id"]
    df["group_id"] = np.where(s2, "C_" + df["cluster_dup_id"].astype(str), "P_" + df["product_id"].astype(str))
    sizes = d["cluster_dup_id"].value_counts()
    stats = {
        "s2_cum_tien_to_co_ca_CG_OR": int((sizes > 1).sum()),
        "s2_dong_trong_cum_tien_to": int(sizes[sizes > 1].sum()),
        "s2_cum_lon_nhat": int(sizes.max()) if len(sizes) else 0,
        "s1_so_san_pham": int(df.loc[~s2, "product_id"].nunique()),
    }
    return df, stats


# --------------------------------------------------------------------------- toàn bộ
@dataclass
class BuildResult:
    data: pd.DataFrame
    invalid: pd.DataFrame
    duplicates: pd.DataFrame
    conflicts: pd.DataFrame
    near_pairs: pd.DataFrame
    summary: dict


def build_dataset(cfg: dict, strict_real: bool | None = None, log=print) -> BuildResult:
    strict = cfg["s1_label"]["strict_real"] if strict_real is None else strict_real
    dd, gp = cfg["dedup"], cfg["grouping"]
    summary: dict = {"strict_real": bool(strict)}

    summary["raw_sha256"] = verify_raw_hashes(cfg["raw_sha256"])
    log(f"[1] SHA-256 khớp NGUON.md: {list(summary['raw_sha256'])}")

    raw1, raw2 = load_raw("S1"), load_raw("S2")
    s1, s1_dropped = normalize_s1(raw1, strict_real=strict)
    s2 = normalize_s2(raw2)
    df = pd.concat([s1, s2], ignore_index=True)
    summary["b2_tho"] = {"S1": len(raw1), "S2": len(raw2)}
    summary["b2_S1_khong_co_nhan_truc_tiep"] = s1_dropped
    summary["b2_sau_chuan_hoa"] = df["source"].value_counts().sort_index().to_dict()
    log(f"[2] Thô S1={len(raw1):,} S2={len(raw2):,}; S1 bỏ (không có nhãn trực tiếp)={s1_dropped:,}; "
        f"còn {len(df):,}")

    df, invalid = validate(df)
    summary["b3_khong_hop_le"] = int(len(invalid))
    summary["b3_ly_do"] = invalid["ly_do"].value_counts().to_dict() if len(invalid) else {}
    log(f"[3] Không hợp lệ: {len(invalid):,} {summary['b3_ly_do']}; còn {len(df):,}")

    df = assign_labels(df)

    ex = dedup_exact(df)
    summary["b4_trung_chinh_xac"] = ex.stats
    log(f"[4a] Trùng chính xác: {ex.stats}; còn {len(ex.kept):,}")
    nr = dedup_near(ex.kept, dd["shingle_words"], dd["jaccard"], dd["num_perm"], dd["minhash_seed"])
    summary["b4_gan_trung"] = nr.stats
    log(f"[4b] Gần trùng (Jaccard >= {dd['jaccard']}): {nr.stats}; còn {len(nr.kept):,}")

    data, gstats = assign_groups(nr.kept, gp["s2_prefix_words"])
    summary["b6_gom_nhom"] = gstats
    data = data[UNIFIED_COLUMNS].sort_values("review_id", kind="mergesort").reset_index(drop=True)
    summary["ket_qua_so_dong"] = int(len(data))
    summary["ket_qua_theo_y_3lop"] = data["y_3lop"].fillna("(trong: S2-OR)").value_counts().sort_index().to_dict()
    summary["ket_qua_theo_y_t1"] = data["y_t1"].value_counts().sort_index().to_dict()
    log(f"[5] Kết quả: {len(data):,} dòng; y_3lop={summary['ket_qua_theo_y_3lop']}")

    dups = pd.concat([ex.removed, nr.removed], ignore_index=True)
    confs = pd.concat([ex.conflict, nr.conflict], ignore_index=True)
    return BuildResult(data, invalid, dups, confs, nr.pairs, summary)
