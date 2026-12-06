"""Utilities for locating the project root and safely loading locked S1 splits (Task 32)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT_CACHE: Path | None = None


def find_repo_root(start: Path | None = None) -> Path:
    """Locate `ds317-nhom4` (via `src.paths.ROOT` once importable) without hardcoded personal paths."""
    global _REPO_ROOT_CACHE
    if _REPO_ROOT_CACHE is not None:
        return _REPO_ROOT_CACHE

    here = (start or Path(__file__)).resolve()
    search_roots = [here, *here.parents, Path.cwd().resolve(), *Path.cwd().resolve().parents]
    candidates: list[Path] = []
    for base in search_roots:
        candidates.append(base)
        candidates.append(base / "ds317-nhom4")

    for cand in candidates:
        paths_file = cand / "03_SourceCode" / "src" / "paths.py"
        if paths_file.exists():
            src_dir = str(cand / "03_SourceCode")
            if src_dir not in sys.path:
                sys.path.append(src_dir)
            from src.paths import ROOT

            _REPO_ROOT_CACHE = ROOT
            return ROOT
    raise FileNotFoundError("Cannot locate ds317-nhom4/03_SourceCode/src/paths.py from current tree.")


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_repo_imports() -> Path:
    """Ensure `ds317-nhom4/03_SourceCode` is on `sys.path` and return `src.paths.ROOT`."""
    return find_repo_root()


def load_locked_s1_split(name: str, allow_test: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load `train` or `val` split filtered to S1, verifying SHA-256 against `HASHES.json`.

    Hard-blocks `"test"` unless `allow_test=True` to preserve Plan §10.5 one-shot test rule.
    Uses `src.data.split.load_split` when `{name}.parquet` exists, or verifies `{name}_*.parquet`
    directly against `HASHES.json` if Drive filename was kept.
    """
    if name == "test" and not allow_test:
        raise PermissionError("Refusing to open 'test' split outside final one-shot evaluation (Task 51).")
    if name not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split name: {name!r}")

    ensure_repo_imports()
    from src.data.split import content_sha256, load_split
    from src.paths import PROCESSED_DATA
    from src.serve.preprocess import preprocess

    hashes_doc = json.loads((PROCESSED_DATA / "HASHES.json").read_text(encoding="utf-8"))
    ref = hashes_doc["splits"][name]

    canonical_path = PROCESSED_DATA / f"{name}.parquet"
    if canonical_path.exists():
        df = load_split(name, verify=True)
        used_file = canonical_path.name
    else:
        cands = sorted(PROCESSED_DATA.glob(f"{name}_*.parquet"))
        if not cands:
            raise FileNotFoundError(f"Missing both {canonical_path} and {name}_*.parquet in {PROCESSED_DATA}.")
        split_path = cands[0]
        actual_sha = sha256_file(split_path)
        df = pd.read_parquet(split_path)
        if actual_sha != ref["file_sha256"]:
            if len(df) != ref["n_rows"] or content_sha256(df) != ref["content_sha256"]:
                raise ValueError(f"{split_path.name} failed SHA-256/content verification against HASHES.json.")
        used_file = split_path.name

    s1_raw = df[df["source"] == "S1"].reset_index(drop=True)
    pre_s1 = preprocess(s1_raw)
    if "fold" in s1_raw.columns:
        pre_s1["fold"] = s1_raw["fold"].to_numpy()
    if "group_id" in s1_raw.columns:
        pre_s1["group_id"] = s1_raw["group_id"].to_numpy()
    pre_s1["y_t2"] = s1_raw["y_t2"].to_numpy()
    pre_s1["y_bin"] = (s1_raw["y_t2"] == "Gia").astype(int).to_numpy()

    meta = {
        "split": name,
        "file": used_file,
        "version": "split_t11",
        "sha256": ref["file_sha256"],
        "n_rows_total": int(len(df)),
        "n_rows_s1": int(len(s1_raw)),
    }
    return s1_raw, pre_s1, meta


def load_v1_tier2_split(
    benchmark: str,
    split_name: str,
    allow_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load `train` or `val` split from locked `v1_opspam` or `v1_deception` with SHA-256 verification.

    Hard-blocks `"test"` unless `allow_test=True`.
    Strictly keeps ONLY text-clean input + safe evaluation/grouping columns (NO `polarity` feature, NO forbidden metadata).
    """
    if benchmark not in {"v1_opspam", "v1_deception"}:
        raise ValueError(f"Unsupported benchmark={benchmark!r}; expected 'v1_opspam' or 'v1_deception'.")
    if split_name == "test" and not allow_test:
        raise PermissionError("Refusing to open 'test' split outside final one-shot evaluation (Task 51).")
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split_name: {split_name!r}")

    ensure_repo_imports()
    from src.data.split import load_split
    from src.paths import PROCESSED_DATA
    from src.serve.preprocess import preprocess

    bench_dir = PROCESSED_DATA / benchmark
    hashes_doc = json.loads((bench_dir / "HASHES.json").read_text(encoding="utf-8"))
    ref = hashes_doc["splits"][split_name]

    df = load_split(split_name, verify=True, processed_dir=bench_dir)
    if benchmark == "v1_opspam" and "source" in df.columns:
        raw_t2 = df[df["source"] == "S1"].reset_index(drop=True)
    else:
        raw_t2 = df.reset_index(drop=True)

    pre_t2 = preprocess(raw_t2, require_text=True)
    for col in ("fold", "group_id", "entity", "domain", "polarity", "writer_type", "ott_fold", "opspam_review_id", "y_t2"):
        if col in raw_t2.columns:
            pre_t2[col] = raw_t2[col].to_numpy()
    pre_t2["y_bin"] = (raw_t2["y_t2"] == "Gia").astype(int).to_numpy()

    meta = {
        "benchmark": benchmark,
        "split": split_name,
        "file": f"{split_name}.parquet",
        "version": hashes_doc.get("data_version", benchmark),
        "sha256": ref["file_sha256"],
        "n_rows_total": int(len(df)),
        "n_rows_t2": int(len(raw_t2)),
    }
    return raw_t2, pre_t2, meta


def coerce_tier2_inputs(X: pd.DataFrame | pd.Series, feature_mode: str) -> pd.DataFrame:
    """Normalize input into preprocessed Tier-2 feature DataFrame while blocking forbidden columns.

    Accepts:
    - Raw DataFrame (runs `src.serve.preprocess.preprocess` automatically)
    - Preprocessed DataFrame (`tier2_features(preprocess(df))`, containing `text_clean` & `title_clean`)
    - Series of `text_clean` (only valid when `feature_mode == "text_only"`)
    """
    ensure_repo_imports()
    from src.serve.preprocess import FORBIDDEN_LEAK_COLS, TIER2_META_NUM_COLS, preprocess

    if isinstance(X, pd.Series):
        if feature_mode != "text_only":
            raise ValueError("Series input is only supported for feature_mode='text_only'.")
        texts = X.fillna("").astype(str)
        return pd.DataFrame({"text_clean": texts}, index=X.index)

    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"Expected DataFrame or Series, got {type(X)!r}")

    if "text_clean" in X.columns and (feature_mode == "text_only" or all(c in X.columns for c in ("title_clean", *TIER2_META_NUM_COLS))):
        safe_cols = [c for c in ("review_id", "text_clean", "title_clean", "word_count", *TIER2_META_NUM_COLS) if c in X.columns]
        # Strip any forbidden leak columns even if present in caller DataFrame.
        out = X[safe_cols].copy()
        for col in FORBIDDEN_LEAK_COLS:
            assert col not in out.columns
        return out

    # Raw frame -> run shared canonical preprocess, which strips forbidden columns automatically.
    return preprocess(X, require_text=True)


def make_prediction_frame(
    meta_df: pd.DataFrame,
    probs_gia: np.ndarray,
    threshold: float = 0.5,
    extra_fold: bool = False,
) -> pd.DataFrame:
    """Build standard Tier-2 prediction parquet matching `src.eval.evaluate` & Task 14 format."""
    p = np.clip(np.asarray(probs_gia, dtype=float), 0.0, 1.0)
    y_pred = np.where(p >= float(threshold), "Gia", "That")
    data: dict[str, Any] = {
        "review_id": meta_df["review_id"].to_numpy(),
        "y_true": meta_df["y_t2"].to_numpy(),
        "p": p,
        "y_pred": y_pred,
    }
    if "group_id" in meta_df.columns:
        data["group_id"] = meta_df["group_id"].to_numpy()
    if extra_fold and "fold" in meta_df.columns:
        data["fold"] = meta_df["fold"].to_numpy()
    return pd.DataFrame(data)
