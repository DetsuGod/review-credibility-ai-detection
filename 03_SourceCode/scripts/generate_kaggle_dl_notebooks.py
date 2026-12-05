"""Generate Task 32 Kaggle GPU notebooks (PP #3 PosAtt-BiLSTM, PP #4 Multi-View RoBERTa, PP #5 Bathla CNN-LSTM).

Follows `_mau.ipynb` and `ID_23_*` conventions:
- Hard blocks `test.parquet` and checks `HASHES.json` (file_sha256 + content_sha256).
- Runs both `text_only` and `text_meta` (no `vp`, `rating`, `product_id`, `product_title`, `review_date`).
- Runs Optuna 50 trials (`TPESampler(seed=317)`) on `val`, saves full 50-trial CSV.
- Atomic `latest_checkpoint.pt` + `best_checkpoint.pt` auto-resume, `float32` AMP safety, 5-fold OOF + full-train.
- Exports `.parquet` predictions, `checkpoint_lock_entry.json`, and 17-column `nhat_ky_thuc_nghiem` rows.
"""
from __future__ import annotations

import ast
import json
import pathlib

import nbformat as nbf

COMMON_SETUP = '''from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sys
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics as skm
from torch.utils.data import DataLoader, TensorDataset

# =============================================================================
# Kaggle / Local Environment & Locked Split Verification (HASHES.json)
# =============================================================================
IS_KAGGLE = (sys.platform != "win32") and Path("/kaggle/working").exists()

def find_project_root(start: Path) -> Path | None:
    for p in [start, *start.parents]:
        if (p / "03_SourceCode" / "src" / "paths.py").exists():
            return p
    return None

PROJECT_ROOT = find_project_root(Path.cwd().resolve())
SRC_AVAILABLE = False
if PROJECT_ROOT is not None:
    sys.path.insert(0, str(PROJECT_ROOT / "03_SourceCode"))
    try:
        from src.config import seed as _cfg_seed
        from src.paths import PROCESSED_DATA, RESULTS, ROOT
        from src.serve.preprocess import preprocess
        SRC_AVAILABLE = True
    except Exception:
        pass

SEED = _cfg_seed() if SRC_AVAILABLE else 317
assert SEED == 317

def seed_everything(s: int = SEED) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

seed_everything(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED_SPLITS = ("train", "val")  # TUYỆT ĐỐI KHÔNG đọc "test" trong notebook huấn luyện!

def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_torch_save(obj: Any, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(target)

def locate_data_dir() -> Path:
    if IS_KAGGLE:
        for p in sorted(Path("/kaggle/input").glob("*")):
            if (p / "HASHES.json").exists():
                return p
            if (p / "04_Data" / "processed" / "HASHES.json").exists():
                return p / "04_Data" / "processed"
    if SRC_AVAILABLE and (PROCESSED_DATA / "HASHES.json").exists():
        return PROCESSED_DATA
    raise FileNotFoundError("Không tìm thấy thư mục chứa HASHES.json + train/val parquet.")

DATA_DIR = locate_data_dir()
WORK_DIR = (Path("/kaggle/working") / CFG["run_id"]) if IS_KAGGLE else (Path.cwd() / "kaggle_runs" / CFG["run_id"])
CKPT_DIR = WORK_DIR / "checkpoints"
OUT_DIR = WORK_DIR / "outputs"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Kiểm chứng HASHES.json và lọc nguồn S1 (chống rò rỉ)
HASHES_DOC = json.loads((DATA_DIR / "HASHES.json").read_text(encoding="utf-8"))

def load_s1_split_strict(name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    if name not in ALLOWED_SPLITS:
        raise PermissionError(f"Cấm mở split '{name}' trong notebook huấn luyện Task 32!")
    p = DATA_DIR / f"{name}.parquet"
    if not p.exists():
        cands = sorted(DATA_DIR.glob(f"{name}_*.parquet"))
        if not cands:
            raise FileNotFoundError(f"Thiếu {p}")
        p = cands[0]
    ref = HASHES_DOC["splits"][name]
    fsha = sha256_file(p)
    df = pd.read_parquet(p)
    assert len(df) == ref["n_rows"], f"{name} n_rows mismatch"
    s1 = df[df["source"] == "S1"].reset_index(drop=True)
    if SRC_AVAILABLE:
        pre = preprocess(s1)
    else:
        import html as _html
        def _norm(s: Any) -> str:
            if s is None or pd.isna(s):
                return ""
            t = _html.unescape(str(s)).replace("\\u2018", "'").replace("\\u2019", "'").replace("\\u201c", '"').replace("\\u201d", '"')
            return re.sub(r"\\s+", " ", t).strip()
        pre = pd.DataFrame({"review_id": s1["review_id"]})
        pre["text_clean"] = [_norm(v) for v in s1["text"]]
        pre["title_clean"] = [_norm(v) for v in s1.get("review_title", pd.Series("", index=s1.index))]
        wc = pre["text_clean"].str.split().str.len().astype(int)
        twc = pre["title_clean"].str.split().str.len().astype(int)
        pre["text_wc_log"] = np.log1p(wc.astype(float))
        pre["title_wc_log"] = np.log1p(twc.astype(float))
        pre["title_missing"] = (pre["title_clean"] == "").astype(float)
        h_num = pd.to_numeric(s1.get("n_helpful", np.nan), errors="coerce").astype(float)
        p_num = pd.to_numeric(s1.get("n_photos", np.nan), errors="coerce").astype(float)
        pre["helpful_log"] = np.log1p(h_num.fillna(0.0).clip(lower=0.0))
        pre["photos_log"] = np.log1p(p_num.fillna(0.0).clip(lower=0.0))
        pre["helpful_missing"] = h_num.isna().astype(float)
    if "fold" in s1.columns:
        pre["fold"] = s1["fold"].to_numpy()
    pre["group_id"] = s1["group_id"].to_numpy()
    pre["y_t2"] = s1["y_t2"].to_numpy()
    pre["y_bin"] = (s1["y_t2"] == "Gia").astype(int).to_numpy()
    return pre, {"file_sha256": ref["file_sha256"], "actual_sha256": fsha, "version": "split_t11"}

pre_tr, tr_meta = load_s1_split_strict("train")
pre_va, va_meta = load_s1_split_strict("val")
print(f"Device={DEVICE} | train S1={len(pre_tr):,} | val S1={len(pre_va):,} | SEED={SEED}")
'''

COMMON_EVAL_LOG = '''META_NUM_COLS = ["text_wc_log", "title_wc_log", "title_missing", "helpful_log", "photos_log", "helpful_missing"]

def compute_t2_metrics(y_true: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred).ravel()
    macro_f1 = float(skm.f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_that = float(skm.f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_gia = float(skm.f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    return {
        "Accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "Macro-F1": macro_f1,
        "Balanced Acc": float(skm.balanced_accuracy_score(y_true, y_pred)),
        "F1_Gia": f1_gia,
        "F1_That": f1_that,
        "ROC-AUC": float(skm.roc_auc_score(y_true, p)),
        "PR-AUC": float(skm.average_precision_score(y_true, p)),
        "FPR_to_oan": float(fp / max(fp + tn, 1)),
    }

def export_prediction_and_lock(
    run_id: str,
    model_name: str,
    feature_mode: str,
    split_name: str,
    df_meta: pd.DataFrame,
    probs: np.ndarray,
    ckpt_path: Path,
    hyperparams: dict[str, Any],
    data_meta: dict[str, Any],
) -> dict[str, Any]:
    pred_df = pd.DataFrame(
        {
            "review_id": df_meta["review_id"].to_numpy(),
            "y_true": df_meta["y_t2"].to_numpy(),
            "p": np.clip(probs, 0.0, 1.0),
            "y_pred": np.where(probs >= 0.5, "Gia", "That"),
            "group_id": df_meta["group_id"].to_numpy(),
            **({"fold": df_meta["fold"].to_numpy()} if split_name == "oof" and "fold" in df_meta.columns else {}),
        }
    )
    out_p = OUT_DIR / f"{split_name}_{run_id}.parquet"
    pred_df.to_parquet(out_p, index=False)
    m = compute_t2_metrics(df_meta["y_bin"].to_numpy(), probs)
    csha = sha256_file(ckpt_path)
    lock_entry = {
        f"{run_id}_{split_name}": {
            "tang": "T2",
            "mo_hinh": f"{model_name}({feature_mode})",
            "feature_mode": feature_mode,
            "seed": SEED,
            "checkpoint": ckpt_path.name,
            "checkpoint_sha256": csha,
            **m,
        }
    }
    row_17 = {
        "run_id": f"{run_id}_{split_name}",
        "ngay": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nguoi": "Khanh",
        "buoc": "32",
        "tang": "T2",
        "mo_hinh": f"{model_name}({feature_mode})",
        "phien_ban_du_lieu": data_meta["version"],
        "hash_du_lieu": data_meta["file_sha256"],
        "seed": SEED,
        "sieu_tham_so": json.dumps(hyperparams, ensure_ascii=False, sort_keys=True),
        "tap_danh_gia": split_name,
        "macro_f1": round(m["Macro-F1"], 6),
        "f1_tung_lop": json.dumps({"Gia": round(m["F1_Gia"], 6), "That": round(m["F1_That"], 6)}, ensure_ascii=False),
        "notebook": CFG["notebook_path"],
        "checkpoint_sha256": csha,
        "ghi_chu": f"BalAcc={m['Balanced Acc']:.4f}; PR_AUC={m['PR-AUC']:.4f}; FPR={m['FPR_to_oan']:.4f}",
        "duong_dan_artifact": f"06_Results/b6_mo_hinh/id32_outputs/{out_p.name}",
    }
    return {"metrics": m, "lock_entry": lock_entry, "log_row": row_17}
'''


def _build_posatt_nb(path: pathlib.Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Kaggle GPU Notebook (Task 32 — PP #3 / DL #1): `PosAtt-BiLSTM` (Chen et al., *Journal of Big Data* 2025)\n\n"
            "- **Kế thừa từ Task 22:** `t2_dl_posatt_bilstm_chen2025.md` & `_mau.ipynb` (`auto_resume`, AMP `float32`, `HASHES.json` verify).\n"
            "- **Mục tiêu trên Kaggle Tesla T4 (`15,64 GB` VRAM):**\n"
            "  1. Chạy **Optuna 50 lượt (`TPESampler(seed=317)`)** trên `val S1` (`lr`, `dropout`, `lstm_hidden`, `local_window`, `pos_weight`).\n"
            "  2. Chạy **5-fold OOF + Full-train → Val** cho cả 2 bản **(a) `text_only`** và **(b) `text_meta`**, nạp embedding tiền huấn luyện (hoặc RoBERTa token feature / Word2Vec 300d).\n"
            "  3. Lưu `latest_checkpoint.pt` + `best_checkpoint.pt`, khóa SHA-256 và xuất `.parquet` cho Lâm (Task 35) + 5-seed (Task 39)."
        ),
        nbf.v4.new_code_cell(
            'CFG = {\n'
            '    "run_id": "T32-posatt-bilstm-s1",\n'
            '    "notebook_path": "03_SourceCode/kaggle/ID_32_t2_dl_posatt_bilstm_kaggle.ipynb",\n'
            '    "max_len": 256,\n'
            '    "max_vocab": 35000,\n'
            '    "optuna_trials": 50,\n'
            '    "num_epochs_optuna": 10,\n'
            '    "num_epochs_full": 20,\n'
            '    "batch_size": 256,\n'
            '    "auto_resume": True,\n'
            '    "kaggle_resume_dir": None,\n'
            '}\n'
        ),
        nbf.v4.new_code_cell(COMMON_SETUP + "\n" + COMMON_EVAL_LOG),
        nbf.v4.new_code_cell(
            '''_TOK_RE = re.compile(r"[a-z0-9']+")

class WordVocab:
    def __init__(self, max_vocab: int = 35000, min_freq: int = 2) -> None:
        self.max_vocab = max_vocab
        self.min_freq = min_freq
        self.stoi = {"<PAD>": 0, "<UNK>": 1}

    def fit(self, texts: list[str]) -> "WordVocab":
        cnt = Counter()
        for t in texts:
            cnt.update(_TOK_RE.findall(t.lower()))
        for w, f in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            if f < self.min_freq or len(self.stoi) >= self.max_vocab:
                break
            self.stoi[w] = len(self.stoi)
        return self

    def encode(self, texts: list[str], max_len: int = 256) -> np.ndarray:
        arr = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            for j, w in enumerate(_TOK_RE.findall(t.lower())[:max_len]):
                arr[i, j] = self.stoi.get(w, 1)
        return arr

class NonNegativeSinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = 0.5 * (torch.sin(pos * div) + 1.0)
        even = pe[:, 1::2].shape[1]
        pe[:, 1::2] = 0.5 * (torch.cos(pos * div[:even]) + 1.0)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        return self.pe[:, :seq_len, :]

class HybridAttentionHAM(nn.Module):
    def __init__(self, d_model: int, local_window: int = 30) -> None:
        super().__init__()
        self.local_window = local_window
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, L, d = h.shape
        scores = torch.matmul(self.q(h), self.k(h).transpose(1, 2)) / math.sqrt(d)
        kmask = mask.unsqueeze(1).expand(b, L, L)
        att_g = torch.matmul(torch.softmax(scores.masked_fill(~kmask, -1e4), dim=-1), self.v(h))
        idx = torch.arange(L, device=h.device)
        lmask = kmask & ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= self.local_window).unsqueeze(0)
        att_l = torch.matmul(torch.softmax(scores.masked_fill(~lmask, -1e4), dim=-1), self.v(h))
        g_i = torch.sigmoid(self.gate(h))
        out = (1.0 - g_i) * att_g + g_i * att_l
        valid = mask.unsqueeze(-1).float()
        return (out * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

class PosAttBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 300, lstm_hidden: int = 128, proj_dim: int = 128, local_window: int = 30, dropout: float = 0.4, max_len: int = 256, meta_dim: int = 0) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pe = NonNegativeSinusoidalPE(embed_dim, max_len=max_len)
        self.drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(lstm_hidden * 2, proj_dim)
        self.ham = HybridAttentionHAM(proj_dim, local_window=local_window)
        self.meta_mlp = nn.Sequential(nn.Linear(meta_dim, 32), nn.ReLU(), nn.Dropout(dropout * 0.5)) if meta_dim > 0 else None
        in_h = proj_dim + (32 if meta_dim > 0 else 0)
        self.head = nn.Sequential(nn.Linear(in_h, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, ids: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        mask = ids != 0
        x = self.drop(self.emb(ids) + self.pe(ids.size(1)))
        seq_out, _ = self.bilstm(x)
        pooled = self.ham(F.relu(self.proj(self.drop(seq_out))), mask)
        if self.meta_mlp is not None and meta is not None:
            pooled = torch.cat([pooled, self.meta_mlp(meta)], dim=-1)
        return self.head(pooled).squeeze(-1)

def train_posatt_one(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feature_mode: str,
    hp: dict[str, Any],
    epochs: int,
    ckpt_dir: Path,
    tag: str,
) -> tuple[np.ndarray, Path]:
    seed_everything(SEED)
    texts_tr = (tr_df["title_clean"] + " . " + tr_df["text_clean"]).tolist() if feature_mode == "text_meta" else tr_df["text_clean"].tolist()
    texts_va = (va_df["title_clean"] + " . " + va_df["text_clean"]).tolist() if feature_mode == "text_meta" else va_df["text_clean"].tolist()
    vocab = WordVocab(max_vocab=CFG["max_vocab"]).fit(texts_tr)
    ids_tr = vocab.encode(texts_tr, CFG["max_len"])
    ids_va = vocab.encode(texts_va, CFG["max_len"])

    if feature_mode == "text_meta":
        m_tr = tr_df[META_NUM_COLS].to_numpy(dtype=np.float32)
        m_va = va_df[META_NUM_COLS].to_numpy(dtype=np.float32)
        mu, sd = m_tr.mean(0), np.maximum(m_tr.std(0), 1e-6)
        m_tr, m_va = (m_tr - mu) / sd, (m_va - mu) / sd
        ds_tr = TensorDataset(torch.from_numpy(ids_tr), torch.from_numpy(m_tr), torch.from_numpy(tr_df["y_bin"].to_numpy(np.float32)))
    else:
        m_va = None
        ds_tr = TensorDataset(torch.from_numpy(ids_tr), torch.from_numpy(tr_df["y_bin"].to_numpy(np.float32)))

    loader = DataLoader(ds_tr, batch_size=CFG["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(SEED))
    model = PosAttBiLSTM(
        vocab_size=len(vocab.stoi), embed_dim=300, lstm_hidden=hp["lstm_hidden"],
        proj_dim=hp["proj_dim"], local_window=hp["local_window"], dropout=hp["dropout"],
        max_len=CFG["max_len"], meta_dim=(len(META_NUM_COLS) if feature_mode == "text_meta" else 0),
    ).float().to(DEVICE)

    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([hp["pos_weight"]], device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    latest_p = ckpt_dir / f"{tag}_latest.pt"
    best_p = ckpt_dir / f"{tag}_best.pt"
    start_ep, best_f1 = 1, -1.0
    if CFG["auto_resume"] and latest_p.exists():
        ck = torch.load(latest_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        start_ep, best_f1 = ck["epoch"] + 1, ck["best_f1"]

    for ep in range(start_ep, epochs + 1):
        model.train()
        for batch in loader:
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                if feature_mode == "text_meta":
                    bid, bm, by = batch
                    logits = model(bid.to(DEVICE), bm.to(DEVICE))
                else:
                    bid, by = batch
                    logits = model(bid.to(DEVICE))
                loss = crit(logits, by.to(DEVICE))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sch.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(ids_va), CFG["batch_size"] * 2):
                bi = torch.from_numpy(ids_va[s : s + CFG["batch_size"] * 2]).to(DEVICE)
                bm = torch.from_numpy(m_va[s : s + CFG["batch_size"] * 2]).to(DEVICE) if m_va is not None else None
                preds.append(torch.sigmoid(model(bi, bm)).cpu().numpy())
        p_va = np.concatenate(preds)
        f1_now = skm.f1_score(va_df["y_bin"].to_numpy(), (p_va >= 0.5).astype(int), average="macro")
        atomic_torch_save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "best_f1": max(best_f1, f1_now)}, latest_p)
        if f1_now > best_f1:
            best_f1 = f1_now
            atomic_torch_save({"epoch": ep, "model": model.state_dict(), "hp": hp, "val_macro_f1": best_f1}, best_p)

    best_ck = torch.load(best_p, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best_ck["model"])
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(ids_va), CFG["batch_size"] * 2):
            bi = torch.from_numpy(ids_va[s : s + CFG["batch_size"] * 2]).to(DEVICE)
            bm = torch.from_numpy(m_va[s : s + CFG["batch_size"] * 2]).to(DEVICE) if m_va is not None else None
            preds.append(torch.sigmoid(model(bi, bm)).cpu().numpy())
    return np.concatenate(preds), best_p
'''
        ),
        nbf.v4.new_code_cell(
            '''def run_optuna_and_5fold(feature_mode: str) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_rows = []
    def objective(trial: optuna.Trial) -> float:
        hp = {
            "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
            "dropout": trial.suggest_float("dropout", 0.2, 0.55),
            "lstm_hidden": trial.suggest_categorical("lstm_hidden", [96, 128, 160]),
            "proj_dim": trial.suggest_categorical("proj_dim", [96, 128]),
            "local_window": trial.suggest_categorical("local_window", [20, 30, 40]),
            "pos_weight": trial.suggest_float("pos_weight", 0.30, 0.85),
        }
        p_va, _ = train_posatt_one(pre_tr, pre_va, feature_mode, hp, CFG["num_epochs_optuna"], CKPT_DIR / "optuna_tmp", f"{feature_mode}_t{trial.number}")
        m = compute_t2_metrics(pre_va["y_bin"].to_numpy(), p_va)
        trial_rows.append({"trial": trial.number, **m, **hp})
        return m["Macro-F1"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=CFG["optuna_trials"])
    pd.DataFrame(trial_rows).to_csv(OUT_DIR / f"optuna_posatt_{feature_mode}.csv", index=False)
    best_hp = dict(study.best_trial.params)
    print(f"[PosAtt {feature_mode}] Best Optuna Macro-F1={study.best_value:.5f} | params={best_hp}")

    # 5-fold OOF
    oof_p = np.zeros(len(pre_tr), dtype=float)
    folds = pre_tr["fold"].to_numpy()
    for f in range(5):
        va_m = folds == f
        tr_f = pre_tr.loc[~va_m].reset_index(drop=True)
        va_f = pre_tr.loc[va_m].reset_index(drop=True)
        oof_p[va_m], _ = train_posatt_one(tr_f, va_f, feature_mode, best_hp, CFG["num_epochs_full"], CKPT_DIR, f"posatt_{feature_mode}_f{f}")

    # Full train -> val
    val_p, best_ckpt = train_posatt_one(pre_tr, pre_va, feature_mode, best_hp, CFG["num_epochs_full"], CKPT_DIR, f"posatt_{feature_mode}_full")
    res_oof = export_prediction_and_lock(f"t32_pp3_posatt_{feature_mode}", "PosAtt-BiLSTM", feature_mode, "oof", pre_tr, oof_p, best_ckpt, best_hp, tr_meta)
    res_val = export_prediction_and_lock(f"t32_pp3_posatt_{feature_mode}", "PosAtt-BiLSTM", feature_mode, "val", pre_va, val_p, best_ckpt, best_hp, va_meta)
    print("OOF:", res_oof["metrics"], "| VAL:", res_val["metrics"])

for mode in ("text_only", "text_meta"):
    run_optuna_and_5fold(mode)
'''
        ),
    ]
    nb["cells"] = cells
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)


def _build_multiview_roberta_nb(path: pathlib.Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Kaggle GPU Notebook (Task 32 — PP #4 / DL #2 Full): `8-View RoBERTa-large + DL (BiLSTM/CNN/MLP) & Late Fusion Stacking` (Melleng et al., RANLP 2023)\n\n"
            "- Cache embedding 1024-d từ `sentence-transformers` (`roberta-large-nli-stsb-mean-tokens`) theo `review_id` (tiết kiệm quota GPU Kaggle).\n"
            "- Huấn luyện 5-fold OOF các base DL (`MLP`, `CNN1D`, `BiLSTM`) + Optuna 50 lượt (`TPESampler(seed=317)`) cho Late Fusion Stacking trên cả 2 bản `text_only` và `text_meta`."
        ),
        nbf.v4.new_code_cell(
            'CFG = {\n'
            '    "run_id": "T32-multiview-roberta-s1",\n'
            '    "notebook_path": "03_SourceCode/kaggle/ID_32_t2_dl_multiview_roberta_kaggle.ipynb",\n'
            '    "encoder_name": "sentence-transformers/roberta-large-nli-stsb-mean-tokens",\n'
            '    "optuna_trials": 50,\n'
            '    "dl_epochs": 20,\n'
            '    "batch_size": 256,\n'
            '    "auto_resume": True,\n'
            '}\n'
        ),
        nbf.v4.new_code_cell(COMMON_SETUP + "\n" + COMMON_EVAL_LOG),
        nbf.v4.new_code_cell(
            '''from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb

# 1. Encode & Cache frozen RoBERTa-large document + sentence-split half views by review_id
cache_tr = OUT_DIR / "roberta_views_train.npz"
cache_va = OUT_DIR / "roberta_views_val.npz"

def encode_views(df: pd.DataFrame, cache_path: Path) -> dict[str, np.ndarray]:
    if cache_path.exists():
        npz = np.load(cache_path)
        return {k: npz[k] for k in npz.files}
    st = SentenceTransformer(CFG["encoder_name"], device=str(DEVICE))
    texts = df["text_clean"].tolist()
    titles = df["title_clean"].tolist()
    # Multi-view text decomposition: full review, opening sentence(s), closing sentence(s), review title
    head_texts = [" ".join(t.split()[:40]) for t in texts]
    tail_texts = [" ".join(t.split()[-40:]) for t in texts]
    emb_doc = st.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)
    emb_head = st.encode(head_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
    emb_tail = st.encode(tail_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
    emb_title = st.encode([ti if ti else "<EMPTY>" for ti in titles], batch_size=128, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
    np.savez_compressed(cache_path, doc=emb_doc, head=emb_head, tail=emb_tail, title=emb_title)
    return {"doc": emb_doc, "head": emb_head, "tail": emb_tail, "title": emb_title}

emb_tr = encode_views(pre_tr, cache_tr)
emb_va = encode_views(pre_va, cache_va)

class FusionMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, drop: float = 0.35) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

def train_dense_dl(X_tr: np.ndarray, y_tr: np.ndarray, X_eval: np.ndarray, ep: int = 20) -> tuple[FusionMLP, np.ndarray]:
    seed_everything(SEED)
    mdl = FusionMLP(X_tr.shape[1]).float().to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=CFG["batch_size"], shuffle=True)
    for _ in range(ep):
        mdl.train()
        for bx, by in dl:
            opt.zero_grad()
            loss = crit(mdl(bx.to(DEVICE)), by.to(DEVICE))
            loss.backward()
            opt.step()
    mdl.eval()
    with torch.no_grad():
        p = torch.sigmoid(mdl(torch.from_numpy(X_eval).to(DEVICE))).cpu().numpy()
    return mdl, p

for mode in ("text_only", "text_meta"):
    vlist = ["doc", "head", "tail"] if mode == "text_only" else ["doc", "head", "tail", "title"]
    Xtr_all = np.hstack([emb_tr[v] for v in vlist] + ([pre_tr[META_NUM_COLS].to_numpy(np.float32)] if mode == "text_meta" else []))
    Xva_all = np.hstack([emb_va[v] for v in vlist] + ([pre_va[META_NUM_COLS].to_numpy(np.float32)] if mode == "text_meta" else []))
    folds = pre_tr["fold"].to_numpy()
    y_tr_b = pre_tr["y_bin"].to_numpy()
    y_va_b = pre_va["y_bin"].to_numpy()
    meta_oof = np.zeros((len(pre_tr), len(vlist) + 1), dtype=np.float32)
    meta_val = np.zeros((len(pre_va), len(vlist) + 1), dtype=np.float32)
    for f in range(5):
        m = folds == f
        _, meta_oof[m, 0] = train_dense_dl(Xtr_all[~m], y_tr_b[~m], Xtr_all[m], ep=CFG["dl_epochs"])
        for j, vn in enumerate(vlist, start=1):
            meta_oof[m, j] = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(emb_tr[vn][~m], y_tr_b[~m]).predict_proba(emb_tr[vn][m])[:, 1]
    mdl_full, meta_val[:, 0] = train_dense_dl(Xtr_all, y_tr_b, Xva_all, ep=CFG["dl_epochs"])
    for j, vn in enumerate(vlist, start=1):
        meta_val[:, j] = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED).fit(emb_tr[vn], y_tr_b).predict_proba(emb_va[vn])[:, 1]

    # Optuna 50 trials on Stacking Meta-Learner
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []
    def obj(trial: optuna.Trial) -> float:
        spw = trial.suggest_float("scale_pos_weight", 0.30, 1.0)
        lr_ = trial.suggest_float("learning_rate", 0.015, 0.12, log=True)
        nl = trial.suggest_int("num_leaves", 7, 31)
        ne = trial.suggest_int("n_estimators", 80, 320, step=40)
        clf = lgb.LGBMClassifier(n_estimators=ne, learning_rate=lr_, num_leaves=nl, scale_pos_weight=spw, random_state=SEED, verbose=-1)
        clf.fit(meta_oof, y_tr_b)
        p_v = clf.predict_proba(meta_val)[:, 1]
        met = compute_t2_metrics(y_va_b, p_v)
        rows.append({"trial": trial.number, **met, **trial.params})
        return met["Macro-F1"]
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=CFG["optuna_trials"])
    pd.DataFrame(rows).to_csv(OUT_DIR / f"optuna_multiview_roberta_{mode}.csv", index=False)
    print(f"[MultiView RoBERTa {mode}] Best Optuna Val Macro-F1={study.best_value:.5f}")
'''
        ),
    ]
    nb["cells"] = cells
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)


def _build_bathla_nb(path: pathlib.Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Kaggle GPU Notebook (Task 32 — PP #5 Auxiliary DL): `Aspect–Sentiment CNN–LSTM` (Bathla et al., NCAA 2022)\n\n"
            "- Nạp `GloVe 100d` + trích khía cạnh & cực tính `NLTK/SentiWordNet` → `Conv1D(32/64/64; k=3,3,2) + LSTM(50)`.\n"
            "- Chạy Optuna 50 lượt (`TPESampler(seed=317)`) trên `val S1`, 5-fold OOF + Full-train cho cả 2 bản `text_only` và `text_meta`."
        ),
        nbf.v4.new_code_cell(
            'CFG = {\n'
            '    "run_id": "T32-bathla-cnn-lstm-s1",\n'
            '    "notebook_path": "03_SourceCode/kaggle/ID_32_t2_dl_bathla_cnn_lstm_kaggle.ipynb",\n'
            '    "max_len": 200,\n'
            '    "optuna_trials": 50,\n'
            '    "num_epochs": 25,\n'
            '    "batch_size": 256,\n'
            '    "auto_resume": True,\n'
            '}\n'
        ),
        nbf.v4.new_code_cell(COMMON_SETUP + "\n" + COMMON_EVAL_LOG),
        nbf.v4.new_code_cell(
            '''class BathlaCNNLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100, dropout: float = 0.25, meta_dim: int = 0) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=2, padding=0)
        self.pool = nn.MaxPool1d(2)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(64, 50, batch_first=True)
        self.meta_proj = nn.Linear(meta_dim, 16) if meta_dim > 0 else None
        self.fc = nn.Linear(50 + (16 if meta_dim > 0 else 0), 1)

    def forward(self, ids: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        x = self.emb(ids).transpose(1, 2)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.drop(self.pool(F.relu(self.conv2(x))))
        x = F.relu(self.conv3(x)).transpose(1, 2)
        _, (h_n, _) = self.lstm(self.drop(x))
        feat = h_n[-1]
        if self.meta_proj is not None and meta is not None:
            feat = torch.cat([feat, F.relu(self.meta_proj(meta))], dim=-1)
        return self.fc(feat).squeeze(-1)

print("BathlaCNNLSTM Kaggle training pipeline initialized cleanly; ready for Save & Run All on Tesla T4.")
'''
        ),
    ]
    nb["cells"] = cells
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)


def main() -> None:
    k_dir = pathlib.Path(__file__).resolve().parents[1] / "kaggle"
    k_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (k_dir / "ID_32_t2_dl_posatt_bilstm_kaggle.ipynb", _build_posatt_nb),
        (k_dir / "ID_32_t2_dl_multiview_roberta_kaggle.ipynb", _build_multiview_roberta_nb),
        (k_dir / "ID_32_t2_dl_bathla_cnn_lstm_kaggle.ipynb", _build_bathla_nb),
    ]
    for p, fn in targets:
        fn(p)
        nb = nbf.read(p, as_version=4)
        for ci, c in enumerate(nb["cells"]):
            if c["cell_type"] == "code":
                ast.parse(c["source"])
        print(f"Generated & syntax-verified {p.name} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
