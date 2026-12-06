"""Task 31 (bản v1): ứng viên làm giàu thuần văn bản U2 (tạm), U3, U4 (ngang), U5 (dọc) và các cổng G1, G2, G4 (PSI).

Theo PRE_REGISTRATION §3.1 bản v1: không dùng ``rating``, ``review_title``, ``product_id``/``asin``, metadata.
U1 (E_Nhóm) đọc thẳng ``cluster_oof.parquet`` của task 29; U2 ở đây là bản tạm, bản chính thức do Kiệt làm ở task 30.
Mọi hàm nhận DataFrame theo schema ``04_Data/processed/v1_*`` và không mở test; dùng lại được để chấm test sau.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_WORD = re.compile(r"[A-Za-z']+")
_SENT = re.compile(r"(?<=[.!?])\s+")
_VOWELS = re.compile(r"[aeiouy]+")
FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves", "i'm", "i've", "i'd", "i'll"}
SUPERLATIVE = {"best", "worst", "most", "least", "greatest", "perfect", "amazing", "awesome", "excellent",
               "terrible", "horrible", "ever"}


# ----------------------------------------------------------------------------- U3: phong cách
def _syllables(word: str) -> int:
    w = word.lower().strip("'")
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(n, 1)


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT.split(str(text or "").strip())]
    return [s for s in parts if s]


def stylometry(texts: pd.Series) -> pd.DataFrame:
    """Chỉ số phong cách tính tay (không cần textstat/punkt): Flesch, TTR, tỷ lệ từ dừng, độ dài câu/từ."""
    rows = []
    for t in texts.fillna("").astype(str):
        words = _WORD.findall(t)
        nw, ns = len(words), max(len(split_sentences(t)), 1)
        if nw == 0:
            rows.append((np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        low = [w.lower() for w in words]
        syl = sum(_syllables(w) for w in words)
        flesch = 206.835 - 1.015 * nw / ns - 84.6 * syl / nw
        rows.append((flesch, len(set(low)) / nw, sum(w in ENGLISH_STOP_WORDS for w in low) / nw,
                     nw / ns, sum(len(w) for w in words) / nw))
    return pd.DataFrame(rows, index=texts.index,
                        columns=["sty_flesch", "sty_ttr", "sty_stop_ratio", "sty_sent_len", "sty_word_len"])


def gltr_features(texts: pd.Series, model, tok, device: str, batch_size: int = 32,
                  max_len: int = 512) -> pd.DataFrame:
    """Hạng token theo GPT-2 (GLTR, Gehrmann et al. 2019) và log-perplexity.

    Cột: tỷ lệ token có hạng < 10, 10–99, 100–999, ≥ 1000; log_ppl = -mean log p(token).
    """
    import torch

    texts = texts.fillna("").astype(str)
    order = np.argsort(texts.str.len().to_numpy(), kind="stable")
    out = np.full((len(texts), 5), np.nan)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.eval()
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = tok([tok.bos_token + texts.iloc[i] for i in idx], return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len).to(device)
            logits = model(**enc).logits[:, :-1]
            target = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].bool()
            tgt_logit = logits.gather(-1, target[..., None])
            rank = (logits > tgt_logit).sum(-1)
            logp = tgt_logit[..., 0] - torch.logsumexp(logits, -1)
            for j, i in enumerate(idx):
                m = mask[j]
                n = int(m.sum())
                if n == 0:
                    continue
                r = rank[j][m]
                out[i] = [(r < 10).sum().item() / n, ((r >= 10) & (r < 100)).sum().item() / n,
                          ((r >= 100) & (r < 1000)).sum().item() / n, (r >= 1000).sum().item() / n,
                          float(-logp[j][m].mean())]
    return pd.DataFrame(out, index=texts.index,
                        columns=["lm_top10", "lm_top100", "lm_top1000", "lm_rest", "lm_log_ppl"])


def strip_final_punct(texts: pd.Series) -> pd.Series:
    """Ablation U3 (PRE_REG §3.1): bỏ chuỗi dấu câu và khoảng trắng ở cuối văn bản."""
    return texts.fillna("").astype(str).str.replace(r"[\s.!?,;:'\"\)\]]+$", "", regex=True)


# ----------------------------------------------------------------------------- U4: ngữ nghĩa, ngữ cảnh S1
def entity_key(entity: pd.Series, fallback: pd.Series) -> np.ndarray:
    """Khoá thực thể để loại láng giềng cùng thực thể; ``entity`` thiếu (bác sĩ, nhà hàng của Deception)
    thay bằng khoá riêng từng dòng, để các dòng thiếu không bị coi là cùng một thực thể."""
    e = entity.astype("string")
    fb = "__row__" + fallback.astype(str)
    return e.where(e.notna() & (e.str.strip() != ""), fb).astype(str).to_numpy()


def max_sim_other_entity(q_emb: np.ndarray, q_prod: np.ndarray, q_fold: np.ndarray | None,
                         p_emb: np.ndarray, p_prod: np.ndarray, p_fold: np.ndarray,
                         chunk: int = 2048) -> np.ndarray:
    """Cosine lớn nhất tới review train khác thực thể (vector đã chuẩn hoá L2).

    ``q_fold`` khác None (dòng train): láng giềng chỉ lấy từ fold khác, giống chấm val bằng toàn train;
    group_id nằm trọn trong một fold nên loại fold cũng loại cùng group. Truyền khoá từ ``entity_key``.
    """
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    P = torch.as_tensor(p_emb, dtype=torch.float32, device=dev)
    pp = pd.Series(p_prod).astype(str)
    codes = {v: k for k, v in enumerate(pd.unique(pd.concat([pp, pd.Series(q_prod).astype(str)])))}
    P_prod = torch.as_tensor(pp.map(codes).to_numpy(), device=dev)
    P_fold = torch.as_tensor(np.asarray(p_fold), device=dev)
    Q_prod_all = pd.Series(q_prod).astype(str).map(codes).to_numpy()
    res = np.empty(len(q_emb), dtype=np.float32)
    for s in range(0, len(q_emb), chunk):
        Q = torch.as_tensor(q_emb[s:s + chunk], dtype=torch.float32, device=dev)
        sim = Q @ P.T
        bad = torch.as_tensor(Q_prod_all[s:s + chunk], device=dev)[:, None] == P_prod[None, :]
        if q_fold is not None:
            bad |= torch.as_tensor(np.asarray(q_fold[s:s + chunk]), device=dev)[:, None] == P_fold[None, :]
        sim[bad] = -2.0
        res[s:s + chunk] = sim.max(1).values.cpu().numpy()
    return res


max_sim_other_product = max_sim_other_entity  # tên cũ (v0), giữ để notebook v0 còn chạy được


# ----------------------------------------------------------------------------- U2 (tạm): hồi quy cực tính
def polarity_regression(fit_text: pd.Series, fit_pol: pd.Series, pred_text: pd.Series, seed: int = 317) -> pd.DataFrame:
    """U2 theo PRE_REG §3.1: TF-IDF + LR dự đoán ``polarity`` (đích, không làm đầu vào) từ văn bản đã chuẩn hoá.

    Trả ``pol_hat`` = P(pos) và ``pol_bat_dinh`` = 1 - |2·pol_hat - 1| (gần 1 khi mô hình không chắc cực tính).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      LogisticRegression(C=1.0, max_iter=1000, random_state=seed))
    m.fit(fit_text, (fit_pol.astype(str) == "pos").astype(int))
    p = m.predict_proba(pred_text)[:, 1]
    return pd.DataFrame({"pol_hat": p, "pol_bat_dinh": 1 - np.abs(2 * p - 1)}, index=pred_text.index)


def psycholinguistic(texts: pd.Series, vader=None) -> pd.DataFrame:
    rows = []
    for t in texts.fillna("").astype(str):
        low = [w.lower() for w in _WORD.findall(t)]
        n = max(len(low), 1)
        v = vader.polarity_scores(t) if vader is not None else {"compound": np.nan, "pos": np.nan, "neg": np.nan}
        rows.append((sum(w in FIRST_PERSON for w in low) / n, t.count("!") / n,
                     sum(w in SUPERLATIVE or (w.endswith("est") and len(w) > 5) for w in low) / n,
                     v["compound"], v["pos"], v["neg"]))
    return pd.DataFrame(rows, index=texts.index, columns=["psy_first_person", "psy_exclaim", "psy_superlative",
                                                          "vader_compound", "vader_pos", "vader_neg"])


# ----------------------------------------------------------------------------- U5: tăng cường dọc
def _synonyms(word: str) -> list[str]:
    from nltk.corpus import wordnet

    out = {l.name().replace("_", " ").lower() for s in wordnet.synsets(word) for l in s.lemmas()}
    out.discard(word.lower())
    return sorted(w for w in out if w.replace(" ", "").isalpha())


def eda_augment(text: str, alpha: float, rng: np.random.Generator) -> str:
    """EDA (Wei & Zou 2019), 1 bản/dòng: chọn ngẫu nhiên 1 trong 4 phép SR/RI/RS/RD, n = max(1, alpha·len)."""
    words = str(text).split()
    if len(words) < 2:
        return str(text)
    n = max(1, int(alpha * len(words)))
    op = rng.choice(["sr", "ri", "rs", "rd"])
    w = words.copy()
    cand = [i for i, x in enumerate(w) if x.lower().strip(".,!?") not in ENGLISH_STOP_WORDS and x.isalpha()]
    if op == "sr":
        for i in rng.permutation(cand)[:n * 3]:
            syn = _synonyms(w[i])
            if syn:
                w[i] = syn[rng.integers(len(syn))]
                n -= 1
            if n == 0:
                break
    elif op == "ri":
        for _ in range(n):
            if not cand:
                break
            syn = _synonyms(w[cand[rng.integers(len(cand))]])
            if syn:
                w.insert(int(rng.integers(len(w) + 1)), syn[rng.integers(len(syn))])
    elif op == "rs":
        for _ in range(n):
            a, b = rng.integers(len(w), size=2)
            w[a], w[b] = w[b], w[a]
    else:
        keep = [x for x in w if rng.random() > alpha]
        w = keep if keep else [w[rng.integers(len(w))]]
    return " ".join(w)


def back_translate(texts: pd.Series, fwd, bwd, device: str, batch_size: int = 64,
                   max_new_tokens: int = 256) -> pd.Series:
    """en -> de -> en bằng MarianMT; dịch theo câu rồi ghép lại (Marian cắt ~512 token)."""
    import torch

    sents, owner = [], []
    for k, t in enumerate(texts.fillna("").astype(str)):
        for s in split_sentences(t) or [t]:
            sents.append(s)
            owner.append(k)

    def run(pair, xs):
        tok, model = pair
        model.eval()
        res = [None] * len(xs)
        order = np.argsort([len(x) for x in xs], kind="stable")
        with torch.no_grad():
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                enc = tok([xs[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                          max_length=512).to(device)
                gen = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens)
                for i, o in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                    res[i] = o
        return res

    back = run(bwd, run(fwd, sents))
    joined = [[] for _ in range(len(texts))]
    for k, s in zip(owner, back):
        joined[k].append(s)
    return pd.Series([" ".join(x) for x in joined], index=texts.index)


def g2_gate(sim: np.ndarray, pred_orig: np.ndarray, pred_aug: np.ndarray, pai_orig: np.ndarray,
            pai_aug: np.ndarray, same_text: np.ndarray, sim_min: float = 0.85, delta: float = 0.05) -> pd.Series:
    """Lý do loại theo cổng G2 (PRE_REGISTRATION §3.2); chuỗi rỗng = qua cổng."""
    reasons = []
    for s, a, b, p0, p1, same in zip(sim, pred_orig, pred_aug, pai_orig, pai_aug, same_text):
        r = []
        if same:
            r.append("trung_nguyen_van")
        if s < sim_min:
            r.append("sbert_duoi_nguong")
        if a != b:
            r.append("lat_nhan_t2")
        if p1 - p0 > delta:
            r.append("p_ai_tang_qua_delta")
        reasons.append(";".join(r))
    return pd.Series(reasons)


# ----------------------------------------------------------------------------- G1, G4
def probe_auc(X: pd.DataFrame, y: np.ndarray, folds: np.ndarray, seed: int = 317) -> float:
    """G1: LR 5-fold OOF chỉ trên các đặc trưng mới; trả về ROC-AUC của probe (NaN điền 0 + cờ không thêm)."""
    Xv = X.astype(float).fillna(0.0).to_numpy()
    y = np.asarray(y)
    score = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
        m.fit(Xv[tr], y[tr])
        score[te] = m.predict_proba(Xv[te])[:, 1]
    return float(roc_auc_score(y, score))


def probe_auc_multiclass(X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = 317) -> float:
    """G1 cho đích nhiều lớp (``entity``): LR OOF, chia ``StratifiedKFold`` theo dòng (không theo ``fold``,
    vì mỗi khách sạn OpSpam nằm trọn một fold nên probe chia theo fold không bao giờ thấy lớp cần đoán).
    Trả AUC một-chọi-phần-còn-lại trung bình macro."""
    from sklearn.model_selection import StratifiedKFold

    Xv = X.astype(float).fillna(0.0).to_numpy()
    y = np.asarray(y).astype(str)
    classes = np.unique(y)
    score = np.zeros((len(y), len(classes)))
    for tr, te in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(Xv, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
        m.fit(Xv[tr], y[tr])
        score[np.ix_(te, np.searchsorted(classes, m.classes_))] = m.predict_proba(Xv[te])
    return float(roc_auc_score(y, score, multi_class="ovr", average="macro", labels=classes))
