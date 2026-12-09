"""Task 45 (v1 — Phan Hai): Phan tich loi tren tap val & Giai thich mo hinh
Tang 2 nhanh Transformer/LLM & Full Huong 2 (DeBERTa-v3, Qwen2.5-3B M0, H2-M1, H2-M2).

Nguyen tac bat bien:
- Chi doc tap `val` da khoa SHA-256 (`v1_opspam` S1 N=319, `v1_deception` N=566,
  `cross_domain` N=191); tuyet doi khong mo du lieu kiem thu cuoi.
- Phuong an B (100% CPU cuc bo):
  (1) Ma tran nham lan, giao thoa mo hinh, ho so 4 goc TP/FN/FP/TN (C7 §7.10b),
      lat cat da chieu (`polarity`, `entity`, `domain`, `writer_type`, `len_bin`,
      `polarity_x_len`) & hang doi vung xam A6.
  (2) Kiem dinh thu cong 50 mau duy nhat (25 `v1_opspam` + 25 `v1_deception`
      khong trung lap van ban, bao phu 100% loi con lai cua M2_cal).
  (3) Permutation Importance + 2 cot nhieu ngau nhien doi chung (C7 §7.10a, §4.7, §5.6)
      va tuong quan cong `g` cua Full Huong 2 (M1/M2).
  (4) Integrated Gradients (20 buoc) + Word Occlusion cuc bo chay truc tiep tren
      checkpoint `DeBERTa-v3-base` that (Task 40) tren CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from transformers import AutoConfig, AutoModelForSequenceClassification, DebertaV2Tokenizer

def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "03_SourceCode" / "src" / "eval").exists():
            return p
    return here.parents[2]


REPO_ROOT = _find_repo_root()
SOURCE_CODE = REPO_ROOT / "03_SourceCode"
if str(SOURCE_CODE) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE))

from src.eval import evaluate  # noqa: E402

EXPECTED_SHAS = {
    "op_val": "bf061ad1f0c898f096ec7a085724e716015bc334ffd3dbfe62cae37a87343033",
    "dec_val": "31021d0cef2836a0e105a4feac3fe1441ad0dda43808ab73f7ab619b8085f2e1",
}

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b|\$\d+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")

_FIRST_SG = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"}
_FIRST_PL = {"we", "us", "our", "ours", "ourselves", "we're", "we've", "we'd", "we'll"}
_THIRD_PR = {"he", "him", "his", "she", "her", "hers", "they", "them", "their", "theirs"}
_SPATIAL = {
    "location", "floor", "room", "rooms", "street", "walk", "walking", "near", "nearby",
    "block", "blocks", "view", "window", "elevator", "lobby", "bathroom", "bed", "beds",
    "pool", "corner", "across", "north", "south", "east", "west", "mile", "miles",
    "minutes", "downtown", "parking", "door", "hallway", "desk", "check", "bar", "table",
    "office", "waiting", "area", "building", "entrance", "upstairs", "downstairs",
}
_EXTRANEOUS = {
    "husband", "wife", "family", "vacation", "business", "trip", "wedding", "weekend",
    "anniversary", "conference", "convention", "boyfriend", "girlfriend", "friends",
    "kids", "children", "parents", "daughter", "son", "stay", "staying", "decided",
    "wanted", "planned", "visit", "visiting",
}
_SUPERLATIVE = {
    "amazing", "wonderful", "luxurious", "luxury", "best", "worst", "terrible", "horrible",
    "definitely", "never", "always", "absolutely", "completely", "extremely", "totally",
    "perfect", "fabulous", "fantastic", "awful", "disgusting", "unbelievable", "excellent",
    "superb", "outstanding", "finest", "greatest", "highly", "recommend",
}
_CONTRAST = {
    "but", "however", "although", "though", "yet", "despite", "except", "while",
    "whereas", "unfortunately", "nonetheless", "still", "instead", "otherwise",
}

PSYLING_COLS = [
    "rate_1st_sg", "rate_spatial", "rate_extraneous", "rate_superlative",
    "rate_digits", "rate_1st_pl", "rate_3rd_pr", "rate_contrast",
    "ttr", "log_avg_sent_len", "punct_excl_q_rate", "upper_word_rate",
]

# 50 mau duy nhat duoc doc thu cong tung van ban (25 v1_opspam + 25 v1_deception phi-OpSpam)
MANUAL_AUDIT_50: list[tuple[str, str, str, str]] = [
    # --- 25 v1_opspam (23/23 loi con lai cua M2_cal + 2 ca M0 loi duoc M2 sua dung) ---
    ("v1_opspam", "S1_neg_d_hilton_10", "FN_Concrete_Spatial_Fake",
     "Gia mao cai chi tiet khong gian & gia thuc te (1/2 mile, double vs king, surcharge), 0 ngoi 1, 0 tu tot bac -> ca 4 mo hinh deu bo sot (p_m0=0.001, p_m2=0.023)."),
    ("v1_opspam", "S1_pos_t_sofitel_1", "FP_PR_Like_Authentic",
     "Khach that di hoi cho viet giong bong bay kieu PR ('had the pleasure of staying with... above and beyond... my new home'), khong co chu so -> ca 4 mo hinh to oan."),
    ("v1_opspam", "S1_neg_t_monaco_6", "FP_Source_Polarity_Noise",
     "Nhieu nhan cuc tinh tu nguon goc Ott 2013: gan polarity=neg nhung noi dung khen 100% ('refreshing change... loved the location... definitely stay here again'), van ngan kieu quang cao."),
    ("v1_opspam", "S1_neg_t_james_18", "FP_Short_NoAnchor_Authentic",
     "Phan nan that rat ngan (65 tu), 0 ngoi 1, 0 chu so/chi tiet dinh vi ro ('rude and contemptuous... tiny and poor') -> ca 4 mo hinh to oan."),
    ("v1_opspam", "S1_pos_t_james_11", "FP_PR_Like_Authentic",
     "Khach that viet dai nhung dam ngoi 1 (9.7/100), nhieu tu tot bac & cham than ('wonderful! superb! fantastic! made me feel like family'), 0 chu so."),
    ("v1_opspam", "S1_pos_t_monaco_5", "FP_Short_NoAnchor_Authentic",
     "Review that rat ngan (49 tu), mat do tu tot bac rat cao (6.1/100: highly recommended, wonderful, best), ke chong con thieu neo dinh luong."),
    ("v1_opspam", "S1_neg_t_hilton_10", "FP_Dramatic_Neg_Authentic",
     "Khach that phan nan gay gat bang cau hoi tu tu & cam than ('Are you kidding? Wow... No kidding!'), giong kich tinh giong van dong vai gia."),
    ("v1_opspam", "S1_neg_d_monaco_14", "FN_Measured_Narrative_Fake",
     "Review gia ke mach lac, tiet che cam xuc (sup=0, exq=0), neu gio check-in 3pm va tinh huong hang xom on -> ca 4 mo hinh bo sot."),
    ("v1_opspam", "S1_neg_t_sofitel_15", "FP_Dramatic_Neg_Authentic",
     "Khach that che dich vu bang van phong bien tap sac sao ('A poster child of how bad service cannot overcome...'), it ngoi 1 (0.8/100)."),
    ("v1_opspam", "S1_neg_t_monaco_16", "FP_Dramatic_Neg_Authentic",
     "Khach that dung ngon ngu phong dai/cuc doan ('smelled like a dog parlor... hadn't been cleaned... ever... over priced Holiday Inn')."),
    ("v1_opspam", "S1_neg_t_sofitel_18", "FP_Dramatic_Neg_Authentic",
     "Khach that ke tinh huong kich tinh (bi moc vi tai quay bar), ngoi 1 rat cao (8.6/100), thieu so lieu giao dich -> giong kich ban bia."),
    ("v1_opspam", "S1_neg_d_monaco_11", "FN_Concrete_Spatial_Fake",
     "Review gia cai moc thoi gian & gia tien thuc (last August, $46 per night, no pool, slow wifi) keo xac suat M2 tut xuong 0.374."),
    ("v1_opspam", "S1_pos_t_sofitel_19", "FP_PR_Like_Authentic",
     "Review that ngan (66 tu) ca ngoi theo van phong quang ba ('Striking architecture... best hotel experiences of my professional life... worth the extra $'s')."),
    ("v1_opspam", "S1_pos_t_james_6", "FP_Short_NoAnchor_Authentic",
     "Review that ngan (60 tu), khen chung chung khong co tinh huong cu the ('first class, modern, perfect, Highly recommend'); M2 ha ve sat bien (0.554, nam trong vung xam)."),
    ("v1_opspam", "S1_pos_d_sofitel_1", "FN_Concrete_Spatial_Fake",
     "Review gia nhac dung ten nha hang that trong khach san (LE BAR, Cafe des Architectes, goi Air of Romance, 2 nights) danh lua ca M0/M1/M2 (DeBERTa bat duoc nho '6 stars!')."),
    ("v1_opspam", "S1_neg_d_monaco_2", "FN_Measured_Narrative_Fake",
     "Review gia dung ngoi we (1sg=0), liet ke loi vat ly kho khan (dust on tv, jacuzzi out of order, hard mattress), khong dung tu cuc doan."),
    ("v1_opspam", "S1_pos_d_monaco_9", "FN_Measured_Narrative_Fake",
     "Review gia ke tu nhien kieu tro chuyen doi thuong ('he usually picks bad places-haha... Chicago pizza yummy! goldfish in a bowl') danh lua M0/M1/M2."),
    ("v1_opspam", "S1_pos_t_james_2", "FP_PR_Like_Authentic",
     "Khach that ky niem ngay cuoi khen kieu van PR ('long lost art of customer service... pre-arrival dossier... top notch!'); nhanh PsyLing (1sg=4.0, dig=0) day M2 len 0.647."),
    ("v1_opspam", "S1_pos_t_james_3", "FP_PR_Like_Authentic",
     "Khach that viet van chuong hoa my ('haven of cool, uncluttered comfort... calm, restorative oasis'); M2 sat bien (0.584 vs 0.550 -> nam gon trong vung xam A6)."),
    ("v1_opspam", "S1_neg_t_sofitel_1", "FP_Dramatic_Neg_Authentic",
     "Khach that dung nhieu cau hoi tu tu ('Why are they paying 2-8 doormen... Why ask what newspaper...'), M2 sat bien (0.564 vs 0.550 -> vung xam A6 chan duoc)."),
    ("v1_opspam", "S1_neg_d_sofitel_9", "FN_Threshold_Boundary_H2",
     "Review gia ngan co moc 3 am & tuong mong; M0/DeBERTa bat dung (0.680/0.604) nhung nhanh PsyLing (spa=4.8, dig=1.2) keo M1/M2 xuong duoi nguong (0.289)."),
    ("v1_opspam", "S1_neg_d_james_1", "FN_Long_Narrative_Truncation",
     "Review gia cuc dai (2.922 ky tu / 564 tu, vuot max_len=512) ke chuyen kich tinh cai gia ($240, $80, $20); M1 bat duoc (0.591), M2 roi sat nguong (0.466 vs 0.550)."),
    ("v1_opspam", "S1_pos_d_monaco_10", "FN_Threshold_Boundary_H2",
     "Review gia nhac chuoi thuc te (Kimpton, South Water Kitchen, afternoon wine); M0/DeBERTa bat dung (0.802/0.860), M2 roi sat nguong (0.495 vs 0.550 -> vung xam A6)."),
    ("v1_opspam", "S1_pos_d_james_9", "Fixed_by_H2_Gated_Fusion",
     "Ca M0/DeBERTa bo sot duoc Huong 2 sua dung: review gia rat ngan (33 tu, exq=6.1: 'Great hotel!... A+'), p_m0=0.284 -> M1=0.614 & M2=0.553 bat trung."),
    ("v1_opspam", "S1_pos_t_james_8", "Fixed_by_H2_Gated_Fusion",
     "Ca M0/DeBERTa to oan duoc M2 sua dung: khach that khen ngan nhung co che nho tu nhien (room a little small, water not hot; spa=5.0, con=1.7), p_m0=0.624 -> M2=0.494."),

    # --- 25 v1_deception phi-OpSpam (21/21 loi M2_cal tren doctor/restaurant/expert-hotel + 4 ca M0 duoc M2 sua dung) ---
    ("v1_deception", "S1b_2402", "FN_PsyLing_AllCaps_Bias",
     "Review gia mien bac si viet 100% CHU HOA (upper_word_rate=100); vi chu hoa thuong la tin hieu nguoi that, nhanh PsyLing keo tut p tu 0.958 (M0) xuong 0.557 < tau2*=0.605."),
    ("v1_deception", "S1b_2300", "FN_Threshold_Boundary_H2",
     "Review gia mien bac si cai chi tiet hau phau (after care notes, called next couple days); M0/M1 bat dung (0.619/0.780), M2 hieu chuan roi vao vung xam (0.529 < 0.605)."),
    ("v1_deception", "S1b_2171", "FN_Threshold_Boundary_H2",
     "Review gia ke quy trinh phong cho chi tiet (insurance, 30 minutes, 5 minutes; spa=6.6, dig=1.5); M0/M1 bat dung (0.966/0.815), M2 tut con 0.502 < 0.605."),
    ("v1_deception", "S1b_2392", "FN_CrossDomain_Natural_Fake",
     "Review gia ngan (43 tu) mien phau thuat tham my, giong doi thuong ('swelling has finally gone down... without a hitch') khien ca 4 mo hinh deu bo sot."),
    ("v1_deception", "S1b_1957", "FP_CrossDomain_Prose",
     "Benh nhan that khen bac si phau thuat (Dr Taranow), ngoi 1 rat cao (14.3/100), khong co neo khong gian/chu so (spa=0, dig=0) -> ca 4 mo hinh to oan."),
    ("v1_deception", "S1b_1927", "FP_CrossDomain_Prose",
     "Phu huynh that cam on bac si phau thuat nhi (Dr. Forrest), dung tu tot bac (best, absolutely wonderful; spa=0, dig=0) -> ca 4 mo hinh to oan."),
    ("v1_deception", "S1b_0036", "FN_Expert_Insider_Fake",
     "Nhan vien/chuyen gia khach san viet gia (Li 2014 employee): neu dung nha hang noi bo (Herons tai The Umstead) & quy trinh turn down -> M2 roi sat bien (0.549 < 0.605)."),
    ("v1_deception", "S1b_0040", "FN_Expert_Insider_Fake",
     "Chuyen gia khach san viet gia (employee) dung cau tuong phan can bang ('While the hotel is expensive, I still saved...'), ha M1=0.339 & M2=0.509 < 0.605."),
    ("v1_deception", "S1b_0956", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia dai (employee, The Mercer), biet chinh xac hang phong (Courtyard vs Deluxe) va quy trinh doi soat hoa don; M2=0.508 < 0.605."),
    ("v1_deception", "S1b_0996", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia ngan (employee), neu kenh dat phong (Expedia discount rate) va chinh sach nang hang noi bo -> danh lua ca M0/M1/M2."),
    ("v1_deception", "S1b_1041", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia rat ngan (employee, '1:00pm late check-out'), cuc tu nhien kieu khach that buc tuc -> ca 4 mo hinh deu sot."),
    ("v1_deception", "S1b_0053", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia dai (employee), cai chi tiet dia ly vung (Charleston, Wrightsville Beach, connecting rooms, 2-3 night) va tu che nhe cau cuoi."),
    ("v1_deception", "S1b_1035", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia (employee) ke chuan gio van hanh (3:00pm vs 5:00pm, thirty minutes, so sanh Days Inn) danh lua M0 (0.359) va M2 (0.383)."),
    ("v1_deception", "S1b_0966", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia (employee) dung biet ngu van hanh (12:00pm checkout, $50 late departure charge, ten nhan vien Mark?) -> ca 4 mo hinh bo sot."),
    ("v1_deception", "S1b_1053", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia sieu ngan (employee, 30 tu, 'Rated a 5 star', che tran thap/thang may nho) -> ca 4 mo hinh bo sot."),
    ("v1_deception", "S1b_0959", "FN_Expert_Insider_Fake",
     "Nhan vien khach san dong vai khach quen lau nam (employee, 'my 100th stay', 'credit card on file') -> ca 4 mo hinh sot gan tuyet doi (p_m0=0.000, p_m2=0.046)."),
    ("v1_deception", "S1b_0985", "FN_Expert_Insider_Fake",
     "Nhan vien khach san viet gia can bang (employee: khen concierge nhung che 20% service charge, A/C broke, hair in sink drain) -> ca 4 mo hinh sot."),
    ("v1_deception", "S1b_2722", "FN_CrossDomain_Natural_Fake",
     "Review gia mien nha hang viet tu nhien, neu mon cu the (lobster bisque, arugula salad, $12, Seafood Newburg) kem phe binh nho (too sweet) -> ca 4 mo hinh sot (p_m2=0.019)."),
    ("v1_deception", "S1b_2487", "FP_CrossDomain_Prose",
     "Khach that ke chuyen tre chuyen bay 10 hours ghe Purple Pig, van tuong thuat muot kieu quang ba ('well rewarded... best food ever') -> ca 4 mo hinh to oan."),
    ("v1_deception", "S1b_2536", "FP_CrossDomain_Prose",
     "Khach that viet review am thuc phong cach tap chi ngoi thu 2 ('you can hang out... scrumptious... cooked to perfection... phenomenal') giong het van PR nha hang."),
    ("v1_deception", "S1b_2518", "FP_CrossDomain_Prose",
     "Khach that viet phe binh am thuc sau ve Rick Bayless / Frontera Grill, giong tieu luan thieu neo gia/dich vu; M2 cham ngay sat nguong (0.608 vs 0.605 -> vung xam A6)."),
    ("v1_deception", "S1b_2015", "Fixed_by_H2_Gated_Fusion",
     "Ca M0/M1/DeBERTa to oan mien doctor duoc M2 sua dung: benh nhan that khen Dr. Richards trang trong, p_m0=0.668, p_m1=0.746 -> M2 hieu chuan + tau2* cuu dung (0.604 < 0.605)."),
    ("v1_deception", "S1b_2067", "Fixed_by_H2_Gated_Fusion",
     "Ca M0/DeBERTa to oan mien doctor duoc M1/M2 sua dung: benh nhan that khen Dr. Kriegler than thien, p_m0=0.565 -> M1=0.470 & M2=0.585 < 0.605."),
    ("v1_deception", "S1b_2733", "Fixed_by_H2_Gated_Fusion",
     "Ca M0 bo sot mien restaurant duoc M1/M2 sua dung: review gia rat dai (2.397 ky tu) ca ngoi Frontera, ngoi 1 cao (6.9/100) & 0 chu so -> p_m0=0.378 -> M1=0.661, M2=0.685."),
    ("v1_deception", "S1b_2604", "Fixed_by_H2_Gated_Fusion",
     "Ca M0/DeBERTa to oan mien restaurant duoc M1/M2 sua dung: khach that ngan (40 tu) nhan xet can bang ('loud and crowded, but worth it'; con=2.5, 1sg=0), p_m0=0.617 -> M2=0.419."),
]
assert len(MANUAL_AUDIT_50) == 50

# 10 mau tieu bieu chay Integrated Gradients (20 buoc) + Word Occlusion tren checkpoint DeBERTa-v3 that
IG_CASES: list[tuple[str, str, str]] = [
    ("v1_opspam", "S1_neg_d_hilton_10", "Hardest FN (All 4 wrong — Concrete Spatial Fake)"),
    ("v1_opspam", "S1_pos_t_sofitel_1", "Hardest FP (All 4 wrong — PR-Like Authentic)"),
    ("v1_opspam", "S1_neg_t_monaco_6", "Source Polarity Noise FP (Labeled neg, 100% positive text)"),
    ("v1_opspam", "S1_pos_d_sofitel_1", "DeBERTa TP vs Qwen M0/M1/M2 FN (Insider restaurant names)"),
    ("v1_opspam", "S1_pos_d_james_9", "DeBERTa/M0 FN Fixed by H2-M1/M2 (Short exclamation fake)"),
    ("v1_opspam", "S1_pos_t_james_8", "DeBERTa/M0 FP Fixed by H2-M2 (Short balanced authentic)"),
    ("v1_deception", "S1b_2402", "Doctor ALL-CAPS Fake (DeBERTa/M0 TP vs H2-M2 FN PsyLing bias)"),
    ("v1_deception", "S1b_1957", "Doctor Hardest FP (All 4 wrong — Authentic gratitude prose)"),
    ("v1_deception", "S1b_0959", "Li 2014 Employee Insider Hotel FN (All 4 wrong)"),
    ("v1_deception", "S1b_2487", "Restaurant Hardest FP (All 4 wrong — Storytelling prose)"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_existing(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Khong tim thay {label} trong {[str(c.relative_to(REPO_ROOT)) for c in candidates]}")


def normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return ""
    t = unicodedata.normalize("NFC", html.unescape(str(value)))
    t = t.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = _CTRL_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_psyling_df(texts: list[str]) -> pd.DataFrame:
    rows = []
    for t in texts:
        words_raw = _WORD_RE.findall(t)
        n_w = max(1, len(words_raw))
        words = [w.lower() for w in words_raw]
        scale = 100.0 / n_w
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(t) if s.strip()]
        avg_sent_len = n_w / max(1, len(sents))
        rows.append({
            "char_len": len(t),
            "word_count": len(words_raw),
            "rate_1st_sg": sum(1 for w in words if w in _FIRST_SG) * scale,
            "rate_spatial": sum(1 for w in words if w in _SPATIAL) * scale,
            "rate_extraneous": sum(1 for w in words if w in _EXTRANEOUS) * scale,
            "rate_superlative": sum(1 for w in words if w in _SUPERLATIVE) * scale,
            "rate_digits": len(_NUM_RE.findall(t)) * scale,
            "rate_1st_pl": sum(1 for w in words if w in _FIRST_PL) * scale,
            "rate_3rd_pr": sum(1 for w in words if w in _THIRD_PR) * scale,
            "rate_contrast": sum(1 for w in words if w in _CONTRAST) * scale,
            "ttr": len(set(words)) / n_w,
            "log_avg_sent_len": float(np.log1p(avg_sent_len)),
            "punct_excl_q_rate": (t.count("!") + t.count("?")) * scale,
            "upper_word_rate": sum(1 for w in words_raw if len(w) >= 2 and w.isupper()) * scale,
        })
    return pd.DataFrame(rows)


def compute_ece(y_true_bin: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(y_true_bin[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def eval_preds(df_sub: pd.DataFrame, p_col: str, pred_col: str) -> dict[str, Any]:
    ev_df = pd.DataFrame({
        "review_id": df_sub["review_id"].values,
        "y_true": df_sub["y_true"].values,
        "y_pred": df_sub[pred_col].values,
        "p": df_sub[p_col].values,
    })
    yt = (ev_df["y_true"] == "Gia").to_numpy(dtype=int)
    yp = (ev_df["y_pred"] == "Gia").to_numpy(dtype=int)
    p = ev_df["p"].to_numpy(dtype=float)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    rec = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    err = (fp + fn) / len(yt) if len(yt) > 0 else np.nan

    if len(np.unique(yt)) == 2:
        res = evaluate(ev_df, pos_label="Gia")
        macro_f1 = round(float(res["Macro-F1"]), 6)
        f1_gia = round(float(res["f1_tung_lop"]["Gia"]), 6)
        f1_that = round(float(res["f1_tung_lop"]["That"]), 6)
        roc_auc = round(float(res["ROC-AUC"]), 6) if res.get("ROC-AUC") is not None else np.nan
    else:
        # Single-class slice (e.g. writer_type == employee or customer)
        prec_g = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_g = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_g = 2 * prec_g * rec_g / (prec_g + rec_g) if (prec_g + rec_g) > 0 else 0.0
        prec_t = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        rec_t = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1_t = 2 * prec_t * rec_t / (prec_t + rec_t) if (prec_t + rec_t) > 0 else 0.0
        macro_f1 = round(float(0.5 * (f1_g + f1_t)), 6)
        f1_gia = round(float(f1_g), 6)
        f1_that = round(float(f1_t), 6)
        roc_auc = np.nan

    return {
        "n": int(len(yt)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "error_rate": round(float(err), 6),
        "macro_f1": macro_f1,
        "f1_gia": f1_gia,
        "f1_that": f1_that,
        "recall_gia": round(float(rec), 6) if not np.isnan(rec) else np.nan,
        "fpr": round(float(fpr), 6) if not np.isnan(fpr) else np.nan,
        "roc_auc": roc_auc,
        "ece": round(compute_ece(yt, p), 6),
    }


def load_val_and_predictions() -> dict[str, pd.DataFrame]:
    op_val_p = resolve_existing([
        REPO_ROOT / "04_Data" / "processed" / "v1_opspam" / "val.parquet",
        REPO_ROOT / "Y_DRAFT_TASK" / "dataset" / "opspam" / "val_Len_20261205_task11_v1opspam.parquet",
    ], "v1_opspam val")
    dec_val_p = resolve_existing([
        REPO_ROOT / "04_Data" / "processed" / "v1_deception" / "val.parquet",
        REPO_ROOT / "Y_DRAFT_TASK" / "dataset" / "deception" / "val_Len_20261206_task11_v1deception.parquet",
    ], "v1_deception val")
    assert sha256_file(op_val_p) == EXPECTED_SHAS["op_val"], "SHA-256 v1_opspam val khong khop!"
    assert sha256_file(dec_val_p) == EXPECTED_SHAS["dec_val"], "SHA-256 v1_deception val khong khop!"

    op_val = pd.read_parquet(op_val_p)
    op_val = op_val.loc[
        op_val["source"] == "S1",
        ["review_id", "text", "y_t2", "entity", "polarity", "writer_type", "group_id"],
    ].copy().reset_index(drop=True)
    op_val["domain"] = "hotel"

    dec_val = pd.read_parquet(dec_val_p)[
        ["review_id", "text", "y_t2", "domain", "entity", "polarity", "writer_type", "group_id", "opspam_review_id"]
    ].copy().reset_index(drop=True)
    cross_val = dec_val.loc[dec_val["domain"].isin(["restaurant", "doctor"])].copy().reset_index(drop=True)
    assert len(op_val) == 319 and len(dec_val) == 566 and len(cross_val) == 191

    def _pred_paths(bm_tag: str) -> tuple[Path, Path, Path, Path]:
        deb = resolve_existing([
            REPO_ROOT / "06_Results" / "b6_mo_hinh" / f"val_preds_t2_deberta_v3_Hai_20261208_task40_{bm_tag}_ens5seed.parquet",
            REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_40" / "to_drive" / "06_Results_b6_mo_hinh" / f"val_preds_t2_deberta_v3_Hai_20261208_task40_{bm_tag}_ens5seed.parquet",
        ], f"DeBERTa {bm_tag}")
        m0 = resolve_existing([
            REPO_ROOT / "06_Results" / "b6_mo_hinh" / f"val_preds_t2_qwen3b_rslora_Hai_20261208_task40_{bm_tag}_ens5seed.parquet",
            REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_40" / "results" / "results_task40-qwen3b" / "task40_t2_qwen3b_rslora" / f"val_preds_t2_qwen3b_rslora_{bm_tag}_ens5seed.parquet",
        ], f"Qwen3B M0 {bm_tag}")
        m1 = resolve_existing([
            REPO_ROOT / "06_Results" / "b6_mo_hinh" / f"val_preds_t2_h2_m1_qwen3b_gated_ce_Hai_20261209_task40_1_{bm_tag}_ens5seed.parquet",
            REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_40.1" / "results" / "results_task40-1-m1-gatedfusion-ce" / "task40_1_t2_h2_m1_qwen3b_gated_ce" / f"val_preds_t2_h2_m1_qwen3b_gated_ce_{bm_tag}_ens5seed.parquet",
        ], f"H2-M1 {bm_tag}")
        m2 = resolve_existing([
            REPO_ROOT / "06_Results" / "b6_mo_hinh" / f"val_preds_t2_h2_m2_qwen3b_Hai_20261209_task40_1_{bm_tag}_ens5seed.parquet",
            REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_40.1" / "calibrated_parquets" / f"val_preds_t2_h2_m2_qwen3b_{bm_tag}_ens5seed.parquet",
        ], f"H2-M2 {bm_tag}")
        return deb, m0, m1, m2

    specs = [
        ("v1_opspam", "v1opspam", op_val, 0.53),
        ("v1_deception", "v1deception", dec_val, 0.58),
        ("cross_domain", "cross", cross_val, 0.53),
    ]
    out: dict[str, pd.DataFrame] = {}
    for bm, tag, base_df, m0_toof in specs:
        p_deb, p_m0, p_m1, p_m2 = _pred_paths(tag)
        deb = pd.read_parquet(p_deb)
        m0 = pd.read_parquet(p_m0)
        m1 = pd.read_parquet(p_m1)
        m2 = pd.read_parquet(p_m2)

        df = base_df.copy()
        df["text_clean"] = [normalize_text(t) for t in df["text"]]
        psy = extract_psyling_df(df["text_clean"].tolist())
        df = pd.concat([df.reset_index(drop=True), psy.reset_index(drop=True)], axis=1)

        df = df.merge(
            deb[["review_id", "y_true", "p", "y_pred", "len_bin", "polarity_x_len"]].rename(
                columns={"p": "p_deb", "y_pred": "pred_deb"}
            ), on="review_id", how="inner"
        )
        df = df.merge(
            m0[["review_id", "p", "y_pred"]].rename(
                columns={"p": "p_m0", "y_pred": "pred_m0_05"}
            ), on="review_id", how="inner"
        )
        df["pred_m0_toof"] = np.where(df["p_m0"] >= m0_toof, "Gia", "That")
        df = df.merge(
            m1[["review_id", "p", "y_pred", "gate_mean"]].rename(
                columns={"p": "p_m1", "y_pred": "pred_m1_05", "gate_mean": "gate_m1"}
            ), on="review_id", how="inner"
        )
        df = df.merge(
            m2[["review_id", "p", "p_cal", "y_pred", "y_pred_cal_toof", "gate_mean"]].rename(
                columns={
                    "p": "p_m2_raw", "p_cal": "p_m2_cal",
                    "y_pred": "pred_m2_raw05", "y_pred_cal_toof": "pred_m2_cal",
                    "gate_mean": "gate_m2",
                }
            ), on="review_id", how="inner"
        )
        assert len(df) == len(base_df) and (df["y_true"] == df["y_t2"]).all()
        df["domain_x_polarity"] = df["domain"].astype(str) + "|" + df["polarity"].astype(str)
        out[bm] = df
    return out


def build_core_tables(merged: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, pd.DataFrame]:
    cm_rows, agree_rows, profile_rows, slice_rows, gz_rows = [], [], [], [], []

    for bm, df in merged.items():
        m0_thr = 0.58 if bm == "v1_deception" else 0.53
        m2_thr = 0.605 if bm == "v1_deception" else 0.550
        models = [
            ("DeBERTa_v3_5seed_ens", "p_deb", "pred_deb", 0.50),
            ("Qwen3B_M0_5seed_ens_at05", "p_m0", "pred_m0_05", 0.50),
            ("Qwen3B_M0_5seed_ens_toof", "p_m0", "pred_m0_toof", m0_thr),
            ("H2_M1_GatedCE_5seed_ens", "p_m1", "pred_m1_05", 0.50),
            ("H2_M2_GatedAsym_raw05", "p_m2_raw", "pred_m2_raw05", 0.50),
            ("H2_M2_GatedAsym_cal_toof", "p_m2_cal", "pred_m2_cal", m2_thr),
        ]
        for mname, pcol, prcol, thr in models:
            st = eval_preds(df, pcol, prcol)
            st.update({"benchmark": bm, "model": mname, "threshold": thr})
            cm_rows.append(st)

        # Pairwise agreement
        for a_name, a_col, b_name, b_col in [
            ("DeBERTa_v3", "pred_deb", "Qwen3B_M0_at05", "pred_m0_05"),
            ("Qwen3B_M0_at05", "pred_m0_05", "H2_M1_GatedCE", "pred_m1_05"),
            ("Qwen3B_M0_at05", "pred_m0_05", "H2_M2_cal_toof", "pred_m2_cal"),
            ("Qwen3B_M0_toof", "pred_m0_toof", "H2_M2_cal_toof", "pred_m2_cal"),
            ("H2_M1_GatedCE", "pred_m1_05", "H2_M2_cal_toof", "pred_m2_cal"),
        ]:
            ca = df[a_col] == df["y_true"]
            cb = df[b_col] == df["y_true"]
            agree_rows.append({
                "benchmark": bm,
                "model_a": a_name,
                "model_b": b_name,
                "n": len(df),
                "both_correct": int((ca & cb).sum()),
                "both_wrong": int((~ca & ~cb).sum()),
                "a_only_correct_broken_by_b": int((ca & ~cb).sum()),
                "b_only_correct_fixed_by_b": int((~ca & cb).sum()),
                "net_gain_b_minus_a": int((~ca & cb).sum() - (ca & ~cb).sum()),
                "union_oracle_acc": round(float((ca | cb).mean()), 6),
            })

        # 4-quadrant outcome profile (C7 §7.10b)
        if bm in ("v1_opspam", "v1_deception"):
            for mname, pcol, prcol, gcol in [
                ("Qwen3B_M0_at05", "p_m0", "pred_m0_05", None),
                ("H2_M1_GatedCE", "p_m1", "pred_m1_05", "gate_m1"),
                ("H2_M2_cal_toof", "p_m2_cal", "pred_m2_cal", "gate_m2"),
            ]:
                yt = df["y_true"] == "Gia"
                yp = df[prcol] == "Gia"
                quads = {
                    "TP": yt & yp,
                    "FN": yt & (~yp),
                    "FP": (~yt) & yp,
                    "TN": (~yt) & (~yp),
                }
                for qname, mask in quads.items():
                    sub = df.loc[mask]
                    profile_rows.append({
                        "benchmark": bm,
                        "model": mname,
                        "quadrant": qname,
                        "n": int(len(sub)),
                        "median_p": round(float(sub[pcol].median()), 4) if len(sub) else np.nan,
                        "median_char_len": round(float(sub["char_len"].median()), 1) if len(sub) else np.nan,
                        "median_word_count": round(float(sub["word_count"].median()), 1) if len(sub) else np.nan,
                        "median_gate": round(float(sub[gcol].median()), 5) if (gcol and len(sub)) else np.nan,
                        "median_rate_1st_sg": round(float(sub["rate_1st_sg"].median()), 3) if len(sub) else np.nan,
                        "median_rate_spatial": round(float(sub["rate_spatial"].median()), 3) if len(sub) else np.nan,
                        "median_rate_digits": round(float(sub["rate_digits"].median()), 3) if len(sub) else np.nan,
                        "median_rate_superlative": round(float(sub["rate_superlative"].median()), 3) if len(sub) else np.nan,
                        "median_rate_contrast": round(float(sub["rate_contrast"].median()), 3) if len(sub) else np.nan,
                        "median_punct_excl_q": round(float(sub["punct_excl_q_rate"].median()), 3) if len(sub) else np.nan,
                        "median_upper_word": round(float(sub["upper_word_rate"].median()), 3) if len(sub) else np.nan,
                    })

        # Multi-dimensional slices (C7 §7.10c)
        if bm == "v1_opspam":
            slice_cols = ["polarity", "entity", "len_bin", "polarity_x_len"]
        elif bm == "v1_deception":
            slice_cols = ["polarity", "domain", "writer_type", "len_bin", "polarity_x_len", "domain_x_polarity"]
        else:
            slice_cols = ["domain", "len_bin"]

        for scol in slice_cols:
            for sval, g in df.groupby(scol, dropna=False):
                for mname, pcol, prcol in [
                    ("DeBERTa_v3", "p_deb", "pred_deb"),
                    ("Qwen3B_M0_at05", "p_m0", "pred_m0_05"),
                    ("H2_M1_GatedCE", "p_m1", "pred_m1_05"),
                    ("H2_M2_cal_toof", "p_m2_cal", "pred_m2_cal"),
                ]:
                    st = eval_preds(g, pcol, prcol)
                    st.update({
                        "benchmark": bm,
                        "slice_col": scol,
                        "slice_val": str(sval),
                        "model": mname,
                    })
                    slice_rows.append(st)

        # Grey-zone A6 impact (|p - thr| <= margin)
        for mname, pcol, prcol, thr in [
            ("DeBERTa_v3", "p_deb", "pred_deb", 0.50),
            ("Qwen3B_M0_at05", "p_m0", "pred_m0_05", 0.50),
            ("H2_M1_GatedCE", "p_m1", "pred_m1_05", 0.50),
            ("H2_M2_cal_toof", "p_m2_cal", "pred_m2_cal", m2_thr),
        ]:
            tot_err = int((df[prcol] != df["y_true"]).sum())
            for margin in (0.00, 0.05, 0.10, 0.15, 0.20):
                in_gz = (df[pcol] - thr).abs() <= margin if margin > 0 else pd.Series(False, index=df.index)
                auto_df = df.loc[~in_gz]
                gz_err = int((df.loc[in_gz, prcol] != df.loc[in_gz, "y_true"]).sum())
                st_auto = eval_preds(auto_df, pcol, prcol) if len(auto_df) > 0 else {"macro_f1": np.nan, "fpr": np.nan, "recall_gia": np.nan, "error_rate": np.nan}
                gz_rows.append({
                    "benchmark": bm,
                    "model": mname,
                    "threshold": thr,
                    "margin": margin,
                    "n_total": len(df),
                    "n_queue": int(in_gz.sum()),
                    "queue_rate": round(float(in_gz.mean()), 6),
                    "total_errors_no_gz": tot_err,
                    "errors_caught_in_gz": gz_err,
                    "pct_errors_caught": round(float(gz_err / tot_err), 6) if tot_err > 0 else 0.0,
                    "auto_n": len(auto_df),
                    "auto_macro_f1": st_auto["macro_f1"],
                    "auto_fpr": st_auto["fpr"],
                    "auto_recall_gia": st_auto["recall_gia"],
                    "auto_error_rate": st_auto["error_rate"],
                })

    # 50 unique audited samples
    rows_50 = []
    seen_texts = set()
    for idx, (bm, rid, rc, note) in enumerate(MANUAL_AUDIT_50, 1):
        df = merged[bm]
        hit = df.loc[df["review_id"] == rid]
        assert len(hit) == 1, f"Khong tim thay {rid} trong {bm}"
        r = hit.iloc[0]
        assert r["text_clean"] not in seen_texts, f"Trung van ban trong 50 mau: {rid}"
        seen_texts.add(r["text_clean"])
        # Confirm at least 1 model erred on every sample
        any_err = any(r[c] != r["y_true"] for c in ("pred_deb", "pred_m0_05", "pred_m1_05", "pred_m2_cal"))
        assert any_err, f"Mau {rid} khong sai o bat ky mo hinh nao!"
        m2_status = (
            "Fixed_by_M2" if r["pred_m2_cal"] == r["y_true"]
            else ("FP_That_to_Gia" if r["y_true"] == "That" else "FN_Gia_to_That")
        )
        rows_50.append({
            "sample_no": idx,
            "benchmark": bm,
            "review_id": rid,
            "domain": r["domain"],
            "entity": "" if pd.isna(r["entity"]) else str(r["entity"]),
            "writer_type": str(r["writer_type"]),
            "polarity": r["polarity"],
            "len_bin": r["len_bin"],
            "char_len": int(r["char_len"]),
            "word_count": int(r["word_count"]),
            "y_true": r["y_true"],
            "m2_status": m2_status,
            "p_deberta": round(float(r["p_deb"]), 4),
            "pred_deberta": r["pred_deb"],
            "p_m0": round(float(r["p_m0"]), 4),
            "pred_m0_at05": r["pred_m0_05"],
            "p_m1": round(float(r["p_m1"]), 4),
            "pred_m1": r["pred_m1_05"],
            "p_m2_cal": round(float(r["p_m2_cal"]), 4),
            "pred_m2_cal": r["pred_m2_cal"],
            "gate_m2": round(float(r["gate_m2"]), 5),
            "rate_1st_sg": round(float(r["rate_1st_sg"]), 2),
            "rate_spatial": round(float(r["rate_spatial"]), 2),
            "rate_digits": round(float(r["rate_digits"]), 2),
            "rate_superlative": round(float(r["rate_superlative"]), 2),
            "rate_contrast": round(float(r["rate_contrast"]), 2),
            "punct_excl_q_rate": round(float(r["punct_excl_q_rate"]), 2),
            "upper_word_rate": round(float(r["upper_word_rate"]), 2),
            "root_cause": rc,
            "manual_note": note,
            "text_snippet": r["text_clean"][:260].strip(),
        })

    tables = {
        "cm": pd.DataFrame(cm_rows),
        "agree": pd.DataFrame(agree_rows),
        "profiles": pd.DataFrame(profile_rows),
        "slices": pd.DataFrame(slice_rows),
        "greyzone": pd.DataFrame(gz_rows),
        "samples50": pd.DataFrame(rows_50),
    }
    tables["cm"].to_csv(out_dir / "t45_llm_confusion_matrices.csv", index=False)
    tables["agree"].to_csv(out_dir / "t45_llm_model_agreement.csv", index=False)
    tables["profiles"].to_csv(out_dir / "t45_llm_outcome_profiles.csv", index=False)
    tables["slices"].to_csv(out_dir / "t45_llm_slice_breakdowns.csv", index=False)
    tables["greyzone"].to_csv(out_dir / "t45_llm_greyzone_impact.csv", index=False)
    tables["samples50"].to_csv(out_dir / "t45_llm_50_misclassified_samples.csv", index=False)
    return tables


def run_permutation_and_gate_analysis(merged: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """C7 §7.10a + §4.7 + §5.6: Permutation Importance voi 2 cot nhieu ngau nhien doi chung."""
    rng = np.random.default_rng(317)
    feat_cols = PSYLING_COLS + ["char_len", "noise_uniform_ctrl", "noise_normal_ctrl"]
    rows = []

    for bm in ("v1_opspam", "v1_deception"):
        df = merged[bm].copy()
        df["noise_uniform_ctrl"] = rng.uniform(0.0, 1.0, size=len(df))
        df["noise_normal_ctrl"] = rng.normal(0.0, 1.0, size=len(df))
        df["delta_p_m2_minus_m0"] = df["p_m2_cal"] - df["p_m0"]

        X = df[feat_cols].to_numpy(dtype=float)

        for target_name, y_col in [
            ("gate_m2", "gate_m2"),
            ("p_m2_cal_surrogate", "p_m2_cal"),
            ("delta_p_m2_minus_m0", "delta_p_m2_minus_m0"),
        ]:
            y = df[y_col].to_numpy(dtype=float)
            # 5-fold out-of-fold permutation importance (honest generalization on val, C7 §7.10a)
            kf = KFold(n_splits=5, shuffle=True, random_state=317)
            fold_imp = np.zeros((5, len(feat_cols)), dtype=float)
            oof_pred = np.zeros(len(df), dtype=float)
            for k, (tr_idx, va_idx) in enumerate(kf.split(X)):
                reg = HistGradientBoostingRegressor(
                    max_depth=3, max_iter=80, learning_rate=0.06,
                    min_samples_leaf=15, l2_regularization=2.0, random_state=317 + k,
                )
                reg.fit(X[tr_idx], y[tr_idx])
                oof_pred[va_idx] = reg.predict(X[va_idx])
                pi = permutation_importance(
                    reg, X[va_idx], y[va_idx],
                    n_repeats=20, random_state=317 + k, scoring="r2",
                )
                fold_imp[k] = pi.importances_mean

            ss_res = float(np.sum((y - oof_pred) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            oof_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            oof_rho = float(spearmanr(y, oof_pred).statistic)

            mean_imp = fold_imp.mean(axis=0)
            std_imp = fold_imp.std(axis=0)
            for j, fname in enumerate(feat_cols):
                rho_f, pval_f = spearmanr(df[fname].to_numpy(dtype=float), y)
                rows.append({
                    "benchmark": bm,
                    "target": target_name,
                    "feature": fname,
                    "is_noise_control": fname.startswith("noise_"),
                    "perm_r2_drop_mean": round(float(mean_imp[j]), 6),
                    "perm_r2_drop_std": round(float(std_imp[j]), 6),
                    "spearman_rho": round(float(rho_f), 5),
                    "spearman_pval": round(float(pval_f), 6),
                    "surrogate_oof_r2": round(float(oof_r2), 5),
                    "surrogate_oof_spearman": round(float(oof_rho), 5),
                })

    imp_df = pd.DataFrame(rows)
    imp_df.to_csv(out_dir / "t45_llm_perm_importance.csv", index=False)
    return imp_df


def ensure_deberta_tokenizer(tok_dir: Path) -> DebertaV2Tokenizer:
    tok_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("spm.model", "tokenizer_config.json", "config.json"):
        dst = tok_dir / fn
        if not dst.exists() or dst.stat().st_size == 0:
            url = f"https://huggingface.co/microsoft/deberta-v3-base/resolve/main/{fn}"
            urllib.request.urlretrieve(url, dst)
    return DebertaV2Tokenizer.from_pretrained(str(tok_dir))


def merge_subword_ig(tokens: list[str], scores: np.ndarray) -> list[dict[str, Any]]:
    """Gop subword SentencePiece thanh tu hoan chinh de de doc trong bao cao."""
    words: list[tuple[str, float]] = []
    cur_w = ""
    cur_s = 0.0
    for tok, sc in zip(tokens, scores):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if tok.startswith("\u2581"):
            if cur_w:
                words.append((cur_w, cur_s))
            cur_w = tok[1:]
            cur_s = float(sc)
        else:
            cur_w += tok
            cur_s += float(sc)
    if cur_w:
        words.append((cur_w, cur_s))
    # Merge identical lowercase clean words? No, keep positional occurrences, filter pure punctuation
    clean_words = [(w, s) for w, s in words if re.search(r"[A-Za-z0-9$]", w)]
    return [{"word": w, "ig_score": round(float(s), 4)} for w, s in clean_words]


def run_deberta_local_explainability(
    merged: dict[str, pd.DataFrame],
    out_dir: Path,
    tok_dir: Path,
    ig_steps: int = 20,
) -> dict[str, Any]:
    """Chay Integrated Gradients (20 buoc) + Word Occlusion tren checkpoint DeBERTa-v3 that (CPU)."""
    tok = ensure_deberta_tokenizer(tok_dir)
    cfg = AutoConfig.from_pretrained(str(tok_dir), num_labels=2)

    ckpt_paths = {
        "v1_opspam": resolve_existing([
            REPO_ROOT / "05_Model" / "tier2" / "best_t2_deberta_v3_Hai_20261208_task40_v1opspam_seed2028.pt",
            REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_40" / "to_drive" / "05_Model_tier2" / "best_t2_deberta_v3_Hai_20261208_task40_v1opspam_seed2028.pt",
        ], "DeBERTa OpSpam seed2028"),
        "v1_deception": resolve_existing([
            REPO_ROOT / "05_Model" / "tier2" / "best_t2_deberta_v3_Hai_20261208_task40_v1deception_seed2030.pt",
            REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_40" / "to_drive" / "05_Model_tier2" / "best_t2_deberta_v3_Hai_20261208_task40_v1deception_seed2030.pt",
        ], "DeBERTa Deception seed2030"),
    }
    ckpt_shas = {k: sha256_file(p) for k, p in ckpt_paths.items()}

    case_results = []
    max_comp_err = 0.0

    for bm in ("v1_opspam", "v1_deception"):
        bm_cases = [(b, rid, desc) for (b, rid, desc) in IG_CASES if b == bm]
        if not bm_cases:
            continue
        t_load = time.time()
        model = AutoModelForSequenceClassification.from_config(cfg)
        ckpt = torch.load(ckpt_paths[bm], map_location="cpu", weights_only=False)
        sd = {k.replace("backbone.", "", 1): v for k, v in ckpt["model_state"].items()}
        model.load_state_dict(sd, strict=True)
        model.eval()
        print(f"[IG] Loaded DeBERTa-v3 ({bm}, seed={ckpt.get('seed')}) in {time.time()-t_load:.1f}s", flush=True)

        emb_layer = model.deberta.embeddings.word_embeddings
        df = merged[bm]
        # Compute z-score stats on val for readable feature context
        psy_means = df[PSYLING_COLS].mean()
        psy_stds = df[PSYLING_COLS].std().replace(0, 1.0)

        for _, rid, desc in bm_cases:
            t0 = time.time()
            row = df.loc[df["review_id"] == rid].iloc[0]
            text = str(row["text_clean"])
            enc = tok(text, return_tensors="pt", truncation=True, max_length=320)
            input_ids = enc["input_ids"]
            attn_mask = enc["attention_mask"]

            input_embeds = emb_layer(input_ids).detach()
            base_ids = input_ids.clone()
            base_ids[:, 1:-1] = tok.mask_token_id
            base_embeds = emb_layer(base_ids).detach()

            nodes, weights = np.polynomial.legendre.leggauss(ig_steps)
            alphas = 0.5 * (nodes + 1.0)
            ws = 0.5 * weights
            total_grad = torch.zeros_like(input_embeds)
            for alpha, weight in zip(alphas, ws):
                interp = (base_embeds + float(alpha) * (input_embeds - base_embeds)).detach().requires_grad_(True)
                logits = model(inputs_embeds=interp, attention_mask=attn_mask).logits
                score = logits[0, 1] - logits[0, 0]
                model.zero_grad()
                score.backward()
                total_grad += float(weight) * interp.grad.detach()

            ig_tok = ((input_embeds - base_embeds) * total_grad).sum(dim=-1)[0].numpy()
            with torch.no_grad():
                logits_in = model(inputs_embeds=input_embeds, attention_mask=attn_mask).logits[0]
                logits_bs = model(inputs_embeds=base_embeds, attention_mask=attn_mask).logits[0]
                p_ckpt = float(torch.softmax(logits_in, dim=-1)[1].item())
            delta_logit = float((logits_in[1] - logits_in[0] - (logits_bs[1] - logits_bs[0])).item())
            ig_sum = float(ig_tok.sum())
            comp_err = abs(ig_sum - delta_logit)
            max_comp_err = max(max_comp_err, comp_err)

            tokens = tok.convert_ids_to_tokens(input_ids[0])
            word_scores = merge_subword_ig(tokens, ig_tok)
            top_gia = sorted(word_scores, key=lambda x: -x["ig_score"])[:6]
            top_that = sorted(word_scores, key=lambda x: x["ig_score"])[:6]

            # Word-level occlusion (leave-one-word-out) on top 6 salient candidate words (3 Gia + 3 That)
            cand_words = []
            for item in top_gia[:3] + top_that[:3]:
                w = item["word"]
                if w not in cand_words and len(w) >= 2:
                    cand_words.append(w)
            occ_results = []
            for w in cand_words:
                masked_txt = re.sub(rf"\b{re.escape(w)}\b", "", text, count=1)
                enc_m = tok(masked_txt, return_tensors="pt", truncation=True, max_length=320)
                with torch.no_grad():
                    p_m = float(torch.softmax(model(**enc_m).logits[0], dim=-1)[1].item())
                occ_results.append({
                    "word": w,
                    "delta_p_gia_when_removed": round(p_ckpt - p_m, 4),
                    "p_after_removal": round(p_m, 4),
                })

            z_psy = {c: round(float((row[c] - psy_means[c]) / psy_stds[c]), 2) for c in PSYLING_COLS}
            top_psy_z = sorted(z_psy.items(), key=lambda kv: -abs(kv[1]))[:4]

            case_results.append({
                "benchmark": bm,
                "review_id": rid,
                "case_role": desc,
                "domain": str(row["domain"]),
                "entity": "" if pd.isna(row["entity"]) else str(row["entity"]),
                "writer_type": str(row["writer_type"]),
                "polarity": str(row["polarity"]),
                "len_bin": str(row["len_bin"]),
                "y_true": str(row["y_true"]),
                "p_deberta_ens": round(float(row["p_deb"]), 4),
                "p_deberta_single_ckpt": round(p_ckpt, 4),
                "p_m0": round(float(row["p_m0"]), 4),
                "p_m1": round(float(row["p_m1"]), 4),
                "p_m2_cal": round(float(row["p_m2_cal"]), 4),
                "gate_m2": round(float(row["gate_m2"]), 5),
                "ig_sum": round(ig_sum, 4),
                "delta_logit": round(delta_logit, 4),
                "completeness_abs_err": round(comp_err, 4),
                "top_gia_words_ig": top_gia,
                "top_that_words_ig": top_that,
                "word_occlusion_check": occ_results,
                "top_psyling_zscores": [{"feature": k, "z_score": v} for k, v in top_psy_z],
                "text_snippet": text[:280],
            })
            print(f"  [IG] {rid} ({bm}) done in {time.time()-t0:.1f}s | p_ckpt={p_ckpt:.3f} | err={comp_err:.4f}", flush=True)

    payload = {
        "meta": {
            "val_only_verified": True,
            "explainability_method": "Integrated Gradients (20-node Gauss-Legendre, [MASK] baseline) + Leave-One-Word-Out Occlusion",
            "ig_steps": ig_steps,
            "ig_completeness_max_abs_err": round(float(max_comp_err), 4),
            "checkpoints_used": {
                "v1_opspam": {"file": ckpt_paths["v1_opspam"].name, "sha256": ckpt_shas["v1_opspam"]},
                "v1_deception": {"file": ckpt_paths["v1_deception"].name, "sha256": ckpt_shas["v1_deception"]},
            },
            "c7_section8_caveat": (
                "Integrated Gradients va Word Occlusion chi giai thich cuc bo do nhay cua mo hinh "
                "DeBERTa-v3-base quanh 1 diem du lieu, khong chung minh quan he nhan qua va khong "
                "truc tiep truy vet trong so Qwen2.5-3B (da duoc giai thich bang cong g & Permutation Importance)."
            ),
        },
        "deberta_ig_and_occlusion_cases": case_results,
    }
    (out_dir / "t45_llm_local_explanations.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def plot_charts(tables: dict[str, pd.DataFrame], imp_df: pd.DataFrame, loc_payload: dict[str, Any], out_dir: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.0,
        "legend.fontsize": 8.2,
    })

    # --- Figure 1: Confusion progression + 6-cell OpSpam + writer_type/domain Deception ---
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=180)
    fig.suptitle(
        "Task 45 (Phan Hai) — Hieu nang, Tien trinh giam FPR (DeBERTa -> M0 -> M1 -> M2) & Diem mu lat cat tren tap val",
        fontsize=11.8, fontweight="bold", y=0.98,
    )

    cm = tables["cm"]
    sl = tables["slices"]

    # Panel A: FPR & Macro-F1 across 3 benchmarks
    ax = axes[0]
    bms = ["v1_opspam", "v1_deception", "cross_domain"]
    bm_lbls = ["v1_opspam\n(N=319)", "v1_deception\n(N=566)", "Cross-domain\n(Rest+Doc, N=191)"]
    m_keys = [
        ("DeBERTa_v3_5seed_ens", "DeBERTa-v3", "#94a3b8"),
        ("Qwen3B_M0_5seed_ens_at05", "Qwen M0@0.5", "#3b82f6"),
        ("H2_M1_GatedCE_5seed_ens", "H2-M1 (CE)", "#10b981"),
        ("H2_M2_GatedAsym_cal_toof", "H2-M2 (Cal+t*)", "#f59e0b"),
    ]
    x = np.arange(len(bms))
    w = 0.19
    for idx, (mk, ml, col) in enumerate(m_keys):
        vals = [float(cm[(cm["benchmark"] == b) & (cm["model"] == mk)]["fpr"].iloc[0]) * 100.0 for b in bms]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=ml, color=col, edgecolor="#1e293b", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhline(10.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Tran KPI-03 (10%)")
    ax.set_xticks(x)
    ax.set_xticklabels(bm_lbls)
    ax.set_ylabel("FPR to oan (%) — cang thap cang tot")
    ax.set_title("(A) Giam FPR to oan tu DeBERTa -> M0 -> M1 -> M2")
    ax.set_ylim(0, 65)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True)

    # Panel B: OpSpam 6 cells polarity x len_bin (Error rate M0 vs M2 vs DeBERTa)
    ax = axes[1]
    cells_order = ["neg|ngan", "neg|trung_binh", "neg|dai", "pos|ngan", "pos|trung_binh", "pos|dai"]
    op_6 = sl[(sl["benchmark"] == "v1_opspam") & (sl["slice_col"] == "polarity_x_len")]
    xc = np.arange(len(cells_order))
    w2 = 0.26
    for idx, (mk, ml, col) in enumerate([
        ("DeBERTa_v3", "DeBERTa-v3", "#94a3b8"),
        ("Qwen3B_M0_at05", "Qwen M0@0.5", "#3b82f6"),
        ("H2_M2_cal_toof", "H2-M2 (Cal+t*)", "#f59e0b"),
    ]):
        sub = op_6[op_6["model"] == mk].set_index("slice_val")
        vals = [float(sub.loc[c, "error_rate"]) * 100.0 for c in cells_order]
        bars = ax.bar(xc + (idx - 1) * w2, vals, width=w2, label=ml, color=col, edgecolor="#1e293b", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xc)
    ax.set_xticklabels([c.replace("|", "\n") for c in cells_order])
    ax.set_ylabel("Ty le loi (%)")
    ax.set_title("(B) v1_opspam: Ty le loi tren 6 o polarity x do dai")
    ax.set_ylim(0, 34)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # Panel C: v1_deception writer_type & domain error rate (killer discovery!)
    ax = axes[2]
    wt = sl[(sl["benchmark"] == "v1_deception") & (sl["slice_col"] == "writer_type")]
    wt_order = ["employee", "customer", "turker", "turker_or_employee"]
    wt_lbls = ["Hotel Employee\n(Gia, N=56)", "Customer\n(That, N=239)", "MTurk Hotel\n(Gia, N=160)", "Doc/Rest Fake\n(Gia, N=111)"]
    xw = np.arange(len(wt_order))
    for idx, (mk, ml, col) in enumerate([
        ("DeBERTa_v3", "DeBERTa-v3", "#94a3b8"),
        ("Qwen3B_M0_at05", "Qwen M0@0.5", "#3b82f6"),
        ("H2_M2_cal_toof", "H2-M2 (Cal+t*)", "#f59e0b"),
    ]):
        sub = wt[wt["model"] == mk].set_index("slice_val")
        vals = [float(sub.loc[k, "error_rate"]) * 100.0 for k in wt_order]
        bars = ax.bar(xw + (idx - 1) * w2, vals, width=w2, label=ml, color=col, edgecolor="#1e293b", linewidth=0.5)
        for bar, v, wt_key in zip(bars, vals, wt_order):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold" if wt_key == "employee" else "normal")
    ax.set_xticks(xw)
    ax.set_xticklabels(wt_lbls, fontsize=8.0)
    ax.set_ylabel("Ty le du doan sai (%)")
    ax.set_title("(C) v1_deception: Diem mu 'Employee' (19.6% FN vs 4.4% Turker)")
    ax.set_ylim(0, 36)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "t45_llm_confusion_and_slices.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: 4-quadrant profile (C7 §7.10b) + 50-sample causes + Greyzone A6 ---
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), dpi=180)
    fig.suptitle(
        "Task 45 (Phan Hai) — Ho so 4 goc TP/FN/FP/TN (C7 §7.10b), 50 mau sai thu cong & Vung xam A6",
        fontsize=11.8, fontweight="bold", y=0.98,
    )

    # Panel A: 4-quadrant medians for H2-M2 on v1_opspam
    ax = axes[0]
    prof = tables["profiles"]
    p_op = prof[(prof["benchmark"] == "v1_opspam") & (prof["model"] == "H2_M2_cal_toof")].set_index("quadrant")
    quads = ["TP", "FP", "FN", "TN"]
    feats_q = [
        ("median_rate_1st_sg", "Ngoi 1 so it (1sg)", "#ef4444"),
        ("median_rate_spatial", "Tu khong gian (spatial)", "#2563eb"),
        ("median_rate_superlative", "Tu tot bac (superl.)", "#f59e0b"),
        ("median_rate_digits", "Chu so (digits)", "#10b981"),
    ]
    xq = np.arange(len(quads))
    wq = 0.19
    for idx, (col_f, lbl_f, c_hex) in enumerate(feats_q):
        vals = [float(p_op.loc[q, col_f]) for q in quads]
        ax.bar(xq + (idx - 1.5) * wq, vals, width=wq, label=lbl_f, color=c_hex, edgecolor="#1e293b", linewidth=0.45)
    ax.set_xticks(xq)
    ax.set_xticklabels([f"{q}\n(n={int(p_op.loc[q, 'n'])})" for q in quads])
    ax.set_ylim(0, 6.4)
    ax.set_ylabel("Trung vi tan suat (/100 tu)")
    ax.set_title("(A) Ho so 4 goc H2-M2 (v1_opspam) — Tai sao FP & FN xay ra")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True)

    # Panel B: 50-sample root causes horizontal bar
    ax = axes[1]
    s50 = tables["samples50"]
    rc_counts = s50.groupby(["root_cause", "benchmark"]).size().unstack(fill_value=0)
    rc_counts["total"] = rc_counts.sum(axis=1)
    rc_counts = rc_counts.sort_values("total", ascending=True)
    y_pos = np.arange(len(rc_counts))
    op_v = rc_counts.get("v1_opspam", pd.Series(0, index=rc_counts.index)).values
    dec_v = rc_counts.get("v1_deception", pd.Series(0, index=rc_counts.index)).values
    ax.barh(y_pos, op_v, color="#3b82f6", label="v1_opspam (25 mau)", edgecolor="#1e293b", linewidth=0.4)
    ax.barh(y_pos, dec_v, left=op_v, color="#f97316", label="v1_deception phi-OpSpam (25 mau)", edgecolor="#1e293b", linewidth=0.4)
    for yp_i, tot in zip(y_pos, rc_counts["total"].values):
        ax.text(tot + 0.18, yp_i, str(int(tot)), va="center", fontsize=8.0, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(rc_counts.index.tolist(), fontsize=7.6)
    ax.set_xlabel("So mau (/50 mau duy nhat)")
    ax.set_title("(B) Phan nhom nguyen nhan 50 mau doc thu cong")
    ax.set_xlim(0, max(rc_counts["total"].values) + 2.2)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)

    # Panel C: Grey-zone A6 trade-off (Auto FPR vs Queue rate)
    ax = axes[2]
    gz = tables["greyzone"]
    for bm, ls, mk_sh in [("v1_opspam", "-", "o"), ("v1_deception", "--", "s"), ("cross_domain", ":", "^")]:
        sub_m2 = gz[(gz["benchmark"] == bm) & (gz["model"] == "H2_M2_cal_toof")].sort_values("margin")
        sub_m0 = gz[(gz["benchmark"] == bm) & (gz["model"] == "Qwen3B_M0_at05")].sort_values("margin")
        ax.plot(sub_m2["queue_rate"] * 100, sub_m2["auto_fpr"] * 100, linestyle=ls, marker=mk_sh,
                linewidth=1.8, markersize=5.2, label=f"H2-M2 ({bm})")
        if bm == "cross_domain":
            ax.plot(sub_m0["queue_rate"] * 100, sub_m0["auto_fpr"] * 100, linestyle="-.", marker="x",
                    linewidth=1.4, color="#64748b", label="M0@0.5 (cross_domain)")
    ax.axhline(10.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Tran KPI-03 (10%)")
    ax.axvline(20.0, color="#7c3aed", linestyle=":", linewidth=1.1, label="Tran queue KPI-04 (20%)")
    ax.set_xlabel("Ty le gui hang doi thu cong A6 (%)")
    ax.set_ylabel("FPR to oan ca tu dong (%)")
    ax.set_title("(C) Tac dong vung xam A6 (margin = 0 -> 0.20)")
    ax.set_xlim(-0.5, 25)
    ax.set_ylim(0, 32)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "t45_llm_outcome_and_causes.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Explainability — Permutation Importance + Noise Control (C7 §7.10a) & DeBERTa IG ---
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.8), dpi=180)
    fig.suptitle(
        "Task 45 (Phan Hai) — Giai thich toan cuc (Permutation Importance + Nhieu doi chung) & Cuc bo (DeBERTa-v3 IG 20 buoc)",
        fontsize=11.4, fontweight="bold", y=0.98,
    )

    # Panel A: Permutation Importance predicting gate_m2 on v1_deception (with 2 noise controls!)
    ax = axes[0]
    pi_sub = imp_df[(imp_df["benchmark"] == "v1_deception") & (imp_df["target"] == "gate_m2")].sort_values("perm_r2_drop_mean", ascending=True)
    y_pi = np.arange(len(pi_sub))
    colors_pi = ["#ef4444" if is_n else "#2563eb" for is_n in pi_sub["is_noise_control"]]
    ax.barh(y_pi, pi_sub["perm_r2_drop_mean"], xerr=pi_sub["perm_r2_drop_std"], color=colors_pi,
            edgecolor="#1e293b", linewidth=0.45, capsize=2.5, alpha=0.9)
    ax.axvline(0.0, color="#0f172a", linewidth=0.8)
    for yi, (val, sd_v, is_n) in enumerate(zip(pi_sub["perm_r2_drop_mean"], pi_sub["perm_r2_drop_std"], pi_sub["is_noise_control"])):
        x_txt = max(val + sd_v, 0.0) + 0.014
        ax.text(x_txt, yi, f"{val:+.4f}" + (" [NHIEU]" if is_n else ""), va="center",
                fontsize=7.6, fontweight="bold" if is_n else "normal", color="#dc2626" if is_n else "#0f172a")
    ax.set_xlim(-0.035, float((pi_sub["perm_r2_drop_mean"] + pi_sub["perm_r2_drop_std"]).max()) + 0.14)
    ax.set_yticks(y_pi)
    ax.set_yticklabels(pi_sub["feature"].tolist(), fontsize=8.2)
    r2_oof = float(pi_sub["surrogate_oof_r2"].iloc[0])
    ax.set_xlabel("Muc giam R² khi xao tron cot (5-fold OOF, 20 lan lap)")
    ax.set_title(f"(A) Permutation Importance giai thich cong g cua H2-M2 (v1_deception, OOF R²={r2_oof:.3f})")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: DeBERTa-v3 Integrated Gradients on 2 iconic cases (Hardest FN S1_neg_d_hilton_10 vs Doctor ALL-CAPS Fake S1b_2402)
    ax = axes[1]
    cases_map = {c["review_id"]: c for c in loc_payload["deberta_ig_and_occlusion_cases"]}
    c_fn = cases_map["S1_neg_d_hilton_10"]
    c_doc = cases_map["S1b_2402"]
    items = (
        [(f"[Doc Fake] {w['word']}", w["ig_score"]) for w in c_doc["top_gia_words_ig"][:4]]
        + [(f"[Doc Fake] {w['word']}", w["ig_score"]) for w in c_doc["top_that_words_ig"][:2]]
        + [(f"[Hilton FN] {w['word']}", w["ig_score"]) for w in c_fn["top_that_words_ig"][:4]]
        + [(f"[Hilton FN] {w['word']}", w["ig_score"]) for w in c_fn["top_gia_words_ig"][:2]]
    )
    items = sorted(items, key=lambda kv: kv[1])
    lbls_ig = [k for k, _ in items]
    vals_ig = [v for _, v in items]
    cols_ig = ["#dc2626" if v > 0 else "#0284c7" for v in vals_ig]
    y_ig = np.arange(len(items))
    ax.barh(y_ig, vals_ig, color=cols_ig, edgecolor="#1e293b", linewidth=0.45, alpha=0.9)
    ax.axvline(0.0, color="#0f172a", linewidth=0.9)
    span = max(abs(min(vals_ig)), abs(max(vals_ig)), 0.1)
    ax.set_xlim(min(vals_ig) - 0.25 * span, max(vals_ig) + 0.28 * span)
    for yi, v in enumerate(vals_ig):
        ha = "left" if v >= 0 else "right"
        off = 0.025 * span if v >= 0 else -0.025 * span
        ax.text(v + off, yi, f"{v:+.3f}", va="center", ha=ha, fontsize=7.6)
    ax.set_yticks(y_ig)
    ax.set_yticklabels(lbls_ig, fontsize=8.0)
    ax.set_xlabel("Dong gop Integrated Gradients vao logit(Gia) - logit(That)  [Do: day Gia | Xanh: day That]")
    ax.set_title("(B) DeBERTa-v3 Integrated Gradients (Gauss-Legendre 20) — Hilton FN vs Doctor Fake")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "t45_llm_explainability_ig_perm.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 45 (Phan Hai): T2 Transformer/LLM & Huong 2 Error Analysis + Explainability")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "06_Results" / "b7_danh_gia" / "id45_t2_llm_outputs",
        help="Thu muc xuat CSV/JSON/PNG",
    )
    parser.add_argument(
        "--tok-dir",
        type=Path,
        default=REPO_ROOT / "Y_DRAFT_TASK" / "draft_task_45" / "work" / "deberta_tok",
        help="Thu muc luu tokenizer cuc bo DeBERTa-v3",
    )
    parser.add_argument("--ig-steps", type=int, default=20)
    parser.add_argument("--reuse-ig", action="store_true", help="Tai su dung t45_llm_local_explanations.json da co de ve lai bieu do nhanh")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print("[1/4] Loading val splits (SHA-256 verified) & 5-seed ensemble predictions...", flush=True)
    merged = load_val_and_predictions()

    print("[2/4] Building confusion, agreement, 4-quadrant profile, slices, greyzone & 50 audited samples...", flush=True)
    tables = build_core_tables(merged, out_dir)

    print("[3/4] Running Permutation Importance (+ 2 noise control cols) & Gate g correlation...", flush=True)
    imp_df = run_permutation_and_gate_analysis(merged, out_dir)

    ig_json = out_dir / "t45_llm_local_explanations.json"
    if args.reuse_ig and ig_json.exists():
        print("[4/4] Reusing existing DeBERTa-v3 IG JSON...", flush=True)
        loc_payload = json.loads(ig_json.read_text(encoding="utf-8"))
    else:
        print("[4/4] Running DeBERTa-v3 20-step Integrated Gradients + Word Occlusion on 10 val cases...", flush=True)
        loc_payload = run_deberta_local_explainability(merged, out_dir, args.tok_dir, ig_steps=args.ig_steps)

    print("[Charts] Rendering 3 publication-grade figures...", flush=True)
    plot_charts(tables, imp_df, loc_payload, out_dir)

    print(f"DONE Task 45 (Phan Hai) in {time.time()-t_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
