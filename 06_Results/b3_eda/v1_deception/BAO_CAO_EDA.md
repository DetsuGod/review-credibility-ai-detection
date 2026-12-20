# Báo cáo EDA v1-deception (Li 2014), train

Sinh tự động bởi `src/eda/eda_deception.py`. Chỉ dùng train (hình 1 dùng số đếm split).

## Số liệu

- Khách sạn: median số từ Giả 112, Thật 130 (p = 1.91e-06).
- Nhà hàng: median số từ Giả 120, Thật 108 (p = 0.907).
- Bác sĩ: median số từ Giả 96, Thật 76 (p = 0.00011).

## Tín hiệu Ott 2011 theo lĩnh vực (trên 100 từ, Giả vs Thật)

- Khách sạn: Ngôi 1 số ít 4.46 vs 2.70*; Từ không gian 2.14 vs 3.56*; Ngữ cảnh ngoài lề 0.84 vs 0.59*; Từ cảm thán/tột bậc 1.00 vs 0.69*; Chữ số 0.76 vs 2.39*
- Nhà hàng: Ngôi 1 số ít 4.79 vs 2.25*; Từ không gian 0.49 vs 1.06*; Ngữ cảnh ngoài lề 0.84 vs 0.63*; Từ cảm thán/tột bậc 1.07 vs 0.80; Chữ số 0.73 vs 1.83*
- Bác sĩ: Ngôi 1 số ít 7.45 vs 6.09*; Từ không gian 0.30 vs 0.19*; Ngữ cảnh ngoài lề 0.70 vs 0.69; Từ cảm thán/tột bậc 0.69 vs 1.10*; Chữ số 0.40 vs 1.16*

(* p < 0,05, Mann–Whitney)

## Khách sạn theo người viết

- Khách (Thật) (479 dòng): ngôi 1 2.70, không gian 3.56, chữ số 2.39, số từ TB 152.
- Turker (Giả) (480 dòng): ngôi 1 4.70, không gian 2.22, chữ số 0.75, số từ TB 146.
- Nhân viên (Giả) (168 dòng): ngôi 1 3.79, không gian 1.92, chữ số 0.76, số từ TB 79.

## Từ phân biệt (log-odds)

- Khách sạn: Giả `my, chicago, to, luxury, wanted, staying`; Thật `floor, is, location, michigan, small, on`.
- Nhà hàng: Giả `my, definitely, restaurant, me, cooked, decided`; Thật `we, bar, tasty, there, view, get`.
- Bác sĩ: Giả `was, the, me, practice, staff, office`; Thật `she, you, her, is, him, has`.

## Độ giống

- Cosine TF-IDF lớn nhất trong train 0.839, 0 cặp ≥ 0,9.
- Láng giềng gần nhất cùng lĩnh vực 97.3%: lĩnh vực tách bạch về từ vựng.
- Láng giềng gần nhất cùng lớp 72.5%.

## Hình

- `eda_d01_counts.png`
- `eda_d02_length.png`
- `eda_d03_signals.png`
- `eda_d04_log_odds.png`
- `eda_d05_writers.png`
- `eda_d06_sentiment.png`
- `eda_d07_similarity.png`
