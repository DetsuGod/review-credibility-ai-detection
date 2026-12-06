"""Đo lường và giám sát CLDL (task 21, Bước 4) cho lược đồ v1-opspam và v1-deception.

Hàm bàn giao cho trang BI CLDL (task 43, Khánh):
- ``score_quality(df)`` -> điểm 6 khía cạnh từng review; ``summarize(scores, by=...)`` -> điểm bảng/nhóm;
- ``psi(ref, cur)`` -> Population Stability Index giữa lô tham chiếu và lô mới (dùng lại ``src.data.split.psi``).
"""
from src.data.split import psi
from src.quality.dq import (DIMENSIONS, accuracy, add_labels, completeness, consistency, duplicate_flags,
                            harmonize_category, impute_column, label_issues, missing_matrix,
                            normalize_text, polarity_from_rating, rules_table, score_quality,
                            simulated_batches, summarize, timeliness, uniqueness, validity)

__all__ = ["DIMENSIONS", "accuracy", "add_labels", "completeness", "consistency", "duplicate_flags",
           "harmonize_category", "impute_column", "label_issues", "missing_matrix", "normalize_text",
           "polarity_from_rating", "psi", "rules_table", "score_quality", "simulated_batches", "summarize",
           "timeliness", "uniqueness", "validity"]
