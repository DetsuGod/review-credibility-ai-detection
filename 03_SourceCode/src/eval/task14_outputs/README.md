# Task 14 (`v1`) — Artifacts Summary in `03_SourceCode/src/eval/task14_outputs/`

- Module: `03_SourceCode/src/eval/baseline_t2.py`
- Notebook: `03_SourceCode/notebooks/ID_14_baseline_t2.ipynb`
- Full report: `06_Results/b6_mo_hinh/ID_14_baseline_t2.md`
- Tests: `03_SourceCode/tests/test_baseline_t2.py`
- Summary metrics JSON: `03_SourceCode/src/eval/task14_outputs/task14_baseline_v1_summary.json`
- Diagnostic figure: `03_SourceCode/src/eval/task14_outputs/task14_baseline_val_diagnostics.png`

## Highlight Metrics (`val`)
- `v1_opspam` (`N_val = 319`, S1): `Rule Macro-F1 = 0.5855` -> `TF-IDF+LR(text_only) = 0.8527` (CI95 `[0.8149, 0.8902]`, `ROC-AUC = 0.9149`, `FPR = 15.09%`) -> `TF-IDF+LR(text+polarity) = 0.8558` (`delta = +0.0031`, not significant).
- `v1_deception` (`N_val = 566`): `Rule Macro-F1 = 0.5956` -> `TF-IDF+LR(text_only) = 0.7508` (CI95 `[0.7125, 0.7855]`, `ROC-AUC = 0.8873`, `FPR = 47.70%`) -> `TF-IDF+LR(text+polarity) = 0.7606` (`delta = +0.0099`) -> `TF-IDF+LR(text_only, balanced) = 0.7943` (`FPR = 25.52%`).
- `OTT 4-fold (train+val, folds [1,2,4,5])`: `Macro-F1 = 0.8723 +- 0.0225`.
- `Cross-domain (train v1_opspam -> val v1_deception non-OpSpam, N=247)`: `Macro-F1 = 0.6789`, `ROC-AUC = 0.7575`, `FPR = 37.50%`.
