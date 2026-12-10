# DS317 Source Code

## Scope
Shared source code, configuration, reproducible notebooks, scripts, demo, and tests for the DS317 Group 4 project.

## Repository rules

- Run commands from the `DoAnFinal` root.
- Add `03_SourceCode` to `PYTHONPATH`, or run notebooks with the repository root as the working directory.
- Read data through `src.data.load_split(name)` once the locked split is available.
- Use `src.paths.ROOT`; do not add machine-specific absolute paths.
- Read seeds from `configs/seeds.yaml`; ordinary runs use 317 and stability runs use 2026–2030.
- Notebooks call functions in `src`; they must not duplicate pipeline logic.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r 03_SourceCode\requirements.txt
python -c "import nltk; nltk.download('vader_lexicon')"
```

> Lưu ý: Gói `torch>=2.5` trong `requirements.txt` cài trực tiếp từ PyPI chuẩn (tương thích Python 3.13 trên Windows/CPU mà không cần cấu hình thêm).

## Clean-machine reproduction order (`v1_opspam` / `v1_deception`)

1. Tải 3 tệp dữ liệu thô (`04_Data/raw/`) hoặc bộ split đã khóa (`04_Data/processed/v1_opspam/`, `v1_deception/`) từ Google Drive theo `04_Data/raw/NGUON.md` và `04_Data/processed/README.md`.
2. Tải các tệp checkpoint Demo `.joblib` về `05_Model/` theo `05_Model/README.md`.
3. Thứ tự chạy pipeline lõi trên CPU:
   - `03_SourceCode/notebooks/01_build_dataset.ipynb` (tạo bản interim từ raw)
   - `03_SourceCode/notebooks/03_eda.ipynb` (EDA trên split khóa `v1_*`)
   - `03_SourceCode/scripts/02_baseline_t1_v1.py` và `03_SourceCode/notebooks/ID_14_baseline_t2.ipynb` (sinh OOF baseline T1/T2 — **tiền điều kiện của `04_cldl.ipynb`**)
   - `03_SourceCode/notebooks/04_cldl.ipynb` (kiểm toán CLDL & Cleanlab)
   - `03_SourceCode/notebooks/05_phan_tich.ipynb` (khai phá cụm, ngoại lai, luật kết hợp)
   - Bước 5 làm giàu & phân tích cơ chế trên `v1`: chạy các script `05_enrich_b5.py`, `07_task37_danh_gia_b5_v1.py`, `08_task37_2tier_clusters_v1.py`, `09_task49_phan_tich_vi_sao_v1.py`, `10_task49_huong2_mechanism_v1.py`. *(Hai notebook di sản bản `v0` là `07_h0_h3_thu_gon.ipynb` và `08_u1_ho_so.ipynb` đã được lưu trữ tại `03_SourceCode/notebooks/_v0_s1_hollenbeck/`.)*

## Smoke test & Demo

```powershell
$env:PYTHONPATH = "03_SourceCode"
pytest 03_SourceCode\tests -q
streamlit run 03_SourceCode\demo\app.py
```
