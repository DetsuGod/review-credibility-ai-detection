-- ============================================================================
-- STAR SCHEMA DDL (GOLD LAYER) — DO AN DS317 NHOM 4 (BUOC 2 / TASK 27)
-- Tuong thich cu phap SQL chuan & Spark/Delta Lakehouse (chi tiet partition o comment)
-- Tham chieu: KE_HOACH_DO_AN_DS317.md (§12.3), Notebook GV C5 §4.3, §7.4
-- ============================================================================

-- 1. Bang chieu 1: Thong tin review (khoa an danh van ban bang SHA-256)
CREATE TABLE IF NOT EXISTS dim_review (
    review_key       INTEGER PRIMARY KEY,
    review_id        TEXT NOT NULL UNIQUE,      -- Business key: S1_... hoac S2_...
    source           TEXT NOT NULL CHECK (source IN ('S1', 'S2')),
    text_sha256      TEXT NOT NULL,             -- Bam noi dung, khong luu raw text nhay cam
    char_len         INTEGER NOT NULL,
    word_len         INTEGER NOT NULL,
    length_band      TEXT NOT NULL CHECK (length_band IN ('short', 'medium', 'long')),
    rating           INTEGER CHECK (rating BETWEEN 1 AND 5),
    has_title        INTEGER NOT NULL CHECK (has_title IN (0, 1)),
    n_helpful        REAL,
    n_photos         REAL
);

-- 2. Bang chieu 2: Thong tin san pham / cum nhom review
CREATE TABLE IF NOT EXISTS dim_product (
    product_key          INTEGER PRIMARY KEY,
    product_id           TEXT NOT NULL UNIQUE,  -- ASIN (S1) hoac cluster_dup_id (S2)
    category_raw         TEXT,                  -- Chi S2 co; S1 = NULL (tranh ro ri o Tang 1)
    n_reviews_in_split   INTEGER NOT NULL,
    product_avg_rating   REAL
);

-- 3. Bang chieu 3: Phien ban mo hinh & nguong quyet dinh (Champion - Challenger)
CREATE TABLE IF NOT EXISTS dim_model (
    model_key            INTEGER PRIMARY KEY,
    model_version        TEXT NOT NULL UNIQUE,
    tier1_model          TEXT NOT NULL,         -- Vi du: DeBERTa-v3-base_CoCoDet
    tier2_model          TEXT NOT NULL,         -- Vi du: DeBERTa-v3-base_TextMeta
    tau1_threshold       REAL NOT NULL,         -- Nguong Tang 1 (chon tren OOF)
    tau2_threshold       REAL NOT NULL,         -- Nguong Tang 2 (chon tren OOF)
    is_champion          INTEGER NOT NULL CHECK (is_champion IN (0, 1)),
    seed                 INTEGER NOT NULL,      -- Mac dinh 317; stability 2026..2030
    checkpoint_sha256    TEXT NOT NULL          -- Khoa toan ven trong 05_Model/checkpoint_lock.json
);

-- 4. Bang chieu 4: Thoi gian theo lo nap (Partition Pruning key)
CREATE TABLE IF NOT EXISTS dim_time (
    time_key             INTEGER PRIMARY KEY,   -- Dinh dang YYYYMMDD
    batch_id             TEXT NOT NULL UNIQUE,
    batch_date           TEXT NOT NULL,         -- YYYY-MM-DD (Khoa phan vung vat ly tren Delta)
    year                 INTEGER NOT NULL,
    quarter              INTEGER NOT NULL,
    month                INTEGER NOT NULL,
    week_of_year         INTEGER NOT NULL
);

-- 5. Bang chieu 5: Phien ban du lieu (Delta Time Travel V0-V3)
CREATE TABLE IF NOT EXISTS dim_data_version (
    data_version_key     INTEGER PRIMARY KEY,
    version_code         TEXT NOT NULL,         -- V0 (Raw), V1 (Clean), V2 (Post-Gate), V3 (Enrich)
    delta_commit_version INTEGER NOT NULL,      -- Phien ban commit tren Delta log
    split_name           TEXT NOT NULL CHECK (split_name IN ('train', 'val', 'test', 'prod')),
    dataset_sha256       TEXT NOT NULL,
    created_at           TEXT NOT NULL
);

-- 6. Bang Fact chinh: fact_review_moderation
-- Hat du lieu (Grain): 1 review x 1 lan cham diem x 1 phien ban mo hinh
-- Tren Delta/Spark: USING DELTA PARTITIONED BY (batch_date)
CREATE TABLE IF NOT EXISTS fact_review_moderation (
    moderation_id        TEXT PRIMARY KEY,
    review_key           INTEGER NOT NULL,
    product_key          INTEGER NOT NULL,
    model_key            INTEGER NOT NULL,
    time_key             INTEGER NOT NULL,
    data_version_key     INTEGER NOT NULL,
    batch_date           TEXT NOT NULL,         -- Du thua co chu dich de Partition Pruning
    p_ai                 REAL NOT NULL CHECK (p_ai >= 0.0 AND p_ai <= 1.0),
    p_fake               REAL CHECK (p_fake >= 0.0 AND p_fake <= 1.0),
    y_pred_3class        INTEGER NOT NULL CHECK (y_pred_3class IN (0, 1, 2)),
    y_true_3class        INTEGER CHECK (y_true_3class IN (0, 1, 2)), -- NULL neu chua co delayed label
    action_code          TEXT NOT NULL CHECK (action_code IN ('allow', 'queue', 'block_ai', 'block_fake')),
    is_queued            INTEGER NOT NULL CHECK (is_queued IN (0, 1)),
    is_flagged_ai        INTEGER NOT NULL CHECK (is_flagged_ai IN (0, 1)),
    is_flagged_fake      INTEGER NOT NULL CHECK (is_flagged_fake IN (0, 1)),
    -- Cac co dem goc cong duoc (additive base counts) de tinh do do khong cong duoc trong OLAP:
    is_tp_fake           INTEGER CHECK (is_tp_fake IN (0, 1)),
    is_fp_authentic      INTEGER CHECK (is_fp_authentic IN (0, 1)),
    is_fn_fake           INTEGER CHECK (is_fn_fake IN (0, 1)),
    is_tn_authentic      INTEGER CHECK (is_tn_authentic IN (0, 1)),
    latency_ms           REAL NOT NULL,
    created_at           TEXT NOT NULL,
    FOREIGN KEY (review_key)       REFERENCES dim_review(review_key),
    FOREIGN KEY (product_key)      REFERENCES dim_product(product_key),
    FOREIGN KEY (model_key)        REFERENCES dim_model(model_key),
    FOREIGN KEY (time_key)         REFERENCES dim_time(time_key),
    FOREIGN KEY (data_version_key) REFERENCES dim_data_version(data_version_key)
);

-- 7. Bang Fact tuy chon cho trang BI CLDL: fact_dq_check
-- Hat du lieu (Grain): 1 quy tac CLDL (Q-01..Q-18) x 1 lo nap x 1 phien ban du lieu
CREATE TABLE IF NOT EXISTS fact_dq_check (
    dq_check_id          TEXT PRIMARY KEY,
    time_key             INTEGER NOT NULL,
    data_version_key     INTEGER NOT NULL,
    rule_id              TEXT NOT NULL,
    dimension            TEXT NOT NULL CHECK (dimension IN (
                             'completeness', 'uniqueness', 'timeliness',
                             'validity', 'accuracy', 'consistency'
                         )),
    n_rows_checked       INTEGER NOT NULL,
    n_violations         INTEGER,               -- NULL neu NOT_MEASURABLE
    pass_rate            REAL,                  -- NULL neu NOT_MEASURABLE
    gate_status          TEXT NOT NULL CHECK (gate_status IN ('PASS', 'WARN', 'QUARANTINE', 'NOT_MEASURABLE')),
    checked_at           TEXT NOT NULL,
    FOREIGN KEY (time_key)         REFERENCES dim_time(time_key),
    FOREIGN KEY (data_version_key) REFERENCES dim_data_version(data_version_key)
);

-- Chi muc ho tro truy van OLAP va Partition Pruning tren ban SQL cuc bo
CREATE INDEX IF NOT EXISTS idx_fact_mod_batch ON fact_review_moderation(batch_date, model_key);
CREATE INDEX IF NOT EXISTS idx_fact_dq_time   ON fact_dq_check(time_key, dimension);

-- ============================================================================
-- VI DU TRUY VAN OLAP TINH DO DO KHONG CONG DUOC (C5 §4.3):
-- Quy tac: Lay ty le cua tong (SUM / SUM), TUYET DOI KHONG AVG(ty_le)!
-- ============================================================================
-- SELECT
--     t.year,
--     t.month,
--     m.model_version,
--     COUNT(*) AS total_reviews,
--     SUM(f.is_queued) * 1.0 / COUNT(*) AS queue_rate,
--     SUM(f.is_tp_fake) * 1.0 / NULLIF(SUM(f.is_tp_fake) + SUM(f.is_fn_fake), 0) AS recall_fake,
--     SUM(f.is_fp_authentic) * 1.0 / NULLIF(SUM(f.is_fp_authentic) + SUM(f.is_tn_authentic), 0) AS fpr_to_oan
-- FROM fact_review_moderation f
-- JOIN dim_time t  ON f.time_key = t.time_key
-- JOIN dim_model m ON f.model_key = m.model_key
-- WHERE f.y_true_3class IS NOT NULL
-- GROUP BY t.year, t.month, m.model_version;
