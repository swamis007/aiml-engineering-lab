# Day 3 Cleaning Summary: `application_train.csv`

## Overview
- **Input shape:** 307,511 rows × 122 columns
- **Output shape:** 307,511 rows × 134 columns
- **Output artifact:** `data/application_train_clean.parquet` (31.41 MB, gitignored)
- **`DAYS_EMPLOYED == 365243` masked:** 55,374
- **`CODE_GENDER == 'XNA'` masked:** 4

## Engineered Columns & Null Counts

| Column | Null Count |
| :--- | ---: |
| `DAYS_EMPLOYED_ANOM` | 0 |
| `AGE_YEARS` | 0 |
| `YEARS_EMPLOYED` | 55,374 |
| `CREDIT_TO_INCOME` | 0 |
| `ANNUITY_TO_INCOME` | 12 |
| `CREDIT_TERM` | 12 |
| `GOODS_TO_CREDIT` | 278 |
| `INCOME_PER_FAM_MEMBER` | 2 |
| `EMPLOYED_TO_AGE` | 55,374 |
| `EXT_SOURCE_MEAN` | 172 |
| `EXT_SOURCE_MISSING_COUNT` | 0 |
| `ROW_NULL_COUNT` | 0 |

## Leakage Policy
- Only row-level, deterministic transforms run here (no medians, means, or quantile caps fitted on the full dataset).
- Imputers, encoders, and scalers will be fitted strictly inside train/validation splits in Phase 2.
