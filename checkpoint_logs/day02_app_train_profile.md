# Data Profile: `application_train.csv`

## Overview
- **Shape:** 307,511 rows × 122 columns
- **In-memory size:** 504.99 MB
- **Duplicate rows:** 0
- **Dtypes:** {'float64': 65, 'int64': 41, 'str': 16}
- **Primary key (`SK_ID_CURR`):** unique=True, distinct=307,511, nulls=0
- **Target imbalance (`TARGET`):** 24,825 defaults (**8.07%**); counts={'0': 282686, '1': 24825}

## Missing Values
- **Columns with any missing value:** 67 / 122
- **Columns with >50% missing:** 41

| Column | Missing | % Missing | Dtype |
| :--- | ---: | ---: | :--- |
| `COMMONAREA_MEDI` | 214,865 | 69.87% | `float64` |
| `COMMONAREA_AVG` | 214,865 | 69.87% | `float64` |
| `COMMONAREA_MODE` | 214,865 | 69.87% | `float64` |
| `NONLIVINGAPARTMENTS_MEDI` | 213,514 | 69.43% | `float64` |
| `NONLIVINGAPARTMENTS_MODE` | 213,514 | 69.43% | `float64` |
| `NONLIVINGAPARTMENTS_AVG` | 213,514 | 69.43% | `float64` |
| `FONDKAPREMONT_MODE` | 210,295 | 68.39% | `str` |
| `LIVINGAPARTMENTS_MODE` | 210,199 | 68.35% | `float64` |
| `LIVINGAPARTMENTS_MEDI` | 210,199 | 68.35% | `float64` |
| `LIVINGAPARTMENTS_AVG` | 210,199 | 68.35% | `float64` |
| `FLOORSMIN_MODE` | 208,642 | 67.85% | `float64` |
| `FLOORSMIN_MEDI` | 208,642 | 67.85% | `float64` |
| `FLOORSMIN_AVG` | 208,642 | 67.85% | `float64` |
| `YEARS_BUILD_MODE` | 204,488 | 66.50% | `float64` |
| `YEARS_BUILD_MEDI` | 204,488 | 66.50% | `float64` |
| `YEARS_BUILD_AVG` | 204,488 | 66.50% | `float64` |
| `OWN_CAR_AGE` | 202,929 | 65.99% | `float64` |
| `LANDAREA_AVG` | 182,590 | 59.38% | `float64` |
| `LANDAREA_MEDI` | 182,590 | 59.38% | `float64` |
| `LANDAREA_MODE` | 182,590 | 59.38% | `float64` |

## Underwriting Ratios & Derived Features

| Feature | Non-null | % Null | Median | P95 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CREDIT_TO_INCOME` | 307,511 | 0.00% | 3.2651 | 9.1567 | 84.7368 |
| `ANNUITY_TO_INCOME` | 307,499 | 0.00% | 0.1628 | 0.3547 | 1.8760 |
| `GOODS_TO_CREDIT` | 307,233 | 0.09% | 0.8938 | 1.0000 | 6.6667 |
| `INCOME_PER_FAM_MEMBER` | 307,509 | 0.00% | 75,000.00 | 225,000.00 | 39,000,000.00 |
| `AGE_YEARS` | 307,511 | 0.00% | 43.1211 | 63.5291 | 69.0732 |
| `EXT_SOURCE_MEAN` | 307,339 | 0.06% | 0.5245 | 0.7254 | 0.8789 |

## Anomaly Checks
- **`DAYS_EMPLOYED == 365243`:** 55,374 rows (18.01%)
- **Positive `DAYS_*` counts:** {'DAYS_EMPLOYED': 55374}
- **`CODE_GENDER == 'XNA'`:** 4 rows
- **Non-positive `AMT_*` values:** none found

| Amount Column | P99 | Max | Max / P99 |
| :--- | ---: | ---: | ---: |
| `AMT_INCOME_TOTAL` | 472,500.00 | 117,000,000.00 | 247.62 |
| `AMT_CREDIT` | 1,854,000.00 | 4,050,000.00 | 2.1800 |
| `AMT_ANNUITY` | 70,006.50 | 258,025.50 | 3.6900 |
| `AMT_GOODS_PRICE` | 1,800,000.00 | 4,050,000.00 | 2.2500 |

## Rare Categories (< 10 rows)
- **`CODE_GENDER`:** {'XNA': 4}
- **`NAME_INCOME_TYPE`:** {'Maternity leave': 5}
- **`NAME_FAMILY_STATUS`:** {'Unknown': 2}
