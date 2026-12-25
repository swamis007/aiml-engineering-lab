import numpy as np
import pandas as pd

from modules.m01.clean_application_train import (
    DAYS_EMPLOYED_SENTINEL,
    clean_application_df,
    main,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "DAYS_EMPLOYED": [-1_000, DAYS_EMPLOYED_SENTINEL, -500],
            "CODE_GENDER": ["F", "XNA", np.nan],
            "AMT_INCOME_TOTAL": [100_000.0, 50_000.0, 0.0],
            "AMT_CREDIT": [200_000.0, 250_000.0, 100_000.0],
            "AMT_ANNUITY": [10_000.0, 0.0, 5_000.0],
            "AMT_GOODS_PRICE": [180_000.0, 250_000.0, 100_000.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0, 0.0],
            "DAYS_BIRTH": [-14_610, -10_957, -18_262],
            "EXT_SOURCE_1": [0.5, np.nan, np.nan],
            "EXT_SOURCE_2": [0.6, 0.3, 0.8],
            "EXT_SOURCE_3": [0.7, np.nan, 0.4],
        }
    )


def test_clean_application_df_masks_sentinels_without_mutating_input():
    raw = _sample_df()
    cleaned, stats = clean_application_df(raw)

    assert raw.loc[1, "DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
    assert stats["days_employed_sentinel_replaced"] == 1
    assert stats["code_gender_xna_replaced"] == 1
    assert cleaned["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1, 0]
    assert pd.isna(cleaned.loc[1, "DAYS_EMPLOYED"])
    assert pd.isna(cleaned.loc[1, "YEARS_EMPLOYED"])
    assert pd.isna(cleaned.loc[1, "EMPLOYED_TO_AGE"])
    assert pd.isna(cleaned.loc[1, "CODE_GENDER"])
    assert pd.isna(cleaned.loc[2, "CREDIT_TO_INCOME"])
    assert pd.isna(cleaned.loc[1, "CREDIT_TERM"])
    assert cleaned.loc[0, "CREDIT_TERM"] == 20.0
    assert cleaned["EXT_SOURCE_MISSING_COUNT"].tolist() == [0, 2, 1]


def test_main_writes_parquet_without_infinities(tmp_path):
    csv_path = tmp_path / "sample.csv"
    parquet_path = tmp_path / "sample_clean.parquet"
    report_path = tmp_path / "summary.md"
    _sample_df().to_csv(csv_path, index=False)

    code = main(
        [
            "--input",
            str(csv_path),
            "--output",
            str(parquet_path),
            "--report",
            str(report_path),
        ]
    )
    assert code == 0
    assert parquet_path.exists()
    assert report_path.exists()

    loaded = pd.read_parquet(parquet_path)
    assert len(loaded) == 3
    assert "CREDIT_TERM" in loaded.columns
    num = loaded.select_dtypes(include="number")
    assert not np.isinf(num.fillna(0.0).to_numpy()).any()