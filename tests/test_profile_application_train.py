import numpy as np
import pandas as pd

from modules.m01.profile_application_train import (
    DAYS_EMPLOYED_SENTINEL,
    main,
    profile_dataframe,
    render_markdown,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "CODE_GENDER": ["F", "M", "XNA"],
            "AMT_INCOME_TOTAL": [100_000.0, 50_000.0, 0.0],
            "AMT_CREDIT": [200_000.0, 250_000.0, 100_000.0],
            "AMT_ANNUITY": [10_000.0, 15_000.0, 5_000.0],
            "AMT_GOODS_PRICE": [180_000.0, 250_000.0, 100_000.0],
            "CNT_FAM_MEMBERS": [2.0, 1.0, 0.0],
            "DAYS_BIRTH": [-14_610, -10_957, -18_262],
            "DAYS_EMPLOYED": [-1_000, DAYS_EMPLOYED_SENTINEL, -500],
            "EXT_SOURCE_1": [0.5, np.nan, np.nan],
            "EXT_SOURCE_2": [0.6, 0.3, 0.8],
            "EXT_SOURCE_3": [0.7, np.nan, 0.4],
        }
    )


def test_profile_dataframe_catches_imbalance_anomalies_and_safe_ratios():
    report = profile_dataframe(_sample_df(), source_name="sample.csv")

    assert report["rows"] == 3
    assert report["cols"] == 13
    assert report["id_info"]["unique"] is True
    assert report["target_info"]["default_count"] == 1
    assert report["cols_with_missing"] == 2
    assert report["cols_over_50pct_missing"] == 1
    assert report["anomalies"]["days_employed_sentinel_count"] == 1
    assert report["anomalies"]["code_gender_xna_count"] == 1
    assert report["anomalies"]["non_positive_amt"] == {"AMT_INCOME_TOTAL": 1}
    assert report["ratios"]["CREDIT_TO_INCOME"]["count"] == 2
    assert report["ratios"]["INCOME_PER_FAM_MEMBER"]["count"] == 2
    assert "XNA" in report["rare_categories"]["CODE_GENDER"]


def test_main_writes_markdown_report(tmp_path):
    csv_path = tmp_path / "app_sample.csv"
    out_path = tmp_path / "profile.md"
    _sample_df().to_csv(csv_path, index=False)

    exit_code = main(["--input", str(csv_path), "--output", str(out_path)])
    assert exit_code == 0
    assert out_path.exists()

    text = out_path.read_text(encoding="utf-8")
    assert "app_sample.csv" in text
    assert str(DAYS_EMPLOYED_SENTINEL) in text
    assert "CREDIT_TO_INCOME" in text


def test_render_markdown_includes_ratio_and_target_sections():
    md = render_markdown(profile_dataframe(_sample_df()))
    assert "Target imbalance" in md
    assert "33.33%" in md
