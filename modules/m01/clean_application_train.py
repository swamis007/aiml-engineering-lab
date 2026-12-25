"""Day 3 deterministic cleaning and baseline features for application_train.csv."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

DAYS_EMPLOYED_SENTINEL = 365243
EXT_SOURCE_COLS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")


def _safe_divide(num: pd.Series, denom: pd.Series) -> pd.Series:
    """Divide numeric Series, converting zero or negative denominators to NaN."""
    return num / denom.where(denom > 0)


def clean_application_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply row-level, leak-free cleaning and credit-underwriting ratios.

    No dataset-wide statistics (means, medians, quantiles) are fitted here,
    so the exact same function can later run on validation and test sets.
    """
    out = df.copy()
    stats: dict[str, Any] = {
        "rows_in": int(len(df)),
        "cols_in": int(df.shape[1]),
        "days_employed_sentinel_replaced": 0,
        "code_gender_xna_replaced": 0,
        "added_columns": [],
    }

    # 1. Flag and mask DAYS_EMPLOYED sentinel (365243 ≈ 1,000 years in the future)
    if "DAYS_EMPLOYED" in out.columns:
        is_sentinel = out["DAYS_EMPLOYED"].eq(DAYS_EMPLOYED_SENTINEL).fillna(False)
        stats["days_employed_sentinel_replaced"] = int(is_sentinel.sum())
        out["DAYS_EMPLOYED_ANOM"] = is_sentinel.astype("int8")
        out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].astype("float64").mask(is_sentinel)
        stats["added_columns"].append("DAYS_EMPLOYED_ANOM")

    # 2. Mask unspecified CODE_GENDER sentinel ("XNA"); keep ORGANIZATION_TYPE "XNA"
    #    because it aligns with pensioner/unemployed applicants
    if "CODE_GENDER" in out.columns:
        is_xna = out["CODE_GENDER"].eq("XNA").fillna(False)
        stats["code_gender_xna_replaced"] = int(is_xna.sum())
        out["CODE_GENDER"] = out["CODE_GENDER"].mask(is_xna)

    # 3. Human-readable durations (source DAYS_* values are negative before application)
    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365.25
        stats["added_columns"].append("AGE_YEARS")

    if "DAYS_EMPLOYED" in out.columns:
        out["YEARS_EMPLOYED"] = -out["DAYS_EMPLOYED"] / 365.25
        stats["added_columns"].append("YEARS_EMPLOYED")

    # 4. Core credit-underwriting ratios
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["CREDIT_TO_INCOME"] = _safe_divide(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
        stats["added_columns"].append("CREDIT_TO_INCOME")

    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(out.columns):
        out["ANNUITY_TO_INCOME"] = _safe_divide(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
        stats["added_columns"].append("ANNUITY_TO_INCOME")

    if {"AMT_CREDIT", "AMT_ANNUITY"}.issubset(out.columns):
        out["CREDIT_TERM"] = _safe_divide(out["AMT_CREDIT"], out["AMT_ANNUITY"])
        stats["added_columns"].append("CREDIT_TERM")

    if {"AMT_GOODS_PRICE", "AMT_CREDIT"}.issubset(out.columns):
        out["GOODS_TO_CREDIT"] = _safe_divide(out["AMT_GOODS_PRICE"], out["AMT_CREDIT"])
        stats["added_columns"].append("GOODS_TO_CREDIT")

    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"}.issubset(out.columns):
        out["INCOME_PER_FAM_MEMBER"] = _safe_divide(
            out["AMT_INCOME_TOTAL"], out["CNT_FAM_MEMBERS"]
        )
        stats["added_columns"].append("INCOME_PER_FAM_MEMBER")

    if {"YEARS_EMPLOYED", "AGE_YEARS"}.issubset(out.columns):
        out["EMPLOYED_TO_AGE"] = _safe_divide(out["YEARS_EMPLOYED"], out["AGE_YEARS"])
        stats["added_columns"].append("EMPLOYED_TO_AGE")

    # 5. External bureau score aggregates
    present_ext = [c for c in EXT_SOURCE_COLS if c in out.columns]
    if present_ext:
        out["EXT_SOURCE_MEAN"] = out[present_ext].mean(axis=1)
        out["EXT_SOURCE_MISSING_COUNT"] = out[present_ext].isna().sum(axis=1).astype("int8")
        stats["added_columns"].extend(["EXT_SOURCE_MEAN", "EXT_SOURCE_MISSING_COUNT"])

    # 6. Row-level missingness signal across original + engineered columns
    out["ROW_NULL_COUNT"] = out.isna().sum(axis=1).astype("int16")
    stats["added_columns"].append("ROW_NULL_COUNT")

    stats["rows_out"] = int(len(out))
    stats["cols_out"] = int(out.shape[1])
    stats["output_nulls_added_cols"] = {
        col: int(out[col].isna().sum()) for col in stats["added_columns"]
    }
    return out, stats


def render_summary_markdown(
    stats: dict[str, Any],
    input_path: Path,
    output_path: Path,
    output_size_mb: float,
) -> str:
    lines = [
        f"# Day 3 Cleaning Summary: `{input_path.name}`",
        "",
        "## Overview",
        f"- **Input shape:** {stats['rows_in']:,} rows × {stats['cols_in']:,} columns",
        f"- **Output shape:** {stats['rows_out']:,} rows × {stats['cols_out']:,} columns",
        f"- **Output artifact:** `{output_path}` ({output_size_mb:.2f} MB, gitignored)",
        f"- **`DAYS_EMPLOYED == {DAYS_EMPLOYED_SENTINEL}` masked:** "
        f"{stats['days_employed_sentinel_replaced']:,}",
        f"- **`CODE_GENDER == 'XNA'` masked:** {stats['code_gender_xna_replaced']:,}",
        "",
        "## Engineered Columns & Null Counts",
        "",
        "| Column | Null Count |",
        "| :--- | ---: |",
    ]
    for col, null_cnt in stats["output_nulls_added_cols"].items():
        lines.append(f"| `{col}` | {null_cnt:,} |")

    lines.extend(
        [
            "",
            "## Leakage Policy",
            "- Only row-level, deterministic transforms run here (no medians, "
            "means, or quantile caps fitted on the full dataset).",
            "- Imputers, encoders, and scalers will be fitted strictly inside "
            "train/validation splits in Phase 2.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean Home Credit application_train.csv and save Parquet"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/application_train.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/application_train_clean.parquet"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("checkpoint_logs/day03_cleaning_summary.md"),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(
            f"Input CSV not found at {args.input}. Pass --input <path>."
        )

    df = pd.read_csv(args.input)
    cleaned, stats = clean_application_df(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(args.output, index=False)
    size_mb = args.output.stat().st_size / (1024**2)

    summary = render_summary_markdown(stats, args.input, args.output, size_mb)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(summary, encoding="utf-8")

    print(summary)
    print(f"Saved report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())