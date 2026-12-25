"""Day 2 data profiler for Home Credit Default Risk (application_train.csv)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DAYS_EMPLOYED_SENTINEL = 365243
EXT_SOURCE_COLS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
AMOUNT_COLS = ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE")


def _safe_divide(num: pd.Series, denom: pd.Series) -> pd.Series:
    """Divide two numeric Series, turning zero or negative denominators into NaN."""
    valid_denom = denom.where(denom > 0)
    return num / valid_denom


def _summarize_series(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna()
    n_total = len(series)
    n_valid = len(clean)
    null_pct = (n_total - n_valid) / n_total * 100.0 if n_total else 0.0
    if n_valid == 0:
        return {
            "count": 0,
            "null_pct": round(null_pct, 2),
            "median": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": int(n_valid),
        "null_pct": round(null_pct, 2),
        "median": round(float(clean.median()), 4),
        "p95": round(float(clean.quantile(0.95)), 4),
        "max": round(float(clean.max()), 4),
    }


def profile_dataframe(
    df: pd.DataFrame,
    source_name: str = "application_train.csv",
    top_n: int = 20,
    rare_threshold: int = 10,
) -> dict[str, Any]:
    """Compute structural, target, missingness, ratio, and anomaly checks."""
    n_rows, n_cols = df.shape
    mem_mb = float(df.memory_usage(deep=True).sum() / (1024**2))
    duplicate_rows = int(df.duplicated().sum())

    id_info: dict[str, Any] = {"present": "SK_ID_CURR" in df.columns}
    if id_info["present"]:
        id_col = df["SK_ID_CURR"]
        id_info["nulls"] = int(id_col.isna().sum())
        id_info["unique"] = bool(id_col.is_unique)
        id_info["distinct_count"] = int(id_col.nunique(dropna=True))

    target_info: dict[str, Any] = {"present": "TARGET" in df.columns}
    if target_info["present"]:
        vc = df["TARGET"].value_counts(dropna=False).sort_index()
        target_info["counts"] = {str(k): int(v) for k, v in vc.items()}
        target_info["default_count"] = int((df["TARGET"] == 1).sum())
        target_info["default_rate_pct"] = (
            round(float(df["TARGET"].mean() * 100.0), 4) if n_rows else 0.0
        )

    dtype_counts = {str(k): int(v) for k, v in df.dtypes.value_counts().items()}

    null_counts = df.isna().sum()
    cols_with_null = null_counts[null_counts > 0].sort_values(ascending=False)
    missing_table = [
        {
            "column": str(col),
            "missing_count": int(cnt),
            "missing_pct": round(float(cnt / n_rows * 100.0), 2) if n_rows else 0.0,
            "dtype": str(df[col].dtype),
        }
        for col, cnt in cols_with_null.head(top_n).items()
    ]
    cols_over_50pct = int(((null_counts / n_rows * 100.0) > 50.0).sum()) if n_rows else 0

    ratios: dict[str, dict[str, Any]] = {}
    if {"AMT_CREDIT", "AMT_INCOME_TOTAL"}.issubset(df.columns):
        ratios["CREDIT_TO_INCOME"] = _summarize_series(
            _safe_divide(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
        )
    if {"AMT_ANNUITY", "AMT_INCOME_TOTAL"}.issubset(df.columns):
        ratios["ANNUITY_TO_INCOME"] = _summarize_series(
            _safe_divide(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
        )
    if {"AMT_GOODS_PRICE", "AMT_CREDIT"}.issubset(df.columns):
        ratios["GOODS_TO_CREDIT"] = _summarize_series(
            _safe_divide(df["AMT_GOODS_PRICE"], df["AMT_CREDIT"])
        )
    if {"AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"}.issubset(df.columns):
        ratios["INCOME_PER_FAM_MEMBER"] = _summarize_series(
            _safe_divide(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
        )
    if "DAYS_BIRTH" in df.columns:
        ratios["AGE_YEARS"] = _summarize_series(-df["DAYS_BIRTH"] / 365.25)

    present_ext = [c for c in EXT_SOURCE_COLS if c in df.columns]
    if present_ext:
        ratios["EXT_SOURCE_MEAN"] = _summarize_series(df[present_ext].mean(axis=1))

    anomalies: dict[str, Any] = {}
    if "DAYS_EMPLOYED" in df.columns:
        sent_cnt = int((df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL).sum())
        anomalies["days_employed_sentinel_count"] = sent_cnt
        anomalies["days_employed_sentinel_pct"] = (
            round(sent_cnt / n_rows * 100.0, 2) if n_rows else 0.0
        )

    days_cols = [
        c
        for c in df.columns
        if c.startswith("DAYS_") and pd.api.types.is_numeric_dtype(df[c])
    ]
    positive_days: dict[str, int] = {}
    for col in days_cols:
        pos_cnt = int((df[col] > 0).sum())
        if pos_cnt > 0:
            positive_days[col] = pos_cnt
    anomalies["positive_days_counts"] = positive_days

    non_positive_amt: dict[str, int] = {}
    tail_checks: dict[str, dict[str, float]] = {}
    for col in AMOUNT_COLS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            np_cnt = int((df[col] <= 0).sum())
            if np_cnt > 0:
                non_positive_amt[col] = np_cnt
            clean = df[col].dropna()
            if len(clean) > 0:
                p99 = float(clean.quantile(0.99))
                max_val = float(clean.max())
                tail_checks[col] = {
                    "p99": round(p99, 2),
                    "max": round(max_val, 2),
                    "max_to_p99": round(max_val / p99, 2) if p99 > 0 else float("nan"),
                }
    anomalies["non_positive_amt"] = non_positive_amt
    anomalies["amount_tail_checks"] = tail_checks

    if "CODE_GENDER" in df.columns:
        anomalies["code_gender_xna_count"] = int((df["CODE_GENDER"] == "XNA").sum())

    cat_cols = df.select_dtypes(include=["object", "string"]).columns
    rare_categories: dict[str, dict[str, int]] = {}
    for col in cat_cols:
        vc = df[col].value_counts(dropna=True)
        rare = vc[vc < rare_threshold]
        if not rare.empty:
            rare_categories[str(col)] = {str(k): int(v) for k, v in rare.items()}

    return {
        "source_name": source_name,
        "rows": int(n_rows),
        "cols": int(n_cols),
        "memory_mb": round(mem_mb, 2),
        "duplicate_rows": duplicate_rows,
        "id_info": id_info,
        "target_info": target_info,
        "dtype_counts": dtype_counts,
        "cols_with_missing": int(len(cols_with_null)),
        "cols_over_50pct_missing": cols_over_50pct,
        "top_missing": missing_table,
        "ratios": ratios,
        "anomalies": anomalies,
        "rare_categories": rare_categories,
        "rare_threshold": rare_threshold,
    }


def _fmt(val: float | int | None) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    if isinstance(val, int):
        return f"{val:,}"
    return f"{val:,.4f}" if abs(val) < 100 else f"{val:,.2f}"


def render_markdown(report: dict[str, Any]) -> str:
    """Format a profile report dictionary as clean Markdown."""
    lines = [
        f"# Data Profile: `{report['source_name']}`",
        "",
        "## Overview",
        f"- **Shape:** {report['rows']:,} rows × {report['cols']:,} columns",
        f"- **In-memory size:** {report['memory_mb']:.2f} MB",
        f"- **Duplicate rows:** {report['duplicate_rows']:,}",
        f"- **Dtypes:** {report['dtype_counts']}",
    ]

    id_info = report["id_info"]
    if id_info["present"]:
        lines.append(
            f"- **Primary key (`SK_ID_CURR`):** unique={id_info['unique']}, "
            f"distinct={id_info['distinct_count']:,}, nulls={id_info['nulls']:,}"
        )

    tgt = report["target_info"]
    if tgt["present"]:
        lines.append(
            f"- **Target imbalance (`TARGET`):** {tgt['default_count']:,} defaults "
            f"(**{tgt['default_rate_pct']:.2f}%**); counts={tgt['counts']}"
        )

    lines.extend(
        [
            "",
            "## Missing Values",
            f"- **Columns with any missing value:** {report['cols_with_missing']} / {report['cols']}",
            f"- **Columns with >50% missing:** {report['cols_over_50pct_missing']}",
            "",
            "| Column | Missing | % Missing | Dtype |",
            "| :--- | ---: | ---: | :--- |",
        ]
    )
    if report["top_missing"]:
        for row in report["top_missing"]:
            lines.append(
                f"| `{row['column']}` | {row['missing_count']:,} | "
                f"{row['missing_pct']:.2f}% | `{row['dtype']}` |"
            )
    else:
        lines.append("| *(none)* | 0 | 0.00% | - |")

    lines.extend(
        [
            "",
            "## Underwriting Ratios & Derived Features",
            "",
            "| Feature | Non-null | % Null | Median | P95 | Max |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, stats in report["ratios"].items():
        lines.append(
            f"| `{name}` | {stats['count']:,} | {stats['null_pct']:.2f}% | "
            f"{_fmt(stats['median'])} | {_fmt(stats['p95'])} | {_fmt(stats['max'])} |"
        )

    anom = report["anomalies"]
    lines.extend(["", "## Anomaly Checks"])
    if "days_employed_sentinel_count" in anom:
        lines.append(
            f"- **`DAYS_EMPLOYED == {DAYS_EMPLOYED_SENTINEL}`:** "
            f"{anom['days_employed_sentinel_count']:,} rows "
            f"({anom['days_employed_sentinel_pct']:.2f}%)"
        )
    if anom["positive_days_counts"]:
        lines.append(f"- **Positive `DAYS_*` counts:** {anom['positive_days_counts']}")
    if "code_gender_xna_count" in anom:
        lines.append(f"- **`CODE_GENDER == 'XNA'`:** {anom['code_gender_xna_count']:,} rows")
    if anom["non_positive_amt"]:
        lines.append(f"- **Non-positive `AMT_*` values:** {anom['non_positive_amt']}")
    else:
        lines.append("- **Non-positive `AMT_*` values:** none found")

    if anom["amount_tail_checks"]:
        lines.extend(
            [
                "",
                "| Amount Column | P99 | Max | Max / P99 |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for col, stats in anom["amount_tail_checks"].items():
            lines.append(
                f"| `{col}` | {stats['p99']:,.2f} | {stats['max']:,.2f} | "
                f"{_fmt(stats['max_to_p99'])} |"
            )

    lines.extend(["", f"## Rare Categories (< {report['rare_threshold']} rows)"])
    if report["rare_categories"]:
        for col, mapping in report["rare_categories"].items():
            lines.append(f"- **`{col}`:** {mapping}")
    else:
        lines.append("- None found.")

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile Home Credit Default Risk application_train.csv"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/application_train.csv"),
        help="Path to application_train.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoint_logs/day02_app_train_profile.md"),
        help="Where to save the Markdown report",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of top missing columns to include",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(
            f"Dataset not found at {args.input}. "
            "Place application_train.csv in data/ or pass --input <path>."
        )

    df = pd.read_csv(args.input)
    report = profile_dataframe(df, source_name=args.input.name, top_n=args.top_n)
    markdown = render_markdown(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")

    print(markdown)
    print(f"Saved report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
