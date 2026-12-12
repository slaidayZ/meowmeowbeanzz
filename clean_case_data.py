"""Create cleaned copies of the XCELERATE case CSV files.

Source files are read-only. Outputs are written to data/cleaned/ (already
covered by the repository's data/ ignore rule).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


FILES = (
    "outlets.csv",
    "reps.csv",
    "shipments.csv",
    "shipments_monthly.csv",
    "skus.csv",
    "test_pairs.csv",
    "val_pairs.csv",
)
NUMERIC_COLUMNS = {
    "area_m2", "checkouts", "is_key_account", "price_kzt", "weight_kg",
    "min_pack", "units", "amount_kzt", "units_per_month",
}
DATE_COLUMNS = {"date", "opened_at"}


def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    before = len(frame)
    out = frame.copy()
    # Trim textual fields and treat whitespace-only values as missing.
    for column in out.columns:
        dtype = out[column].dtype
        if pd.api.types.is_object_dtype(dtype) or isinstance(dtype, pd.StringDtype):
            out[column] = out[column].map(lambda value: value.strip() if isinstance(value, str) else value)
            out[column] = out[column].replace("", pd.NA)

    # Parse known numeric columns without inventing replacements for missing values.
    for column in NUMERIC_COLUMNS.intersection(out.columns):
        parsed = pd.to_numeric(out[column], errors="coerce")
        invalid = out[column].notna() & parsed.isna()
        if invalid.any():
            raise ValueError(f"Invalid numeric values in {column}: {int(invalid.sum())} rows")
        out[column] = parsed

    # Normalize valid dates to ISO form; preserve intentionally missing opened_at.
    for column in DATE_COLUMNS.intersection(out.columns):
        parsed = pd.to_datetime(out[column], errors="coerce")
        invalid = out[column].notna() & parsed.isna()
        if invalid.any():
            raise ValueError(f"Invalid date values in {column}: {int(invalid.sum())} rows")
        out[column] = parsed.dt.strftime("%Y-%m-%d")

    missing_before = int(out.isna().sum().sum())
    out = out.drop_duplicates(keep="first").reset_index(drop=True)
    return out, before - len(out), missing_before


def main() -> None:
    root = Path(__file__).resolve().parent
    source_dir = root / "data"
    output_dir = source_dir / "cleaned"
    output_dir.mkdir(parents=True, exist_ok=True)

    report: list[dict[str, object]] = []
    cleaned: dict[str, pd.DataFrame] = {}
    for name in FILES:
        source = source_dir / name
        if not source.is_file():
            raise FileNotFoundError(source)
        original = pd.read_csv(source, encoding="utf-8-sig")
        result, duplicates_removed, missing_cells = clean_frame(original)
        result.to_csv(output_dir / name, index=False, encoding="utf-8-sig")
        cleaned[name] = result
        report.append({
            "file": name,
            "rows_before": len(original),
            "exact_duplicates_removed": duplicates_removed,
            "rows_after": len(result),
            "missing_cells_preserved": missing_cells,
        })

    # Check relationships without deleting valid rows or changing identifiers.
    outlets = set(cleaned["outlets.csv"]["outlet_id"].dropna())
    skus = set(cleaned["skus.csv"]["sku_id"].dropna())
    reps = set(cleaned["reps.csv"]["rep_id"].dropna())
    shipments = cleaned["shipments.csv"]
    bad_outlets = int((~shipments["outlet_id"].isin(outlets)).sum())
    bad_skus = int((~shipments["sku_id"].isin(skus)).sum())
    bad_rep_refs = int((cleaned["outlets.csv"]["rep_id"].notna() & ~cleaned["outlets.csv"]["rep_id"].isin(reps)).sum())
    if bad_outlets or bad_skus or bad_rep_refs:
        raise ValueError(f"Broken references: outlet={bad_outlets}, sku={bad_skus}, rep={bad_rep_refs}")

    report.extend([
        {"file": "CHECK: shipment outlet references", "rows_before": len(shipments), "exact_duplicates_removed": 0, "rows_after": len(shipments) - bad_outlets, "missing_cells_preserved": 0},
        {"file": "CHECK: shipment SKU references", "rows_before": len(shipments), "exact_duplicates_removed": 0, "rows_after": len(shipments) - bad_skus, "missing_cells_preserved": 0},
        {"file": "CHECK: outlet rep references", "rows_before": len(cleaned["outlets.csv"]), "exact_duplicates_removed": 0, "rows_after": len(cleaned["outlets.csv"]) - bad_rep_refs, "missing_cells_preserved": 0},
    ])
    pd.DataFrame(report).to_csv(output_dir / "cleaning_report.csv", index=False, encoding="utf-8-sig")
    print(f"Clean copies: {output_dir}")
    print(pd.DataFrame(report).to_string(index=False))
    print("Kept valid returns/zero rows and repeated outlet-SKU transactions; source CSVs were not modified.")


if __name__ == "__main__":
    main()
