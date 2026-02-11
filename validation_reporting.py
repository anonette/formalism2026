"""
Validation and reporting module.

Generates:
  - Sanity checks (value range, missing data, type consistency)
  - Distribution reports
  - Stability reports (double-run agreement)
  - Metadata snapshot
  - Summary statistics
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from schema_utils import (
    get_frozen_vars,
    get_validation_rules,
    get_variable_meta,
    load_label_schema,
)

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).resolve().parent / "data" / "formalism" / "config" / "label_schema.yaml"
_SCHEMA = load_label_schema(SCHEMA_PATH)

# ──────── frozen variable names (all 32: 14 core + 15 experimental + 3 metadata) ────────
FROZEN_VARS = get_frozen_vars(_SCHEMA)
_VAR_META = get_variable_meta(_SCHEMA)
_VALIDATION_RULES = get_validation_rules(_SCHEMA)


def sanity_check(df: pd.DataFrame) -> list[dict]:
    """
    Run sanity checks on the output dataframe.

    Returns list of {check, status, detail} dicts.
    """
    checks = []

    # 1. All frozen variables present
    missing = [v for v in FROZEN_VARS if v not in df.columns]
    checks.append({
        "check": "frozen_variables_present",
        "status": "PASS" if not missing else "FAIL",
        "detail": f"Missing: {missing}" if missing else "All 32 variables present",
    })

    # 2. Value ranges from schema
    for var in FROZEN_VARS:
        if var not in df.columns:
            continue
        meta = _VAR_META.get(var, {})
        values = meta.get("values", set())
        if not values:
            continue
        unique = set(df[var].dropna().unique())
        ok = unique.issubset(values)
        check_name = f"range_{var}"
        checks.append({
            "check": check_name,
            "status": "PASS" if ok else "FAIL",
            "detail": f"Values: {unique}",
        })

    # 3. Validation rules
    for var, rule in _VALIDATION_RULES.items():
        if var not in df.columns:
            continue
        allowed = set(rule.get("allowed_values", []))
        if allowed:
            unique = set(df[var].dropna().unique())
            ok = unique.issubset(allowed)
            checks.append({
                "check": f"allowed_values_{var}",
                "status": "PASS" if ok else "FAIL",
                "detail": f"Values: {unique}",
            })
        requires = rule.get("requires", {})
        for dep_var, dep_value in requires.items():
            if dep_var not in df.columns:
                continue
            # Only flag rows where the variable has a non-zero (meaningful)
            # value while the prerequisite is not met. Zero/default is valid
            # when the gate variable is off (e.g. authority_to_intervene=0
            # when intervention_issue=0 means "not applicable").
            invalid = df[
                (df[dep_var] != dep_value)
                & df[var].notnull()
                & (df[var] != 0)
            ]
            checks.append({
                "check": f"requires_{var}_when_{dep_var}_{dep_value}",
                "status": "PASS" if invalid.empty else "FAIL",
                "detail": f"Rows violating requirement: {len(invalid)}",
            })

    # 4. No fully null rows
    null_rows = df[FROZEN_VARS].isnull().all(axis=1).sum()
    checks.append({
        "check": "no_fully_null_rows",
        "status": "PASS" if null_rows == 0 else "WARN",
        "detail": f"{null_rows} rows with all variables null",
    })

    # 5. Segment ID uniqueness
    if "segment_id" in df.columns:
        dupes = df["segment_id"].duplicated().sum()
        checks.append({
            "check": "segment_id_unique",
            "status": "PASS" if dupes == 0 else "FAIL",
            "detail": f"{dupes} duplicate segment_ids",
        })

    # 6. Word count sanity
    if "word_count" in df.columns:
        zero_wc = (df["word_count"] == 0).sum()
        checks.append({
            "check": "no_zero_word_count",
            "status": "PASS" if zero_wc == 0 else "WARN",
            "detail": f"{zero_wc} segments with 0 word count",
        })

    return checks


def distribution_report(df: pd.DataFrame) -> dict:
    """
    Generate value distribution for each frozen variable.

    Returns dict[var_name -> Counter].
    """
    report = {}
    for var in FROZEN_VARS:
        if var not in df.columns:
            report[var] = {"error": "not in dataframe"}
            continue
        counts = df[var].value_counts(dropna=False).to_dict()
        # Convert keys to strings for JSON serialization
        report[var] = {str(k): int(v) for k, v in counts.items()}
    return report


def stability_report(df: pd.DataFrame) -> dict:
    """
    Summarise double-run stability from metadata.

    Expects columns: _all_stable, plus per-block stability in _block_meta JSON.
    """
    report = {
        "total_segments": len(df),
    }

    if "_all_stable" in df.columns:
        stable = df["_all_stable"].sum()
        unstable = len(df) - stable
        report["all_stable"] = int(stable)
        report["any_unstable"] = int(unstable)
        report["stability_rate"] = round(stable / len(df), 4) if len(df) else 0
    else:
        report["note"] = "_all_stable column not found"

    return report


def generate_metadata_snapshot(
    config: dict,
    n_opinions: int,
    n_segments: int,
    token_summary: dict,
    pipeline_duration_sec: float,
) -> dict:
    """
    Create metadata_snapshot.json content.
    """
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "schema_version": config.get("schema_version", "unknown"),
        "model": config.get("model", "unknown"),
        "temperature": config.get("temperature", "unknown"),
        "seed": config.get("seed", "unknown"),
        "segmentation_method_version": config.get("segmentation_method_version", "unknown"),
        "double_run_validation": config.get("double_run_validation", "unknown"),
        "jurisdiction": config.get("jurisdiction", "unknown"),
        "n_raw_opinions": n_opinions,
        "n_segments_processed": n_segments,
        "token_usage": token_summary,
        "pipeline_duration_sec": round(pipeline_duration_sec, 2),
        "frozen_variables": FROZEN_VARS,
    }


def write_reports(
    df: pd.DataFrame,
    output_dir: Path,
    config: dict,
    token_summary: dict,
    pipeline_duration_sec: float,
    n_opinions: int,
) -> None:
    """
    Write all validation and reporting artifacts to disk.
    """
    summaries_dir = output_dir / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sanity checks
    checks = sanity_check(df)
    (summaries_dir / "sanity_checks.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(f"Sanity checks: {sum(1 for c in checks if c['status'] == 'PASS')}/{len(checks)} passed")

    # 2. Distribution report
    dist = distribution_report(df)
    (summaries_dir / "distribution_report.json").write_text(
        json.dumps(dist, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Stability report
    stab = stability_report(df)
    (summaries_dir / "stability_report.json").write_text(
        json.dumps(stab, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Metadata snapshot
    meta = generate_metadata_snapshot(
        config, n_opinions, len(df), token_summary, pipeline_duration_sec
    )
    (summaries_dir / "metadata_snapshot.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Summary stats CSV
    summary_rows = []
    for var in FROZEN_VARS:
        if var not in df.columns:
            continue
        col = df[var].dropna()
        is_numeric = pd.api.types.is_numeric_dtype(col)
        row: dict = {
            "variable": var,
            "n_valid": len(col),
            "n_missing": df[var].isnull().sum(),
        }
        if is_numeric:
            row["mean"] = round(col.mean(), 4) if len(col) else None
            row["sum"] = int(col.sum()) if len(col) else None
        else:
            # Categorical variables — show mode instead
            row["mean"] = None
            row["sum"] = None
            row["mode"] = col.mode().iloc[0] if len(col) else None
            row["n_unique"] = col.nunique()
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(
        summaries_dir / "variable_summary.csv", index=False
    )

    logger.info(f"Reports written to {summaries_dir}")
