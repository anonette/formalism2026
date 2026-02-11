#!/usr/bin/env python3
"""
Run-Over-Run Diff Utility.

Compares two pipeline runs to detect:
- Prompt drift
- Model updates
- Silent behavior changes  
- Segmentation shifts
- Distribution changes

Without a golden set, this is the primary safeguard against undetected regression.
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Variables to compare
CORE_VARIABLES = [
    "legal_intro", "policy_intro", "ideological_intro",
    "extra_legal_research", "balancing", "statutory_purpose",
    "principles_invoked", "first_person_reflection",
    "discretion_acknowledged", "difficulty_acknowledged",
    "intervention_issue", "authority_to_intervene",
    "innovation_claim", "implementation_concern",
]

TENET_SCORES = [
    "T1_legal_autonomy_score",
    "T2_textual_determinacy_score", 
    "T3_judicial_impersonality_score",
    "T4_institutional_restraint_score",
    "T5_doctrine_over_consequences_score",
    "formalism_overall",
]

STABILITY_FLAGS = [
    "_all_stable",
]


def load_dataset(path: Path) -> pd.DataFrame:
    """Load dataset from parquet or CSV."""
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    elif path.suffix == ".csv":
        return pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported format: {path.suffix}")


def compute_variable_changes(
    df_old: pd.DataFrame, 
    df_new: pd.DataFrame,
    variables: list[str],
) -> dict:
    """
    Compute per-variable change statistics.
    
    Returns dict with:
    - mean_old, mean_new, mean_delta
    - pct_changed (% of rows where value differs)
    - correlation (Pearson if enough variance)
    - null_pct_old, null_pct_new
    """
    results = {}
    
    for var in variables:
        if var not in df_old.columns or var not in df_new.columns:
            results[var] = {"status": "missing_column"}
            continue
        
        old_vals = df_old[var]
        new_vals = df_new[var]
        
        # Basic stats
        mean_old = old_vals.mean() if old_vals.notna().any() else None
        mean_new = new_vals.mean() if new_vals.notna().any() else None
        
        null_pct_old = old_vals.isna().mean() * 100
        null_pct_new = new_vals.isna().mean() * 100
        
        # Mean delta
        if mean_old is not None and mean_new is not None:
            mean_delta = mean_new - mean_old
        else:
            mean_delta = None
        
        # Percent of rows changed
        # Compare non-null values
        both_valid = old_vals.notna() & new_vals.notna()
        if both_valid.sum() > 0:
            changed = (old_vals[both_valid] != new_vals[both_valid]).sum()
            pct_changed = (changed / both_valid.sum()) * 100
        else:
            pct_changed = None
        
        # Correlation between runs
        if both_valid.sum() >= 10:
            old_valid = old_vals[both_valid].astype(float)
            new_valid = new_vals[both_valid].astype(float)
            if old_valid.std() > 0 and new_valid.std() > 0:
                correlation = old_valid.corr(new_valid)
            else:
                correlation = None  # No variance
        else:
            correlation = None
        
        results[var] = {
            "mean_old": round(mean_old, 4) if mean_old is not None else None,
            "mean_new": round(mean_new, 4) if mean_new is not None else None,
            "mean_delta": round(mean_delta, 4) if mean_delta is not None else None,
            "pct_changed": round(pct_changed, 2) if pct_changed is not None else None,
            "correlation": round(correlation, 4) if correlation is not None else None,
            "null_pct_old": round(null_pct_old, 2),
            "null_pct_new": round(null_pct_new, 2),
            "n_compared": int(both_valid.sum()),
        }
    
    return results


def compute_distribution_changes(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
    variables: list[str],
) -> dict:
    """
    Compute distribution shift statistics.
    
    For ordinal variables (0/1/2), compute:
    - Level distribution change
    - Chi-square-like divergence
    """
    results = {}
    
    for var in variables:
        if var not in df_old.columns or var not in df_new.columns:
            continue
        
        old_vals = df_old[var].dropna()
        new_vals = df_new[var].dropna()
        
        if len(old_vals) == 0 or len(new_vals) == 0:
            results[var] = {"status": "insufficient_data"}
            continue
        
        # Value counts normalized
        old_dist = old_vals.value_counts(normalize=True).sort_index()
        new_dist = new_vals.value_counts(normalize=True).sort_index()
        
        # Align indices
        all_levels = sorted(set(old_dist.index) | set(new_dist.index))
        
        dist_comparison = {}
        total_shift = 0.0
        
        for level in all_levels:
            old_pct = old_dist.get(level, 0) * 100
            new_pct = new_dist.get(level, 0) * 100
            shift = new_pct - old_pct
            dist_comparison[f"level_{level}"] = {
                "old_pct": round(old_pct, 2),
                "new_pct": round(new_pct, 2),
                "shift": round(shift, 2),
            }
            total_shift += abs(shift)
        
        results[var] = {
            "levels": dist_comparison,
            "total_absolute_shift": round(total_shift, 2),
            "n_old": len(old_vals),
            "n_new": len(new_vals),
        }
    
    return results


def compute_stability_changes(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
) -> dict:
    """Compare stability rates between runs."""
    results = {}
    
    if "_all_stable" in df_old.columns and "_all_stable" in df_new.columns:
        old_stable_rate = df_old["_all_stable"].mean() * 100
        new_stable_rate = df_new["_all_stable"].mean() * 100
        
        results["all_stable"] = {
            "old_rate": round(old_stable_rate, 2),
            "new_rate": round(new_stable_rate, 2),
            "delta": round(new_stable_rate - old_stable_rate, 2),
        }
    
    return results


def compute_segmentation_changes(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
) -> dict:
    """
    Detect segmentation shifts.
    
    Critical: if segment_ids change, downstream comparisons are meaningless.
    """
    old_segments = set(df_old["segment_id"].unique())
    new_segments = set(df_new["segment_id"].unique())
    
    added = new_segments - old_segments
    removed = old_segments - new_segments
    common = old_segments & new_segments
    
    # Check opinion-level counts
    if "opinion_id" in df_old.columns and "opinion_id" in df_new.columns:
        old_opinions = df_old["opinion_id"].nunique()
        new_opinions = df_new["opinion_id"].nunique()
        
        old_segs_per_op = len(old_segments) / old_opinions if old_opinions > 0 else 0
        new_segs_per_op = len(new_segments) / new_opinions if new_opinions > 0 else 0
    else:
        old_opinions = new_opinions = None
        old_segs_per_op = new_segs_per_op = None
    
    return {
        "old_segment_count": len(old_segments),
        "new_segment_count": len(new_segments),
        "common_segments": len(common),
        "added_segments": len(added),
        "removed_segments": len(removed),
        "added_segment_ids": list(added)[:20],  # Limit for readability
        "removed_segment_ids": list(removed)[:20],
        "old_opinions": old_opinions,
        "new_opinions": new_opinions,
        "old_segs_per_opinion": round(old_segs_per_op, 2) if old_segs_per_op else None,
        "new_segs_per_opinion": round(new_segs_per_op, 2) if new_segs_per_op else None,
        "segmentation_stable": len(added) == 0 and len(removed) == 0,
    }


def compute_tenet_correlations(
    df_old: pd.DataFrame,
    df_new: pd.DataFrame,
) -> dict:
    """Compute per-tenet correlation between runs."""
    results = {}
    
    for tenet in TENET_SCORES:
        if tenet not in df_old.columns or tenet not in df_new.columns:
            continue
        
        both_valid = df_old[tenet].notna() & df_new[tenet].notna()
        
        if both_valid.sum() >= 10:
            old_vals = df_old.loc[both_valid, tenet].astype(float)
            new_vals = df_new.loc[both_valid, tenet].astype(float)
            
            if old_vals.std() > 0 and new_vals.std() > 0:
                correlation = old_vals.corr(new_vals)
                results[tenet] = {
                    "correlation": round(correlation, 4),
                    "n_compared": int(both_valid.sum()),
                    "old_mean": round(old_vals.mean(), 4),
                    "new_mean": round(new_vals.mean(), 4),
                }
    
    return results


def generate_warnings(report: dict) -> list[str]:
    """Generate human-readable warnings from diff report."""
    warnings = []
    
    # Segmentation warnings
    seg = report.get("segmentation", {})
    if not seg.get("segmentation_stable"):
        warnings.append(
            f"⚠️ SEGMENTATION SHIFT: {seg.get('added_segments', 0)} added, "
            f"{seg.get('removed_segments', 0)} removed segments"
        )
    
    # Variable change warnings
    var_changes = report.get("variable_changes", {})
    for var, stats in var_changes.items():
        if isinstance(stats, dict) and stats.get("pct_changed"):
            if stats["pct_changed"] > 20:
                warnings.append(
                    f"⚠️ HIGH CHANGE RATE: {var} changed in {stats['pct_changed']:.1f}% of rows"
                )
        if isinstance(stats, dict) and stats.get("mean_delta"):
            if abs(stats["mean_delta"]) > 0.2:
                warnings.append(
                    f"⚠️ MEAN SHIFT: {var} mean changed by {stats['mean_delta']:+.3f}"
                )
    
    # Distribution warnings
    dist_changes = report.get("distribution_changes", {})
    for var, stats in dist_changes.items():
        if isinstance(stats, dict) and stats.get("total_absolute_shift"):
            if stats["total_absolute_shift"] > 30:
                warnings.append(
                    f"⚠️ DISTRIBUTION SHIFT: {var} shifted by {stats['total_absolute_shift']:.1f}pp total"
                )
    
    # Stability warnings
    stab = report.get("stability_changes", {}).get("all_stable", {})
    if stab and stab.get("delta"):
        if stab["delta"] < -10:
            warnings.append(
                f"⚠️ STABILITY DEGRADED: {stab['old_rate']:.1f}% → {stab['new_rate']:.1f}%"
            )
    
    # Tenet correlation warnings
    tenet_corr = report.get("tenet_correlations", {})
    for tenet, stats in tenet_corr.items():
        if isinstance(stats, dict) and stats.get("correlation"):
            if stats["correlation"] < 0.8:
                warnings.append(
                    f"⚠️ LOW TENET CORRELATION: {tenet} r={stats['correlation']:.3f}"
                )
    
    return warnings


def run_diff(
    old_path: str | Path,
    new_path: str | Path,
    output_path: str | Path | None = None,
) -> dict:
    """
    Run full diff analysis between two pipeline outputs.
    
    Args:
        old_path: Path to older dataset (parquet or csv)
        new_path: Path to newer dataset
        output_path: Where to write JSON report (optional)
    
    Returns:
        Complete diff report dict
    """
    old_path = Path(old_path)
    new_path = Path(new_path)
    
    logger.info(f"Loading old dataset: {old_path}")
    df_old = load_dataset(old_path)
    
    logger.info(f"Loading new dataset: {new_path}")
    df_new = load_dataset(new_path)
    
    logger.info(f"Old: {len(df_old)} rows, New: {len(df_new)} rows")
    
    # Align on segment_id for comparison
    common_ids = set(df_old["segment_id"]) & set(df_new["segment_id"])
    df_old_aligned = df_old[df_old["segment_id"].isin(common_ids)].set_index("segment_id")
    df_new_aligned = df_new[df_new["segment_id"].isin(common_ids)].set_index("segment_id")
    
    # Ensure same order
    df_new_aligned = df_new_aligned.loc[df_old_aligned.index]
    
    logger.info(f"Comparing {len(common_ids)} common segments")
    
    # Build report
    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "old_file": str(old_path),
        "new_file": str(new_path),
        "old_row_count": len(df_old),
        "new_row_count": len(df_new),
        "common_segment_count": len(common_ids),
        
        "segmentation": compute_segmentation_changes(df_old, df_new),
        "variable_changes": compute_variable_changes(df_old_aligned, df_new_aligned, CORE_VARIABLES),
        "distribution_changes": compute_distribution_changes(df_old_aligned, df_new_aligned, CORE_VARIABLES),
        "stability_changes": compute_stability_changes(df_old_aligned, df_new_aligned),
        "tenet_correlations": compute_tenet_correlations(df_old_aligned, df_new_aligned),
    }
    
    # Generate warnings
    report["warnings"] = generate_warnings(report)
    report["warning_count"] = len(report["warnings"])
    
    # Summary assessment
    if report["warning_count"] == 0:
        report["assessment"] = "✅ STABLE - No significant drift detected"
    elif report["warning_count"] <= 3:
        report["assessment"] = "⚠️ MINOR DRIFT - Review warnings"
    else:
        report["assessment"] = "🚨 SIGNIFICANT DRIFT - Investigation required"
    
    # Save if output path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Report saved to {output_path}")
    
    return report


def print_report(report: dict):
    """Print human-readable summary."""
    print("\n" + "=" * 70)
    print("RUN-OVER-RUN DIFF REPORT")
    print("=" * 70)
    
    print(f"\nOld: {report['old_file']}")
    print(f"New: {report['new_file']}")
    print(f"Old rows: {report['old_row_count']}, New rows: {report['new_row_count']}")
    print(f"Common segments: {report['common_segment_count']}")
    
    # Segmentation
    print("\n--- SEGMENTATION ---")
    seg = report["segmentation"]
    print(f"Stable: {seg['segmentation_stable']}")
    print(f"Added: {seg['added_segments']}, Removed: {seg['removed_segments']}")
    
    # Variable changes summary
    print("\n--- VARIABLE CHANGES (top movers) ---")
    changes = report["variable_changes"]
    sorted_changes = sorted(
        [(k, v) for k, v in changes.items() if isinstance(v, dict) and v.get("pct_changed")],
        key=lambda x: x[1].get("pct_changed", 0),
        reverse=True
    )
    for var, stats in sorted_changes[:5]:
        print(f"  {var}: {stats['pct_changed']:.1f}% changed, Δmean={stats.get('mean_delta', 'N/A')}")
    
    # Tenet correlations
    print("\n--- TENET CORRELATIONS ---")
    for tenet, stats in report["tenet_correlations"].items():
        if isinstance(stats, dict):
            print(f"  {tenet}: r={stats.get('correlation', 'N/A')}")
    
    # Warnings
    print("\n--- WARNINGS ---")
    if report["warnings"]:
        for w in report["warnings"]:
            print(f"  {w}")
    else:
        print("  None")
    
    print(f"\n{report['assessment']}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two pipeline runs")
    parser.add_argument("old", help="Path to older dataset (parquet or csv)")
    parser.add_argument("new", help="Path to newer dataset")
    parser.add_argument(
        "--output", "-o",
        default="data/formalism/evaluation/run_diff_report.json",
        help="Output path for JSON report",
    )
    args = parser.parse_args()
    
    report = run_diff(args.old, args.new, args.output)
    print_report(report)
