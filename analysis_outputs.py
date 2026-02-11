#!/usr/bin/env python3
"""
Extended Analysis Outputs for Formalism Dataset.

Generates structured analysis files for researchers:
- formalism_long.csv: Long-format (one row per segment-variable)
- by_author.csv: Summary statistics by author/justice
- by_segment_type.csv: Summary by opinion type
- by_cluster.csv: Summary by case/cluster
- variable_correlation.csv: Correlation matrix for all variables + tenets

Run: python analysis_outputs.py
Or:  python analysis_outputs.py --input output/datasets/formalism_dataset.parquet --output-dir output/analysis
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from schema_utils import load_label_schema, get_frozen_vars, get_core_vars, get_experimental_vars

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Load frozen variables dynamically from schema
_SCHEMA_PATH = Path(__file__).resolve().parent / "data" / "formalism" / "config" / "label_schema.yaml"
_SCHEMA = load_label_schema(_SCHEMA_PATH)
FROZEN_VARS = get_frozen_vars(_SCHEMA)

# Two-layer variable lists
CORE_VARS = get_core_vars(_SCHEMA)           # 14 scored variables
EXPERIMENTAL_VARS = get_experimental_vars(_SCHEMA)  # 15 experimental variables

# Filter to ordinal variables only for statistical analysis
_SCHEMA_INDEX = {v["name"]: v for v in _SCHEMA.get("variables", [])}
ORDINAL_VARS = [v for v in CORE_VARS if _SCHEMA_INDEX.get(v, {}).get("type") != "categorical"]

# Core tenet scores (T6 excluded — experimental)
CORE_TENET_SCORES = [
    "T1_legal_autonomy_score",
    "T2_textual_determinacy_score",
    "T3_judicial_impersonality_score",
    "T4_institutional_restraint_score",
    "T5_doctrine_over_consequences_score",
    "formalism_overall",
]

# All tenet scores including experimental
ALL_TENET_SCORES = CORE_TENET_SCORES + ["T6_relational_score"]

# Backward compat alias
TENET_SCORES = CORE_TENET_SCORES


def load_data(path: str | Path) -> pd.DataFrame:
    """Load formalism dataset."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unknown file format: {path.suffix}")
    
    logger.info(f"Loaded {len(df)} segments from {path}")
    return df


def generate_long_format(df: pd.DataFrame, output_path: Path):
    """
    Generate long-format dataset (one row per segment-variable).
    
    Useful for multilevel modeling, ggplot-style analysis.
    
    Output columns:
    - segment_id, opinion_id, cluster_id, author_name, segment_type
    - variable (name of the variable)
    - value (0/1/2/NULL or categorical string)
    - tenet (which tenet the variable contributes to)
    - layer (core or experimental)
    """
    # Build var_to_tenet dynamically from schema
    var_to_tenet = {v["name"]: v.get("tenet", "none") for v in _SCHEMA.get("variables", [])}
    
    # Core vs experimental set for layer tagging
    _experimental_set = set(EXPERIMENTAL_VARS)
    
    # ID columns to keep
    id_cols = ["segment_id", "opinion_id", "cluster_id", "author_name", 
               "segment_type", "date_filed", "case_name"]
    id_cols = [c for c in id_cols if c in df.columns]
    
    # Melt to long format
    long_rows = []
    for _, row in df.iterrows():
        base = {col: row.get(col) for col in id_cols}
        for var in FROZEN_VARS:
            if var in row:
                long_rows.append({
                    **base,
                    "variable": var,
                    "value": row[var],
                    "tenet": var_to_tenet.get(var, "unknown"),
                    "layer": "experimental" if var in _experimental_set else "core",
                })
    
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(output_path, index=False)
    logger.info(f"Long format: {len(long_df)} rows -> {output_path}")
    
    return long_df


def generate_by_author(df: pd.DataFrame, output_path: Path):
    """
    Generate author-level summary statistics.
    
    Output columns:
    - author_name
    - n_segments, n_opinions
    - formalism_mean, formalism_std, formalism_median
    - T1_mean through T5_mean
    - Per-variable means (balancing_mean, etc.)
    """
    # Filter to authored segments
    if "author_name" not in df.columns:
        logger.warning("No author_name column found")
        return None
    
    authored = df[
        df["author_name"].notna() & 
        (df["author_name"] != "") & 
        (df["author_name"] != "Court")
    ].copy()
    
    if len(authored) == 0:
        logger.warning("No authored segments found")
        return None
    
    # Build aggregation dict
    agg_dict = {
        "segment_id": "count",
        "opinion_id": "nunique",
    }
    
    # Add formalism and tenet scores
    for col in ["formalism_overall"] + [c for c in TENET_SCORES if c in df.columns]:
        if col in authored.columns:
            agg_dict[col] = ["mean", "std", "median"]
    
    # Add per-variable means (ordinal only — categoricals can't be averaged)
    for var in ORDINAL_VARS:
        if var in authored.columns:
            agg_dict[var] = "mean"
    
    # Group and aggregate
    author_stats = authored.groupby("author_name").agg(agg_dict)
    
    # Flatten column names
    author_stats.columns = [
        f"{col[0]}_{col[1]}" if isinstance(col, tuple) else col
        for col in author_stats.columns
    ]
    
    # Rename core columns
    author_stats = author_stats.rename(columns={
        "segment_id_count": "n_segments",
        "opinion_id_nunique": "n_opinions",
    })
    
    # Sort by formalism
    if "formalism_overall_mean" in author_stats.columns:
        author_stats = author_stats.sort_values("formalism_overall_mean", ascending=False)
    
    author_stats.to_csv(output_path)
    logger.info(f"By author: {len(author_stats)} authors -> {output_path}")
    
    return author_stats


def generate_by_segment_type(df: pd.DataFrame, output_path: Path):
    """
    Generate summary statistics by opinion type (majority, dissent, concurrence, etc.).
    """
    type_col = "segment_type" if "segment_type" in df.columns else "opinion_type_clean"
    
    if type_col not in df.columns:
        logger.warning(f"No {type_col} column found")
        return None
    
    # Build aggregation
    agg_dict = {
        "segment_id": "count",
        "opinion_id": "nunique",
    }
    
    for col in ["formalism_overall"] + TENET_SCORES:
        if col in df.columns:
            agg_dict[col] = ["mean", "std"]
    
    for var in ORDINAL_VARS:
        if var in df.columns:
            agg_dict[var] = "mean"
    
    type_stats = df.groupby(type_col).agg(agg_dict)
    
    # Flatten columns
    type_stats.columns = [
        f"{col[0]}_{col[1]}" if isinstance(col, tuple) else col
        for col in type_stats.columns
    ]
    
    type_stats = type_stats.rename(columns={
        "segment_id_count": "n_segments",
        "opinion_id_nunique": "n_opinions",
    })
    
    if "formalism_overall_mean" in type_stats.columns:
        type_stats = type_stats.sort_values("formalism_overall_mean", ascending=False)
    
    type_stats.to_csv(output_path)
    logger.info(f"By segment type: {len(type_stats)} types -> {output_path}")
    
    return type_stats


def generate_by_cluster(df: pd.DataFrame, output_path: Path):
    """
    Generate summary statistics by cluster (case).
    
    Useful for analyzing within-case variation (majority vs dissent in same case).
    """
    if "cluster_id" not in df.columns:
        logger.warning("No cluster_id column found")
        return None
    
    # Build aggregation
    agg_dict = {
        "segment_id": "count",
        "author_name": lambda x: ", ".join(sorted(x.dropna().unique())),
    }
    
    # Add case metadata (take first non-null)
    for col in ["case_name", "date_filed", "docket"]:
        if col in df.columns:
            agg_dict[col] = "first"
    
    # Count segment types
    if "segment_type" in df.columns:
        agg_dict["segment_type"] = lambda x: ", ".join(sorted(x.dropna().unique()))
    
    # Formalism stats
    for col in ["formalism_overall"]:
        if col in df.columns:
            agg_dict[col] = ["mean", "std", "min", "max"]
    
    cluster_stats = df.groupby("cluster_id").agg(agg_dict)
    
    # Flatten columns
    new_cols = []
    for col in cluster_stats.columns:
        if isinstance(col, tuple):
            new_cols.append(f"{col[0]}_{col[1]}" if col[1] != "<lambda>" else col[0])
        else:
            new_cols.append(col)
    cluster_stats.columns = new_cols
    
    # Rename
    cluster_stats = cluster_stats.rename(columns={
        "segment_id": "n_segments",
        "author_name": "authors",
        "segment_type": "segment_types",
    })
    
    # Add within-case variance indicator (high variance = contentious case?)
    if "formalism_overall_std" in cluster_stats.columns:
        cluster_stats["within_case_variance"] = cluster_stats["formalism_overall_std"].fillna(0)
        cluster_stats = cluster_stats.sort_values("within_case_variance", ascending=False)
    
    cluster_stats.to_csv(output_path)
    logger.info(f"By cluster: {len(cluster_stats)} cases -> {output_path}")
    
    return cluster_stats


def generate_variable_correlation(df: pd.DataFrame, output_path: Path):
    """
    Generate correlation matrix for all 14 variables + tenet scores.
    
    Useful for understanding variable co-occurrence patterns.
    """
    # Columns to correlate
    corr_cols = [c for c in ORDINAL_VARS + TENET_SCORES if c in df.columns]
    
    if len(corr_cols) < 2:
        logger.warning("Not enough numeric columns for correlation")
        return None
    
    # Compute correlation
    corr_df = df[corr_cols].corr().round(3)
    
    corr_df.to_csv(output_path)
    logger.info(f"Variable correlation: {len(corr_cols)}x{len(corr_cols)} matrix -> {output_path}")
    
    return corr_df


def generate_all_outputs(
    input_path: str | Path,
    output_dir: str | Path,
):
    """Generate all analysis output files."""
    df = load_data(input_path)
    run_all_analyses(df, output_dir)


def run_all_analyses(
    df: pd.DataFrame,
    output_dir: str | Path,
):
    """Generate all analysis output files from an in-memory DataFrame."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"\nGenerating analysis outputs to {output_dir}")
    logger.info("=" * 60)
    
    # Generate each output
    generate_long_format(df, output_dir / "formalism_long.csv")
    generate_by_author(df, output_dir / "by_author.csv")
    generate_by_segment_type(df, output_dir / "by_segment_type.csv")
    generate_by_cluster(df, output_dir / "by_cluster.csv")
    generate_variable_correlation(df, output_dir / "variable_correlation.csv")
    
    logger.info("=" * 60)
    logger.info(f"All outputs generated in {output_dir}")
    
    # Print summary
    print("\nGenerated files:")
    for f in output_dir.glob("*.csv"):
        size = f.stat().st_size / 1024
        print(f"  {f.name}: {size:.1f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate extended analysis outputs for formalism dataset"
    )
    parser.add_argument(
        "--input",
        default="output/datasets/formalism_dataset.parquet",
        help="Path to formalism dataset (parquet or csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="output/analysis",
        help="Directory for output files",
    )
    
    args = parser.parse_args()
    generate_all_outputs(args.input, args.output_dir)
