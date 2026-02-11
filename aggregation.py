"""
Aggregation module for Formalism Extraction Pipeline.

Computes formalism scores from raw LLM/mechanical variable values.

Aggregation formula (v2.1 schema):
  1. Variable-level: s_v = direction_v * (x_v / 2)   → range [-1, +1]
  2. Tenet score: mean of s_v for scoring variables  → range [-1, +1]
  3. T4 gate logic: intervention_issue gates authority_to_intervene
  4. Overall: mean of tenet scores                   → range [-1, +1]
  5. Optional 0-100 scale: 50 * (overall + 1)

See label_schema.yaml v2.1 for direction/tenet mappings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


# ──────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────

DEFAULT_SCHEMA_PATH = Path("data/formalism/config/label_schema.yaml")
DEFAULT_DATASET_PATH = Path("data/formalism/datasets/formalism_dataset.parquet")
DEFAULT_OUTPUT_PATH = Path("data/formalism/datasets/formalism_scores.parquet")


@dataclass
class VariableConfig:
    """Configuration for a single variable from schema."""
    name: str
    tenet: str
    direction: int  # +1, -1, or 0
    aggregation_role: str  # "score", "gate", "experimental", or "metadata"


@dataclass
class TenetConfig:
    """Configuration for a tenet from schema."""
    key: str
    label: str
    variables: list[str]
    gate_variable: str | None = None
    scoring_variables: list[str] = field(default_factory=list)
    experimental: bool = False  # if True, tenet is excluded from formalism_overall


def load_schema_config(schema_path: Path) -> tuple[dict[str, VariableConfig], dict[str, TenetConfig]]:
    """Load variable and tenet configurations from schema."""
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    
    # Build variable configs
    var_configs: dict[str, VariableConfig] = {}
    for v in schema.get("variables", []):
        var_configs[v["name"]] = VariableConfig(
            name=v["name"],
            tenet=v.get("tenet", ""),
            direction=v.get("direction", 0),
            aggregation_role=v.get("aggregation_role", "score"),
        )
    
    # Build tenet configs
    tenet_configs: dict[str, TenetConfig] = {}
    for tkey, tval in schema.get("tenets", {}).items():
        variables = tval.get("variables", [])
        
        # Identify gate vs scoring variables
        gate_var = None
        scoring_vars = []
        for vname in variables:
            if vname in var_configs:
                vconf = var_configs[vname]
                if vconf.aggregation_role == "gate":
                    gate_var = vname
                elif vconf.aggregation_role == "score":
                    scoring_vars.append(vname)
                # else: experimental or metadata — excluded from tenet scoring
        
        tenet_configs[tkey] = TenetConfig(
            key=tkey,
            label=tval.get("label", tkey),
            variables=variables,
            gate_variable=gate_var,
            scoring_variables=scoring_vars,
            experimental=tval.get("experimental", False),
        )
    
    return var_configs, tenet_configs


# ──────────────────────────────────────────────────────
# Core Aggregation Functions
# ──────────────────────────────────────────────────────

def normalize_ordinal(x: Any) -> float | None:
    """Normalize ordinal value (0,1,2) to [0,1]. Returns None for missing."""
    if x is None or pd.isna(x):
        return None
    try:
        val = int(x)
        if val in (0, 1, 2):
            return val / 2.0
        return None
    except (ValueError, TypeError):
        return None


def compute_signed_score(x: Any, direction: int) -> float | None:
    """
    Compute signed contribution for a variable.
    
    Returns:
        - direction * (x/2) for scoring variables with valid data
        - None for missing data
        - EXCLUDE marker (None with note) for gate variables
    """
    if direction == 0:
        # Gate variable - excluded from direct scoring
        return None
    
    n = normalize_ordinal(x)
    if n is None:
        return None
    
    return direction * n


def compute_tenet_score_default(
    row: pd.Series,
    scoring_vars: list[str],
    var_configs: dict[str, VariableConfig],
) -> tuple[float | None, float]:
    """
    Compute tenet score as mean of signed scores.
    
    Returns:
        (score, coverage) where coverage is fraction of non-null variables
    """
    signed_scores = []
    for vname in scoring_vars:
        if vname not in var_configs:
            continue
        direction = var_configs[vname].direction
        x = row.get(vname)
        s = compute_signed_score(x, direction)
        if s is not None:
            signed_scores.append(s)
    
    n_vars = len(scoring_vars)
    n_available = len(signed_scores)
    coverage = n_available / n_vars if n_vars > 0 else 0.0
    
    if n_available == 0:
        return None, coverage
    
    return sum(signed_scores) / n_available, coverage


def compute_t4_score(row: pd.Series, var_configs: dict[str, VariableConfig]) -> tuple[float | None, float]:
    """
    Compute T4 (Institutional Restraint) with gate logic and custom scoring.
    
    Gate: intervention_issue
    Score: authority_to_intervene (only if gate=1)
    
    Returns:
        (score, coverage)
    
    Logic:
        - If intervention_issue is NULL → (None, 0)
        - If intervention_issue = 0 → (0, 1.0) [neutral, fully covered]
        - If intervention_issue = 1 and authority is valid → custom scored
        - If intervention_issue = 1 and authority is NULL → (None, 0)
    
    Custom scoring for authority_to_intervene (conceptual alignment):
        - Level 0: 0.0 (neutral - authority not discussed)
        - Level 1: +0.5 (restraint - formalist: declined to intervene)
        - Level 2: -1.0 (activism - anti-formalist: exercised intervention)
    
    This differs from the standard direction*x/2 formula because:
        - Restraint (Level 1) is the formalist position (+)
        - Activism (Level 2) is the anti-formalist position (-)
        - The asymmetric scoring reflects that activism is more anti-formalist
          than restraint is formalist (deliberate choice, not ceiling effect)
    """
    intervention = row.get("intervention_issue")
    authority = row.get("authority_to_intervene")
    
    # Check gate variable
    if intervention is None or pd.isna(intervention):
        return None, 0.0
    
    try:
        intervention_val = int(intervention)
    except (ValueError, TypeError):
        return None, 0.0
    
    if intervention_val == 0:
        # No intervention issue discussed → neutral score, full coverage
        return 0.0, 1.0
    
    # intervention_val == 1: use custom scoring for authority_to_intervene
    if authority is None or pd.isna(authority):
        return None, 0.0
    
    try:
        auth_val = int(authority)
    except (ValueError, TypeError):
        return None, 0.0
    
    # Custom T4 scoring: restraint is formalist, activism is anti-formalist
    T4_SCORE_MAP = {
        0: 0.0,   # No authority discussed → neutral
        1: 0.5,   # Restraint (declined to intervene) → formalist (+)
        2: -1.0,  # Activism (exercised intervention) → anti-formalist (-)
    }
    
    score = T4_SCORE_MAP.get(auth_val)
    if score is None:
        return None, 0.0
    
    return score, 1.0


def compute_tenet_scores(
    row: pd.Series,
    var_configs: dict[str, VariableConfig],
    tenet_configs: dict[str, TenetConfig],
) -> dict[str, Any]:
    """
    Compute all tenet scores for a single row.
    
    Returns dict with:
        - {tenet_key}_score: float | None
        - {tenet_key}_coverage: float
    """
    results = {}
    
    for tkey, tconf in tenet_configs.items():
        if tkey == "T4_institutional_restraint":
            # Special gate logic for T4
            score, coverage = compute_t4_score(row, var_configs)
        else:
            # Default mean aggregation
            score, coverage = compute_tenet_score_default(
                row, tconf.scoring_variables, var_configs
            )
        
        results[f"{tkey}_score"] = score
        results[f"{tkey}_coverage"] = coverage
    
    return results


def compute_overall_score(tenet_scores: dict[str, Any], tenet_keys: list[str]) -> tuple[float | None, float]:
    """
    Compute overall formalism score as mean of tenet scores.
    
    Returns:
        (overall_score, coverage) where coverage = fraction of tenets with scores
    """
    scores = []
    for tkey in tenet_keys:
        score = tenet_scores.get(f"{tkey}_score")
        if score is not None:
            scores.append(score)
    
    n_tenets = len(tenet_keys)
    n_available = len(scores)
    coverage = n_available / n_tenets if n_tenets > 0 else 0.0
    
    if n_available == 0:
        return None, coverage
    
    return sum(scores) / n_available, coverage


def scale_to_100(score: float | None) -> float | None:
    """Convert [-1, +1] score to [0, 100] scale."""
    if score is None:
        return None
    return 50.0 * (score + 1.0)


# ──────────────────────────────────────────────────────
# Main Aggregation Pipeline
# ──────────────────────────────────────────────────────

def aggregate_formalism_scores(
    df: pd.DataFrame,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    include_variable_scores: bool = True,
) -> pd.DataFrame:
    """
    Add formalism scores to dataframe.
    
    Args:
        df: DataFrame with raw variable values (0/1/2)
        schema_path: Path to label_schema.yaml
        include_variable_scores: If True, add signed scores for each variable
    
    Returns:
        DataFrame with added score columns
    """
    var_configs, tenet_configs = load_schema_config(schema_path)
    # Only core (non-experimental) tenets contribute to formalism_overall
    core_tenet_keys = [k for k, t in tenet_configs.items() if not t.experimental]
    all_tenet_keys = list(tenet_configs.keys())
    
    # Add variable-level signed scores
    if include_variable_scores:
        for vname, vconf in var_configs.items():
            if vconf.aggregation_role != "score":
                continue  # Skip gate, experimental, metadata variables
            if vname not in df.columns:
                continue
            # Skip custom-scored variables (handled by tenet-specific logic)
            if vconf.direction == "custom":
                continue
            
            col_name = f"{vname}_signed"
            df[col_name] = df[vname].apply(
                lambda x, d=vconf.direction: compute_signed_score(x, d)
            )
    
    # Add tenet scores
    tenet_results = df.apply(
        lambda row: compute_tenet_scores(row, var_configs, tenet_configs),
        axis=1,
    )
    tenet_df = pd.DataFrame(tenet_results.tolist(), index=df.index)
    df = pd.concat([df, tenet_df], axis=1)
    
    # Add overall scores (core tenets only — experimental excluded)
    def compute_overall(row):
        tenet_scores = {col: row.get(col) for col in tenet_df.columns}
        overall, cov = compute_overall_score(tenet_scores, core_tenet_keys)
        return pd.Series({
            "formalism_overall": overall,
            "formalism_overall_coverage": cov,
            "formalism_0_100": scale_to_100(overall),
        })
    
    overall_df = df.apply(compute_overall, axis=1)
    df = pd.concat([df, overall_df], axis=1)
    
    return df


def compute_summary_statistics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics for formalism scores."""
    tenet_cols = [c for c in df.columns if c.endswith("_score")]
    coverage_cols = [c for c in df.columns if c.endswith("_coverage")]
    
    stats = {
        "n_segments": len(df),
        "tenets": {},
        "overall": {},
    }
    
    # Tenet statistics
    for col in tenet_cols:
        tkey = col.replace("_score", "")
        cov_col = f"{tkey}_coverage"
        
        valid = df[col].dropna()
        stats["tenets"][tkey] = {
            "n_valid": len(valid),
            "mean": valid.mean() if len(valid) > 0 else None,
            "std": valid.std() if len(valid) > 0 else None,
            "min": valid.min() if len(valid) > 0 else None,
            "max": valid.max() if len(valid) > 0 else None,
            "mean_coverage": df[cov_col].mean() if cov_col in df.columns else None,
        }
    
    # Overall statistics
    if "formalism_overall" in df.columns:
        valid = df["formalism_overall"].dropna()
        stats["overall"] = {
            "n_valid": len(valid),
            "mean": valid.mean() if len(valid) > 0 else None,
            "std": valid.std() if len(valid) > 0 else None,
            "min": valid.min() if len(valid) > 0 else None,
            "max": valid.max() if len(valid) > 0 else None,
            "mean_coverage": df["formalism_overall_coverage"].mean(),
        }
        
        # Distribution in 0-100 scale
        valid_100 = df["formalism_0_100"].dropna()
        stats["overall"]["mean_0_100"] = valid_100.mean() if len(valid_100) > 0 else None
    
    return stats


def run_aggregation(
    input_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> pd.DataFrame:
    """
    Run full aggregation pipeline.
    
    Args:
        input_path: Path to input parquet with raw variable values
        output_path: Path for output parquet with scores
        schema_path: Path to label_schema.yaml
    
    Returns:
        DataFrame with formalism scores
    """
    import logging
    logger = logging.getLogger("aggregation")
    
    logger.info(f"Loading dataset from {input_path}")
    df = pd.read_parquet(input_path)
    logger.info(f"Loaded {len(df)} segments")
    
    logger.info("Computing formalism scores...")
    df = aggregate_formalism_scores(df, schema_path)
    
    # Compute and log summary
    stats = compute_summary_statistics(df)
    overall_mean = stats['overall'].get('mean')
    overall_mean_str = f"{overall_mean:.3f}" if overall_mean is not None else "N/A"
    overall_cov = stats['overall'].get('mean_coverage') or 0
    logger.info(f"Overall formalism: mean={overall_mean_str}, coverage={overall_cov:.1%}")
    
    for tkey, tstat in stats["tenets"].items():
        mean_val = tstat.get('mean')
        mean_str = f"{mean_val:.3f}" if mean_val is not None else "N/A"
        cov_val = tstat.get('mean_coverage') or 0
        logger.info(f"  {tkey}: mean={mean_str}, n={tstat['n_valid']}, coverage={cov_val:.1%}")
    
    # Save output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    
    csv_path = output_path.with_suffix(".csv")
    df.to_csv(csv_path, index=False)
    
    logger.info(f"Saved to {output_path} and {csv_path}")
    
    return df


# ──────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import logging
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    
    parser = argparse.ArgumentParser(description="Compute formalism aggregate scores")
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Input parquet with raw variable values",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output parquet with formalism scores",
    )
    parser.add_argument(
        "--schema", "-s",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to label_schema.yaml",
    )
    
    args = parser.parse_args()
    
    run_aggregation(
        input_path=args.input,
        output_path=args.output,
        schema_path=args.schema,
    )
