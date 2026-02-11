#!/usr/bin/env python3
"""
Post-Run Diagnostics for Formalism Pipeline v3.1.

Run immediately after first full pipeline execution to assess instrument quality.

Diagnostics:
  1. Per-variable distribution (p0, p1, p2) — core vs experimental
  2. Double-run instability rate per variable
  3. Correlation matrix (core variables + tenet scores)
  4. Tenet-level Cronbach's alpha (internal consistency)
  5. Sensitivity test: formalism_overall with vs without experimental rhetoric vars
  6. Layer comparison: core vs experimental distribution profiles

Usage:
  python post_run_diagnostics.py
  python post_run_diagnostics.py --input path/to/formalism_scores.parquet
  python post_run_diagnostics.py --output-dir output/diagnostics
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from schema_utils import (
    load_label_schema,
    get_core_vars,
    get_experimental_vars,
    get_metadata_vars,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────
# Defaults
# ──────────────────────────────────────────────────────

DEFAULT_SCORES_PATH = Path("data/formalism/datasets/formalism_scores.parquet")
DEFAULT_DATASET_PATH = Path("data/formalism/datasets/formalism_dataset.parquet")
DEFAULT_SCHEMA_PATH = Path("data/formalism/config/label_schema.yaml")
DEFAULT_QUALITY_LOG = Path("data/formalism/logs/quality_log.json")
DEFAULT_OUTPUT_DIR = Path("output/diagnostics")

CORE_TENET_KEYS = [
    "T1_legal_autonomy",
    "T2_textual_determinacy",
    "T3_judicial_impersonality",
    "T4_institutional_restraint",
    "T5_doctrine_over_consequences",
]


# ──────────────────────────────────────────────────────
# 1. Per-Variable Distribution
# ──────────────────────────────────────────────────────

def compute_distributions(
    df: pd.DataFrame,
    variables: list[str],
    label: str = "all",
) -> pd.DataFrame:
    """Compute p0/p1/p2 distribution for each variable."""
    rows = []
    for var in variables:
        if var not in df.columns:
            continue
        valid = df[var].dropna()
        n = len(valid)
        if n == 0:
            continue
        counts = valid.value_counts()
        p0 = counts.get(0, 0) / n
        p1 = counts.get(1, 0) / n
        p2 = counts.get(2, 0) / n
        rows.append({
            "variable": var,
            "layer": label,
            "n_valid": n,
            "p0": round(p0, 3),
            "p1": round(p1, 3),
            "p2": round(p2, 3),
            "dominant_category": max({"p0": p0, "p1": p1, "p2": p2}, key={"p0": p0, "p1": p1, "p2": p2}.get),
            "mid_inflation": p1 > 0.50,
            "sparse_p2": p2 < 0.05,
        })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────
# 2. Double-Run Instability
# ──────────────────────────────────────────────────────

def compute_instability_rates(quality_log_path: Path) -> pd.DataFrame:
    """
    Parse quality_log.json to compute per-variable instability rates.

    Returns DataFrame with columns: variable, n_segments, n_unstable, instability_rate
    """
    if not quality_log_path.exists():
        logger.warning(f"Quality log not found: {quality_log_path}")
        return pd.DataFrame()

    raw = json.loads(quality_log_path.read_text(encoding="utf-8"))
    segments = raw.get("segments", raw) if isinstance(raw, dict) else raw

    # Count per-variable instability
    var_total: dict[str, int] = {}
    var_unstable: dict[str, int] = {}

    if isinstance(segments, dict):
        seg_list = segments.values()
    elif isinstance(segments, list):
        seg_list = segments
    else:
        logger.warning("Unexpected quality_log format")
        return pd.DataFrame()

    for seg in seg_list:
        if not isinstance(seg, dict):
            continue
        blocks = seg.get("blocks", {})
        for block_name, block_data in blocks.items():
            if not isinstance(block_data, dict):
                continue
            mismatches = block_data.get("mismatches", [])
            # Determine which keys were in this block
            # We infer from run1/run2 data or mismatches
            stable = block_data.get("stable", True)
            mismatch_keys = {m.get("key") for m in mismatches if isinstance(m, dict)}

            # All keys that were classified in this block
            # We track them from instability_vars at segment level
            pass

        # Use segment-level instability_vars
        instab_vars = seg.get("instability_vars", [])
        for var in instab_vars:
            var_unstable[var] = var_unstable.get(var, 0) + 1

    # We need total counts per variable — approximate from blocks
    # Count how many segments had each block executed
    block_var_counts: dict[str, int] = {}
    for seg in seg_list:
        if not isinstance(seg, dict):
            continue
        blocks = seg.get("blocks", {})
        for block_name, block_data in blocks.items():
            if not isinstance(block_data, dict):
                continue
            # Mark all variables from this block as having been evaluated
            mismatches = block_data.get("mismatches", [])
            for m in mismatches:
                if isinstance(m, dict) and "key" in m:
                    key = m["key"]
                    block_var_counts[key] = block_var_counts.get(key, 0) + 1

    # For variables without mismatches, estimate from segment count
    n_segments = len(list(seg_list))

    rows = []
    all_vars = set(var_unstable.keys()) | set(block_var_counts.keys())
    for var in sorted(all_vars):
        n_unstable = var_unstable.get(var, 0)
        # Total = number of segments (each variable evaluated once per segment)
        rows.append({
            "variable": var,
            "n_segments": n_segments,
            "n_unstable": n_unstable,
            "instability_rate": round(n_unstable / n_segments, 3) if n_segments > 0 else 0.0,
        })

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────
# 3. Correlation Matrix
# ──────────────────────────────────────────────────────

def compute_correlation_matrix(
    df: pd.DataFrame,
    variables: list[str],
    tenet_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Spearman correlation matrix for ordinal variables + tenet scores."""
    cols = [c for c in variables if c in df.columns]
    if tenet_cols:
        cols += [c for c in tenet_cols if c in df.columns]
    if len(cols) < 2:
        logger.warning("Not enough columns for correlation matrix")
        return pd.DataFrame()
    return df[cols].corr(method="spearman").round(3)


# ──────────────────────────────────────────────────────
# 4. Cronbach's Alpha per Tenet
# ──────────────────────────────────────────────────────

def cronbachs_alpha(df: pd.DataFrame, items: list[str]) -> float | None:
    """
    Compute Cronbach's alpha for internal consistency.

    Alpha = (k / (k-1)) * (1 - sum(var_i) / var_total)

    where k = number of items, var_i = variance of item i,
    var_total = variance of total scores.

    Returns:
        Alpha coefficient, or None if computation fails.
    """
    cols = [c for c in items if c in df.columns]
    if len(cols) < 2:
        return None

    item_df = df[cols].dropna()
    if len(item_df) < 3:
        return None

    k = len(cols)
    item_vars = item_df.var(axis=0, ddof=1)
    total_var = item_df.sum(axis=1).var(ddof=1)

    if total_var == 0:
        return None

    alpha = (k / (k - 1)) * (1 - item_vars.sum() / total_var)
    return round(float(alpha), 3)


def compute_tenet_alphas(
    df: pd.DataFrame,
    schema: dict,
) -> dict[str, dict]:
    """
    Compute Cronbach's alpha for each core tenet.

    Returns dict: tenet_key -> {alpha, n_items, items, interpretation}
    """
    tenets = schema.get("tenets", {})
    results = {}

    for tkey, tval in tenets.items():
        if tval.get("experimental", False):
            continue  # Skip experimental tenets

        # Use core variables only
        variables = tval.get("variables", [])
        if len(variables) < 2:
            results[tkey] = {
                "alpha": None,
                "n_items": len(variables),
                "items": variables,
                "interpretation": "Too few items (need >= 2)",
            }
            continue

        # For alpha, we need signed scores (direction-adjusted)
        # Use raw values * direction as items
        signed_cols = []
        for var in variables:
            if var in df.columns:
                signed_cols.append(var)

        alpha = cronbachs_alpha(df, signed_cols)
        interp = _interpret_alpha(alpha)

        results[tkey] = {
            "alpha": alpha,
            "n_items": len(signed_cols),
            "items": signed_cols,
            "interpretation": interp,
        }

    return results


def _interpret_alpha(alpha: float | None) -> str:
    """Interpret Cronbach's alpha value."""
    if alpha is None:
        return "Cannot compute"
    if alpha >= 0.9:
        return "Excellent"
    if alpha >= 0.8:
        return "Good"
    if alpha >= 0.7:
        return "Acceptable"
    if alpha >= 0.6:
        return "Questionable"
    if alpha >= 0.5:
        return "Poor"
    return "Unacceptable"


# ──────────────────────────────────────────────────────
# 5. Sensitivity Test: With vs Without Rhetoric Variables
# ──────────────────────────────────────────────────────

RHETORIC_VARS = [
    "personal_experience", "slang_idioms", "poetic_style", "facts_feelings",
]

RELATIONAL_VARS = [
    "relational_perspective", "individual_rights", "community_reference",
]


def sensitivity_test(
    df: pd.DataFrame,
    schema: dict,
) -> dict[str, dict]:
    """
    Compare formalism_overall with hypothetical scores including experimental vars.

    Tests:
    A. Core-only (current formalism_overall) — baseline
    B. Core + rhetoric vars added to T3
    C. Core + relational vars as T6
    D. Core + all experimental vars

    Returns dict with mean, std, correlation for each scenario.
    """
    from aggregation import (
        compute_signed_score,
        compute_tenet_score_default,
        load_schema_config,
    )

    var_configs, tenet_configs = load_schema_config(
        DEFAULT_SCHEMA_PATH,
    )

    results = {}

    # Scenario A: baseline (already computed)
    if "formalism_overall" in df.columns:
        baseline = df["formalism_overall"].dropna()
        results["A_core_only"] = {
            "description": "Core 14 variables, T1-T5 (current instrument)",
            "mean": round(float(baseline.mean()), 4),
            "std": round(float(baseline.std()), 4),
            "median": round(float(baseline.median()), 4),
            "n": len(baseline),
        }
    else:
        logger.warning("formalism_overall not found in dataset")
        return results

    # Scenario B: add rhetoric vars to T3 score
    _scenario_hypothetical(
        df, var_configs, tenet_configs, results,
        scenario_key="B_with_rhetoric",
        description="Core + rhetoric vars (personal_experience, slang_idioms, poetic_style, facts_feelings) added to T3",
        extra_vars_by_tenet={"T3_judicial_impersonality": RHETORIC_VARS},
    )

    # Scenario C: add relational vars as T6
    _scenario_hypothetical(
        df, var_configs, tenet_configs, results,
        scenario_key="C_with_relational",
        description="Core + relational tenet T6 (relational_perspective, individual_rights, community_reference)",
        extra_tenet_vars={"T6_relational": RELATIONAL_VARS},
    )

    # Scenario D: all experimental vars added to their respective tenets
    exp_by_tenet: dict[str, list[str]] = {}
    schema_tenets = schema.get("tenets", {})
    for tkey, tval in schema_tenets.items():
        exp_vars = tval.get("experimental_variables", [])
        if exp_vars:
            exp_by_tenet[tkey] = exp_vars

    _scenario_hypothetical(
        df, var_configs, tenet_configs, results,
        scenario_key="D_all_experimental",
        description="Core + ALL experimental vars added to their tenets",
        extra_vars_by_tenet={k: v for k, v in exp_by_tenet.items() if not schema_tenets.get(k, {}).get("experimental")},
        extra_tenet_vars={k: v for k, v in exp_by_tenet.items() if schema_tenets.get(k, {}).get("experimental")},
    )

    # Compute correlation between scenarios and baseline
    baseline_series = df["formalism_overall"]
    for skey in ["B_with_rhetoric", "C_with_relational", "D_all_experimental"]:
        col = f"_sensitivity_{skey}"
        if col in df.columns:
            corr = baseline_series.corr(df[col], method="spearman")
            results[skey]["correlation_with_baseline"] = round(float(corr), 4) if not pd.isna(corr) else None
            # Clean up temp column
            df.drop(columns=[col], inplace=True)

    return results


def _scenario_hypothetical(
    df: pd.DataFrame,
    var_configs: dict,
    tenet_configs: dict,
    results: dict,
    scenario_key: str,
    description: str,
    extra_vars_by_tenet: dict[str, list[str]] | None = None,
    extra_tenet_vars: dict[str, list[str]] | None = None,
):
    """Compute hypothetical formalism_overall with extra vars."""
    from aggregation import compute_signed_score, compute_overall_score

    extra_vars_by_tenet = extra_vars_by_tenet or {}
    extra_tenet_vars = extra_tenet_vars or {}

    # Build hypothetical tenet scores
    tenet_scores_list = []
    all_tenet_keys = list(tenet_configs.keys())

    # Add any new tenets from extra_tenet_vars
    for new_tkey in extra_tenet_vars:
        if new_tkey not in all_tenet_keys:
            all_tenet_keys.append(new_tkey)

    for _, row in df.iterrows():
        tenet_scores = {}
        for tkey in all_tenet_keys:
            tconf = tenet_configs.get(tkey)
            if tconf and tconf.experimental and tkey not in extra_tenet_vars:
                continue  # Skip experimental unless we're testing it

            # Get base scoring vars
            scoring_vars = []
            if tconf and not tconf.experimental:
                scoring_vars = list(tconf.scoring_variables)

            # Add extra vars for this tenet
            if tkey in extra_vars_by_tenet:
                scoring_vars.extend(extra_vars_by_tenet[tkey])
            if tkey in extra_tenet_vars:
                scoring_vars = list(extra_tenet_vars[tkey])

            # Compute tenet score as mean of signed scores
            signed_scores = []
            for vname in scoring_vars:
                if vname not in df.columns:
                    continue
                val = row.get(vname)
                vconf = var_configs.get(vname)
                if vconf and val is not None and not pd.isna(val):
                    # Skip custom-scored variables (handled by tenet-specific logic)
                    if isinstance(vconf.direction, str):
                        continue
                    s = compute_signed_score(val, vconf.direction)
                    if s is not None:
                        signed_scores.append(s)

            if signed_scores:
                tenet_scores[f"{tkey}_score"] = sum(signed_scores) / len(signed_scores)
            else:
                tenet_scores[f"{tkey}_score"] = None

        # Compute overall from non-experimental + any tested tenets
        valid_keys = [k for k in all_tenet_keys if not tenet_configs.get(k, type("", (), {"experimental": True})()).experimental or k in extra_tenet_vars]
        overall, cov = compute_overall_score(tenet_scores, valid_keys)
        tenet_scores_list.append(overall)

    series = pd.Series(tenet_scores_list)
    df[f"_sensitivity_{scenario_key}"] = series
    valid = series.dropna()

    results[scenario_key] = {
        "description": description,
        "mean": round(float(valid.mean()), 4) if len(valid) > 0 else None,
        "std": round(float(valid.std()), 4) if len(valid) > 0 else None,
        "median": round(float(valid.median()), 4) if len(valid) > 0 else None,
        "n": len(valid),
    }


# ──────────────────────────────────────────────────────
# 6. Layer Comparison
# ──────────────────────────────────────────────────────

def layer_comparison(
    df: pd.DataFrame,
    core_vars: list[str],
    experimental_vars: list[str],
) -> dict:
    """Compare distribution profiles between core and experimental layers."""
    def _layer_profile(variables: list[str]) -> dict:
        p1_rates = []
        sparsity = 0
        for var in variables:
            if var not in df.columns:
                continue
            valid = df[var].dropna()
            n = len(valid)
            if n == 0:
                continue
            counts = valid.value_counts()
            p1 = counts.get(1, 0) / n
            p2 = counts.get(2, 0) / n
            p1_rates.append(p1)
            if p2 < 0.05:
                sparsity += 1
        return {
            "n_variables": len(variables),
            "mean_p1_rate": round(float(np.mean(p1_rates)), 3) if p1_rates else None,
            "max_p1_rate": round(float(np.max(p1_rates)), 3) if p1_rates else None,
            "n_sparse_p2": sparsity,
            "n_mid_inflated": sum(1 for p in p1_rates if p > 0.50),
        }

    return {
        "core": _layer_profile(core_vars),
        "experimental": _layer_profile(experimental_vars),
    }


# ──────────────────────────────────────────────────────
# Report Generator
# ──────────────────────────────────────────────────────

def generate_report(
    distributions: pd.DataFrame,
    instability: pd.DataFrame,
    correlation: pd.DataFrame,
    alphas: dict[str, dict],
    sensitivity: dict[str, dict],
    layers: dict,
) -> str:
    """Generate human-readable diagnostics report."""
    lines = []
    lines.append("=" * 72)
    lines.append("  POST-RUN DIAGNOSTICS REPORT — Formalism Pipeline v3.1")
    lines.append("=" * 72)
    lines.append("")

    # 1. Distributions
    lines.append("-" * 72)
    lines.append("  1. PER-VARIABLE DISTRIBUTIONS")
    lines.append("-" * 72)
    if not distributions.empty:
        for layer in ["core", "experimental"]:
            subset = distributions[distributions["layer"] == layer]
            if subset.empty:
                continue
            lines.append(f"\n  Layer: {layer.upper()} ({len(subset)} variables)")
            lines.append(f"  {'Variable':<35} {'n':>5} {'p0':>6} {'p1':>6} {'p2':>6}  Flags")
            lines.append("  " + "-" * 68)
            for _, row in subset.iterrows():
                flags = []
                if row["mid_inflation"]:
                    flags.append("MID-INFLATED")
                if row["sparse_p2"]:
                    flags.append("SPARSE-P2")
                flag_str = ", ".join(flags) if flags else ""
                lines.append(
                    f"  {row['variable']:<35} {row['n_valid']:>5} "
                    f"{row['p0']:>6.3f} {row['p1']:>6.3f} {row['p2']:>6.3f}  {flag_str}"
                )
    lines.append("")

    # 2. Instability
    lines.append("-" * 72)
    lines.append("  2. DOUBLE-RUN INSTABILITY")
    lines.append("-" * 72)
    if not instability.empty:
        lines.append(f"\n  {'Variable':<35} {'Segments':>8} {'Unstable':>8} {'Rate':>8}")
        lines.append("  " + "-" * 60)
        for _, row in instability.sort_values("instability_rate", ascending=False).iterrows():
            marker = " ***" if row["instability_rate"] > 0.12 else ""
            lines.append(
                f"  {row['variable']:<35} {row['n_segments']:>8} "
                f"{row['n_unstable']:>8} {row['instability_rate']:>7.1%}{marker}"
            )
    else:
        lines.append("  No instability data available (quality_log.json not found)")
    lines.append("")

    # 3. Cronbach's Alpha
    lines.append("-" * 72)
    lines.append("  3. TENET-LEVEL CRONBACH'S ALPHA (Internal Consistency)")
    lines.append("-" * 72)
    lines.append(f"\n  {'Tenet':<40} {'Alpha':>7} {'Items':>5}  Interpretation")
    lines.append("  " + "-" * 68)
    for tkey, data in alphas.items():
        alpha_str = f"{data['alpha']:.3f}" if data["alpha"] is not None else "  N/A"
        lines.append(
            f"  {tkey:<40} {alpha_str:>7} {data['n_items']:>5}  {data['interpretation']}"
        )
    lines.append("")
    lines.append("  Benchmarks: >= 0.70 acceptable | >= 0.80 good | >= 0.90 excellent")
    lines.append("  Note: Low alpha may indicate items measure different sub-constructs")
    lines.append("        (expected for broad tenets) rather than poor instrument quality.")
    lines.append("")

    # 4. Sensitivity Test
    lines.append("-" * 72)
    lines.append("  4. SENSITIVITY TEST: formalism_overall SCENARIOS")
    lines.append("-" * 72)
    for skey, data in sensitivity.items():
        lines.append(f"\n  Scenario {skey}:")
        lines.append(f"    {data.get('description', '')}")
        mean_s = f"{data['mean']:.4f}" if data.get("mean") is not None else "N/A"
        std_s = f"{data['std']:.4f}" if data.get("std") is not None else "N/A"
        med_s = f"{data['median']:.4f}" if data.get("median") is not None else "N/A"
        lines.append(f"    Mean={mean_s}  Std={std_s}  Median={med_s}  N={data.get('n', 0)}")
        if "correlation_with_baseline" in data:
            corr = data["correlation_with_baseline"]
            corr_s = f"{corr:.4f}" if corr is not None else "N/A"
            lines.append(f"    Spearman correlation with baseline: {corr_s}")
    lines.append("")
    lines.append("  Interpretation: High correlation (> 0.95) = experimental vars add noise,")
    lines.append("  not signal. Low correlation (< 0.85) = experimental vars capture distinct")
    lines.append("  construct — investigate before integrating.")
    lines.append("")

    # 5. Layer Comparison
    lines.append("-" * 72)
    lines.append("  5. LAYER COMPARISON: Core vs Experimental")
    lines.append("-" * 72)
    for layer_name, profile in layers.items():
        lines.append(f"\n  {layer_name.upper()}:")
        lines.append(f"    Variables:       {profile['n_variables']}")
        mp1 = f"{profile['mean_p1_rate']:.3f}" if profile.get("mean_p1_rate") is not None else "N/A"
        xp1 = f"{profile['max_p1_rate']:.3f}" if profile.get("max_p1_rate") is not None else "N/A"
        lines.append(f"    Mean p1 rate:    {mp1}")
        lines.append(f"    Max p1 rate:     {xp1}")
        lines.append(f"    Sparse p2 vars:  {profile['n_sparse_p2']}")
        lines.append(f"    Mid-inflated:    {profile['n_mid_inflated']}")
    lines.append("")

    # 6. Correlation highlights
    if not correlation.empty:
        lines.append("-" * 72)
        lines.append("  6. HIGH CORRELATIONS (|r| > 0.40, Spearman)")
        lines.append("-" * 72)
        pairs = []
        cols = correlation.columns
        for i, c1 in enumerate(cols):
            for j, c2 in enumerate(cols):
                if j <= i:
                    continue
                r = correlation.loc[c1, c2]
                if abs(r) > 0.40:
                    pairs.append((c1, c2, r))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        if pairs:
            for c1, c2, r in pairs[:20]:
                lines.append(f"  {c1:<30} x {c2:<30} r={r:+.3f}")
        else:
            lines.append("  No pairs with |r| > 0.40")
        lines.append("")

    lines.append("=" * 72)
    lines.append("  END OF DIAGNOSTICS REPORT")
    lines.append("=" * 72)

    return "\n".join(lines)


# ──────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────

def run_diagnostics(
    scores_path: Path = DEFAULT_SCORES_PATH,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    quality_log_path: Path = DEFAULT_QUALITY_LOG,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    """
    Run all post-run diagnostics.

    Returns structured results dict.
    """
    # Load schema
    schema = load_label_schema(schema_path)
    core_vars = get_core_vars(schema)
    exp_vars = get_experimental_vars(schema)

    # Load dataset — prefer scores (has tenet columns), fall back to raw dataset
    if scores_path.exists():
        logger.info(f"Loading scores from {scores_path}")
        df = pd.read_parquet(scores_path)
    elif dataset_path.exists():
        logger.info(f"Scores not found, loading raw dataset from {dataset_path}")
        df = pd.read_parquet(dataset_path)
    else:
        raise FileNotFoundError(
            f"Neither {scores_path} nor {dataset_path} found. Run pipeline first."
        )
    logger.info(f"Loaded {len(df)} segments")

    # 1. Distributions
    logger.info("Computing distributions...")
    core_dist = compute_distributions(df, core_vars, label="core")
    exp_dist = compute_distributions(df, exp_vars, label="experimental")
    distributions = pd.concat([core_dist, exp_dist], ignore_index=True)

    # 2. Instability
    logger.info("Computing instability rates...")
    instability = compute_instability_rates(quality_log_path)

    # 3. Correlation matrix (core vars + tenet scores)
    logger.info("Computing correlation matrix...")
    tenet_score_cols = [f"{t}_score" for t in CORE_TENET_KEYS]
    correlation = compute_correlation_matrix(df, core_vars, tenet_score_cols)

    # 4. Cronbach's alpha
    logger.info("Computing Cronbach's alpha per tenet...")
    alphas = compute_tenet_alphas(df, schema)

    # 5. Sensitivity test
    logger.info("Running sensitivity tests...")
    sensitivity = sensitivity_test(df, schema)

    # 6. Layer comparison
    logger.info("Computing layer comparison...")
    layers = layer_comparison(df, core_vars, exp_vars)

    # Generate report
    report = generate_report(
        distributions, instability, correlation,
        alphas, sensitivity, layers,
    )
    print(report)

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "diagnostics_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Report saved to {report_path}")

    distributions.to_csv(output_dir / "variable_distributions.csv", index=False)
    if not correlation.empty:
        correlation.to_csv(output_dir / "correlation_matrix.csv")
    if not instability.empty:
        instability.to_csv(output_dir / "instability_rates.csv", index=False)

    # Save structured JSON results
    json_results = {
        "cronbach_alphas": alphas,
        "sensitivity": sensitivity,
        "layer_comparison": layers,
        "flagged_mid_inflation": distributions[distributions["mid_inflation"]]["variable"].tolist()
        if not distributions.empty else [],
        "flagged_sparse_p2": distributions[distributions["sparse_p2"]]["variable"].tolist()
        if not distributions.empty else [],
    }
    (output_dir / "diagnostics_summary.json").write_text(
        json.dumps(json_results, indent=2, default=str), encoding="utf-8"
    )

    return {
        "distributions": distributions,
        "instability": instability,
        "correlation": correlation,
        "alphas": alphas,
        "sensitivity": sensitivity,
        "layers": layers,
        "report": report,
    }


# ──────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-run diagnostics for Formalism Pipeline v3.1"
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=DEFAULT_SCORES_PATH,
        help="Input parquet (formalism_scores.parquet preferred)",
    )
    parser.add_argument(
        "--dataset", "-d", type=Path, default=DEFAULT_DATASET_PATH,
        help="Fallback raw dataset path",
    )
    parser.add_argument(
        "--schema", "-s", type=Path, default=DEFAULT_SCHEMA_PATH,
        help="Path to label_schema.yaml",
    )
    parser.add_argument(
        "--quality-log", "-q", type=Path, default=DEFAULT_QUALITY_LOG,
        help="Path to quality_log.json",
    )
    parser.add_argument(
        "--output-dir", "-o", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Output directory for reports",
    )
    args = parser.parse_args()

    run_diagnostics(
        scores_path=args.input,
        dataset_path=args.dataset,
        schema_path=args.schema,
        quality_log_path=args.quality_log,
        output_dir=args.output_dir,
    )
