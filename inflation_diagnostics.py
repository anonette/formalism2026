"""
Mid-Category Inflation Diagnostics for Formalism Pipeline.

Detects over-assignment of "1" (hedging) in ordinal variables after LLM classification.

Diagnostic checks:
  1. Per-variable distribution (p0, p1, p2)
  2. Inflation heuristic flags (dominant mid, weak polarization, low p2)
  3. Shannon entropy
  4. Block-level aggregation
  5. Tenet-level skew
  6. Instability correlation
  7. Manual audit triggers

Run after first full LLM classification to identify calibration issues.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


# ──────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────

DEFAULT_DATASET_PATH = Path("data/formalism/datasets/formalism_dataset.parquet")
DEFAULT_SCHEMA_PATH = Path("data/formalism/config/label_schema.yaml")

# Inflation thresholds
THRESHOLD_DOMINANT_MID = 0.50      # Rule A: p1 > 0.50
THRESHOLD_LOW_P2 = 0.05            # Rule C: p2 < 0.05
THRESHOLD_AUDIT_P1 = 0.55          # Manual audit trigger
THRESHOLD_AUDIT_INSTABILITY = 0.12 # Manual audit trigger
THRESHOLD_LOW_ENTROPY = 0.5
THRESHOLD_HIGH_ENTROPY = 0.9

# Maximum entropy for 3 categories
MAX_ENTROPY_3CAT = math.log(3)  # ≈ 1.0986


@dataclass
class VariableStats:
    """Statistics for a single variable."""
    name: str
    block: str
    tenet: str
    n_valid: int
    n_total: int
    p0: float
    p1: float
    p2: float
    entropy: float
    skew: float  # p2 - p0
    instability_rate: float | None
    flags: list[str]


def load_schema_metadata(schema_path: Path) -> dict[str, dict]:
    """Load variable metadata from schema."""
    schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    meta = {}
    for v in schema.get("variables", []):
        meta[v["name"]] = {
            "block": v.get("block", "unknown"),
            "tenet": v.get("tenet", "unknown"),
            "method": v.get("method", "llm"),
        }
    return meta


# ──────────────────────────────────────────────────────
# Core Diagnostic Functions
# ──────────────────────────────────────────────────────

def compute_distribution(series: pd.Series) -> tuple[float, float, float, int]:
    """
    Compute p0, p1, p2 distribution for a variable.
    
    Returns:
        (p0, p1, p2, n_valid)
    """
    valid = series.dropna()
    n_valid = len(valid)
    
    if n_valid == 0:
        return 0.0, 0.0, 0.0, 0
    
    counts = valid.value_counts()
    p0 = counts.get(0, 0) / n_valid
    p1 = counts.get(1, 0) / n_valid
    p2 = counts.get(2, 0) / n_valid
    
    return p0, p1, p2, n_valid


def compute_entropy(p0: float, p1: float, p2: float) -> float:
    """
    Compute Shannon entropy for 3-category distribution.
    
    H = -Σ p_k * log(p_k)
    
    Returns entropy in [0, log(3)] ≈ [0, 1.099]
    """
    entropy = 0.0
    for p in [p0, p1, p2]:
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


def compute_instability_rate(df: pd.DataFrame, var_name: str) -> float | None:
    """
    Compute instability rate from _all_stable column if available.
    
    For more detailed per-variable instability, would need raw LLM logs.
    Returns None if stability data not available.
    """
    if "_all_stable" not in df.columns:
        return None
    
    # This is segment-level stability, not variable-level
    # For now, return overall instability as proxy
    valid = df[var_name].notna()
    if valid.sum() == 0:
        return None
    
    # Count segments where variable is valid but _all_stable is False
    unstable = (valid & ~df["_all_stable"].fillna(True)).sum()
    return unstable / valid.sum()


def check_inflation_flags(p0: float, p1: float, p2: float, 
                          instability: float | None) -> list[str]:
    """
    Apply inflation heuristic flags.
    
    Rule A: Dominant mid-category (p1 > 0.50)
    Rule B: Weak polarization (p1 > p0 + p2)
    Rule C: Low p2 frequency (p2 < 0.05)
    """
    flags = []
    
    # Rule A: Dominant mid-category
    if p1 > THRESHOLD_DOMINANT_MID:
        flags.append(f"RULE_A: p1={p1:.2f} > 0.50 (dominant mid)")
    
    # Rule B: Weak polarization
    if p1 > (p0 + p2):
        flags.append(f"RULE_B: p1={p1:.2f} > p0+p2={p0+p2:.2f} (weak polarization)")
    
    # Rule C: Low p2 frequency
    if p2 < THRESHOLD_LOW_P2 and p2 >= 0:
        flags.append(f"RULE_C: p2={p2:.2f} < 0.05 (low strong signal)")
    
    # Audit trigger
    if instability is not None:
        if p1 > THRESHOLD_AUDIT_P1 and instability > THRESHOLD_AUDIT_INSTABILITY:
            flags.append(f"AUDIT_TRIGGER: p1={p1:.2f} + instability={instability:.2f}")
    
    return flags


def analyze_variable(df: pd.DataFrame, var_name: str, 
                     meta: dict) -> VariableStats | None:
    """Analyze a single variable for inflation."""
    if var_name not in df.columns:
        return None
    
    var_meta = meta.get(var_name, {})
    
    # Skip mechanical variables
    if var_meta.get("method") == "mechanical":
        return None
    
    p0, p1, p2, n_valid = compute_distribution(df[var_name])
    
    if n_valid == 0:
        return None
    
    entropy = compute_entropy(p0, p1, p2)
    skew = p2 - p0
    instability = compute_instability_rate(df, var_name)
    flags = check_inflation_flags(p0, p1, p2, instability)
    
    return VariableStats(
        name=var_name,
        block=var_meta.get("block", "unknown"),
        tenet=var_meta.get("tenet", "unknown"),
        n_valid=n_valid,
        n_total=len(df),
        p0=p0,
        p1=p1,
        p2=p2,
        entropy=entropy,
        skew=skew,
        instability_rate=instability,
        flags=flags,
    )


# ──────────────────────────────────────────────────────
# Aggregate Diagnostics
# ──────────────────────────────────────────────────────

def compute_block_summary(stats: list[VariableStats]) -> dict[str, dict]:
    """Compute mean p1 and flag count per block."""
    blocks: dict[str, list[VariableStats]] = {}
    for s in stats:
        if s.block not in blocks:
            blocks[s.block] = []
        blocks[s.block].append(s)
    
    summary = {}
    for block, vars_list in blocks.items():
        p1_values = [v.p1 for v in vars_list]
        flag_count = sum(len(v.flags) for v in vars_list)
        summary[block] = {
            "n_vars": len(vars_list),
            "mean_p1": sum(p1_values) / len(p1_values) if p1_values else 0,
            "max_p1": max(p1_values) if p1_values else 0,
            "flag_count": flag_count,
            "variables": [v.name for v in vars_list],
        }
    return summary


def compute_tenet_summary(stats: list[VariableStats]) -> dict[str, dict]:
    """Compute mean raw score and p1 per tenet."""
    tenets: dict[str, list[VariableStats]] = {}
    for s in stats:
        if s.tenet not in tenets:
            tenets[s.tenet] = []
        tenets[s.tenet].append(s)
    
    summary = {}
    for tenet, vars_list in tenets.items():
        p1_values = [v.p1 for v in vars_list]
        # Compute expected raw mean: E[X] = 0*p0 + 1*p1 + 2*p2
        raw_means = [v.p1 + 2*v.p2 for v in vars_list]
        summary[tenet] = {
            "n_vars": len(vars_list),
            "mean_p1": sum(p1_values) / len(p1_values) if p1_values else 0,
            "mean_raw": sum(raw_means) / len(raw_means) if raw_means else 0,
            "variables": [v.name for v in vars_list],
        }
    return summary


# ──────────────────────────────────────────────────────
# Report Generation
# ──────────────────────────────────────────────────────

def generate_report(stats: list[VariableStats], 
                    block_summary: dict, 
                    tenet_summary: dict) -> str:
    """Generate formatted diagnostic report."""
    lines = []
    lines.append("=" * 70)
    lines.append("MID-CATEGORY INFLATION DIAGNOSTIC REPORT")
    lines.append("=" * 70)
    
    # Overall summary
    flagged = [s for s in stats if s.flags]
    lines.append(f"\nVariables analyzed: {len(stats)}")
    lines.append(f"Variables flagged: {len(flagged)}")
    
    # Per-variable details
    lines.append("\n" + "-" * 70)
    lines.append("VARIABLE DISTRIBUTION SUMMARY")
    lines.append("-" * 70)
    
    for s in sorted(stats, key=lambda x: -x.p1):  # Sort by p1 descending
        status = "FLAG" if s.flags else "OK"
        inst_str = f"{s.instability_rate:.2f}" if s.instability_rate is not None else "N/A"
        
        lines.append(f"\n{s.name}:")
        lines.append(f"  p0={s.p0:.2f}  p1={s.p1:.2f}  p2={s.p2:.2f}")
        lines.append(f"  entropy={s.entropy:.2f}  skew={s.skew:+.2f}  instability={inst_str}")
        lines.append(f"  n_valid={s.n_valid}/{s.n_total}")
        
        if s.flags:
            for flag in s.flags:
                lines.append(f"  ⚠️  {flag}")
        else:
            lines.append(f"  ✓ OK")
    
    # Block summary
    lines.append("\n" + "-" * 70)
    lines.append("BLOCK-LEVEL SUMMARY")
    lines.append("-" * 70)
    
    for block, bsum in sorted(block_summary.items()):
        status = "⚠️" if bsum["flag_count"] > 0 else "✓"
        lines.append(f"\n{block}: {status}")
        lines.append(f"  mean_p1={bsum['mean_p1']:.2f}  max_p1={bsum['max_p1']:.2f}")
        lines.append(f"  flags={bsum['flag_count']}  vars={bsum['variables']}")
    
    # Tenet summary
    lines.append("\n" + "-" * 70)
    lines.append("TENET-LEVEL SUMMARY")
    lines.append("-" * 70)
    
    for tenet, tsum in sorted(tenet_summary.items()):
        lines.append(f"\n{tenet}:")
        lines.append(f"  mean_p1={tsum['mean_p1']:.2f}  mean_raw={tsum['mean_raw']:.2f}")
        lines.append(f"  vars={tsum['variables']}")
    
    # Recommendations
    lines.append("\n" + "-" * 70)
    lines.append("RECOMMENDATIONS")
    lines.append("-" * 70)
    
    if not flagged:
        lines.append("\n✓ No inflation detected. Distributions appear healthy.")
    else:
        lines.append(f"\n⚠️ {len(flagged)} variable(s) show potential mid-category inflation:")
        for s in flagged:
            lines.append(f"\n  {s.name}:")
            if any("RULE_A" in f or "RULE_B" in f for f in s.flags):
                lines.append("    → Consider tightening Level 1 definition in prompt")
                lines.append("    → Add: 'must play central role, not merely appear in background'")
            if any("RULE_C" in f for f in s.flags):
                lines.append("    → Consider relaxing Level 2 threshold")
                lines.append("    → Or: verify Level 2 is genuinely rare in corpus")
            if any("AUDIT" in f for f in s.flags):
                lines.append("    → MANUAL AUDIT: Sample 10 cases coded as 1, verify substantive")
    
    # Healthy distribution reference
    lines.append("\n" + "-" * 70)
    lines.append("REFERENCE: HEALTHY DISTRIBUTIONS")
    lines.append("-" * 70)
    lines.append("""
  Typical healthy ordinal variable:
    p0 ≈ 0.40–0.60  (absent)
    p1 ≈ 0.25–0.45  (moderate)
    p2 ≈ 0.05–0.20  (strong)

  Warning signs:
    p1 > 0.60     → inflation (model hedging)
    p2 ≈ 0        → overly strict Level 2 threshold
    p0 < 0.20     → over-detecting signal
    entropy > 0.95 with high p1 → indecisive threshold
""")
    
    lines.append("=" * 70)
    
    return "\n".join(lines)


# ──────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────

def run_inflation_diagnostics(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """
    Run full inflation diagnostics on dataset.
    
    Args:
        dataset_path: Path to formalism_dataset.parquet
        schema_path: Path to label_schema.yaml
        output_path: Optional path to save report
    
    Returns:
        Dict with stats, summaries, and report
    """
    import logging
    logger = logging.getLogger("inflation_diagnostics")
    
    # Load data
    logger.info(f"Loading dataset from {dataset_path}")
    df = pd.read_parquet(dataset_path)
    logger.info(f"Loaded {len(df)} segments")
    
    # Load schema metadata
    meta = load_schema_metadata(schema_path)
    
    # Analyze each variable
    stats = []
    for var_name in meta.keys():
        s = analyze_variable(df, var_name, meta)
        if s:
            stats.append(s)
    
    logger.info(f"Analyzed {len(stats)} variables")
    
    # Compute summaries
    block_summary = compute_block_summary(stats)
    tenet_summary = compute_tenet_summary(stats)
    
    # Generate report
    report = generate_report(stats, block_summary, tenet_summary)
    
    # Print report
    print(report)
    
    # Save if requested
    if output_path:
        output_path.write_text(report, encoding="utf-8")
        logger.info(f"Report saved to {output_path}")
    
    # Return structured results
    return {
        "stats": stats,
        "block_summary": block_summary,
        "tenet_summary": tenet_summary,
        "report": report,
        "flagged_variables": [s.name for s in stats if s.flags],
    }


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
    
    parser = argparse.ArgumentParser(
        description="Run mid-category inflation diagnostics"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Input parquet with LLM classifications",
    )
    parser.add_argument(
        "--schema", "-s",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to label_schema.yaml",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Optional path to save report",
    )
    
    args = parser.parse_args()
    
    run_inflation_diagnostics(
        dataset_path=args.input,
        schema_path=args.schema,
        output_path=args.output,
    )
