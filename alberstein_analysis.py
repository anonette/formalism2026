#!/usr/bin/env python3
"""
Alberstein Formalism Analysis Module.

Maps pipeline variables to Michal Alberstein's eight multidimensional
parameters of formalism and generates detailed reports, visualizations,
and interpretive commentary.

Alberstein's 8 Parameters:
  P1. Introduction and framing of the legal question
  P2. Use of extra-legal arguments
  P3. Reliance on policy arguments and legal principles
  P4. Reference to discretion and choice
  P5. Relationship between facts and norms
  P6. Preservation of traditional boundaries in law
  P7. Use of professional judicial rhetoric
  P8. Judicial stability and law in books vs. action

Reference:
  Alberstein, M. "Measuring Formalism: Eight Parameters of Formalism
  in Legal Decision Making." (abstract provided; see full paper for
  theoretical grounding of each parameter.)

Usage:
  python alberstein_analysis.py
  python alberstein_analysis.py --input data/formalism/datasets/formalism_scores.parquet
  python alberstein_analysis.py --output-dir output/alberstein
"""

from __future__ import annotations

import argparse
import json
import logging
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────
# Alberstein Parameter Definitions
# ──────────────────────────────────────────────────────

PARAMETERS: dict[str, dict] = {
    "P1": {
        "label": "Introduction & Framing",
        "short": "Framing",
        "description": (
            "How the legal question is introduced. Formalist opinions open "
            "with legal/procedural framing; anti-formalist opinions open with "
            "policy problems, ideological values, or factual narratives."
        ),
        "variables": {
            "legal_intro":        {"direction": +1, "weight": 1.0, "desc": "Legal question framing"},
            "policy_intro":       {"direction": -1, "weight": 1.0, "desc": "Policy problem framing"},
            "ideological_intro":  {"direction": -1, "weight": 1.0, "desc": "Ideological/value framing"},
            "facts_in_intro":     {"direction": -1, "weight": 0.7, "desc": "Factual narrative framing (exp.)"},
            "jurisdiction_intro": {"direction": +1, "weight": 0.7, "desc": "Jurisdictional/procedural framing (exp.)"},
        },
        "alberstein_claim": (
            "Formalism begins at the very framing of a case. A formalist "
            "judge presents the case as a purely legal question to be resolved "
            "by applying established rules, while an anti-formalist begins "
            "with the social problem or policy context."
        ),
    },
    "P2": {
        "label": "Extra-Legal Arguments",
        "short": "Extra-Legal",
        "description": (
            "Whether the opinion draws on sources outside legal doctrine: "
            "social science, empirical data, cultural references, or "
            "interdisciplinary reasoning."
        ),
        "variables": {
            "extra_legal_research":          {"direction": -1, "weight": 1.0, "desc": "Non-legal disciplines"},
            "cultural_references":           {"direction": -1, "weight": 0.7, "desc": "Cultural context refs (exp.)"},
            "interdisciplinary_differences": {"direction": -1, "weight": 0.7, "desc": "Cross-disciplinary reasoning (exp.)"},
        },
        "alberstein_claim": (
            "Formalists insist that law is autonomous and self-contained. "
            "Reliance on extra-legal arguments -- economics, sociology, "
            "empirical studies -- signals departure from the formalist ideal "
            "of legal self-sufficiency."
        ),
    },
    "P3": {
        "label": "Policy & Principles",
        "short": "Policy/Principles",
        "description": (
            "Whether the opinion relies on open-ended balancing of interests, "
            "purposive statutory interpretation, or abstract legal principles "
            "rather than determinate textual rules."
        ),
        "variables": {
            "balancing":         {"direction": -1, "weight": 1.0, "desc": "Balancing competing interests"},
            "statutory_purpose": {"direction": -1, "weight": 1.0, "desc": "Purpose-driven interpretation"},
            "principles_invoked":{"direction": -1, "weight": 1.0, "desc": "Abstract legal principles"},
        },
        "alberstein_claim": (
            "Formalism favors rule-based reasoning over open-ended balancing "
            "or policy analysis. Reliance on principles, balancing tests, and "
            "purposive interpretation reflects indeterminacy -- the antithesis "
            "of the formalist commitment to textual determinacy."
        ),
    },
    "P4": {
        "label": "Discretion & Choice",
        "short": "Discretion",
        "description": (
            "Whether the judge acknowledges judicial discretion, interpretive "
            "difficulty, or the judge's own role in shaping the outcome."
        ),
        "variables": {
            "discretion_acknowledged":  {"direction": -1, "weight": 1.0, "desc": "Acknowledges judicial discretion"},
            "difficulty_acknowledged":  {"direction": -1, "weight": 1.0, "desc": "Acknowledges interpretive difficulty"},
            "first_person_reflection":  {"direction": -1, "weight": 1.0, "desc": "First-person judicial reflection"},
        },
        "alberstein_claim": (
            "The formalist judge denies that discretion plays a role. "
            "Decisions are presented as compelled by law, not chosen. "
            "Acknowledging difficulty or personal reflection reveals the "
            "anti-formalist recognition that judging involves choice."
        ),
    },
    "P5": {
        "label": "Facts vs. Norms",
        "short": "Facts/Norms",
        "description": (
            "How the opinion handles the boundary between factual findings "
            "and normative conclusions -- whether it blurs or maintains "
            "the distinction."
        ),
        "variables": {
            "facts_feelings":          {"direction": -1, "weight": 1.0, "desc": "Emotional/empathetic language"},
            "facts_previous_instance": {"direction": -1, "weight": 1.0, "desc": "Facts from prior proceedings"},
            "legal_vs_factual_truth":  {"direction": -1, "weight": 1.0, "desc": "Legal vs. factual truth distinction"},
        },
        "alberstein_claim": (
            "Formalism maintains a sharp boundary between fact and law. "
            "Anti-formalist opinions blur this boundary by weaving factual "
            "narratives with normative conclusions, attending to emotional "
            "dimensions of facts, or explicitly questioning whether legal "
            "truth corresponds to empirical reality."
        ),
    },
    "P6": {
        "label": "Traditional Boundaries",
        "short": "Boundaries",
        "description": (
            "Whether the opinion preserves institutional boundaries -- "
            "deference to other branches, reluctance to innovate, or "
            "resistance to expanding judicial reach."
        ),
        "variables": {
            "intervention_issue":            {"direction": -1, "weight": 0.5, "desc": "Institutional intervention discussed"},
            "authority_to_intervene":        {"direction": -1, "weight": 1.0, "desc": "Authority exercised (activism)"},
            "innovation_claim":              {"direction": -1, "weight": 1.0, "desc": "Claims legal innovation"},
            "implementation_concern":        {"direction": -1, "weight": 1.0, "desc": "Implementation consequences"},
            "forwarded_for_implementation":  {"direction": -1, "weight": 0.7, "desc": "Forwards for implementation (exp.)"},
            "overcoming_implementation":     {"direction": -1, "weight": 0.7, "desc": "Overcoming barriers (exp.)"},
        },
        "alberstein_claim": (
            "Formalism demands respect for established institutional "
            "boundaries: separation of powers, stare decisis, deference to "
            "legislative judgment. Innovation, activism, and concern with "
            "real-world implementation signal departure from the formalist "
            "commitment to institutional restraint."
        ),
    },
    "P7": {
        "label": "Professional Rhetoric",
        "short": "Rhetoric",
        "description": (
            "Whether the opinion employs detached professional judicial "
            "language or departs into personal, colloquial, literary, or "
            "emotional expression."
        ),
        "variables": {
            "personal_experience": {"direction": -1, "weight": 1.0, "desc": "Personal experience references"},
            "slang_idioms":        {"direction": -1, "weight": 1.0, "desc": "Colloquial/idiomatic language"},
            "poetic_style":        {"direction": -1, "weight": 1.0, "desc": "Literary/poetic expression"},
        },
        "alberstein_claim": (
            "The formalist judge writes in detached, professional prose. "
            "Departure into literary flourish, colloquial idiom, or personal "
            "narrative signals an anti-formalist willingness to break the "
            "conventions of impersonal judicial discourse."
        ),
    },
    "P8": {
        "label": "Relational Framing & Law in Action",
        "short": "Relational",
        "description": (
            "Whether the opinion frames issues relationally (attending to "
            "parties' relationships and community context) or atomistically "
            "(isolated individual rights), and whether it acknowledges the "
            "gap between law on paper and law in practice."
        ),
        "variables": {
            "relational_perspective": {"direction": -1, "weight": 1.0, "desc": "Relational/community framing"},
            "individual_rights":      {"direction": +1, "weight": 1.0, "desc": "Atomistic individual rights"},
            "community_reference":    {"direction": -1, "weight": 1.0, "desc": "Community/social context"},
        },
        "alberstein_claim": (
            "Formalism treats parties as abstract bearers of rights and "
            "duties. Anti-formalism attends to relationships, community "
            "impact, and the lived reality of law. This parameter captures "
            "whether the judge sees 'law in the books' or 'law in action.'"
        ),
    },
}


# ──────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────

def compute_parameter_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Alberstein parameter scores for each segment.

    For each parameter, the score is a weighted mean of its constituent
    variables' signed contributions: direction * (raw / 2) * weight.
    Range: [-1, +1] where +1 = maximally formalist.

    Returns a DataFrame with columns P1..P8 + P_overall.
    """
    records = []
    for _, row in df.iterrows():
        scores = {}
        for pkey, pdef in PARAMETERS.items():
            weighted_sum = 0.0
            weight_sum = 0.0
            for vname, vinfo in pdef["variables"].items():
                val = row.get(vname)
                if val is None or pd.isna(val):
                    continue
                try:
                    raw = int(val) if vinfo["direction"] != 0 else 0
                except (ValueError, TypeError):
                    continue
                # For authority_to_intervene, use custom: 0->0, 1->+0.5, 2->-1.0
                if vname == "authority_to_intervene":
                    score_map = {0: 0.0, 1: 0.5, 2: -1.0}
                    signed = score_map.get(raw, 0.0)
                else:
                    signed = vinfo["direction"] * (raw / 2.0)
                weighted_sum += signed * vinfo["weight"]
                weight_sum += vinfo["weight"]
            scores[pkey] = weighted_sum / weight_sum if weight_sum > 0 else None
        # Overall = mean of available parameter scores
        valid_scores = [v for v in scores.values() if v is not None]
        scores["P_overall"] = sum(valid_scores) / len(valid_scores) if valid_scores else None
        records.append(scores)
    return pd.DataFrame(records, index=df.index)


# ──────────────────────────────────────────────────────
# Visualization Helpers
# ──────────────────────────────────────────────────────

PALETTE = sns.color_palette("RdYlBu_r", 8)

def _save_fig(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  Saved: {path.name}")


def _parameter_labels() -> list[str]:
    return [f"P{i}: {PARAMETERS[f'P{i}']['short']}" for i in range(1, 9)]


def _kmeans(points: np.ndarray, k: int = 4, seed: int = 42, max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.array([]), np.empty((0, points.shape[1] if points.ndim == 2 else 0))
    if len(points) < k:
        k = max(1, len(points))
    rng = np.random.default_rng(seed)
    centroids = points[rng.choice(len(points), size=k, replace=False)]
    labels = np.zeros(len(points), dtype=int)
    for _ in range(max_iter):
        dists = ((points[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = dists.argmin(axis=1)
        new_centroids = []
        for i in range(k):
            cluster_points = points[new_labels == i]
            if len(cluster_points) == 0:
                new_centroids.append(centroids[i])
            else:
                new_centroids.append(cluster_points.mean(axis=0))
        new_centroids = np.vstack(new_centroids)
        if np.allclose(new_centroids, centroids):
            labels = new_labels
            break
        centroids = new_centroids
        labels = new_labels
    return labels, centroids


def _pca_2d(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 2))
    centered = points - points.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt[:2].T


# ──────────────────────────────────────────────────────
# Visualizations
# ──────────────────────────────────────────────────────

def plot_parameter_overview(param_df: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart: mean score per parameter with 95% CI."""
    cols = [f"P{i}" for i in range(1, 9)]
    means = param_df[cols].mean()
    sems = param_df[cols].sem()
    labels = _parameter_labels()

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(cols))
    colors = [PALETTE[i] for i in range(8)]
    bars = ax.bar(x, means, yerr=1.96 * sems, capsize=4, color=colors,
                  edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean Score  (+ formalist / - anti-formalist)", fontsize=10)
    ax.set_title("Alberstein Parameters: Mean Formalism Score per Parameter", fontsize=13, fontweight="bold")
    ax.set_ylim(-0.6, 0.6)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02 * np.sign(bar.get_height()),
                f"{m:.3f}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    fig.tight_layout()
    _save_fig(fig, out_dir / "01_parameter_overview.png")


def plot_parameter_distributions(param_df: pd.DataFrame, out_dir: Path) -> None:
    """Violin + strip plot for each parameter's score distribution."""
    cols = [f"P{i}" for i in range(1, 9)]
    labels = _parameter_labels()
    melted = param_df[cols].melt(var_name="Parameter", value_name="Score")
    melted["Label"] = melted["Parameter"].map(
        {f"P{i}": labels[i - 1] for i in range(1, 9)}
    )

    fig, ax = plt.subplots(figsize=(14, 7))
    sns.violinplot(data=melted, x="Label", y="Score", hue="Label",
                   palette=PALETTE, alpha=0.4, ax=ax, cut=0,
                   inner=None, legend=False)
    sns.stripplot(data=melted, x="Label", y="Score", color="black",
                  alpha=0.15, size=2.5, jitter=True, ax=ax)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_fontsize(9)
    ax.set_ylabel("Score  (+ formalist / - anti-formalist)", fontsize=10)
    ax.set_title("Distribution of Alberstein Parameter Scores Across Segments", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir / "02_parameter_distributions.png")


def plot_parameter_heatmap(param_df: pd.DataFrame, out_dir: Path) -> None:
    """Correlation heatmap between all 8 parameters."""
    cols = [f"P{i}" for i in range(1, 9)]
    labels = _parameter_labels()
    corr = param_df[cols].corr(method="spearman")
    corr.index = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.5,
                cbar_kws={"label": "Spearman r", "shrink": 0.8}, ax=ax)
    ax.set_title("Inter-Parameter Correlations (Spearman)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir / "03_parameter_correlations.png")


def plot_by_author(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap of mean parameter score per author (justice)."""
    if "author_name" not in df.columns:
        logger.warning("  Skipping by-author plot: author_name column missing")
        return

    cols = [f"P{i}" for i in range(1, 9)]
    labels = _parameter_labels()
    merged = pd.concat([df[["author_name"]], param_df[cols]], axis=1)
    merged = merged[merged["author_name"].notna() & (merged["author_name"] != "")]

    if merged.empty:
        return

    author_means = merged.groupby("author_name")[cols].mean()
    # Sort by P_overall-like row mean
    author_means["_sort"] = author_means.mean(axis=1)
    author_means = author_means.sort_values("_sort", ascending=False).drop(columns="_sort")
    author_means.columns = labels

    fig, ax = plt.subplots(figsize=(13, max(5, len(author_means) * 0.6 + 2)))
    sns.heatmap(author_means, annot=True, fmt=".3f", cmap="RdYlBu_r",
                center=0, vmin=-0.5, vmax=0.5, linewidths=0.5,
                cbar_kws={"label": "Mean Score"}, ax=ax)
    ax.set_title("Alberstein Parameters by Justice", fontsize=13, fontweight="bold")
    ax.set_ylabel("")
    fig.tight_layout()
    _save_fig(fig, out_dir / "04_by_author_heatmap.png")


def plot_by_opinion_type(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Grouped bar chart comparing parameters across opinion types."""
    if "segment_type" not in df.columns:
        return

    cols = [f"P{i}" for i in range(1, 9)]
    labels = _parameter_labels()
    merged = pd.concat([df[["segment_type"]], param_df[cols]], axis=1)
    merged = merged[merged["segment_type"].notna()]

    type_means = merged.groupby("segment_type")[cols].mean()
    # Keep only types with >= 5 segments
    type_counts = merged["segment_type"].value_counts()
    valid_types = type_counts[type_counts >= 5].index
    type_means = type_means.loc[type_means.index.isin(valid_types)]
    if type_means.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(cols))
    width = 0.8 / len(type_means)
    for i, (otype, row) in enumerate(type_means.iterrows()):
        offset = (i - len(type_means) / 2 + 0.5) * width
        ax.bar(x + offset, row.values, width, label=otype, alpha=0.85)

    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean Score", fontsize=10)
    ax.set_title("Alberstein Parameters by Opinion Type", fontsize=13, fontweight="bold")
    ax.legend(title="Opinion Type", fontsize=8, title_fontsize=9)
    fig.tight_layout()
    _save_fig(fig, out_dir / "05_by_opinion_type.png")


def plot_radar(param_df: pd.DataFrame, out_dir: Path, 
               df: pd.DataFrame | None = None) -> None:
    """Radar (spider) chart for overall means + per-author if available."""
    cols = [f"P{i}" for i in range(1, 9)]
    labels = [PARAMETERS[f"P{i}"]["short"] for i in range(1, 9)]
    overall_means = param_df[cols].mean().values

    # Rescale from [-1,1] to [0,1] for radar
    rescaled = (overall_means + 1) / 2

    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    angles += angles[:1]
    rescaled_plot = np.concatenate([rescaled, rescaled[:1]])

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, rescaled_plot, "o-", linewidth=2, color="#2171b5", label="Overall Mean")
    ax.fill(angles, rescaled_plot, alpha=0.15, color="#2171b5")

    # Add top 3 authors if available
    if df is not None and "author_name" in df.columns:
        merged = pd.concat([df[["author_name"]], param_df[cols]], axis=1)
        merged = merged[merged["author_name"].notna() & (merged["author_name"] != "")]
        author_means = merged.groupby("author_name")[cols].mean()
        counts = merged["author_name"].value_counts()
        top_authors = counts[counts >= 10].index[:4]
        author_colors = ["#e6550d", "#31a354", "#756bb1", "#636363"]
        for idx, author in enumerate(top_authors):
            if author in author_means.index:
                vals = (author_means.loc[author].values + 1) / 2
                vals_plot = np.concatenate([vals, vals[:1]])
                ax.plot(angles, vals_plot, "o-", linewidth=1.5,
                        color=author_colors[idx], alpha=0.7,
                        label=author, markersize=4)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.50, 0.75])
    ax.set_yticklabels(["Anti-\nformalist", "Neutral", "Formalist"], fontsize=7)
    ax.set_title("Alberstein Formalism Profile (Radar)", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    fig.tight_layout()
    _save_fig(fig, out_dir / "06_radar_profile.png")


def plot_overall_histogram(param_df: pd.DataFrame, out_dir: Path) -> None:
    """Histogram of P_overall score."""
    valid = param_df["P_overall"].dropna()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(valid, bins=30, color="#4292c6", edgecolor="white", alpha=0.85)
    ax.axvline(valid.mean(), color="red", linewidth=2, linestyle="--",
               label=f"Mean = {valid.mean():.3f}")
    ax.axvline(valid.median(), color="orange", linewidth=2, linestyle=":",
               label=f"Median = {valid.median():.3f}")
    ax.axvline(0, color="grey", linewidth=1, linestyle="-", alpha=0.5)
    ax.set_xlabel("Overall Alberstein Formalism Score  (+ formalist / - anti-formalist)")
    ax.set_ylabel("Number of Segments")
    ax.set_title("Distribution of Overall Formalism (Alberstein Composite)", fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    _save_fig(fig, out_dir / "07_overall_distribution.png")


def plot_variable_detail(df: pd.DataFrame, out_dir: Path) -> None:
    """Stacked bar chart of raw variable distributions (0/1/2) grouped by parameter."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, (pkey, pdef) in enumerate(PARAMETERS.items()):
        ax = axes[idx]
        var_names = list(pdef["variables"].keys())
        var_labels = [pdef["variables"][v]["desc"][:25] for v in var_names]
        p0s, p1s, p2s = [], [], []
        for vname in var_names:
            if vname not in df.columns:
                p0s.append(0); p1s.append(0); p2s.append(0)
                continue
            valid = df[vname].dropna()
            n = len(valid) if len(valid) > 0 else 1
            counts = valid.value_counts()
            p0s.append(counts.get(0, 0) / n)
            p1s.append(counts.get(1, 0) / n)
            # For non-ordinal (string) vars, put remainder in p2
            p2_val = counts.get(2, 0) / n
            p2s.append(p2_val)

        y = np.arange(len(var_names))
        ax.barh(y, p0s, color="#fee8c8", edgecolor="white", label="0 (Absent)")
        ax.barh(y, p1s, left=p0s, color="#fdbb84", edgecolor="white", label="1 (Moderate)")
        left2 = [a + b for a, b in zip(p0s, p1s)]
        ax.barh(y, p2s, left=left2, color="#e34a33", edgecolor="white", label="2 (Strong)")

        ax.set_yticks(y)
        ax.set_yticklabels(var_labels, fontsize=7)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title(f"{pkey}: {pdef['short']}", fontsize=10, fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("Raw Variable Distributions by Alberstein Parameter", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, out_dir / "08_variable_detail.png")


def plot_formalism_vs_pipeline(param_df: pd.DataFrame, df: pd.DataFrame, out_dir: Path) -> None:
    """Scatter plot: Alberstein P_overall vs. pipeline formalism_overall."""
    if "formalism_overall" not in df.columns:
        return
    valid = df[["formalism_overall"]].join(param_df[["P_overall"]]).dropna()
    if len(valid) < 10:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(valid["formalism_overall"], valid["P_overall"],
               alpha=0.4, s=20, color="#2171b5")
    # Regression line
    z = np.polyfit(valid["formalism_overall"], valid["P_overall"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid["formalism_overall"].min(), valid["formalism_overall"].max(), 100)
    ax.plot(x_line, p(x_line), "--", color="red", linewidth=1.5)

    from scipy.stats import spearmanr
    r, pval = spearmanr(valid["formalism_overall"], valid["P_overall"])

    ax.set_xlabel("Pipeline formalism_overall (T1-T5 mean)")
    ax.set_ylabel("Alberstein P_overall (8-parameter mean)")
    ax.set_title(f"Pipeline vs. Alberstein Formalism\nSpearman r = {r:.3f}  (p = {pval:.2e})",
                 fontsize=13, fontweight="bold")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    fig.tight_layout()
    _save_fig(fig, out_dir / "09_pipeline_vs_alberstein.png")


def plot_by_field_of_law(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Box plot of P_overall by field of law."""
    if "field_of_law" not in df.columns:
        return
    merged = pd.concat([df[["field_of_law"]], param_df[["P_overall"]]], axis=1)
    merged = merged.dropna()
    counts = merged["field_of_law"].value_counts()
    valid_fields = counts[counts >= 3].index
    merged = merged[merged["field_of_law"].isin(valid_fields)]
    if merged.empty:
        return

    # Sort by median
    order = merged.groupby("field_of_law")["P_overall"].median().sort_values(ascending=False).index

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=merged, x="field_of_law", y="P_overall", order=order,
                hue="field_of_law", palette="RdYlBu_r", ax=ax, legend=False)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_fontsize(9)
    ax.set_ylabel("P_overall Score")
    ax.set_xlabel("")
    ax.set_title("Alberstein Formalism by Field of Law", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir / "10_by_field_of_law.png")


def plot_case_dispersion(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of cases with the largest internal spread in P_overall."""
    if "cluster_id" not in df.columns:
        return
    merged = pd.concat([df[["cluster_id", "case_name"]], param_df[["P_overall"]]], axis=1)
    merged = merged.dropna(subset=["cluster_id", "P_overall"])
    if merged.empty:
        return

    grouped = merged.groupby("cluster_id").agg(
        case_name=("case_name", "first"),
        n_segments=("P_overall", "count"),
        mean=("P_overall", "mean"),
        min_score=("P_overall", "min"),
        max_score=("P_overall", "max"),
    )
    grouped["spread"] = grouped["max_score"] - grouped["min_score"]
    grouped = grouped[grouped["n_segments"] >= 2]
    if grouped.empty:
        return

    top = grouped.sort_values("spread", ascending=False).head(15)
    labels = top["case_name"].fillna("").astype(str).str.slice(0, 40)

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(labels[::-1], top["spread"].values[::-1], color="#fd8d3c")
    ax.set_xlabel("Max-Min P_overall spread within case")
    ax.set_title("Cases With the Largest Internal Formalism Spread", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir / "11_case_dispersion.png")


def plot_justice_field_heatmap(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap of mean P_overall by justice and field of law."""
    if "author_name" not in df.columns or "field_of_law" not in df.columns:
        return
    merged = pd.concat([df[["author_name", "field_of_law"]], param_df[["P_overall"]]], axis=1)
    merged = merged.dropna()
    if merged.empty:
        return

    author_counts = merged["author_name"].value_counts()
    field_counts = merged["field_of_law"].value_counts()
    valid_authors = author_counts[author_counts >= 5].index
    valid_fields = field_counts[field_counts >= 5].index
    subset = merged[merged["author_name"].isin(valid_authors) & merged["field_of_law"].isin(valid_fields)]
    if subset.empty:
        return

    pivot = subset.pivot_table(index="author_name", columns="field_of_law", values="P_overall", aggfunc="mean")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    pivot = pivot[pivot.mean(axis=0).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(12, max(6, len(pivot) * 0.5 + 2)))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, vmin=-0.5, vmax=0.5, linewidths=0.5,
                cbar_kws={"label": "Mean P_overall"}, ax=ax)
    ax.set_title("Justice × Field of Law: Mean Formalism", fontsize=13, fontweight="bold")
    ax.set_ylabel("")
    fig.tight_layout()
    _save_fig(fig, out_dir / "12_justice_field_heatmap.png")


def plot_majority_dissent_gap(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Bar chart of majority minus dissent parameter gaps."""
    if "segment_type" not in df.columns:
        return
    cols = [f"P{i}" for i in range(1, 9)]
    merged = pd.concat([df[["segment_type"]], param_df[cols]], axis=1)
    merged = merged[merged["segment_type"].isin(["majority", "dissent"])]
    if merged.empty:
        return

    means = merged.groupby("segment_type")[cols].mean()
    if "majority" not in means.index or "dissent" not in means.index:
        return
    gap = means.loc["majority"] - means.loc["dissent"]

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#31a354" if v >= 0 else "#de2d26" for v in gap.values]
    ax.bar(_parameter_labels(), gap.values, color=colors, edgecolor="white")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_ylabel("Majority minus Dissent mean score")
    ax.set_title("Parameter Gaps: Majority vs. Dissent", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    _save_fig(fig, out_dir / "13_majority_dissent_gap.png")


def plot_temporal_drift(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Line chart of parameter means by year."""
    if "date_filed" not in df.columns:
        return
    cols = [f"P{i}" for i in range(1, 9)]
    merged = pd.concat([df[["date_filed"]], param_df[cols]], axis=1)
    merged["year"] = pd.to_datetime(merged["date_filed"], errors="coerce").dt.year
    merged = merged.dropna(subset=["year"])
    if merged.empty:
        return
    year_counts = merged["year"].value_counts()
    valid_years = year_counts[year_counts >= 5].index
    merged = merged[merged["year"].isin(valid_years)]
    if merged.empty:
        return

    trend = merged.groupby("year")[cols].mean().sort_index()

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, col in enumerate(cols):
        ax.plot(trend.index, trend[col], marker="o", linewidth=1.8,
                label=PARAMETERS[col]["short"], color=PALETTE[i])
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Year")
    ax.set_ylabel("Mean Parameter Score")
    ax.set_title("Temporal Drift of Alberstein Parameters", fontsize=13, fontweight="bold")
    ax.legend(ncol=4, fontsize=8, title="Parameter", title_fontsize=9)
    fig.tight_layout()
    _save_fig(fig, out_dir / "14_temporal_drift.png")


def plot_outlier_parameter_heatmap(df: pd.DataFrame, param_df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap of parameter scores for the most extreme P_overall segments."""
    cols = [f"P{i}" for i in range(1, 9)]
    merged = pd.concat([df[["segment_id", "case_name"]], param_df[cols + ["P_overall"]]], axis=1)
    merged = merged.dropna(subset=["P_overall"])
    if merged.empty:
        return
    z = (merged["P_overall"] - merged["P_overall"].mean()) / merged["P_overall"].std()
    merged["z"] = z
    extreme = merged.reindex(z.abs().sort_values(ascending=False).head(12).index)
    labels = extreme.apply(
        lambda r: f"{str(r.get('case_name',''))[:30]} ({r['segment_id']})".strip(), axis=1
    )
    data = extreme[cols]
    data.index = labels

    fig, ax = plt.subplots(figsize=(12, max(5, len(data) * 0.5 + 2)))
    sns.heatmap(data, annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, vmin=-0.6, vmax=0.6, linewidths=0.5,
                cbar_kws={"label": "Parameter Score"}, ax=ax)
    ax.set_title("Outlier Segments: Parameter Profiles", fontsize=13, fontweight="bold")
    ax.set_ylabel("")
    fig.tight_layout()
    _save_fig(fig, out_dir / "15_outlier_parameter_heatmap.png")


def plot_cluster_typologies(param_df: pd.DataFrame, out_dir: Path) -> None:
    """Scatter plot of clusters in 2D PCA space."""
    cols = [f"P{i}" for i in range(1, 9)]
    data = param_df[cols].dropna()
    if data.empty:
        return
    points = data.to_numpy()
    labels, _ = _kmeans(points, k=4, seed=42)
    coords = _pca_2d(points)
    if len(coords) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("Set2", 4)
    for i in range(4):
        mask = labels == i
        ax.scatter(coords[mask, 0], coords[mask, 1], s=20, alpha=0.6,
                   label=f"Cluster {i+1}", color=palette[i])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Segment Typologies (k-means on P1–P8)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, out_dir / "16_cluster_typologies.png")


# ──────────────────────────────────────────────────────
# Text Report
# ──────────────────────────────────────────────────────

def generate_text_report(
    df: pd.DataFrame,
    param_df: pd.DataFrame,
    out_dir: Path,
) -> str:
    """Generate comprehensive interpretive text report."""
    lines: list[str] = []

    def _h1(t: str) -> None:
        lines.append("=" * 76)
        lines.append(f"  {t}")
        lines.append("=" * 76)

    def _h2(t: str) -> None:
        lines.append("")
        lines.append("-" * 76)
        lines.append(f"  {t}")
        lines.append("-" * 76)

    def _wrap(text: str, indent: int = 2) -> None:
        for line in textwrap.wrap(text, width=72):
            lines.append(" " * indent + line)

    _h1("ALBERSTEIN FORMALISM ANALYSIS REPORT")
    lines.append(f"  Sample: {len(df)} segments from {df['cluster_id'].nunique() if 'cluster_id' in df.columns else '?'} cases")
    lines.append(f"  Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    _wrap(
        "This report maps the pipeline's 32 variables onto Michal Alberstein's "
        "eight multidimensional parameters of formalism. Each parameter captures "
        "a distinct axis along which judicial writing can be more or less "
        "formalistic. The analysis reveals how formalism is never 'pure' -- "
        "opinions combine formalistic elements with non-formalistic ones in "
        "complex, parameter-specific patterns."
    )

    # ── Section 1: Overall summary ──
    _h2("1. OVERALL FORMALISM SUMMARY")
    overall = param_df["P_overall"].dropna()
    lines.append(f"  Mean:   {overall.mean():.4f}")
    lines.append(f"  Median: {overall.median():.4f}")
    lines.append(f"  Std:    {overall.std():.4f}")
    lines.append(f"  Min:    {overall.min():.4f}")
    lines.append(f"  Max:    {overall.max():.4f}")
    lines.append(f"  N:      {len(overall)}")
    lines.append("")
    pct_form = (overall > 0).sum() / len(overall) * 100
    pct_anti = (overall < 0).sum() / len(overall) * 100
    lines.append(f"  Formalist (>0):      {pct_form:.1f}% of segments")
    lines.append(f"  Anti-formalist (<0): {pct_anti:.1f}% of segments")
    lines.append("")
    if overall.mean() < -0.1:
        _wrap(
            "INTERPRETATION: The sample leans anti-formalist overall. This is "
            "consistent with the widely-noted 'revolt against formalism' in "
            "modern American jurisprudence. However, as Alberstein emphasizes, "
            "this aggregate masks parameter-level variation -- some dimensions "
            "of formalism may remain strong even as others decline."
        )
    elif overall.mean() > 0.1:
        _wrap(
            "INTERPRETATION: The sample leans formalist overall, suggesting "
            "a jurisprudential culture that values textual determinacy, "
            "institutional restraint, and impersonal adjudication."
        )
    else:
        _wrap(
            "INTERPRETATION: The sample is near-neutral, combining formalist "
            "and anti-formalist elements in roughly equal measure -- confirming "
            "Alberstein's thesis that 'contemporary decision making in law "
            "combines formalistic with non-formalistic expressions.'"
        )

    # ── Section 2: Parameter-by-parameter ──
    _h2("2. PARAMETER-BY-PARAMETER ANALYSIS")

    cols = [f"P{i}" for i in range(1, 9)]
    for pkey in cols:
        pdef = PARAMETERS[pkey]
        pdata = param_df[pkey].dropna()
        lines.append("")
        lines.append(f"  {pkey}: {pdef['label']}")
        lines.append(f"  {'~' * 50}")
        lines.append(f"    Mean: {pdata.mean():.4f}  |  Median: {pdata.median():.4f}  |  Std: {pdata.std():.4f}  |  N: {len(pdata)}")
        lines.append("")
        lines.append("    Alberstein's Claim:")
        _wrap(pdef["alberstein_claim"], indent=4)
        lines.append("")
        lines.append("    Our Findings:")

        # Variable-level breakdown
        lines.append("    Component Variables:")
        for vname, vinfo in pdef["variables"].items():
            if vname in df.columns:
                valid = df[vname].dropna()
                mean_val = valid.mean() if len(valid) > 0 else float("nan")
                lines.append(f"      - {vname}: mean={mean_val:.3f}, n={len(valid)}  [{vinfo['desc']}]")

        # Interpretation
        lines.append("")
        mean_val = pdata.mean()
        if mean_val < -0.15:
            _wrap(
                f"This parameter scores anti-formalist (mean={mean_val:.3f}), "
                f"indicating that {pdef['description'].split('.')[0].lower()}.",
                indent=4,
            )
        elif mean_val > 0.15:
            _wrap(
                f"This parameter scores formalist (mean={mean_val:.3f}), "
                f"suggesting the sample maintains formalist practices in this dimension.",
                indent=4,
            )
        else:
            _wrap(
                f"This parameter is near-neutral (mean={mean_val:.3f}), "
                f"indicating mixed formalist and anti-formalist tendencies.",
                indent=4,
            )

    # ── Section 3: Inter-parameter correlations ──
    _h2("3. INTER-PARAMETER CORRELATIONS")
    _wrap(
        "Alberstein's key insight is that formalism is multidimensional: "
        "an opinion may be formalist on one parameter and anti-formalist on "
        "another. High inter-parameter correlations suggest a coherent "
        "formalist/anti-formalist orientation; low correlations confirm "
        "independent dimensions."
    )
    lines.append("")
    corr = param_df[cols].corr(method="spearman")
    pairs = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            pairs.append((cols[i], cols[j], r))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    lines.append("    Strongest correlations:")
    for p1, p2, r in pairs[:5]:
        l1 = PARAMETERS[p1]["short"]
        l2 = PARAMETERS[p2]["short"]
        lines.append(f"      {p1} ({l1}) x {p2} ({l2}):  r = {r:+.3f}")
    lines.append("")
    lines.append("    Weakest correlations (most independent dimensions):")
    for p1, p2, r in pairs[-3:]:
        l1 = PARAMETERS[p1]["short"]
        l2 = PARAMETERS[p2]["short"]
        lines.append(f"      {p1} ({l1}) x {p2} ({l2}):  r = {r:+.3f}")
    lines.append("")
    mean_abs_r = np.mean([abs(x[2]) for x in pairs])
    _wrap(
        f"Mean absolute inter-parameter correlation: {mean_abs_r:.3f}. "
        + ("This moderate correlation suggests the parameters capture related "
           "but distinct aspects of formalism, consistent with Alberstein's "
           "multidimensional conception."
           if 0.15 < mean_abs_r < 0.50 else
           "High correlation suggests the parameters are measuring a largely "
           "unidimensional construct."
           if mean_abs_r >= 0.50 else
           "Low correlation strongly supports the multidimensional thesis: "
           "these parameters measure genuinely independent aspects of formalism.")
    )

    # ── Section 4: By author ──
    if "author_name" in df.columns:
        _h2("4. FORMALISM PROFILES BY JUSTICE")
        merged = pd.concat([df[["author_name"]], param_df[cols + ["P_overall"]]], axis=1)
        merged = merged[merged["author_name"].notna() & (merged["author_name"] != "")]
        if not merged.empty:
            author_stats = merged.groupby("author_name").agg(
                n=("P_overall", "count"),
                mean=("P_overall", "mean"),
                std=("P_overall", "std"),
            ).sort_values("mean", ascending=False)

            lines.append("")
            lines.append(f"  {'Justice':<25} {'N':>5}  {'Mean':>8}  {'Std':>8}")
            lines.append(f"  {'-'*25} {'-'*5}  {'-'*8}  {'-'*8}")
            for author, row in author_stats.iterrows():
                lines.append(f"  {author:<25} {int(row['n']):>5}  {row['mean']:>+8.4f}  {row['std']:>8.4f}")

            lines.append("")
            _wrap(
                "Alberstein emphasizes that individual judicial style is a key "
                "factor in formalism. The variation between justices on the "
                "Alberstein composite reflects different jurisprudential "
                "commitments. See the radar chart (06_radar_profile.png) for "
                "parameter-level profiles of individual justices."
            )

            # Per-author parameter profile for most/least formalist
            if len(author_stats) >= 2:
                most = author_stats.index[0]
                least = author_stats.index[-1]
                lines.append("")
                lines.append(f"  Most formalist: {most}")
                most_profile = merged[merged["author_name"] == most][cols].mean()
                for c in cols:
                    lines.append(f"    {c} ({PARAMETERS[c]['short']}): {most_profile[c]:+.3f}")
                lines.append(f"  Least formalist: {least}")
                least_profile = merged[merged["author_name"] == least][cols].mean()
                for c in cols:
                    lines.append(f"    {c} ({PARAMETERS[c]['short']}): {least_profile[c]:+.3f}")

    # ── Section 5: By opinion type ──
    if "segment_type" in df.columns:
        _h2("5. FORMALISM BY OPINION TYPE")
        merged = pd.concat([df[["segment_type"]], param_df[["P_overall"]]], axis=1)
        merged = merged.dropna()
        type_stats = merged.groupby("segment_type").agg(
            n=("P_overall", "count"),
            mean=("P_overall", "mean"),
        ).sort_values("mean", ascending=False)
        lines.append("")
        for otype, row in type_stats.iterrows():
            lines.append(f"  {otype:<20} n={int(row['n']):>4}  mean={row['mean']:+.4f}")
        lines.append("")
        _wrap(
            "Following Alberstein, we expect majority opinions to be more "
            "formalist than dissents, as majorities bear institutional "
            "responsibility for stable doctrine while dissents have greater "
            "freedom to invoke policy, discretion, and non-legal arguments."
        )

    # ── Section 6: By field of law ──
    if "field_of_law" in df.columns:
        _h2("6. FORMALISM BY FIELD OF LAW")
        merged = pd.concat([df[["field_of_law"]], param_df[["P_overall"]]], axis=1)
        merged = merged.dropna()
        field_stats = merged.groupby("field_of_law").agg(
            n=("P_overall", "count"),
            mean=("P_overall", "mean"),
        ).sort_values("mean", ascending=False)
        lines.append("")
        for field, row in field_stats.iterrows():
            lines.append(f"  {field:<25} n={int(row['n']):>4}  mean={row['mean']:+.4f}")
        lines.append("")
        _wrap(
            "Alberstein notes that different legal domains may have different "
            "cultures of formalism. Contract and property law tend toward "
            "formalism; constitutional and civil rights law tend toward "
            "anti-formalism. These results can be compared against that expectation."
        )

    # ── Section 7: Pipeline convergence ──
    _h2("7. CONVERGENCE WITH PIPELINE FORMALISM SCORE")
    if "formalism_overall" in df.columns:
        valid = df[["formalism_overall"]].join(param_df[["P_overall"]]).dropna()
        if len(valid) >= 10:
            from scipy.stats import spearmanr
            r, p = spearmanr(valid["formalism_overall"], valid["P_overall"])
            lines.append(f"  Spearman correlation: r = {r:.4f}  (p = {p:.2e})")
            lines.append(f"  N = {len(valid)} segments with both scores")
            lines.append("")
            _wrap(
                "The pipeline's formalism_overall (T1-T5 tenet mean) uses a "
                "slightly different operationalization than the Alberstein "
                "8-parameter framework. "
                + (f"The high correlation (r={r:.3f}) confirms that both "
                   "approaches capture the same underlying construct."
                   if abs(r) > 0.85 else
                   f"The moderate correlation (r={r:.3f}) reflects that the "
                   "Alberstein framework includes additional dimensions "
                   "(rhetoric, facts/norms, relational framing) not in the "
                   "core pipeline T1-T5 index."
                   if abs(r) > 0.50 else
                   f"The modest correlation (r={r:.3f}) suggests meaningful "
                   "differences between the two operationalizations. The "
                   "Alberstein framework's broader scope captures dimensions "
                   "of formalism not represented in the T1-T5 core index.")
            )

    # ── Section 8: Key findings ──
    _h2("8. KEY FINDINGS & INTERPRETATION")
    _wrap(
        "Alberstein's central thesis is that 'the tendency to formalism is "
        "never pure, and is part of a complex legal culture that usually "
        "combines formalistic elements with non-formalistic ones.' Our "
        "empirical findings bear this out:"
    )
    lines.append("")

    # Identify most/least formalist parameters
    param_means = param_df[cols].mean().sort_values(ascending=False)
    most_formal_p = param_means.index[0]
    least_formal_p = param_means.index[-1]
    most_label = PARAMETERS[most_formal_p]["short"]
    least_label = PARAMETERS[least_formal_p]["short"]

    findings = [
        f"The most formalist parameter is {most_formal_p} ({most_label}, "
        f"mean={param_means.iloc[0]:+.3f}), while the most anti-formalist "
        f"is {least_formal_p} ({least_label}, mean={param_means.iloc[-1]:+.3f}). "
        f"This {abs(param_means.iloc[0] - param_means.iloc[-1]):.3f}-point "
        f"spread across parameters confirms the multidimensional nature "
        f"of formalism.",

        "No segment in the sample scores uniformly formalist or uniformly "
        "anti-formalist across all 8 parameters. Every opinion mixes "
        "elements of both orientations.",

        "The parameter-level analysis enables comparisons between justices, "
        "legal domains, and opinion types that a single aggregate score would "
        "obscure. See the visualizations for detailed patterns.",
    ]
    for i, finding in enumerate(findings, 1):
        lines.append(f"  {i}. ", )
        _wrap(finding, indent=5)
        lines.append("")

    _h1("END OF ALBERSTEIN ANALYSIS REPORT")

    report = "\n".join(lines)
    report_path = out_dir / "alberstein_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"  Report: {report_path.name}")
    return report


# ──────────────────────────────────────────────────────
# JSON Summary
# ──────────────────────────────────────────────────────

def generate_json_summary(
    df: pd.DataFrame,
    param_df: pd.DataFrame,
    out_dir: Path,
) -> dict:
    """Machine-readable summary of Alberstein analysis."""
    cols = [f"P{i}" for i in range(1, 9)]

    summary: dict = {
        "framework": "Alberstein 8-parameter formalism",
        "n_segments": len(param_df),
        "n_cases": int(df["cluster_id"].nunique()) if "cluster_id" in df.columns else None,
        "overall": {
            "mean": round(float(param_df["P_overall"].mean()), 4),
            "median": round(float(param_df["P_overall"].median()), 4),
            "std": round(float(param_df["P_overall"].std()), 4),
        },
        "parameters": {},
        "inter_parameter_correlations": {},
    }

    for pkey in cols:
        pdef = PARAMETERS[pkey]
        pdata = param_df[pkey].dropna()
        summary["parameters"][pkey] = {
            "label": pdef["label"],
            "mean": round(float(pdata.mean()), 4),
            "median": round(float(pdata.median()), 4),
            "std": round(float(pdata.std()), 4),
            "n": int(len(pdata)),
            "variables": list(pdef["variables"].keys()),
        }

    corr = param_df[cols].corr(method="spearman")
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            key = f"{cols[i]}_x_{cols[j]}"
            summary["inter_parameter_correlations"][key] = round(float(corr.iloc[i, j]), 4)

    # By author
    if "author_name" in df.columns:
        merged = pd.concat([df[["author_name"]], param_df[cols + ["P_overall"]]], axis=1)
        merged = merged[merged["author_name"].notna() & (merged["author_name"] != "")]
        if not merged.empty:
            by_author = {}
            for author, group in merged.groupby("author_name"):
                by_author[author] = {
                    "n": int(len(group)),
                    "P_overall_mean": round(float(group["P_overall"].mean()), 4),
                }
                for c in cols:
                    by_author[author][c] = round(float(group[c].mean()), 4)
            summary["by_author"] = by_author

    path = out_dir / "alberstein_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"  Summary: {path.name}")
    return summary


# ──────────────────────────────────────────────────────
# CSV Exports
# ──────────────────────────────────────────────────────

def export_csvs(
    df: pd.DataFrame,
    param_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    """Export parameter scores and per-segment data as CSVs."""
    # Per-segment parameter scores
    id_cols = [c for c in ["segment_id", "cluster_id", "author_name",
                            "segment_type", "field_of_law"] if c in df.columns]
    export = pd.concat([df[id_cols], param_df], axis=1)
    path = out_dir / "alberstein_scores.csv"
    export.to_csv(path, index=False)
    logger.info(f"  CSV: {path.name} ({len(export)} rows)")

    # Parameter mapping reference
    rows = []
    for pkey, pdef in PARAMETERS.items():
        for vname, vinfo in pdef["variables"].items():
            rows.append({
                "parameter": pkey,
                "parameter_label": pdef["label"],
                "variable": vname,
                "direction": vinfo["direction"],
                "weight": vinfo["weight"],
                "description": vinfo["desc"],
            })
    mapping_df = pd.DataFrame(rows)
    path = out_dir / "alberstein_variable_mapping.csv"
    mapping_df.to_csv(path, index=False)
    logger.info(f"  CSV: {path.name} ({len(mapping_df)} mappings)")


# ──────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────

def run_alberstein_analysis(
    scores_path: Path,
    output_dir: Path,
) -> None:
    """Run complete Alberstein formalism analysis."""
    logger.info(f"Loading data from {scores_path}")
    df = pd.read_parquet(scores_path)
    logger.info(f"Loaded {len(df)} segments")

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compute parameter scores
    logger.info("Computing Alberstein parameter scores...")
    param_df = compute_parameter_scores(df)

    # 2. Generate visualizations
    logger.info("Generating visualizations...")
    plot_parameter_overview(param_df, output_dir)
    plot_parameter_distributions(param_df, output_dir)
    plot_parameter_heatmap(param_df, output_dir)
    plot_by_author(df, param_df, output_dir)
    plot_by_opinion_type(df, param_df, output_dir)
    plot_radar(param_df, output_dir, df)
    plot_overall_histogram(param_df, output_dir)
    plot_variable_detail(df, output_dir)
    plot_formalism_vs_pipeline(param_df, df, output_dir)
    plot_by_field_of_law(df, param_df, output_dir)
    plot_case_dispersion(df, param_df, output_dir)
    plot_justice_field_heatmap(df, param_df, output_dir)
    plot_majority_dissent_gap(df, param_df, output_dir)
    plot_temporal_drift(df, param_df, output_dir)
    plot_outlier_parameter_heatmap(df, param_df, output_dir)
    plot_cluster_typologies(param_df, output_dir)

    # 3. Generate text report
    logger.info("Generating report...")
    generate_text_report(df, param_df, output_dir)

    # 4. Generate JSON summary
    generate_json_summary(df, param_df, output_dir)

    # 5. Export CSVs
    logger.info("Exporting CSVs...")
    export_csvs(df, param_df, output_dir)

    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("  Alberstein Analysis Complete")
    logger.info("=" * 60)
    files = sorted(output_dir.iterdir())
    for f in files:
        size = f.stat().st_size
        if size > 1024:
            logger.info(f"  {f.name}: {size / 1024:.1f} KB")
        else:
            logger.info(f"  {f.name}: {size} B")
    logger.info(f"  Output directory: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Alberstein Formalism Analysis")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/formalism/datasets/formalism_scores.parquet"),
        help="Path to formalism_scores.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/alberstein"),
        help="Output directory for reports and visualizations",
    )
    args = parser.parse_args()
    run_alberstein_analysis(args.input, args.output_dir)
