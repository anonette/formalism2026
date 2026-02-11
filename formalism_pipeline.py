"""
Formalism Extraction Pipeline — Main Orchestrator

Usage:
    python formalism_pipeline.py                  # Full run
    python formalism_pipeline.py --dry-run        # Mechanical only, no LLM calls
    python formalism_pipeline.py --limit 5        # Process first N opinions
    python formalism_pipeline.py --skip-enrichment  # Skip cluster API fetch
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from dotenv import load_dotenv

from cluster_enrichment import enrich_clusters, extract_cluster_id_from_url
from text_cleaning import process_opinion_text, extract_intro_text, is_intro_full_text
from segmentation import segment_opinion, segmentation_to_dict, OpinionSegment
from mechanical_extraction import (
    load_first_person_patterns,
    load_principles_dictionary,
    extract_mechanical_features,
    clean_opinion_type,
)
from llm_classification import FormalismClassifier
from validation_reporting import write_reports, FROZEN_VARS
from schema_utils import (
    load_label_schema as load_label_schema_file,
    get_block_schemas,
    get_validation_rules,
)
from quality_log import generate_quality_log_from_segments
from aggregation import aggregate_formalism_scores, compute_summary_statistics

# ──────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────

BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "data" / "formalism" / "config"


def load_config() -> dict:
    """Load pipeline_config.yaml."""
    path = CONFIG_DIR / "pipeline_config.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_prompts() -> dict:
    """Load prompts.yaml."""
    path = CONFIG_DIR / "prompts.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_label_schema() -> dict:
    """Load label_schema.yaml."""
    return load_label_schema_file(CONFIG_DIR / "label_schema.yaml")


def get_git_commit_hash() -> str | None:
    """Get current git commit hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()[:12]
    except Exception:
        pass
    return None


def is_segment_already_processed(segment_id: str, llm_raw_dir: Path, double_run: bool) -> bool:
    """
    Check if a segment has already been fully processed.
    
    Returns True if all expected LLM raw files exist (4 blocks × 1 or 2 runs).
    """
    blocks = ["intro_block", "policy_block", "discretion_block", "institutional_block"]
    runs = [1, 2] if double_run else [1]
    
    for block in blocks:
        for run_idx in runs:
            fname = f"{segment_id}_{block}_run{run_idx}.json"
            if not (llm_raw_dir / fname).exists():
                return False
    return True


def load_cached_segment_results(segment_id: str, llm_raw_dir: Path, double_run: bool) -> dict:
    """
    Load cached LLM results for an already-processed segment.
    
    Returns dict with merged variables and stability info.
    """
    blocks = [
        "intro_block", "policy_block", "discretion_block", "institutional_block",
        "rhetoric_block", "facts_norms_block", "relational_block", "metadata_block",
    ]
    results = {}
    block_meta = {}
    
    for block in blocks:
        # Load run1 results
        fname1 = f"{segment_id}_{block}_run1.json"
        with open(llm_raw_dir / fname1, encoding="utf-8") as f:
            run1_data = json.load(f)
            run1_parsed = run1_data.get("parsed", {})
        
        if double_run:
            fname2 = f"{segment_id}_{block}_run2.json"
            with open(llm_raw_dir / fname2, encoding="utf-8") as f:
                run2_data = json.load(f)
                run2_parsed = run2_data.get("parsed", {})
            
            # Check stability - values match
            stable = run1_parsed == run2_parsed
            merged = {k: run1_parsed.get(k) if run1_parsed.get(k) == run2_parsed.get(k) else None 
                      for k in set(run1_parsed.keys()) | set(run2_parsed.keys())}
            # Record mismatches for quality log (matches classify_block format)
            mismatches = []
            if not stable:
                for k in set(run1_parsed.keys()) | set(run2_parsed.keys()):
                    if run1_parsed.get(k) != run2_parsed.get(k):
                        mismatches.append({"key": k, "run1": run1_parsed.get(k), "run2": run2_parsed.get(k)})
        else:
            stable = True
            merged = run1_parsed
            mismatches = []
        
        block_meta[block] = {"stable": stable, "mismatches": mismatches}
        results.update(merged)
    
    all_stable = all(m.get("stable", False) for m in block_meta.values())
    results["_block_meta"] = block_meta
    results["_all_stable"] = all_stable
    
    return results


def setup_logging(output_dir: Path) -> None:
    """Configure logging to file + console."""
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"pipeline_{time.strftime('%Y%m%d_%H%M%S')}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


# ──────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────

def load_raw_opinions(raw_dir: Path) -> list[dict]:
    """Load all raw opinion JSON files."""
    opinions = []
    for f in sorted(raw_dir.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        opinions.append(data)
    return opinions


# ──────────────────────────────────────────────────────
# Pipeline Steps
# ──────────────────────────────────────────────────────

def step_enrich_clusters(
    opinions: list[dict], config: dict
) -> dict[int, dict]:
    """Step 1: Fetch cluster metadata."""
    logger = logging.getLogger("pipeline.enrichment")
    cache_dir = BASE_DIR / config["clusters_cache_dir"]

    # Get CL token from env
    cl_token = os.getenv("CL_TOKEN") or os.getenv("COURTLISTENER_TOKEN")

    logger.info("Starting cluster enrichment...")
    clusters = enrich_clusters(opinions, cache_dir, cl_token)
    logger.info(f"Cluster enrichment complete: {len(clusters)} clusters")
    return clusters


def step_process_texts(
    opinions: list[dict],
) -> list[dict]:
    """Step 2: Clean text and extract intro for each opinion."""
    logger = logging.getLogger("pipeline.text")
    results = []
    for op in opinions:
        text_data = process_opinion_text(op)
        text_data["opinion_id"] = op["id"]
        text_data["cluster_id"] = extract_cluster_id_from_url(op.get("cluster", ""))
        text_data["raw_type"] = op.get("type", "")
        text_data["opinion_type_clean"] = clean_opinion_type(op.get("type", ""))
        text_data["author_url"] = op.get("author", "")
        text_data["per_curiam"] = op.get("per_curiam", False)

        # Extract author_id from URL
        author_url = op.get("author", "")
        if author_url:
            import re
            m = re.search(r"/people/(\d+)/", author_url)
            text_data["author_id"] = int(m.group(1)) if m else None
        else:
            text_data["author_id"] = None

        results.append(text_data)

    logger.info(f"Processed text for {len(results)} opinions")
    return results


def step_segment(
    text_results: list[dict], config: dict
) -> list[dict]:
    """Step 3: Segment combined opinions into authored sections."""
    logger = logging.getLogger("pipeline.segmentation")
    min_words = config.get("min_segment_words", 300)

    all_segments = []
    seg_log = []

    for tr in text_results:
        seg_result = segment_opinion(
            opinion_id=tr["opinion_id"],
            cluster_id=tr["cluster_id"],
            cleaned_text=tr["cleaned_text"],
            author_id=tr.get("author_id"),
            min_segment_words=min_words,
        )
        seg_log.append(segmentation_to_dict(seg_result))

        # Warn if segmentation returns no segments
        if not seg_result.segments:
            logger.warning(
                f"Segmentation returned 0 segments for opinion {tr['opinion_id']}. "
                f"Text length: {len(tr['cleaned_text'])} chars"
            )

        for seg in seg_result.segments:
            # Build intro_text for each segment
            intro = extract_intro_text(seg.segment_text)
            
            # Determine flags
            # majority_assumed_flag: True when we assume it's majority without explicit header
            majority_assumed = (
                seg.segment_type == "unsegmented" or 
                (seg.segment_type == "unknown" and len(seg_result.segments) == 1)
            )
            
            # intro_is_full_text: True when intro contains the entire segment text
            intro_full = is_intro_full_text(intro, seg.segment_text)
            
            all_segments.append({
                "segment_id": seg.segment_id,
                "opinion_id": seg.opinion_id,
                "cluster_id": seg.cluster_id,
                "author_name": seg.author_name,
                "author_id": seg.author_id,
                "segment_type": seg.segment_type,
                "word_count": seg.word_count,
                "confidence": seg.confidence,
                "is_per_curiam": seg.is_per_curiam,
                "header_text": seg.header_text,
                "cleaned_text": seg.segment_text,
                "intro_text": intro,
                "intro_is_full_text": intro_full,
                "majority_assumed_flag": majority_assumed,
                "source_field_used": tr["source_field_used"],
                "text_hash": tr["text_hash"],
                "opinion_type_clean": tr["opinion_type_clean"],
                "raw_type": tr["raw_type"],
                "per_curiam": tr["per_curiam"],
            })

    # Write segmentation log
    output_dir = BASE_DIR / config["output_dir"]
    log_path = output_dir / "logs" / "segmentation_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(seg_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    logger.info(
        f"Segmentation complete: {len(text_results)} opinions -> {len(all_segments)} segments"
    )
    return all_segments


def step_mechanical(
    segments: list[dict], config: dict
) -> list[dict]:
    """Step 4: Extract mechanical features."""
    logger = logging.getLogger("pipeline.mechanical")

    jurisdiction = config.get("jurisdiction", "US")
    dict_dir = CONFIG_DIR / "dictionaries" / jurisdiction

    fp_patterns = load_first_person_patterns(dict_dir / "first_person.txt")
    principles = load_principles_dictionary(dict_dir / "principles.txt")

    for seg in segments:
        features = extract_mechanical_features(
            seg["cleaned_text"], fp_patterns, principles
        )
        seg.update(features)

    logger.info(f"Mechanical extraction complete for {len(segments)} segments")
    return segments


def step_n_authored(segments: list[dict]) -> list[dict]:
    """Step 4b: Compute n_authored_opinions_in_case per cluster_id."""
    from collections import Counter

    cluster_counts = Counter(s["cluster_id"] for s in segments)
    for seg in segments:
        seg["n_authored_opinions_in_case"] = cluster_counts[seg["cluster_id"]]
    return segments


def step_number_of_judges(segments: list[dict]) -> list[dict]:
    """
    Step 4c: Compute number_of_judges per cluster_id.
    
    Counts unique named authors per case. Excludes 'Court' and empty authors.
    For SCOTUS, this typically reflects how many justices wrote separately.
    """
    from collections import defaultdict
    
    # Collect unique authors per cluster
    cluster_authors: dict[int, set] = defaultdict(set)
    for seg in segments:
        cid = seg["cluster_id"]
        author = seg.get("author_name", "")
        if author and author not in ("Court", "Per Curiam", ""):
            cluster_authors[cid].add(author)
    
    # Assign count to each segment
    for seg in segments:
        cid = seg["cluster_id"]
        seg["number_of_judges"] = len(cluster_authors[cid])
    
    return segments


DISSENT_TYPES = {"dissent", "dissent_partial", "concurrence_dissent"}


def step_minority_opinion_count(segments: list[dict]) -> list[dict]:
    """
    Step 4d: Compute minority_opinion_count per cluster_id.
    
    Counts segments with dissenting segment types per case.
    """
    from collections import defaultdict
    
    cluster_dissents: dict[int, int] = defaultdict(int)
    for seg in segments:
        cid = seg["cluster_id"]
        stype = seg.get("segment_type", "")
        if stype in DISSENT_TYPES:
            cluster_dissents[cid] += 1
    
    for seg in segments:
        cid = seg["cluster_id"]
        seg["minority_opinion_count"] = cluster_dissents[cid]
    
    return segments


async def classify_single_segment(
    seg: dict,
    classifier: "FormalismClassifier",
    llm_raw_dir: Path,
    double_run: bool,
    semaphore: asyncio.Semaphore,
    index: int,
    total: int,
) -> dict:
    """
    Classify a single segment with bounded concurrency.
    
    Handles:
    - Idempotent skip if already processed
    - Per-segment error isolation
    - Progress logging
    """
    logger = logging.getLogger("pipeline.llm")
    segment_id = seg["segment_id"]
    
    async with semaphore:
        try:
            # Check if already processed (idempotent skip)
            if is_segment_already_processed(segment_id, llm_raw_dir, double_run):
                logger.info(
                    f"[{index + 1}/{total}] CACHED {segment_id} — loading from disk"
                )
                result = load_cached_segment_results(segment_id, llm_raw_dir, double_run)
            else:
                logger.info(
                    f"[{index + 1}/{total}] Classifying {segment_id} "
                    f"({seg['word_count']} words, {seg['segment_type']})"
                )
                result = await classifier.classify_segment(
                    segment_id=segment_id,
                    intro_text=seg["intro_text"],
                    cleaned_text=seg["cleaned_text"],
                    dictionary_matches=seg.get("dictionary_matches"),
                )
            
            # Extract block metadata
            block_meta = result.pop("_block_meta", {})
            all_stable = result.pop("_all_stable", False)
            
            # Merge LLM results into segment
            for key in FROZEN_VARS:
                if key in result and key != "first_person_reflection":
                    seg[key] = result[key]
            
            seg["_all_stable"] = all_stable
            seg["_block_meta_json"] = json.dumps(block_meta, default=str)
            
            logger.info(f"[{index + 1}/{total}] Completed {segment_id}")
            
        except Exception as e:
            logger.error(
                f"[{index + 1}/{total}] FAILED {segment_id}: {e}"
            )
            # Set all LLM variables to None on failure
            for key in FROZEN_VARS:
                if key != "first_person_reflection":
                    seg[key] = None
            seg["_all_stable"] = None
            seg["_block_meta_json"] = json.dumps({"error": str(e)})
    
    return seg


async def step_llm_classification(
    segments: list[dict], config: dict, prompts: dict
) -> tuple[list[dict], dict]:
    """
    Step 5: LLM classification across all 8 blocks with bounded concurrency.
    
    Uses asyncio.Semaphore for controlled parallelism at the segment level.
    Preserves ordering and handles per-segment errors gracefully.
    """
    logger = logging.getLogger("pipeline.llm")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not found in environment")
        raise ValueError("OPENAI_API_KEY required for LLM classification")

    output_dir = BASE_DIR / config["output_dir"]
    llm_raw_dir = output_dir / "llm_raw"
    llm_raw_dir.mkdir(parents=True, exist_ok=True)
    
    schema = load_label_schema()
    block_schemas = get_block_schemas(schema, prompts)
    validation_rules = get_validation_rules(schema)
    double_run = config.get("double_run_validation", True)

    classifier = FormalismClassifier(
        api_key=api_key,
        model=config.get("model", "gpt-4o"),
        temperature=config.get("temperature", 0),
        seed=config.get("seed"),
        max_tokens=config.get("max_tokens", 500),
        rate_limit_per_second=config.get("rate_limit_per_second", 5.0),
        max_retries=config.get("max_retries", 3),
        double_run=double_run,
        llm_raw_dir=llm_raw_dir,
        system_message=prompts.get("system_message", ""),
        block_prompts=prompts.get("blocks", {}),
        block_schemas=block_schemas,
        validate_json_schema=config.get("validate_json_schema", True),
        request_timeout_seconds=config.get("request_timeout_seconds"),
        validation_rules=validation_rules,
    )

    # Bounded concurrency: max_concurrent = rate_limit_per_second (default 5)
    max_concurrent = int(config.get("rate_limit_per_second", 5.0))
    semaphore = asyncio.Semaphore(max_concurrent)
    
    logger.info(
        f"Starting LLM classification: {len(segments)} segments, "
        f"model={config.get('model')}, double_run={double_run}, "
        f"max_concurrent={max_concurrent}"
    )

    # Create tasks for all segments
    tasks = [
        classify_single_segment(
            seg=seg,
            classifier=classifier,
            llm_raw_dir=llm_raw_dir,
            double_run=double_run,
            semaphore=semaphore,
            index=i,
            total=len(segments),
        )
        for i, seg in enumerate(segments)
    ]
    
    # Run with bounded concurrency, preserving order
    await asyncio.gather(*tasks)

    token_summary = classifier.get_token_summary()
    logger.info(f"LLM classification complete. Tokens: {token_summary}")

    # Persist token summary to JSON
    token_summary_path = output_dir / "logs" / "token_summary.json"
    token_summary_path.parent.mkdir(parents=True, exist_ok=True)
    token_summary["timestamp"] = datetime.now(timezone.utc).isoformat()
    token_summary_path.write_text(
        json.dumps(token_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Token summary saved to {token_summary_path}")

    return segments, token_summary


def step_merge_clusters(
    segments: list[dict], clusters: dict[int, dict]
) -> list[dict]:
    """Step 6: Merge cluster metadata into segments."""
    for seg in segments:
        cid = seg.get("cluster_id")
        if cid and cid in clusters:
            cluster = clusters[cid]
            seg["date_filed"] = cluster.get("date_filed")
            seg["case_name"] = cluster.get("case_name")
            seg["docket"] = cluster.get("docket")
        else:
            seg["date_filed"] = None
            seg["case_name"] = None
            seg["docket"] = None
    return segments


# ──────────────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────────────

# Columns for the output dataset (controls column order)
OUTPUT_COLUMNS = [
    # Identifiers
    "segment_id",
    "opinion_id",
    "cluster_id",
    "date_filed",
    "case_name",
    "docket",
    "author_name",
    "author_id",
    "segment_type",
    "opinion_type_clean",
    "raw_type",
    "is_per_curiam",
    "per_curiam",
    "confidence",
    "n_authored_opinions_in_case",
    "number_of_judges",
    "minority_opinion_count",
    # Flags
    "majority_assumed_flag",
    "intro_is_full_text",
    # Schema variables (schema order — ordinal + categorical)
    *FROZEN_VARS,
    # Mechanical diagnostics
    "first_person_count",
    "first_person_matches",
    "citation_count",
    "us_reports_count",
    "fed_reporter_count",
    "statute_count",
    "dictionary_matches",
    # Text metadata
    "word_count",
    "text_hash",
    "source_field_used",
    # Stability
    "_all_stable",
]


def save_dataset(
    segments: list[dict], output_dir: Path
) -> pd.DataFrame:
    """Save final dataset as Parquet + CSV."""
    logger = logging.getLogger("pipeline.output")
    schema = load_label_schema()

    datasets_dir = output_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(segments)

    # Validate FROZEN_VARS presence (guard against schema drift)
    missing_vars = [v for v in FROZEN_VARS if v not in df.columns]
    if missing_vars:
        logger.error(f"Missing FROZEN_VARS in dataset: {missing_vars}")
        raise RuntimeError(
            f"Dataset is missing required frozen variables: {missing_vars}. "
            f"This may indicate schema drift or pipeline bug."
        )

    # Convert list columns to JSON strings for parquet compatibility
    for col in ["first_person_matches", "dictionary_matches"]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: json.dumps(x) if isinstance(x, list) else x
            )

    # Select and order columns
    cols = [c for c in OUTPUT_COLUMNS if c in df.columns]
    df = df[cols]

    # Cast ordinal frozen vars to nullable int (skip categorical vars)
    schema_index = {v["name"]: v for v in schema.get("variables", [])}
    for var in FROZEN_VARS:
        if var in df.columns:
            var_type = schema_index.get(var, {}).get("type", "ordinal")
            if var_type != "categorical":
                df[var] = pd.to_numeric(df[var], errors="coerce").astype("Int64")

    # Save
    parquet_path = datasets_dir / "formalism_dataset.parquet"
    csv_path = datasets_dir / "formalism_dataset.csv"

    df.to_parquet(parquet_path, index=False, engine="pyarrow")
    df.to_csv(csv_path, index=False)

    logger.info(
        f"Dataset saved: {len(df)} rows, {len(cols)} columns -> "
        f"{parquet_path.name}, {csv_path.name}"
    )
    return df


# ──────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────

async def run_pipeline(args: argparse.Namespace) -> None:
    """Run the full formalism extraction pipeline."""
    load_dotenv()
    config = load_config()
    prompts = load_prompts()
    schema = load_label_schema()  # Load schema for metadata snapshot
    output_dir = BASE_DIR / config["output_dir"]

    setup_logging(output_dir)
    logger = logging.getLogger("pipeline.main")
    logger.info("=" * 60)
    logger.info("Formalism Extraction Pipeline — Starting")
    logger.info("=" * 60)

    start_time = time.time()

    # ── Load raw opinions ──
    raw_dir = BASE_DIR / config["raw_opinions_dir"]
    opinions = load_raw_opinions(raw_dir)
    logger.info(f"Loaded {len(opinions)} raw opinions from {raw_dir}")

    if args.limit:
        opinions = opinions[: args.limit]
        logger.info(f"Limited to {len(opinions)} opinions (--limit {args.limit})")

    # ── Step 1: Cluster enrichment ──
    clusters = {}
    if not args.skip_enrichment:
        try:
            clusters = step_enrich_clusters(opinions, config)
        except Exception as e:
            logger.warning(f"Cluster enrichment failed: {e}. Continuing without.")
    else:
        logger.info("Skipping cluster enrichment (--skip-enrichment)")

    # ── Step 2: Text processing ──
    text_results = step_process_texts(opinions)

    # ── Step 3: Segmentation ──
    segments = step_segment(text_results, config)

    # ── Step 4: Mechanical extraction ──
    segments = step_mechanical(segments, config)
    segments = step_n_authored(segments)
    segments = step_number_of_judges(segments)
    segments = step_minority_opinion_count(segments)

    # ── Step 5: LLM classification ──
    token_summary = {"total_tokens": 0, "total_calls": 0, "model": config.get("model")}

    if not args.dry_run:
        segments, token_summary = await step_llm_classification(
            segments, config, prompts
        )
        
        # ── Step 5b: Generate quality log ──
        try:
            quality_log_path = output_dir / "logs" / "quality_log.json"
            quality_summary = generate_quality_log_from_segments(
                segments, quality_log_path
            )
            logger.info(
                f"Quality log: {quality_summary['n_stable']}/{quality_summary['n_segments']} "
                f"stable ({quality_summary['stability_rate']}%), "
                f"avg_score={quality_summary['avg_quality_score']:.3f}"
            )
        except Exception as e:
            logger.warning(f"Quality log generation failed: {e}")
    else:
        logger.info("DRY RUN — LLM classification skipped")
        # Set LLM variables to None
        for seg in segments:
            for var in FROZEN_VARS:
                if var != "first_person_reflection" and var not in seg:
                    seg[var] = None
            seg["_all_stable"] = None

    # ── Step 6: Merge cluster metadata ──
    segments = step_merge_clusters(segments, clusters)

    # ── Step 7: Save dataset ──
    df = save_dataset(segments, output_dir)

    # ── Step 7b: Aggregate formalism scores ──
    try:
        schema_path = CONFIG_DIR / "label_schema.yaml"
        df_scores = aggregate_formalism_scores(df.copy(), schema_path)
        stats = compute_summary_statistics(df_scores)

        scores_dir = output_dir / "datasets"
        df_scores.to_parquet(scores_dir / "formalism_scores.parquet", index=False, engine="pyarrow")
        df_scores.to_csv(scores_dir / "formalism_scores.csv", index=False)

        overall_mean = stats["overall"].get("mean")
        overall_str = f"{overall_mean:.3f}" if overall_mean is not None else "N/A"
        logger.info(
            f"Aggregation complete: formalism_overall mean={overall_str}, "
            f"coverage={stats['overall'].get('mean_coverage', 0):.1%}"
        )
        for tkey, tstat in stats["tenets"].items():
            tmean = tstat.get("mean")
            tstr = f"{tmean:.3f}" if tmean is not None else "N/A"
            logger.info(f"  {tkey}: mean={tstr}, n={tstat['n_valid']}")
    except Exception as e:
        logger.warning(f"Aggregation step failed: {e}")
        df_scores = df  # fall back to raw dataset

    # ── Step 7c: Generate analysis outputs ──
    try:
        from analysis_outputs import run_all_analyses
        analysis_dir = output_dir / "analysis"
        run_all_analyses(df_scores, analysis_dir)
        logger.info(f"Analysis outputs written to {analysis_dir}")
    except Exception as e:
        logger.warning(f"Analysis outputs failed: {e}")

    # ── Step 8: Write reports ──
    duration = time.time() - start_time
    write_reports(df, output_dir, config, token_summary, duration, len(opinions))

    # ── Step 9: Write run metadata snapshot ──
    run_metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "schema_version": schema.get("schema_version", "unknown"),
        "prompt_version": prompts.get("prompt_version", "unknown"),
        "model": config.get("model"),
        "temperature": config.get("temperature"),
        "seed": config.get("seed"),
        "double_run_validation": config.get("double_run_validation"),
        "git_commit": get_git_commit_hash(),
        "n_opinions": len(opinions),
        "n_segments": len(df),
        "duration_seconds": round(duration, 2),
        "total_tokens": token_summary.get("total_tokens", 0),
        "dry_run": args.dry_run,
        "limit": args.limit,
        "skip_enrichment": args.skip_enrichment,
    }
    metadata_path = output_dir / "logs" / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info(f"Run metadata saved to {metadata_path}")

    logger.info("=" * 60)
    logger.info(
        f"Pipeline complete. {len(opinions)} opinions -> {len(df)} segments "
        f"in {duration:.1f}s"
    )
    logger.info(f"Tokens used: {token_summary.get('total_tokens', 0)}")
    logger.info(f"Output: {output_dir / 'datasets'}")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Formalism Extraction Pipeline"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run mechanical extraction only, skip LLM calls",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N opinions",
    )
    parser.add_argument(
        "--skip-enrichment",
        action="store_true",
        help="Skip CourtListener cluster API enrichment",
    )
    args = parser.parse_args()

    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
