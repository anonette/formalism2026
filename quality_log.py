#!/usr/bin/env python3
"""
Structured Quality Log.

Collects per-segment diagnostics for pipeline quality assurance.
Without a golden set, this is critical for internal validation.

Layer-aware: distinguishes core vs experimental variable instability.
Core instability is a quality concern; experimental instability is expected/informative.

Output structure per segment:
{
    "segment_id": str,
    "opinion_id": str,
    "segment_type": str,
    "word_count": int,
    "segmentation_confidence": str,
    "instability_vars": [str],
    "api_failures": int,
    "retries": int,
    "token_usage": {"prompt": int, "completion": int, "total": int},
    "null_reasons": {"variable": "reason"},
    "blocks": {
        "block_name": {
            "stable": bool,
            "mismatches": [...],
            "validation_errors": [...],
        }
    },
    "all_stable": bool,
    "quality_score": float,  # 0-1, higher is better
}
"""
import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from schema_utils import load_label_schema, get_core_vars, get_experimental_vars

logger = logging.getLogger(__name__)

# ── Load schema for layer classification ──
_SCHEMA_PATH = Path(__file__).resolve().parent / "data" / "formalism" / "config" / "label_schema.yaml"
try:
    _SCHEMA = load_label_schema(_SCHEMA_PATH)
    CORE_VARS: set[str] = set(get_core_vars(_SCHEMA))
    EXPERIMENTAL_VARS: set[str] = set(get_experimental_vars(_SCHEMA))
except Exception:
    # Fallback if schema unavailable (e.g., in tests)
    CORE_VARS = set()
    EXPERIMENTAL_VARS = set()


@dataclass
class BlockQuality:
    """Quality info for a single LLM block."""
    block_name: str
    stable: bool = True
    mismatches: list[dict] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    api_failed: bool = False
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass 
class SegmentQuality:
    """Complete quality record for a segment."""
    segment_id: str
    opinion_id: str = ""
    segment_type: str = ""
    word_count: int = 0
    segmentation_confidence: str = ""
    
    # Per-block quality
    blocks: dict[str, BlockQuality] = field(default_factory=dict)
    
    # Aggregated instability
    instability_vars: list[str] = field(default_factory=list)
    
    # API tracking
    api_failures: int = 0
    total_retries: int = 0
    
    # Token usage
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    
    # NULL reasons
    null_reasons: dict[str, str] = field(default_factory=dict)
    
    # Overall quality
    all_stable: bool = True
    quality_score: float = 1.0
    
    def to_dict(self) -> dict:
        """Convert to serializable dict."""
        d = asdict(self)
        # Convert BlockQuality objects to dicts
        d["blocks"] = {k: asdict(v) for k, v in self.blocks.items()}
        return d


class QualityLogger:
    """
    Collects and writes structured quality logs.
    
    Usage:
        qlog = QualityLogger(output_path)
        
        # During pipeline:
        seg_quality = qlog.create_segment(segment_id, opinion_id, ...)
        seg_quality.blocks["intro_block"] = BlockQuality(...)
        qlog.add_segment(seg_quality)
        
        # After pipeline:
        qlog.finalize()
    """
    
    def __init__(self, output_path: str | Path):
        self.output_path = Path(output_path)
        self.segments: list[SegmentQuality] = []
        self.start_time = datetime.utcnow()
    
    def create_segment(
        self,
        segment_id: str,
        opinion_id: str = "",
        segment_type: str = "",
        word_count: int = 0,
        segmentation_confidence: str = "",
    ) -> SegmentQuality:
        """Create a new segment quality record."""
        return SegmentQuality(
            segment_id=segment_id,
            opinion_id=opinion_id,
            segment_type=segment_type,
            word_count=word_count,
            segmentation_confidence=segmentation_confidence,
        )
    
    def process_llm_result(
        self, 
        seg_quality: SegmentQuality,
        block_name: str,
        result: dict,
    ) -> None:
        """
        Extract quality info from LLM classification result.
        
        Expects result to be a dict with:
        - stable: bool
        - mismatches: list
        - validation_errors: list
        - run1_meta/run2_meta: {"prompt_tokens", "completion_tokens"}
        
        Or a dict with a nested "_meta" key containing the above fields.
        """
        # Support both flat format (block_meta from classify_segment)
        # and nested format ({"_meta": {...}})
        if "_meta" in result:
            meta = result["_meta"]
        else:
            meta = result
        
        block = BlockQuality(
            block_name=block_name,
            stable=meta.get("stable", True),
            mismatches=meta.get("mismatches", []),
            validation_errors=meta.get("validation_errors", []),
        )
        
        # Token tracking from meta
        run1_meta = meta.get("run1_meta", {})
        run2_meta = meta.get("run2_meta", {})
        
        block.prompt_tokens = (
            run1_meta.get("prompt_tokens", 0) + 
            run2_meta.get("prompt_tokens", 0)
        )
        block.completion_tokens = (
            run1_meta.get("completion_tokens", 0) +
            run2_meta.get("completion_tokens", 0)
        )
        
        # Check for API failure
        if meta.get("note") and "failed" in meta.get("note", "").lower():
            block.api_failed = True
            seg_quality.api_failures += 1
        
        seg_quality.blocks[block_name] = block
        
        # Track instability
        if not block.stable:
            seg_quality.all_stable = False
            for mm in block.mismatches:
                var = mm.get("key")
                if var:
                    seg_quality.instability_vars.append(var)
                    seg_quality.null_reasons[var] = "instability"
        
        # Track validation errors -> NULL reasons
        for err in block.validation_errors:
            # Try to extract variable name from error
            seg_quality.null_reasons[f"{block_name}_validation"] = str(err)
        
        # Accumulate tokens
        seg_quality.prompt_tokens += block.prompt_tokens
        seg_quality.completion_tokens += block.completion_tokens
        seg_quality.total_tokens = seg_quality.prompt_tokens + seg_quality.completion_tokens
    
    def add_null_reason(
        self,
        seg_quality: SegmentQuality,
        variable: str,
        reason: str,
    ) -> None:
        """Add an explicit NULL reason."""
        seg_quality.null_reasons[variable] = reason
    
    def compute_quality_score(self, seg_quality: SegmentQuality) -> float:
        """
        Compute overall quality score 0-1.
        
        Factors:
        - Core instability: -0.1 per unstable core variable
        - Experimental instability: -0.03 per unstable experimental variable
          (lower penalty — experimental instability is expected/informative)
        - API failures: -0.2 per failure
        - NULL count: -0.05 per NULL
        """
        score = 1.0
        
        # Penalize instability (layer-aware)
        for var in seg_quality.instability_vars:
            if var in EXPERIMENTAL_VARS:
                score -= 0.03  # lighter penalty for experimental
            else:
                score -= 0.1   # full penalty for core
        
        # Penalize API failures
        score -= seg_quality.api_failures * 0.2
        
        # Penalize NULLs
        score -= len(seg_quality.null_reasons) * 0.05
        
        return max(0.0, min(1.0, score))
    
    def add_segment(self, seg_quality: SegmentQuality) -> None:
        """Add finalized segment to log."""
        seg_quality.quality_score = self.compute_quality_score(seg_quality)
        self.segments.append(seg_quality)
    
    def finalize(self) -> dict:
        """
        Finalize and write quality log.
        
        Returns summary statistics.
        """
        # Compute aggregates
        n_segments = len(self.segments)
        n_stable = sum(1 for s in self.segments if s.all_stable)
        n_with_nulls = sum(1 for s in self.segments if s.null_reasons)
        total_instabilities = sum(len(s.instability_vars) for s in self.segments)
        total_api_failures = sum(s.api_failures for s in self.segments)
        total_tokens = sum(s.total_tokens for s in self.segments)
        avg_quality = sum(s.quality_score for s in self.segments) / n_segments if n_segments else 0
        
        # Instability by variable (overall + layer split)
        instability_by_var: dict[str, int] = {}
        instability_core: dict[str, int] = {}
        instability_experimental: dict[str, int] = {}
        for seg in self.segments:
            for var in seg.instability_vars:
                instability_by_var[var] = instability_by_var.get(var, 0) + 1
                if var in CORE_VARS:
                    instability_core[var] = instability_core.get(var, 0) + 1
                elif var in EXPERIMENTAL_VARS:
                    instability_experimental[var] = instability_experimental.get(var, 0) + 1
        
        # Layer-specific stability rates
        n_core_stable = sum(
            1 for s in self.segments
            if not any(v in CORE_VARS for v in s.instability_vars)
        )
        n_exp_stable = sum(
            1 for s in self.segments
            if not any(v in EXPERIMENTAL_VARS for v in s.instability_vars)
        )
        
        # NULL reasons summary
        null_reasons_summary: dict[str, int] = {}
        for seg in self.segments:
            for var, reason in seg.null_reasons.items():
                key = f"{var}:{reason}"
                null_reasons_summary[key] = null_reasons_summary.get(key, 0) + 1
        
        summary = {
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "pipeline_start": self.start_time.isoformat() + "Z",
            "n_segments": n_segments,
            "n_stable": n_stable,
            "stability_rate": round(n_stable / n_segments * 100, 2) if n_segments else 0,
            "core_stability_rate": round(n_core_stable / n_segments * 100, 2) if n_segments else 0,
            "experimental_stability_rate": round(n_exp_stable / n_segments * 100, 2) if n_segments else 0,
            "n_with_nulls": n_with_nulls,
            "total_instabilities": total_instabilities,
            "total_api_failures": total_api_failures,
            "total_tokens": total_tokens,
            "avg_quality_score": round(avg_quality, 4),
            "instability_by_variable": dict(sorted(
                instability_by_var.items(), key=lambda x: -x[1]
            )),
            "instability_by_variable_core": dict(sorted(
                instability_core.items(), key=lambda x: -x[1]
            )),
            "instability_by_variable_experimental": dict(sorted(
                instability_experimental.items(), key=lambda x: -x[1]
            )),
            "null_reasons_summary": dict(sorted(
                null_reasons_summary.items(), key=lambda x: -x[1]
            )),
        }
        
        # Full log
        full_log = {
            "summary": summary,
            "segments": [s.to_dict() for s in self.segments],
        }
        
        # Write
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w") as f:
            json.dump(full_log, f, indent=2)
        
        logger.info(f"Quality log written to {self.output_path}")
        logger.info(
            f"Quality summary: {n_stable}/{n_segments} stable ({summary['stability_rate']}%), "
            f"core={summary['core_stability_rate']}%, "
            f"experimental={summary['experimental_stability_rate']}%, "
            f"avg_score={avg_quality:.3f}"
        )
        
        return summary


def extract_quality_from_segment_results(
    segment_id: str,
    opinion_id: str,
    segment_type: str,
    word_count: int,
    confidence: str,
    llm_results: dict[str, dict],
) -> SegmentQuality:
    """
    Convenience function to extract quality from LLM results dict.
    
    Args:
        segment_id: Segment identifier
        opinion_id: Parent opinion ID
        segment_type: majority/dissent/concurrence/etc
        word_count: Words in segment
        confidence: Segmentation confidence level
        llm_results: Dict of block_name -> LLM result with _meta
    
    Returns:
        Populated SegmentQuality object
    """
    qlog = QualityLogger(Path("/dev/null"))  # Temp logger for processing
    seg_quality = qlog.create_segment(
        segment_id=segment_id,
        opinion_id=opinion_id,
        segment_type=segment_type,
        word_count=word_count,
        segmentation_confidence=confidence,
    )
    
    for block_name, result in llm_results.items():
        if isinstance(result, dict):
            qlog.process_llm_result(seg_quality, block_name, result)
    
    seg_quality.quality_score = qlog.compute_quality_score(seg_quality)
    return seg_quality


def generate_quality_log_from_llm_raw(
    llm_raw_dir: str | Path,
    segments_file: str | Path,
    output_path: str | Path,
) -> dict:
    """
    Generate quality_log.json by processing llm_raw/ files and segments.
    
    Call this after pipeline completes to generate structured quality log.
    
    Args:
        llm_raw_dir: Directory containing per-segment LLM raw outputs
        segments_file: Path to formalism_segments.csv or .jsonl
        output_path: Where to write quality_log.json
        
    Returns:
        Summary statistics
    """
    llm_raw_dir = Path(llm_raw_dir)
    segments_file = Path(segments_file)
    output_path = Path(output_path)
    
    # Load segments for metadata
    segments_meta = {}
    if segments_file.suffix == ".csv":
        import csv
        with open(segments_file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                segments_meta[row["segment_id"]] = row
    elif segments_file.suffix == ".jsonl":
        with open(segments_file, encoding="utf-8") as f:
            for line in f:
                seg = json.loads(line)
                segments_meta[seg["segment_id"]] = seg
    else:
        logger.warning(f"Unknown segments file format: {segments_file.suffix}")
    
    qlog = QualityLogger(output_path)
    
    # Process each llm_raw file
    block_files = sorted(llm_raw_dir.glob("*.json"))
    
    # Group by segment_id (files may be named segment_id_block.json or similar)
    segment_results: dict[str, dict[str, dict]] = {}
    
    for block_file in block_files:
        try:
            with open(block_file, encoding="utf-8") as f:
                data = json.load(f)
            
            # Try to extract segment_id from filename or content
            # Format: {segment_id}_double_run.json or {segment_id}.json
            stem = block_file.stem
            if stem.endswith("_double_run"):
                segment_id = stem[:-11]  # Remove "_double_run"
            else:
                segment_id = stem
            
            if segment_id not in segment_results:
                segment_results[segment_id] = {}
            
            # Store the block results
            # The file structure may vary, adapt as needed
            if isinstance(data, dict):
                if "final" in data:
                    # Double-run format with {block: {final, _meta}} structure
                    for block_name, block_data in data.items():
                        if isinstance(block_data, dict):
                            segment_results[segment_id][block_name] = block_data
                else:
                    # Direct block results
                    segment_results[segment_id]["combined"] = data
                    
        except Exception as e:
            logger.warning(f"Error processing {block_file}: {e}")
    
    # Create quality entries for each segment
    for segment_id, blocks in segment_results.items():
        meta = segments_meta.get(segment_id, {})
        
        seg_quality = qlog.create_segment(
            segment_id=segment_id,
            opinion_id=meta.get("opinion_id", ""),
            segment_type=meta.get("segment_type", ""),
            word_count=int(meta.get("word_count", 0) or 0),
            segmentation_confidence=meta.get("confidence", ""),
        )
        
        for block_name, block_data in blocks.items():
            if isinstance(block_data, dict):
                qlog.process_llm_result(seg_quality, block_name, block_data)
        
        qlog.add_segment(seg_quality)
    
    return qlog.finalize()


def generate_quality_log_from_segments(
    segments: list[dict],
    output_path: str | Path,
) -> dict:
    """
    Generate quality_log.json from in-memory segments with _block_meta_json.
    
    Call this at end of pipeline after LLM classification.
    
    Args:
        segments: List of segment dicts with _block_meta_json field
        output_path: Where to write quality_log.json
        
    Returns:
        Summary statistics
    """
    output_path = Path(output_path)
    qlog = QualityLogger(output_path)
    
    for seg in segments:
        seg_quality = qlog.create_segment(
            segment_id=seg.get("segment_id", ""),
            opinion_id=seg.get("opinion_id", ""),
            segment_type=seg.get("segment_type", ""),
            word_count=int(seg.get("word_count", 0) or 0),
            segmentation_confidence=seg.get("confidence", ""),
        )
        
        # Parse block meta if available
        block_meta_json = seg.get("_block_meta_json", "{}")
        try:
            block_meta = json.loads(block_meta_json) if block_meta_json else {}
        except json.JSONDecodeError:
            block_meta = {}
        
        # Process each block
        for block_name, block_data in block_meta.items():
            if isinstance(block_data, dict):
                qlog.process_llm_result(seg_quality, block_name, block_data)
        
        # Track overall stability from segment
        if seg.get("_all_stable") is False:
            seg_quality.all_stable = False
        
        qlog.add_segment(seg_quality)
    
    return qlog.finalize()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate structured quality log from pipeline outputs"
    )
    parser.add_argument(
        "--llm-raw-dir",
        default="output/llm_raw",
        help="Directory containing LLM raw outputs"
    )
    parser.add_argument(
        "--segments",
        default="output/formalism_segments.csv",
        help="Path to segments CSV or JSONL"
    )
    parser.add_argument(
        "--output",
        default="output/logs/quality_log.json",
        help="Output path for quality_log.json"
    )
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    summary = generate_quality_log_from_llm_raw(
        llm_raw_dir=args.llm_raw_dir,
        segments_file=args.segments,
        output_path=args.output,
    )
    
    print("\nQuality Log Summary:")
    print(f"  Segments: {summary['n_segments']}")
    print(f"  Stable: {summary['n_stable']} ({summary['stability_rate']}%)")
    print(f"  With NULLs: {summary['n_with_nulls']}")
    print(f"  Avg Quality Score: {summary['avg_quality_score']:.3f}")
