"""
Opinion segmentation module.

Splits combined (010combined) SCOTUS opinions into individual authored segments.
Detects justice authorship headers, validates segments, assigns metadata.
"""

import re
import logging
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)

# ──────── Justice Header Patterns ────────

# Matches patterns like:
#   "JUSTICE GORSUCH, concurring in part and dissenting in part."
#   "CHIEF JUSTICE ROBERTS, with whom JUSTICE SOTOMAYOR ... join, concurring ..."
#   "JUSTICE BARRETT, concurring in the partial grant ..."
#   "Opinion of GORSUCH, J."
#   "BARRETT, J., concurring"
#   Per curiam opinion header

# Primary section boundaries: "Opinion of NAME, J."  — these are definitive
_OPINION_OF_RE = re.compile(
    r"^\s*(?:Opinion of|OPINION OF)\s+(?:CHIEF\s+JUSTICE\s+)?([A-Z]{4,}|[A-Z][a-z]{3,}),?\s*"
    r"(?:C\.\s*J\.|J\.)\s*\.?\s*$",
    re.MULTILINE,
)

# Also: "NAME, J., concurring" or "NAME, C. J., concurring" as standalone header
# Require 4+ letter name; reject if preceded by hyphen (line-broken name like JACK-\nSON)
_NAME_J_HEADER_RE = re.compile(
    r"(?<!-\n)^\s*([A-Z]{4,}|[A-Z][a-z]{3,}),\s*(?:C\.\s*)?J\.,\s*"
    r"((?i:concurring|dissenting|delivered|filed))(?:[^\n()]*)$",
    re.MULTILINE,
)

# Type-info lines: "JUSTICE NAME, ... concurring/dissenting"
_TYPE_INFO_RE = re.compile(
    r"(?:CHIEF\s+)?JUSTICE\s+([A-Z]+),?\s+"
    r"(?:with whom\s+[^.]*?,?\s*)?"
    r"(concurring|dissenting|delivered the opinion|filed the opinion|"
    r"concurring in (?:the )?(?:judgment|part)|"
    r"dissenting in part|"
    r"concurring in part and dissenting in part)",
    re.IGNORECASE,
)

# Per curiam
_PER_CURIAM_RE = re.compile(
    r"^\s*(?:PER CURIAM|Per Curiam)[.\s]*$",
    re.MULTILINE,
)

# Type inference from header text
_TYPE_KEYWORDS = {
    "dissenting": "dissent",
    "concurring": "concurrence",
    "concurring in part and dissenting in part": "concurrence_dissent",
    "concurring in the judgment": "concurrence_judgment",
    "concurring in part": "concurrence_partial",
    "dissenting in part": "dissent_partial",
    "delivered the opinion": "majority",
    "filed the opinion": "majority",
}


@dataclass
class OpinionSegment:
    """Represents a single authored opinion segment."""

    segment_id: str = ""
    opinion_id: int = 0
    cluster_id: int = 0
    author_name: str = ""
    author_id: int | None = None
    segment_type: str = "unknown"
    segment_text: str = ""
    intro_text: str = ""
    word_count: int = 0
    start_char: int = 0
    end_char: int = 0
    header_text: str = ""
    confidence: str = "low"  # high / medium / low
    is_per_curiam: bool = False


@dataclass
class SegmentationResult:
    """Result of segmenting a combined opinion."""

    opinion_id: int = 0
    cluster_id: int = 0
    n_segments: int = 0
    coverage_ratio: float = 0.0
    segments: list[OpinionSegment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _find_all_headers(text: str) -> list[dict]:
    """
    Find all justice authorship section boundaries in text.

    Strategy:
    1. "Opinion of NAME, J." lines are definitive section boundaries —
       but they repeat as page headers, so only the FIRST occurrence
       for each author (or when the author changes) counts.
    2. "NAME, J., concurring" standalone headers are also boundaries
       (only if no "Opinion of" header seen for that author nearby).
    3. "Per Curiam" is a boundary.
    4. Type info ("JUSTICE NAME, ... concurring") within 800 chars after
       a boundary enriches that boundary's type_hint.

    Returns list of {start, end, author, type_hint, header_text, is_per_curiam}.
    """
    raw_headers = []

    def is_standalone_header_line(start: int, end: int) -> bool:
        line_start = text.rfind("\n", 0, start) + 1
        line_end = text.find("\n", end)
        if line_end == -1:
            line_end = len(text)
        line = text[line_start:line_end]
        if not line.strip():
            return False
        if len(line.strip()) > 160:
            return False
        match_text = text[start:end].strip().rstrip(".")
        if line.strip().rstrip(".") != match_text:
            return False

        return True

    # 1. Find all "Opinion of NAME, J." matches
    for m in _OPINION_OF_RE.finditer(text):
        if not is_standalone_header_line(m.start(), m.end()):
            continue
        author = m.group(1).strip().title()
        raw_headers.append({
            "start": m.start(),
            "end": m.end(),
            "author": author,
            "type_hint": "unknown",
            "header_text": m.group(0).strip(),
            "is_per_curiam": False,
            "source": "opinion_of",
        })

    # 2. Find "NAME, J., concurring/dissenting" standalone headers
    for m in _NAME_J_HEADER_RE.finditer(text):
        if not is_standalone_header_line(m.start(), m.end()):
            continue
        author = m.group(1).strip().title()
        type_word = m.group(2).strip().lower()
        type_hint = _TYPE_KEYWORDS.get(type_word, "unknown")
        raw_headers.append({
            "start": m.start(),
            "end": m.end(),
            "author": author,
            "type_hint": type_hint,
            "header_text": m.group(0).strip(),
            "is_per_curiam": False,
            "source": "name_j",
        })

    # 3. Find Per Curiam boundaries
    for m in _PER_CURIAM_RE.finditer(text):
        if not is_standalone_header_line(m.start(), m.end()):
            continue
        raw_headers.append({
            "start": m.start(),
            "end": m.end(),
            "author": "Per Curiam",
            "type_hint": "per_curiam",
            "header_text": m.group(0).strip(),
            "is_per_curiam": True,
            "source": "per_curiam",
        })

    # Sort by position
    raw_headers.sort(key=lambda h: h["start"])

    # 4. Deduplicate: only keep a header when the author CHANGES
    #    (i.e., consecutive same-author "Opinion of" headers are page headers)
    deduped = []
    last_author = None
    for hdr in raw_headers:
        if hdr["author"] == last_author:
            # Same author — skip (it's a page header repeat)
            # But if this one has a better type_hint, update the existing
            if hdr["type_hint"] != "unknown" and deduped:
                if deduped[-1]["type_hint"] == "unknown":
                    deduped[-1]["type_hint"] = hdr["type_hint"]
            continue
        deduped.append(hdr)
        last_author = hdr["author"]

    # 5. Enrich type_hint from nearby "JUSTICE NAME, ... concurring" lines
    for hdr in deduped:
        if hdr["type_hint"] != "unknown":
            continue
        search_window = text[hdr["start"]:hdr["start"] + 1200]
        for m in _TYPE_INFO_RE.finditer(search_window):
            found_author = m.group(1).strip().title()
            if found_author == hdr["author"]:
                full_match = m.group(2).strip().lower()
                for keyword, stype in _TYPE_KEYWORDS.items():
                    if keyword in full_match:
                        hdr["type_hint"] = stype
                        break
                if hdr["type_hint"] != "unknown":
                    break

    # Remove internal 'source' key
    for hdr in deduped:
        hdr.pop("source", None)

    return deduped


def _infer_first_segment_type(text_before: str) -> str:
    """
    Infer whether text before the first detected authored header is
    the majority / per curiam portion or just boilerplate.
    """
    lower = text_before.lower()
    if "per curiam" in lower:
        return "per_curiam"
    if "opinion of the court" in lower:
        return "majority"
    return "majority"


def _compute_confidence(segment: OpinionSegment, total_words: int) -> str:
    """Assign confidence level to a segment."""
    if segment.word_count < 50:
        return "low"
    if not segment.author_name and not segment.is_per_curiam:
        return "low"
    if segment.word_count < 300:
        return "medium"
    return "high"


def segment_opinion(
    opinion_id: int,
    cluster_id: int,
    cleaned_text: str,
    author_id: int | None = None,
    min_segment_words: int = 300,
) -> SegmentationResult:
    """
    Split a combined opinion into authored segments.

    Args:
        opinion_id: CourtListener opinion ID.
        cluster_id: CourtListener cluster ID.
        cleaned_text: Cleaned full text of the combined record.
        author_id: Author ID from metadata (often not useful for combined).
        min_segment_words: Minimum words for a valid segment.

    Returns:
        SegmentationResult with segments and diagnostics.
    """
    result = SegmentationResult(
        opinion_id=opinion_id,
        cluster_id=cluster_id,
    )

    total_len = len(cleaned_text)
    total_words = len(cleaned_text.split())

    if total_words == 0:
        result.warnings.append("Empty text — no segmentation possible")
        return result

    headers = _find_all_headers(cleaned_text)

    if not headers:
        # No headers found — treat as a single segment
        seg = OpinionSegment(
            segment_id=f"{opinion_id}_seg0",
            opinion_id=opinion_id,
            cluster_id=cluster_id,
            author_name="",
            author_id=author_id,
            segment_type="unsegmented",
            segment_text=cleaned_text,
            word_count=total_words,
            start_char=0,
            end_char=total_len,
            confidence="medium",
        )
        result.segments.append(seg)
        result.n_segments = 1
        result.coverage_ratio = 1.0
        result.warnings.append(
            "No authored headers detected — single segment fallback"
        )
        return result

    segments = []

    # Text before first header: may be per curiam or majority preamble
    if headers[0]["start"] > 200:
        pre_text = cleaned_text[: headers[0]["start"]].strip()
        if len(pre_text.split()) >= min_segment_words // 2:
            seg_type = _infer_first_segment_type(pre_text)
            seg = OpinionSegment(
                segment_id=f"{opinion_id}_seg0",
                opinion_id=opinion_id,
                cluster_id=cluster_id,
                author_name="Court",
                segment_type=seg_type,
                segment_text=pre_text,
                word_count=len(pre_text.split()),
                start_char=0,
                end_char=headers[0]["start"],
                header_text="[Preamble]",
                is_per_curiam=seg_type == "per_curiam",
            )
            seg.confidence = _compute_confidence(seg, total_words)
            segments.append(seg)

    # Process each header-delimited segment
    for i, hdr in enumerate(headers):
        # Segment text runs from this header's start to the next header's start
        start = hdr["start"]
        end = headers[i + 1]["start"] if i + 1 < len(headers) else total_len
        seg_text = cleaned_text[start:end].strip()

        seg_idx = len(segments)
        seg = OpinionSegment(
            segment_id=f"{opinion_id}_seg{seg_idx}",
            opinion_id=opinion_id,
            cluster_id=cluster_id,
            author_name=hdr["author"],
            author_id=author_id if i == 0 else None,
            segment_type=hdr["type_hint"],
            segment_text=seg_text,
            word_count=len(seg_text.split()),
            start_char=start,
            end_char=end,
            header_text=hdr["header_text"],
            is_per_curiam=hdr["is_per_curiam"],
        )
        seg.confidence = _compute_confidence(seg, total_words)
        segments.append(seg)

    # Merge tiny trailing segments only if same author
    merged = []
    for seg in segments:
        if (
            seg.word_count < min_segment_words
            and merged
            and seg.author_name == merged[-1].author_name
        ):
            # Same author, tiny segment — merge into previous
            prev = merged[-1]
            prev.segment_text += "\n\n" + seg.segment_text
            prev.word_count += seg.word_count
            prev.end_char = seg.end_char
            result.warnings.append(
                f"Merged tiny segment ({seg.word_count} words) by {seg.author_name} into previous"
            )
        else:
            merged.append(seg)

    # Drop ultra-tiny header-only segments that are likely page headers
    pruned = []
    for idx, seg in enumerate(merged):
        next_seg = merged[idx + 1] if idx + 1 < len(merged) else None
        header_text = seg.header_text.strip()
        text_start = seg.segment_text.strip().lower()
        if (
            next_seg
            and seg.word_count < 40
            and header_text
            and text_start.startswith(header_text.lower())
            and len(seg.segment_text.strip()) <= 400
            and seg.segment_text.count("\n") <= 3
            and seg.author_name != next_seg.author_name
        ):
            result.warnings.append(
                f"Dropped tiny header-only segment ({seg.word_count} words) by {seg.author_name}"
            )
            continue
        pruned.append(seg)

    result.segments = pruned
    result.n_segments = len(pruned)

    # Coverage: fraction of words captured
    covered_words = sum(s.word_count for s in pruned)
    result.coverage_ratio = round(covered_words / total_words, 4) if total_words else 0

    if result.coverage_ratio < 0.9:
        result.warnings.append(
            f"Low coverage ratio: {result.coverage_ratio:.2%}"
        )

    logger.info(
        f"Opinion {opinion_id}: {result.n_segments} segments, "
        f"coverage={result.coverage_ratio:.2%}"
    )

    return result


def segmentation_to_dict(result: SegmentationResult) -> dict:
    """Convert SegmentationResult to JSON-serializable dict for logging."""
    return {
        "opinion_id": result.opinion_id,
        "cluster_id": result.cluster_id,
        "n_segments": result.n_segments,
        "coverage_ratio": result.coverage_ratio,
        "warnings": result.warnings,
        "segments": [
            {
                "segment_id": s.segment_id,
                "author_name": s.author_name,
                "segment_type": s.segment_type,
                "word_count": s.word_count,
                "confidence": s.confidence,
                "is_per_curiam": s.is_per_curiam,
                "header_text": s.header_text,
            }
            for s in result.segments
        ],
    }
