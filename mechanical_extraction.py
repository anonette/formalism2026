"""
Mechanical extraction module.

Extracts variables that use deterministic rules rather than LLM classification:
  - first_person_reflection: quote-aware regex matching
  - citation_count: count of legal citations
  - opinion_type_clean: normalized opinion type
  - n_authored_opinions_in_case: count of segments per cluster_id
"""

import re
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ──────── First-Person Reflection ────────

def load_first_person_patterns(dict_path: Path) -> list[re.Pattern]:
    """Load first-person reflection patterns from dictionary file."""
    patterns = []
    if not dict_path.exists():
        logger.warning(f"First-person dictionary not found: {dict_path}")
        return patterns

    for line in dict_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Build case-insensitive word-boundary pattern
        escaped = re.escape(line)
        pat = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
        patterns.append(pat)

    logger.info(f"Loaded {len(patterns)} first-person patterns from {dict_path}")
    return patterns


def _strip_quoted_text(text: str) -> str:
    """
    Remove quoted passages to avoid false positives.
    Strips:
      - "..." double-quoted strings
      - '...' single-quoted strings
      - Indented block quotes (lines starting with 4+ spaces after a blank line)
      - Attribution phrases like '(quoting X v. Y)'
    """
    # Remove double-quoted passages
    t = re.sub(r'"[^"]{10,}"', ' ', text)
    # Remove single-quoted passages (but not apostrophes)
    t = re.sub(r"'[^']{10,}'", ' ', t)
    # Remove parenthetical attributions: (quoting ...) or (citing ...)
    t = re.sub(r'\((?:quoting|citing|internal quotation marks omitted)[^)]*\)', ' ', t, flags=re.IGNORECASE)
    # Remove indented block quotes (4+ leading spaces, 50+ chars)
    t = re.sub(r'(?m)^[ \t]{4,}.{50,}$', '', t)
    return t


def detect_first_person_reflection(
    text: str,
    patterns: list[re.Pattern],
) -> dict:
    """
    Detect first-person reflection using quote-aware matching.

    Returns ordinal scale:
        0 = no subjective markers
        1 = subjective markers present (1-5 unique matches)
        2 = strong personal voice (6+ unique matches or extended patterns)

    Returns:
        {
            "first_person_reflection": 0, 1, or 2,
            "first_person_matches": list of matched phrases,
            "first_person_count": total match count
        }
    """
    stripped = _strip_quoted_text(text)
    matches = []
    for pat in patterns:
        found = pat.findall(stripped)
        matches.extend(found)

    unique_matches = list(set(matches))
    count = len(unique_matches)

    # Ordinal scoring: 0 = none, 1 = present, 2 = strong
    if count == 0:
        score = 0
    elif count <= 5:
        score = 1
    else:
        score = 2

    return {
        "first_person_reflection": score,
        "first_person_matches": unique_matches,
        "first_person_count": len(matches),
    }


# ──────── Citation Counting ────────

# U.S. Reports: "561 U. S. 1301" or "561 U.S. 1301"
_US_REPORTS_RE = re.compile(r"\d{1,3}\s+U\.\s*S\.\s+\d+")
# Federal Reporter: "970 F. 3d 392" or "145 F. 4th 39"
_FED_REPORTER_RE = re.compile(r"\d{1,4}\s+F\.\s*(?:2d|3d|4th|Supp\.(?:\s*2d|\s*3d)?)\s+\d+")
# Statute citations: "28 U. S. C. §1491"
_STATUTE_RE = re.compile(r"\d+\s+U\.\s*S\.\s*C\.\s*§\s*\d+")


def count_citations(text: str) -> dict:
    """
    Count legal citations in text.

    Returns:
        {
            "citation_count": total,
            "us_reports_count": int,
            "fed_reporter_count": int,
            "statute_count": int,
        }
    """
    us = len(_US_REPORTS_RE.findall(text))
    fed = len(_FED_REPORTER_RE.findall(text))
    stat = len(_STATUTE_RE.findall(text))
    return {
        "citation_count": us + fed + stat,
        "us_reports_count": us,
        "fed_reporter_count": fed,
        "statute_count": stat,
    }


# ──────── Opinion Type Normalization ────────

_TYPE_MAP = {
    "010combined": "combined",
    "020lead": "majority",
    "030concurrence": "concurrence",
    "040dissent": "dissent",
    "050addendum": "addendum",
}


def clean_opinion_type(raw_type: str) -> str:
    """Normalize CourtListener opinion type code."""
    return _TYPE_MAP.get(raw_type, raw_type)


# ──────── Principles Dictionary Pre-Filter ────────

def load_principles_dictionary(dict_path: Path) -> list[str]:
    """Load principles dictionary for pre-filtering."""
    if not dict_path.exists():
        logger.warning(f"Principles dictionary not found: {dict_path}")
        return []

    terms = []
    for line in dict_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(line.lower())

    logger.info(f"Loaded {len(terms)} principles terms from {dict_path}")
    return terms


def find_dictionary_matches(text: str, terms: list[str]) -> list[str]:
    """Find which dictionary terms appear in text (case-insensitive)."""
    lower_text = text.lower()
    return [t for t in terms if t in lower_text]


# ──────── Aggregate Mechanical Features ────────

def extract_mechanical_features(
    segment_text: str,
    first_person_patterns: list[re.Pattern],
    principles_terms: list[str],
) -> dict:
    """
    Extract all mechanical features for a single segment.

    Returns dict with:
        first_person_reflection, first_person_matches, first_person_count,
        citation_count, us_reports_count, fed_reporter_count, statute_count,
        dictionary_matches (for principles_invoked pre-filter)
    """
    fp = detect_first_person_reflection(segment_text, first_person_patterns)
    cites = count_citations(segment_text)
    dict_matches = find_dictionary_matches(segment_text, principles_terms)

    return {
        **fp,
        **cites,
        "dictionary_matches": dict_matches,
    }
