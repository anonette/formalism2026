"""
Text cleaning module.

Strips boilerplate, normalises whitespace, extracts intro_text,
computes text_hash and word_count.
"""

import hashlib
import re
import logging
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# ────────────────  boilerplate patterns  ────────────────

_CITE_AS_RE = re.compile(
    r"^\s*Cite as:\s*\d+\s+U\.\s*S\.\s*____?\s*\(\d{4}\)\s*\d*\s*$",
    re.MULTILINE,
)
_SUPREME_HEADER_RE = re.compile(
    r"^SUPREME COURT OF THE UNITED STATES\s*$", re.MULTILINE
)
_DOCKET_LINE_RE = re.compile(r"^\s*No\.\s+\S+\s*$", re.MULTILINE)
_UNDERLINE_RE = re.compile(r"^\s*_{5,}\s*$", re.MULTILINE)
_FORM_FEED_RE = re.compile(r"\f")
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,3}\s*$", re.MULTILINE)
_REPORTER_NOTE_RE = re.compile(
    r"^\s*\(Slip Opinion\)\s*$", re.MULTILINE | re.IGNORECASE
)
_FRONT_MATTER_MARKERS = [
    r"PRELIMINARY PRINT",
    r"PRELIMINARY PRINT VERSION",
    r"REPORTER'?S NOTE",
    r"COMPARE RESULTS",
    r"COMPARISON RESULTS",
]
_HEADER_START_RE = re.compile(
    r"^\s*(?:Opinion of|PER CURIAM|Per Curiam|(?:CHIEF\s+)?JUSTICE\s+[A-Z]{3,}"
    r"|[A-Z]{4,},\s*(?:C\.\s*)?J\.)",
    re.MULTILINE,
)
_MULTIPLE_BLANK_RE = re.compile(r"\n{3,}")
_LEADING_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)


def strip_front_matter(text: str) -> str:
    """
    Remove preliminary-print/reporter's-note blocks that precede the first header.
    This keeps coverage focused on opinion content rather than publication boilerplate.
    """
    if not text:
        return text

    header_match = _HEADER_START_RE.search(text)
    if not header_match:
        return text

    prefix = text[:header_match.start()]
    for marker in _FRONT_MATTER_MARKERS:
        if re.search(marker, prefix, flags=re.IGNORECASE):
            return text[header_match.start():]

    return text


def strip_html(html_text: str) -> str:
    """Remove HTML tags, keep text. Preserve paragraph breaks."""
    if not html_text:
        return ""
    soup = BeautifulSoup(html_text, "lxml")
    # Remove <pre> inline markers but keep content
    for tag in soup.find_all("pre", class_="inline"):
        tag.unwrap()
    # Remove citation span wrappers but keep content
    for tag in soup.find_all("span", class_="citation"):
        tag.unwrap()
    text = soup.get_text(separator="\n")
    return text


def choose_source_text(opinion: dict) -> tuple[str, str]:
    """
    Pick best available text source.
    Returns (text, source_field_used).
    Priority: html_with_citations > plain_text > html > html_columbia > html_lawbox
    """
    for field in [
        "html_with_citations",
        "plain_text",
        "html",
        "html_columbia",
        "html_lawbox",
    ]:
        raw = opinion.get(field, "")
        if raw and raw.strip():
            if field.startswith("html"):
                return strip_html(raw), field
            return raw, field
    return "", "none"


def clean_text(raw_text: str) -> str:
    """
    Apply boilerplate removal and normalization.
    Preserves legal symbols (§, ¶, em-dash, etc.).
    """
    t = raw_text
    t = _FORM_FEED_RE.sub("\n", t)
    t = strip_front_matter(t)
    t = _CITE_AS_RE.sub("", t)
    t = _SUPREME_HEADER_RE.sub("", t)
    t = _REPORTER_NOTE_RE.sub("", t)
    t = _PAGE_NUMBER_RE.sub("", t)
    t = _UNDERLINE_RE.sub("", t)
    t = _LEADING_TRAILING_WS.sub("", t)
    t = _MULTIPLE_BLANK_RE.sub("\n\n", t)
    t = t.strip()
    return t


def compute_text_hash(text: str) -> str:
    """SHA-256 hash of cleaned text for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    """Simple whitespace-based word count."""
    return len(text.split())


def extract_intro_text(cleaned_text: str, max_words: int = 1000) -> str:
    """
    Extract the introductory portion of an opinion segment.
    Takes the first `max_words` words, trying to stop at a sentence boundary.
    
    Default increased to 1000 words to capture more context for LLM analysis.
    """
    words = cleaned_text.split()
    if len(words) <= max_words:
        return cleaned_text

    # Take max_words words, then try to find the last sentence end
    candidate = " ".join(words[:max_words])
    # Find last sentence-ending punctuation
    last_period = max(candidate.rfind(". "), candidate.rfind(".\n"))
    if last_period > len(candidate) * 0.5:
        return candidate[: last_period + 1]
    return candidate


def is_intro_full_text(intro_text: str, full_text: str, max_words: int = 1000) -> bool:
    """
    Check if intro_text is the entire full_text (not truncated).
    
    Returns True if the full text was short enough to fit entirely in intro.
    """
    return len(full_text.split()) <= max_words


def process_opinion_text(opinion: dict) -> dict:
    """
    Full text processing pipeline for a single opinion.

    Returns dict with:
        raw_text, cleaned_text, intro_text, text_hash,
        word_count, source_field_used
    """
    raw_text, source_field = choose_source_text(opinion)
    cleaned = clean_text(raw_text)
    intro = extract_intro_text(cleaned)
    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "intro_text": intro,
        "text_hash": compute_text_hash(cleaned),
        "word_count": word_count(cleaned),
        "source_field_used": source_field,
    }
