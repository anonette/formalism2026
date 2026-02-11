# Formalism Extraction Pipeline — Implementation Plan v3.4

## Overview

Analyze existing SCOTUS opinion JSONs in `data/raw_opinions/`. Extract 14 frozen rhetorical
variables using mechanical rules and deterministic LLM classification via gpt-4o. Split combined
opinions into authored segments. Store raw variables only — no tenet indices. Prompts and schemas
in external YAML configs. Full testing, logging, and validation framework. Analysis-ready outputs
in multiple formats.

**Unit of analysis:** authored opinion segment (per Michal's 2016 codebook).

---

## Step 1: Load Raw Opinions

- Read all JSONs from `data/raw_opinions/`.
- Build base table with: `opinion_id`, `cluster_id`, `author`, `joined_by`, `per_curiam`, `type`,
  `court`, `date_filed` (parsed to ISO `YYYY-MM-DD`, NULL if unparseable), `citation`, `text`
  (prefer `plain_text`, fallback to `html_with_citations` with HTML stripped),
  `citation_count` = `len(opinions_cited)`.
- Every field read via `.get()` with NULL fallback. Never crash on a missing key.
- Scan all unique `type` values; warn on any unmapped codes (mapped as `"unknown"`).
- Deduplicate: scan for duplicate `opinion_id` values on load; warn and keep first occurrence.

## Step 2: Clean Text

- Strip "Cite as" headers, reporter notes, form-feed characters, page numbers.
- Normalize whitespace.
- Preserve legal symbols: `§`, `¶`, em-dashes, curly quotes. Normalize encoding to UTF-8 but
  do not strip content characters.
- Store `cleaned_text`.
- Compute `text_hash` = SHA-256 of `cleaned_text` for change detection.
- Compute `word_count` of `cleaned_text`.

## Step 3: Deterministic Segmentation (`010combined` Records)

### Detection

- Detect justice headers via regex:
  - `^JUSTICE [A-Z]+`
  - `^CHIEF JUSTICE [A-Z]+`
  - `GORSUCH, J.` (and similar `LASTNAME, J.`)
  - `Opinion of the Court by X`
  - `Justice X delivered`
  - With `, concurring` / `, dissenting` suffixes.
  - Case-insensitive variants included.

### Expected Count (Text-Based Only)

- `expected_segment_count` derived purely from text: count of header markers near line starts
  plus count of "concurring"/"dissenting" markers. No reliance on `joined_by`.

### Validation

- Each segment must have 300+ words and author name at top.
- If segmentation produces invalid fragments, discard and log failure; keep original record
  with `segmented_flag: 0` and quality warning.

### Segment Type Derivation

- "delivered the opinion of the Court" → majority
- "concurring" → concurrence
- "dissenting" → dissent
- None of the above → majority with `majority_assumed_flag: 1` (logged explicitly)

### Identifiers

- `segment_id` = `{opinion_id}_{author_lastname}`
- `cluster_id` preserved across segments.

### Confidence Scoring

Segmentation log stores: `n_headers_detected`, `n_valid_segments`,
`coverage_ratio` (chars in valid segments / total chars), `weak_header_count`,
`majority_assumed_count`.

| Level    | Criteria                                                                                   |
|----------|--------------------------------------------------------------------------------------------|
| `high`   | `n_valid_segments` >= 2, equals `n_headers_detected`, `coverage_ratio` >= 0.90             |
| `medium` | `n_valid_segments` >= 2, but `coverage_ratio` < 0.90 or count mismatch                    |
| `low`    | `n_valid_segments` < 2 or `coverage_ratio` < 0.50                                         |

### Suspect Flagging

`segmentation_suspect: 1` if any of:
- Confidence is `low`
- `coverage_ratio` < 0.80 (even if medium)
- `n_valid_segments` differs from `n_headers_detected` by more than 1

### Logging

Write `logs/segmentation_log.json`:
- `original_opinion_id`, `detected_segments`, `detected_authors`, `detected_types`,
  `segment_boundaries` (char offsets), `n_headers_detected`, `n_valid_segments`,
  `coverage_ratio`, `weak_header_count`, `majority_assumed_count`,
  `segmentation_confidence`, `segmentation_method_version`.

### Post-Split

- Non-combined records pass through with `segmented_flag: 0`.
- Recompute `word_count` and `text_hash` per segment after splitting.

## Step 4: Create Intro Segment

- `intro_text` = first 1000 words of `cleaned_text` per segment.
- If segment is under 1000 words, `intro_text` equals full segment.
  Add `intro_is_full_text: 1` flag.

## Step 5: Compute Mechanical Variables

| Variable                  | Method                                                                                       |
|---------------------------|----------------------------------------------------------------------------------------------|
| `first_person_reflection` | Quote-aware regex: strip `"..."`, `'...'`, suppress indented lines (4+ spaces) and `>` lines, then match "I think", "in my view", "I believe", "I would", "my opinion". |
| `number_of_judges`        | `1 + len(joined_by)`                                                                        |
| `citation_count`          | `len(opinions_cited)` from raw JSON                                                         |
| `opinion_type_clean`      | Frozen mapping (see below). For segmented records, `segment_type` overrides.                 |

### Type Mapping (Frozen)

| Raw Code       | Label         |
|----------------|---------------|
| `010combined`  | combined      |
| `020lead`      | majority      |
| `030concurrence` | concurrence |
| `040dissent`   | dissent       |
| `050addendum`  | addendum      |
| Unknown        | `"unknown"` + warning |

## Step 6: LLM Classification (4 Grouped Sub-Blocks)

### Global Settings

- Model: `gpt-4o`
- Temperature: `0`
- Seed: `42`
- Response format: JSON only
- Double-run validation: `true`
- Async mode: `true` (default), sync fallback via config flag
- Rate limit: 5 req/s

### System Message (Frozen, Versioned)

> You are a legal coding assistant classifying judicial opinions according to a predefined
> jurisprudential coding scheme. Return only valid JSON. Do not explain. Do not add commentary.

### Sub-Blocks

Variable ordering within each block is frozen in `prompts.yaml`. Do not shuffle between runs.

**Intro block** (uses `intro_text`):
1. `legal_intro`
2. `policy_intro`
3. `ideological_intro`

**Policy block** (uses `cleaned_text`):
1. `balancing`
2. `statutory_purpose`
3. `principles_invoked` (with `{dictionary_matches}` injected from `dictionaries/US/principles.txt`)
4. `extra_legal_research`

**Discretion block** (uses `cleaned_text`):
1. `discretion_acknowledged`
2. `difficulty_acknowledged`
3. `innovation_claim`
4. `implementation_concern`

**Institutional block** (uses `cleaned_text`):
1. `intervention_issue`
2. `authority_to_intervene` (with 0/1/2 label definitions inline)

### Dictionary Logic for `principles_invoked`

Dictionary provides boolean pre-filter signal. Signal passed as context in prompt
(e.g., "Dictionary matches found: equality, dignity"). LLM always makes final decision.

## Step 7: LLM Schema Validator

Per block:
- Validate returned keys match expected set exactly.
- Validate types are integers (not strings).
- Validate `authority_to_intervene` ∈ {0, 1, 2}.
- Validate all others ∈ {0, 1}.
- String values like `"0"` rejected (not silently cast).
- Invalid responses → NULL with reason logged.

## Step 8: Stability Check

- Double-run each block (both runs use same seed).
- Disagreement → affected variables set to NULL with reason logged.
- Per-block stability flags:
  - `intro_block_stable`
  - `policy_block_stable`
  - `discretion_block_stable`
  - `institutional_block_stable`

## Step 9: Failure Handling

- Invalid JSON, missing keys, type errors, or double-run conflicts → affected variables NULL,
  reason logged in `quality_flags`.
- Pipeline never crashes entire batch.

## Step 10: Retry and Rate Limit

- Exponential backoff on API errors, max 3 retries per call.
- Rate limit: 5 req/s.
- Permanent failure → block variables NULL, error logged.

## Step 11: Token Logging

- `input_token_count` and `output_token_count` per call from OpenAI usage object.
- Stored in raw archive and quality log.

## Step 12: Archive Raw LLM Responses

Save per segment per block under `llm_raw/{segment_id}/`.

## Step 13: Write Primary Dataset

Output in both formats:
- `datasets/formalism_structured_dataset.parquet`
- `datasets/formalism_structured_dataset.csv`

### Columns

| Category          | Columns                                                                                    |
|-------------------|--------------------------------------------------------------------------------------------|
| Identifiers       | `opinion_id`, `segment_id`, `cluster_id`                                                   |
| Segment metadata  | `segment_author`, `segment_type`                                                           |
| Jurisdiction      | `jurisdiction` ("US"), `language` ("en")                                                   |
| Case metadata     | `court`, `date_filed`, `citation`                                                          |
| Core variables    | `legal_intro`, `policy_intro`, `ideological_intro`, `balancing`, `statutory_purpose`, `principles_invoked`, `discretion_acknowledged`, `difficulty_acknowledged`, `intervention_issue`, `authority_to_intervene`, `extra_legal_research`, `first_person_reflection`, `innovation_claim`, `implementation_concern` |
| Bonus columns     | `number_of_judges`, `opinion_type_clean`, `citation_count`, `word_count`                   |
| Integrity         | `text_hash`, `intro_is_full_text`                                                          |
| Segmentation      | `segmented_flag`, `segmentation_suspect`, `majority_assumed_flag`                          |
| Stability         | `intro_block_stable`, `policy_block_stable`, `discretion_block_stable`, `institutional_block_stable` |
| Versioning        | `prompt_version`, `schema_version`, `model_name`, `seed`, `run_timestamp`                  |
| Quality           | `quality_flags`                                                                            |

## Step 14: Write Analysis-Ready Outputs

- `datasets/formalism_long.csv` — melted: `segment_id`, `variable_name`, `value`,
  `segment_type`, `author`. For faceted visualizations.
- `datasets/summaries/variable_distributions.csv` — per-variable: count, % of 1s, % NULL,
  % unstable.
- `datasets/summaries/by_segment_type.csv` — variable means grouped by `segment_type`.
- `datasets/summaries/by_author.csv` — variable means grouped by `segment_author`.
- `datasets/summaries/by_cluster.csv` — per-case: segments, types, majority/dissent divergence.
- `datasets/summaries/stability_report.csv` — per-block instability rates, token stats, timing.
- `datasets/summaries/variable_correlation.csv` — pairwise correlation between 14 variables.

## Step 15: Write Metadata Snapshot

`logs/metadata_snapshot.json`:
- `n_raw_opinions`, `n_combined_records`, `n_successfully_segmented`,
  `n_segmentation_fallback`, `n_total_segments`, `model_name`, `seed`,
  `prompt_version`, `schema_version`, `run_timestamp`, `pipeline_duration_seconds`.

---

## Testing

### T1: Golden Set

Hand-code 5 opinions on all 14 variables. Store as `evaluation/golden_set.json`.
Auto-compare after every run. Persist comparison as `evaluation/golden_set_report.json`
with: per-variable agreement rate, overall agreement, confusion summary, timestamp,
prompt_version used.

### T2: Segmentation Unit Tests

Test cases for 3–4 known combined opinions. Assert segment count, authors, types.
Run before every full pipeline execution.

### T3: Prompt Regression Tests

After any prompt edit, re-run on golden set and diff against previous results.
More than 1 variable flip on same opinion → investigate.

### T4: Edge Cases

- Opinion with no `plain_text` (HTML-only fallback).
- Opinion with empty `joined_by`.
- Very short concurrence (~300 words).
- Heavy quoting of other justices (regex false positive check).
- Non-combined record mentioning other justices (must NOT split).
- Missing `opinions_cited` field.
- Missing `date_filed`.

### T5: Type Scan

First-run scan of all `type` values; warn on unmapped codes.

### T6: Deduplication Check

Warn on duplicate `opinion_id` values at load time.

---

## Logging

### L1: Three-Tier Architecture

| Log                        | Purpose                                                        |
|----------------------------|----------------------------------------------------------------|
| `logs/pipeline.log`        | Timestamped INFO/WARNING/ERROR. Opinions processed/skipped/failed. |
| `logs/quality_log.json`    | Per-opinion structured quality: stability, NULLs, tokens, timing. |
| `llm_raw/`                 | Raw API response archive per segment per block.                |

### L2: NULL Reasons

Every NULL gets an explicit reason: instability, invalid JSON, missing key, type error,
API failure, or segmentation failure.

### L3: Wall-Clock Time

Per opinion. 60+ seconds flagged as potential retry-loop hang.

### L4: Text Hash Comparison

On re-run, warn if any `text_hash` differs from previous run.

---

## Run Strategy

### R1: Batch in Waves

5 opinions (including 1 combined) → inspect → 20 → inspect → rest.

### R2: Idempotent Re-Runs

Skip processed opinions (check `llm_raw/{segment_id}/` exists).
Crash at opinion #47 doesn't redo 1–46.

### R3: Dry-Run Mode

`--dry-run` runs everything except LLM calls. Validates loading, cleaning,
segmentation, mechanical variables for free.

### R4: Async Default

Async API calls within 5 req/s limit (~3 min for full corpus).
Sync fallback via config.

---

## Post-Run Validation

### V1: Sanity Checks

- Flag for review if all 14 = 0 AND blocks stable AND `word_count` > 5000.
- Hard fail if all 14 = 1.
- `authority_to_intervene` must be 0 when `intervention_issue` is 0.
- `segmented_flag: 1` → `segment_type` != NULL.
- No duplicate `segment_id`.

### V2: Distribution Report

Per-variable: % of 1s, % NULL, % unstable.
- \>90% one value → prompt miscalibration warning.
- \>15% instability → prompt tightening warning.

### V3: Golden Set Comparison

Auto-diff against ground truth. Persist as `evaluation/golden_set_report.json`.

### V4: Run-Over-Run Diff

Utility to compare two parquet files, diff on `segment_id`, report changed cells.
Output: `evaluation/run_diff_report.json`.

---

## Output Structure
