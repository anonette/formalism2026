# Formalism Extraction Pipeline

Automated classification of judicial formalism in US Supreme Court opinions using LLM-based content analysis, double-run validation, and structured aggregation.

## Project Overview

This pipeline operationalizes a jurisprudential coding scheme based on Michal's 2016 Formalism Codebook. It classifies judicial opinions on **32 variables** (14 core + 15 experimental + 3 metadata) across **6 theoretical tenets** using a **two-layer architecture**, producing segment-level and case-level formalism scores suitable for empirical legal research.

### Two-Layer Architecture (v3.1)

| Layer | Variables | Purpose |
|-------|-----------|---------|
| **Layer 1 — Core Index** | 14 ordinal vars across T1–T5 | Scored → tenet means → `formalism_overall` |
| **Layer 2 — Experimental** | 15 ordinal + 3 categorical across T1–T3, T5–T6 | Collected but **excluded** from scoring; awaits construct validation |

### Research Goal

> Annotate 100 diverse US high court decisions across five core formalism tenets, assessing both strength and directionality, while collecting experimental extensions for future validation.

This is achieved through:
- **Automated LLM classification** (GPT-4o, temperature 0) with double-run stability validation
- **Ordinal strength scale** (0=absent, 1=substantive, 2=strong/central)
- **Direction encoding** (+1=formalist, −1=anti-formalist)
- **Per-justice segmentation** of combined opinions into individually-authored segments
- **Two-layer aggregation**: core variables → tenet scores → `formalism_overall`; experimental variables collected but excluded
- **Structured quality logging** with layer-aware diagnostics, run-over-run drift detection, and regression test suites
- **Post-run diagnostics**: Cronbach's alpha, sensitivity analysis (4 scenarios), layer comparison

---

## Data Flow: End to End

```
CourtListener API
       │
       ▼
  data/raw_opinions/<id>.json          ← raw combined opinion (all justices)
       │                                  field: plain_text or html_with_citations
       │
       ▼  choose_source_text() + clean_text()
       │                               ← strips page numbers, headers, boilerplate
       │
       ▼  segment_opinion()            ← regex: "Opinion of NAME, J." / "NAME, J., dissenting" / "Per Curiam"
       │
       ├── segment_0: author="Per Curiam",  segment_text="..."
       ├── segment_1: author="Barrett",     segment_text="..."   (her concurrence only)
       ├── segment_2: author="Gorsuch",     segment_text="..."   (his dissent only)
       └── ...
              │
              ├── cleaned_text  = per-justice full text      (sent to 7 of 8 LLM blocks)
              └── intro_text    = first ~1000 words          (sent to intro_block)
                    │
                    ▼  classify_segment(intro_text, cleaned_text, dictionary_matches)
                    │
                    │  ── LAYER 1 (CORE) ──
                    ├── intro_block:         intro_text    → legal_intro, policy_intro, ideological_intro + 2 experimental
                    ├── policy_block:        cleaned_text  → balancing, statutory_purpose, principles_invoked, extra_legal_research + 2 experimental
                    ├── discretion_block:    cleaned_text  → discretion_acknowledged, difficulty_acknowledged, innovation_claim, implementation_concern + 2 experimental
                    ├── institutional_block: cleaned_text  → intervention_issue (gate), authority_to_intervene
                    │
                    │  ── LAYER 2 (EXPERIMENTAL) ──
                    ├── rhetoric_block:      cleaned_text  → 🧪 personal_experience, slang_idioms, poetic_style, facts_feelings
                    ├── facts_norms_block:   cleaned_text  → 🧪 facts_previous_instance, legal_vs_factual_truth
                    ├── relational_block:    cleaned_text  → 🧪 relational_perspective, individual_rights, community_reference
                    └── metadata_block:      cleaned_text  → 📋 outcome_of_decision, field_of_law, institution_of_intervention
                          │
                          ▼  Double-run validation → stability check → merge conflicts to NULL
                          │
                          ▼  aggregation.py → core tenet scores (T1–T5) → overall formalism score
                          │  (experimental variables collected but excluded from scoring)
                          │
                          ▼  formalism_dataset.parquet + formalism_scores.parquet
                          │
                          ▼  post_run_diagnostics.py → Cronbach's α, sensitivity, layer comparison
```

### What the LLM Actually Reads

The GPT-4o model reads the **actual judicial writing** of each individual justice — not metadata or summaries. Each combined opinion is split at authorship headers, and the resulting per-justice text is sent to the LLM across 8 thematic blocks. The LLM returns integer scores (0/1/2) for ordinal variables and categorical labels for metadata variables, which are then directionally signed (core only) and aggregated.

---

## Theoretical Framework

### Six Tenets of Legal Formalism

| Tenet | Label | Layer | Description |
|-------|-------|-------|-------------|
| **T1** | Legal Autonomy | Core | Law as a self-contained, rule-bound system separate from politics and policy |
| **T2** | Textual Determinacy | Core | Rules have determinate meaning; interpretation is constrained, not open-ended |
| **T3** | Judicial Impersonality | Core | Judges apply law neutrally without injecting personal views or acknowledging interpretive choice |
| **T4** | Institutional Restraint | Core | Deference to coordinate branches and reluctance to intervene |
| **T5** | Doctrine over Consequences | Core | Outcomes follow from legal doctrine, not policy goals or practical effects |
| **T6** | Relational vs. Individual | 🧪 Experimental | Relational/community framing vs. atomistic individual rights |

### 14 Core Variables → 5 Tenets (Layer 1 — Scored)

```
T1 Legal Autonomy (4 vars):
  - legal_intro (+1)          → formalist: opens with legal question
  - policy_intro (-1)         → anti-formalist: frames as policy problem
  - ideological_intro (-1)    → anti-formalist: frames as value conflict
  - extra_legal_research (-1) → anti-formalist: relies on non-legal disciplines

T2 Textual Determinacy (3 vars):
  - balancing (-1)            → anti-formalist: weighs competing considerations
  - statutory_purpose (-1)    → anti-formalist: looks beyond statutory text
  - principles_invoked (-1)   → anti-formalist: invokes broad principles

T3 Judicial Impersonality (3 vars):
  - first_person_reflection (-1) → anti-formalist: subjective markers (mechanical)
  - discretion_acknowledged (-1) → anti-formalist: acknowledges interpretive choice
  - difficulty_acknowledged (-1) → anti-formalist: acknowledges difficulty

T4 Institutional Restraint (2 vars):
  - intervention_issue (0)    → gate: does opinion address institutional boundary?
  - authority_to_intervene    → custom: L1=+0.5, L2=-1.0 (conditional on gate)

T5 Doctrine over Consequences (2 vars):
  - innovation_claim (-1)     → anti-formalist: doctrinal extension or overruling
  - implementation_concern (-1) → anti-formalist: discusses practical consequences
```

### 15 Experimental Variables (Layer 2 — Collected, Not Scored)

```
T1 extensions (4 vars):
  🧪 facts_in_intro (-1), jurisdiction_intro (+1),
     cultural_references (-1), interdisciplinary_differences (-1)

T2 extensions (2 vars):
  🧪 facts_previous_instance (-1), legal_vs_factual_truth (-1)

T3 extensions (4 vars):
  🧪 personal_experience (-1), slang_idioms (-1),
     poetic_style (-1), facts_feelings (-1)

T5 extensions (2 vars):
  🧪 forwarded_for_implementation (-1), overcoming_implementation (-1)

T6 Relational (3 vars — entire tenet experimental):
  🧪 relational_perspective (-1), individual_rights (+1),
     community_reference (-1)
```

### 3 Metadata Variables (Layer 2 — Categorical)

```
📋 outcome_of_decision:          accepted / rejected / partial / other
📋 field_of_law:                  constitutional / criminal / civil_rights / administrative / ...
📋 institution_of_intervention:   none / executive / legislative / judicial / agency / state
```

---

## Schema Design (v3.1)

### Two-Layer Architecture

```
Layer 1 — Core Index:         14 scored variables → T1–T5 → formalism_overall
Layer 2 — Experimental:       15 ordinal + 3 categorical → collected, awaits validation
```

Layer 2 variables are theoretically interesting but risk conflating expressive style with jurisprudential method (e.g., a textualist can write poetically). They require factor analysis, stability assessment, and redundancy checks before integration.

### Ordinal Strength Scale

```
0 = absent (no signal)
1 = substantive signal (shapes reasoning, not incidental)
2 = strong/central (key to the opinion's argument)
```

**IMPORTANT**: Level 1 requires substantive engagement that affects reasoning. Incidental or passing mentions are coded 0.

### Direction Encoding

```
+1 = presence indicates FORMALIST reasoning
-1 = presence indicates ANTI-FORMALIST reasoning
 0 = structural indicator (gate variable, not scored directly)
```

### Aggregation Roles

```
score        = included in tenet score computation (13 core ordinal vars)
gate         = structural indicator; enables other variables but not scored directly (intervention_issue)
experimental = collected but excluded from tenet scoring (15 experimental ordinal vars)
metadata     = categorical metadata; excluded from scoring (3 vars)
```

### Interval Scale Assumption

Ordinal values (0, 1, 2) are treated as interval scale for aggregation. Equal spacing is assumed between 0–1 and 1–2. This is a standard pragmatic assumption for Likert-type scales.

---

## Aggregation Formulas

### 1. Variable-Level Signed Score

For each variable `v` with value `x_v ∈ {0,1,2}` and direction `d_v ∈ {-1,+1,0}`:

```
n_v = x_v / 2           → normalize to [0, 1]
s_v = d_v × n_v         → signed score in [-1, +1]
```

**Interpretation:**
- `+1.0` = maximally formalist
- `0.0` = neutral/absent
- `-1.0` = maximally anti-formalist

### 2. Tenet Score

For tenet `T` with scoring variables `V_T`:

```
T_score = mean(s_v) for v ∈ V_T where s_v ≠ NULL
```

Range: `[-1, +1]`

### 3. T4 Custom Scoring

T4 uses a gate + custom scoring model:

```
If intervention_issue = 0: T4_score = 0 (neutral, not missing)
If intervention_issue ≥ 1: T4_score = custom_score(authority_to_intervene)
  where L1 → +0.5 (partial deference), L2 → -1.0 (full override)
```

### 4. Overall Formalism Score (Core Tenets Only)

```
Formalism_overall = mean(T_score) for T1–T5 (core tenets only)
```

T6 (Relational) is experimental and **excluded** from this computation.

Optional 0-100 scale:
```
Formalism_0_100 = 50 × (Formalism_overall + 1)
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    FORMALISM EXTRACTION PIPELINE                    │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Step 1 — INGESTION & ENRICHMENT                                    │
│     ├── download_scotus_100_v4.py → data/raw_opinions/*.json        │
│     └── cluster_enrichment.py → date_filed, case_name, docket       │
│                                                                     │
│  Step 2 — TEXT PROCESSING                                           │
│     └── text_cleaning.py                                            │
│         ├── choose_source_text() → selects best text field          │
│         ├── clean_text() → strips boilerplate                       │
│         └── extract_intro_text(max_words=1000) → intro for LLM     │
│                                                                     │
│  Step 3 — SEGMENTATION                                              │
│     └── segmentation.py → per-justice opinion segments              │
│         ├── "Opinion of NAME, J." headers                           │
│         ├── "NAME, J., concurring/dissenting" headers               │
│         ├── "Per Curiam" headers                                    │
│         ├── majority_assumed_flag (single unknown segment)          │
│         └── intro_is_full_text flag (segment ≤ 1000 words)          │
│                                                                     │
│  Step 4 — MECHANICAL EXTRACTION                                     │
│     └── mechanical_extraction.py                                    │
│         ├── first_person_reflection (quote-aware regex)             │
│         ├── citation_count, us_reports, fed_reporter, statute       │
│         ├── dictionary_matches (principles dictionary)              │
│         ├── n_authored_opinions_in_case (segments per cluster)      │
│         └── number_of_judges (unique authors per cluster)           │
│                                                                     │
│  Step 5 — LLM CLASSIFICATION (8 blocks × 2 runs)                   │
│     └── llm_classification.py                                       │
│         ├── intro_block:       intro_text → 3 core + 2 experimental │
│         ├── policy_block:      cleaned_text → 4 core + 2 exper.     │
│         ├── discretion_block:  cleaned_text → 4 core + 2 exper.     │
│         ├── institutional_block: cleaned_text → 2 core              │
│         ├── rhetoric_block:    cleaned_text → 4 experimental        │
│         ├── facts_norms_block: cleaned_text → 2 experimental        │
│         ├── relational_block:  cleaned_text → 3 experimental        │
│         └── metadata_block:    cleaned_text → 3 categorical         │
│                                                                     │
│  Step 5b — QUALITY LOG                                              │
│     └── quality_log.py → logs/quality_log.json                      │
│         ├── per-segment: instability_vars, null_reasons, quality    │
│         └── summary: stability_rate, avg_quality_score              │
│                                                                     │
│  Step 6 — CLUSTER MERGE                                             │
│     └── date_filed, case_name, docket → each segment                │
│                                                                     │
│  Step 7 — SAVE DATASET                                              │
│     └── formalism_dataset.parquet + .csv                            │
│                                                                     │
│  Step 8 — AGGREGATION (core only)                                   │
│     └── aggregation.py → core tenet scores (T1–T5) → overall       │
│         └── formalism_scores.parquet + .csv                         │
│         note: experimental vars collected, T6 excluded              │
│                                                                     │
│  Step 9 — REPORTS & METADATA                                        │
│     ├── validation_reporting.py → sanity checks, distributions      │
│     └── run_metadata.json → schema version, git commit, tokens      │
│                                                                     │
│  Step 10 — POST-RUN DIAGNOSTICS                                     │
│     └── post_run_diagnostics.py                                     │
│         ├── Cronbach's alpha (core tenets)                          │
│         ├── Sensitivity analysis (4 scenarios)                      │
│         ├── Layer comparison (core vs experimental stability)       │
│         └── output/diagnostics/ → report, CSVs, JSON summary       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Output Dataset Schema

The pipeline produces a dataset with these columns (in order):

### Identifiers
| Column | Type | Description |
|--------|------|-------------|
| `segment_id` | str | Unique segment ID: `{opinion_id}_seg{N}` |
| `opinion_id` | int | CourtListener opinion ID |
| `cluster_id` | int | CourtListener cluster ID (groups opinions in same case) |
| `date_filed` | str | Case filing date (from CourtListener) |
| `case_name` | str | Case name (from CourtListener) |
| `docket` | str | Docket number |
| `author_name` | str | Justice name (e.g., "Roberts", "Gorsuch") |
| `author_id` | int | CourtListener person ID |
| `segment_type` | str | majority / concurrence / dissent / per_curiam / unsegmented |
| `opinion_type_clean` | str | Normalized opinion type |
| `raw_type` | str | Original CourtListener type (e.g., "010combined") |
| `is_per_curiam` | bool | Per curiam opinion flag |
| `per_curiam` | bool | Per curiam metadata from CourtListener |
| `confidence` | str | Segmentation confidence: high / medium / low |
| `n_authored_opinions_in_case` | int | Number of segments in same cluster |
| `number_of_judges` | int | Unique named authors in same cluster |

### Flags
| Column | Type | Description |
|--------|------|-------------|
| `majority_assumed_flag` | bool | True when segment type is assumed majority (no explicit header) |
| `intro_is_full_text` | bool | True when intro_text contains the entire segment (≤ 1000 words) |

### 14 Core Variables — Layer 1 (Scored)
| Column | Values | Method | Tenet | Dir | Description |
|--------|--------|--------|-------|-----|-------------|
| `legal_intro` | 0/1/2 | LLM | T1 | +1 | Opens with legal question |
| `policy_intro` | 0/1/2 | LLM | T1 | -1 | Frames issue as policy problem |
| `ideological_intro` | 0/1/2 | LLM | T1 | -1 | Frames as value conflict |
| `extra_legal_research` | 0/1/2 | LLM | T1 | -1 | Non-legal disciplines |
| `balancing` | 0/1/2 | LLM | T2 | -1 | Weighing competing considerations |
| `statutory_purpose` | 0/1/2 | LLM | T2 | -1 | Looks beyond statutory text |
| `principles_invoked` | 0/1/2 | LLM | T2 | -1 | Invokes broad principles |
| `first_person_reflection` | 0/1 | Mechanical | T3 | -1 | Subjective voice markers |
| `discretion_acknowledged` | 0/1/2 | LLM | T3 | -1 | Acknowledges interpretive choice |
| `difficulty_acknowledged` | 0/1/2 | LLM | T3 | -1 | Acknowledges analytical difficulty |
| `intervention_issue` | 0/1 | LLM | T4 | 0 | Gate: institutional boundary addressed? |
| `authority_to_intervene` | 0/1/2 | LLM | T4 | custom | Deference vs. override |
| `innovation_claim` | 0/1/2 | LLM | T5 | -1 | Doctrinal extension or overruling |
| `implementation_concern` | 0/1/2 | LLM | T5 | -1 | Discusses practical consequences |

### 15 Experimental Variables — Layer 2 (Collected, Not Scored) 🧪
| Column | Values | Tenet | Dir | Description |
|--------|--------|-------|-----|-------------|
| `facts_in_intro` | 0/1/2 | T1 | -1 | Factual framing in introduction |
| `jurisdiction_intro` | 0/1/2 | T1 | +1 | Jurisdictional/procedural framing |
| `cultural_references` | 0/1/2 | T1 | -1 | References to cultural context |
| `interdisciplinary_differences` | 0/1/2 | T1 | -1 | Cross-disciplinary reasoning |
| `facts_previous_instance` | 0/1/2 | T2 | -1 | Facts from prior proceedings |
| `legal_vs_factual_truth` | 0/1/2 | T2 | -1 | Distinguishes legal vs factual truth |
| `personal_experience` | 0/1/2 | T3 | -1 | Justice references personal experience |
| `slang_idioms` | 0/1/2 | T3 | -1 | Colloquial or idiomatic language |
| `poetic_style` | 0/1/2 | T3 | -1 | Literary or poetic expression |
| `facts_feelings` | 0/1/2 | T3 | -1 | Emotional or empathetic language |
| `forwarded_for_implementation` | 0/1/2 | T5 | -1 | Forwards issue for implementation |
| `overcoming_implementation` | 0/1/2 | T5 | -1 | Discusses overcoming implementation barriers |
| `relational_perspective` | 0/1/2 | T6 | -1 | Relational/community framing |
| `individual_rights` | 0/1/2 | T6 | +1 | Atomistic individual rights framing |
| `community_reference` | 0/1/2 | T6 | -1 | References community context |

### 3 Metadata Variables — Layer 2 (Categorical) 📋
| Column | Values | Description |
|--------|--------|-------------|
| `outcome_of_decision` | accepted/rejected/partial/other | Case outcome |
| `field_of_law` | constitutional/criminal/civil_rights/... | Legal domain |
| `institution_of_intervention` | none/executive/legislative/judicial/agency/state | Institutional target |

### Mechanical Diagnostics
| Column | Type | Description |
|--------|------|-------------|
| `first_person_count` | int | Raw count of first-person occurrences |
| `first_person_matches` | json | Matched first-person patterns |
| `citation_count` | int | Total citations |
| `us_reports_count` | int | US Reports citations |
| `fed_reporter_count` | int | Federal Reporter citations |
| `statute_count` | int | Statutory citations |
| `dictionary_matches` | json | Matched principles dictionary entries |

### Text Metadata
| Column | Type | Description |
|--------|------|-------------|
| `word_count` | int | Segment word count |
| `text_hash` | str | SHA-256 hash of cleaned text |
| `source_field_used` | str | Text field used (plain_text, html_with_citations, etc.) |

### Stability
| Column | Type | Description |
|--------|------|-------------|
| `_all_stable` | bool | True if all variables agreed across double runs |

---

## File Structure

```
LawAnnotation/
│
├── data/
│   ├── raw_opinions/                # Raw CourtListener JSON (100 opinions)
│   └── formalism/
│       ├── config/
│       │   ├── label_schema.yaml    # Variable definitions (v3.1, two-layer)
│       │   ├── prompts.yaml         # LLM prompt templates (v3.1, 8 blocks)
│       │   ├── pipeline_config.yaml # Global settings
│       │   └── dictionaries/        # First-person patterns, principles
│       ├── datasets/
│       │   ├── formalism_dataset.parquet  # Raw LLM output (per-segment)
│       │   └── formalism_scores.parquet   # Aggregated tenet + overall scores
│       ├── llm_raw/                 # Individual LLM responses (JSON per segment)
│       ├── logs/
│       │   ├── quality_log.json     # Per-segment quality diagnostics
│       │   ├── run_metadata.json    # Run metadata snapshot
│       │   └── token_summary.json   # Token usage summary
│       ├── analysis/                # Generated analysis CSVs
│       └── summaries/               # Run summaries
│
├── output/
│   └── diagnostics/
│       ├── diagnostics_report.txt       # Full diagnostic report
│       ├── diagnostics_summary.json     # Machine-readable summary
│       ├── correlation_matrix.csv       # Variable × tenet correlations
│       ├── instability_rates.csv        # Per-variable instability rates
│       └── variable_distributions.csv   # p0/p1/p2 per variable
│
├── ingestion/
│   ├── download_scotus_100_v4.py    # CourtListener API corpus builder
│   └── smoke_test.py               # API connectivity test
│
├── ── CORE PIPELINE ──
├── formalism_pipeline.py            # Main orchestrator (9 steps)
├── llm_classification.py            # GPT-4o async classifier
├── segmentation.py                  # Per-justice opinion splitting
├── text_cleaning.py                 # Text preprocessing + intro extraction
├── mechanical_extraction.py         # Regex-based feature extraction
├── aggregation.py                   # Tenet + overall score computation
├── schema_utils.py                  # Schema loading + validation helpers
├── cluster_enrichment.py            # CourtListener cluster metadata
├── validation_reporting.py          # Sanity checks + distribution reports
│
├── ── QUALITY ASSURANCE ──
├── quality_log.py                   # Structured per-segment quality log
├── run_diff.py                      # Run-over-run regression detection
├── calibration_check.py             # Schema↔prompt alignment checker
├── inflation_diagnostics.py         # Mid-category inflation detection
├── stability_analysis.py            # Double-run instability analysis
│
├── ── ANALYSIS ──
├── analysis_outputs.py              # Researcher-facing CSV exports
├── analysis_report.py               # Author/temporal/type analysis
├── improvement_report.py            # Improvement recommendations
├── check_results.py                 # Quick results summary
│
├── ── TESTS ──
├── tests/
│   ├── conftest.py                  # Pytest path setup
│   ├── test_segmentation.py         # 11 segmentation unit tests
│   ├── test_edge_cases.py           # 18 edge case tests
│   └── test_aggregation.py          # Aggregation math tests
│
├── ── DOCUMENTATION ──
├── README.md                        # This file
├── METHODOLOGY.md                   # Publication-ready methodology
└── COVERAGE_MAP.md                  # Variable → block → tenet mapping (two-layer)
```

---

## Modules Reference

### Core Pipeline

| Module | Description |
|--------|-------------|
| `formalism_pipeline.py` | Main orchestrator. Runs all 10 steps end to end. CLI: `--dry-run`, `--limit N`, `--skip-enrichment`, `--fresh` |
| `llm_classification.py` | Async GPT-4o classifier. Sends opinion text in 8 thematic blocks (4 core + 4 experimental/metadata), double-run validation, schema-validated JSON responses, token tracking |
| `segmentation.py` | Splits combined SCOTUS opinions at "Opinion of NAME, J." / "NAME, J., concurring" / "Per Curiam" headers. Assigns author, type, confidence |
| `text_cleaning.py` | Selects best text field, strips boilerplate, extracts intro (first 1000 words at sentence boundary), computes text hash |
| `mechanical_extraction.py` | Quote-aware first-person regex, citation counting (US Reports, Fed Reporter, statutes), principles dictionary matching |
| `aggregation.py` | Variable normalization → signed scores → tenet means → T4 custom scoring → overall formalism score. Core-only scoring (experimental excluded). Null-safe |
| `schema_utils.py` | Loads `label_schema.yaml`. Provides `get_frozen_vars()`, `get_core_vars()`, `get_experimental_vars()`, `get_metadata_vars()`, block schemas, validation rules |
| `cluster_enrichment.py` | Fetches case metadata (date_filed, case_name, docket) from CourtListener cluster API with rate limiting |

### Quality Assurance

| Module | Description |
|--------|-------------|
| `quality_log.py` | Per-segment diagnostics: `instability_vars`, `null_reasons`, `api_failures`, `token_usage`, composite `quality_score` (0–1). Writes `quality_log.json` |
| `run_diff.py` | Compares two pipeline runs. Detects variable changes, distribution shifts, stability changes, segmentation drift, tenet correlation changes. Outputs `run_diff_report.json` with STABLE / MINOR DRIFT / SIGNIFICANT DRIFT assessment |
| `calibration_check.py` | Verifies all schema variables have prompts, all prompt keys exist in schema, value ranges match, block assignments are consistent |
| `inflation_diagnostics.py` | Detects mid-category ("1") inflation: p1 > 0.50, weak polarization (p1 > p0+p2), overly strict Level 2 (p2 < 0.05). Audit trigger: p1 > 0.55 AND instability > 0.12 |
| `stability_analysis.py` | Analyzes variable instability between double runs from raw JSON files |

### Post-Run Diagnostics

| Module | Description |
|--------|-------------|
| `post_run_diagnostics.py` | Cronbach's alpha (core tenets), sensitivity analysis (4 scenarios: core-only, +rhetoric, +relational, +all experimental), layer comparison (core vs experimental stability), distribution analysis. Outputs to `output/diagnostics/` |

### Analysis

| Module | Description |
|--------|-------------|
| `analysis_outputs.py` | Generates: `formalism_long.csv` (one row per variable, with `layer` column), `by_author.csv`, `by_segment_type.csv`, `by_cluster.csv`, `variable_correlation.csv`. Core and experimental separated |
| `analysis_report.py` | Author/justice formalism rankings, temporal trends, opinion type comparisons, variance decomposition (between/within author) |
| `improvement_report.py` | Pipeline improvement recommendations based on distribution skew and threshold analysis |

### Tests

| Module | Tests | Description |
|--------|-------|-------------|
| `test_segmentation.py` | 11 | Empty text, no headers, Opinion of header, concurrence header, per curiam, multi-opinion, repeated header dedup, short segment, coverage ratio, segment ID format, word count |
| `test_edge_cases.py` | 18 | Short concurrences, one-sentence concurrence, statute-heavy text, long quotations, per curiam ± dissent, single-author, no-header fallback, 3-way split, plurality, first-person in quotes, high citation density, unicode, HTML entities, intro truncation, `is_intro_full_text` flag |
| `test_aggregation.py` | — | Verifies `normalize_ordinal`, signed scores, T4 gate/custom logic, tenet score computation |

---

## Configuration Files

### label_schema.yaml (v3.1)

Defines 32 variables (14 core + 15 experimental + 3 metadata) with:
- `name`: Variable identifier
- `tenet`: T1-T6 mapping
- `direction`: +1, -1, or 0
- `aggregation_role`: "score", "gate", "experimental", or "metadata"
- `experimental`: true/false (Layer 2 marker)
- `type`: ordinal, binary, or categorical
- `method`: llm or mechanical
- `labels`: Human-readable level descriptions

Tenets include `variables` (core) and `experimental_variables` (Layer 2) lists.

### prompts.yaml (v3.1)

Defines 8 LLM prompt blocks with:
- `scope`: intro_text or cleaned_text
- `expected_keys`: Variables in block
- `user_template`: Prompt with scale definitions and examples

### pipeline_config.yaml (v3.1)

Global settings:
- `model`: gpt-4o
- `temperature`: 0
- `double_run_validation`: true
- `rate_limit_per_second`: 5

---

## Usage

### Run Full Pipeline

```bash
python formalism_pipeline.py
```

### Options

```bash
python formalism_pipeline.py --dry-run          # Mechanical only, no LLM calls
python formalism_pipeline.py --limit 5          # Process first N opinions
python formalism_pipeline.py --skip-enrichment  # Skip CourtListener cluster fetch
python formalism_pipeline.py --fresh            # Clear llm_raw/ and re-run
```

### Run Aggregation Only

```bash
python aggregation.py \
  --input data/formalism/datasets/formalism_dataset.parquet \
  --output data/formalism/datasets/formalism_scores.parquet
```

### Run Analysis Exports

```bash
python analysis_outputs.py --input output/datasets/formalism_dataset.parquet
python analysis_report.py --input data/formalism/datasets/formalism_scores.parquet
```

### Run Quality Checks

```bash
python calibration_check.py               # Schema↔prompt alignment
python inflation_diagnostics.py           # Mid-category inflation
python run_diff.py --old run_A --new run_B  # Run-over-run comparison
python post_run_diagnostics.py            # Cronbach's alpha, sensitivity, layer comparison
```

### Run Tests

```bash
python -m pytest test_segmentation.py test_edge_cases.py test_aggregation.py -v
```

---

## Quality Assurance

### Double-Run Validation

Each LLM classification runs twice with temperature=0. If results disagree on any variable, that variable is set to NULL (instability). Stability rate is logged in `quality_log.json`.

### Quality Log (quality_log.json)

Per-segment structured diagnostics with layer-aware instability tracking:

```json
{
  "summary": {
    "n_segments": 239,
    "n_stable": 97,
    "stability_rate": 40.59,
    "avg_quality_score": 0.874,
    "instability_by_variable": {"difficulty_acknowledged": 23, "implementation_concern": 18, "...":  "..."},
    "instability_by_variable_core": {"difficulty_acknowledged": 23, "implementation_concern": 18},
    "instability_by_variable_experimental": {"individual_rights": 14, "jurisdiction_intro": 12},
    "core_stability_rate": 62.76,
    "experimental_stability_rate": 68.2,
    "null_reasons_summary": {"difficulty_acknowledged:instability": 23, "...":  "..."}
  },
  "segments": [...]
}
```

Note: The 40.59% segment-level stability rate reflects that *any* variable mismatch out of 32 flags the segment. Per-variable instability rates are all <10% (see Empirical Results below).

### Run-Over-Run Diff (run_diff.py)

Primary regression safeguard. Compares two pipeline runs and detects:
- Variable-level value changes (per segment)
- Distribution shifts (KL divergence)
- Stability rate changes
- Segmentation count changes
- Tenet correlation changes

Produces assessment: **STABLE**, **MINOR DRIFT**, or **SIGNIFICANT DRIFT**.

### Inflation Detection

After classification, check for mid-category inflation (over-assignment of "1"):

| Rule | Condition | Interpretation |
|------|-----------|----------------|
| A | p1 > 0.50 | Dominant mid-category |
| B | p1 > p0 + p2 | Weak polarization |
| C | p2 < 0.05 | Overly strict Level 2 |

Audit trigger: `p1 > 0.55 AND instability > 0.12`

### Healthy Distributions

```
p0 ≈ 0.40–0.60  (absent)
p1 ≈ 0.25–0.45  (moderate)
p2 ≈ 0.05–0.20  (strong)
```

---

## Empirical Results (100-Opinion Pilot, v3.1)

Results from the initial 100-opinion SCOTUS sample (239 segments). See `output/diagnostics/` for full data.

### Core Index Summary
| Metric | Value |
|--------|-------|
| Overall mean | -0.172 |
| Standard deviation | 0.185 |
| Median | -0.150 |
| Valid segments | 225 / 239 |

### Tenet Scores
| Tenet | Mean | N |
|-------|------|---|
| T1: Legal Autonomy | +0.133 | 236 |
| T2: Textual Determinacy | -0.198 | 236 |
| T3: Judicial Impersonality | -0.297 | 239 |
| T4: Institutional Restraint | -0.324 | 225 |
| T5: Doctrine Over Consequences | -0.188 | 236 |

### Cronbach's Alpha
| Tenet | Alpha | Interpretation |
|-------|-------|----------------|
| T4 | 0.862 | Good |
| T3 | 0.708 | Acceptable |
| T5 | 0.490 | Low (formative composite) |
| T2 | 0.284 | Low (formative composite) |
| T1 | -0.390 | N/A (complementary dimensions) |

Low alpha for T1, T2, T5 reflects that their constituent variables measure complementary dimensions of the tenet rather than redundant measures of a single trait. These tenets are formative composites where alpha is not an appropriate reliability metric. See METHODOLOGY.md for full discussion.

### Per-Variable Instability (Top 5)
| Variable | Rate |
|----------|------|
| `difficulty_acknowledged` | 9.6% |
| `implementation_concern` | 7.5% |
| `discretion_acknowledged` | 5.9% |
| `individual_rights` (exp.) | 5.9% |
| `legal_intro` | 5.0% |

All variables <10% instability. Prompt tuning not required.

### Sensitivity Analysis
| Scenario | Mean | Spearman r vs. Core |
|----------|------|--------------------|
| Core only (baseline) | -0.172 | — |
| + rhetoric (→T3) | -0.105 | 0.654 |
| + relational (T6) | -0.107 | 0.592 |
| + all experimental | -0.082 | 0.521 |

Experimental variables capture distinct (not redundant, not noise) signal. Moderate correlations (0.52–0.65) support keeping layers separate pending further validation.

---

## Theoretical Notes

### T3 Conflation

T3 (Judicial Impersonality) conflates:
- (a) Impersonal voice
- (b) Denial of discretion

Acknowledging difficulty could signal epistemic humility rather than anti-formalism. This is a defensible theoretical commitment but requires transparency.

### T5 Innovation Coding

- Level 0: Routine application or clarification of precedent (formalist)
- Level 1: Substantive doctrinal extension beyond routine (anti-formalist)
- Level 2: Explicit overruling or major change (strongly anti-formalist)

Both Level 1 and 2 are anti-formalist; they differ only in degree.

### T4 Gate Semantics

When intervention never arises (`intervention_issue=0`), the tenet is scored as neutral (0) rather than missing. This avoids penalizing opinions that don't discuss institutional boundaries.

---

## Decisions Log

| Decision | Rationale |
|----------|-----------|
| Two-layer architecture (v3.1) | 14→29 variables risks conceptual drift (rhetorical style ≠ jurisprudential method). Layer 1 scored for formalism index; Layer 2 collected for validation before integration |
| 14 core variables + 15 experimental + 3 metadata | Balanced core covering all five tenets; experimental extensions for rhetoric, epistemology, relational framing |
| 8 grouped LLM sub-blocks | 4 core + 4 experimental/metadata blocks; reduces API calls; maintains thematic coherence |
| T6 (Relational) experimental only | Entire tenet excluded from formalism_overall until construct validation |
| Experimental instability tracked separately | Core instability is a quality concern; experimental instability is expected/informative |
| gpt-4o, temp 0, seed 42, no word cap | Max determinism; full opinions within 128k context window |
| Combined records split, not filtered | Preserves authored opinion unit; filtering discards valid data |
| Text-based expected count, not metadata | `joined_by` unreliable for expected segment count; text markers are deterministic |
| Dictionary signal to LLM, not gate | LLM always decides; dictionary provides context signal only |
| Quote-aware regex for first-person | Prevents false positives from quoted speech of other justices |
| Ordinal scale (0/1/2) not binary | Captures strength/centrality; increases discriminative power |
| Direction encoding (+1/-1/0) | Enables signed aggregation; distinguishes formalist vs anti-formalist |
| Extraction separate from tenet aggregation | Preserves empirical layer; supports flexible tenet construction |
| External YAML configs | Inspectable, versioned, theory-driven operationalization |
| Jurisdiction + language columns now | Prevents schema break when scaling cross-jurisdiction |
| Frozen system prompt + variable ordering | Prevents subtle classification drift across runs |
| T4 gate logic (intervention_issue) | Structural indicator enables conditional scoring; neutral when absent |
| Tightened Level 1 definitions | Prevents mid-category inflation; incidental mentions coded 0 |
| Interval scale assumption documented | Transparent methodology for ordinal-to-interval aggregation |
| 1000-word intro (up from 500) | More context for intro_block LLM classification |
| `majority_assumed_flag` | Transparency when segment type is inferred rather than explicit |
| `intro_is_full_text` flag | Distinguishes truncated vs full-text intro analysis |
| `number_of_judges` column | Enables filtering by case complexity |
| Run-over-run diff utility | Primary regression safeguard without golden set |
| Structured quality_log.json | Per-segment diagnostics for internal validation |

---

## What This Pipeline Does NOT Do

- Compute embeddings
- Compute sentiment
- Summarize opinions
- Modify source text
- Perform manual gold-standard annotation (LLM classification only)

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-02 | Initial binary classification |
| 2.0 | 2026-02 | Ordinal scale, direction encoding, 5 tenets |
| 2.1 | 2026-02 | Tightened Level 1 definitions, T4 gate logic, innovation_claim fix |
| 2.2 | 2026-02 | 1000-word intro, number_of_judges, majority_assumed_flag, intro_is_full_text, quality_log.json, run_diff.py, analysis_outputs.py, test suites |
| 3.0 | 2026-02 | 15 new ordinal variables, 3 categorical metadata, T6 relational tenet, 8 LLM blocks |
| 3.1 | 2026-02 | Two-layer architecture: 14 core scored, 15 experimental collected but excluded from scoring. Post-run diagnostics (Cronbach's α, sensitivity analysis). Layer-aware logging. Intro scope drift fix |

---

## Dependencies

See `requirements.txt`:
- openai
- pandas
- pyarrow
- pyyaml
- aiohttp
- tiktoken
- python-dotenv
- beautifulsoup4

---

## License

Research use only. Based on Michal's 2016 Formalism Codebook.
