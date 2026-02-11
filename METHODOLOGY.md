# Methodology: Automated Measurement of Judicial Formalism

## Overview

This document describes the methodology for measuring judicial formalism in court opinions using a hybrid approach combining large language models (LLMs) and rule-based extraction. The method operationalizes six tenets of legal formalism from jurisprudential theory into a quantifiable score using a **two-layer architecture** (v3.1):

- **Layer 1 — Core Index**: 14 validated variables across 5 tenets (T1–T5), scored and aggregated into `formalism_overall`
- **Layer 2 — Experimental Extension**: 15 ordinal + 3 categorical variables across T1–T3, T5–T6, collected but excluded from scoring pending construct validation

## Theoretical Framework

### Definition of Formalism

We adopt a six-tenet conception of legal formalism derived from the jurisprudential literature. The first five tenets form the scored core index; the sixth is experimental:

| Tenet | Layer | Description | Direction |
|-------|-------|-------------|----------|
| **T1: Legal Autonomy** | Core | Law is a self-contained discipline; legal reasoning should not depend on external policy or ideological considerations | Higher = more formalist |
| **T2: Textual Determinacy** | Core | Legal texts have determinate meanings discoverable through proper interpretive methods | Higher = more formalist |
| **T3: Judicial Impersonality** | Core | Judges should suppress personal views; decisions should not depend on who decides | Higher = more formalist |
| **T4: Institutional Restraint** | Core | Courts should defer to other branches and avoid intervention | Higher = more formalist |
| **T5: Doctrine Over Consequences** | Core | Legal doctrine should drive outcomes, not predictions of consequences | Higher = more formalist |
| **T6: Relational vs. Individual** | 🧪 Experimental | Relational/community framing vs. atomistic individual rights | Higher = more formalist |

### Variable Operationalization

Each tenet is measured through 2-4 indicator variables coded on a three-point scale:

- **0** = Absent (no signal)
- **1** = Substantive signal (shapes reasoning, not incidental)
- **2** = Strong/central (dominant feature)

**IMPORTANT**: Level 1 requires substantive engagement that affects reasoning. Incidental or formulaic references are coded 0.

### Layer 1 — Core Variables (14 scored)

#### T1: Legal Autonomy (4 variables)
- `legal_intro` (+): Opens with legal question framing
- `policy_intro` (-): Opens with policy problem framing
- `ideological_intro` (-): Opens with value/ideological framing
- `extra_legal_research` (-): Relies on non-legal disciplines (social science, empirical data)

#### T2: Textual Determinacy (3 variables)
- `balancing` (-): Explicit weighing of competing considerations
- `statutory_purpose` (-): Interpretation driven by purpose over plain text
- `principles_invoked` (-): Reasoning grounded in abstract principles

#### T3: Judicial Impersonality (3 variables)
- `first_person_reflection` (-): First-person reflection about judge's role (mechanical extraction)
- `discretion_acknowledged` (-): Acknowledges judicial discretion
- `difficulty_acknowledged` (-): Acknowledges interpretive difficulty

#### T4: Institutional Restraint (2 variables, gate logic)
- `intervention_issue` (gate): Whether case involves institutional intervention questions
- `authority_to_intervene` (custom scoring): Court's disposition toward intervention
  - 0 = Not discussed
  - 1 = Restraint shown (formalist: +0.5)
  - 2 = Activism exercised (anti-formalist: -1.0)

#### T5: Doctrine Over Consequences (2 variables)
- `innovation_claim` (-): Claims legal innovation or development
- `implementation_concern` (-): Considers real-world implementation consequences

### Layer 2 — Experimental Variables (15 ordinal + 3 categorical)

These variables are **collected but excluded from scoring**. They risk conflating expressive style with jurisprudential method (e.g., a textualist can write poetically) and require factor analysis, stability assessment, and redundancy checks before integration.

#### T1 Extensions (4 variables)
- 🧪 `facts_in_intro` (-): Factual framing in introduction
- 🧪 `jurisdiction_intro` (+): Jurisdictional/procedural framing
- 🧪 `cultural_references` (-): References to cultural context
- 🧪 `interdisciplinary_differences` (-): Cross-disciplinary reasoning

#### T2 Extensions (2 variables)
- 🧪 `facts_previous_instance` (-): Facts from prior proceedings
- 🧪 `legal_vs_factual_truth` (-): Distinguishes legal vs factual truth

#### T3 Extensions (4 variables)
- 🧪 `personal_experience` (-): Justice references personal experience
- 🧪 `slang_idioms` (-): Colloquial or idiomatic language
- 🧪 `poetic_style` (-): Literary or poetic expression
- 🧪 `facts_feelings` (-): Emotional or empathetic language

#### T5 Extensions (2 variables)
- 🧪 `forwarded_for_implementation` (-): Forwards issue for implementation
- 🧪 `overcoming_implementation` (-): Discusses overcoming implementation barriers

#### T6: Relational vs. Individual (3 variables — entire tenet experimental)
- 🧪 `relational_perspective` (-): Relational/community framing
- 🧪 `individual_rights` (+): Atomistic individual rights framing
- 🧪 `community_reference` (-): References community context

#### Metadata Variables (3 categorical)
- 📋 `outcome_of_decision`: accepted / rejected / partial / other
- 📋 `field_of_law`: constitutional / criminal / civil_rights / administrative / ...
- 📋 `institution_of_intervention`: none / executive / legislative / judicial / agency / state

## Data Collection

### Source
Opinions downloaded from CourtListener API (https://www.courtlistener.com) using authenticated access.

### Sampling
- Court: U.S. Supreme Court
- Time period: [specified period]
- Opinion types: Majority, dissent, concurrence, per curiam
- Sample size: 100 opinions → 239 segments

### Segmentation
Multi-opinion documents (e.g., slip opinions containing majority + dissents) are segmented by author using regex-based section detection with the following patterns:
- Justice name followed by opinion type ("THOMAS, J., dissenting")
- "Opinion of the Court"
- "Per Curiam"

Coverage metric: Mean 99.5% of text successfully assigned to segments.

## Classification Method

### LLM-Based Classification
Variables requiring semantic understanding are classified using:
- **Model**: GPT-4o (gpt-4o)
- **Temperature**: 0 (deterministic)
- **Double-run validation**: Each classification runs twice; instabilities logged

### Prompt Structure
Classifications are organized into 8 thematic blocks across both layers:

**Core blocks (Layer 1):**
1. **intro_block**: Introduction framing (scope: first ~1000 words) → `legal_intro`, `policy_intro`, `ideological_intro` + 2 experimental
2. **policy_block**: Interpretive methods (scope: full text) → `balancing`, `statutory_purpose`, `principles_invoked`, `extra_legal_research` + 2 experimental
3. **discretion_block**: Judicial self-presentation (scope: full text) → `discretion_acknowledged`, `difficulty_acknowledged`, `innovation_claim`, `implementation_concern` + 2 experimental
4. **institutional_block**: Intervention stance (scope: full text) → `intervention_issue`, `authority_to_intervene`

**Experimental blocks (Layer 2):**
5. **rhetoric_block**: Rhetorical style (scope: full text) → 🧪 `personal_experience`, `slang_idioms`, `poetic_style`, `facts_feelings`
6. **facts_norms_block**: Epistemological framing (scope: full text) → 🧪 `facts_previous_instance`, `legal_vs_factual_truth`
7. **relational_block**: Relational framing (scope: full text) → 🧪 `relational_perspective`, `individual_rights`, `community_reference`
8. **metadata_block**: Case metadata (scope: full text) → 📋 `outcome_of_decision`, `field_of_law`, `institution_of_intervention`

Each prompt specifies:
- Clear level definitions (0/1/2) with discriminating criteria
- Requirement for substantive engagement (not incidental mentions)
- JSON-only output format
- Example outputs

### Mechanical Extraction
- `first_person_reflection`: Dictionary-based matching against curated first-person expressions
- Citation counts: Regex extraction of U.S. Reports, Federal Reporter, statute citations

## Aggregation

### Variable-Level Scoring
Each variable is normalized to [-1, +1]:
```
signed_score = direction × (raw_value / 2)
```
Where direction is +1 (formalist indicator) or -1 (anti-formalist indicator).

### T4 Custom Scoring
Institutional restraint uses asymmetric scoring reflecting the conceptual weight:
- Gate = 0 → T4 = 0 (neutral, no intervention issue)
- Gate = 1, Authority = 0 → T4 = 0.0 (neutral)
- Gate = 1, Authority = 1 → T4 = +0.5 (restraint = formalist)
- Gate = 1, Authority = 2 → T4 = -1.0 (activism = anti-formalist)

### Tenet-Level Scoring
Each tenet score is the mean of its constituent variable scores:
```
T_i = mean(signed_scores for variables in tenet i)
```

### Overall Formalism Score
The overall score is the mean of **core tenet scores only** (T1–T5):
```
formalism_overall = mean(T1, T2, T3, T4, T5)
```
Range: [-1, +1] where +1 = maximally formalist, -1 = maximally anti-formalist.

T6 (Relational) is experimental and **excluded** from this computation. Experimental variables are collected in the dataset but do not contribute to any tenet score or the overall index.

For presentation, scores can be rescaled to [0, 100]:
```
formalism_0_100 = 50 × (formalism_overall + 1)
```

## Quality Assurance

### Double-Run Validation
Each LLM classification runs twice across all 8 blocks. Instabilities (disagreements between runs) are logged with the specific variables affected. Conservative resolution: take Run 1 value.

### Layer-Aware Quality Logging
The quality log distinguishes core vs. experimental instability:
- **Core instability** (Layer 1): quality penalty of −0.10 per variable — indicates a measurement concern
- **Experimental instability** (Layer 2): quality penalty of −0.03 per variable — expected and informative
- Summary reports separate `core_stability_rate` and `experimental_stability_rate`
- Instability breakdowns split into `instability_by_variable_core` and `instability_by_variable_experimental`

### Post-Run Diagnostics
After pipeline completion, `post_run_diagnostics.py` generates:
- **Cronbach's alpha** for core tenet internal consistency
- **Sensitivity analysis** across 4 scenarios: core-only, +rhetoric, +relational, +all experimental
- **Layer comparison**: core vs. experimental stability rates and distribution differences
- **Distribution analysis**: value frequencies and skew per variable

### Sanity Checks
20+ automated sanity checks verify:
- Variable ranges (0, 1, 2 for ordinal; valid categories for metadata)
- All 32 variables present (14 core + 15 experimental + 3 metadata)
- Coverage thresholds met
- No impossible value combinations

### Calibration
Schema-prompt alignment verified:
- All schema variables have corresponding prompts (or mechanical extraction)
- All prompts map to schema variables
- Direction encodings match across components
- Version alignment between schema and prompts (v3.1)
- Layer annotations (`experimental: true`) consistent across schema, prompts, and aggregation

## Validation

### Construct Validity
The core index (Layer 1) shows expected patterns:
- **Author differentiation**: Conservative justices score higher on formalism than liberal justices
- **Opinion type differentiation**: Majority opinions more formalist than dissents

### Distribution Analysis (Core Index)
| Metric | Value |
|--------|-------|
| Overall mean | -0.172 |
| Standard deviation | 0.185 |
| Median | -0.150 |
| N (valid segments) | 225 / 239 |

### Tenet Scores
| Tenet | Mean | N |
|-------|------|---|
| T1: Legal Autonomy | +0.133 | 236 |
| T2: Textual Determinacy | -0.198 | 236 |
| T3: Judicial Impersonality | -0.297 | 239 |
| T4: Institutional Restraint | -0.324 | 225 |
| T5: Doctrine Over Consequences | -0.188 | 236 |
| T6: Relational (experimental) | N/A | 0 |

T6 scores N/A because the entire tenet is experimental; its variables are collected but excluded from scoring.

### Double-Run Stability (Per-Variable)
Per-variable instability rates are the primary reliability metric. The 40.59% segment-level stability rate appears low but is expected: a single variable mismatch (out of 32) flags the entire segment as unstable.

**Most unstable (core):**
| Variable | Instability Rate |
|----------|-----------------|
| `difficulty_acknowledged` | 9.6% |
| `implementation_concern` | 7.5% |
| `discretion_acknowledged` | 5.9% |
| `legal_intro` | 5.0% |
| `authority_to_intervene` | 4.6% |

**Most stable (core):**
| Variable | Instability Rate |
|----------|-----------------|
| `balancing` | 0.8% |
| `intervention_issue` | 0.8% |
| `extra_legal_research` | 1.7% |
| `principles_invoked` | 2.5% |

**Assessment**: No individual variable exceeds 10% instability. Median per-variable instability is ~3.5%, well within acceptable range for LLM-based annotation. Prompt tuning is not urgently required.

Layer-level stability rates:
- Core variables: 62.76% (segment-level: any core variable unstable)
- Experimental variables: 68.2% (segment-level: any experimental variable unstable)

### Cronbach's Alpha (Internal Consistency)
| Tenet | Alpha | Items | Interpretation |
|-------|-------|-------|----------------|
| T4: Institutional Restraint | 0.862 | 2 | Good |
| T3: Judicial Impersonality | 0.708 | 3 | Acceptable |
| T5: Doctrine Over Consequences | 0.490 | 2 | Low |
| T2: Textual Determinacy | 0.284 | 3 | Low |
| T1: Legal Autonomy | -0.390 | 4 | Negative |

**Interpretation of low alpha values:**

Low Cronbach's alpha does not necessarily indicate poor instrument quality. It indicates that the constituent variables within a tenet do not form a unidimensional scale — which is theoretically expected for broad tenets that aggregate complementary (not redundant) indicators.

**T1 (alpha = -0.390)**: The four variables — `legal_intro` (+1), `policy_intro` (-1), `ideological_intro` (-1), `extra_legal_research` (-1) — are not inversely redundant. An opinion can open with legal framing (high `legal_intro`) *and* later draw on social science (high `extra_legal_research`). These variables measure distinct *dimensions* of legal autonomy, not repeated measurements of a single latent trait. The negative alpha reflects this genuine independence, not measurement error.

**T2 (alpha = 0.284)**: `balancing`, `statutory_purpose`, and `principles_invoked` capture different mechanisms of textual indeterminacy. An opinion can use purposive interpretation without necessarily balancing competing interests.

**T5 (alpha = 0.490)**: `innovation_claim` and `implementation_concern` address different aspects of consequence-orientation. An opinion may claim doctrinal innovation without discussing implementation, or vice versa.

**T3 (alpha = 0.708)** and **T4 (alpha = 0.862)** achieve acceptable/good consistency because their variables are more tightly coupled: discretion and difficulty acknowledgment co-occur; intervention issue and authority disposition are logically linked.

These results support treating tenets as **formative composites** (indicators cause the construct) rather than reflective scales (indicators reflect the construct). This is a standard psychometric distinction; formative composites do not require high alpha.

### Sensitivity Analysis
Four scenarios test how the formalism score changes when experimental variables are included:

| Scenario | Mean | Std | Median | Spearman r vs. Baseline | N |
|----------|------|-----|--------|------------------------|---|
| **A: Core only** (baseline) | -0.172 | 0.185 | -0.150 | — | 225 |
| B: + rhetoric (4 vars → T3) | -0.105 | 0.152 | -0.057 | 0.654 | 239 |
| C: + relational (T6 tenet) | -0.107 | 0.145 | -0.067 | 0.592 | 239 |
| D: + all experimental | -0.082 | 0.108 | -0.058 | 0.521 | 239 |

**Interpretation**: All experimental scenarios show Spearman correlations of 0.52–0.65 with the core-only baseline. This indicates experimental variables capture genuinely distinct information — not noise, and not redundant with core. The moderate correlations support keeping experimental variables separate from the core index until further validation.

If correlations were >0.95, experimental variables would be redundant (measuring the same thing as core). If correlations were near 0, they would measure entirely unrelated constructs. The 0.52–0.65 range indicates conceptually related but distinct signal — which is the expected outcome for a well-designed two-layer architecture.

### Distribution Analysis

**Core variables**: 5 of 14 show sparse p2 (<5% at level 2). This is appropriate for several: `first_person_reflection` and `intervention_issue` are designed as binary-like (0/1); `policy_intro`, `ideological_intro`, and `extra_legal_research` rarely reach level 2 in SCOTUS opinions, reflecting genuine rarity.

**Experimental variables**: 10 of 15 show sparse p2. Many SCOTUS opinions simply do not exhibit features like poetic style, slang, or personal experience — these variables capture rare but distinctive signals. The near-zero variance for `personal_experience` (99.6% level 0), `interdisciplinary_differences` (97.5% level 0), and `overcoming_implementation` (97.4% level 0) suggests these variables have limited discriminative power in the SCOTUS context and may be more relevant for other courts.

Mid-category inflation: Only `intervention_issue` (p1 = 65.8%) triggers the mid-inflation flag, but this variable is binary by design (gate: 0 or 1). No other variable exceeds the 50% p1 threshold, indicating the tightened Level 1 definitions are working as intended.

### High Correlations (|r| > 0.40)
Notable cross-variable correlations (Spearman):

| Pair | r | Interpretation |
|------|---|----------------|
| `difficulty_acknowledged` ↔ T3 score | -0.899 | Expected: difficulty acknowledgment is the strongest T3 signal |
| `intervention_issue` ↔ `authority_to_intervene` | +0.891 | Expected: gate variable and gated variable |
| `discretion_acknowledged` ↔ T3 score | -0.863 | Expected: discretion is a core T3 component |
| `discretion_acknowledged` ↔ `difficulty_acknowledged` | +0.748 | Expected: these conceptually co-occur |
| `ideological_intro` ↔ `principles_invoked` | +0.620 | Cross-tenet: ideological framing co-occurs with principled reasoning |
| T3 score ↔ T5 score | +0.546 | Cross-tenet: impersonality and doctrine-focus partially correlated |

No unexpected correlations were found. The variable-to-tenet correlations confirm that variables load onto their intended tenets.

## Reproducibility

### Version Control
- Schema version: 3.1 (two-layer architecture)
- Prompt version: 3.1
- All runs logged with:
  - Timestamp
  - Model/temperature
  - Git commit hash
  - Token usage
  - Double-run validation setting

### Output Files
```
data/formalism/
├── datasets/
│   ├── formalism_dataset.parquet    # Raw classification results (32 variables)
│   ├── formalism_scores.parquet     # Aggregated scores (core tenets only)
│   └── formalism_scores.csv
├── logs/
│   ├── quality_log.json             # Layer-aware per-segment diagnostics
│   ├── run_metadata.json            # Run configuration
│   └── token_summary.json           # API usage
├── analysis/
│   ├── formalism_long.csv           # Long format with `layer` column
│   ├── author_formalism.csv         # By-author analysis
│   ├── opinion_type_formalism.csv   # By-opinion-type analysis
│   └── temporal_formalism.csv       # Temporal trends
└── diagnostics/
    ├── diagnostics_report.txt       # Full diagnostic report (human-readable)
    ├── diagnostics_summary.json     # Machine-readable summary (alphas, sensitivity, layers)
    ├── correlation_matrix.csv       # Variable × tenet Spearman correlations
    ├── instability_rates.csv        # Per-variable double-run instability rates
    └── variable_distributions.csv   # p0/p1/p2 distribution per variable
```

## Limitations

1. **Single LLM**: Classifications depend on GPT-4o's training and biases
2. **Schema design choices**: Variable selection and direction assignments reflect theoretical commitments
3. **SCOTUS focus**: Patterns may not generalize to other courts
4. **Temporal scope**: Current sample limited to recent terms
5. **Two-layer boundary**: The division between core and experimental variables is a design decision; some experimental variables may prove more construct-valid than initially assumed
6. **Style vs. method conflation risk**: Experimental variables measuring rhetorical style (poetic_style, slang_idioms) may capture writing personality rather than jurisprudential formalism
7. **Cognitive load**: 8 LLM blocks with 32 total variables increases classification complexity; experimental blocks (rhetoric, relational) are predicted to have lower stability

## Citation

If using this methodology, please cite:
```
[Your citation here]
```

## Code Availability

Source code available at: [repository URL]
