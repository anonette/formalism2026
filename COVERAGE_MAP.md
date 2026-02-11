# Framework Coverage Map

## Research Framework → Pipeline Implementation (v3.1 — Two-Layer Architecture)

This document maps every variable from the original research instrument ("Identifying Indicators for Legal Formalism and Deviation") to the pipeline's current implementation status.

### Two-Layer Architecture

The pipeline separates variables into two layers following construct-validity principles:

- **Layer 1 — Core Index** (14 scored variables, 5 tenets): The validated formalism instrument.
  These variables produce `T1`–`T5` tenet scores and `formalism_overall`.
- **Layer 2 — Experimental Extension** (15 ordinal + 3 categorical, collected but NOT scored):
  These variables are collected by the LLM but deliberately excluded from tenet scoring
  until validated via factor analysis, Cronbach's alpha, and stability testing.
  Experimental variables address constructs where **rhetorical style ≠ jurisprudential method**
  (e.g., a justice can write poetically while being strictly textualist).

**Legend:**
- ✅ **Covered (core)** — scored in the Formalism Core Index
- 🧪 **Covered (experimental)** — collected but excluded from tenet scoring pending validation
- ⚠️ **Partial** — captured indirectly or with reduced granularity
- ❌ **Not covered** — not currently in the pipeline

---

## Section A: Characteristics of the Decision

These are **metadata variables** about each opinion/case, not formalism indicators.

| # | Original Variable | Status | Pipeline Column(s) | Notes |
|---|---|---|---|---|
| 1 | Serial number | ✅ | `segment_id`, `opinion_id`, `cluster_id` | Segment-level ID, CourtListener opinion ID, and case (cluster) ID |
| 2 | Date of the decision | ✅ | `date_filed` | From CourtListener cluster API enrichment (Step 1) |
| 3 | Number of judges | ✅ | `number_of_judges` | Counted from unique named authors per cluster (Step 4c) |
| 4 | Number of reasoned opinions | ✅ | `n_authored_opinions_in_case` | Count of segments per cluster (Step 4b) |
| 5 | Number of minority opinions | ✅ | `minority_opinion_count` | Count of dissent/concurrence_dissent/dissent_partial segments per cluster (Step 4d) |
| 6 | Purpose of the decision | ✅ | `segment_type` | Detected per segment: `majority`, `concurrence`, `dissent`, `per_curiam`, etc. |
| 7 | Outcome of the decision | ✅ | `outcome_of_decision` | LLM-classified categorical: accepted/rejected/partial/other (metadata_block) |
| 8 | Citation count (in other decisions) | ⚠️ | `citation_count`, `us_reports_count`, `fed_reporter_count`, `statute_count` | Outbound citations only. Inbound would require CourtListener's cited-by API |
| 9 | Name of the judge | ✅ | `author_name`, `author_id` | Extracted from segmentation headers and CourtListener author URLs |
| 10 | Type of decision | ⚠️ | `opinion_type_clean`, `raw_type` | CourtListener type codes. Not equivalent to Israeli court categories |
| 11 | Specific field of the decision | ✅ | `field_of_law` | LLM-classified categorical: constitutional/criminal/civil_rights/administrative/etc. (metadata_block) |

### Characteristics Summary

| Status | Count |
|---|---|
| ✅ Covered | 9 |
| ⚠️ Partial | 2 (citation direction, decision type) |
| ❌ Not covered | 1 (inbound citations) |

---

## Section B: Indicators for Tenets of Formalism

The pipeline implements **32 schema variables** organized into **6 tenets** plus metadata:
- **Layer 1 (Core):** 14 variables (13 scored + 1 gate) across T1–T5 → `formalism_overall`
- **Layer 2 (Experimental):** 15 ordinal variables across T1–T3, T5–T6 → collected only
- **Metadata:** 3 categorical variables → informational, not scored

### Tenet 1: Introductory Framing → Pipeline Tenet T1 (Legal Autonomy)

| Original Variable | Status | Pipeline Variable | Tenet | Method | Scale | Notes |
|---|---|---|---|---|---|---|
| Legal intro: opens with legal question? | ✅ | `legal_intro` | T1 | LLM (intro block) | 0/1/2 | Direction: +1 (formalist) |
| Policy intro: presented as policy? | ✅ | `policy_intro` | T1 | LLM (intro block) | 0/1/2 | Direction: -1 |
| Ideological: value choice issue? | ✅ | `ideological_intro` | T1 | LLM (intro block) | 0/1/2 | Direction: -1 |
| Non-legal sources: opens with external quote? | ✅ | `extra_legal_research` | T1 | LLM (policy block) | 0/1/2 | Direction: -1 |
| Facts-norms: opens with facts? | 🧪 | `facts_in_intro` | T1 | LLM (intro block) | 0/1/2 | EXPERIMENTAL |
| Facts: facts in first paragraph? | 🧪 | `facts_in_intro` | T1 | LLM | 0/1/2 | Merged with facts-norms above |
| Authority: opens with jurisdiction? | 🧪 | `jurisdiction_intro` | T1 | LLM (intro block) | 0/1/2 | EXPERIMENTAL |

### Tenet 2: Reliance on Extra-Legal Arguments → Merged into T1

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Extra-legal research (economics, sociology) | ✅ | `extra_legal_research` | T1 | LLM | Already covered in T1 |
| Cultural: common knowledge / cultural understandings | 🧪 | `cultural_references` | T1 | LLM (policy block) | EXPERIMENTAL |

### Tenet 3: Reliance on Policy Arguments and Legal Principles → Pipeline Tenet T2 (Textual Determinacy)

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Purpose: statutory purpose? | ✅ | `statutory_purpose` | T2 | LLM (policy block) | Direction: -1 |
| Principles: equality, freedom, etc.? | ✅ | `principles_invoked` | T2 | LLM + dictionary | |
| Balancing: balancing of principles/rights? | ✅ | `balancing` | T2 | LLM (policy block) | Direction: -1 |
| Policy: social purposes? | ⚠️ | `policy_intro` + `statutory_purpose` | T1/T2 | LLM | Partially via multiple variables |

### Tenet 4: Impartiality and Impersonality → Pipeline Tenet T3 (Judicial Impersonality)

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| First person: "I think," "I believe" | ✅ | `first_person_reflection` | T3 | Mechanical (regex) | |

### Tenet 5: Judicial Discretion and Choice → Pipeline Tenet T3

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Difficulty: reference to difficulty? | ✅ | `difficulty_acknowledged` | T3 | LLM | Direction: -1 |
| Discretion: product of discretion? | ✅ | `discretion_acknowledged` | T3 | LLM | Direction: -1 |

### Tenet 6: Relationship Between Facts and Norms → NEW in v3.0

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Description of facts | ⚠️ | `facts_in_intro` + `facts_feelings` | T1/T3 | LLM | Partially via multiple vars |
| Feelings of parties in fact description | 🧪 | `facts_feelings` | T3 | LLM (rhetoric block) | EXPERIMENTAL |
| Facts from previous instances | 🧪 | `facts_previous_instance` | T2 | LLM (facts_norms block) | EXPERIMENTAL |
| Legal truth vs. factual truth distinction | 🧪 | `legal_vs_factual_truth` | T2 | LLM (facts_norms block) | EXPERIMENTAL |

### Tenet 7: Professional Legal Rhetoric → NEW in v3.0

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Personal experience from judge's life | 🧪 | `personal_experience` | T3 | LLM (rhetoric block) | EXPERIMENTAL |
| Popular culture references | 🧪 | `cultural_references` | T1 | LLM (policy block) | EXPERIMENTAL |
| Slang or popular idioms | 🧪 | `slang_idioms` | T3 | LLM (rhetoric block) | EXPERIMENTAL |
| Poetic/divergent style | 🧪 | `poetic_style` | T3 | LLM (rhetoric block) | EXPERIMENTAL |

### Tenet 8: Institutional Boundaries and Politics → Pipeline Tenet T4

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Intervention issue raised? | ✅ | `intervention_issue` | T4 | LLM | Gate variable (0/1) |
| Institution of intervention | ✅ | `institution_of_intervention` | meta | LLM (metadata block) | Categorical (NEW v3.0) |
| Authority to intervene? | ✅ | `authority_to_intervene` | T4 | LLM | Custom scoring |

### Tenet 9: Rationalism and Inner Logic → Pipeline Tenet T5

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Departure from current norms? | ✅ | `innovation_claim` | T5 | LLM | Direction: -1 |
| Innovative / boundary-breaking? | ✅ | `innovation_claim` | T5 | LLM | Merged with departure |

### Tenet 10: Law in the Books and Law in Action → Pipeline Tenet T5

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Difficulty of implementation? | ✅ | `implementation_concern` | T5 | LLM | Direction: -1 |
| Forwarded for implementation? | 🧪 | `forwarded_for_implementation` | T5 | LLM (discretion block) | EXPERIMENTAL |
| Overcoming implementation hurdles? | 🧪 | `overcoming_implementation` | T5 | LLM (discretion block) | EXPERIMENTAL |

### Tenet 11: Relational Perspective vs. Individualism → Pipeline Tenet T6 (NEW)

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Relationship between parties? | 🧪 | `relational_perspective` | T6 | LLM (relational block) | EXPERIMENTAL (entire T6 experimental) |
| Rights applied to individuals? | 🧪 | `individual_rights` | T6 | LLM (relational block) | EXPERIMENTAL |
| Reference to community? | 🧪 | `community_reference` | T6 | LLM (relational block) | EXPERIMENTAL |

### Tenet 12: Law as a Separate Science → Merged into T1

| Original Variable | Status | Pipeline Variable | Tenet | Method | Notes |
|---|---|---|---|---|---|
| Reference to other disciplines? | ✅ | `extra_legal_research` | T1 | LLM | |
| Differences between scientific and legal? | 🧪 | `interdisciplinary_differences` | T1 | LLM (policy block) | EXPERIMENTAL |

---

## Coverage Summary

### By Original Tenet

| Original Tenet | Pipeline Tenet | Coverage |
|---|---|---|
| 1. Introductory Framing | T1 Legal Autonomy | **7/7** ✅ |
| 2. Extra-Legal Arguments | T1 Legal Autonomy | **2/2** ✅ |
| 3. Policy & Principles | T2 Textual Determinacy | **3/4** (policy partial) |
| 4. Impartiality | T3 Judicial Impersonality | **1/1** ✅ |
| 5. Judicial Discretion | T3 Judicial Impersonality | **2/2** ✅ |
| 6. Facts and Norms | T2/T3 | **3/4** (description partial) |
| 7. Professional Rhetoric | T3 + T1 | **4/4** ✅ |
| 8. Institutional Boundaries | T4 Institutional Restraint | **3/3** ✅ |
| 9. Rationalism | T5 Doctrine over Consequences | **2/2** ✅ |
| 10. Implementation | T5 Doctrine over Consequences | **3/3** ✅ |
| 11. Relational vs. Individual | T6 Relational | **3/3** ✅ |
| 12. Law as Separate Science | T1 Legal Autonomy | **2/2** ✅ |

### Overall Variable Coverage

| Category | Core | Experimental | Partial | Not Covered | Total |
|---|---|---|---|---|---|
| **Decision Characteristics** (metadata) | 9 | 0 | 2 | 1 | 12 |
| **Formalism Indicators** (coding vars) | 14 | 18 | 2 | 1 | 35 |
| **Total** | **23** | **18** | **4** | **2** | **47** |

> **Note:** 14 core variables produce the Formalism Core Index (`formalism_overall`).
> 15 ordinal + 3 categorical experimental variables are collected but excluded from scoring
> pending validation. They are available in `formalism_long.csv` with `layer=experimental`.

### v2.1 → v3.1 Changes

All v3.0 variables retained, restructured into two-layer architecture (v3.1).

| Added in v3.0 | Block | Tenet | Type | Layer |
|---|---|---|---|---|
| `facts_in_intro` | intro_block | T1 | ordinal | experimental |
| `jurisdiction_intro` | intro_block | T1 | ordinal | experimental |
| `cultural_references` | policy_block | T1 | ordinal | experimental |
| `interdisciplinary_differences` | policy_block | T1 | ordinal | experimental |
| `personal_experience` | rhetoric_block | T3 | ordinal | experimental |
| `slang_idioms` | rhetoric_block | T3 | ordinal | experimental |
| `poetic_style` | rhetoric_block | T3 | ordinal | experimental |
| `facts_feelings` | rhetoric_block | T3 | ordinal | experimental |
| `facts_previous_instance` | facts_norms_block | T2 | ordinal | experimental |
| `legal_vs_factual_truth` | facts_norms_block | T2 | ordinal | experimental |
| `forwarded_for_implementation` | discretion_block | T5 | ordinal | experimental |
| `overcoming_implementation` | discretion_block | T5 | ordinal | experimental |
| `relational_perspective` | relational_block | T6 | ordinal | experimental |
| `individual_rights` | relational_block | T6 | ordinal | experimental |
| `community_reference` | relational_block | T6 | ordinal | experimental |
| `outcome_of_decision` | metadata_block | — | categorical | metadata |
| `field_of_law` | metadata_block | — | categorical | metadata |
| `institution_of_intervention` | metadata_block | — | categorical | metadata |
| `minority_opinion_count` | pipeline | — | derived | core |

**v3.1 architectural change:** All 15 new ordinal variables marked `experimental: true`
with `aggregation_role: experimental`. They are collected by the LLM but excluded from
tenet scoring and `formalism_overall`. The core 14-variable instrument is unchanged.

---

## Architecture: Original 12 Tenets → Pipeline 6 Tenets (Two-Layer)

```
Original Framework (12 tenets)           Pipeline (6 tenets)
─────────────────────────────           ──────────────────────
                                        LAYER 1 — CORE (scored)
1. Introductory Framing       ──┐
2. Extra-Legal Arguments       ──┤──→  T1: Legal Autonomy (4 core + 4 experimental)
12. Law as Separate Science    ──┘
                                │
3. Policy & Principles         ──┐
6. Facts and Norms (partial)   ──┤──→  T2: Textual Determinacy (3 core + 2 experimental)
                                │
4. Impartiality                ──┐
5. Judicial Discretion         ──┤──→  T3: Judicial Impersonality (3 core + 4 experimental)
7. Professional Rhetoric       ──┘
                                │
8. Institutional Boundaries    ──┤──→  T4: Institutional Restraint (1 gate + 1 core)
                                │
9. Rationalism                 ──┐
10. Implementation             ──┤──→  T5: Doctrine over Consequences (2 core + 2 experimental)
                                │
                                        LAYER 2 — EXPERIMENTAL (collected, not scored)
11. Relational vs. Individual  ──┤──→  T6: Relational (3 experimental) ← ENTIRE TENET EXPERIMENTAL
```

### Formalism Core Index (Layer 1)

The `formalism_overall` score is computed as the mean of T1–T5 tenet scores,
each computed from the **14 core variables** only. This preserves the validated
instrument from v2.1 while collecting additional data for future validation.

### Experimental Extension (Layer 2)

The 15 experimental ordinal variables + 3 categorical metadata variables are:
- Collected by the LLM during classification
- Included in the raw dataset and long-format output (`layer=experimental`)
- **Excluded** from tenet scores and `formalism_overall`
- Available for factor analysis, correlation studies, and construct validation

### Not Covered (1 item)

| Item | Reason |
|---|---|
| Inbound citation count | Requires CourtListener's cited-by API (separate data source) |
