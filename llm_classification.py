"""
LLM classification module.

Sends opinion segments to OpenAI gpt-4o in 8 grouped sub-blocks.
Implements:
  - Async API calls with rate limiting
  - Double-run stability validation
  - Schema validation per block (ordinal + categorical)
  - Token logging
  - Raw response archiving to llm_raw/
"""

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# ──────── Schema Validation ────────

BLOCK_SCHEMAS_DEFAULT = {
    "intro_block": {
        "legal_intro": {0, 1, 2},
        "policy_intro": {0, 1, 2},
        "ideological_intro": {0, 1, 2},
        "facts_in_intro": {0, 1, 2},
        "jurisdiction_intro": {0, 1, 2},
    },
    "policy_block": {
        "balancing": {0, 1, 2},
        "statutory_purpose": {0, 1, 2},
        "principles_invoked": {0, 1, 2},
        "extra_legal_research": {0, 1, 2},
        "cultural_references": {0, 1, 2},
        "interdisciplinary_differences": {0, 1, 2},
    },
    "discretion_block": {
        "discretion_acknowledged": {0, 1, 2},
        "difficulty_acknowledged": {0, 1, 2},
        "innovation_claim": {0, 1, 2},
        "implementation_concern": {0, 1, 2},
        "forwarded_for_implementation": {0, 1, 2},
        "overcoming_implementation": {0, 1, 2},
    },
    "institutional_block": {
        "intervention_issue": {0, 1},
        "authority_to_intervene": {0, 1, 2},
    },
    "rhetoric_block": {
        "personal_experience": {0, 1, 2},
        "slang_idioms": {0, 1, 2},
        "poetic_style": {0, 1, 2},
        "facts_feelings": {0, 1, 2},
    },
    "facts_norms_block": {
        "facts_previous_instance": {0, 1, 2},
        "legal_vs_factual_truth": {0, 1, 2},
    },
    "relational_block": {
        "relational_perspective": {0, 1, 2},
        "individual_rights": {0, 1, 2},
        "community_reference": {0, 1, 2},
    },
    "metadata_block": {
        "outcome_of_decision": {"accepted", "rejected", "partial", "other"},
        "field_of_law": {"constitutional", "criminal", "civil_rights", "administrative",
                         "labor", "tax", "property", "contract", "tort", "corporate",
                         "family", "immigration", "environmental", "other"},
        "institution_of_intervention": {"none", "executive", "legislative", "judicial",
                                        "agency", "state"},
    },
}


def validate_block_response(
    block_name: str,
    response: dict,
    block_schemas: dict[str, dict[str, set[int]]],
) -> tuple[bool, list[str]]:
    """
    Validate an LLM response against the expected block schema.

    Returns (is_valid, list_of_errors).
    Supports both integer (ordinal) and string (categorical) value sets.
    """
    schema = block_schemas.get(block_name, {})
    errors = []

    for key, valid_values in schema.items():
        if key not in response:
            errors.append(f"Missing key: {key}")
            continue
        val = response[key]
        # Determine expected type from the valid values set
        expects_strings = all(isinstance(v, str) for v in valid_values)
        if expects_strings:
            if not isinstance(val, str):
                errors.append(f"Non-string value for {key}: {val!r}")
                continue
        else:
            if not isinstance(val, int):
                errors.append(f"Non-integer value for {key}: {val!r}")
                continue
        if val not in valid_values:
            errors.append(f"Invalid value for {key}: {val} (expected {valid_values})")

    extra_keys = set(response.keys()) - set(schema.keys())
    if extra_keys:
        errors.append(f"Extra keys: {extra_keys}")

    return len(errors) == 0, errors


# ──────── Rate Limiter ────────

class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, calls_per_second: float = 5.0):
        self.min_interval = 1.0 / calls_per_second
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def wait(self):
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                await asyncio.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


# ──────── LLM Client ────────

class FormalismClassifier:
    """
    Async LLM-based classifier for formalism variables.

    Sends 4 block-level prompts per opinion segment.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        temperature: float = 0,
        seed: int | None = None,
        max_tokens: int = 500,
        rate_limit_per_second: float = 5.0,
        max_retries: int = 3,
        double_run: bool = True,
        llm_raw_dir: Path | None = None,
        system_message: str = "",
        block_prompts: dict[str, dict] | None = None,
        block_schemas: dict[str, dict[str, set[int]]] | None = None,
        validate_json_schema: bool = True,
        request_timeout_seconds: int | None = None,
        validation_rules: dict[str, dict] | None = None,
    ):
        if request_timeout_seconds:
            self.client = AsyncOpenAI(api_key=api_key, timeout=request_timeout_seconds)
        else:
            self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.double_run = double_run
        self.llm_raw_dir = llm_raw_dir
        self.system_message = system_message
        self.block_prompts = block_prompts or {}
        self.block_schemas = block_schemas or BLOCK_SCHEMAS_DEFAULT
        self.validate_json_schema = validate_json_schema
        self.validation_rules = validation_rules or {}
        self.rate_limiter = RateLimiter(rate_limit_per_second)

        # Token accounting
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

        if self.llm_raw_dir:
            self.llm_raw_dir.mkdir(parents=True, exist_ok=True)

    async def _call_api(
        self,
        user_prompt: str,
        segment_id: str,
        block_name: str,
        run_idx: int = 1,
    ) -> tuple[dict, dict]:
        """
        Make a single API call with retries.

        Returns (parsed_response, metadata).
        """
        await self.rate_limiter.wait()

        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self.client.chat.completions.create(
                    **self._build_request_args(user_prompt),
                )

                raw_content = response.choices[0].message.content
                usage = response.usage

                # Token accounting
                self.total_prompt_tokens += usage.prompt_tokens
                self.total_completion_tokens += usage.completion_tokens
                self.total_calls += 1

                # Parse JSON
                parsed = json.loads(raw_content)

                metadata = {
                    "segment_id": segment_id,
                    "block": block_name,
                    "run": run_idx,
                    "attempt": attempt,
                    "model": self.model,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "finish_reason": response.choices[0].finish_reason,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

                # Archive raw response
                if self.llm_raw_dir:
                    fname = f"{segment_id}_{block_name}_run{run_idx}.json"
                    raw_path = self.llm_raw_dir / fname
                    raw_path.write_text(
                        json.dumps(
                            {"metadata": metadata, "raw_content": raw_content, "parsed": parsed},
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )

                return parsed, metadata

            except json.JSONDecodeError as e:
                last_error = f"JSON parse error: {e}"
                logger.warning(
                    f"[{segment_id}/{block_name}] Attempt {attempt}: {last_error}"
                )
            except Exception as e:
                last_error = str(e)
                logger.warning(
                    f"[{segment_id}/{block_name}] Attempt {attempt}: {last_error}"
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(2 ** attempt)

        logger.error(
            f"[{segment_id}/{block_name}] All {self.max_retries} attempts failed: {last_error}"
        )
        return {}, {"error": last_error, "segment_id": segment_id, "block": block_name}

    async def classify_block(
        self,
        block_name: str,
        segment_id: str,
        text: str,
        dictionary_matches: list[str] | None = None,
    ) -> dict:
        """
        Run a single block classification (with optional double-run).

        Returns merged result dict with:
            - classification values
            - _meta: {stable, run1_meta, run2_meta, validation_errors}
        """
        block_cfg = self.block_prompts.get(block_name, {})
        template = block_cfg.get("user_template", "")

        # Build user prompt
        format_vars = {"text": text}
        if "{dictionary_matches}" in template:
            matches_str = ", ".join(dictionary_matches or []) or "none found"
            format_vars["dictionary_matches"] = matches_str

        user_prompt = template.format(**format_vars)

        # Run 1
        result1, meta1 = await self._call_api(user_prompt, segment_id, block_name, 1)

        if not result1:
            return {
                "_meta": {
                    "stable": False,
                    "run1_meta": meta1,
                    "error": "Run 1 failed",
                }
            }

        # Validate run 1
        if self.validate_json_schema:
            valid1, errors1 = validate_block_response(
                block_name, result1, self.block_schemas
            )
        else:
            valid1, errors1 = True, []

        if self.validate_json_schema and not valid1:
            return self._null_block(block_name, {
                "stable": False,
                "run1_meta": meta1,
                "validation_errors": errors1,
                "invalid_schema": True,
            })

        if not self.double_run:
            result1 = self._apply_validation_rules(result1)
            return {
                **result1,
                "_meta": {
                    "stable": True,
                    "single_run": True,
                    "run1_meta": meta1,
                    "validation_errors": errors1,
                },
            }

        # Run 2 for stability check
        result2, meta2 = await self._call_api(user_prompt, segment_id, block_name, 2)

        if not result2:
            # Use run 1 result but flag instability
            result1 = self._apply_validation_rules(result1)
            return {
                **result1,
                "_meta": {
                    "stable": False,
                    "run1_meta": meta1,
                    "run2_meta": meta2,
                    "validation_errors": errors1,
                    "note": "Run 2 failed — using run 1",
                },
            }

        if self.validate_json_schema:
            valid2, errors2 = validate_block_response(
                block_name, result2, self.block_schemas
            )
            if not valid2:
                result1 = self._apply_validation_rules(result1)
                return {
                    **result1,
                    "_meta": {
                        "stable": False,
                        "run1_meta": meta1,
                        "run2_meta": meta2,
                        "validation_errors": errors2,
                        "note": "Run 2 invalid — using run 1",
                    },
                }

        # Compare runs
        schema_keys = list(self.block_schemas.get(block_name, {}) or result1.keys())
        mismatches = []
        for key in schema_keys:
            v1 = result1.get(key)
            v2 = result2.get(key)
            if v1 != v2:
                mismatches.append(
                    {"key": key, "run1": v1, "run2": v2}
                )

        stable = len(mismatches) == 0

        if not stable:
            logger.warning(
                f"[{segment_id}/{block_name}] Instability: {mismatches}"
            )

        final_result = {**result1}
        if mismatches:
            for mm in mismatches:
                final_result[mm["key"]] = None

        final_result = self._apply_validation_rules(final_result)

        return {
            **final_result,  # Use run 1 as canonical with nulls for conflicts
            "_meta": {
                "stable": stable,
                "mismatches": mismatches,
                "run1_meta": meta1,
                "run2_meta": meta2,
                "validation_errors": errors1,
            },
        }

    async def classify_segment(
        self,
        segment_id: str,
        intro_text: str,
        cleaned_text: str,
        dictionary_matches: list[str] | None = None,
    ) -> dict:
        """
        Classify a single opinion segment across all 8 blocks.

        Returns dict with all variables + metadata.
        """
        results = {}
        block_meta = {}

        # Block A: intro (uses intro_text)
        intro_result = await self.classify_block(
            "intro_block", segment_id, intro_text
        )
        block_meta["intro_block"] = intro_result.pop("_meta", {})
        results.update(intro_result)

        # Block C: policy (uses cleaned_text + dictionary)
        policy_result = await self.classify_block(
            "policy_block", segment_id, cleaned_text, dictionary_matches
        )
        block_meta["policy_block"] = policy_result.pop("_meta", {})
        results.update(policy_result)

        # Block E: discretion (uses cleaned_text)
        disc_result = await self.classify_block(
            "discretion_block", segment_id, cleaned_text
        )
        block_meta["discretion_block"] = disc_result.pop("_meta", {})
        results.update(disc_result)

        # Block F: institutional (uses cleaned_text)
        inst_result = await self.classify_block(
            "institutional_block", segment_id, cleaned_text
        )
        block_meta["institutional_block"] = inst_result.pop("_meta", {})
        results.update(inst_result)

        # Block I: rhetoric (uses cleaned_text)
        rhet_result = await self.classify_block(
            "rhetoric_block", segment_id, cleaned_text
        )
        block_meta["rhetoric_block"] = rhet_result.pop("_meta", {})
        results.update(rhet_result)

        # Block J: facts & norms (uses cleaned_text)
        fn_result = await self.classify_block(
            "facts_norms_block", segment_id, cleaned_text
        )
        block_meta["facts_norms_block"] = fn_result.pop("_meta", {})
        results.update(fn_result)

        # Block K: relational (uses cleaned_text)
        rel_result = await self.classify_block(
            "relational_block", segment_id, cleaned_text
        )
        block_meta["relational_block"] = rel_result.pop("_meta", {})
        results.update(rel_result)

        # Block L: metadata (uses cleaned_text, categorical)
        meta_result = await self.classify_block(
            "metadata_block", segment_id, cleaned_text
        )
        block_meta["metadata_block"] = meta_result.pop("_meta", {})
        results.update(meta_result)

        # Compute overall stability
        all_stable = all(m.get("stable", False) for m in block_meta.values())

        results["_block_meta"] = block_meta
        results["_all_stable"] = all_stable

        return results

    def get_token_summary(self) -> dict:
        """Return token usage summary."""
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            "total_calls": self.total_calls,
            "model": self.model,
        }

    def _null_block(self, block_name: str, meta: dict) -> dict:
        """Return a fully null block payload with metadata."""
        keys = list(self.block_schemas.get(block_name, {}).keys())
        return {
            **{k: None for k in keys},
            "_meta": meta,
        }

    def _apply_validation_rules(self, result: dict) -> dict:
        """Apply cross-variable validation rules (e.g., requires)."""
        if not self.validation_rules:
            return result

        for var, rule in self.validation_rules.items():
            if var not in result:
                continue
            requires = rule.get("requires", {})
            for dep_var, dep_value in requires.items():
                if dep_var not in result:
                    continue
                if result.get(dep_var) != dep_value and result.get(var) is not None:
                    result[var] = None
                    result[dep_var] = None
        return result

    def _build_request_args(self, user_prompt: str) -> dict:
        """Build OpenAI request arguments, conditionally including seed."""
        args = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.system_message},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.seed is not None:
            args["seed"] = self.seed
        return args
