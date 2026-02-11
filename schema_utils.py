"""
Schema utilities for Formalism Extraction Pipeline.

Loads label_schema.yaml and provides helpers for validation and ordering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_label_schema(path: Path) -> dict:
    """Load label_schema.yaml."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def get_schema_variables(schema: dict) -> list[dict]:
    """Return the variables list from schema."""
    return list(schema.get("variables", []))


def build_schema_index(schema: dict) -> dict[str, dict]:
    """Index schema variables by name."""
    return {v["name"]: v for v in get_schema_variables(schema)}


def get_frozen_vars(schema: dict) -> list[str]:
    """Return frozen variable names in schema order (all variables)."""
    return [v["name"] for v in get_schema_variables(schema)]


def get_core_vars(schema: dict) -> list[str]:
    """Return core (non-experimental) variable names in schema order.
    
    Core variables have aggregation_role='score' or 'gate' (default='score')
    and are not marked experimental.
    """
    return [
        v["name"] for v in get_schema_variables(schema)
        if not v.get("experimental", False)
        and v.get("aggregation_role", "score") in ("score", "gate")
    ]


def get_experimental_vars(schema: dict) -> list[str]:
    """Return experimental variable names in schema order.
    
    Experimental variables are marked with experimental: true.
    """
    return [
        v["name"] for v in get_schema_variables(schema)
        if v.get("experimental", False)
    ]


def get_metadata_vars(schema: dict) -> list[str]:
    """Return metadata variable names in schema order.
    
    Metadata variables have aggregation_role='metadata'.
    """
    return [
        v["name"] for v in get_schema_variables(schema)
        if v.get("aggregation_role") == "metadata"
    ]


def get_llm_vars(schema: dict) -> list[str]:
    """Return LLM-based variables in schema order."""
    return [v["name"] for v in get_schema_variables(schema) if v.get("method") == "llm"]


def get_variable_meta(schema: dict) -> dict[str, dict[str, Any]]:
    """Return validation metadata for each variable."""
    meta = {}
    for v in get_schema_variables(schema):
        meta[v["name"]] = {
            "type": v.get("type"),
            "values": set(v.get("values", [])),
            "nullable": bool(v.get("nullable", False)),
            "method": v.get("method"),
        }
    return meta


def get_validation_rules(schema: dict) -> dict[str, dict]:
    """Return validation rules keyed by variable name."""
    rules = {}
    for v in get_schema_variables(schema):
        if "validation" in v:
            rules[v["name"]] = v["validation"]
    return rules


def get_block_schemas(schema: dict, prompts: dict) -> dict[str, dict[str, set[int]]]:
    """Build block schemas from prompts expected keys and schema values."""
    index = build_schema_index(schema)
    block_schemas: dict[str, dict[str, set[int]]] = {}

    blocks = prompts.get("blocks", {})
    for block_name, block_cfg in blocks.items():
        keys = block_cfg.get("expected_keys", [])
        block_schemas[block_name] = {}
        for key in keys:
            values = set(index.get(key, {}).get("values", []))
            block_schemas[block_name][key] = values

    return block_schemas
