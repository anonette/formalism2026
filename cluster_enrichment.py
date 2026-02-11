"""
Cluster metadata enrichment module.

Fetches date_filed, case_name, and docket from CourtListener cluster endpoints.
Caches results locally to data/clusters/{cluster_id}.json.
One-time enrichment — never re-fetches once cached.
"""

import json
import os
import re
import time
import logging
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


def extract_cluster_id_from_url(cluster_url: str) -> int | None:
    """Extract integer cluster_id from a CourtListener cluster URL."""
    if not cluster_url:
        return None
    m = re.search(r"/clusters/(\d+)/", cluster_url)
    return int(m.group(1)) if m else None


def fetch_cluster(cluster_url: str, headers: dict, timeout: int = 60) -> dict:
    """Fetch a single cluster JSON from CourtListener API."""
    r = requests.get(cluster_url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()


def load_cached_cluster(cluster_id: int, cache_dir: Path) -> dict | None:
    """Load cached cluster JSON if it exists."""
    path = cache_dir / f"{cluster_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def save_cluster_cache(cluster_id: int, data: dict, cache_dir: Path) -> None:
    """Save cluster JSON to cache."""
    path = cache_dir / f"{cluster_id}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def enrich_clusters(
    raw_opinions: list[dict],
    cache_dir: Path,
    cl_token: str | None = None,
    rate_limit_delay: float = 0.3,
) -> dict[int, dict]:
    """
    For each unique cluster_id in raw_opinions, fetch cluster metadata
    (date_filed, case_name, docket) from CourtListener.

    Uses local cache to avoid re-fetching.

    Args:
        raw_opinions: List of raw opinion dicts (must contain 'cluster' URL field).
        cache_dir: Path to cluster cache directory.
        cl_token: CourtListener API token (optional, for auth).
        rate_limit_delay: Seconds between API calls.

    Returns:
        Dict mapping cluster_id -> {date_filed, case_name, docket}
    """
    cache_dir.mkdir(parents=True, exist_ok=True)

    headers = {"Accept": "application/json"}
    if cl_token:
        headers["Authorization"] = f"Token {cl_token}"

    # Collect unique cluster URLs
    cluster_map: dict[int, str] = {}
    for op in raw_opinions:
        cluster_url = op.get("cluster")
        if not cluster_url:
            continue
        cid = extract_cluster_id_from_url(cluster_url)
        if cid and cid not in cluster_map:
            cluster_map[cid] = cluster_url

    logger.info(f"Found {len(cluster_map)} unique cluster IDs to enrich.")

    results: dict[int, dict] = {}
    fetched = 0
    cached = 0

    for cid, curl in cluster_map.items():
        # Check cache first
        cached_data = load_cached_cluster(cid, cache_dir)
        if cached_data is not None:
            results[cid] = {
                "cluster_id": cid,
                "date_filed": cached_data.get("date_filed"),
                "case_name": cached_data.get("case_name"),
                "docket": cached_data.get("docket"),
            }
            cached += 1
            continue

        # Fetch from API
        try:
            data = fetch_cluster(curl, headers)
            save_cluster_cache(cid, data, cache_dir)
            results[cid] = {
                "cluster_id": cid,
                "date_filed": data.get("date_filed"),
                "case_name": data.get("case_name"),
                "docket": data.get("docket"),
            }
            fetched += 1
            time.sleep(rate_limit_delay)
        except Exception as e:
            logger.warning(f"Failed to fetch cluster {cid} from {curl}: {e}")
            results[cid] = {
                "cluster_id": cid,
                "date_filed": None,
                "case_name": None,
                "docket": None,
            }

    logger.info(f"Cluster enrichment complete. Fetched: {fetched}, Cached: {cached}, Failed: {len(cluster_map) - fetched - cached}")
    return results
