"""Optional exact-query cache to avoid unnecessary repeat PubMed API calls."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from config import ROOT

FILE=ROOT/'online_search_cache.json'
def _key(query): return ' '.join(query.casefold().split())
def _load():
    if not FILE.exists(): return {}
    try: return json.loads(FILE.read_text())
    except (ValueError,OSError): return {}
def was_searched(query: str) -> bool:
    return _key(query) in _load()
def mark_searched(query: str, count: int) -> None:
    # A failed query should not be cached; caller invokes only on a successful response.
    data=_load(); data[_key(query)]={'retrieved':count,'searched_at':datetime.now(timezone.utc).isoformat()}
    FILE.write_text(json.dumps(data,indent=2))
