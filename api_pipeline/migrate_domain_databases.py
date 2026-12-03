"""Preview or copy clearly matching legacy papers into domain collections.

The original researchmate_papers collection is never deleted or modified.
Run with --apply to upsert confident domain matches into new collections.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import sys

from researchmate import ChromaPaperStore
from researchmate.domains import DOMAIN_COLLECTIONS, classify_paper_domain


def plan_migration(records: list[dict]) -> tuple[dict[str, list[dict]], list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    unassigned = []
    for original in records:
        record = dict(original)
        domain = record.get("domain")
        if domain not in DOMAIN_COLLECTIONS:
            domain = classify_paper_domain(record)
        if domain:
            record["domain"] = domain
            grouped[domain].append(record)
        else:
            unassigned.append(record)
    return dict(grouped), unassigned


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Upsert confidently classified records into domain collections.",
    )
    args = parser.parse_args()

    with ChromaPaperStore() as source_store:
        records = source_store.get_records()

    grouped, unassigned = plan_migration(records)
    print(f"Legacy papers inspected: {len(records)}")
    print("Destination collections:")
    for domain, collection_name in DOMAIN_COLLECTIONS.items():
        selected = grouped.get(domain, [])
        print(f"  {domain}: {len(selected)} -> {collection_name}")
        if args.apply:
            with ChromaPaperStore(collection_name=collection_name) as target_store:
                saved = target_store.upsert_records(selected)
                print(f"    upserted {saved} record(s)")
    print(f"Unassigned (kept in legacy collection): {len(unassigned)}")
    for record in unassigned:
        print(f"  - {record.get('title') or '(untitled)'}")
    if not args.apply:
        print("Preview only. Add --apply to copy matches; the legacy collection stays intact.")


if __name__ == "__main__":
    main()
