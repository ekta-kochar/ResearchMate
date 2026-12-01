"""
ResearchMate - Part 2 / Task 2: Filter the query by domain.

1. accept a research question
2. match it against the extensive keyword list of each domain
   (the lists live in domain_config.py)
3. select ONE domain -> only that domain database is used next
4. if no (or more than one) domain matches, ask the user to pick

Run:
    python 14_domain_router.py
"""

from domain_config import DOMAINS, detect_domain, domain_db_path, domain_name
from domain_store import count_papers

DOMAIN_CHOICES = list(DOMAINS)          # slugs in menu order


def route_question(question, ask=None):
    """
    Return a routing dict:
        {question, domain (slug), domain_name, status, matches,
         database, paper_count}
    or {"status": "needs_user_choice", ...} when no choice callback is
    given (this is what the chatbot UI uses to show a domain picker).

    `ask` is an optional function(candidate_slugs) -> slug, used by the
    command-line version below.
    """
    result = detect_domain(question)

    if result["status"] == "matched":
        slug, status = result["domain"], "matched"
    else:
        candidates = result.get("candidates") or DOMAIN_CHOICES
        if ask is None:
            return {
                "question": question,
                "domain": None,
                "domain_name": None,
                "status": "needs_user_choice",
                "reason": result["status"],
                "candidates": candidates,
                "matches": result["matches"],
            }
        slug, status = ask(candidates), "user_selected"

    db_path = domain_db_path(slug)

    return {
        "question": question,
        "domain": slug,
        "domain_name": domain_name(slug),
        "status": status,
        "domain_score": result["score"],
        "matches": result["matches"] if status == "matched" else [],
        "database": str(db_path),
        "database_exists": db_path.exists(),
        "paper_count": count_papers(slug),
    }


def _ask_in_terminal(candidates):
    print("\nNo single domain was detected. Please choose one:")
    for number, slug in enumerate(DOMAIN_CHOICES, start=1):
        marker = "*" if slug in candidates else " "
        print(f" {number}. {domain_name(slug)} {marker}")
    while True:
        choice = input("Enter 1, 2 or 3: ").strip()
        if choice in ("1", "2", "3"):
            return DOMAIN_CHOICES[int(choice) - 1]
        print("Invalid choice.")


def main():
    question = input("Enter your research question:\n> ").strip()
    if not question:
        print("Question cannot be empty.")
        return

    result = route_question(question, ask=_ask_in_terminal)

    print("\n" + "=" * 60)
    print("DOMAIN ROUTER RESULT")
    print("=" * 60)
    print("Domain          :", result["domain_name"])
    print("How             :", result["status"])
    print("Matched keywords:", ", ".join(result["matches"]) or "-")
    print("Database        :", result["database"])
    print("Papers available:", result["paper_count"])


if __name__ == "__main__":
    main()