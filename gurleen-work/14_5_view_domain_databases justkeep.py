"""
ResearchMate - Phase 2
Database Inspection Utility

Purpose:
    View the papers currently stored inside the
    three local domain databases.

This file does NOT create or modify databases.
It only reads and displays their contents.

Run:
    python 14_5_view_domain_database.py
"""

import sqlite3
from pathlib import Path


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DOMAIN_DIR = BASE_DIR.parent / "domain_db"


# ============================================================
# 2. DATABASES
# ============================================================

DOMAIN_DATABASES = {

    "1": (
        "Biomedical AI",
        DOMAIN_DIR / "biomedical_ai.db"
    ),

    "2": (
        "NLP / LLM",
        DOMAIN_DIR / "nlp_llm.db"
    ),

    "3": (
        "Academic Search / Research AI",
        DOMAIN_DIR /
        "academic_search_research_ai.db"
    )
}


# ============================================================
# 3. DISPLAY ONE PAPER
# ============================================================

def display_paper(paper, number):

    print("\n" + "-" * 75)

    print(f"Paper #{number}")

    print("-" * 75)

    print(
        f"Paper ID:\n"
        f"{paper['paper_id']}"
    )

    print(
        f"\nTitle:\n"
        f"{paper['title']}"
    )

    print(
        f"\nAuthors:\n"
        f"{paper['authors']}"
    )

    print(
        f"\nYear:\n"
        f"{paper['year']}"
    )

    print(
        f"\nDomain:\n"
        f"{paper['domain']}"
    )

    print(
        f"\nOriginal Part 1 Query:\n"
        f"{paper['search_query']}"
    )

    print(
        f"\nQuery ID:\n"
        f"{paper['query_id']}"
    )

    print(
        f"\nSource:\n"
        f"{paper['source']}"
    )

    print(
        f"\nDOI:\n"
        f"{paper['doi']}"
    )

    print(
        f"\nURL:\n"
        f"{paper['url']}"
    )

    abstract = paper["abstract"] or ""

    if len(abstract) > 500:

        abstract = abstract[:500] + "..."

    print(
        f"\nAbstract:\n"
        f"{abstract}"
    )


# ============================================================
# 4. SHOW DATABASE
# ============================================================

def show_database(domain, db_path):

    print("\n")
    print("=" * 75)

    print(
        f"{domain.upper()} DATABASE"
    )

    print("=" * 75)


    if not db_path.exists():

        print(
            "\n✗ Database not found."
        )

        print(
            f"\nExpected location:"
        )

        print(
            db_path
        )

        print(
            "\nRun this first:"
        )

        print(
            "python 13_setup_domain_databases.py"
        )

        return


    connection = sqlite3.connect(
        db_path
    )

    connection.row_factory = sqlite3.Row


    # --------------------------------------------------------
    # Count papers
    # --------------------------------------------------------

    cursor = connection.execute(
        "SELECT COUNT(*) FROM papers"
    )

    total = cursor.fetchone()[0]


    print(
        f"\nTotal papers: {total}"
    )


    if total == 0:

        print(
            "\nThe database is empty."
        )

        connection.close()

        return


    # --------------------------------------------------------
    # Show available original queries
    # --------------------------------------------------------

    print(
        "\nOriginal Part 1 queries represented "
        "in this database:"
    )

    query_cursor = connection.execute(
        """
        SELECT DISTINCT
            query_id,
            search_query
        FROM papers
        ORDER BY query_id
        """
    )

    queries = query_cursor.fetchall()


    if queries:

        for query in queries:

            print(
                f"  {query['query_id']}: "
                f"{query['search_query']}"
            )

    else:

        print(
            "  No query metadata available."
        )


    # --------------------------------------------------------
    # Show paper list
    # --------------------------------------------------------

    print(
        "\nPapers in this domain:"
    )

    paper_cursor = connection.execute(
        """
        SELECT
            paper_id,
            title,
            year,
            source,
            query_id,
            search_query
        FROM papers
        ORDER BY year DESC
        """
    )

    papers = paper_cursor.fetchall()


    for index, paper in enumerate(
        papers,
        start=1
    ):

        print(
            "\n"
            f"{index}. "
            f"{paper['title']}"
        )

        print(
            f"   Year: {paper['year']}"
        )

        print(
            f"   Source: {paper['source']}"
        )

        print(
            f"   Original Query: "
            f"{paper['query_id']} - "
            f"{paper['search_query']}"
        )

        print(
            f"   Paper ID: "
            f"{paper['paper_id']}"
        )


    # --------------------------------------------------------
    # Ask whether to inspect a paper
    # --------------------------------------------------------

    while True:

        choice = input(
            "\nEnter paper number to see details "
            "(or press Enter to return): "
        ).strip()


        if choice == "":
            break


        if not choice.isdigit():

            print(
                "Please enter a valid paper number."
            )

            continue


        number = int(choice)


        if number < 1 or number > len(papers):

            print(
                "Paper number is outside the list."
            )

            continue


        # Fetch complete paper
        selected = connection.execute(
            """
            SELECT *
            FROM papers
            ORDER BY year DESC
            LIMIT 1 OFFSET ?
            """,
            (number - 1,)
        ).fetchone()


        display_paper(
            selected,
            number
        )


    connection.close()


# ============================================================
# 5. MAIN MENU
# ============================================================

def main():

    print("=" * 75)

    print(
        "ResearchMate - Local Domain Database Viewer"
    )

    print("=" * 75)

    print(
        "\nThis program only READS the databases."
    )

    print(
        "It does not modify your papers."
    )


    while True:

        print("\n")

        print(
            "Choose a database:"
        )

        print(
            "1. Biomedical AI"
        )

        print(
            "2. NLP / LLM"
        )

        print(
            "3. Academic Search / Research AI"
        )

        print(
            "4. Exit"
        )


        choice = input(
            "\nEnter your choice: "
        ).strip()


        if choice == "4":

            print(
                "\nExiting database viewer."
            )

            break


        if choice not in DOMAIN_DATABASES:

            print(
                "\nInvalid choice."
            )

            continue


        domain, db_path = DOMAIN_DATABASES[
            choice
        ]


        show_database(
            domain,
            db_path
        )


if __name__ == "__main__":

    main()