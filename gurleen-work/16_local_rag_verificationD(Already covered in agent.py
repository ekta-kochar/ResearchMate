import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAG_DIR = os.path.join(
    BASE_DIR,
    "domain_rag"
)

MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K = 5

# This is configurable
SIMILARITY_THRESHOLD = 0.70


DOMAIN_INDEXES = {
    "1": (
        "Biomedical AI",
        "biomedical_ai_rag_index.pkl"
    ),

    "2": (
        "NLP / LLM",
        "nlp_llm_rag_index.pkl"
    ),

    "3": (
        "Academic Search / Research AI",
        "academic_search_research_ai_rag_index.pkl"
    )
}


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded.")


# ============================================================
# LOAD RAG INDEX
# ============================================================

def load_index(filename):

    path = os.path.join(
        RAG_DIR,
        filename
    )

    if not os.path.exists(path):

        print("\nRAG index not found:")
        print(path)

        return None

    with open(path, "rb") as f:
        index = pickle.load(f)

    return index


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(query_embedding,
                      document_embeddings):

    query_embedding = query_embedding / (
        np.linalg.norm(query_embedding) + 1e-10
    )

    document_embeddings = document_embeddings / (
        np.linalg.norm(
            document_embeddings,
            axis=1,
            keepdims=True
        ) + 1e-10
    )

    scores = np.dot(
        document_embeddings,
        query_embedding
    )

    return scores


# ============================================================
# SEARCH
# ============================================================

def search_rag(query, index):

    records = index["records"]

    embeddings = np.array(
        index["embeddings"]
    )

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    scores = cosine_similarity(
        query_embedding,
        embeddings
    )

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    results = []

    for i in top_indices:

        record = records[i].copy()

        record["semantic_score"] = float(
            scores[i]
        )

        results.append(record)

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("RESEARCHMATE LOCAL RAG VERIFICATION")
    print("=" * 60)

    print("\nSelect a domain:")

    for key, value in DOMAIN_INDEXES.items():
        print(f"{key}. {value[0]}")

    choice = input("\nEnter domain number: ").strip()

    if choice not in DOMAIN_INDEXES:

        print("Invalid domain selection.")
        return

    domain_name, index_filename = DOMAIN_INDEXES[choice]

    index = load_index(index_filename)

    if index is None:
        return

    print(f"\nSelected domain: {domain_name}")

    query = input(
        "\nEnter your research question: "
    ).strip()

    if not query:
        print("Query cannot be empty.")
        return

    results = search_rag(
        query,
        index
    )

    print("\n")
    print("=" * 60)
    print("TOP RAG RESULTS")
    print("=" * 60)

    good_results = 0

    for number, result in enumerate(
        results,
        start=1
    ):

        score = result["semantic_score"]

        if score >= SIMILARITY_THRESHOLD:
            good_results += 1

        print(f"\nResult {number}")
        print("-" * 50)

        print(
            f"Semantic score: {score:.4f}"
        )

        print(
            f"Threshold: {SIMILARITY_THRESHOLD}"
        )

        print(
            f"Paper ID: {result['paper_id']}"
        )

        print(
            f"Title: {result['title']}"
        )

        print(
            f"Chunk: {result['chunk'][:400]}..."
        )

        print(
            f"URL: {result['url']}"
        )

    print("\n")
    print("=" * 60)
    print("QUERY VERIFICATION")
    print("=" * 60)

    print(
        f"Good chunks: {good_results}/{TOP_K}"
    )

    print(
        f"Required good chunks: 3"
    )

    print(
        f"Semantic threshold: "
        f"{SIMILARITY_THRESHOLD}"
    )

    if good_results >= 3:

        print("\nRESULT: SUFFICIENT LOCAL CONTEXT")

        print(
            "Action: Use local RAG."
        )

        print(
            "Academic API is NOT required."
        )

    else:

        print("\nRESULT: INSUFFICIENT LOCAL CONTEXT")

        print(
            "Action: Academic API should be called."
        )

        print(
            "New papers can then be normalized, "
            "deduplicated and added to the domain DB."
        )


if __name__ == "__main__":
    main()