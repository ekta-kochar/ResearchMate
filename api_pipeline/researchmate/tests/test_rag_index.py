import gc
import importlib.util
import tempfile
import unittest

from researchmate.domains import DOMAIN_COLLECTIONS
from researchmate.rag_index import (
    DOMAIN_CHUNK_COLLECTIONS,
    ChromaChunkIndex,
    build_all_domain_indexes,
    chunk_paper_record,
)
from researchmate.vector_store import ChromaPaperStore


class DeterministicChunkEmbedding:
    """Offline embedding function for chunk index tests."""

    @staticmethod
    def name():
        return "researchmate_test_chunk_embedding"

    @staticmethod
    def build_from_config(config):
        return DeterministicChunkEmbedding()

    def get_config(self):
        return {}

    def is_legacy(self):
        return False

    def embed_query(self, input):
        return self(input)

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]

    def __call__(self, input):
        vectors = []
        for text in input:
            lower = text.casefold()
            vectors.append(
                [
                    float(lower.count("phishing") + lower.count("security") + 0.1),
                    float(lower.count("radiology") + lower.count("imaging") + 0.1),
                    float(lower.count("language") + lower.count("summarization") + 0.1),
                    float(lower.count("ransomware") + lower.count("microsegmentation") + 0.0),
                ]
            )
        return vectors


@unittest.skipUnless(importlib.util.find_spec("chromadb"), "chromadb is not installed")
class TestRagIndex(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.embedder = DeterministicChunkEmbedding()

    def tearDown(self):
        gc.collect()
        self.temp_dir.cleanup()

    def test_chunk_paper_record_splits_long_title_and_abstract(self):
        long_abstract = " ".join(
            [f"Sentence {i} discusses radiology AI for medical imaging diagnosis." for i in range(30)]
        )
        paper = {
            "canonical_id": "doi:10.1234/med-ai",
            "title": "Radiology AI in Clinical Imaging",
            "abstract": long_abstract,
            "authors": ["Alice Doe"],
            "year": "2026",
            "source": "PubMed",
            "doi": "10.1234/med-ai",
            "url": "https://example.org/med-ai",
            "domain": "Biomedical AI",
        }
        chunks = chunk_paper_record(paper, chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk["paper_id"], "doi:10.1234/med-ai")
            self.assertEqual(chunk["domain"], "Biomedical AI")
            self.assertEqual(chunk["chunk_index"], idx)
            self.assertEqual(chunk["chunk_count"], len(chunks))
            self.assertTrue(chunk["chunk_text"])
            self.assertEqual(chunk["url"], "https://example.org/med-ai")

    def test_hybrid_ranks_keyword_match_above_equal_semantic_candidates(self):
        papers = [
            {"title": "Benchmark methods"},
            {"title": "Protocol selection", "keywords": ["microfluidics"]},
            {"title": "Model comparisons"},
        ]
        with ChromaChunkIndex(
            persist_directory=self.temp_dir.name,
            collection_name=DOMAIN_CHUNK_COLLECTIONS["Biomedical AI"],
            embedding_function=self.embedder,
        ) as index:
            index.index_papers(papers)
            chunks, top_similarity = index.search_ranked_chunks("microfluidics", n_results=3)

        best = chunks[0]
        self.assertEqual(best["title"], "Protocol selection")
        self.assertEqual(top_similarity, 1.0)
        self.assertEqual({chunk["similarity_score"] for chunk in chunks}, {1.0})
        self.assertGreater(best["bm25_score"], 0)
        self.assertGreater(best["tfidf_score"], 0)
        self.assertAlmostEqual(
            best["final_score"],
            0.70 + 0.10 * (best["bm25_score"] + best["tfidf_score"]),
        )

    def test_build_all_domain_indexes_and_query_chunks(self):
        bio_paper = {
            "query": "medical imaging ai",
            "source": "PubMed",
            "source_id": "1001",
            "title": "Deep Learning for Radiology Imaging",
            "authors": ["Jane Doe"],
            "abstract": " ".join(["Radiology imaging models assist tumor detection."] * 20),
            "keywords": ["radiology"],
            "year": "2026",
            "doi": "10.1000/bio1",
            "url": "https://example.org/bio1",
            "domain": "Biomedical AI",
        }
        sec_paper = {
            "query": "phishing detection",
            "source": "Crossref",
            "source_id": "2002",
            "title": "Phishing URL Security Detection",
            "authors": ["Bob Smith"],
            "abstract": " ".join(["Phishing security classifiers detect malicious URLs."] * 15),
            "keywords": ["phishing"],
            "year": "2026",
            "doi": "10.1000/sec1",
            "url": "https://example.org/sec1",
            "domain": "Cybersecurity",
        }

        with ChromaPaperStore(
            persist_directory=self.temp_dir.name,
            collection_name=DOMAIN_COLLECTIONS["Biomedical AI"],
            embedding_function=self.embedder,
        ) as bio_store:
            bio_store.upsert_records([bio_paper])

        with ChromaPaperStore(
            persist_directory=self.temp_dir.name,
            collection_name=DOMAIN_COLLECTIONS["Cybersecurity"],
            embedding_function=self.embedder,
        ) as sec_store:
            sec_store.upsert_records([sec_paper])

        summary = build_all_domain_indexes(
            persist_directory=self.temp_dir.name,
            embedding_function=self.embedder,
            chunk_size=250,
            chunk_overlap=40,
        )
        self.assertEqual(summary["Biomedical AI"]["papers"], 1)
        self.assertGreater(summary["Biomedical AI"]["total_chunks"], 1)
        self.assertEqual(summary["Cybersecurity"]["papers"], 1)
        self.assertGreater(summary["Cybersecurity"]["total_chunks"], 1)
        self.assertEqual(summary["NLP/LLM"]["papers"], 0)
        self.assertEqual(summary["NLP/LLM"]["total_chunks"], 0)

        with ChromaChunkIndex(
            persist_directory=self.temp_dir.name,
            collection_name=DOMAIN_CHUNK_COLLECTIONS["Biomedical AI"],
            embedding_function=self.embedder,
        ) as bio_index:
            matches = bio_index.search_chunks("radiology imaging", n_results=2)
            self.assertEqual(len(matches), 2)
            self.assertEqual(matches[0]["domain"], "Biomedical AI")
            self.assertEqual(matches[0]["title"], bio_paper["title"])
            self.assertEqual(matches[0]["url"], bio_paper["url"])


if __name__ == "__main__":
    unittest.main()
